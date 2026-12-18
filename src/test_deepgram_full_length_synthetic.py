"""Synthetic-only Deepgram duration test; no dataset paths accepted."""
import argparse
import hashlib
import json
import math
import os
import re
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import jiwer
import requests

ROOT = Path(__file__).resolve().parents[1] / 'results/asr/api_full_length_synthetic_v1'
ENDPOINT = 'https://api.eu.deepgram.com/v1/listen'
PARAMS = dict(model='nova-3-medical', language='en', mip_opt_out='true',
              punctuate='true', smart_format='false', filler_words='true', diarize='false')
INPUTS = {
    '2min': (120, '1a17382cd3bfc16b48df3ca99094a1b573523aa562e3a097da67efeddf70d197', '09a2b3887f578b22aa2fa9f537d495036ffd381079f1c519611f62931a1e9778'),
    '15min': (900, '0dea2aecad7a4e5808d28bc4b91951425efbebe9700b1444605633c0605dbccf', '85a36e2f8d414f8875a6e89fc4fa51213c903d1fb94b82895790a8a93a5d9241'),
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def save(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)

def normalize(text):
    return ' '.join(re.sub(r'[^a-z0-9\s]', ' ', text.lower()).split())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording', required=True, choices=INPUTS)
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    duration, audio_hash, ref_hash = INPUTS[args.recording]
    name = f'synthetic_clinical_{args.recording}_v1'
    manifest = json.loads((ROOT / 'synthetic_audio_manifest_v1.json').read_text(encoding='utf-8'))
    entry, = [e for e in manifest['recordings'] if e['name'] == name]
    audio_path = ROOT / (name + '.wav')
    audio = audio_path.read_bytes()
    ref = (ROOT / (name + '.txt')).read_bytes()
    if not (manifest['dataset_audio_used'] is False and sha(audio) == audio_hash == entry['audio_sha256'] and sha(ref) == ref_hash == entry['reference_sha256'] and entry['duration_seconds'] == duration):
        raise ValueError('Synthetic input identity verification failed')
    with wave.open(str(audio_path), 'rb') as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype(), w.getnframes()) != (16000, 1, 2, 'NONE', duration * 16000):
            raise ValueError('Audio format mismatch')
    print('Synthetic input verification: PASS', name, duration, flush=True)
    if args.verify_only:
        return
    key = os.getenv('DEEPGRAM_API_KEY', '')
    if len(key) < 20 or key != key.strip():
        raise ValueError('Missing or incomplete Deepgram API key')
    out = ROOT / 'deepgram' / name
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'request.json', dict(endpoint=ENDPOINT, parameters=PARAMS, dataset_audio_used=False, audio_sha256=audio_hash, reference_sha256=ref_hash, duration_seconds=duration, timestamp_utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha(Path(__file__).read_bytes()), timeout_seconds=[10, 300]))
    started = time.perf_counter()
    try:
        response = requests.post(ENDPOINT, params=PARAMS, headers={'Authorization': f'Token {key}', 'Content-Type': 'audio/wav'}, data=audio, timeout=(10, 300), allow_redirects=False)
    except requests.RequestException as exc:
        save(out / 'error.json', {'exception_type': type(exc).__name__, 'elapsed_seconds': time.perf_counter()-started})
        raise RuntimeError('Request failed; inspect saved evidence before retrying') from None
    elapsed = time.perf_counter()-started
    (out / 'native_response.json').write_bytes(response.content)
    save(out / 'http.json', dict(status=response.status_code, elapsed_seconds=elapsed))
    print('HTTP status:', response.status_code)
    if response.status_code != 200:
        raise RuntimeError('HTTP failure; response preserved; no automatic retry')
    result = response.json()
    meta = result['metadata']
    alt = result['results']['channels'][0]['alternatives'][0]
    transcript = alt.get('transcript', '')
    words = alt.get('words', [])
    invalid = backward = bounds = zero = overlap = 0
    prev_start = prev_end = None
    for w in words:
        s, e = w.get('start'), w.get('end')
        if not (isinstance(s, (int,float)) and isinstance(e, (int,float)) and math.isfinite(s) and math.isfinite(e) and e >= s):
            invalid += 1
            continue
        bounds += int(s < -1e-6 or e > duration + 1e-6)
        zero += int(s == e)
        backward += int(prev_start is not None and s < prev_start - 1e-6)
        overlap += int(prev_end is not None and s < prev_end - 1e-6)
        prev_start, prev_end = s, e
    r, h = normalize(ref.decode('utf-8-sig')), normalize(transcript)
    score = jiwer.process_words(r, h)
    reported = meta.get('duration')
    duration_ok = isinstance(reported, (int,float)) and abs(reported-duration) <= 0.1
    passed = bool(transcript.strip() and words and not (invalid or backward or bounds) and duration_ok)
    summary = dict(status='PASS' if passed else 'FAIL', dataset_audio_used=False, request_id=meta.get('request_id'), model_info=meta.get('model_info'), requested_model=PARAMS['model'], input_duration_seconds=duration, reported_duration_seconds=reported, duration_match=duration_ok, request_elapsed_seconds=elapsed, real_time_factor=elapsed/duration, word_count=len(words), invalid_timestamps=invalid, nonmonotonic_starts=backward, out_of_bounds=bounds, zero_duration=zero, overlaps=overlap, reference_words=len(r.split()), substitutions=score.substitutions, deletions=score.deletions, insertions=score.insertions, diagnostic_wer=score.wer, diagnostic_cer=jiwer.cer(r,h), normalization='lowercase ASCII alphanumeric; punctuation replaced by spaces; whitespace collapsed', word_text_matches_transcript=normalize(' '.join(w.get('word','') for w in words))==h, provider_log_opt_out_verified=False, actual_cost_usd=None)
    save(out / 'summary.json', summary)
    (out / 'transcript.txt').write_text(transcript, encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if not passed:
        raise RuntimeError('Validation failed; inspect preserved evidence')

if __name__ == '__main__':
    main()
