import argparse
import hashlib
import json
import re
import time
import wave
from pathlib import Path
from importlib.metadata import version

import jiwer
import google.auth
from google.cloud import storage
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech as s
from google.protobuf.json_format import MessageToDict

PROJECT = 'project-679cf89a-4ee6-4d5f-8af'
BUCKET = PROJECT + '-asr-synthetic-v1'
ROOT = Path('results/asr/api_full_length_synthetic_v1')
EXPECTED = {
    '2min': (120, '1a17382cd3bfc16b48df3ca99094a1b573523aa562e3a097da67efeddf70d197', '09a2b3887f578b22aa2fa9f537d495036ffd381079f1c519611f62931a1e9778', 240),
    '15min': (900, '0dea2aecad7a4e5808d28bc4b91951425efbebe9700b1444605633c0605dbccf', '85a36e2f8d414f8875a6e89fc4fa51213c903d1fb94b82895790a8a93a5d9241', 1881),
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, data):
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def norm(t):
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', t.lower()).split())

def seconds(v):
    return float(v[:-1]) if isinstance(v, str) and v.endswith('s') else float(v)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--recording', choices=EXPECTED, required=True)
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    duration, ah, rh, count = EXPECTED[args.recording]
    name = f'synthetic_clinical_{args.recording}_v1'
    audio, ref = ROOT / (name+'.wav'), ROOT / (name+'.txt')
    manifest = json.loads((ROOT/'synthetic_audio_manifest_v1.json').read_text(encoding='utf-8-sig'))
    assert manifest['dataset_audio_used'] is False
    assert sha(audio)==ah and sha(ref)==rh
    with wave.open(str(audio),'rb') as w:
        assert (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getnframes()) == (16000,1,2,duration*16000)
    reference = norm(ref.read_text(encoding='utf-8-sig'))
    assert len(reference.split()) == count
    uri = f'gs://{BUCKET}/{name}.wav'
    request = s.BatchRecognizeRequest(
        recognizer=f'projects/{PROJECT}/locations/eu/recognizers/_',
        config=s.RecognitionConfig(auto_decoding_config=s.AutoDetectDecodingConfig(), model='chirp_3', language_codes=['en-GB'], features=s.RecognitionFeatures(enable_word_time_offsets=True,enable_automatic_punctuation=True,profanity_filter=False)),
        files=[s.BatchRecognizeFileMetadata(uri=uri)],
        recognition_output_config=s.RecognitionOutputConfig(inline_response_config=s.InlineOutputConfig()))
    print('Synthetic input and request construction: PASS', name, duration)
    if args.verify_only:
        return
    out = ROOT/'google'/name
    out.mkdir(parents=True, exist_ok=False)
    credentials, _ = google.auth.default(quota_project_id=PROJECT)
    client = storage.Client(project=PROJECT, credentials=credentials)
    bucket = client.get_bucket(BUCKET)
    assert bucket.location.upper()=='EU'
    assert bucket.iam_configuration.public_access_prevention=='enforced'
    assert bucket.iam_configuration.uniform_bucket_level_access_enabled
    assert not list(client.list_blobs(BUCKET,max_results=1)), 'Bucket must be empty before test'
    speech = SpeechClient(credentials=credentials,client_options={'api_endpoint':'eu-speech.googleapis.com'})
    blob = bucket.blob(name+'.wav')
    save(out/'request.json', {'request':MessageToDict(request._pb), 'dataset_audio_used':False,'audio_sha256':ah,'reference_sha256':rh,'processing_strategy':'standard_default','sdk_versions':{k:version(k) for k in ['google-cloud-storage','google-cloud-speech','jiwer']}})
    upload_start=time.perf_counter()
    blob.upload_from_filename(str(audio),if_generation_match=0,retry=None,timeout=120)
    upload_elapsed=time.perf_counter()-upload_start
    generation=blob.generation
    save(out/'upload.json',{'uri':uri,'generation':generation,'elapsed_seconds':upload_elapsed})
    terminal=False
    try:
        start=time.perf_counter()
        op=speech.batch_recognize(request=request,retry=None,timeout=60)
        save(out/'operation.json',{'name':op.operation.name})
        print('Operation:',op.operation.name,flush=True)
        response=op.result(timeout=1200)
        elapsed=time.perf_counter()-start
        terminal=True
        native=MessageToDict(response._pb,preserving_proto_field_name=True)
        save(out/'native_response.json',native)
        result=native['results'][uri]
        if result.get('error',{}).get('code',0):
            raise RuntimeError(str(result['error']))
        segments=result['inline_result']['transcript']['results']
        texts=[]; words=[]
        for seg in segments:
            alt=seg['alternatives'][0]
            texts.append(alt['transcript'])
            words.extend(alt.get('words',[]))
        transcript=' '.join(texts)
        (out/'transcript.txt').write_text(transcript,encoding='utf-8')
        invalid=back=bounds=zero=overlap=0
        prev_start=prev_end=0.0
        for w in words:
            a=seconds(w.get('start_offset','0s')); b=seconds(w.get('end_offset','0s'))
            invalid+=int(b<a or a<0)
            back+=int(a<prev_start-1e-6)
            bounds+=int(a<0 or b>duration+1e-6)
            zero+=int(a==b)
            overlap+=int(a<prev_end-1e-6)
            prev_start,prev_end=a,b
        match=norm(' '.join(w['word'] for w in words))==norm(transcript)
        score=jiwer.process_words(reference,norm(transcript))
        summary={'status':'PASS' if words and match and not any([invalid,back,bounds,zero,overlap]) else 'REVIEW','dataset_audio_used':False,'requested_model':'chirp_3','returned_model':None,'returned_model_version':None,'input_duration_seconds':duration,'total_billed_duration':native.get('total_billed_duration'),'request_elapsed_seconds':elapsed,'upload_elapsed_seconds':upload_elapsed,'real_time_factor':elapsed/duration,'word_count':len(words),'invalid_timestamps':invalid,'nonmonotonic_starts':back,'out_of_bounds':bounds,'zero_duration':zero,'overlaps':overlap,'reference_words':count,'substitutions':score.substitutions,'deletions':score.deletions,'insertions':score.insertions,'diagnostic_wer':score.wer,'diagnostic_cer':jiwer.cer(reference,norm(transcript)),'word_text_matches_transcript':match,'actual_cost_usd':None,'data_handling_eligibility':'pending'}
        save(out/'summary.json',summary)
        print(json.dumps(summary,indent=2))
    except Exception as exc:
        save(out/'failure.json',{'type':type(exc).__name__,'message':str(exc),'operation_completed':terminal})
        raise
    finally:
        if terminal:
            blob.delete(if_generation_match=generation,retry=None)
            empty=not list(client.list_blobs(BUCKET,max_results=1))
            save(out/'cleanup.json',{'object_deleted':True,'bucket_empty':empty,'uri':uri})
            print('Cloud cleanup:', 'PASS' if empty else 'REVIEW')
        else:
            print('Cloud object retained: operation status uncertain. Check operation before deleting or retrying.')

if __name__=='__main__':
    main()
