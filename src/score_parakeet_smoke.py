"""Convert and score the preserved Parakeet smoke run; no inference."""
import hashlib
import json
from pathlib import Path
import math
from importlib.metadata import version
import jiwer
import evaluate_asr_development as scorer

ROOT = Path(__file__).resolve().parents[1]
CASE = 'day1_consultation08'
EXP = 'parakeet_tdt_0_6b_v2_gpu_fp32_words_v1'
WORK = ROOT / 'results/asr' / EXP
REV = 'c00e38779b028d48624b08ab3d9909952db43901'
MODEL = 'nvidia/parakeet-tdt-0.6b-v2'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, data):
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')

def main():
    require(version('jiwer') == '4.0.0', 'Unexpected jiwer version')
    m = read(WORK/'input_manifest.json')
    require(m['cases'] == [CASE] and m['dataset_commit'] == scorer.DATASET_COMMIT, 'Unexpected input selection')
    require(CASE in scorer.DEVELOPMENT, 'Not a development case')
    refpath = scorer.reference_path(ROOT, CASE)
    basepath = scorer.asr_path(ROOT, CASE)
    for path, key in [(refpath, f'references/{CASE}.json'), (basepath, f'baselines/{CASE}.json'), (ROOT/'src/evaluate_asr_development.py', 'src/evaluate_asr_development.py')]:
        require(sha(path) == m['files'][key]['sha256'], f'Hash mismatch: {path}')
    import zipfile
    archive = ROOT/'results/asr/archives/parakeet_tdt_v2_smoke_v1_NATIVE.zip'
    require(sha(archive) == '9e04488009efea9e9a0293aadfd1485a791de55011e3bd7cc60cbfd59764d534', 'Native archive hash mismatch')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'Corrupt archive')
        for name in ['doctor_native.json','patient_native.json','pip_freeze.txt','execution_notes.json','input_manifest.json']:
            require(z.read(name) == (WORK/name).read_bytes(), f'Extracted file mismatch: {name}')
    meta = dict(case_id=CASE, dataset_commit=m['dataset_commit'], project_commit=m['project_commit'], model=dict(repo_id=MODEL,revision=REV), experiment_id=EXP, device='cuda', compute_type='float32', speaker_role_source='audio_filename', condition='asr_separate_speakers', transcription_settings=dict(batch_size=1,timestamps=True,external_chunking=False), roles={}, segments=[])
    for role in ['doctor','patient']:
        d = read(WORK/f'{role}_native.json')
        require((d['case_id'],d['role'],d['model_id'],d['model_revision'],d['precision']) == (CASE,role,MODEL,REV,'float32'), 'Native metadata mismatch')
        duration = d['audio_duration_seconds']
        require(duration == 466.2, 'Unexpected duration')
        wav = ROOT/f'data/raw/primock57/audio/{CASE}_{role}.wav'
        require(sha(wav) == m['files'][f'audio/{CASE}_{role}.wav']['sha256'], 'Audio hash mismatch')
        words, segments = d['timestamps']['word'], d['timestamps']['segment']
        require(' '.join(w['word'] for w in words) == d['text'], 'Word text mismatch')
        saved = []
        assigned = []
        for i,s in enumerate(segments,1):
            scorer.check_time(s['start'],s['end'],duration)
            indices = [j for j,w in enumerate(words) if s['start_offset'] <= w['start_offset'] and w['end_offset'] <= s['end_offset']]
            assigned.extend(indices)
            ws = []
            for j in indices:
                w = words[j]
                scorer.check_time(w['start'],w['end'],duration)
                ws.append(dict(text=w['word'],start_seconds=w['start'],end_seconds=w['end']))
            require(' '.join(w['text'] for w in ws).split() == s['segment'].split(), 'Segment text mismatch')
            saved.append(dict(segment_id=f'{CASE}_{role}_{i:04d}',speaker=role,start_seconds=s['start'],end_seconds=s['end'],text=s['segment'],words=ws))
        require(assigned == list(range(len(words))), 'Word assignment lost, duplicated or reordered words')
        require(all(a['start'] <= b['start'] for a,b in zip(words,words[1:])), 'Nonmonotonic word starts')
        result = dict(audio_sha256=sha(wav),audio_duration_seconds=duration,runtime_seconds=d['inference_seconds'],real_time_factor=d['real_time_factor'],peak_gpu_memory_gib=d['peak_gpu_memory_gib'],segments=saved)
        meta['roles'][role]=result
        meta['segments'].extend(saved)
    meta['segments'].sort(key=lambda s:(s['start_seconds'],s['end_seconds'],s['speaker']))
    ref,base=read(refpath),read(basepath)
    rows=[]; pooled=[]
    for label,asr in [('small.en_cpu_int8_baseline',base),(EXP,meta)]:
        rr=[dict(scorer.score_speaker(CASE,r,ref,asr),model=label) for r in ['doctor','patient']]
        rows.extend(rr)
        p=scorer.pooled(rr)
        cc=[jiwer.process_characters(r['normalized_reference'].replace(' ',''),r['normalized_hypothesis'].replace(' ','')) for r in rr]
        p['cer']=sum(c.substitutions+c.deletions+c.insertions for c in cc)/sum(c.hits+c.substitutions+c.deletions for c in cc)
        pooled.append(dict(model=label,**p))
    require(tuple(pooled[0][k] for k in ('reference_words','substitutions','deletions','insertions'))==(745,46,67,12), 'Baseline reproduction failed')
    require(math.isclose(pooled[0]['cer'],0.0990990990990991,abs_tol=1e-12), 'Baseline CER reproduction failed')
    require(pooled[1]['reference_words']==745, 'Reference count changed')
    out=WORK/CASE
    out.mkdir(exist_ok=False)
    save(out/'asr_transcript.json',meta)
    for role,r in meta['roles'].items(): save(out/f'{role}_asr.json',r)
    words=[]
    for s in meta['segments']:
        for i,w in enumerate(s['words'],1):
            words.append(dict(word_id=f"{s['segment_id']}_word_{i:04d}",segment_id=s['segment_id'],speaker=s['speaker'],**w))
    words.sort(key=lambda w:(w['start_seconds'],w['end_seconds'],w['speaker'],w['word_id']))
    save(out/'asr_words.json',words)
    for name,items in [('asr_words.txt',words),('asr_transcript.txt',meta['segments'])]:
        with (out/name).open('x',encoding='utf-8') as f:
            f.write('\n'.join(f"[{x['start_seconds']:.3f}-{x['end_seconds']:.3f}] {x['speaker'].upper()}: {x['text']}" for x in items)+'\n')
    save(WORK/'speaker_scores.json',rows)
    summary=dict(pooled=pooled,scope='One development smoke case only',scorer_sha256=sha(ROOT/'src/evaluate_asr_development.py'),native_archive_sha256=sha(archive),conversion_script_sha256=sha(Path(__file__)),transcript_sha256=sha(out/'asr_transcript.json'),critical_phrase_accuracy='Not assessed')
    save(WORK/'comparison_summary.json',summary)
    print(json.dumps(summary,indent=2))
    print('Conversion and baseline reproduction: PASS')

if __name__=='__main__':
    main()
