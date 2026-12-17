"""Convert and score the preserved Qwen smoke runs; no inference."""
import hashlib
import json
from pathlib import Path
import math
from importlib.metadata import version
import jiwer
import evaluate_asr_development as scorer

ROOT = Path(__file__).resolve().parents[1]
CASE = 'day1_consultation08'
WORK = ROOT / 'results/asr/qwen3_asr_smoke_v1'
ARCHIVE = ROOT / 'results/asr/archives/qwen3_asr_smoke_v1_NATIVE.zip'
ARCHIVE_HASH = '33b1cc11806e02bea0e51d995fd0295c929808d493286db01ca0f45898904557'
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

def reconcile(text, items):
    # Match the entire alphanumeric stream before assigning original text spans.
    positions = [i for i,c in enumerate(text) if c.isalnum()]
    key = lambda t: ''.join(c.lower() for c in t if c.isalnum())
    keys = [key(w['text']) for w in items]
    require(all(keys) and key(text) == ''.join(keys), 'Alignment text mismatch')
    require(len(positions) == sum(map(len, keys)), 'Unsupported character mapping')
    words=[]; offset=0; left=0
    for w,k in zip(items,keys):
        offset += len(k)
        right = positions[offset] if offset < len(positions) else len(text)
        words.append(dict(text=text[left:right].strip(), start_seconds=w['start_time'], end_seconds=w['end_time']))
        left=right
    require(scorer.normalize(' '.join(w['text'] for w in words)) == scorer.normalize(text), 'Normalized transcript changed')
    return words


def evaluate(entry, config, manifest, refpath, basepath):
    EXP=entry['experiment_id']
    destination=ROOT/'results/asr'/EXP
    require(not destination.exists(), f'Output already exists: {destination}')
    meta=dict(case_id=CASE,dataset_commit=manifest['dataset_commit'],project_commit=manifest['project_commit'],model=dict(repo_id=entry['model_id'],revision=entry['revision'],forced_aligner=config['forced_aligner']),experiment_id=EXP,device='cuda',compute_type='float16',speaker_role_source='audio_filename',condition='asr_separate_speakers',transcription_settings=config['settings'],segment_source='synthetic_single_segment_per_speaker_for_scoring_only',roles={},segments=[])
    for role in ['doctor','patient']:
        d=read(WORK/EXP/f'{role}_native.json')
        require((d['case_id'],d['role'],d['model_id'],d['model_revision'],d['experiment_id'])==(CASE,role,entry['model_id'],entry['revision'],EXP),'Native metadata mismatch')
        require(d['settings']==config['settings'] and d['forced_aligner']==config['forced_aligner'],'Settings mismatch')
        duration=d['audio_duration_seconds']
        require(duration==466.2,'Unexpected duration')
        wav=ROOT/f'data/raw/primock57/audio/{CASE}_{role}.wav'
        require(sha(wav)==d['audio_sha256']==manifest['files'][f'audio/{CASE}_{role}.wav']['sha256'],'Audio hash mismatch')
        native=d['native_result']; items=native['time_stamps']['items']
        words=reconcile(native['text'],items)
        for w in words: scorer.check_time(w['start_seconds'],w['end_seconds'],duration)
        require(all(a['end_seconds']<=b['start_seconds'] for a,b in zip(words,words[1:])), 'Timestamp order mismatch')
        segment=dict(segment_id=f'{CASE}_{role}_0001',speaker=role,start_seconds=words[0]['start_seconds'],end_seconds=words[-1]['end_seconds'],text=native['text'],words=words)
        meta['roles'][role]=dict(audio_sha256=sha(wav),audio_duration_seconds=duration,runtime_seconds=d['inference_seconds'],real_time_factor=d['real_time_factor'],peak_gpu_memory_gib=d['peak_gpu_memory_gib'],segments=[segment])
        meta['segments'].append(segment)
        print(EXP,role,'reconciliation PASS',len(words),'items')
    meta['segments'].sort(key=lambda s:(s['start_seconds'],s['end_seconds'],s['speaker']))
    destination.mkdir()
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
    out=destination/CASE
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
    save(destination/'speaker_scores.json',rows)
    summary=dict(pooled=pooled,scope='One development smoke case only',scorer_sha256=sha(ROOT/'src/evaluate_asr_development.py'),native_archive_sha256=sha(ARCHIVE),conversion_script_sha256=sha(Path(__file__)),transcript_sha256=sha(out/'asr_transcript.json'),critical_phrase_accuracy='Not assessed')
    save(destination/'comparison_summary.json',summary)
    print(json.dumps(summary,indent=2))
    print('Conversion and baseline reproduction: PASS')
    return pooled[1]


def main():
    import zipfile
    require(version('jiwer')=='4.0.0','Unexpected jiwer version')
    require(sha(ARCHIVE)==ARCHIVE_HASH,'Archive hash mismatch')
    with zipfile.ZipFile(ARCHIVE) as z:
        require(z.testzip() is None,'Corrupt archive')
        for name in z.namelist():
            require(z.read(name)==(WORK/name).read_bytes(),f'Extracted file mismatch: {name}')
    manifest=read(WORK/'input_manifest.json')
    config=read(WORK/'model_config.json')
    require(manifest['cases']==[CASE] and manifest['dataset_commit']==scorer.DATASET_COMMIT and CASE in scorer.DEVELOPMENT,'Unexpected selection')
    refpath=scorer.reference_path(ROOT,CASE); basepath=scorer.asr_path(ROOT,CASE)
    for path,key in [(refpath,f'references/{CASE}.json'),(basepath,f'baselines/{CASE}.json'),(ROOT/'src/evaluate_asr_development.py','src/evaluate_asr_development.py')]:
        require(sha(path)==manifest['files'][key]['sha256'],f'Hash mismatch: {path}')
    for entry in config['models']:
        require(not (ROOT/'results/asr'/entry['experiment_id']).exists(),'Output directory already exists; preserve it before rerunning')
    results=[evaluate(e,config,manifest,refpath,basepath) for e in config['models']]
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
