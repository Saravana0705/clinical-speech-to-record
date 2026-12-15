"""Export only the frozen 12 development cases; no reserved audio."""
import argparse, hashlib, json, subprocess, wave
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(path,data):Path(path).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    cfg=read(root/'configs/asr_development_benchmark_v1.json')
    split=read(root/'configs/primock57_split_v1.json')
    cases=cfg['cases']
    require(len(cases)==len(set(cases))==12 and set(cases)==set(split['development']) and not set(cases)&set(split['evaluation_reserved']) and len(split['evaluation_reserved'])==45,'Split mismatch')
    require(cfg['dataset_commit']==split['dataset_commit'],'Dataset revision mismatch')
    require(not subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=no'],text=True).strip(),'Commit tracked changes first')
    files={}
    def add(rel,path):
        require(path.is_file() and not path.is_symlink(),'Missing/unsafe file: '+str(path))
        files[rel]=path
    scorer=root/'src/evaluate_asr_development.py'
    require(hashlib.sha256(scorer.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==cfg['scorer_sha256'],'Scorer changed')
    add('src/evaluate_asr_development.py',scorer)
    add('configs/asr_development_benchmark_v1.json',root/'configs/asr_development_benchmark_v1.json')
    report=root/'results/evaluation/asr_development_clear_intervals_spelling_v2/development_wer_report.json'
    scores=read(report)
    require(scores['policy']['policy_id']=='clear_intervals_spelling_v2' and scores['jiwer_version']=='4.0.0','Scoring policy mismatch')
    rows=scores['per_speaker']
    require(len(rows)==24 and {(r['case_id'],r['speaker']) for r in rows}=={(c,r) for c in cases for r in ('doctor','patient')},'Baseline scope mismatch')
    add('baseline_scores.json',report)
    for case in cases:
        ref=root/f'data/processed/primock57/{"pilot" if case in split["pilot"] else "development"}/{case}_reference_transcript.json'
        baseline=root/f'results/asr/small_en_cpu_int8_words_v2/{case}/asr_transcript.json'
        meta=read(baseline)
        require(meta['case_id']==case and meta['dataset_commit']==cfg['dataset_commit'],'Baseline identity mismatch')
        add(f'references/{case}.json',ref)
        add(f'baselines/{case}.json',baseline)
        for role in ('doctor','patient'):
            wav=root/f'data/raw/primock57/audio/{case}_{role}.wav'
            require(sha(wav)==meta['roles'][role]['audio_sha256'],'Audio hash mismatch')
            with wave.open(str(wav),'rb') as w:
                require((w.getframerate(),w.getsampwidth(),w.getnchannels())==(16000,2,1),'WAV format mismatch')
            add(f'audio/{case}_{role}.wav',wav)
    manifest=dict(format='asr_development_bundle_v1',cases=cases,dataset_commit=cfg['dataset_commit'],project_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),created_at_utc=now(),files={n:dict(sha256=sha(f),bytes=f.stat().st_size) for n,f in files.items()})
    with ZipFile(args.output,'x',ZIP_DEFLATED) as out:
        for n,f in files.items():out.write(f,n)
        out.writestr('asr_development_manifest.json',json.dumps(manifest,indent=2))
    with ZipFile(args.output) as out:
        require(out.testzip() is None,'ZIP integrity failed')
    print('PASS: 12 development cases, 24 WAVs, 12 references, 12 baselines; no reserved audio')
    print('Archive:',args.output.resolve())
    print('SHA256:',sha(args.output))

if __name__=='__main__':main()
