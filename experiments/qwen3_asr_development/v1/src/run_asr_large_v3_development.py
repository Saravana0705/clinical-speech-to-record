"""Development benchmark: pinned large-v3 versus saved small.en baseline."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
import wave
from zipfile import ZipFile, ZIP_DEFLATED

CASES=()
REVISION='edaa852ec7e145841d8ffdb056a99866b5f0a478'
ROLES=('doctor','patient')
SMALL_REVISION='d1d751a5f8271d482d14ca55d9e2deeebbae577f'
DATASET_COMMIT='cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5'
SETTINGS=dict(language='en',task='transcribe',beam_size=5,temperature=0.0,vad_filter=True,
    vad_parameters={'min_silence_duration_ms':500},condition_on_previous_text=False,
    word_timestamps=True,initial_prompt=None)
PACKAGES={'faster-whisper':'1.2.1','ctranslate2':'4.8.2','huggingface-hub':'1.33.0','av':'18.1.1','jiwer':'4.0.0'}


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


def verify(root):
    global CASES
    m=read(root/'asr_development_manifest.json')
    cfg=read(root/'configs/asr_development_benchmark_v1.json')
    CASES=tuple(cfg['cases'])
    require(len(CASES)==len(set(CASES))==12 and list(CASES)==m['cases'],'Case inventory mismatch')
    require(m['dataset_commit']==DATASET_COMMIT and m['project_commit']=='da8c140f72fc632ce9fceaee5e1b1c9f61e42bc8','Input identity mismatch')
    require(cfg['settings']==SETTINGS and cfg['revision']==REVISION,'Configuration mismatch')
    expected={'src/evaluate_asr_development.py','configs/asr_development_benchmark_v1.json','baseline_scores.json'}
    for c in CASES:
        expected.update([f'references/{c}.json',f'baselines/{c}.json',*[f'audio/{c}_{r}.wav' for r in ROLES]])
    require(set(m['files'])==expected,'Unexpected file inventory')
    for name,meta in m['files'].items():
        p=root/name
        require(p.stat().st_size==meta['bytes'] and sha(p)==meta['sha256'],'Input mismatch: '+name)
    require(sha(root/'src/evaluate_asr_development.py')==cfg['scorer_sha256'],'Scorer mismatch')
    return m

def checkpoint(work,complete=False):
    work=Path(work);dest=work.parent/(work.name+('_COMPLETE.zip' if complete else '.zip'))
    if complete and dest.exists():raise FileExistsError('Preserve final archive: '+str(dest))
    # Intermediate checkpoint is deliberately refreshed; case outputs are never overwritten.
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(work))
    with ZipFile(dest) as z:require(z.testzip() is None,'Checkpoint integrity failed')
    return dest


def run_comparison(root,work):
    # Executed in a fresh subprocess after CUDA library paths have been set by the notebook.
    root,work=Path(root).resolve(),Path(work).resolve();manifest=verify(root)
    require(not work.exists(),'Preserve existing/partial work folder; do not rerun generation into it')
    actual_packages={n:version(n) for n in PACKAGES}
    require(actual_packages==PACKAGES,'ASR Python package versions do not match notebook pins')
    import ctranslate2
    require(ctranslate2.get_cuda_device_count()>0,'NVIDIA CUDA GPU required; no CPU fallback')
    require('float16' in ctranslate2.get_supported_compute_types('cuda',0),'GPU float16 unavailable')
    from faster_whisper import WhisperModel
    from huggingface_hub import HfApi,snapshot_download
    work.mkdir(parents=True)
    save(work/'input_manifest.json',manifest)
    # Resolve medium once, then use only that immutable revision in this comparison.
    large_revision=REVISION
    require(isinstance(large_revision,str) and len(large_revision)==40,'Missing immutable large-v3 revision')
    runtime=dict(python=platform.python_version(),platform=platform.platform(),packages=actual_packages,
        created_at_utc=now(),cuda_device_index=0,compute_type='float16',
        cuda_libraries={n:version(n) for n in ('nvidia-cublas-cu12','nvidia-cudnn-cu12')},
        nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),
        models={'large-v3':large_revision})
    runtime['runner_sha256']=sha(Path(__file__))
    save(work/'runtime.json',runtime)
    (work/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    all_scores=[]
    spec=importlib.util.spec_from_file_location('fixed_scoring',root/'src/evaluate_asr_development.py')
    scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoring)
    expected=read(root/'baseline_scores.json')['per_speaker']
    for case in CASES:
        ref,baseline=read(root/f'references/{case}.json'),read(root/f'baselines/{case}.json')
        for role in ROLES:
            r=scoring.score_speaker(case,role,ref,baseline)
            old=next(x for x in expected if x['case_id']==case and x['speaker']==role)
            require(all(r[k]==old[k] for k in ('reference_words','substitutions','deletions','insertions','normalized_reference','normalized_hypothesis')),'CPU baseline score reproduction failed')
            r['model']='small.en_cpu_int8_baseline';all_scores.append(r)
    checkpoint(work)
    for size,revision in runtime['models'].items():
        repo='Systran/faster-whisper-'+size
        print('Downloading pinned',size,revision,flush=True)
        path=Path(snapshot_download(repo_id=repo,revision=revision,
            allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.*','preprocessor_config.json']))
        require((path/'model.bin').is_file(),'Model weights missing')
        save(work/(size+'_model_lock.json'),dict(repo_id=repo,revision=revision,
            files={p.name:sha(p) for p in path.iterdir() if p.is_file()}))
        started=time.perf_counter()
        model=WhisperModel(str(path),device='cuda',device_index=0,compute_type='float16',cpu_threads=4,num_workers=1,local_files_only=True)
        load_seconds=time.perf_counter()-started
        require(model.model.device=='cuda' and model.model.compute_type=='float16','Model did not load on CUDA float16')
        for case in CASES:
            output=work/size/case;output.mkdir(parents=True)
            meta=dict(case_id=case,dataset_commit=DATASET_COMMIT,model=dict(repo_id=repo,revision=revision),
                device='cuda',compute_type='float16',transcription_settings=SETTINGS,model_load_seconds=load_seconds,
                experiment_id='large_v3_gpu_fp16_words_dev_v1',project_commit=manifest['project_commit'],speaker_role_source='audio_filename',condition='asr_separate_speakers',
                roles={},segments=[])
            for role in ROLES:
                wav=root/f'audio/{case}_{role}.wav'
                print('Transcribing',size,case,role,'on GPU 0',flush=True)
                started=time.perf_counter();segments,info=model.transcribe(str(wav),**SETTINGS)
                saved=[]
                for index,s in enumerate(segments,1):
                    words=[dict(start_seconds=w.start,end_seconds=w.end,text=w.word,probability=w.probability) for w in (s.words or [])]
                    require(not s.text.strip() or words,'Missing word timestamps')
                    saved.append(dict(segment_id=f'{case}_{role}_{index:04d}',speaker=role,start_seconds=s.start,
                        end_seconds=s.end,text=s.text,words=words,avg_logprob=s.avg_logprob,no_speech_prob=s.no_speech_prob))
                elapsed=time.perf_counter()-started
                with wave.open(str(wav),'rb') as w:duration=w.getnframes()/w.getframerate()
                result=dict(audio_sha256=sha(wav),audio_duration_seconds=duration,runtime_seconds=elapsed,
                    real_time_factor=elapsed/duration,duration_after_vad_seconds=info.duration_after_vad,segments=saved)
                save(output/(role+'_asr.json'),result);meta['roles'][role]=result;meta['segments'].extend(saved)
                checkpoint(work)
            meta['segments'].sort(key=lambda s:(s['start_seconds'],s['end_seconds'],s['speaker']))
            save(output/'asr_transcript.json',meta)
            words=[]
            for seg in meta['segments']:
                for i,w in enumerate(seg['words'],1):
                    words.append(dict(word_id=f"{seg['segment_id']}_word_{i:04d}",segment_id=seg['segment_id'],speaker=seg['speaker'],**w))
            words.sort(key=lambda w:(w['start_seconds'],w['end_seconds'],w['speaker'],w['word_id']))
            save(output/'asr_words.json',words)
            for name,items in [('asr_words.txt',words),('asr_transcript.txt',meta['segments'])]:
                (output/name).write_text('\n'.join(f"[{x['start_seconds']:.3f}-{x['end_seconds']:.3f}] {x['speaker'].upper()}: {x['text']}" for x in items)+'\n',encoding='utf-8')
            for role in ROLES:
                row=scoring.score_speaker(case,role,read(root/f'references/{case}.json'),meta)
                row['model']=size+'_gpu_float16';all_scores.append(row)
            save(work/'speaker_scores.json',all_scores);print('Checkpoint:',checkpoint(work),flush=True)
        del model;gc.collect()
    import jiwer
    pooled=[]
    for label in ('small.en_cpu_int8_baseline','large-v3_gpu_float16'):
        selected=[r for r in all_scores if r['model']==label]
        require(len(selected)==24,'Expected 24 speaker scores per model')
        totals={k:sum(r[k] for r in selected) for k in ('reference_words','substitutions','deletions','insertions')}
        character_scores=[jiwer.process_characters(r['normalized_reference'].replace(' ',''),r['normalized_hypothesis'].replace(' ','')) for r in selected]
        chars=sum(s.hits+s.substitutions+s.deletions for s in character_scores)
        pooled.append(dict(model=label,**totals,wer=sum(totals[k] for k in ('substitutions','deletions','insertions'))/totals['reference_words'],
            cer=sum(s.substitutions+s.deletions+s.insertions for s in character_scores)/chars))
    save(work/'comparison_summary.json',dict(pooled=pooled,scope='12 development cases only',
        causal_limit='Model, platform and precision differ; no isolated model-size effect',
        critical_phrase_accuracy='NOT AUTOMATICALLY ASSESSED; inspect source context and listening evidence'))
    save(work/'completion_manifest.json',dict(expected_case_runs=12,completed_case_runs=12,completed_at_utc=now(),
        transcripts={str(p.relative_to(work)):sha(p) for p in work.glob('*/*/asr_transcript.json')}))
    print('12 case runs completed. Run the final validation cell before downloading.',flush=True)


def finalize(root,work):
    root,work=Path(root).resolve(),Path(work).resolve();m=verify(root)
    require(read(work/'input_manifest.json')==m,'Run input manifest differs')
    runtime=read(work/'runtime.json')
    require(runtime['runner_sha256']==sha(Path(__file__)),'Runner changed')
    require(runtime['packages']==PACKAGES and runtime['compute_type']=='float16','Runtime lock mismatch')
    require(set(runtime['models'])=={'large-v3'},'Unexpected model set')
    spec=importlib.util.spec_from_file_location('verify_scoring',root/'src/evaluate_asr_development.py')
    scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoring)
    saved_scores=read(work/'speaker_scores.json');validated={}
    for size,revision in runtime['models'].items():
        lock=read(work/(size+'_model_lock.json'))
        require(lock['revision']==revision and 'model.bin' in lock['files'],'Missing model lock')
        for case in CASES:
            path=work/size/case/'asr_transcript.json';meta=read(path)
            require(meta['case_id']==case and meta['dataset_commit']==DATASET_COMMIT and meta['model']==dict(repo_id='Systran/faster-whisper-'+size,revision=revision),'Run identity mismatch')
            require(meta['device']=='cuda' and meta['compute_type']=='float16' and meta['transcription_settings']==SETTINGS,'Run settings/device mismatch')
            for role in ROLES:
                require(meta['roles'][role]==read(path.parent/(role+'_asr.json')),'Per-role checkpoint differs')
                require(meta['roles'][role]['audio_sha256']==sha(root/f'audio/{case}_{role}.wav'),'Run audio hash mismatch')
                row=scoring.score_speaker(case,role,read(root/f'references/{case}.json'),meta)
                old=next(r for r in saved_scores if r['model']==size+'_gpu_float16' and r['case_id']==case and r['speaker']==role)
                require(all(row[k]==old[k] for k in ('reference_words','substitutions','deletions','insertions','normalized_reference','normalized_hypothesis')),'Saved scores fail independent recheck')
            validated[str(path.relative_to(work))]=sha(path)
            print('PASS',size,case,flush=True)
    require(len(validated)==12 and len(saved_scores)==48,'Expected 12 complete case runs and 48 speaker scores')
    save(work/'final_validation.json',dict(validated_case_runs=12,transcript_hashes=validated,validated_at_utc=now(),
        meaning_and_critical_spans='NOT INDEPENDENTLY ASSESSED'))
    result=checkpoint(work,complete=True)
    print('12/12 technically validated. DOWNLOAD:',result,flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    
    r=sub.add_parser('run');r.add_argument('--bundle',type=Path,required=True);r.add_argument('--work',type=Path,required=True)
    f=sub.add_parser('finalize');f.add_argument('--bundle',type=Path,required=True);f.add_argument('--work',type=Path,required=True)
    args=p.parse_args()
    if args.action=='run':run_comparison(args.bundle,args.work)
    else:finalize(args.bundle,args.work)


if __name__=='__main__':main()
