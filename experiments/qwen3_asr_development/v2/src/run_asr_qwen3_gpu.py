"""Development-only Qwen inference and finalisation; uses validated CPU converter."""
import argparse, dataclasses, hashlib, json, os, sys, time, wave
from pathlib import Path
from importlib.metadata import version
from zipfile import ZipFile, ZIP_DEFLATED
import run_asr_qwen3_development as cpu
from run_asr_parakeet_development import atomic, setup, read, sha, require, ROLES
from run_asr_parakeet_development_v3 import baseline_cer


def duration(p):
    with wave.open(str(p),'rb') as f: return f.getnframes()/f.getframerate()


def serial(x):
    import numpy as np
    if x is None or isinstance(x,(str,int,float,bool)): return x
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,dict): return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [serial(v) for v in x]
    if dataclasses.is_dataclass(x): return serial(dataclasses.asdict(x))
    if hasattr(x,'model_dump'): return serial(x.model_dump())
    if hasattr(x,'__dict__'): return serial(vars(x))
    raise TypeError(type(x))


def identity(c,r,wav,e,cfg):
    return dict(case_id=c,role=r,model_id=e['model_id'],model_revision=e['revision'],experiment_id=e['experiment_id'],forced_aligner=cfg['forced_aligner'],settings=cfg['settings'],audio_sha256=sha(wav),audio_duration_seconds=duration(wav))


def validate(d,ident,lock,s,cfg):
    require(all(d.get(k)==v for k,v in ident.items()),'Checkpoint identity mismatch')
    require(d.get('run_identity')==lock,'Checkpoint run mismatch')
    require(d['inference_seconds']>0,'Invalid runtime')
    return cpu.convert(d,ident['case_id'],ident['role'],cfg['synthetic_gap_seconds'],s)


def main(a):
    m,s,rows=setup(a.bundle)
    require(abs(baseline_cer(rows)-0.08800226372382569)<1e-12,'Baseline CER mismatch')
    cfg=read(a.config); e=cfg['models'][0 if a.model=='1.7b' else 1]; work=a.work/e['experiment_id']
    specs=[(c,r,a.bundle/f'audio/{c}_{r}.wav') for c in m['cases'] for r in ROLES]
    specs.sort(key=lambda x:(-duration(x[2]),x[0],x[1]))
    static=dict(manifest_sha256=sha(a.bundle/'asr_development_manifest.json'),config_sha256=sha(a.config),source_sha256={p.name:sha(p) for p in [Path(__file__),Path(cpu.__file__),*[Path(__file__).parent/n for n in ('score_qwen3_asr_smoke.py','run_asr_parakeet_development.py','run_asr_parakeet_development_v3.py','run_asr_large_v3_development.py')]]},experiment=e)
    lp=work/'runtime.json'
    if a.action=='preflight':
        print('Baseline CER: PASS; longest:',specs[0],duration(specs[0][2]));return
    if a.action=='run':
        import torch
        from huggingface_hub import snapshot_download
        from qwen_asr import Qwen3ASRModel
        pins={'qwen-asr':'0.0.6','transformers':'4.57.6','accelerate':'1.12.0','huggingface-hub':'0.36.2','tokenizers':'0.22.2','torch':'2.11.0+cu130'}
        require(all(version(k)==v for k,v in pins.items()),'Package version mismatch')
        require(torch.cuda.is_available(),'CUDA required')
        lock=dict(static=static,packages=pins,gpu=torch.cuda.get_device_name(0))
        if lp.exists(): require(read(lp)==lock,'Run environment mismatch')
        else:
            require(not work.exists() or not any(work.iterdir()),'Unidentified work directory');atomic(lp,lock)
        model=None
        for c,r,wav in specs[:1] if a.longest_only else specs:
            ident=identity(c,r,wav,e,cfg); p=work/'native'/c/f'{r}.json'
            if p.exists(): validate(read(p),ident,lock,s,cfg);print('Reused',c,r,flush=True);continue
            raw_path=work/'native_unvalidated'/c/f'{r}.json'
            if raw_path.exists():
                d=read(raw_path)
                validate(d,ident,lock,s,cfg)
                atomic(p,d)
                print('Recovered native output',c,r,flush=True)
                continue
            if model is None:
                align=cfg['forced_aligner']; mp=snapshot_download(e['model_id'],revision=e['revision']); ap=snapshot_download(align['model_id'],revision=align['revision'])
                model=Qwen3ASRModel.from_pretrained(mp,dtype=torch.float16,device_map='cuda:0',forced_aligner=ap,forced_aligner_kwargs={'dtype':torch.float16,'device_map':'cuda:0'},max_inference_batch_size=1,max_new_tokens=4096)
            torch.cuda.synchronize(0);torch.cuda.reset_peak_memory_stats(0);start=time.perf_counter()
            with torch.inference_mode(): results=model.transcribe(audio=str(wav),language='English',context='',return_time_stamps=True)
            torch.cuda.synchronize(0);elapsed=time.perf_counter()-start
            require(len(results)==1,'Unexpected result count'); h=results[0]
            d=dict(**ident,run_identity=lock,inference_seconds=elapsed,real_time_factor=elapsed/ident['audio_duration_seconds'],peak_gpu_memory_gib=torch.cuda.max_memory_allocated(0)/1024**3,peak_reserved_gpu_memory_gib=torch.cuda.max_memory_reserved(0)/1024**3,native_result=dict(language=h.language,text=h.text,time_stamps=serial(h.time_stamps)))
            raw_path=work/'native_unvalidated'/c/f'{r}.json'
            atomic(raw_path,d)
            try:
                validate(d,ident,lock,s,cfg)
            except Exception as exc:
                atomic(raw_path.with_suffix('.error.json'),dict(case_id=c,role=r,error_type=type(exc).__name__,error=str(exc),native_sha256=sha(raw_path)))
                raise
            atomic(p,d)
            print('Validated',c,r,elapsed,flush=True)
        return
    lock=read(lp);require(lock['static']==static,'Run identity mismatch')
    for c in m['cases']:
        roles={};out=work/c
        for r in ROLES:
            wav=a.bundle/f'audio/{c}_{r}.wav';d=read(work/'native'/c/f'{r}.json');roles[r]=validate(d,identity(c,r,wav,e,cfg),lock,s,cfg);atomic(out/f'{r}_asr.json',roles[r])
        segs=sorted([seg for role in roles.values() for seg in role['segments']],key=lambda x:(x['start_seconds'],x['end_seconds'],x['speaker']))
        meta=dict(case_id=c,dataset_commit=m['dataset_commit'],project_commit=m['project_commit'],model=dict(repo_id=e['model_id'],revision=e['revision']),experiment_id=e['experiment_id'],device='cuda',compute_type='float16',speaker_role_source='audio_filename',condition='asr_separate_speakers',transcription_settings=cfg['settings'],roles=roles,segments=segs)
        atomic(out/'asr_transcript.json',meta)
        words=sorted([dict(word_id=f"{seg['segment_id']}_word_{i:04d}",segment_id=seg['segment_id'],speaker=seg['speaker'],**w) for seg in segs for i,w in enumerate(seg['words'],1)],key=lambda x:(x['start_seconds'],x['end_seconds'],x['speaker'],x['word_id']))
        atomic(out/'asr_words.json',words)
        for name,items in [('asr_words.txt',words),('asr_transcript.txt',segs)]: (out/name).write_text('\n'.join(f"[{x['start_seconds']:.3f}-{x['end_seconds']:.3f}] {x['speaker'].upper()}: {x['text']}" for x in items)+'\n',encoding='utf-8')
        for r in ROLES: rows.append(dict(s.score_speaker(c,r,read(a.bundle/f'references/{c}.json'),meta),model=e['experiment_id']))
    pooled=[]
    for label in ('small.en_cpu_int8_baseline',e['experiment_id']):
        rr=[r for r in rows if r['model']==label];require(len(rr)==24,'Speaker count mismatch');p=s.pooled(rr);require(p['reference_words']==9893,'Reference count mismatch');pooled.append(dict(model=label,**p,cer=baseline_cer(rr)))
    atomic(work/'speaker_scores.json',rows);atomic(work/'comparison_summary.json',dict(pooled=pooled,scope='12 development cases',critical_phrase_accuracy='Not assessed'))
    atomic(work/'completion_manifest.json',dict(completed_case_runs=12,transcripts={str(p.relative_to(work)):sha(p) for p in work.glob('*/asr_transcript.json')}))
    dest=work.parent/(work.name+'_COMPLETE.zip');require(not dest.exists(),'Archive exists');tmp=dest.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file() and p.suffix not in ('.wav','.tmp'):z.write(p,p.relative_to(work))
    with ZipFile(tmp) as z:require(z.testzip() is None,'ZIP integrity failure')
    os.replace(tmp,dest);print(json.dumps(pooled,indent=2));print(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','run','finalize']);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--model',choices=['1.7b','0.6b'],required=True);p.add_argument('--longest-only',action='store_true');main(p.parse_args())
