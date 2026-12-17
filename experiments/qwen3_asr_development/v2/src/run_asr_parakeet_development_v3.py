"""Chunked Parakeet development benchmark; CPU orchestration, isolated GPU workers."""
import argparse, json, os, sys, subprocess, time, wave, math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import run_asr_parakeet_development as base
import run_asr_large_v3_development as common
MODEL, REV = base.MODEL, base.REV
EXP = 'parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3'
SETTINGS = dict(batch_size=1,timestamps=True,external_chunking=True,num_workers=0,core_seconds=180,context_seconds=10,execution_mode='isolated_subprocess_per_chunk')
read,sha,require,atomic,ROLES = base.read,base.sha,base.require,base.atomic,base.ROLES
WORKER=Path(__file__).with_name('run_parakeet_chunk_worker_v3.py')

def plan(frames,rate):
    require(frames>0 and rate>0,'Invalid audio dimensions')
    return [(max(0,a-10*rate),min(frames,b+10*rate),a,b) for a in range(0,frames,180*rate) for b in [min(frames,a+180*rate)]]

def make_chunks(root,work,m):
    specs=[]
    for c in m['cases']:
        for r in ROLES:
            source=root/f'audio/{c}_{r}.wav'; digest=sha(source)
            with wave.open(str(source),'rb') as f:
                rate=f.getframerate(); frames=f.getnframes(); params=f.getparams()
                for i,(a,b,lo,hi) in enumerate(plan(frames,rate),1):
                    rel=f'chunks/{c}/{r}_{i:02d}.wav'; p=work/rel;p.parent.mkdir(parents=True,exist_ok=True)
                    f.setpos(a); data=f.readframes(b-a)
                    if p.exists():
                        with wave.open(str(p),'rb') as old:
                            require(old.getparams()[:4]==(params.nchannels,params.sampwidth,rate,b-a) and old.readframes(b-a)==data,'Existing chunk differs from source')
                    else:
                        with wave.open(str(p),'wb') as out:out.setparams(params);out.writeframes(data)
                    specs.append(dict(case_id=c,role=r,chunk_id=i,file=rel,audio_start=a/rate,audio_end=b/rate,core_start=lo/rate,core_end=hi/rate,duration_seconds=(b-a)/rate,recording_duration_seconds=frames/rate,is_last_chunk=hi==frames,source_sha256=digest,chunk_sha256=sha(p)))
    return specs

def validate(d,spec):
    require(all(d.get(k)==v for k,v in spec.items()),'Chunk identity mismatch')
    require((d['model_id'],d['model_revision'],d['precision'])==(MODEL,REV,'float32'),'Model identity mismatch')
    for k in ('inference_seconds','model_load_seconds','peak_gpu_memory_gib','peak_reserved_gpu_memory_gib'):
        require(math.isfinite(d[k]) and d[k]>=0,'Invalid runtime metric')
    words=d['timestamps']['word']; segments=d['timestamps']['segment']; assigned=[]
    require(' '.join(w['word'] for w in words).split()==d['text'].split(),'Native word text mismatch')
    for w in words:
        require(0<=w['start']<=w['end']<=spec['duration_seconds'],'Invalid word timestamp')
    require(all(a['start']<=b['start'] for a,b in zip(words,words[1:])),'Nonmonotonic native words')
    for seg in segments:
        require(0<=seg['start']<=seg['end']<=spec['duration_seconds'],'Invalid segment timestamp')
        indices=[i for i,w in enumerate(words) if seg['start_offset']<=w['start_offset'] and w['end_offset']<=seg['end_offset']]
        require(' '.join(words[i]['word'] for i in indices).split()==seg['segment'].split(),'Native segment text mismatch');assigned.extend(indices)
    require(assigned==list(range(len(words))),'Native segment assignment mismatch')

def reconstruct(items,c,r):
    saved=[]; total=0; elapsed=0; processed=0; peak=0; load=0; wall=0
    for spec,d in items:
        validate(d,spec); words=d['timestamps']['word'];total+=len(words);elapsed+=d['inference_seconds'];processed+=spec['duration_seconds'];peak=max(peak,d['peak_gpu_memory_gib']);load+=d['model_load_seconds'];wall+=d['subprocess_wall_seconds']
        for seg in d['timestamps']['segment']:
            ws=[]
            for w in words:
                if not(seg['start_offset']<=w['start_offset'] and w['end_offset']<=seg['end_offset']):continue
                a=round(w['start']+spec['audio_start'],6);b=round(w['end']+spec['audio_start'],6);mid=(a+b)/2
                if spec['core_start']<=mid and (mid<spec['core_end'] or spec['is_last_chunk'] and mid==spec['core_end']):ws.append(dict(text=w['word'],start_seconds=a,end_seconds=b))
            if ws:saved.append(dict(segment_id=f'{c}_{r}_{len(saved)+1:04d}',speaker=r,start_seconds=ws[0]['start_seconds'],end_seconds=max(w['end_seconds'] for w in ws),text=' '.join(w['text'] for w in ws),words=ws))
    flat=[w for seg in saved for w in seg['words']];duration=items[0][0]['recording_duration_seconds']
    require(all(0<=w['start_seconds']<=w['end_seconds']<=duration for w in flat),'Global timestamp invalid')
    require(all(a['start_seconds']<=b['start_seconds'] for a,b in zip(flat,flat[1:])),'Global starts nonmonotonic')
    return dict(audio_sha256=items[0][0]['source_sha256'],audio_duration_seconds=duration,runtime_seconds=elapsed,real_time_factor=elapsed/duration,processed_audio_seconds=processed,processed_audio_rtf=elapsed/processed,model_load_seconds=load,subprocess_wall_seconds=wall,peak_gpu_memory_gib=peak,native_words=total,retained_words=len(flat),overlapping_word_pairs=sum(a['end_seconds']>b['start_seconds'] for a,b in zip(flat,flat[1:])),zero_duration_words=sum(w['start_seconds']==w['end_seconds'] for w in flat),segments=saved)

def identity(m):
    return dict(input_manifest=m,runner_sha256=sha(Path(__file__)),helper_sha256=sha(Path(common.__file__)),base_sha256=sha(Path(base.__file__)),worker_sha256=sha(WORKER),settings=SETTINGS,model=MODEL,revision=REV)

def prepare(root,work,m):
    lock=work/'runtime.json'; expected=identity(m)
    if lock.exists():require(read(lock)==expected,'Resume identity mismatch')
    else:
        require(not work.exists() or not any(work.iterdir()),'Unidentified work directory');atomic(lock,expected)
    specs=make_chunks(root,work,m);p=work/'chunk_manifest.json'
    if p.exists():require(read(p)==specs,'Chunk manifest mismatch')
    else:atomic(p,specs)
    print('Prepared',len(specs),'chunks',flush=True);return specs

def checkpoint(work,spec):return work/'native'/spec['case_id']/f"{spec['role']}_{spec['chunk_id']:02d}.json"

def checked_checkpoint(work,spec):
    d=read(checkpoint(work,spec));validate(d,spec)
    require((work/'worker_environment.json').is_file(),'Missing worker environment lock')
    require(d['environment']==read(work/'worker_environment.json'),'Checkpoint environment mismatch')
    require(len(d['environment']['weights_sha256'])==64,'Missing weights hash')
    require(math.isfinite(d['subprocess_wall_seconds']) and d['subprocess_wall_seconds']>=0,'Invalid wall time')
    return d

def baseline_cer(rows):
    import jiwer
    cc=[jiwer.process_characters(''.join(r['normalized_reference'].split()),''.join(r['normalized_hypothesis'].split())) for r in rows]
    return sum(x.substitutions+x.deletions+x.insertions for x in cc)/sum(x.hits+x.substitutions+x.deletions for x in cc)

def run(root,work,m):
    specs=prepare(root,work,m)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
    for spec in specs:
        p=checkpoint(work,spec)
        if p.exists():checked_checkpoint(work,spec);print('Resume:',p.name,flush=True);continue
        p.parent.mkdir(parents=True,exist_ok=True); pending=p.with_suffix('.pending.json'); request=p.with_suffix('.request.json');atomic(request,spec)
        if pending.exists():pending.unlink()
        log=p.with_suffix(f'.{time.time_ns()}.log');start=time.perf_counter()
        with log.open('w',encoding='utf-8') as f:
            proc=subprocess.run([sys.executable,str(WORKER),str(work/spec['file']),str(request),str(pending)],env=env,stdout=f,stderr=subprocess.STDOUT)
        require(proc.returncode==0,f'Worker failed; see {log}')
        d=read(pending);d['subprocess_wall_seconds']=time.perf_counter()-start;validate(d,spec)
        runtime=work/'worker_environment.json'; evidence=d['environment']
        if runtime.exists():require(read(runtime)==evidence,'Worker environment changed')
        else:atomic(runtime,evidence)
        atomic(p,d);pending.unlink();print('Validated:',p,flush=True)

def role_result(work,c,r):
    specs=[s for s in read(work/'chunk_manifest.json') if s['case_id']==c and s['role']==r]
    require(bool(specs),'Missing role chunks')
    return reconstruct([(s,checked_checkpoint(work,s)) for s in specs],c,r)

def finalize(root,work,m,s,rows):
    import jiwer
    prepare(root,work,m)
    lock=read(work/'runtime.json')
    require(lock['input_manifest']==m and lock['runner_sha256']==sha(Path(__file__)) and lock['helper_sha256']==sha(Path(common.__file__)),'Run identity mismatch')
    for c in m['cases']:
        out=work/c
        meta=dict(case_id=c,dataset_commit=m['dataset_commit'],project_commit=m['project_commit'],model=dict(repo_id=MODEL,revision=REV),experiment_id=EXP,device='cuda',compute_type='float32',speaker_role_source='audio_filename',condition='asr_separate_speakers',transcription_settings=SETTINGS,roles={},segments=[])
        for r in ROLES:
            result=role_result(work,c,r)
            meta['roles'][r]=result;meta['segments'].extend(result['segments']);atomic(out/f'{r}_asr.json',result)
        meta['segments'].sort(key=lambda x:(x['start_seconds'],x['end_seconds'],x['speaker']))
        atomic(out/'asr_transcript.json',meta)
        words=[dict(word_id=f"{seg['segment_id']}_word_{i:04d}",segment_id=seg['segment_id'],speaker=seg['speaker'],**w) for seg in meta['segments'] for i,w in enumerate(seg['words'],1)]
        words.sort(key=lambda w:(w['start_seconds'],w['end_seconds'],w['speaker'],w['word_id']))
        atomic(out/'asr_words.json',words)
        for name,items in [('asr_words.txt',words),('asr_transcript.txt',meta['segments'])]:
            (out/name).write_text('\n'.join(f"[{x['start_seconds']:.3f}-{x['end_seconds']:.3f}] {x['speaker'].upper()}: {x['text']}" for x in items)+'\n',encoding='utf-8')
        for r in ROLES: rows.append(dict(s.score_speaker(c,r,read(root/f'references/{c}.json'),meta),model=EXP))
    pooled=[]
    for label in ('small.en_cpu_int8_baseline',EXP):
        rr=[r for r in rows if r['model']==label];require(len(rr)==24,'Speaker count mismatch')
        p=s.pooled(rr);cc=[jiwer.process_characters(r['normalized_reference'].replace(' ',''),r['normalized_hypothesis'].replace(' ','')) for r in rr]
        p['cer']=baseline_cer(rr)
        pooled.append(dict(model=label,**p))
    require(pooled[0]['reference_words']==pooled[1]['reference_words']==9893,'Reference count mismatch')
    atomic(work/'speaker_scores.json',rows);atomic(work/'comparison_summary.json',dict(pooled=pooled,scope='12 development cases',critical_phrase_accuracy='Not assessed'))
    atomic(work/'completion_manifest.json',dict(completed_case_runs=12,transcripts={str(p.relative_to(work)):sha(p) for p in work.glob('*/asr_transcript.json')}))
    dest=work.parent/(work.name+'_COMPLETE.zip');require(not dest.exists(),'Final archive exists')
    tmp=dest.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file() and p.suffix!='.wav': z.write(p,p.relative_to(work))
    with ZipFile(tmp) as z:require(z.testzip() is None,'ZIP integrity failure')
    os.replace(tmp,dest);print(json.dumps(pooled,indent=2));print('DOWNLOAD:',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','prepare','run','finalize']);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
    m,s,rows=base.setup(a.bundle)
    require(abs(baseline_cer(rows)-0.08800226372382569)<1e-12,'Baseline CER reproduction failed')
    print('Baseline CER reproduction: PASS',flush=True)
    if a.action=='prepare':prepare(a.bundle,a.work,m)
    elif a.action=='run':run(a.bundle,a.work,m)
    elif a.action=='finalize':finalize(a.bundle,a.work,m,s,rows)
