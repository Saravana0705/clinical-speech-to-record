"""Development-only Qwen 0.6B external chunking; preserve raw checkpoints."""
import argparse, json, math, tempfile, wave, time, os
from pathlib import Path
from importlib.metadata import version
from zipfile import ZipFile, ZIP_DEFLATED
import run_asr_qwen3_development as cpu
from run_asr_qwen3_gpu import serial
from run_asr_parakeet_development import setup, atomic, read, sha, require, ROLES
from run_asr_parakeet_development_v3 import baseline_cer
PINS={'qwen-asr':'0.0.6','transformers':'4.57.6','accelerate':'1.12.0','huggingface-hub':'0.36.2','tokenizers':'0.22.2','torch':'2.11.0+cu130'}
def plan(wav):
    with wave.open(str(wav),'rb') as f:
        rate=f.getframerate(); total=f.getnframes()
    return [dict(chunk_id=i,core_start=a/rate,core_end=min(a+180*rate,total)/rate,input_start=max(0,a-10*rate)/rate,input_end=min(total,a+190*rate)/rate) for i,a in enumerate(range(0,total,180*rate))]
def cut(wav,c,p):
    with wave.open(str(wav),'rb') as f:
        rate=f.getframerate(); params=f.getparams(); f.setpos(round(c['input_start']*rate)); frames=f.readframes(round(c['input_end']*rate)-round(c['input_start']*rate))
    with wave.open(str(p),'wb') as f: f.setparams(params); f.writeframes(frames)
def reconstruct(records, duration, scorer):
    kept=[]; dropped=[]; merges=[]
    for i,d in enumerate(records):
        c=d['chunk']; n=d['native_result']; items=n['time_stamps']['items']; local=c['input_end']-c['input_start']
        for w in items: scorer.check_time(w['start_time'],w['end_time'],local)
        require(all(a['start_time']<=b['start_time'] for a,b in zip(items,items[1:])), 'Native nonmonotonic timestamps')
        words,events=cpu.reconcile_development(n['text'],items); merges.extend(dict(chunk_id=i,**e) for e in events)
        for w in words: scorer.check_time(w['start_seconds'],w['end_seconds'],local)
        require(all(a['start_seconds']<=b['start_seconds'] for a,b in zip(words,words[1:])), 'Converted nonmonotonic timestamps')
        for w in words:
            a=w['start_seconds']+c['input_start']; b=w['end_seconds']+c['input_start']; mid=(a+b)/2
            entry=dict(text=w['text'],start_seconds=a,end_seconds=b,source_chunk=i)
            (kept if c['core_start']<=mid and (mid<c['core_end'] or (i==len(records)-1 and mid==c['core_end'])) else dropped).append(entry)
    for w in kept: scorer.check_time(w['start_seconds'],w['end_seconds'],duration)
    require(all(a['start_seconds']<=b['start_seconds'] for a,b in zip(kept,kept[1:])), 'Global nonmonotonic timestamps')
    return kept,dropped,merges

def main(a):
    m,s,rows=setup(a.bundle); require(abs(baseline_cer(rows)-0.08800226372382569)<1e-12,'Baseline CER mismatch')
    cfg=read(a.config); e=cfg['models'][1]; work=a.work/e['experiment_id']; specs=[(c,r,a.bundle/f'audio/{c}_{r}.wav') for c in m['cases'] for r in ROLES]; specs.sort(key=lambda x:(-plan(x[2])[-1]['core_end'],x[0],x[1]))
    static=dict(config_sha256=sha(a.config),manifest_sha256=sha(a.bundle/'asr_development_manifest.json'),source_sha256={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
    print('Recordings:',len(specs),'Chunks:',sum(len(plan(w)) for _,_,w in specs))
    if a.action=='preflight': return
    lp=work/'runtime.json'; model=None
    if a.action=='run':
        import torch
        from huggingface_hub import snapshot_download
        from qwen_asr import Qwen3ASRModel
        require(all(version(k)==v for k,v in PINS.items()) and torch.cuda.is_available(),'Runtime mismatch')
        lock=dict(static=static,packages=PINS,gpu=torch.cuda.get_device_name(0))
        if lp.exists(): require(read(lp)==lock,'Resume identity mismatch')
        else: require(not work.exists() or not any(work.iterdir()),'Unidentified work'); atomic(lp,lock)
    else:
        lock=read(lp); require(lock['static']==static,'Source identity mismatch')
    roles_by_case={}
    for c,r,wav in specs:
        records=[]; chunks=plan(wav); duration=chunks[-1]['core_end']; audio_sha=sha(wav)
        for ch in chunks:
            p=work/'native'/c/r/f"chunk_{ch['chunk_id']:02d}.json"
            ident=dict(case_id=c,role=r,chunk=ch,audio_sha256=audio_sha,run_identity=lock)
            if p.exists():
                d=read(p); require(all(d.get(k)==v for k,v in ident.items()),'Checkpoint mismatch')
            else:
                require(a.action=='run','Missing checkpoint')
                if model is None:
                    align=cfg['forced_aligner']; mp=snapshot_download(e['model_id'],revision=e['revision']); ap=snapshot_download(align['model_id'],revision=align['revision'])
                    model=Qwen3ASRModel.from_pretrained(mp,dtype=torch.float16,device_map='cuda:0',forced_aligner=ap,forced_aligner_kwargs={'dtype':torch.float16,'device_map':'cuda:0'},max_inference_batch_size=1,max_new_tokens=4096)
                with tempfile.TemporaryDirectory() as td:
                    tmp=Path(td)/'chunk.wav'; cut(wav,ch,tmp); chunk_sha=sha(tmp); torch.cuda.synchronize(0); torch.cuda.reset_peak_memory_stats(0); start=time.perf_counter()
                    with torch.inference_mode(): results=model.transcribe(audio=str(tmp),language='English',context='',return_time_stamps=True)
                    torch.cuda.synchronize(0); elapsed=time.perf_counter()-start; require(len(results)==1,'Result count'); h=results[0]
                    d=dict(**ident,chunk_sha256=chunk_sha,inference_seconds=elapsed,peak_gpu_memory_gib=torch.cuda.max_memory_allocated(0)/1024**3,native_result=dict(language=h.language,text=h.text,time_stamps=serial(h.time_stamps)))
                    atomic(p,d)
            require(math.isfinite(d['inference_seconds']) and d['inference_seconds']>0,'Invalid runtime')
            records.append(d); print(c,r,ch['chunk_id'],'preserved',flush=True)
        try: words,dropped,merges=reconstruct(records,duration,s)
        except Exception as exc:
            atomic(work/'failures'/c/f'{r}.json',dict(error=str(exc),native_hashes=[sha(work/'native'/c/r/f"chunk_{ch['chunk_id']:02d}.json") for ch in chunks])); raise
        groups=[]
        for w in words:
            if not groups or w['start_seconds']-groups[-1][-1]['end_seconds']>cfg['synthetic_gap_seconds']: groups.append([])
            groups[-1].append(w)
        segs=[dict(segment_id=f'{c}_{r}_{i:04d}',speaker=r,start_seconds=g[0]['start_seconds'],end_seconds=max(w['end_seconds'] for w in g),text=' '.join(w['text'] for w in g),words=g) for i,g in enumerate(groups,1)]
        elapsed=sum(d['inference_seconds'] for d in records)
        role=dict(audio_sha256=audio_sha,audio_duration_seconds=duration,runtime_seconds=elapsed,real_time_factor=elapsed/duration,peak_gpu_memory_gib=max(d['peak_gpu_memory_gib'] for d in records),segments=segs,reconciliation_merge_events=merges,zero_duration_words=sum(w['start_seconds']==w['end_seconds'] for w in words),overlapping_word_pairs=sum(x['end_seconds']>y['start_seconds'] for x,y in zip(words,words[1:])),chunk_count=len(chunks),processed_audio_seconds=sum(ch['input_end']-ch['input_start'] for ch in chunks),excluded_overlap_words=dropped)
        atomic(work/c/f'{r}_asr.json',role); roles_by_case.setdefault(c,{})[r]=role
    if a.action=='run': print('All recordings reconstructed: PASS'); return
    for c,roles in roles_by_case.items():
        out=work/c; segs=sorted([seg for role in roles.values() for seg in role['segments']],key=lambda x:(x['start_seconds'],x['end_seconds'],x['speaker']))
        meta=dict(case_id=c,dataset_commit=m['dataset_commit'],project_commit=m['project_commit'],model=dict(repo_id=e['model_id'],revision=e['revision']),experiment_id=e['experiment_id'],device='cuda',compute_type='float16',speaker_role_source='audio_filename',condition='asr_separate_speakers',transcription_settings=cfg['settings'],roles=roles,segments=segs)
        atomic(out/'asr_transcript.json',meta)
        words=sorted([dict(word_id=f"{seg['segment_id']}_word_{i:04d}",segment_id=seg['segment_id'],speaker=seg['speaker'],**w) for seg in segs for i,w in enumerate(seg['words'],1)],key=lambda x:(x['start_seconds'],x['end_seconds'],x['speaker'],x['word_id']))
        atomic(out/'asr_words.json',words)
        for name,items in [('asr_words.txt',words),('asr_transcript.txt',segs)]: (out/name).write_text('\n'.join(f"[{x['start_seconds']:.3f}-{x['end_seconds']:.3f}] {x['speaker'].upper()}: {x['text']}" for x in items)+'\n',encoding='utf-8')
        for r in ROLES: rows.append(dict(s.score_speaker(c,r,read(a.bundle/f'references/{c}.json'),meta),model=e['experiment_id']))
    pooled=[]
    for label in ('small.en_cpu_int8_baseline',e['experiment_id']):
        rr=[r for r in rows if r['model']==label]; require(len(rr)==24,'Speaker count mismatch'); p=s.pooled(rr); require(p['reference_words']==9893,'Reference count mismatch'); pooled.append(dict(model=label,**p,cer=baseline_cer(rr)))
    atomic(work/'speaker_scores.json',rows); atomic(work/'comparison_summary.json',dict(pooled=pooled,scope='12 development cases',critical_phrase_accuracy='Not assessed'))
    atomic(work/'completion_manifest.json',dict(completed_case_runs=12,transcripts={str(p.relative_to(work)):sha(p) for p in work.glob('*/asr_transcript.json')}))
    dest=work.parent/(work.name+'_COMPLETE.zip'); require(not dest.exists(),'Archive exists'); tmp=dest.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file() and p.suffix not in ('.wav','.tmp'): z.write(p,p.relative_to(work))
    with ZipFile(tmp) as z: require(z.testzip() is None,'ZIP integrity failure')
    os.replace(tmp,dest); print(json.dumps(pooled,indent=2)); print(dest)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['preflight','run','finalize']); p.add_argument('--bundle',type=Path,required=True); p.add_argument('--config',type=Path,required=True); p.add_argument('--work',type=Path,required=True); main(p.parse_args())
