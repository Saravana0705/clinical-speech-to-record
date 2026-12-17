"""Pinned Parakeet development benchmark; role-level atomic checkpoints."""
import argparse, hashlib, importlib.util, json, os, subprocess, sys, time, wave
from pathlib import Path
from importlib.metadata import version
from zipfile import ZipFile, ZIP_DEFLATED
import run_asr_large_v3_development as common
MODEL='nvidia/parakeet-tdt-0.6b-v2'
REV='c00e38779b028d48624b08ab3d9909952db43901'
EXP='parakeet_tdt_0_6b_v2_gpu_fp32_words_dev_v1'
SETTINGS=dict(batch_size=1,timestamps=True,external_chunking=False,num_workers=0)
read,sha,require=common.read,common.sha,common.require
ROLES=common.ROLES

def atomic(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(t,p)

def setup(root):
    m=common.verify(root)
    require(version('jiwer')=='4.0.0','JiWER mismatch')
    spec=importlib.util.spec_from_file_location('fixed_scoring',root/'src/evaluate_asr_development.py')
    s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
    expected={(r['case_id'],r['speaker']):r for r in read(root/'baseline_scores.json')['per_speaker']}
    rows=[]
    for c in m['cases']:
        for r in ROLES:
            row=s.score_speaker(c,r,read(root/f'references/{c}.json'),read(root/f'baselines/{c}.json'))
            compare(row,expected[c,r]);rows.append(dict(row,model='small.en_cpu_int8_baseline'))
    print('Baseline reproduction: PASS',flush=True)
    return m,s,rows

def compare(a,b):
    require(all(a[k]==b[k] for k in ('reference_words','substitutions','deletions','insertions','normalized_reference','normalized_hypothesis')),'Score reproduction failed')

def convert(d,c,r,wav,s):
    with wave.open(str(wav),'rb') as f: duration=f.getnframes()/f.getframerate()
    require((d['case_id'],d['role'],d['model_id'],d['model_revision'],d['precision'],d['audio_sha256'],d['audio_duration_seconds'])==(c,r,MODEL,REV,'float32',sha(wav),duration),'Native identity mismatch')
    words,segments=d['timestamps']['word'],d['timestamps']['segment']
    require(' '.join(w['word'] for w in words)==d['text'],'Word text mismatch')
    saved=[];assigned=[]
    for i,seg in enumerate(segments,1):
        s.check_time(seg['start'],seg['end'],duration)
        indices=[j for j,w in enumerate(words) if seg['start_offset']<=w['start_offset'] and w['end_offset']<=seg['end_offset']]
        assigned.extend(indices);ws=[]
        for j in indices:
            w=words[j];s.check_time(w['start'],w['end'],duration)
            ws.append(dict(text=w['word'],start_seconds=w['start'],end_seconds=w['end']))
        require(' '.join(w['text'] for w in ws).split()==seg['segment'].split(),'Segment text mismatch')
        saved.append(dict(segment_id=f'{c}_{r}_{i:04d}',speaker=r,start_seconds=seg['start'],end_seconds=seg['end'],text=seg['segment'],words=ws))
    require(assigned==list(range(len(words))),'Word assignment mismatch')
    require(all(a['start']<=b['start'] for a,b in zip(words,words[1:])),'Nonmonotonic starts')
    return dict(audio_sha256=sha(wav),audio_duration_seconds=duration,runtime_seconds=d['inference_seconds'],real_time_factor=d['real_time_factor'],peak_gpu_memory_gib=d['peak_gpu_memory_gib'],segments=saved)

def run(root,work,m,s):
    import torch
    from huggingface_hub import hf_hub_download
    import nemo.collections.asr as nemo_asr
    require(torch.cuda.is_available(),'CUDA required')
    require(version('nemo_toolkit')=='3.0.0' and torch.__version__=='2.11.0+cu130','Runtime differs from smoke')
    ck=Path(hf_hub_download(repo_id=MODEL,filename='parakeet-tdt-0.6b-v2.nemo',revision=REV))
    lock=dict(input_manifest=m,runner_sha256=sha(Path(__file__)),helper_sha256=sha(Path(common.__file__)),model=MODEL,revision=REV,weights_sha256=sha(ck),settings=SETTINGS,torch=torch.__version__,nemo=version('nemo_toolkit'),gpu=torch.cuda.get_device_name(0))
    p=work/'runtime.json'
    if p.exists(): require(read(p)==lock,'Resume runtime mismatch')
    else:
        require(not work.exists() or not any(work.iterdir()),'Unidentified work directory')
        atomic(p,lock)
        (work/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    model=None
    for c in m['cases']:
        for r in ROLES:
            wav=root/f'audio/{c}_{r}.wav';out=work/c/f'{r}_native.json'
            if out.exists():
                convert(read(out),c,r,wav,s);print('Resume: preserved',c,r,flush=True);continue
            if model is None:
                model=nemo_asr.models.ASRModel.restore_from(restore_path=str(ck),map_location=torch.device('cpu')).to('cuda:0').float().eval()
                require(next(model.parameters()).is_cuda and next(model.parameters()).dtype==torch.float32,'Model device/precision mismatch')
            with wave.open(str(wav),'rb') as f: duration=f.getnframes()/f.getframerate()
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(0);torch.cuda.synchronize(0)
            start=time.perf_counter()
            with torch.inference_mode():
                h=model.transcribe(audio=[str(wav)],batch_size=1,return_hypotheses=True,timestamps=True,num_workers=0,verbose=True)[0]
            torch.cuda.synchronize(0);elapsed=time.perf_counter()-start
            d=dict(case_id=c,role=r,model_id=MODEL,model_revision=REV,precision='float32',audio_sha256=sha(wav),audio_duration_seconds=duration,inference_seconds=elapsed,real_time_factor=elapsed/duration,peak_gpu_memory_gib=torch.cuda.max_memory_allocated(0)/1024**3,text=h.text,timestamps={k:h.timestamp[k] for k in ('word','segment')})
            atomic(out,d);convert(d,c,r,wav,s);del h
            print('Saved',c,r,flush=True)
    print('24 native roles completed; run finalize.',flush=True)

def finalize(root,work,m,s,rows):
    import jiwer
    lock=read(work/'runtime.json')
    require(lock['input_manifest']==m and lock['runner_sha256']==sha(Path(__file__)) and lock['helper_sha256']==sha(Path(common.__file__)),'Run identity mismatch')
    for c in m['cases']:
        out=work/c
        meta=dict(case_id=c,dataset_commit=m['dataset_commit'],project_commit=m['project_commit'],model=dict(repo_id=MODEL,revision=REV),experiment_id=EXP,device='cuda',compute_type='float32',speaker_role_source='audio_filename',condition='asr_separate_speakers',transcription_settings=SETTINGS,roles={},segments=[])
        for r in ROLES:
            result=convert(read(out/f'{r}_native.json'),c,r,root/f'audio/{c}_{r}.wav',s)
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
        p['cer']=sum(x.substitutions+x.deletions+x.insertions for x in cc)/sum(x.hits+x.substitutions+x.deletions for x in cc)
        pooled.append(dict(model=label,**p))
    require(pooled[0]['reference_words']==pooled[1]['reference_words']==9893,'Reference count mismatch')
    atomic(work/'speaker_scores.json',rows);atomic(work/'comparison_summary.json',dict(pooled=pooled,scope='12 development cases',critical_phrase_accuracy='Not assessed'))
    atomic(work/'completion_manifest.json',dict(completed_case_runs=12,transcripts={str(p.relative_to(work)):sha(p) for p in work.glob('*/asr_transcript.json')}))
    dest=work.parent/(work.name+'_COMPLETE.zip');require(not dest.exists(),'Final archive exists')
    tmp=dest.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(work))
    with ZipFile(tmp) as z:require(z.testzip() is None,'ZIP integrity failure')
    os.replace(tmp,dest);print(json.dumps(pooled,indent=2));print('DOWNLOAD:',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','run','finalize']);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
    m,s,rows=setup(a.bundle)
    if a.action=='run':run(a.bundle,a.work,m,s)
    elif a.action=='finalize':finalize(a.bundle,a.work,m,s,rows)
