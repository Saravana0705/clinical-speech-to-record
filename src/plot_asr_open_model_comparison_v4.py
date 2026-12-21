"""Generate development benchmark figures from saved aggregate CSVs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODELS = ['B0_Whisper_small_en','O1_Whisper_large_v3','O2_Parakeet','O3_Qwen3_ASR_1_7B','O18_Cohere_Transcribe_2','O19_Cohere_Nano','MedASR','TranscribePsy2_0_6B']
LABELS = ['Whisper small.en','Whisper large-v3','Parakeet TDT 0.6B v2','Qwen3-ASR 1.7B','Cohere Transcribe 2.0','Cohere Nano','MedASR','TranscribePsy2 0.6B']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/evaluation/asr_open_model_comparison_v4'))
    args=p.parse_args(); root=args.input; out=root/'charts'
    sources={}; figures=[]
    def load(name,n,keys=('model',)):
        path=root/name
        with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        if len(rows)!=n or set(r['model'] for r in rows)!=set(MODELS): raise ValueError(f'Unexpected rows/models: {name}')
        if len({tuple(r[k] for k in keys) for r in rows})!=n: raise ValueError(f'Duplicate keys: {name}')
        sources[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        return rows
    def ordered(rows): return [next(r for r in rows if r['model']==m) for m in MODELS]
    def vals(rows,k):
        a=np.array([float(r[k]) for r in rows]); assert np.isfinite(a).all(), k
        return a
    primary=ordered(load('model_summary.csv',8)); full=ordered(load('full_transcript_model_summary.csv',8))
    roles=load('speaker_role_summary.csv',16,('model','speaker')); fullroles=load('full_transcript_speaker_summary.csv',16,('model','speaker'))
    cases=load('per_consultation_comparison.csv',96,('model','case_id'))
    statpath=root/'statistical_comparison.csv'
    with statpath.open(encoding='utf-8-sig',newline='') as f: stats=list(csv.DictReader(f))
    from itertools import combinations
    expected={(p,a,b) for p in ('primary','full') for a,b in combinations(MODELS,2)}
    assert len(stats)==56 and {(r['policy'],r['model_a'],r['model_b']) for r in stats}==expected
    sources[statpath.name]=hashlib.sha256(statpath.read_bytes()).hexdigest()
    runtime=ordered(load('runtime_comparison.csv',8)); timestamps=ordered(load('timestamp_quality_summary.csv',8))
    for k in ('wer_pct','cer_pct'): np.testing.assert_allclose(vals(primary,k),vals(full,'primary_'+k),rtol=0,atol=1e-8)
    caseids=sorted({r['case_id'] for r in cases}); assert len(caseids)==12
    assert all({r['case_id'] for r in cases if r['model']==m}==set(caseids) for m in MODELS)
    assert all({r['speaker'] for r in rows if r['model']==m}=={'doctor','patient'} for rows in (roles,fullroles) for m in MODELS)
    x=np.arange(8)
    def base(title,ylabel,note):
        fig,ax=plt.subplots(figsize=(15,7)); ax.set_title(title,pad=14); ax.set_ylabel(ylabel); ax.set_xticks(x,LABELS,rotation=20,ha='right'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        fig.text(.5,.025,note,ha='center',fontsize=9,wrap=True); fig.tight_layout(rect=(0,.08,1,1)); return fig,ax
    def keep(name,fig): figures.append((name,fig))
    def bar(name,title,ylabel,values,note,fmt='%.2f'):
        fig,ax=base(title,ylabel,note); b=ax.bar(x,values,width=.62); ax.bar_label(b,fmt=fmt,padding=3); ax.set_ylim(0,max(values)*1.18 or 1); keep(name,fig)
    def grouped(name,title,ylabel,a,b,labels,note):
        fig,ax=base(title,ylabel,note); w=.34
        for offset,v,label in [(-w/2,a,labels[0]),(w/2,b,labels[1])]: ax.bar_label(ax.bar(x+offset,v,w,label=label),fmt='%.2f',padding=3,fontsize=9)
        ax.set_ylim(0,max(max(a),max(b))*1.28); ax.legend(); keep(name,fig)
    note='PriMock57: 12 development consultations; pooled edit counts. Lower is better.'
    bar('F01_primary_wer','Primary word error rate','WER (%)',vals(primary,'wer_pct'),note)
    bar('F02_primary_cer','Primary character error rate','CER (%)',vals(primary,'cer_pct'),note)
    for k,n in [('wer','F03'),('cer','F04')]: grouped(n+'_policy_'+k,'Scoring policy comparison: '+k.upper(),k.upper()+' (%)',vals(primary,k+'_pct'),vals(full,k+'_pct'),['Clear intervals','Full available text'],'Exploratory sensitivity analysis; reference coverage and hypothesis filtering both change.')
    def errors(name,rows,title):
        fig,ax=base(title,'Word edit count',note); bottom=np.zeros(8)
        for k in ('substitutions','deletions','insertions'):
            v=vals(rows,k); ax.bar_label(ax.bar(x,v,bottom=bottom,label=k.title()),label_type='center',fmt='%.0f',fontsize=9); bottom+=v
        ax.set_ylim(0,max(bottom)*1.25); ax.legend(); keep(name,fig)
    errors('F05_primary_errors',primary,'Primary word error composition')
    def speaker(name,rows,title):
        grouped(name,title,'WER (%)',*[vals(ordered([r for r in rows if r['speaker']==s]),'wer_pct') for s in ('doctor','patient')],['Doctor','Patient'],note)
    speaker('F06_primary_speaker_wer',roles,'Primary WER by speaker role')
    matrix=np.array([[float(next(r['wer_pct'] for r in cases if r['model']==m and r['case_id']==c)) for c in caseids] for m in MODELS])
    fig,ax=plt.subplots(figsize=(15,7)); im=ax.imshow(matrix,aspect='auto',cmap='viridis'); ax.set_yticks(range(8),LABELS); ax.set_xticks(range(12),[c.replace('day','D').replace('_consultation','-C') for c in caseids],rotation=45,ha='right'); ax.set_title('Primary WER by consultation (%)')
    for i in range(8):
        for j in range(12): ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if im.norm(matrix[i,j])<.55 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,label='WER (%)'); fig.tight_layout(); keep('F07_consultation_heatmap',fig)
    def forest(policy,name):
        rows=[next(r for r in stats if r['policy']==policy and r['model_a']==MODELS[0] and r['model_b']==m) for m in MODELS[1:]]
        fig,ax=plt.subplots(figsize=(10,5.5)); v=vals(rows,'pooled_wer_improvement_pp'); lo=vals(rows,'bootstrap_ci_lower_pp'); hi=vals(rows,'bootstrap_ci_upper_pp'); y=np.arange(7)
        ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',capsize=5); ax.axvline(0,linestyle='--',color='gray'); ax.set_yticks(y,LABELS[1:]); ax.invert_yaxis(); ax.set_xlabel('Pooled WER improvement vs baseline (percentage points)'); ax.set_title(policy.title()+' evaluation: paired bootstrap 95% intervals'); fig.text(.5,.025,'12 consultations; exploratory, unadjusted intervals; positive favors candidate.',ha='center',fontsize=9); fig.tight_layout(rect=(0,.07,1,1)); keep(name,fig)
    forest('primary','F08_bootstrap_intervals')
    runtime_note='Tested CPU/GPU configurations differ; recorded processing time excludes some overhead.'
    bar('F09_inference_runtime','Recorded processing runtime','Minutes',vals(runtime,'total_runtime_minutes'),runtime_note)
    bar('F10_zero_duration','Zero-duration timestamp items','Share of items (%)',vals(timestamps,'zero_duration_pct'),'Converted timestamp items; diagnostic, not measured alignment accuracy.', '%.3f')
    errors('F11_full_errors',full,'Full-transcript word error composition')
    bar('F12_real_time_factor','Recorded real-time factor','Runtime / original audio duration',vals(runtime,'pooled_rtf'),runtime_note,'%.4f')
    forest('full','F13_full_bootstrap_intervals')
    fig,ax=base('Maximum recorded GPU memory','GiB','Missing measurements are not zero; allocation accounting may differ across frameworks.')
    for i,r in enumerate(runtime):
        v=r['maximum_recorded_gpu_memory_gib']
        if v: ax.bar_label(ax.bar(i,float(v)),fmt='%.2f',padding=3)
        else: ax.text(i,.3,'CPU' if i==0 else 'Not recorded',ha='center',fontsize=9)
    ax.set_ylim(0,1.2*max([float(r['maximum_recorded_gpu_memory_gib']) for r in runtime if r['maximum_recorded_gpu_memory_gib']]+[1])); keep('F14_gpu_memory',fig)
    fig,ax=base('Primary WER distribution across consultations','WER (%)','Each box summarizes 12 consultations; not pooled WER.')
    ax.boxplot(matrix.T,positions=x); ax.set_xticks(x,LABELS,rotation=20,ha='right'); keep('F15_consultation_boxplot',fig)
    fig,ax=plt.subplots(figsize=(10,6)); ax.scatter(vals(runtime,'total_runtime_minutes'),vals(primary,'wer_pct')); ax.set_xscale('log'); ax.set_xlabel('Recorded processing time (minutes, log scale)'); ax.set_ylabel('Primary WER (%)'); ax.set_title('Accuracy versus recorded runtime')
    for i,label in enumerate(LABELS): ax.annotate(label,(float(runtime[i]['total_runtime_minutes']),float(primary[i]['wer_pct'])),xytext=(-5 if i==0 else 6, -13 if i==2 else 7),textcoords='offset points',ha='right' if i==0 else 'left',fontsize=9)
    ax.margins(x=.18,y=.15); fig.text(.5,.025,runtime_note,ha='center',fontsize=9); fig.tight_layout(rect=(0,.07,1,1)); keep('F16_accuracy_runtime',fig)
    fig,ax=plt.subplots(figsize=(13,9)); mat=np.zeros((8,8))
    for r in stats:
        if r['policy']=='primary':
            i,j=MODELS.index(r['model_a']),MODELS.index(r['model_b']); mat[i,j]=float(r['pooled_wer_improvement_pp']); mat[j,i]=-mat[i,j]
    lim=np.abs(mat).max(); im=ax.imshow(mat,cmap='RdBu',vmin=-lim,vmax=lim); ax.set_xticks(x,LABELS,rotation=35,ha='right'); ax.set_yticks(x,LABELS); ax.set_title('Primary pairwise pooled WER improvement (pp)'); ax.set_xlabel('Candidate B'); ax.set_ylabel('Comparator A')
    for i in range(8):
        for j in range(8): ax.text(j,i,f'{mat[i,j]:+.2f}' if i!=j else '—',ha='center',va='center',color='white' if abs(mat[i,j])>lim*.65 else 'black')
    fig.colorbar(im,ax=ax,label='WER A minus WER B (pp)'); fig.tight_layout(); keep('F17_pairwise_heatmap',fig)
    # Add long-duration diagnostics to the existing timestamp figure as a second axis.
    fig=next(f for n,f in figures if n=='F10_zero_duration'); ax=fig.axes[0]; ax2=ax.twinx(); ax2.plot(x,vals(timestamps,'items_longer_than_2s'),marker='D',linestyle='--',color='tab:orange'); ax2.set_ylabel('Items longer than 2 seconds',color='tab:orange'); ax.set_title('Timestamp diagnostics: zero duration and long items'); fig.tight_layout(rect=(0,.08,1,1))
    assert len(figures)==17
    out.mkdir(exist_ok=False)
    targets=[out/(name+'.'+ext) for name,_ in figures for ext in ('png','svg')]+[out/'chart_manifest.json']
    if any(t.exists() for t in targets): raise FileExistsError('Chart outputs already exist; archive them before rerunning.')
    for name,fig in figures:
        for ext in ('png','svg'): fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig); print('PASS:',name)
    manifest={'scope':'12 development consultations','matplotlib_version':matplotlib.__version__,'numpy_version':np.__version__,'input_sha256':sources,'output_sha256':{t.name:hashlib.sha256(t.read_bytes()).hexdigest() for t in targets[:-1]}}
    with targets[-1].open('x',encoding='utf-8') as f: json.dump(manifest,f,indent=2)
    print(f'CHART GENERATION: PASS ({len(figures)} figures, {len(targets)-1} image files)')

if __name__=='__main__': main()
