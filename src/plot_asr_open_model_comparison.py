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

MODELS = ['B0_Whisper_small_en','O1_Whisper_large_v3','O2_Parakeet','O3_Qwen3_ASR_1_7B']
LABELS = ['Whisper small.en','Whisper large-v3','Parakeet TDT 0.6B v2','Qwen3-ASR 1.7B']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/evaluation/asr_open_model_comparison_v1'))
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
    primary=ordered(load('model_summary.csv',4)); full=ordered(load('full_transcript_model_summary.csv',4))
    roles=load('speaker_role_summary.csv',8,('model','speaker')); fullroles=load('full_transcript_speaker_summary.csv',8,('model','speaker'))
    cases=load('per_consultation_comparison.csv',48,('model','case_id'))
    stats=ordered(load('statistical_comparison.csv',4)); runtime=ordered(load('runtime_comparison.csv',4)); timestamps=ordered(load('timestamp_quality_summary.csv',4))
    for k in ('wer_pct','cer_pct'): np.testing.assert_allclose(vals(primary,k),vals(full,'primary_'+k),rtol=0,atol=1e-8)
    caseids=sorted({r['case_id'] for r in cases}); assert len(caseids)==12
    assert all({r['case_id'] for r in cases if r['model']==m}==set(caseids) for m in MODELS)
    assert all({r['speaker'] for r in rows if r['model']==m}=={'doctor','patient'} for rows in (roles,fullroles) for m in MODELS)
    x=np.arange(4)
    def base(title,ylabel,note):
        fig,ax=plt.subplots(figsize=(10,5.5)); ax.set_title(title,pad=14); ax.set_ylabel(ylabel); ax.set_xticks(x,LABELS,rotation=12,ha='right'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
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
        fig,ax=base(title,'Word edit count',note); bottom=np.zeros(4)
        for k in ('substitutions','deletions','insertions'):
            v=vals(rows,k); ax.bar_label(ax.bar(x,v,bottom=bottom,label=k.title()),label_type='center',fmt='%.0f',fontsize=9); bottom+=v
        ax.set_ylim(0,max(bottom)*1.25); ax.legend(); keep(name,fig)
    errors('F05_primary_errors',primary,'Primary word error composition')
    def speaker(name,rows,title):
        grouped(name,title,'WER (%)',*[vals(ordered([r for r in rows if r['speaker']==s]),'wer_pct') for s in ('doctor','patient')],['Doctor','Patient'],note)
    speaker('F06_primary_speaker_wer',roles,'Primary WER by speaker role')
    matrix=np.array([[float(next(r['wer_pct'] for r in cases if r['model']==m and r['case_id']==c)) for c in caseids] for m in MODELS])
    fig,ax=plt.subplots(figsize=(13,4.8)); im=ax.imshow(matrix,aspect='auto',cmap='viridis'); ax.set_yticks(range(4),LABELS); ax.set_xticks(range(12),[c.replace('day','D').replace('_consultation','-C') for c in caseids],rotation=45,ha='right'); ax.set_title('Primary WER by consultation (%)')
    for i in range(4):
        for j in range(12): ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if im.norm(matrix[i,j])<.55 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,label='WER (%)'); fig.tight_layout(); keep('F07_consultation_heatmap',fig)
    fig,ax=plt.subplots(figsize=(9,4.8)); v=vals(stats[1:],'pooled_wer_improvement_pp'); lo=vals(stats[1:],'bootstrap_ci_lower_pp'); hi=vals(stats[1:],'bootstrap_ci_upper_pp'); y=np.arange(3)
    ax.errorbar(v,y,xerr=[v-lo,hi-v],fmt='o',capsize=5); ax.axvline(0,linestyle='--',color='gray'); ax.set_yticks(y,LABELS[1:]); ax.invert_yaxis(); ax.set_xlabel('Pooled WER improvement vs. baseline (percentage points)'); ax.set_title('Paired consultation bootstrap: 95% percentile intervals'); fig.text(.5,.025,'Exploratory development-set analysis; positive values favor candidate.',ha='center',fontsize=9); fig.tight_layout(rect=(0,.07,1,1)); keep('F08_bootstrap_intervals',fig)
    runtime_note='Tested CPU/GPU configurations differ; inference time excludes some overhead.'
    bar('F09_inference_runtime','Recorded inference runtime','Minutes',vals(runtime,'total_runtime_minutes'),runtime_note)
    bar('F10_zero_duration','Zero-duration timestamp items','Share of items (%)',vals(timestamps,'zero_duration_pct'),'Converted timestamp items; diagnostic, not measured alignment accuracy.', '%.3f')
    errors('F11_full_errors',full,'Full-transcript word error composition')
    speaker('F12_full_speaker_wer',fullroles,'Full-transcript WER by speaker role')
    bar('F13_real_time_factor','Recorded inference real-time factor','Runtime / original audio duration',vals(runtime,'pooled_rtf'),runtime_note,'%.4f')
    bar('F14_long_timestamp_items','Timestamp items longer than two seconds','Item count',vals(timestamps,'items_longer_than_2s'),'Exploratory duration threshold; counts are not clinical error counts.','%.0f')
    out.mkdir(exist_ok=True)
    targets=[out/(name+'.'+ext) for name,_ in figures for ext in ('png','svg')]+[out/'chart_manifest.json']
    if any(t.exists() for t in targets): raise FileExistsError('Chart outputs already exist; archive them before rerunning.')
    for name,fig in figures:
        for ext in ('png','svg'): fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig); print('PASS:',name)
    manifest={'scope':'12 development consultations','matplotlib_version':matplotlib.__version__,'numpy_version':np.__version__,'input_sha256':sources,'output_sha256':{t.name:hashlib.sha256(t.read_bytes()).hexdigest() for t in targets[:-1]}}
    with targets[-1].open('x',encoding='utf-8') as f: json.dump(manifest,f,indent=2)
    print(f'CHART GENERATION: PASS ({len(figures)} figures, {len(targets)-1} image files)')

if __name__=='__main__': main()
