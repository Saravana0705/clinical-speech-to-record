import csv
import json
import hashlib
import itertools
import random
import statistics
import math
from pathlib import Path

ROOT = Path('results/evaluation/asr_open_model_comparison_v5')
MODELS = ['B0_Whisper_small_en','O1_Whisper_large_v3','O2_Parakeet','O3_Qwen3_ASR_1_7B','O18_Cohere_Transcribe_2','O19_Cohere_Nano','MedASR','TranscribePsy2_0_6B']
MODELS_PRIMARY = MODELS + ['Granite_TurboCTC_470M']
MODELS_FULL = MODELS_PRIMARY + ['Canary_Qwen_2_5B']
CASES = sorted('day1_consultation07 day1_consultation08 day1_consultation09 day2_consultation07 day2_consultation08 day3_consultation04 day3_consultation06 day4_consultation02 day4_consultation04 day5_consultation02 day5_consultation06 day5_consultation08'.split())
SEED = 20261217
N = 10000
POLICIES = [
    (
        'primary',
        'per_consultation_comparison.csv',
        9893,
        [1297,1253,1282,1106,492,662,4687,637,1335],
        MODELS_PRIMARY
    ),
    (
        'full',
        'full_transcript_per_consultation.csv',
        16446,
        [2668,2355,2499,1938,1375,1731,8528,1533,2810,2306],
        MODELS_FULL
    )
]

def percentile(values,p):
    values=sorted(values)
    pos=(len(values)-1)*p
    lo,hi=math.floor(pos),math.ceil(pos)
    return values[lo]+(values[hi]-values[lo])*(pos-lo)

def main():
    outputs=[ROOT/n for n in ('statistical_comparison.csv','statistical_comparison.json','statistical_model_summary.csv')]
    if any(p.exists() for p in outputs):
        raise FileExistsError('Statistical output already exists; preserve it before rerunning.')
    rng=random.Random(SEED)
    samples=[rng.choices(range(12),k=12) for _ in range(N)]
    results=[]; summaries=[]; hashes={}
    for policy,filename,total,expected,MODELS in POLICIES:
        path=ROOT/filename
        hashes[filename]=hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        records={(r['model'],r['case_id']):r for r in rows}
        assert len(rows)==len(records)==len(MODELS)*12
        assert set(records)==set(itertools.product(MODELS,CASES))
        refs=[int(records[MODELS[0],c]['reference_words']) for c in CASES]
        assert sum(refs)==total and min(refs)>0
        errors={}
        for model,target in zip(MODELS,expected):
            es=[]
            for c,ref in zip(CASES,refs):
                r=records[model,c]
                assert int(r['reference_words'])==ref
                e=int(r['word_errors'])
                assert e==sum(int(r[k]) for k in ('substitutions','deletions','insertions'))
                assert e>=0 and math.isclose(float(r['wer_pct']),100*e/ref,abs_tol=1e-8)
                es.append(e)
            assert sum(es)==target
            errors[model]=es
            values=[100*e/r for e,r in zip(es,refs)]
            summaries.append(dict(policy=policy,model=model,consultations=12,pooled_wer_pct=100*sum(es)/total,macro_wer_pct=statistics.mean(values),median_wer_pct=statistics.median(values),sample_sd_wer_pp=statistics.stdev(values),minimum_wer_pct=min(values),maximum_wer_pct=max(values)))
        denominators=[sum(refs[i] for i in s) for s in samples]
        boot={m:[100*sum(es[i] for i in s)/d for s,d in zip(samples,denominators)] for m,es in errors.items()}
        for a,b in itertools.combinations(MODELS,2):
            ea,eb=errors[a],errors[b]
            wa,wb=100*sum(ea)/total,100*sum(eb)/total
            delta=[x-y for x,y in zip(boot[a],boot[b])]
            lo,hi=percentile(delta,.025),percentile(delta,.975)
            row=dict(policy=policy,model_a=a,model_b=b,consultations=12,wer_a_pct=wa,wer_b_pct=wb,pooled_wer_improvement_pp=wa-wb,relative_wer_reduction_pct=100*(wa-wb)/wa if wa else None,bootstrap_ci_lower_pp=lo,bootstrap_ci_upper_pp=hi,wins_b=sum(y<x for x,y in zip(ea,eb)),losses_b=sum(y>x for x,y in zip(ea,eb)),ties=sum(y==x for x,y in zip(ea,eb)),ci_direction='favors_b' if lo>0 else 'favors_a' if hi<0 else 'includes_zero')
            results.append(row)
            print(f'{policy}: {a} -> {b}: {wa-wb:+.6f} pp [{lo:.6f}, {hi:.6f}], wins/losses/ties B={row["wins_b"]}/{row["losses_b"]}/{row["ties"]}')
        print(policy, 'input and pooled error regression: PASS')
    assert len(results)==81 and len(summaries)==19
    for path,rows in ((outputs[0],results),(outputs[2],summaries)):
        with path.open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with outputs[1].open('x',encoding='utf-8') as f:
        json.dump(dict(seed=SEED,iterations=N,sampling_unit='consultation',confidence_interval='95% percentile, unadjusted',direction='positive favors model_b',input_sha256=hashes,cases=CASES,comparisons=results,model_summary=summaries),f,indent=2)
    print('Pairwise comparisons: 81/81')
    print('Model summaries: 19/19')
    print('PAIRED BOOTSTRAP ANALYSIS: PASS')

if __name__=='__main__':
    main()
