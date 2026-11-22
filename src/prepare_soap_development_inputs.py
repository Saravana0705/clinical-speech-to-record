"""Prepare the seven remaining development SOAP input pairs using the original CPU ASR."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
CASES=('day1_consultation07','day1_consultation09','day2_consultation08','day3_consultation04',
       'day4_consultation02','day5_consultation02','day5_consultation06')
RUN_ID='devcomplete_20261122_01'
DATASET_COMMIT='cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5'
SMALL_REVISION='d1d751a5f8271d482d14ca55d9e2deeebbae577f'
GAP_SECONDS=1.5
PINS = {
  "day1_consultation07": [
    "08626390fe0bd76b743d86813aaf2e8cee015bf480d3626f90bc0219e5f8f906",
    "82f51ece76ec8593e684369b1461367f403a970134d0c844bd7361009ad79cb4"
  ],
  "day1_consultation09": [
    "2d342c648e99d9b3ed528038186bf46d6976bbe7d0c89c52e4dbe06827e9ac0b",
    "f0874dbf349c683f38170369b578bd55fa325c1a7e655ca0f4aa12433df5d0f5"
  ],
  "day2_consultation08": [
    "d0ef1b7c89d6a792988f724e1a4aa639a332d98e674196d84e412aa6ec9430f1",
    "8e45b31f121a99d630f368c48293722e2b72b9b10c249839ae23c4e4cb4b56da"
  ],
  "day3_consultation04": [
    "ed9f1a817549457457bf7de016d4aa143c90d08817b89bd55161be8ebdf2ee1c",
    "5fb656ef586d484d9a62ec564c45fc9d6b1ad36b55dbca095b30d10a88e801ac"
  ],
  "day4_consultation02": [
    "083928e078a19508b964686aa552186c593aa0f4d89f6206a94f3d48d7a56b32",
    "f28c249c9e39ad2c8a87345461b5b6369c24757a63faf29b1a781bc193e18a1e"
  ],
  "day5_consultation02": [
    "94af56238224215da0e58a4af510e28feab5b90919f8397d83d54e10258ea665",
    "e3e3ff003967b70631a5bb41e87392ca9840133c040130587d94008eab03c3fd"
  ],
  "day5_consultation06": [
    "75f9e86cd6c41d099e281e208e98d1512befc459425e53b58c0d2948f2dcd53d",
    "9ad2db4ebd3a1cf8f97f86e503ece8686f716db8970be4037b3bccc459002480"
  ]
}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)


def reference_units(reference):
    return [dict(unit_id=u['utterance_id'],speaker=u['speaker'],start_seconds=u['start_seconds'],
        end_seconds=u['end_seconds'],text=u['text'],source_ids=[u['utterance_id']]) for u in reference['utterances']]


def asr_units(case,asr):
    words=[]
    for role in ('doctor','patient'):
        duration=asr['roles'][role]['audio_duration_seconds']
        for segment in asr['roles'][role]['segments']:
            require(not segment['text'].strip() or segment.get('words'),'Missing word timestamps')
            for index,word in enumerate(segment['words'],1):
                start,end=word['start_seconds'],word['end_seconds']
                require(math.isfinite(start) and math.isfinite(end) and 0<=start<=end<=duration+.1,'Invalid word timing')
                words.append(dict(word_id=f"{segment['segment_id']}_word_{index:04d}",speaker=role,**word))
    words.sort(key=lambda w:(w['start_seconds'],w['end_seconds'],w['speaker'],w['word_id']))
    require(len({w['word_id'] for w in words})==len(words),'Duplicate ASR word IDs')
    units=[]
    for w in words:
        if not units or w['speaker']!=units[-1]['speaker'] or w['start_seconds']-units[-1]['end_seconds']>GAP_SECONDS:
            units.append(dict(unit_id=f'{case}_asr_turn_{len(units)+1:04d}',speaker=w['speaker'],
                start_seconds=w['start_seconds'],end_seconds=w['end_seconds'],text=w['text'],source_ids=[w['word_id']]))
        else:
            unit=units[-1];unit['end_seconds']=max(unit['end_seconds'],w['end_seconds'])
            unit['text']+=w['text'];unit['source_ids'].append(w['word_id'])
    require(sum(len(u['source_ids']) for u in units)==len(words),'Word preservation failed')
    return units,len(words)


def prepare(root=ROOT):
    root=Path(root).resolve();output=root/f'data/processed/soap_inputs_v1_{RUN_ID}'
    require(not output.exists(),'Preserve existing/partial inputs: '+str(output))
    split=read(root/'configs/primock57_split_v1.json')
    require(split['dataset_commit']==DATASET_COMMIT and set(split['development'])-set(split['pilot'])==set(CASES)
        and not set(split['development'])&set(split['evaluation_reserved']),'Development split mismatch')
    require(not subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip(),'Commit pending changes before preparation')
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    pending=[];counts=[]
    # Check all 14 inputs before creating any output directory.
    for case in CASES:
        refpath=root/f'data/processed/primock57/development/{case}_reference_transcript.json'
        asrpath=root/f'results/asr/small_en_cpu_int8_words_v2/{case}/asr_transcript.json'
        require([sha(refpath),sha(asrpath)]==PINS[case],'Source differs from scored CPU baseline: '+case)
        ref,asr=read(refpath),read(asrpath)
        require(all(r['case_id']==case and r['dataset_commit']==DATASET_COMMIT for r in (ref,asr)),'Input identity mismatch')
        require(asr['device']=='cpu' and asr['compute_type']=='int8' and asr['model']['revision']==SMALL_REVISION,'Original CPU small.en baseline required')
        ru=reference_units(ref);au,n=asr_units(case,asr)
        for condition,path,units in [('reference',refpath,ru),('asr',asrpath,au)]:
            require(units and len({u['unit_id'] for u in units})==len(units),'Missing/duplicate units')
            bundle=dict(case_id=case,condition=condition,dataset_commit=DATASET_COMMIT,
                preparation_project_commit=commit,preparation_script_sha256=sha(__file__),
                source_path=path.relative_to(root).as_posix(),source_sha256=sha(path),
                grouping='Original reference utterances' if condition=='reference' else 'Estimated word-time groups; speaker change or gap > 1.5 s',units=units)
            pending.append((case,condition,bundle))
        counts.append(dict(case_id=case,reference_units=len(ru),asr_units=len(au),asr_words_preserved=n))
    output.mkdir(parents=True)
    pins={}
    for case,condition,bundle in pending:
        folder=output/case;folder.mkdir(exist_ok=True)
        path=folder/(condition+'_input.json')
        path.write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (folder/(condition+'_input.txt')).write_text('\n'.join(
            f"[{u['unit_id']}] [{u['start_seconds']:.3f}-{u['end_seconds']:.3f}] {u['speaker'].upper()}: {u['text'].strip()}"
            for u in bundle['units'])+'\n',encoding='utf-8')
        pins[path.relative_to(output).as_posix()]=dict(sha256=sha(path),units=len(bundle['units']))
    manifest=dict(format='soap_development_inputs_v1',run_id=RUN_ID,project_commit=commit,case_counts=counts,
        inputs=pins,scope='Seven non-pilot development cases; original CPU ASR; no reserved cases',
        grouping_gap_seconds=GAP_SECONDS,notes='Full input text retained including reference uncertainty tags; no WER exclusions applied to SOAP inputs')
    (output/'preparation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    for row in counts:print(row)
    print('Prepared 14 inputs. No model generation started. Outputs:',output)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
