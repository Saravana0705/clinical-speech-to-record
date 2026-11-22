"""Offline audit of all 14 saved attempts; never repairs citations or calls a model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import run_soap_devcomplete as runner

ROOT=Path(__file__).resolve().parents[1]


def archive_files(path):
    with ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('ZIP integrity failed')
        names=[n.replace('\\','/') for n in z.namelist()]
        if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP members')
        return {name:z.read(info) for name,info in zip(names,z.infolist()) if not info.is_dir()}


def load(files,name):return json.loads(files[name].decode('utf-8-sig'))


def citation_issues(candidate,source):
    allowed={u['unit_id'] for u in source['units']}
    result=[]
    if not isinstance(candidate,dict):return result
    for section,items in candidate.items():
        if not isinstance(items,list):continue
        for index,item in enumerate(items):
            if not isinstance(item,dict) or not isinstance(item.get('evidence_ids'),list):continue
            bad=[i for i in item['evidence_ids'] if i not in allowed]
            if bad:result.append(dict(section=section,item_index=index,item_number=index+1,
                text=item.get('text'),invalid_ids=bad,provided_ids=item['evidence_ids']))
    return result


def audit(result_zip,root=ROOT):
    root=Path(root);files=archive_files(result_zip)
    manifest=load(files,'devcomplete_manifest.json');runtime=load(files,'runtime_lock.json')
    if manifest['jobs'] != [list(j) for j in runner.JOBS]:raise ValueError('Unexpected archived job list')
    if manifest['options'] != runner.OPTIONS or manifest['expected_digest']!=runner.EXPECTED_DIGEST:
        raise ValueError('Unexpected experiment settings')
    runner.check_sources(root)
    manifest_sha=hashlib.sha256(files['devcomplete_manifest.json']).hexdigest()
    rows=[]
    for case,condition in runner.JOBS:
        prefix=f'qwen14b_v3_devcomplete_v1/{case}/{condition}/'
        meta=load(files,prefix+'run_metadata.json');req=load(files,prefix+'request.json')
        raw=load(files,prefix+'raw_response.json');candidate=load(files,prefix+'soap_candidate.json')
        source_path=root/runner.input_path(case,condition);source=runner.base.read(source_path)
        if req != runner.build_request(root,source):raise ValueError('Request differs from fixed source/prompt/schema: '+prefix)
        if (meta['case_id'],meta['condition'],meta['prompt_version']) != (case,condition,'v3'):
            raise ValueError('Run identity mismatch: '+prefix)
        runner.check_identity(meta['model'],meta['runtime'])
        if meta['runtime'] != runtime:raise ValueError('Runtime lock mismatch: '+prefix)
        pairs={'input_sha256':runner.input_path(case,condition),'prompt_sha256':'prompts/soap_system_v3.txt',
            'schema_sha256':'configs/soap_schema_v2.json','runner_sha256':'src/run_soap_devcomplete.py',
            'base_runner_sha256':'src/run_soap_kaggle.py'}
        for key,rel in pairs.items():
            if meta[key] != manifest['files'][rel]['sha256']:raise ValueError('Recorded provenance mismatch: '+prefix+key)
        if meta['input_sha256']!=runner.base.sha(source_path) or meta['input_source_sha256']!=source['source_sha256']:
            raise ValueError('Source provenance mismatch: '+prefix)
        if meta['experiment_manifest_sha256']!=manifest_sha:raise ValueError('Manifest hash mismatch')
        parsed,issues=runner.base.validate_response(raw,req['format'],{u['unit_id'] for u in source['units']},req['options'])
        if parsed!=candidate:issues.append('Candidate differs from raw response JSON')
        if files[prefix+'raw_output.txt'].decode('utf-8')!=raw.get('message',{}).get('content',''):
            issues.append('Raw text differs from response content')
        for stage in ('before','after'):
            ps=load(files,prefix+f'gpu_residency_{stage}.json')
            if not any(m.get('digest')==runner.EXPECTED_DIGEST and m.get('size_vram',0)>0 for m in ps.get('models',[])):
                issues.append('GPU residency missing '+stage)
        if meta['validation']['passed'] != (not issues):raise ValueError('Saved status disagrees with recheck: '+prefix)
        rows.append(dict(case_id=case,condition=condition,technical_pass=not issues,issues=issues,
            citation_failures=citation_issues(candidate,source),
            candidate_sha256=hashlib.sha256(files[prefix+'soap_candidate.json']).hexdigest(),
            metadata_sha256=hashlib.sha256(files[prefix+'run_metadata.json']).hexdigest(),
            prompt_eval_count=raw.get('prompt_eval_count'),eval_count=raw.get('eval_count')))
    return dict(status='AUDITED_MIXED_RESULTS' if any(r['issues'] for r in rows) else 'AUDITED_TECHNICAL_PASS',
        expected_attempts=14,attempts_preserved=len(rows),technical_passes=sum(r['technical_pass'] for r in rows),
        technical_failures=sum(not r['technical_pass'] for r in rows),
        original_result_zip_sha256=runner.base.sha(Path(result_zip)),runs=rows,
        factual_correctness='NOT ASSESSED',original_outputs_modified=False,
        automatic_repairs_applied=False,model_calls=0)


def write_new(report,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve existing audit: '+str(output))
    output.mkdir(parents=True)
    runner.base.save(output/'batch_audit.json',report)
    with (output/'run_status.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['case_id','condition','technical_pass','issues','candidate_sha256'])
        writer.writeheader()
        for row in report['runs']:
            writer.writerow({k:('; '.join(row[k]) if k=='issues' else row[k]) for k in writer.fieldnames})
    print(f"Audited {report['attempts_preserved']}/14 attempts: {report['technical_passes']} technical passes; {report['technical_failures']} failure(s).")
    print('No model calls, original output changes or citation repairs. Audit:',output.resolve())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-zip',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    write_new(audit(args.results_zip),args.output)
