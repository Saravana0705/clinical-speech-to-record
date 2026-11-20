"""Paired V3 generation followed by source-grounded draft revision.
The revision is experimental, not an independent factual verifier.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import copy
import importlib.util
import json
import re
import subprocess
import time

_spec = importlib.util.spec_from_file_location('grounding_base', Path(__file__).with_name('run_soap_kaggle.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
EXPECTED_OLLAMA = '0.40.16'
EXPECTED_DIGEST = '7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6'
BASELINE_ARCHIVE_SHA = 'd1897d50e6843a90d7f10d2da42748b9c5083154693e053ad92fc64541b0d97f'
PAIRS = [('day1_consultation08', 'asr'), ('day5_consultation08', 'reference')]
JOBS = [(case, cond, stage) for case, cond in PAIRS for stage in ('control', 'revision')]
OPTIONS = dict(temperature=0, seed=20261013, num_ctx=16384, num_predict=3072, num_thread=4)
CODE_FILES = ['src/run_soap_kaggle.py', 'src/run_soap_grounding_experiment.py',
              'prompts/soap_grounding_system_v1.txt']
BASELINE_FILES = ['request.json', 'raw_response.json', 'soap_candidate.json', 'run_metadata.json']


def baseline_path(case, condition, filename):
    return f'baseline/{case}/{condition}/{filename}'


def allowed_files():
    return CODE_FILES + [baseline_path(c, d, f) for c, d in PAIRS for f in BASELINE_FILES]


def source_ids(request):
    return set(re.findall(r'^\[([^\]]+)\]', request['messages'][1]['content'], re.M))


def check_baseline(request, raw, candidate, meta, case, condition):
    if (meta['case_id'], meta['condition'], meta['prompt_version']) != (case, condition, 'v3'):
        raise ValueError('Baseline run identity mismatch')
    if (request['model'] != 'qwen2.5:14b' or request['options'] != OPTIONS
            or request.get('stream') is not False or request.get('keep_alive') != '5m'):
        raise ValueError('Unexpected baseline controls')
    check_identity(meta['model'], meta['runtime'])
    parsed, issues = base.validate_response(raw, request['format'], source_ids(request), request['options'])
    if issues or parsed != candidate or not meta['validation']['passed']:
        raise ValueError('Baseline response is not technically valid')


def export_bundle(repo, baseline_zip, output):
    repo, baseline_zip, output = Path(repo).resolve(), Path(baseline_zip).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserve existing export: {output}')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Commit pending changes before export')
    if base.sha(baseline_zip) != BASELINE_ARCHIVE_SHA:
        raise ValueError('Baseline ZIP differs from the checked COMPLETE archive; preserve and share it')
    data = {}
    with ZipFile(baseline_zip) as z:
        if z.testzip() is not None:
            raise ValueError('Baseline ZIP integrity failure')
        names = {n.replace('\\', '/'): n for n in z.namelist()}
        complete = json.loads(z.read(names['completion_manifest.json']))
        if complete['validated_jobs'] != 6:
            raise ValueError('Expected the six-run COMPLETE baseline archive')
        for case, condition in PAIRS:
            folder = f'qwen14b_v3_devexpand_v1/{case}/{condition}'
            decoded = {}
            for filename in BASELINE_FILES:
                value = z.read(names[folder + '/' + filename])
                data[baseline_path(case, condition, filename)] = value
                decoded[filename] = json.loads(value)
            check_baseline(decoded['request.json'], decoded['raw_response.json'],
                decoded['soap_candidate.json'], decoded['run_metadata.json'], case, condition)
    for rel in CODE_FILES:
        path = repo / rel
        if path.is_symlink() or not path.resolve().is_relative_to(repo) or not path.is_file():
            raise ValueError('Missing/unsafe export path: ' + rel)
        data[rel] = path.read_bytes()
    if sum(map(len, data.values())) > 10 * 1024 * 1024:
        raise ValueError('Export exceeds 10 MiB')
    manifest = dict(format='soap_grounding_v1', jobs=JOBS, baseline_archive_sha256=BASELINE_ARCHIVE_SHA,
        project_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
        files={rel:dict(sha256=base.sha_bytes(value),bytes=len(value)) for rel,value in data.items()},
        expected_ollama=EXPECTED_OLLAMA, expected_digest=EXPECTED_DIGEST, options=OPTIONS,
        created_at_utc=base.now(), scope='Two pilot/development pairs; fresh controls and experimental revisions',
        factual_correctness='Not assessed; revision uses the same model, not an independent adjudicator')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output,'x',ZIP_DEFLATED) as z:
        for rel,value in data.items():z.writestr(rel,value)
        z.writestr('grounding_manifest.json',json.dumps(manifest,indent=2)+'\n')
    print('New private input ZIP:',output)
    return manifest


def verify_bundle(root):
    root=Path(root).resolve()
    m=base.read(root/'grounding_manifest.json')
    if (m['format']!='soap_grounding_v1' or m['jobs']!=[list(j) for j in JOBS]
            or set(m['files'])!=set(allowed_files()) or m['baseline_archive_sha256']!=BASELINE_ARCHIVE_SHA
            or m['expected_ollama']!=EXPECTED_OLLAMA or m['expected_digest']!=EXPECTED_DIGEST
            or m['options']!=OPTIONS):
        raise ValueError('Unexpected experiment manifest')
    for rel,pin in m['files'].items():
        p=root/rel
        if p.is_symlink() or not p.resolve().is_relative_to(root):raise ValueError('Unsafe input path')
        if p.stat().st_size!=pin['bytes'] or base.sha(p)!=pin['sha256']:raise ValueError('Bundle checksum mismatch: '+rel)
    for case,condition in PAIRS:
        get=lambda f:base.read(root/baseline_path(case,condition,f))
        check_baseline(get('request.json'),get('raw_response.json'),get('soap_candidate.json'),get('run_metadata.json'),case,condition)
    return m


def check_identity(identity,runtime):
    if identity['digest']!=EXPECTED_DIGEST or identity['details'].get('quantization_level')!='Q4_K_M':
        raise ValueError('14B model differs from the locked baseline')
    if runtime['ollama_version']['version']!=EXPECTED_OLLAMA:raise ValueError('Ollama runtime mismatch')


def prepare_model(root,work):
    verify_bundle(root)
    runtime=base.lock_runtime(work)
    tag=next((m for m in base.api('/api/tags')['models'] if m['name']=='qwen2.5:14b'),None)
    if tag is None:raise ValueError('Pull qwen2.5:14b first')
    identity=dict(model_name='qwen2.5:14b',digest=tag['digest'],details=tag.get('details',{}))
    check_identity(identity,runtime)
    path=Path(work)/'model_lock.json'
    if path.exists() and base.read(path)!=identity:raise ValueError('Existing model identity changed')
    base.save(path,identity)
    return identity,runtime


def output_folder(work,case,condition,stage):
    return Path(work)/'qwen14b_grounding_v1'/case/condition/stage


def build_request(root,work,case,condition,stage):
    payload=copy.deepcopy(base.read(Path(root)/baseline_path(case,condition,'request.json')))
    if stage=='control':return payload
    if stage!='revision':raise ValueError('Unknown stage')
    control=output_folder(work,case,condition,'control')
    meta=base.read(control/'run_metadata.json')
    if not meta['validation']['passed']:raise ValueError('Fresh control must pass technical checks first')
    candidate=base.read(control/'soap_candidate.json')
    prompt=(Path(root)/'prompts/soap_grounding_system_v1.txt').read_text(encoding='utf-8')
    payload['messages'][0]['content']=prompt+'\n\nOutput JSON schema:\n'+json.dumps(payload['format'])
    source=payload['messages'][1]['content']
    payload['messages'][1]['content']='SOURCE TRANSCRIPT (facts only):\n'+source+'\n\nUNVERIFIED DRAFT (not a source of facts):\n'+json.dumps(candidate,ensure_ascii=False)
    return payload


def change_audit(control,revision):
    return dict(meaning_verified=False,sections={s:dict(
        before_count=len(control[s]),after_count=len(revision[s]),
        removed_or_changed=[i for i in control[s] if i not in revision[s]],
        added_or_changed=[i for i in revision[s] if i not in control[s]]) for s in control})


def run_case(root, work, case, condition, stage):
    prompt_version = "v3" if stage == "control" else "grounding_v1"
    root, work = Path(root), Path(work)
    manifest = verify_bundle(root)
    experiment = manifest
    if (case, condition, stage) not in JOBS:
        raise ValueError('Job is not in this experiment')
    output = output_folder(work, case, condition, stage)
    if output.exists():
        raise FileExistsError(f'Preserve existing result; do not rerun: {output}')
    identity, runtime = prepare_model(root, work)
    check_identity(identity, runtime)
    payload = build_request(root, work, case, condition, stage)
    original = base.read(root / baseline_path(case, condition, 'request.json'))
    source_meta = base.read(root / baseline_path(case, condition, 'run_metadata.json'))
    allowed_ids = source_ids(original)
    output.mkdir(parents=True)
    base.save(output / 'request.json', payload)
    meta = dict(experiment='qwen14b_grounding_v1', case_id=case, condition=condition, stage=stage,
        prompt_version=prompt_version, model=identity, runtime=runtime,
        source_input_sha256=source_meta['input_sha256'],
        baseline_request_sha256=base.sha(root / baseline_path(case, condition, 'request.json')),
        runner_sha256=base.sha(Path(__file__)), base_runner_sha256=base.sha(Path(base.__file__)),
        grounding_prompt_sha256=base.sha(root / 'prompts/soap_grounding_system_v1.txt'),
        manifest_sha256=base.sha(root / 'grounding_manifest.json'),
        export_project_commit=manifest['project_commit'], options=payload['options'],
        started_at_utc=base.now(), validation=dict(passed=False, factual_correctness='Not assessed'))
    if stage == 'revision':
        meta['control_candidate_sha256'] = base.sha(output_folder(work, case, condition, 'control') / 'soap_candidate.json')
    base.save(output / 'run_metadata.json', meta)
    start = time.perf_counter()
    try:
        tick = time.perf_counter()
        base.save(output / 'load_response.json', base.api('/api/generate',
            dict(model=base.MODELS['14b'], options=payload['options'], keep_alive='5m'), timeout=3600))
        meta['preload_wall_seconds'] = time.perf_counter() - tick
        before = base.api('/api/ps')
        base.save(output / 'gpu_residency_before.json', before)
        if not any(m.get('digest') == EXPECTED_DIGEST and m.get('size_vram', 0) > 0
                   for m in before.get('models', [])):
            raise ValueError('GPU residency not confirmed; refusing CPU fallback')
        print(f'Generating {prompt_version} {case}/{condition} ...', flush=True)
        tick = time.perf_counter()
        response = base.api('/api/chat', payload, timeout=3600)
        meta['generation_wall_seconds'] = time.perf_counter() - tick
        base.save(output / 'raw_response.json', response)
        (output / 'raw_output.txt').write_text(response.get('message', {}).get('content', ''), encoding='utf-8')
        after = base.api('/api/ps')
        base.save(output / 'gpu_residency_after.json', after)
        candidate, issues = base.validate_response(response, payload['format'],
            allowed_ids, payload['options'])
        if candidate is not None:
            base.save(output / 'soap_candidate.json', candidate)
        if not any(m.get('digest') == EXPECTED_DIGEST and m.get('size_vram', 0) > 0
                   for m in after.get('models', [])):
            issues.append('GPU residency not confirmed after generation')
        meta['ollama_metrics'] = {k: response.get(k) for k in ('total_duration', 'load_duration',
            'prompt_eval_count', 'prompt_eval_duration', 'eval_count', 'eval_duration')}
        meta['validation'] = dict(passed=not issues, issues=issues, factual_correctness='Not assessed')
        if issues:
            raise ValueError('Technical validation failed: ' + '; '.join(issues))
    except Exception as exc:
        meta['failure'] = dict(error_type=type(exc).__name__, error=str(exc))
        meta['validation']['passed'] = False
        raise
    finally:
        try:
            base.api('/api/generate', dict(model=base.MODELS['14b'], keep_alive=0), timeout=120)
        except Exception as exc:
            meta['unload_error'] = str(exc)
        meta['whole_run_wall_seconds'] = time.perf_counter() - start
        meta['completed_at_utc'] = base.now()
        base.save(output / 'run_metadata.json', meta)
        print('Intermediate checkpoint:', base.checkpoint(work), flush=True)
    if stage == 'revision':
        control = base.read(output_folder(work, case, condition, 'control') / 'soap_candidate.json')
        base.save(output / 'change_audit.json', change_audit(control, candidate))
    return output


def finalize(root,work):
    root,work=Path(root),Path(work)
    verify_bundle(root)
    runtime=base.read(work/'runtime_lock.json')
    validated=[]
    for case,condition,stage in JOBS:
        folder=output_folder(work,case,condition,stage)
        meta=base.read(folder/'run_metadata.json')
        req=base.read(folder/'request.json')
        raw=base.read(folder/'raw_response.json')
        candidate=base.read(folder/'soap_candidate.json')
        original=base.read(root/baseline_path(case,condition,'request.json'))
        check_identity(meta['model'],meta['runtime'])
        if (meta['case_id'],meta['condition'],meta['stage'])!=(case,condition,stage):raise ValueError('Run identity mismatch')
        if meta['runtime']!=runtime or req!=build_request(root,work,case,condition,stage):raise ValueError('Request/runtime mismatch')
        pins=dict(runner_sha256=base.sha(Path(__file__)),base_runner_sha256=base.sha(Path(base.__file__)),
            grounding_prompt_sha256=base.sha(root/'prompts/soap_grounding_system_v1.txt'),
            manifest_sha256=base.sha(root/'grounding_manifest.json'),
            baseline_request_sha256=base.sha(root/baseline_path(case,condition,'request.json')))
        if any(meta.get(k)!=v for k,v in pins.items()):raise ValueError('Provenance hash mismatch')
        parsed,issues=base.validate_response(raw,req['format'],source_ids(original),req['options'])
        if issues or parsed!=candidate or not meta['validation']['passed']:raise ValueError('Technical validation failed')
        for when in ('before','after'):
            state=base.read(folder/f'gpu_residency_{when}.json')
            if not any(m.get('digest')==EXPECTED_DIGEST and m.get('size_vram',0)>0 for m in state['models']):raise ValueError('Missing GPU confirmation')
        if stage=='revision':
            control_path=output_folder(work,case,condition,'control')/'soap_candidate.json'
            if meta['control_candidate_sha256']!=base.sha(control_path):raise ValueError('Control candidate changed')
            if base.read(folder/'change_audit.json')!=change_audit(base.read(control_path),candidate):raise ValueError('Change audit differs')
        validated.append(dict(case_id=case,condition=condition,stage=stage,
            candidate_sha256=base.sha(folder/'soap_candidate.json'),metadata_sha256=base.sha(folder/'run_metadata.json')))
        print('PASS',case,condition,stage)
    archive=work.parent/(work.name+'_COMPLETE.zip')
    if archive.exists():raise FileExistsError(f'Final archive exists; download it: {archive}')
    base.save(work/'completion_manifest.json',dict(expected_jobs=4,validated_jobs=4,runs=validated,
        factual_correctness='Not assessed',revision_is_independent_adjudication=False,created_at_utc=base.now()))
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        for p in sorted(work.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(work))
    print('4/4 technically validated. DOWNLOAD:',archive)
    return archive


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['export'])
    p.add_argument('--baseline-zip',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    export_bundle(Path(__file__).resolve().parents[1],a.baseline_zip,a.output)


if __name__=='__main__':main()
