"""Export a small local snapshot and run controlled 7B/14B SOAP GPU experiments.
Local: python src/run_soap_kaggle.py export --output PATH.zip
Kaggle: use the supplied notebook. Original CPU scripts are not modified.
"""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import copy
import hashlib
import json
import platform
import subprocess
import time
import urllib.request

PLANS = (
    ('day2_consultation07', 'devcheck_20261117_01'),
    ('day3_consultation06', 'devcheck_20261120_01'),
)
MODELS = {'7b': 'qwen2.5:7b', '14b': 'qwen2.5:14b'}
BASE = 'http://127.0.0.1:11434'
MAX_BUNDLE_BYTES = 10 * 1024 * 1024


def now():
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(path.read_bytes())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def input_message(bundle):
    return 'Create the SOAP output from these transcript units:\n' + '\n'.join(
        f"[{u['unit_id']}] {u['speaker'].upper()}: {u['text']}" for u in bundle['units'])


def export_bundle(repo, output):
    """Fixed allowlist; never recursively archive a repository."""
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserve existing export: {output}')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Commit pending code changes before export')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    split = read(repo / 'configs/primock57_split_v1.json')
    schema_path = repo / 'configs/soap_schema_v2.json'
    schema = read(schema_path)
    prompt_path = repo / 'prompts/soap_system_v3.txt'
    system = prompt_path.read_text(encoding='utf-8') + '\n\nOutput JSON schema:\n' + json.dumps(schema)
    lock = read(repo / 'configs/soap_qwen7b_model_v1.json')
    paths = ['src/run_soap_kaggle.py', 'configs/primock57_split_v1.json',
             'configs/soap_schema_v2.json', 'configs/soap_qwen7b_model_v1.json',
             'prompts/soap_system_v3.txt']
    plans = []
    expected_options = dict(temperature=0, seed=20261013, num_ctx=16384,
                            num_predict=3072, num_thread=4, num_gpu=0)
    for case, run_id in PLANS:
        if case not in split['pilot']:
            raise ValueError(f'Case is not in pilot split: {case}')
        for condition in ('reference', 'asr'):
            inp = f'data/processed/soap_inputs_v1_{run_id}/{case}/{condition}_input.json'
            baseline = f'results/soap/qwen7b_v3_{run_id}/{case}/{condition}'
            request_path, meta_path = baseline + '/request.json', baseline + '/run_metadata.json'
            bundle, request, meta = read(repo / inp), read(repo / request_path), read(repo / meta_path)
            if (bundle['case_id'], bundle['condition'], bundle['dataset_commit']) != (case, condition, split['dataset_commit']):
                raise ValueError('Input case/condition/dataset mismatch')
            units = bundle['units']
            if not units or len({u['unit_id'] for u in units}) != len(units):
                raise ValueError('Empty or duplicate input units')
            if request['messages'] != [dict(role='system', content=system), dict(role='user', content=input_message(bundle))]:
                raise ValueError('Baseline request differs from current prompt/input')
            if request['format'] != schema or request['options'] != expected_options or request['model'] != MODELS['7b']:
                raise ValueError('Baseline schema/options/model mismatch')
            if request.get('stream') is not False or request.get('keep_alive') != 0:
                raise ValueError('Unexpected baseline execution settings')
            if meta['input_sha256'] != sha(repo / inp) or meta['prompt_sha256'] != sha(prompt_path) or meta['schema_sha256'] != sha(schema_path):
                raise ValueError('Baseline hashes differ from current files')
            if meta['model']['digest'] != lock['digest'] or meta['prompt_version'] != 'v3' or not meta['validation']['passed']:
                raise ValueError('Baseline model/prompt/technical validation mismatch')
            paths.extend([inp, request_path, meta_path])
            plans.append(dict(case_id=case, condition=condition, run_id=run_id,
                              input_path=inp, cpu_request_path=request_path, cpu_metadata_path=meta_path))
    files = {}
    data = {}
    for rel in paths:
        path = repo / rel
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(repo):
            raise ValueError(f'Unsafe/missing export file: {rel}')
        data[rel] = path.read_bytes()
        files[rel] = dict(sha256=sha_bytes(data[rel]), bytes=len(data[rel]))
    if sum(len(b) for b in data.values()) > MAX_BUNDLE_BYTES:
        raise ValueError('Export exceeds the intended 10 MiB small-snapshot limit')
    manifest = dict(format='soap_gpu_export_v1', created_at_utc=now(), project_commit=commit,
        plans=plans, files=files, model_7b_digest=lock['digest'],
        scope='Two existing pilot/development cases; original V3 prompt/schema and baseline requests',
        reserved_evaluation_cases_included=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', ZIP_DEFLATED) as archive:
        for rel, value in data.items():
            archive.writestr(rel, value)
        archive.writestr('export_manifest.json', json.dumps(manifest, indent=2) + '\n')
    print(f'Exported {len(data)} allowlisted files: {output}')
    print('No repository credentials, audio, full dataset, or reference checklist was exported.')
    return manifest


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = read(root / 'export_manifest.json')
    if manifest['format'] != 'soap_gpu_export_v1':
        raise ValueError('Unknown bundle format')
    for rel, expected in manifest['files'].items():
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Unsafe bundle path')
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError(f'Bundle checksum mismatch: {rel}')
    allowed = {(case, condition, run_id) for case, run_id in PLANS for condition in ('reference', 'asr')}
    actual = {(p['case_id'], p['condition'], p['run_id']) for p in manifest['plans']}
    if actual != allowed or len(manifest['plans']) != 4:
        raise ValueError('Unexpected experiment plan')
    return manifest


def api(route, payload=None, timeout=60):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(BASE + route,
        data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def gpu_options(cpu_options):
    options = dict(cpu_options)
    if options.pop('num_gpu', None) != 0:
        raise ValueError('Expected exported CPU options with num_gpu=0')
    # Omit the CPU-only override; Ollama decides GPU offload. Verify via /api/ps.
    return options


def gpu_snapshot():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.free,driver_version',
                                    '--format=csv,noheader'], text=True).strip()


def lock_runtime(work):
    work = Path(work)
    runtime = dict(ollama_version=api('/api/version'), jsonschema_version=version('jsonschema'),
                   python=platform.python_version(), platform=platform.platform(),
                   gpu_inventory=subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version',
                                                          '--format=csv,noheader'], text=True).strip())
    path = work / 'runtime_lock.json'
    if path.exists() and read(path) != runtime:
        raise ValueError('GPU runtime changed; preserve outputs and use a new session result directory')
    save(path, runtime)
    return runtime


def prepare_model(root, work, size):
    root, work = Path(root), Path(work)
    manifest = verify_bundle(root)
    if size not in MODELS:
        raise ValueError('Unsupported model size')
    runtime = lock_runtime(work)
    name = MODELS[size]
    tag = next((m for m in api('/api/tags')['models'] if m['name'] == name), None)
    if tag is None:
        raise ValueError(f'Model not installed. Pull {name} in the notebook first')
    if tag.get('details', {}).get('quantization_level') != 'Q4_K_M':
        raise ValueError('Expected Q4_K_M for a controlled quantization comparison')
    if size == '7b' and tag['digest'] != manifest['model_7b_digest']:
        raise ValueError('7B digest differs from the local CPU baseline')
    identity = dict(model_name=name, digest=tag['digest'], details=tag.get('details', {}))
    path = work / 'model_locks' / f'qwen{size}.json'
    if path.exists() and read(path) != identity:
        raise ValueError('Model identity changed; preserve existing lock')
    save(path, identity)
    save(work / 'export_manifest.json', manifest)
    print(f'Locked {name}, Q4_K_M, digest {identity["digest"]}')
    return identity, runtime


def checkpoint(work):
    work = Path(work)
    target = work.parent / (work.name + '.zip')
    with ZipFile(target, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(work.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(work))
    return target


def build_request(cpu_request, size):
    request = copy.deepcopy(cpu_request)
    request['model'] = MODELS[size]
    request['options'] = gpu_options(request['options'])
    request['keep_alive'] = '5m'  # inspect actual GPU residency after generation
    return request


def validate_response(response, schema, allowed_ids, options):
    from jsonschema import Draft202012Validator
    issues, candidate = [], None
    if response.get('done') is not True or response.get('done_reason') != 'stop':
        issues.append('Incomplete or truncated response')
    if response.get('prompt_eval_count', 0) + response.get('eval_count', 0) >= options['num_ctx']:
        issues.append('Possible context saturation')
    try:
        candidate = json.loads(response.get('message', {}).get('content', ''))
    except json.JSONDecodeError as error:
        issues.append(f'Invalid JSON: {error}')
    if candidate is not None:
        errors = list(Draft202012Validator(schema).iter_errors(candidate))
        issues.extend(f'Schema {list(e.path)}: {e.message}' for e in errors)
        if not errors:
            for section, items in candidate.items():
                for index, item in enumerate(items):
                    if not item['text'].strip():
                        issues.append(f'Blank statement: {section}[{index}]')
                    if set(item['evidence_ids']) - allowed_ids:
                        issues.append(f'Unknown citation: {section}[{index}]')
    return candidate, issues


def run_case(root, work, size, case, condition):
    root, work = Path(root), Path(work)
    manifest = verify_bundle(root)
    plan = next((p for p in manifest['plans'] if p['case_id'] == case and p['condition'] == condition), None)
    if plan is None or size not in MODELS:
        raise ValueError('This case/condition/model is not in the development export')
    output = work / f'qwen{size}_v3_gpu_v1' / case / condition
    if output.exists():
        raise FileExistsError(f'Preserve existing run before rerunning: {output}')
    identity, runtime = prepare_model(root, work, size)
    source = read(root / plan['input_path'])
    cpu_request = read(root / plan['cpu_request_path'])
    payload = build_request(cpu_request, size)
    output.mkdir(parents=True)
    save(output / 'request.json', payload)
    save(output / 'cpu_baseline_metadata.json', read(root / plan['cpu_metadata_path']))
    metadata = dict(experiment='qwen_v3_gpu_size_comparison_v1', case_id=case, condition=condition,
        model_size=size, model=identity, runtime=runtime, options=payload['options'],
        export_project_commit=manifest['project_commit'], export_run_id=plan['run_id'],
        runner_sha256=sha(Path(__file__)), export_manifest_sha256=sha(root / 'export_manifest.json'),
        input_sha256=sha(root / plan['input_path']), input_source_sha256=source['source_sha256'],
        prompt_version='v3', prompt_sha256=sha(root / 'prompts/soap_system_v3.txt'),
        schema_sha256=sha(root / 'configs/soap_schema_v2.json'),
        cpu_request_sha256=sha(root / plan['cpu_request_path']),
        execution_changes_from_cpu=['num_gpu=0 removed to enable automatic GPU offload',
            'keep_alive=5m for GPU residency inspection', 'Linux GPU runtime and possibly Ollama version changed'],
        started_at_utc=now(), validation=dict(passed=False, factual_correctness='Not assessed'))
    save(output / 'run_metadata.json', metadata)
    start = time.perf_counter()
    try:
        metadata['gpu_before_load'] = gpu_snapshot()
        tick = time.perf_counter()
        # Empty generation request loads the model; it does not generate a SOAP note.
        load = api('/api/generate', dict(model=MODELS[size], options=payload['options'], keep_alive='5m'), timeout=3600)
        save(output / 'load_response.json', load)
        metadata['preload_wall_seconds'] = time.perf_counter() - tick
        residency = api('/api/ps')
        save(output / 'gpu_residency_before.json', residency)
        running = next((x for x in residency.get('models', []) if x.get('digest') == identity['digest']), None)
        if running is None or running.get('size_vram', 0) <= 0:
            raise ValueError('GPU residency not confirmed; refusing CPU fallback generation')
        metadata['gpu_residency_before'] = running
        print(f'Generating {size} {case}/{condition} on the Kaggle runtime...', flush=True)
        tick = time.perf_counter()
        response = api('/api/chat', payload, timeout=3600)
        metadata['generation_wall_seconds'] = time.perf_counter() - tick
        save(output / 'raw_response.json', response)
        (output / 'raw_output.txt').write_text(response.get('message', {}).get('content', ''), encoding='utf-8')
        after = api('/api/ps')
        save(output / 'gpu_residency_after.json', after)
        candidate, issues = validate_response(response, payload['format'], {u['unit_id'] for u in source['units']}, payload['options'])
        if candidate is not None:
            save(output / 'soap_candidate.json', candidate)
        if not any(x.get('digest') == identity['digest'] and x.get('size_vram', 0) > 0 for x in after.get('models', [])):
            issues.append('GPU residency not confirmed after generation')
        metadata['gpu_after_generation'] = gpu_snapshot()
        metadata['ollama_metrics'] = {k: response.get(k) for k in ('total_duration', 'load_duration',
            'prompt_eval_count', 'prompt_eval_duration', 'eval_count', 'eval_duration')}
        metadata['validation'] = dict(passed=not issues, issues=issues,
            factual_correctness='Not assessed', gpu_memory_residency_confirmed=not any('GPU residency' in i for i in issues),
            full_gpu_offload='Not asserted; inspect residency and server log')
        if issues:
            raise ValueError('Technical validation failed: ' + '; '.join(issues))
    except Exception as error:
        metadata['failure'] = dict(error_type=type(error).__name__, error=str(error))
        metadata['validation']['passed'] = False
        raise
    finally:
        try:
            api('/api/generate', dict(model=MODELS[size], keep_alive=0), timeout=120)
        except Exception as error:
            metadata['unload_error'] = str(error)
        metadata['whole_run_wall_seconds'] = time.perf_counter() - start
        metadata['completed_at_utc'] = now()
        save(output / 'run_metadata.json', metadata)
        print(f'Checkpoint: {checkpoint(work)}', flush=True)
    print('Technical validation PASS; factual support and clinical coverage still require evaluation.')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    export = sub.add_parser('export')
    export.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        export_bundle(Path(__file__).resolve().parents[1], args.output)


if __name__ == '__main__':
    main()
