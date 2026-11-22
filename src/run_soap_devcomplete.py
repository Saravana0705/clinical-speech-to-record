"""Frozen 14B V3 baseline on the seven remaining non-pilot development consultations.
CLI export only; Kaggle executes the exported snapshot through the notebook.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import importlib.util
import json
import subprocess
import time

_spec = importlib.util.spec_from_file_location('devcomplete_base', Path(__file__).with_name('run_soap_kaggle.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

EXPECTED_OLLAMA = '0.40.16'
EXPECTED_DIGEST = '7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6'
DATASET_COMMIT = 'cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5'
PREPARATION_SCRIPT_SHA = 'bc63afd2e40253c5f30a77581ac720a047049baa66c23aac577be542d6322164'
PROMPT_TEXT_SHA = '1583fff90fb67b628801f57946a23150226fe72200c72635cea349a5301e434d'
SCHEMA_CANONICAL_SHA = '2cddd61cad344054d306ddeb178a249d40495e7efce2d819091cce264575d310'
RUN_ID = 'devcomplete_20261122_01'
CASES = ('day1_consultation07', 'day1_consultation09', 'day2_consultation08', 'day3_consultation04', 'day4_consultation02', 'day5_consultation02', 'day5_consultation06')
JOBS = [(case, condition) for case in CASES for condition in ('reference', 'asr')]
OPTIONS = dict(temperature=0, seed=20261013, num_ctx=16384, num_predict=3072, num_thread=4)
INPUT_PINS = {'day1_consultation07/reference': {'sha256': 'a1c1587f45a02c267a8b2cbb923d02643840e10757e855a3c2e1c59721f4cfa9', 'units': 175}, 'day1_consultation07/asr': {'sha256': '58ac6ab764d11a3b6319588793640c2ff6c70cadb9d2d48702cf090eac4e8fd6', 'units': 225}, 'day1_consultation09/reference': {'sha256': 'ffdf7372e113d65b53542b54d024bd2735645342ea3507e739b5da351884913f', 'units': 113}, 'day1_consultation09/asr': {'sha256': '088d148d432dd5bcbbca46c3dfc3c9792825b003dcac067f384d001c4c24664f', 'units': 107}, 'day2_consultation08/reference': {'sha256': 'b044e4bf85a086b4b7fa9e8ae95fbaf348e101c83267085a7a166fe037fe8769', 'units': 133}, 'day2_consultation08/asr': {'sha256': 'a1ff28d1dc507dec79f7f346849ccb85facbb0efe0aa75876198548713952536', 'units': 118}, 'day3_consultation04/reference': {'sha256': '6d645d34ceb39bb776fd241b3ed80d1174c818fbc0bce911e4ab6fc3b7b5bb25', 'units': 97}, 'day3_consultation04/asr': {'sha256': '238b9e8fe30450b9acff38e09469403aacce239c8db3d44f7e538627e43b50b8', 'units': 81}, 'day4_consultation02/reference': {'sha256': '9d7c0f8a5b9dcd859684f6a1185cb51f0a2492f7f608e28dd44b8e8b17cdc9d0', 'units': 166}, 'day4_consultation02/asr': {'sha256': 'f463f9ec1d9398f373569a2d585f69f8e24386ac8a9e3fd1ec7dfda1735918bf', 'units': 145}, 'day5_consultation02/reference': {'sha256': 'bee32548861e50d064f20c04e3f0cd25000dbd5c42a2dc28117a524d941b3486', 'units': 131}, 'day5_consultation02/asr': {'sha256': '434e7a77f3e848914f30efa9990a14031207476b5a022413dba0fa04647cfac2', 'units': 131}, 'day5_consultation06/reference': {'sha256': 'a373adeef4c4b93ef437611a2241516233d8329b1dad1c9363dc8c7f86aeaae2', 'units': 142}, 'day5_consultation06/asr': {'sha256': '128a17f762f17612a5e782038885ce72687f8a64abb0b92f6ad3ad3e91a1ee3c', 'units': 131}}

STATIC_FILES = ['src/run_soap_kaggle.py', 'src/run_soap_devcomplete.py',
                'configs/soap_schema_v2.json', 'configs/primock57_split_v1.json',
                'prompts/soap_system_v3.txt']


def input_path(case, condition):
    return f'data/processed/soap_inputs_v1_{RUN_ID}/{case}/{condition}_input.json'


def allowed_files():
    return STATIC_FILES + [input_path(case, condition) for case, condition in JOBS]


def check_sources(root):
    root = Path(root).resolve()
    split = base.read(root / 'configs/primock57_split_v1.json')
    if split['dataset_commit'] != DATASET_COMMIT or set(CASES) != set(split['development']) - set(split['pilot']) or bool(set(CASES) & set(split['evaluation_reserved'])):
        raise ValueError('Dataset/split mismatch: only the seven specified non-pilot development cases are allowed')
    if set(CASES) & set(split.get('evaluation_reserved', [])):
        raise ValueError('Reserved evaluation case is not allowed')
    prompt = (root / 'prompts/soap_system_v3.txt').read_text(encoding='utf-8')
    schema = base.read(root / 'configs/soap_schema_v2.json')
    if base.sha_bytes(prompt.encode('utf-8')) != PROMPT_TEXT_SHA:
        raise ValueError('V3 prompt content differs from the frozen baseline')
    canonical = json.dumps(schema, sort_keys=True, separators=(',', ':')).encode('utf-8')
    if base.sha_bytes(canonical) != SCHEMA_CANONICAL_SHA:
        raise ValueError('Schema differs from the frozen V2 baseline')
    for case, condition in JOBS:
        path = root / input_path(case, condition)
        pin = INPUT_PINS[f'{case}/{condition}']
        if base.sha(path) != pin['sha256']:
            raise ValueError('Input differs from the reviewed snapshot: ' + str(path))
        source = base.read(path)
        if (source['case_id'], source['condition'], source['dataset_commit']) != (case, condition, DATASET_COMMIT):
            raise ValueError('Input identity mismatch')
        if source['preparation_script_sha256'] != PREPARATION_SCRIPT_SHA:
            raise ValueError('Preparation script mismatch')
        units = source['units']
        if len(units) != pin['units'] or len({u['unit_id'] for u in units}) != len(units):
            raise ValueError('Input unit count/uniqueness mismatch')
        for unit in units:
            if not unit['unit_id'].startswith(case + '_') or not isinstance(unit['text'], str):
                raise ValueError('Invalid source unit')
    return prompt, schema


def export_bundle(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserve existing export: {output}')
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip():
        raise ValueError('Commit pending changes before export')
    check_sources(repo)
    files = {}
    data = {}
    for rel in allowed_files():
        path = repo / rel
        if path.is_symlink() or not path.resolve().is_relative_to(repo) or not path.is_file():
            raise ValueError('Missing/unsafe export path: ' + rel)
        data[rel] = path.read_bytes()
        files[rel] = dict(sha256=base.sha_bytes(data[rel]), bytes=len(data[rel]))
    if sum(map(len, data.values())) > 10 * 1024 * 1024:
        raise ValueError('Export exceeds the 10 MiB small-bundle limit')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = dict(format='soap_devcomplete_v1', jobs=JOBS, run_id=RUN_ID, project_commit=commit,
        created_at_utc=base.now(), files=files, expected_ollama=EXPECTED_OLLAMA,
        expected_digest=EXPECTED_DIGEST, options=OPTIONS, prompt_version='v3',
        schema_version='v2', scope='Remaining seven non-pilot development cases; development only',
        coverage_checklist_included=False, reserved_consultation_inputs_included=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', ZIP_DEFLATED) as z:
        for rel, value in data.items():
            z.writestr(rel, value)
        z.writestr('devcomplete_manifest.json', json.dumps(manifest, indent=2) + '\n')
    print('Private development bundle:', output)
    print('Fourteen input runs; V3 prompt/schema/options frozen; coverage checklist excluded.')
    return manifest


def verify_bundle(root):
    root = Path(root).resolve()
    manifest = base.read(root / 'devcomplete_manifest.json')
    if (manifest['format'] != 'soap_devcomplete_v1' or manifest['jobs'] != [list(j) for j in JOBS]
            or set(manifest['files']) != set(allowed_files()) or manifest['options'] != OPTIONS
            or manifest['prompt_version'] != 'v3' or manifest['run_id'] != RUN_ID
            or manifest['expected_ollama'] != EXPECTED_OLLAMA
            or manifest['expected_digest'] != EXPECTED_DIGEST):
        raise ValueError('Unexpected experiment manifest')
    for rel, expected in manifest['files'].items():
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Unsafe bundle member')
        if path.stat().st_size != expected['bytes'] or base.sha(path) != expected['sha256']:
            raise ValueError('Bundle checksum mismatch: ' + rel)
    check_sources(root)
    return manifest


def build_request(root, source):
    schema = base.read(Path(root) / 'configs/soap_schema_v2.json')
    prompt = (Path(root) / 'prompts/soap_system_v3.txt').read_text(encoding='utf-8')
    return dict(model=base.MODELS['14b'],
        messages=[dict(role='system', content=prompt + '\n\nOutput JSON schema:\n' + json.dumps(schema)),
                  dict(role='user', content=base.input_message(source))],
        format=schema, options=dict(OPTIONS), stream=False, keep_alive='5m')


def check_identity(identity, runtime):
    if identity['digest'] != EXPECTED_DIGEST or identity['details'].get('quantization_level') != 'Q4_K_M':
        raise ValueError('Model identity differs from the frozen 14B baseline')
    if runtime['ollama_version']['version'] != EXPECTED_OLLAMA:
        raise ValueError('Ollama version differs from the pinned runtime')


def prepare_model(root, work):
    verify_bundle(root)
    runtime = base.lock_runtime(work)
    name = base.MODELS['14b']
    tag = next((m for m in base.api('/api/tags')['models'] if m['name'] == name), None)
    if tag is None:
        raise ValueError('Pull qwen2.5:14b before generation')
    identity = dict(model_name=name, digest=tag['digest'], details=tag.get('details', {}))
    check_identity(identity, runtime)
    path = Path(work) / 'model_lock.json'
    if path.exists() and base.read(path) != identity:
        raise ValueError('Preserve existing model lock; identity changed')
    base.save(path, identity)
    return identity, runtime


def output_folder(work, case, condition):
    return Path(work) / 'qwen14b_v3_devcomplete_v1' / case / condition


def run_case(root, work, case, condition):
    prompt_version = "v3"
    root, work = Path(root), Path(work)
    manifest = verify_bundle(root)
    experiment = manifest
    if (case, condition) not in JOBS:
        raise ValueError('Job is not in this experiment')
    output = output_folder(work, case, condition)
    if output.exists():
        raise FileExistsError(f'Preserve existing result; do not rerun: {output}')
    identity, runtime = prepare_model(root, work)
    check_identity(identity, runtime)
    plan = dict(input_path=input_path(case, condition))
    source = base.read(root / plan['input_path'])
    payload = build_request(root, source)
    output.mkdir(parents=True)
    base.save(output / 'request.json', payload)
    prompt_path = root / f'prompts/soap_system_{prompt_version}.txt'
    meta = dict(experiment='qwen14b_devcomplete_v1', case_id=case, condition=condition,
        model=identity, runtime=runtime, prompt_version=prompt_version,
        prompt_sha256=base.sha(prompt_path), input_sha256=base.sha(root / plan['input_path']),
        schema_sha256=base.sha(root / 'configs/soap_schema_v2.json'),
        input_source_sha256=source['source_sha256'], export_project_commit=experiment['project_commit'],
        runner_sha256=base.sha(Path(__file__)), base_runner_sha256=base.sha(Path(base.__file__)),
        experiment_manifest_sha256=base.sha(root / 'devcomplete_manifest.json'),
        options=payload['options'], started_at_utc=base.now(),
        validation=dict(passed=False, factual_correctness='Not assessed'))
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
            {u['unit_id'] for u in source['units']}, payload['options'])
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
    return output


def finalize(root, work):
    root, work = Path(root), Path(work)
    manifest = verify_bundle(root)
    runtime = base.read(work / 'runtime_lock.json')
    validated = []
    for case, condition in JOBS:
        folder = output_folder(work, case, condition)
        meta = base.read(folder / 'run_metadata.json')
        req = base.read(folder / 'request.json')
        raw = base.read(folder / 'raw_response.json')
        candidate = base.read(folder / 'soap_candidate.json')
        source_path = root / input_path(case, condition)
        source = base.read(source_path)
        check_identity(meta['model'], meta['runtime'])
        if (meta['case_id'], meta['condition'], meta['prompt_version']) != (case, condition, 'v3'):
            raise ValueError('Run identity mismatch')
        if req != build_request(root, source) or meta['runtime'] != runtime:
            raise ValueError('Request/runtime mismatch: ' + str(folder))
        expected_hashes = dict(input_sha256=base.sha(source_path),
            prompt_sha256=base.sha(root / 'prompts/soap_system_v3.txt'),
            schema_sha256=base.sha(root / 'configs/soap_schema_v2.json'),
            runner_sha256=base.sha(Path(__file__)), base_runner_sha256=base.sha(Path(base.__file__)),
            experiment_manifest_sha256=base.sha(root / 'devcomplete_manifest.json'))
        if any(meta.get(key) != value for key, value in expected_hashes.items()):
            raise ValueError('Run provenance mismatch: ' + str(folder))
        parsed, issues = base.validate_response(raw, req['format'],
            {u['unit_id'] for u in source['units']}, req['options'])
        if issues or candidate != parsed or not meta['validation']['passed']:
            raise ValueError('Technical validation failed: ' + str(folder))
        for stage in ('before', 'after'):
            residency = base.read(folder / f'gpu_residency_{stage}.json')
            if not any(m.get('digest') == EXPECTED_DIGEST and m.get('size_vram', 0) > 0
                       for m in residency.get('models', [])):
                raise ValueError('Missing GPU residency confirmation')
        validated.append(dict(case_id=case, condition=condition,
            candidate_sha256=base.sha(folder / 'soap_candidate.json'),
            metadata_sha256=base.sha(folder / 'run_metadata.json')))
        print('PASS', case, condition)
    archive = work.parent / (work.name + '_COMPLETE.zip')
    if archive.exists():
        raise FileExistsError(f'Final archive exists; download it: {archive}')
    base.save(work / 'completion_manifest.json', dict(expected_jobs=14, validated_jobs=len(validated),
        runs=validated, created_at_utc=base.now(), factual_correctness='Not assessed'))
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for file in sorted(work.rglob('*')):
            if file.is_file():
                z.write(file, file.relative_to(work))
    print('14/14 technically validated. DOWNLOAD:', archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['export'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    export_bundle(Path(__file__).resolve().parents[1], args.output)


if __name__ == '__main__':
    main()
