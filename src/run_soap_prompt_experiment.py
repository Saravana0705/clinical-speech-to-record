"""Controlled 14B V3/V6 prompt experiment. Offline export and validation CLI."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import importlib.util
import json
import tempfile
import time

_spec = importlib.util.spec_from_file_location(
    'soap_prompt_base', Path(__file__).with_name('run_soap_kaggle.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

EXPECTED_OLLAMA = '0.40.16'
EXPECTED_DIGEST = '7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6'
# Counterbalance prompt order across the two development inputs.
JOBS = [('v3', 'day2_consultation07', 'asr'),
        ('v6', 'day2_consultation07', 'asr'),
        ('v6', 'day3_consultation06', 'reference'),
        ('v3', 'day3_consultation06', 'reference')]
EXTRA_FILES = ['src/run_soap_prompt_experiment.py', 'prompts/soap_system_v6.txt']


def export_bundle(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Preserve existing export: {output}')
    # Reuse the fixed allowlist and baseline/input/hash checks of the V3 exporter.
    with tempfile.TemporaryDirectory() as td:
        old_zip = Path(td) / 'base.zip'
        manifest = base.export_bundle(repo, old_zip)
        extra = {}
        for rel in EXTRA_FILES:
            p = repo / rel
            if p.is_symlink() or not p.resolve().is_relative_to(repo) or not p.is_file():
                raise ValueError('Missing/unsafe experiment file: ' + rel)
            extra[rel] = p.read_bytes()
        exp = dict(format='soap_prompt_comparison_v1', jobs=JOBS,
            project_commit=manifest['project_commit'], created_at_utc=base.now(),
            expected_ollama=EXPECTED_OLLAMA, expected_digest=EXPECTED_DIGEST,
            files={rel: dict(sha256=base.sha_bytes(data), bytes=len(data))
                   for rel, data in extra.items()},
            hypothesis='Prompt-only development comparison; factual correctness not assessed')
        output.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(old_zip) as old, ZipFile(output, 'x', ZIP_DEFLATED) as new:
            for name in old.namelist():
                new.writestr(name, old.read(name))
            for name, data in extra.items():
                new.writestr(name, data)
            new.writestr('prompt_experiment_manifest.json', json.dumps(exp, indent=2) + '\n')
    print('Upload this new PRIVATE input bundle:', output)
    return exp


def verify_bundle(root):
    root = Path(root).resolve()
    original = base.verify_bundle(root)
    exp = base.read(root / 'prompt_experiment_manifest.json')
    if (exp['format'] != 'soap_prompt_comparison_v1' or
            exp['jobs'] != [list(j) for j in JOBS] or
            exp['expected_ollama'] != EXPECTED_OLLAMA or
            exp['expected_digest'] != EXPECTED_DIGEST or
            exp['project_commit'] != original['project_commit'] or
            set(exp['files']) != set(EXTRA_FILES)):
        raise ValueError('Unexpected prompt experiment manifest')
    for rel, expected in exp['files'].items():
        path = root / rel
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Unsafe experiment path')
        if path.stat().st_size != expected['bytes'] or base.sha(path) != expected['sha256']:
            raise ValueError('Experiment checksum mismatch: ' + rel)
    return original, exp


def build_request(root, cpu, prompt_version):
    if prompt_version not in ('v3', 'v6'):
        raise ValueError('Only V3 and V6 are in this experiment')
    payload = base.build_request(cpu, '14b')
    if prompt_version == 'v6':
        prompt = (Path(root) / 'prompts/soap_system_v6.txt').read_text(encoding='utf-8')
        payload['messages'][0]['content'] = prompt + '\n\nOutput JSON schema:\n' + json.dumps(payload['format'])
    return payload


def output_folder(work, prompt, case, condition):
    return Path(work) / f'qwen14b_{prompt}_promptcheck_v1' / case / condition


def check_identity(identity, runtime):
    if identity['digest'] != EXPECTED_DIGEST:
        raise ValueError('14B model digest differs from the previous baseline')
    if runtime['ollama_version']['version'] != EXPECTED_OLLAMA:
        raise ValueError('Ollama version differs from the pinned experiment')


def run_case(root, work, prompt_version, case, condition):
    root, work = Path(root), Path(work)
    manifest, experiment = verify_bundle(root)
    if (prompt_version, case, condition) not in JOBS:
        raise ValueError('Job is not in this experiment')
    output = output_folder(work, prompt_version, case, condition)
    if output.exists():
        raise FileExistsError(f'Preserve existing result; do not rerun: {output}')
    identity, runtime = base.prepare_model(root, work, '14b')
    check_identity(identity, runtime)
    plan = next(p for p in manifest['plans'] if p['case_id'] == case and p['condition'] == condition)
    source = base.read(root / plan['input_path'])
    payload = build_request(root, base.read(root / plan['cpu_request_path']), prompt_version)
    output.mkdir(parents=True)
    base.save(output / 'request.json', payload)
    prompt_path = root / f'prompts/soap_system_{prompt_version}.txt'
    meta = dict(experiment='qwen14b_prompt_comparison_v1', case_id=case, condition=condition,
        model=identity, runtime=runtime, prompt_version=prompt_version,
        prompt_sha256=base.sha(prompt_path), input_sha256=base.sha(root / plan['input_path']),
        schema_sha256=base.sha(root / 'configs/soap_schema_v2.json'),
        input_source_sha256=source['source_sha256'], export_project_commit=experiment['project_commit'],
        runner_sha256=base.sha(Path(__file__)), base_runner_sha256=base.sha(Path(base.__file__)),
        experiment_manifest_sha256=base.sha(root / 'prompt_experiment_manifest.json'),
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
    manifest, exp = verify_bundle(root)
    runtime = base.read(work / 'runtime_lock.json')
    validated = []
    for prompt, case, condition in JOBS:
        folder = output_folder(work, prompt, case, condition)
        meta = base.read(folder / 'run_metadata.json')
        request = base.read(folder / 'request.json')
        response = base.read(folder / 'raw_response.json')
        candidate = base.read(folder / 'soap_candidate.json')
        plan = next(p for p in manifest['plans'] if p['case_id'] == case and p['condition'] == condition)
        source = base.read(root / plan['input_path'])
        expected = build_request(root, base.read(root / plan['cpu_request_path']), prompt)
        check_identity(meta['model'], meta['runtime'])
        if request != expected or meta['runtime'] != runtime:
            raise ValueError('Request or runtime changed: ' + str(folder))
        if (meta['case_id'], meta['condition'], meta['prompt_version']) != (case, condition, prompt):
            raise ValueError('Run identity mismatch: ' + str(folder))
        hashes = dict(input_sha256=base.sha(root / plan['input_path']),
            prompt_sha256=base.sha(root / f'prompts/soap_system_{prompt}.txt'),
            schema_sha256=base.sha(root / 'configs/soap_schema_v2.json'),
            runner_sha256=base.sha(Path(__file__)), base_runner_sha256=base.sha(Path(base.__file__)),
            experiment_manifest_sha256=base.sha(root / 'prompt_experiment_manifest.json'))
        if any(meta.get(k) != v for k, v in hashes.items()):
            raise ValueError('Provenance checksum mismatch: ' + str(folder))
        parsed, issues = base.validate_response(response, request['format'],
            {u['unit_id'] for u in source['units']}, request['options'])
        if issues or parsed != candidate or not meta['validation']['passed']:
            raise ValueError('Incomplete or technically invalid run: ' + str(folder))
        for stage in ('before', 'after'):
            residency = base.read(folder / f'gpu_residency_{stage}.json')
            if not any(m.get('digest') == EXPECTED_DIGEST and m.get('size_vram', 0) > 0
                       for m in residency.get('models', [])):
                raise ValueError('Missing GPU confirmation: ' + str(folder))
        validated.append(dict(prompt_version=prompt, case_id=case, condition=condition,
            candidate_sha256=base.sha(folder / 'soap_candidate.json'),
            metadata_sha256=base.sha(folder / 'run_metadata.json')))
        print('PASS', prompt, case, condition)
    archive = work.parent / (work.name + '_COMPLETE.zip')
    if archive.exists():
        raise FileExistsError(f'Final archive already exists; download it: {archive}')
    base.save(work / 'completion_manifest.json', dict(expected_jobs=4, validated_jobs=len(validated),
        runs=validated, created_at_utc=base.now(), factual_correctness='Not assessed'))
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for file in sorted(work.rglob('*')):
            if file.is_file():
                z.write(file, file.relative_to(work))
    print('4/4 technically validated. DOWNLOAD:', archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['export'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export_bundle(Path(__file__).resolve().parents[1], args.output)


if __name__ == '__main__':
    main()
