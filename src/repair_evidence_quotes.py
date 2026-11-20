"""Propose unique exact-quote ID repairs without changing any original run files.
Usage: python src/repair_evidence_quotes.py --run-dir RESULTS_ASR_DIRECTORY
No model calls. Output is a separate audit, not a validated SOAP note.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import re


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def parse_units(content):
    units = {}
    for line in content.splitlines():
        match = re.fullmatch(r'\[([^]]+)\] ([^:]+): (.*)', line)
        if not match:
            raise ValueError('Unexpected transcript line; no repair attempted')
        uid, speaker, text = match.groups()
        if uid in units:
            raise ValueError('Duplicate unit ID in a window')
        units[uid] = dict(speaker=speaker, text=text)
    return units


def propose(fact, units):
    revised = copy.deepcopy(fact)
    changes, failures = [], []
    for evidence in revised['evidence']:
        original = evidence['unit_id']
        quote = evidence['quote']
        if not quote.strip():
            failures.append(dict(original_id=original, reason='blank_quote'))
            continue
        if original in units and quote in units[original]['text']:
            continue
        matches = [uid for uid, unit in units.items() if quote in unit['text']]
        if len(matches) != 1:
            failures.append(dict(original_id=original,
                reason='no_exact_match' if not matches else 'ambiguous_exact_matches',
                matches=matches))
            continue
        replacement = matches[0]
        changes.append(dict(original_id=original, proposed_id=replacement,
            quote=quote, match_count=1, speaker=units[replacement]['speaker']))
        evidence['unit_id'] = replacement
    ids = [e['unit_id'] for e in revised['evidence']]
    if len(set(ids)) != len(ids):
        failures.append(dict(reason='duplicate_evidence_ids_after_repair'))
    return dict(original_fact=fact, proposed_fact=revised,
                changes=changes, unresolved=failures,
                quotation_presence_recovered=bool(changes) and not failures,
                semantic_support='Not assessed; unique quotation presence does not verify the claim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    source = args.run_dir.resolve()
    destination = (args.output_dir or source.with_name(source.name + '_quote_repair_audit_v1')).resolve()
    if not source.is_dir():
        parser.error('Run directory does not exist')
    if destination == source or destination.is_relative_to(source):
        parser.error('Output must be outside the original run directory')
    if destination.exists():
        parser.error('Output directory already exists; preserve it')
    proposals, unrecovered, accepted = [], [], []
    hashes = {}
    all_units = {}
    chunks = sorted(source.glob('chunk_*'))
    if not chunks:
        parser.error('No chunk subdirectories found')
    for chunk in chunks:
        request_path = chunk / 'request.json'
        rejected_path = chunk / 'rejected_facts.json'
        accepted_path = chunk / 'accepted_facts.json'
        request = load(request_path)
        units = parse_units(request['messages'][1]['content'])
        for uid, unit in units.items():
            if uid in all_units and all_units[uid] != unit:
                raise ValueError('Inconsistent transcript text across windows')
            all_units[uid] = unit
        for path in (request_path, rejected_path, accepted_path):
            hashes[path.relative_to(source).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        for fact in load(accepted_path):
            if not all(e['unit_id'] in units and e['quote'].strip() and
                       e['quote'] in units[e['unit_id']]['text'] for e in fact['evidence']):
                raise ValueError('An originally accepted fact failed quotation validation')
            accepted.append(fact)
        for fact in load(rejected_path):
            record = dict(chunk=chunk.name, **propose(fact, units))
            (proposals if record['quotation_presence_recovered'] else unrecovered).append(record)
    # No re-ranking, reclassification, paraphrasing or silent insertion into SOAP.
    report = dict(
        audit='unique_exact_quote_id_repair_v1', source_directory=str(source),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_file_hashes=hashes, original_accepted_records=len(accepted),
        recovered_quotation_records=len(proposals), still_rejected_records=len(unrecovered),
        source_unit_count=len(all_units), semantic_support='Not assessed',
        limitations=[
            'A real quote may still fail to support its paired statement.',
            'No factual or section-placement corrections were made.',
            'No new SOAP candidate was generated; original model outputs remain unchanged.',
            'Only a unique exact match within the same extraction window permits an ID proposal.',
            'Joined, edited, absent or ambiguous quotations remain rejected.'])
    destination.mkdir(parents=True)
    for name, value in [('audit_summary.json', report),
                        ('quote_id_repair_proposals.json', proposals),
                        ('still_rejected_facts.json', unrecovered)]:
        (destination / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Unique exact-quote repair proposals: {len(proposals)}')
    print(f'Still rejected: {len(unrecovered)}')
    print('These are citation repair proposals, not semantically verified facts.')
    print(f'Audit outputs: {destination}')


if __name__ == '__main__':
    main()
