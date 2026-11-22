"""Describe saved clear-interval ASR errors without rerunning ASR or changing scores."""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import jiwer

FILLERS = {'uh', 'um', 'erm', 'er', 'hmm', 'mm', 'mhm'}
COUNTS = ('reference_words', 'substitutions', 'deletions', 'insertions')


def analyse(report):
    if report.get('policy', {}).get('policy_id') != 'clear_intervals_spelling_v2':
        raise ValueError('Unexpected scoring policy')
    if report.get('jiwer_version') != version('jiwer'):
        raise ValueError('Use the same jiwer version recorded in the scoring report')
    rows = report['per_speaker']
    pairs = [(row['case_id'], row['speaker']) for row in rows]
    if len(set(pairs)) != len(pairs):
        raise ValueError('Duplicate case/speaker row')
    totals = Counter()
    patterns = Counter()
    blocks = []
    deleted = Counter()
    inserted = Counter()
    substitutions = Counter()
    for row in rows:
        score = jiwer.process_words(row['normalized_reference'], row['normalized_hypothesis'])
        actual = dict(reference_words=score.hits+score.substitutions+score.deletions,
                      substitutions=score.substitutions, deletions=score.deletions, insertions=score.insertions)
        if any(actual[key] != row[key] for key in COUNTS) or not math.isclose(score.wer, row['wer'], abs_tol=1e-12):
            raise ValueError('Saved score does not reproduce: '+row['case_id']+'/'+row['speaker'])
        totals.update(actual)
        ref, hyp = score.references[0], score.hypotheses[0]
        for chunk in score.alignments[0]:
            if chunk.type == 'equal':
                continue
            r = ref[chunk.ref_start_idx:chunk.ref_end_idx]
            h = hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]
            patterns[(chunk.type, ' '.join(r), ' '.join(h))] += 1
            if chunk.type == 'delete':
                deleted.update(r)
            elif chunk.type == 'insert':
                inserted.update(h)
            else:
                substitutions.update(zip(r, h))
            blocks.append(dict(case_id=row['case_id'], speaker=row['speaker'], kind=chunk.type,
                reference=' '.join(r), hypothesis=' '.join(h),
                reference_start_index=chunk.ref_start_idx, reference_end_index=chunk.ref_end_idx,
                reference_context=' '.join(ref[max(0,chunk.ref_start_idx-6):chunk.ref_end_idx+6]),
                hypothesis_context=' '.join(hyp[max(0,chunk.hyp_start_idx-6):chunk.hyp_end_idx+6])))
    if any(totals[key] != report['overall'][key] for key in COUNTS):
        raise ValueError('Pooled report counts disagree with reproduced speaker counts')
    errors = sum(totals[key] for key in ('substitutions','deletions','insertions'))
    if not math.isclose(errors/totals['reference_words'], report['overall']['wer'], abs_tol=1e-12):
        raise ValueError('Pooled WER disagrees')
    summary = dict(speaker_rows=len(rows), cases=len({p[0] for p in pairs}),
        reproduced_counts=dict(totals), errors=errors, wer=errors/totals['reference_words'],
        deletion_fraction_of_errors=totals['deletions']/errors if errors else 0,
        deleted_filler_tokens=sum(n for word,n in deleted.items() if word in FILLERS),
        top_deleted_tokens=deleted.most_common(30), top_inserted_tokens=inserted.most_common(20),
        top_substitutions=[dict(reference=r,hypothesis=h,count=n) for (r,h),n in substitutions.most_common(30)],
        limitations=['Patterns describe the saved normalized clear-interval texts only',
            'Alignment chunks and token indices are not original audio timestamps',
            'A token mismatch does not establish clinical significance or its cause',
            'Do not change the scoring normalization or exclusions to improve results'])
    pattern_rows=[dict(kind=k[0],reference=k[1],hypothesis=k[2],occurrences=n)
                  for k,n in patterns.most_common()]
    return summary, blocks, pattern_rows


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]) if rows else ['no_error_blocks'])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Preserve existing output: '+str(args.output))
    report_bytes=args.report.read_bytes()
    summary, blocks, patterns=analyse(json.loads(report_bytes.decode('utf-8-sig')))
    summary.update(report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),jiwer_version=version('jiwer'))
    args.output.mkdir(parents=True)
    (args.output/'error_pattern_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    write_csv(args.output/'error_blocks.csv',blocks)
    write_csv(args.output/'repeated_error_patterns.csv',patterns)
    print(f"Reproduced {summary['speaker_rows']} speaker rows / {summary['cases']} cases.")
    print(f"WER {summary['wer']:.2%}; S={summary['reproduced_counts']['substitutions']}, D={summary['reproduced_counts']['deletions']}, I={summary['reproduced_counts']['insertions']}.")
    print(f"Deleted filler tokens: {summary['deleted_filler_tokens']}; total deletions: {summary['reproduced_counts']['deletions']}.")
    print('Reports:',args.output.resolve())


if __name__=='__main__':
    main()
