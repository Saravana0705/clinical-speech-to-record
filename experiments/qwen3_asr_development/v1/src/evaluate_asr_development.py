"""Prepare seven development references and score all 12 with the frozen pilot policy."""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import unicodedata
import wave

ROOT = Path(__file__).resolve().parents[1]
DATASET_COMMIT = 'cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5'
DEVELOPMENT = ('day1_consultation07','day1_consultation08','day1_consultation09',
    'day2_consultation07','day2_consultation08','day3_consultation04','day3_consultation06',
    'day4_consultation02','day4_consultation04','day5_consultation02','day5_consultation06','day5_consultation08')
PILOT = ('day1_consultation08','day2_consultation07','day3_consultation06','day4_consultation04','day5_consultation08')
ASR_EXPERIMENT = 'small_en_cpu_int8_words_v2'
TAGS = ('<UNSURE>','<UNIN/>','<INAUDIBLE_SPEECH/>')
LEGACY_HASHES = {
    'parse_pilot_transcript.py':'c49d019c34e4140aa34e4a7a0a8ec5022a746c7e42ad245cfcb8052255107641',
    'score_asr_pilot.py':'00ea5efd31747f99d6c87a7f833d49a59340c13c55abde950829b3b894e2a03c',
    'rescore_pilot_spelling.py':'e6dc26e65bff276f22c765c46b59c1f1c50089dfa03f4ac449e7082c45481b7c',
    'score_pilot_cer.py':'87ef7cf613ef185a482b16570bb6b5f578f4dbe0cec1f46dfce47e20caf3725f',
}
WORD_COUNTS = ('reference_words','substitutions','deletions','insertions')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def legacy_report_path(root):
    return Path(root)/'results/evaluation/asr_clear_intervals_spelling_v2/pilot_wer_report.json'


def reference_path(root, case):
    folder = 'pilot' if case in PILOT else 'development'
    return Path(root)/f'data/processed/primock57/{folder}/{case}_reference_transcript.json'


def asr_path(root, case):
    return Path(root)/f'results/asr/{ASR_EXPERIMENT}/{case}/asr_transcript.json'


def check_sources(root, clean=True):
    root = Path(root)
    split = read(root/'configs/primock57_split_v1.json')
    if (split['dataset_commit'] != DATASET_COMMIT or set(split['development']) != set(DEVELOPMENT)
            or len(split['development']) != 12 or set(split['pilot']) != set(PILOT)
            or len(split['pilot']) != 5 or len(set(split['evaluation_reserved'])) != 45
            or set(split['development']) & set(split['evaluation_reserved'])):
        raise ValueError('Unexpected development/pilot/reserved allocation')
    if clean and subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip():
        raise ValueError('Commit pending code/notebook changes first')
    for name, expected in LEGACY_HASHES.items():
        actual = hashlib.sha256((root/'src'/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
        if actual != expected:
            raise ValueError('Original scoring/parser source changed since upload: '+name)
    old = read(legacy_report_path(root))
    if old['policy']['policy_id'] != 'clear_intervals_spelling_v2':
        raise ValueError('Expected the existing spelling-v2 pilot report')
    if old['jiwer_version'] != version('jiwer'):
        raise ValueError('Installed jiwer differs from the saved pilot report; do not change packages blindly')
    if {r['case_id'] for r in old['per_case']} != set(PILOT):
        raise ValueError('Saved pilot report does not contain exactly the five pilot cases')
    first = None
    for case in DEVELOPMENT:
        asr = read(asr_path(root,case))
        if (asr['case_id'] != case or asr['dataset_commit'] != DATASET_COMMIT
                or asr['experiment_id'] != ASR_EXPERIMENT or not asr['transcription_settings']['word_timestamps']):
            raise ValueError('ASR identity/word-timestamp mismatch: '+case)
        identity = {k:asr[k] for k in ('model','device','compute_type','cpu_threads','packages','python','transcription_settings')}
        if first is None:
            first = identity
        elif identity != first:
            raise ValueError('ASR configuration/runtime differs across cases: '+case)
    expected_parser = 'praatio '+version('praatio')
    for case in PILOT:
        if read(reference_path(root,case))['parser'] != expected_parser:
            raise ValueError('praatio version differs from existing pilot references')
    return split, old


def parse_reference(root, case):
    from praatio import textgrid
    root = Path(root)
    if case not in set(DEVELOPMENT)-set(PILOT):
        raise ValueError('Only seven non-pilot development references may be created')
    utterances, sources, counts = [], [], {}
    for role in ('doctor','patient'):
        transcript = root/f'data/raw/primock57/transcripts/{case}_{role}.TextGrid'
        audio_path = root/f'data/raw/primock57/audio/{case}_{role}.wav'
        with wave.open(str(audio_path),'rb') as audio:
            duration = audio.getnframes()/audio.getframerate()
        grid = textgrid.openTextgrid(str(transcript),includeEmptyIntervals=True)
        if tuple(grid.tierNames) != ('Speaker',):
            raise ValueError('Unexpected TextGrid tier: '+str(transcript))
        tier = grid.getTier('Speaker')
        if not isinstance(tier,textgrid.IntervalTier):
            raise ValueError('Expected IntervalTier')
        previous_end, empty = None, 0
        for index,(start,end,label) in enumerate(tier.entries,1):
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration+0.1):
                raise ValueError('Invalid reference timing')
            if previous_end is not None and start < previous_end-0.000001:
                raise ValueError('Within-speaker interval overlap')
            previous_end = end
            if not label.strip():
                empty += 1
                continue
            utterances.append(dict(utterance_id=f'{case}_{role}_{index:04d}',speaker=role,
                start_seconds=start,end_seconds=end,text=label,
                contains_unsure_tag='<UNSURE>' in label,contains_unintelligible_tag='<UNIN/>' in label,
                contains_inaudible_speech_tag='<INAUDIBLE_SPEECH/>' in label,
                source_interval_index=index,source_path=transcript.relative_to(root).as_posix()))
        counts[role] = dict(total_intervals=len(tier.entries),empty_intervals=empty,utterances=len(tier.entries)-empty)
        sources.append(dict(speaker=role,path=transcript.relative_to(root).as_posix(),sha256=sha(transcript),audio_duration_seconds=duration))
    utterances.sort(key=lambda u:(u['start_seconds'],u['end_seconds'],u['speaker']))
    return dict(case_id=case,condition='reference_transcript',dataset_commit=DATASET_COMMIT,
        parser='praatio '+version('praatio'),sources=sources,interval_counts=counts,utterances=utterances,
        development_parser_sha256=sha(Path(__file__)))


def prepare_references(root):
    check_sources(root)
    for case in DEVELOPMENT:
        if case in PILOT:
            continue
        dest = reference_path(root,case)
        text_dest = dest.with_suffix('.txt')
        record = parse_reference(root,case)
        readable = '\n'.join(f"[{u['start_seconds']:.3f}-{u['end_seconds']:.3f}] {u['speaker'].upper()}: {u['text']}" for u in record['utterances'])+'\n'
        if dest.exists() or text_dest.exists():
            if (not dest.is_file() or not text_dest.is_file() or read(dest) != record
                    or text_dest.read_text(encoding='utf-8') != readable):
                raise FileExistsError('Existing/partial reference differs; preserve it: '+str(dest))
            print('PRESERVED',case,'existing reference matches current source and parser')
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        save_new(dest,record)
        with text_dest.open('x',encoding='utf-8') as f:
            f.write(readable)
        print('PREPARED',case,len(record['utterances']),'reference units')
    print('Seven new references ready; five pilot reference files preserved.')


def normalize(text):
    text = unicodedata.normalize('NFKC',text).lower().replace('’',"'").replace('‘',"'")
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*",text))


def canonicalize(text):
    words = []
    for token in text.split():
        if token == 'ok':
            words.append('okay')
        elif token == 'alright':
            words.extend(['all','right'])
        else:
            words.append(token)
    return ' '.join(words)


def check_time(start,end,duration):
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end <= duration+0.1):
        raise ValueError(f'Invalid timing: {start}, {end}')


def score_speaker(case,role,reference,asr):
    import jiwer
    duration = asr['roles'][role]['audio_duration_seconds']
    utterances = [u for u in reference['utterances'] if u['speaker']==role]
    excluded, retained = [], []
    excluded_count, annotated = 0, 0.0
    previous_end = None
    for u in utterances:
        start,end = u['start_seconds'],u['end_seconds']
        check_time(start,end,duration)
        if start == end or (previous_end is not None and start < previous_end-0.000001):
            raise ValueError('Invalid reference interval order/overlap')
        previous_end = end
        annotated += end-start
        if any(tag in u['text'] for tag in TAGS):
            excluded.append((start,end));excluded_count += 1
        else:
            if '<' in u['text'] or '>' in u['text']:
                raise ValueError('Unhandled annotation: '+case+'/'+role)
            retained.append(u['text'])
    merged = []
    for start,end in sorted(excluded):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1],end)
        else:
            merged.append([start,end])
    kept, excluded_words, zero = [], 0, 0
    for segment in asr['roles'][role]['segments']:
        words = segment.get('words')
        if words is None or (segment['text'].strip() and not words):
            raise ValueError('Missing word data: '+case+'/'+role)
        for word in words:
            start,end = word['start_seconds'],word['end_seconds']
            check_time(start,end,duration)
            zero += int(start==end)
            midpoint = (start+end)/2
            if any(a <= midpoint < b for a,b in merged):
                excluded_words += 1
            else:
                kept.append(word['text'])
    v1_ref,v1_hyp = normalize(' '.join(retained)),normalize(' '.join(kept))
    if not v1_ref:
        raise ValueError('No retained reference words: '+case+'/'+role)
    ref,hyp = canonicalize(v1_ref),canonicalize(v1_hyp)
    old = jiwer.process_words(v1_ref,v1_hyp)
    score = jiwer.process_words(ref,hyp)
    excluded_seconds = sum(b-a for a,b in merged)
    return dict(case_id=case,speaker=role,reference_words=score.hits+score.substitutions+score.deletions,
        substitutions=score.substitutions,deletions=score.deletions,insertions=score.insertions,wer=score.wer,
        previous_wer=old.wer,previous_reference_words=old.hits+old.substitutions+old.deletions,
        reference_utterances_total=len(utterances),reference_utterances_excluded=excluded_count,
        reference_annotated_seconds=annotated,excluded_seconds=excluded_seconds,
        excluded_annotated_fraction=excluded_seconds/annotated if annotated else None,
        hypothesis_word_entries_excluded=excluded_words,zero_duration_word_entries=zero,
        normalized_reference=ref,normalized_hypothesis=hyp)


def pooled(rows):
    result = {key:sum(r[key] for r in rows) for key in WORD_COUNTS}
    result['errors'] = sum(result[k] for k in WORD_COUNTS[1:])
    result['wer'] = result['errors']/result['reference_words']
    return result


def check_pilot_regression(old,rows,inputs):
    old_rows = {(r['case_id'],r['speaker']):r for r in old['per_speaker']}
    expected = {(c,s) for c in PILOT for s in ('doctor','patient')}
    if set(old_rows)!=expected:
        raise ValueError('Saved pilot speaker inventory mismatch')
    keys = WORD_COUNTS+('normalized_reference','normalized_hypothesis','hypothesis_word_entries_excluded',
        'reference_utterances_excluded','excluded_seconds')
    for row in rows:
        if row['case_id'] in PILOT:
            prior = old_rows[row['case_id'],row['speaker']]
            if any(row[k]!=prior[k] for k in keys):
                raise ValueError('Pilot scoring regression mismatch: '+row['case_id']+'/'+row['speaker'])
    prior_inputs = {r['case_id']:r for r in old['inputs']}
    for item in inputs:
        if item['case_id'] in PILOT:
            if any(item[k]!=prior_inputs[item['case_id']][k] for k in ('reference_sha256','asr_sha256')):
                raise ValueError('Pilot input bytes differ from saved report: '+item['case_id'])
    subset = pooled([r for r in rows if r['case_id'] in PILOT])
    if any(subset[k]!=old['overall'][k] for k in WORD_COUNTS) or not math.isclose(subset['wer'],old['overall']['wer']):
        raise ValueError('Pooled pilot WER regression mismatch')


def score_all(root):
    root = Path(root)
    split,old = check_sources(root)
    output = root/'results/evaluation/asr_development_clear_intervals_spelling_v2'
    if output.exists():
        raise FileExistsError('Preserve existing development report folder: '+str(output))
    rows,inputs = [],[]
    for case in DEVELOPMENT:
        rp,ap = reference_path(root,case),asr_path(root,case)
        reference,asr = read(rp),read(ap)
        if reference['case_id'] != case or reference['dataset_commit'] != DATASET_COMMIT:
            raise ValueError('Reference identity mismatch')
        if len({u['utterance_id'] for u in reference['utterances']}) != len(reference['utterances']):
            raise ValueError('Duplicate reference utterance ID')
        if {u['speaker'] for u in reference['utterances']} != {'doctor','patient'}:
            raise ValueError('Reference speaker inventory mismatch')
        for source in reference['sources']:
            if sha(root/source['path']) != source['sha256']:
                raise ValueError('Raw reference source changed: '+source['path'])
            if not math.isclose(source['audio_duration_seconds'],asr['roles'][source['speaker']]['audio_duration_seconds'],abs_tol=0.1):
                raise ValueError('Reference/ASR audio duration mismatch')
        inputs.append(dict(case_id=case,reference_path=rp.relative_to(root).as_posix(),
            asr_path=ap.relative_to(root).as_posix(),reference_sha256=sha(rp),asr_sha256=sha(ap),
            asr_project_commit=asr['project_commit'],asr_model=asr['model'],asr_settings=asr['transcription_settings']))
        for role in ('doctor','patient'):
            row = score_speaker(case,role,reference,asr);rows.append(row)
            print(case,role,f"WER {row['wer']:.2%}")
    check_pilot_regression(old,rows,inputs)
    print('Pilot regression PASS: five cases reproduce saved texts, counts and WER.')
    policy = dict(old['policy'])
    policy['status'] = 'provisional_development_timing_not_fully_reviewed'
    totals = pooled(rows)
    cases = [dict(case_id=c,**pooled([r for r in rows if r['case_id']==c])) for c in DEVELOPMENT]
    report = dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
        project_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        working_tree_dirty=False,scoring_script_sha256=sha(Path(__file__)),jiwer_version=version('jiwer'),
        policy=policy,scope='12 development cases; five pilot cases are a subset, not a held-out test',
        source_pilot_report_sha256=sha(legacy_report_path(root)),pilot_regression_passed=True,
        inputs=inputs,overall=totals,per_case=cases,per_speaker=rows)
    # Reuse the user's current CER implementation, including its WER-count
    # cross-checks, whitespace policy and pooled aggregation.
    spec = importlib.util.spec_from_file_location('development_cer',root/'src/score_pilot_cer.py')
    cer = importlib.util.module_from_spec(spec);spec.loader.exec_module(cer)
    character_scores = cer.score_report(report)
    cer_pilot = cer.score_report(old)
    pilot_chars = cer.aggregate([r for r in character_scores['per_speaker'] if r['case_id'] in PILOT])
    if pilot_chars != cer_pilot['overall']:
        raise ValueError('Pilot CER aggregation regression mismatch')
    old_cer_path = legacy_report_path(root).with_name('pilot_cer_report.json')
    if old_cer_path.exists():
        saved = read(old_cer_path)
        if saved['source_report_sha256'] != sha(legacy_report_path(root)) or saved['overall'] != cer_pilot['overall']:
            raise ValueError('Existing saved pilot CER report does not reproduce')
    annotated = sum(r['reference_annotated_seconds'] for r in rows)
    excluded = sum(r['excluded_seconds'] for r in rows)
    cer_report = dict(completed_at_utc=report['completed_at_utc'],source_policy=policy,
        jiwer_version=version('jiwer'),cer_helper_sha256=sha(root/'src/score_pilot_cer.py'),
        cer_policy=dict(text='Saved spelling-v2 normalized reference and hypothesis',
            whitespace='Remove all whitespace before scoring. Keep other characters.',
            alignment='Align separately for each case and speaker.',
            aggregation='Sum character edits and reference characters before division.'),
        inputs=inputs,**character_scores)
    summary = []
    for c in character_scores['per_case']:
        case = c['case_id'];asr = read(asr_path(root,case))
        runtime = sum(asr['roles'][s]['runtime_seconds'] for s in ('doctor','patient'))
        duration = sum(asr['roles'][s]['audio_duration_seconds'] for s in ('doctor','patient'))
        note_duration = sum(r['reference_annotated_seconds'] for r in rows if r['case_id']==case)
        excluded_duration = sum(r['excluded_seconds'] for r in rows if r['case_id']==case)
        summary.append(dict(case_id=case,pilot=case in PILOT,wer=c['wer'],cer=c['cer'],
            reference_words=c['reference_words'],word_errors=c['word_errors'],
            reference_characters=c['reference_characters'],character_errors=c['character_errors'],
            excluded_annotated_fraction=excluded_duration/note_duration,
            inference_seconds=runtime,model_load_seconds=asr['model_load_seconds'],
            speaker_audio_seconds=duration,rtf=runtime/duration))
    manifest = dict(scope='development',expected_cases=12,scored_cases=len(cases),
        scored_case_speaker_pairs=len(rows),dataset_commit=DATASET_COMMIT,
        reserved_cases_scored=False,pilot_regression_passed=True,pilot_cer_regression_passed=True,
        source_script_hashes={name:sha(root/'src'/name) for name in LEGACY_HASHES},
        reference_annotated_seconds=annotated,excluded_seconds=excluded,
        excluded_annotated_fraction=excluded/annotated,inputs=inputs,
        runtime_summary=dict(inference_seconds=sum(r['inference_seconds'] for r in summary),
            model_load_seconds=sum(r['model_load_seconds'] for r in summary),
            summed_speaker_audio_seconds=sum(r['speaker_audio_seconds'] for r in summary),
            pooled_speaker_audio_rtf=sum(r['inference_seconds'] for r in summary)/sum(r['speaker_audio_seconds'] for r in summary)),
        limitations=['Estimated word timestamps; full development timing review pending',
            'Entire tagged reference intervals excluded, including any clear words within them',
            'WER/CER quantify transcript edit distance, not clinical correctness',
            'Filename-based speaker roles; not a diarization evaluation',
            'RTF uses summed separate-speaker WAV durations, not unique consultation wall time'])
    output.mkdir(parents=True)
    save_new(output/'development_wer_report.json',report)
    cer_report['source_report_sha256'] = sha(output/'development_wer_report.json')
    save_new(output/'development_cer_report.json',cer_report)
    save_new(output/'development_evaluation_manifest.json',manifest)
    with (output/'development_case_summary.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print(f"12/12 scored. Pooled WER {totals['wer']:.2%}; pooled CER {character_scores['overall']['cer']:.2%}")
    print(f'Excluded annotated speaker-time fraction: {excluded/annotated:.2%}')
    print('Reports:',output)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['preflight','prepare-references','score'])
    args=parser.parse_args()
    if args.command=='preflight':
        check_sources(ROOT)
        for case in DEVELOPMENT:
            if case not in PILOT:
                parse_reference(ROOT,case)
        print('Preflight PASS: 12 ASR records, saved pilot report, original scripts and seven raw references checked. No files written.')
    elif args.command=='prepare-references':
        prepare_references(ROOT)
    else:
        score_all(ROOT)


if __name__=='__main__':
    main()
