"""Stage 1: CPU preflight and native Qwen conversion regression. No inference."""
import argparse
import math
from pathlib import Path
import wave
import run_asr_parakeet_development as base
from run_asr_parakeet_development_v3 import baseline_cer
from score_qwen3_asr_smoke import reconcile



def reconcile_development(text, items):

    try:
        return reconcile(text, items), []

    except ValueError as exc:

        if str(exc) != "Normalized transcript changed":
            raise

    from score_qwen3_asr_smoke import scorer

    positions = [
        i for i, c in enumerate(text)
        if c.isalnum()
    ]

    def key(t):
        return "".join(
            c.lower() for c in t
            if c.isalnum()
        )

    keys = [key(w["text"]) for w in items]

    base.require(
        all(keys) and key(text) == "".join(keys),
        "Alignment text mismatch"
    )

    base.require(
        len(positions) == sum(map(len, keys)),
        "Unsupported character mapping"
    )

    words = []
    events = []
    offset = 0
    left = 0

    for i, (item, k) in enumerate(zip(items, keys)):

        offset += len(k)

        right = (
            positions[offset]
            if offset < len(positions)
            else len(text)
        )

        current = {
            "text": text[left:right].strip(),
            "start_seconds": item["start_time"],
            "end_seconds": item["end_time"]
        }

        merge_required = (
            bool(words)
            and 0 < left < len(text)
            and text[left - 1].isalnum()
            and text[left].isalnum()
        )

        if merge_required:

            previous = words[-1]

            merged = {
                "text": (
                    previous["text"]
                    + current["text"]
                ),
                "start_seconds":
                    previous["start_seconds"],
                "end_seconds":
                    max(
                        previous["end_seconds"],
                        current["end_seconds"]
                    )
            }

            events.append({
                "native_item_index": i,
                "previous": previous.copy(),
                "current": current.copy(),
                "merged": merged.copy()
            })

            words[-1] = merged

        else:
            words.append(current)

        left = right

    reconstructed = " ".join(
        w["text"] for w in words
    )

    base.require(
        key(reconstructed) == key(text),
        "Alphanumeric transcript changed"
    )

    base.require(
        scorer.normalize(reconstructed)
        == scorer.normalize(text),
        "Normalized transcript changed after correction"
    )

    return words, events


def convert(d, case, role, gap, scorer):
    native = d['native_result']
    words, merge_events = reconcile_development(native['text'], native['time_stamps']['items'])
    duration = d['audio_duration_seconds']
    for w in words:
        scorer.check_time(w['start_seconds'], w['end_seconds'], duration)
    base.require(all(a['start_seconds'] <= b['start_seconds'] for a,b in zip(words, words[1:])), 'Nonmonotonic timestamps')
    groups = []
    for w in words:
        if not groups or w['start_seconds'] - groups[-1][-1]['end_seconds'] > gap:
            groups.append([])
        groups[-1].append(w)
    segments = [dict(segment_id=f'{case}_{role}_{i:04d}', speaker=role,
                     start_seconds=g[0]['start_seconds'], end_seconds=max(w['end_seconds'] for w in g),
                     text=' '.join(w['text'] for w in g), words=g) for i,g in enumerate(groups,1)]
    base.require([w for seg in segments for w in seg['words']] == words, 'Word sequence changed')
    return dict(audio_sha256=d['audio_sha256'], audio_duration_seconds=duration,
                runtime_seconds=d['inference_seconds'], real_time_factor=d['real_time_factor'],
                peak_gpu_memory_gib=d['peak_gpu_memory_gib'],
                reconciliation_merge_events=merge_events, segments=segments,
                zero_duration_words=sum(w['start_seconds']==w['end_seconds'] for w in words),
                overlapping_word_pairs=sum(a['end_seconds']>b['start_seconds'] for a,b in zip(words,words[1:])))


def regression(root, smoke, config, scorer):
    case='day1_consultation08'
    old=base.read(smoke/'model_config.json')
    reference=base.read(root/f'references/{case}.json')
    targets=[(745,43,63,20,155,0.09976643309976643),(745,75,50,18,154,0.11678345011678345)]
    for entry,target in zip(config['models'],targets):
        roles={}; single={}
        for role in base.ROLES:
            d=base.read(smoke/entry['smoke_experiment_id']/f'{role}_native.json')
            wav=root/f'audio/{case}_{role}.wav'
            with wave.open(str(wav),'rb') as f: duration=f.getnframes()/f.getframerate()
            base.require((d['case_id'],d['role'],d['model_id'],d['model_revision'],d['experiment_id'],d['audio_sha256'],d['audio_duration_seconds'])==(case,role,entry['model_id'],entry['revision'],entry['smoke_experiment_id'],base.sha(wav),duration),'Native identity mismatch')
            base.require(d['settings']==old['settings'] and d['forced_aligner']==config['forced_aligner'],'Settings mismatch')
            roles[role]=convert(d,case,role,config['synthetic_gap_seconds'],scorer)
            single[role]=convert(d,case,role,math.inf,scorer)
        rows=[scorer.score_speaker(case,r,reference,{'roles':roles}) for r in base.ROLES]
        oldrows=[scorer.score_speaker(case,r,reference,{'roles':single}) for r in base.ROLES]
        base.require(rows==oldrows,'Segmentation changed scoring')
        p=scorer.pooled(rows); cer=baseline_cer(rows); zero=sum(r['zero_duration_words'] for r in roles.values())
        actual=tuple(p[k] for k in ('reference_words','substitutions','deletions','insertions'))+(zero,)
        base.require(actual==target[:5],'Historical regression mismatch')
        base.require(abs(cer-target[5])<1e-6,'Historical CER mismatch')
        print(entry['experiment_id'],p,'CER:',cer,'zero duration:',zero,'segments:',sum(len(r['segments']) for r in roles.values()),'PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--bundle',type=Path,required=True); p.add_argument('--smoke',type=Path,required=True); p.add_argument('--config',type=Path,default=Path('configs/asr_qwen3_development_v1.json')); a=p.parse_args()
    m,s,rows=base.setup(a.bundle)
    base.require(abs(baseline_cer(rows)-0.08800226372382569)<1e-12,'Baseline CER mismatch')
    regression(a.bundle,a.smoke,base.read(a.config),s)
    print('Qwen CPU regression: PASS')
