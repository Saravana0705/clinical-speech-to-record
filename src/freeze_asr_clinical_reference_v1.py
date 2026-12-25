import csv
import json
import re
import hashlib

from pathlib import Path
from collections import Counter

from evaluate_asr_development import (
    DEVELOPMENT,
    DATASET_COMMIT,
    reference_path,
    normalize,
    canonicalize
)


ROOT = Path(".")

REVIEW = (
    ROOT / "results/evaluation/"
    "asr_clinical_reference_review_v1"
)

SOURCE = REVIEW / "clinical_reference_review_v1.csv"

CHANGES = (
    REVIEW / "clinical_annotation_proposed_changes_v1.csv"
)

OUTPUT = REVIEW / "clinical_reference_frozen_v1.json"


SELECTED = [
    "day1_consultation07",
    "day2_consultation07",
    "day3_consultation06"
]

EXPECTED = {
    "day1_consultation07": 175,
    "day2_consultation07": 128,
    "day3_consultation06": 54
}

EXPECTED_SPANS = {
    "day1_consultation07": 131,
    "day2_consultation07": 87,
    "day3_consultation06": 35
}

ALLOWED = {
    "SYMPTOM",
    "CONDITION",
    "MEDICATION",
    "DOSAGE",
    "ALLERGY",
    "NEGATION",
    "ANATOMY",
    "MEASUREMENT",
    "DURATION",
    "PROCEDURE",
    "SOCIAL_HISTORY",
    "FAMILY_HISTORY"
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def tokens(text):

    for marker in [
        "<UNSURE>",
        "</UNSURE>",
        "<UNIN/>",
        "<INAUDIBLE_SPEECH/>"
    ]:

        text = text.replace(marker, " ")

    assert not re.findall(r"<[^>]+>", text)

    return canonicalize(normalize(text)).split()


assert not OUTPUT.exists(), (
    "Frozen reference already exists. "
    "Do not overwrite."
)

assert sha256(SOURCE) == (
    "eb97e6442a395609177ad7f5d6af7c6a"
    "11a77a19961e19e969fe7a3a21cd74a6"
)

assert sha256(CHANGES) == (
    "5440edaf11a3b9018c0ff67a2dc4de9"
    "50da6a9b2102d803e14aeed6de2699212"
)

assert sha256(
    ROOT / "src/evaluate_asr_development.py"
) == (
    "ee7a0dab90a097b6889defd74baea49a9b"
    "4c07d819d642e65151b78d361c4b22"
)


split = read_json(
    ROOT / "configs/primock57_split_v1.json"
)

assert set(DEVELOPMENT) == set(split["development"])

assert len(DEVELOPMENT) == 12

assert len(split["evaluation_reserved"]) == 45

assert set(SELECTED).issubset(set(DEVELOPMENT))

assert not (
    set(SELECTED)
    & set(split["evaluation_reserved"])
)


rows = read_csv(SOURCE)
changes = read_csv(CHANGES)

assert len(rows) == 1506
assert len(changes) == 70

assert len({
    change["row_id"]
    for change in changes
}) == 70


for change in changes:

    assert change["human_decision"] == "AGREE"

    row = rows[int(change["excel_row"]) - 2]

    assert row["row_id"] == change["row_id"]

    assert row["reference_text"] == (
        change["reference_text"]
    )

    assert row["clinical_spans"] == (
        change["original_annotation"]
    )

    row["clinical_spans"] = (
        change["proposed_annotation"]
    )

    row["review_status"] = "DONE"


assert sum(
    row["review_status"] == "DONE"
    for row in rows
) == 357


historical = read_json(
    ROOT / "results/evaluation/"
    "asr_development_clear_intervals_spelling_v2/"
    "development_wer_report.json"
)

reference_hashes = {
    item["case_id"]: item["reference_sha256"]
    for item in historical["inputs"]
}

category_counts = Counter()
case_counts = Counter()
recordings = []


for case in SELECTED:

    path = reference_path(ROOT, case)

    assert sha256(path) == reference_hashes[case]

    reference = read_json(path)

    assert reference["case_id"] == case

    assert reference["dataset_commit"] == DATASET_COMMIT

    case_rows = [
        row for row in rows
        if row["case_id"] == case
    ]

    assert len(case_rows) == EXPECTED[case]

    assert len(reference["utterances"]) == EXPECTED[case]

    assert all(
        row["review_status"] == "DONE"
        for row in case_rows
    )

    for index, row in enumerate(case_rows):

        original = reference["utterances"][index]

        assert int(row["utterance_index"]) == index

        assert row["speaker"] == original["speaker"]

        assert row["reference_text"] == original["text"]

    for role in ["doctor", "patient"]:

        reference_tokens = []
        spans = []

        for row in case_rows:

            if row["speaker"] != role:
                continue

            text = row["reference_text"]

            masked = re.sub(
                r"<UNSURE>.*?</UNSURE>|<[^>]+>",
                lambda match: "\0" * len(match.group()),
                text,
                flags=re.DOTALL
            )

            position = 0

            utterance_tokens = []

            offset = len(reference_tokens)

            annotations = (
                row["clinical_spans"].split("|")
                if row["clinical_spans"].strip()
                else []
            )

            for number, annotation in enumerate(
                annotations, 1
            ):

                category, phrase = annotation.split(
                    "::", 1
                )

                category = category.strip()
                phrase = phrase.strip()

                assert category in ALLOWED

                assert phrase

                matches = [
                    match
                    for match in re.finditer(
                        r"(?<!\w)"
                        + re.escape(phrase)
                        + r"(?!\w)",
                        masked,
                        re.IGNORECASE
                    )
                    if match.start() >= position
                ]

                assert matches, (
                    row["row_id"], phrase
                )

                match = matches[0]

                utterance_tokens.extend(
                    tokens(text[position:match.start()])
                )

                start = (
                    offset + len(utterance_tokens)
                )

                span_tokens = tokens(
                    text[match.start():match.end()]
                )

                assert span_tokens

                utterance_tokens.extend(span_tokens)

                end = offset + len(utterance_tokens)

                spans.append({
                    "span_id": (
                        f'{row["row_id"]}_{number:03d}'
                    ),
                    "row_id": row["row_id"],
                    "category": category,
                    "reference_phrase": phrase,
                    "start_token": start,
                    "end_token_exclusive": end,
                    "normalized_tokens": span_tokens
                })

                category_counts[category] += 1
                case_counts[case] += 1

                position = match.end()

            utterance_tokens.extend(
                tokens(text[position:])
            )

            assert utterance_tokens == tokens(text), (
                "Token reconstruction mismatch",
                row["row_id"]
            )

            reference_tokens.extend(
                utterance_tokens
            )

        direct = tokens(
            " ".join(
                row["reference_text"]
                for row in case_rows
                if row["speaker"] == role
            )
        )

        assert reference_tokens == direct

        for span in spans:

            assert reference_tokens[
                span["start_token"]:
                span["end_token_exclusive"]
            ] == span["normalized_tokens"]

        recordings.append({
            "case_id": case,
            "speaker": role,
            "reference_sha256": sha256(path),
            "reference_tokens": reference_tokens,
            "clinical_spans": spans
        })

        print(
            case, role,
            "| Reference tokens:", len(reference_tokens),
            "| Clinical spans:", len(spans)
        )


assert len(recordings) == 6

assert dict(case_counts) == EXPECTED_SPANS

assert sum(category_counts.values()) == 253

assert all(
    not row["clinical_spans"].strip()
    and not row["review_status"].strip()
    for row in rows
    if row["case_id"] not in SELECTED
)

report = {
    "experiment_id": (
        "asr_clinical_reference_frozen_v1"
    ),
    "dataset_commit": DATASET_COMMIT,
    "selected_cases": SELECTED,
    "selection_method": (
        "Largest, near-median and smallest "
        "development consultation utterance counts"
    ),
    "reference_utterances": 357,
    "recording_count": 6,
    "clinical_span_count": 253,
    "human_approved_changes": 70,
    "category_counts": dict(category_counts),
    "case_counts": dict(case_counts),
    "source_worksheet_sha256": sha256(SOURCE),
    "human_adjudication_sha256": sha256(CHANGES),
    "reserved_evaluation_cases_used": False,
    "recordings": recordings
}

OUTPUT.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nReviewed utterances: 357")
print("Clinical spans: 253")
print("Human-approved changes: 70")
print("Reference identity: PASS")
print("Token reconstruction: PASS")
print("Reserved evaluation cases used: False")
print("Frozen reference SHA256:", sha256(OUTPUT))

print("\nCLINICAL REFERENCE FREEZE: PASS")