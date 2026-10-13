from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "configs/soap_schema_v1.json"

item_schema = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text", "evidence_ids", "source_uncertain"],
    "properties": {
        "text": {"type": "string", "minLength": 1},
        "evidence_ids": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 1},
        },
        "source_uncertain": {"type": "boolean"},
    },
}

sections = [
    "subjective", "objective", "assessment", "plan", "review_flags"
]

schema = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Evidence-linked SOAP output v1",
    "type": "object",
    "additionalProperties": False,
    "required": sections,
    "properties": {
        section: {
            "type": "array",
            "items": item_schema,
        }
        for section in sections
    },
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
if OUTPUT.exists():
    raise SystemExit(f"Schema already exists: {OUTPUT}")

OUTPUT.write_text(
    json.dumps(schema, indent=2) + "\n", encoding="utf-8"
)
print(f"Schema saved: {OUTPUT}")