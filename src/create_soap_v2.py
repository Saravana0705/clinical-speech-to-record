from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_OUTPUT = ROOT / "configs/soap_schema_v2.json"
PROMPT_OUTPUT = ROOT / "prompts/soap_system_v2.txt"

if SCHEMA_OUTPUT.exists() or PROMPT_OUTPUT.exists():
    raise SystemExit("V2 files already exist. Review before replacing them.")

schema = json.loads(
    (ROOT / "configs/soap_schema_v1.json").read_text(encoding="utf-8")
)

limits = {
    "subjective": 10,
    "objective": 4,
    "assessment": 3,
    "plan": 6,
    "review_flags": 3,
}

schema["title"] = "Bounded evidence-linked SOAP feasibility output v2"

for section, maximum in limits.items():
    array = schema["properties"][section]
    array["maxItems"] = maximum
    item = array["items"]["properties"]
    item["text"]["maxLength"] = 160
    item["evidence_ids"]["maxItems"] = 2

SCHEMA_OUTPUT.write_text(
    json.dumps(schema, indent=2) + "\n", encoding="utf-8"
)

prompt = (
    ROOT / "prompts/soap_system_v1.txt"
).read_text(encoding="utf-8")

prompt += """

Additional rules for this bounded feasibility experiment:
- Write one concise fact per item, no more than 160 characters.
- Cite only one or two directly supporting input units per item.
- Never list all transcript IDs as evidence.
- Do not repeat a statement or review flag.
- Prioritise clinically relevant facts within the section limits.
- Omit greetings and patient-name speculation.
- Patient-reported skin symptoms belong in subjective.
- A clinician's question does not establish an objective finding.
- If no measurements or examination findings were obtained,
  objective must be an empty array.
- A tentative clinician impression must remain tentative.
- Review flags concern clinically relevant ambiguity or conflict.
"""

PROMPT_OUTPUT.write_text(prompt, encoding="utf-8")
print("Created V2 schema and prompt.")