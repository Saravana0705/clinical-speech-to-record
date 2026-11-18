from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import argparse
import hashlib
import json
import platform
import re
import subprocess
import time
import urllib.request

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:11434"
SCHEMA_PATH = ROOT / "configs/soap_schema_v2.json"

parser = argparse.ArgumentParser(description="Controlled 3B/7B SOAP model comparison using existing prompts and inputs.")
parser.add_argument("--model-size", choices=("3b", "7b"), default="7b",
                    help="Model size to evaluate; default 7b. Each size has its own identity lock and output directory.")
parser.add_argument("--prepare-model", action="store_true")
parser.add_argument("--prompt-version", choices=("v3", "v4", "v5"), default="v3",
                    help="Prompt version; default v3 preserves existing behaviour.")
parser.add_argument("--condition", choices=("reference", "asr"))
parser.add_argument("--case-id", default="day1_consultation08")
parser.add_argument("--run-id", help="Suffix for separate SOAP input and output directories.")
args = parser.parse_args()
MODEL_NAME = f"qwen2.5:{args.model_size}"
MODEL_CONFIG = ROOT / "configs" / f"soap_qwen{args.model_size}_model_v1.json"
PROMPT_PATH = ROOT / "prompts" / f"soap_system_{args.prompt_version}.txt"
if args.run_id is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", args.run_id):
    parser.error("Invalid --run-id. Use 1–48 lowercase letters, digits, _ or -.")

# Connect directly to the local server, without a proxy.
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def api(path, payload=None, timeout=30):
    data = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None else None
    )
    request = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


models = api("/api/tags")["models"]
model = next(
    (m for m in models if m["name"] == MODEL_NAME), None
)
if model is None:
    raise SystemExit(f"Model not installed: {MODEL_NAME}")

identity = {
    "model_name": MODEL_NAME,
    "digest": model["digest"],
    "details": model.get("details", {}),
}

if args.prepare_model:
    if MODEL_CONFIG.exists():
        existing = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
        if existing != identity:
            raise SystemExit("Existing model identity differs. Review first.")
    else:
        MODEL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        save_json(MODEL_CONFIG, identity)
    print(f"Model identity saved/verified: {MODEL_CONFIG}")
    print(f"Digest: {identity['digest']}")
    raise SystemExit(0)

if args.condition is None:
    parser.error("Provide --condition or --prepare-model")

locked = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
if locked != identity:
    raise SystemExit("Installed model differs from recorded model identity")

git_status = subprocess.check_output(
    ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
).strip()
if git_status:
    raise SystemExit("Commit pending code/configuration changes before running.")

split = json.loads(
    (ROOT / "configs/primock57_split_v1.json").read_text(encoding="utf-8")
)
if args.case_id not in split["pilot"]:
    raise ValueError("Only configured pilot cases are allowed")

input_experiment = "soap_inputs_v1"
if args.run_id:
    input_experiment = f"{input_experiment}_{args.run_id}"
input_path = (
    ROOT / "data/processed" / input_experiment / args.case_id
    / f"{args.condition}_input.json"
)
bundle = json.loads(input_path.read_text(encoding="utf-8"))

if (
    bundle["case_id"] != args.case_id
    or bundle["condition"] != args.condition
    or bundle["dataset_commit"] != split["dataset_commit"]
):
    raise ValueError("Input metadata mismatch")

units = bundle["units"]
allowed_ids = {unit["unit_id"] for unit in units}
if not units or len(allowed_ids) != len(units):
    raise ValueError("Empty input or duplicate unit IDs")

schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
Draft202012Validator.check_schema(schema)
validator = Draft202012Validator(schema)
system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

# Supply conversation content, without source metadata or reference notes.
conversation = "\n".join(
    f"[{unit['unit_id']}] {unit['speaker'].upper()}: {unit['text']}"
    for unit in units
)

options = {
    "temperature": 0,
    "seed": 20261013,
    "num_ctx": 16384,
    "num_predict": 3072,
    "num_thread": 4,
    "num_gpu": 0,
}

payload = {
    "model": MODEL_NAME,
    "messages": [
        {
            "role": "system",
            "content": (
                system_prompt
                + "\n\nOutput JSON schema:\n"
                + json.dumps(schema)
            ),
        },
        {
            "role": "user",
            "content": (
                "Create the SOAP output from these transcript units:\n"
                + conversation
            ),
        },
    ],
    "format": schema,
    "stream": False,
    "options": options,
    "keep_alive": 0,
}

soap_experiment = f"qwen{args.model_size}_{args.prompt_version}"
if args.run_id:
    soap_experiment = f"{soap_experiment}_{args.run_id}"
output = ROOT / "results/soap" / soap_experiment / args.case_id / args.condition
if output.exists():
    raise SystemExit(f"Preserve existing run before rerunning: {output}")

output.mkdir(parents=True)
save_json(output / "request.json", payload)

commit = subprocess.check_output(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
).strip()

started_at = datetime.now(timezone.utc).isoformat()
print(
    f"Generating {args.condition} SOAP on CPU. "
    "This may take several minutes...",
    flush=True,
)
started = time.perf_counter()

try:
    response = api("/api/chat", payload, timeout=3600)
except Exception as error:
    save_json(output / "request_failure.json", {
        "started_at_utc": started_at,
        "project_commit": commit,
        "error_type": type(error).__name__,
        "error": str(error),
    })
    raise

wall_seconds = time.perf_counter() - started
save_json(output / "raw_response.json", response)
raw_text = response.get("message", {}).get("content", "")
(output / "raw_output.txt").write_text(raw_text, encoding="utf-8")

issues = []
candidate = None

if response.get("done") is not True:
    issues.append("Response is not marked complete")
if response.get("done_reason") != "stop":
    issues.append(
        f"Unexpected completion reason: {response.get('done_reason')}"
    )
if (
    response.get("prompt_eval_count", 0)
    + response.get("eval_count", 0)
    >= options["num_ctx"]
):
    issues.append("Possible context saturation; inspect before accepting")

try:
    candidate = json.loads(raw_text)
except json.JSONDecodeError as error:
    issues.append(f"Invalid JSON: {error}")

if candidate is not None:
    save_json(output / "soap_candidate.json", candidate)
    schema_errors = list(validator.iter_errors(candidate))
    for error in schema_errors:
        issues.append(
            f"Schema error at {list(error.path)}: {error.message}"
        )

    if not schema_errors:
        for section, items in candidate.items():
            for index, item in enumerate(items):
                invalid = set(item["evidence_ids"]) - allowed_ids
                if invalid:
                    issues.append(
                        f"{section}[{index}]: unknown evidence IDs "
                        f"{sorted(invalid)}"
                    )
                if not item["text"].strip():
                    issues.append(f"{section}[{index}]: blank statement")

metadata = {
    "case_id": args.case_id,
    "condition": args.condition,
    "started_at_utc": started_at,
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "project_commit": commit,
    "runner_sha256": sha256(Path(__file__)),
    "input_sha256": sha256(input_path),
    "input_path": input_path.relative_to(ROOT).as_posix(),
    "input_source_sha256": bundle["source_sha256"],
    "prompt_version": args.prompt_version,
    "prompt_path": PROMPT_PATH.relative_to(ROOT).as_posix(),
    "prompt_sha256": sha256(PROMPT_PATH),
    "schema_sha256": sha256(SCHEMA_PATH),
    "model": identity,
    "model_size": args.model_size,
    "ollama_version": api("/api/version"),
    "jsonschema_version": version("jsonschema"),
    "python": platform.python_version(),
    "options": options,
    "wall_runtime_seconds": wall_seconds,
    "ollama_metrics": {
        key: response.get(key)
        for key in (
            "total_duration", "load_duration",
            "prompt_eval_count", "prompt_eval_duration",
            "eval_count", "eval_duration",
        )
    },
    "validation": {
        "passed": not issues,
        "issues": issues,
        "factual_correctness": "Not assessed",
    },
}
save_json(output / "run_metadata.json", metadata)

print(f"Runtime: {wall_seconds:.1f} seconds")
print(f"Technical validation: {'PASS' if not issues else 'FAIL'}")
for issue in issues:
    print(issue)
print(f"Outputs: {output}")

if issues:
    raise SystemExit(1)