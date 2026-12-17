
import argparse
import json
import time
from pathlib import Path
import torch

from huggingface_hub import snapshot_download
from qwen_asr import Qwen3ASRModel

from run_asr_qwen3_gpu import serial
from score_qwen3_asr_smoke import reconcile
import evaluate_asr_development as scorer

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--audio", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()

cfg = json.loads(a.config.read_text())
entry = cfg["models"][0]
align = cfg["forced_aligner"]

assert torch.cuda.is_available()

mp = snapshot_download(
    entry["model_id"],
    revision=entry["revision"]
)

ap = snapshot_download(
    align["model_id"],
    revision=align["revision"]
)

model = Qwen3ASRModel.from_pretrained(
    mp,
    dtype=torch.float16,
    device_map="cuda:0",
    forced_aligner=ap,
    forced_aligner_kwargs={
        "dtype": torch.float16,
        "device_map": "cuda:0"
    },
    max_inference_batch_size=1,
    max_new_tokens=4096
)

torch.cuda.synchronize(0)
torch.cuda.reset_peak_memory_stats(0)

start = time.perf_counter()

with torch.inference_mode():
    results = model.transcribe(
        audio=str(a.audio),
        language="English",
        context="",
        return_time_stamps=True
    )

torch.cuda.synchronize(0)
elapsed = time.perf_counter() - start

assert len(results) == 1

h = results[0]

native = {
    "audio_file": a.audio.name,
    "model_id": entry["model_id"],
    "model_revision": entry["revision"],
    "forced_aligner": align,
    "settings": cfg["settings"],
    "inference_seconds": elapsed,
    "peak_gpu_memory_gib":
        torch.cuda.max_memory_allocated(0) / 1024**3,
    "native_result": {
        "language": h.language,
        "text": h.text,
        "time_stamps": serial(h.time_stamps)
    }
}

a.output.parent.mkdir(parents=True, exist_ok=True)

a.output.write_text(
    json.dumps(
        native,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    ),
    encoding="utf-8"
)

print("Native diagnostic output saved:", a.output)
print("Inference seconds:", elapsed)
print("Peak GPU memory GiB:", native["peak_gpu_memory_gib"])

try:
    reconcile(
        h.text,
        native["native_result"]["time_stamps"]["items"]
    )
    print("Reconciliation: PASS")
except ValueError as exc:
    print("Reconciliation: FAILED")
    print("Reason:", str(exc))
