
import json
import sys
import time
from pathlib import Path
from importlib.metadata import version

import torch

from huggingface_hub import snapshot_download
from qwen_asr import Qwen3ASRModel

from run_asr_qwen3_gpu import serial
from run_asr_parakeet_development import atomic, sha

root = Path(sys.argv[1])
config_path = Path(sys.argv[2])

cfg = json.loads(config_path.read_text())
chunks = json.loads((root / "chunks.json").read_text())

e = cfg["models"][1]
align = cfg["forced_aligner"]

pins = {
    "qwen-asr": "0.0.6",
    "transformers": "4.57.6",
    "accelerate": "1.12.0",
    "huggingface-hub": "0.36.2",
    "tokenizers": "0.22.2",
    "torch": "2.11.0+cu130"
}

assert all(
    version(k) == v for k, v in pins.items()
)

assert torch.cuda.is_available()

runtime = {
    "model": e,
    "forced_aligner": align,
    "packages": pins,
    "gpu": torch.cuda.get_device_name(0),
    "config_sha256": sha(config_path),
    "worker_sha256": sha(Path(__file__)),
    "manifest_sha256": sha(root / "chunks.json"),
    "settings": {
        **cfg["settings"],
        "external_chunking": True,
        "core_seconds": 180,
        "overlap_seconds": 10
    }
}

runtime_path = root / "runtime.json"

if runtime_path.exists():
    assert json.loads(runtime_path.read_text()) == runtime
else:
    atomic(runtime_path, runtime)

mp = snapshot_download(
    e["model_id"],
    revision=e["revision"]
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

for chunk in chunks:

    path = Path(chunk["path"])

    assert sha(path) == chunk["sha256"]

    output = (
        root / "native"
        / f"chunk_{chunk['chunk_id']:02d}.json"
    )

    if output.exists():

        existing = json.loads(output.read_text())

        assert existing["chunk"] == chunk
        assert existing["runtime"] == runtime

        print("Reused:", output.name, flush=True)
        continue

    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)

    start = time.perf_counter()

    with torch.inference_mode():

        results = model.transcribe(
            audio=str(path),
            language="English",
            context="",
            return_time_stamps=True
        )

    torch.cuda.synchronize(0)

    elapsed = time.perf_counter() - start

    assert len(results) == 1

    h = results[0]

    native = {
        "chunk": chunk,
        "runtime": runtime,
        "inference_seconds": elapsed,
        "peak_gpu_memory_gib":
            torch.cuda.max_memory_allocated(0) / 1024**3,
        "native_result": {
            "language": h.language,
            "text": h.text,
            "time_stamps": serial(h.time_stamps)
        }
    }

    atomic(output, native)

    print(
        "Saved native chunk",
        chunk["chunk_id"],
        "| inference seconds:", elapsed,
        flush=True
    )

print("Chunked feasibility inference: COMPLETE")
