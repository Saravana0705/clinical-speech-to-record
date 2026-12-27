"""Resumable Speechmatics Oak 1 EU1 development benchmark.
Default operation is offline. No references are sent to the API.
Submission requires explicit selection and a documented eligibility decision.
Each accepted recording is checkpointed; remote deletion follows verified evidence.
No automatic resubmission or forced deletion.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import test_speechmatics_full_length_synthetic as sm

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data/raw/primock57/audio"
SOURCE = ROOT / "results/asr/deepgram_nova3_medical_eu_dev_v1/input_manifest_v3.json"
SPLIT = ROOT / "configs/primock57_split_v1.json"
SYNTHETIC = ROOT / "results/asr/api_full_length_synthetic_v1/speechmatics"
OUT = ROOT / "results/asr/speechmatics_oak_1_eu_dev_v1"
SYNTHETIC_SCRIPT_HASH = "5620f076c0bb480d490979a6968b725b3a1ecf8479f2c8c874eb85c726653f9c"
CASES = {
    "day1_consultation07", "day1_consultation08", "day1_consultation09",
    "day2_consultation07", "day2_consultation08", "day3_consultation04",
    "day3_consultation06", "day4_consultation02", "day4_consultation04",
    "day5_consultation02", "day5_consultation06", "day5_consultation08"
}
RATE = 0.30 / 3600
BUFFER = 1.0
REQUIRED = {"request.json", "submission.json", "job_id.json", "job_details.json",
            "native_response.json", "native_words.json", "transcript.txt",
            "word_transcript.txt", "http.json", "summary.json"}
require, sha, read_json = sm.require, sm.sha, sm.read_json
write_json, write_bytes = sm.write_json, sm.write_bytes

def parse(native, transcript, duration, job):
    words, types, timestamps = sm.inspect_native(native, duration)
    reconstructed = " ".join(w["text"] for w in words)
    match = sm.normalize(reconstructed) == sm.normalize(transcript)
    echoed = (job.get("config") or {}).get("transcription_config") or {}
    metadata = native.get("metadata") or {}
    critical = sum(timestamps[k] for k in ("invalid_timestamps", "nonmonotonic_starts", "out_of_bounds"))
    status = "PASS" if (not critical and match and bool(sm.normalize(transcript))
                        and echoed.get("model") == "oak-1") else "REVIEW"
    return words, reconstructed, {
        "status": status, "timestamp_quality": "PASS" if not any(timestamps.values()) else "REVIEW",
        "requested_model": "oak-1", "echoed_config_model": echoed.get("model"),
        "native_model_metadata": metadata.get("model"),
        "returned_model_version": metadata.get("model_version"),
        "native_format_version": native.get("format"),
        "native_token_counts": types, "native_token_count": sum(types.values()),
        "word_count": len(words), **timestamps, "token_text_matches_transcript": match,
        "normalized_native_word_text_matches_txt": match,
        "reported_duration_seconds": job.get("duration"),
    }

def verify_hashes(folder, required):
    manifest = read_json(folder / "evidence_sha256.json")
    require(required.issubset(manifest), "Incomplete evidence manifest")
    require(all(Path(name).name == name and sha(folder / name) == digest
                for name, digest in manifest.items()), "Evidence hash mismatch")
    return manifest

def verify_synthetic():
    require(sha(Path(sm.__file__)) == SYNTHETIC_SCRIPT_HASH, "Synthetic script changed")
    hashes = {}
    for recording, expected_count in [("2min", 10), ("15min", 11)]:
        audio, reference, duration, _ = sm.verify(recording)
        folder = SYNTHETIC / f"synthetic_clinical_{recording}_v1"
        manifest = verify_hashes(folder, {"request.json", "submission.json", "job_id.json",
                       "native_response.json", "transcript.txt", "job_details.json", "summary.json"})
        require(len(manifest) == expected_count, "Synthetic evidence count differs")
        request = read_json(folder / "request.json")
        summary = read_json(folder / "summary.json")
        job = read_json(folder / "job_details.json")["job"]
        require(request["config"] == sm.CONFIG and request["endpoint"] == sm.ENDPOINT
                and request["dataset_audio_used"] is False
                and request["audio_sha256"] == sha(audio)
                and request["reference_sha256"] == sha(reference), "Synthetic settings differ")
        native = read_json(folder / "native_response.json")
        _, _, parsed = parse(native, (folder / "transcript.txt").read_text(encoding="utf-8-sig"), duration, job)
        keys = ("status", "timestamp_quality", "word_count", "native_token_counts",
                "invalid_timestamps", "nonmonotonic_starts", "out_of_bounds", "zero_duration",
                "overlaps", "normalized_native_word_text_matches_txt")
        require(all(parsed[k] == summary[k] for k in keys), "Synthetic parser regression")
        require(read_json(folder / "deletion_http.json")["status"] == 200
                and read_json(folder / "deletion_response.json")["job"]["id"] == job["id"] == summary["job_id"],
                "Synthetic deletion not verified")
        for name in ("evidence_sha256.json", "deletion_http.json", "deletion_response.json"):
            hashes[f"{recording}/{name}"] = sha(folder / name)
        print(f"Synthetic parser and cleanup regression ({recording}): PASS")
    return hashes

def inventory():
    from run_asr_azure_development_v1 import prepare_inventory
    rows = sorted(prepare_inventory(), key=lambda r: (r["case_id"], r["speaker"]))
    require(len(rows) == 24 and {(r["case_id"], r["speaker"]) for r in rows}
            == {(case, role) for case in CASES for role in ("doctor", "patient")}, "Unexpected development inventory")
    require(abs(sum(r["duration_seconds"] for r in rows) - 12270.18) < .001, "Development duration mismatch")
    for row in rows:
        require(row["recording"] == f'{row["case_id"]}_{row["speaker"]}.wav', "Unexpected audio name")
        path = AUDIO / row["recording"]
        require(path.stat().st_size == row["bytes"] and sha(path) == row["audio_sha256"], "Audio mismatch")
    return rows

def freeze(rows, hashes):
    data = {"experiment_id": OUT.name, "provider": "Speechmatics", "requested_model": "oak-1",
            "endpoint": sm.ENDPOINT, "region": "EU1", "config": sm.CONFIG,
            "automatic_retries": False, "reference_derived_prompting": False,
            "remote_deletion_after_evidence": True, "reserved_evaluation_cases_used": False,
            "source_manifest_sha256": sha(SOURCE), "split_sha256": sha(SPLIT),
            "synthetic_evidence_sha256": hashes, "recordings": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "input_manifest_v1.json"
    if path.exists():
        require(read_json(path) == data, "Frozen development manifest mismatch")
    else:
        write_json(path, data)
    return sha(path)

def folder_for(row):
    return OUT / "recordings" / row["case_id"] / row["speaker"]

def decision():
    path = OUT / "eligibility_decision_v1.json"
    require(path.is_file(), "DATA-HANDLING HOLD: no reviewed eligibility record")
    d = read_json(path)
    expected = {"dataset": "PriMock57", "provider": "Speechmatics", "account_plan": "free",
                "requested_model": "oak-1", "region": "EU1", "training_opt_out_confirmed": True,
                "development_submission_eligible": True, "reserved_evaluation_cases_authorized": False,
                "remote_deletion_required": True, "provider_zero_retention_verified": False}
    require(all(d.get(k) == v for k, v in expected.items()), "DATA-HANDLING HOLD: incompatible decision")
    require(isinstance(d.get("decision_basis"), str) and len(d["decision_basis"].strip()) >= 30
            and d.get("reviewed_on") and d.get("terms_reviewed") is True,
            "DATA-HANDLING HOLD: eligibility rationale missing")
    return sha(path)

def checkpoint(row, manifest_hash):
    folder = folder_for(row)
    if not folder.exists():
        return "NOT_STARTED"
    if not all((folder / f).is_file() for f in REQUIRED | {"evidence_sha256.json", "deletion_http.json",
                     "deletion_response.json", "deletion_attempt.json"}):
        return "INCOMPLETE"
    verify_hashes(folder, REQUIRED)
    req, summary = read_json(folder / "request.json"), read_json(folder / "summary.json")
    require(req["manifest_sha256"] == manifest_hash and req["config"] == sm.CONFIG
            and req["dataset_audio_used"] is True and req["reserved_evaluation_cases_used"] is False
            and all(req.get(k) == v and summary.get(k) == v for k, v in row.items()), "Checkpoint identity mismatch")
    job = read_json(folder / "job_details.json")["job"]
    native = read_json(folder / "native_response.json")
    require(read_json(folder / "deletion_http.json")["status"] == 200
            and read_json(folder / "deletion_response.json")["job"]["id"] == job["id"]
            == summary["job_id"] == native["job"]["id"] == read_json(folder / "job_id.json")["id"]
            == read_json(folder / "submission.json")["id"] == read_json(folder / "deletion_attempt.json")["id"],
            "Remote deletion not verified")
    words, reconstructed, parsed = parse(native, (folder / "transcript.txt").read_text(encoding="utf-8-sig"),
                                         row["duration_seconds"], job)
    require(all(summary[k] == v for k, v in parsed.items()), "Checkpoint parser mismatch")
    require(read_json(folder / "native_words.json") == words and
            (folder / "word_transcript.txt").read_text(encoding="utf-8") == reconstructed, "Checkpoint token mismatch")
    return summary["status"]

def submit(row, manifest_hash, decision_hash):
    folder = folder_for(row)
    audio = AUDIO / row["recording"]
    audio_bytes = audio.read_bytes()
    require(hashlib.sha256(audio_bytes).hexdigest() == row["audio_sha256"], "Audio changed")
    with sm.api_session() as session:
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "request.json", {**row, "manifest_sha256": manifest_hash,
            "eligibility_decision_sha256": decision_hash, "script_sha256": sha(Path(__file__)),
            "provider": "Speechmatics", "endpoint": sm.ENDPOINT, "region": "EU1", "config": sm.CONFIG,
            "dataset_audio_used": True, "reserved_evaluation_cases_used": False,
            "workspace_training_opt_out_confirmed_by_operator": True, "automatic_retries": False,
            "timestamp_utc": sm.now()})
        start = time.monotonic()
        response = session.post(sm.ENDPOINT + "/", data={"config": json.dumps(sm.CONFIG)},
                     files={"data_file": (audio.name, audio_bytes, "audio/wav")},
                     timeout=(30, 180), allow_redirects=False)
        sm.response_file(folder / "submission.json", response, {201})
        job_id = response.json()["id"]
        require(isinstance(job_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", job_id), "Invalid job ID")
        write_json(folder / "job_id.json", {"id": job_id, "submitted_at_utc": sm.now()})
        url = sm.ENDPOINT + "/" + job_id
        print("Job ID:", job_id, flush=True)
        deadline = time.monotonic() + 900
        poll = 0
        while True:
            require(time.monotonic() < deadline, "Polling timeout; do not resubmit")
            poll += 1
            response = session.get(url, params={"wait": 0}, timeout=(30, 45), allow_redirects=False)
            sm.response_file(folder / f"poll_{poll:04d}.json", response, {200})
            job = response.json()["job"]
            require(job["id"] == job_id, "Unexpected job ID")
            if job["status"] == "done":
                break
            require(job["status"] in {"running", "created", "queued", "pending"}, "Unexpected job status")
            time.sleep(3)
        elapsed = time.monotonic() - start
        write_bytes(folder / "job_details.json", response.content)
        response = session.get(url + "/transcript", params={"format": "json-v2"}, timeout=(30, 90), allow_redirects=False)
        sm.response_file(folder / "native_response.json", response, {200})
        native = response.json()
        require(native["job"]["id"] == job_id, "Native job ID mismatch")
        response = session.get(url + "/transcript", params={"format": "txt"}, timeout=(30, 90), allow_redirects=False)
        sm.response_file(folder / "transcript.txt", response, {200})
        transcript = response.content.decode("utf-8-sig")
        words, reconstructed, parsed = parse(native, transcript, row["duration_seconds"], job)
        write_json(folder / "native_words.json", words)
        write_bytes(folder / "word_transcript.txt", reconstructed.encode("utf-8"))
        write_json(folder / "http.json", {"status": 200, "submission_status": 201, "job_id": job_id})
        summary = {**row, **parsed, "job_id": job_id, "dataset_audio_used": True,
                   "reserved_evaluation_cases_used": False, "request_elapsed_seconds": elapsed,
                   "elapsed_to_observed_done_seconds": elapsed,
                   "real_time_factor": elapsed / row["duration_seconds"],
                   "native_response_sha256": sha(folder / "native_response.json"),
                   "transcript_sha256": sha(folder / "transcript.txt"),
                   "word_transcript_sha256": sha(folder / "word_transcript.txt"),
                   "workspace_training_opt_out_confirmed_by_operator": True,
                   "provider_zero_retention_verified": False, "actual_credits_used": None, "actual_cost_usd": None}
        write_json(folder / "summary.json", summary)
        write_json(folder / "evidence_sha256.json", {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()})
        verify_hashes(folder, REQUIRED)
        # Delete only this completed job after all local evidence has been verified.
        write_json(folder / "deletion_attempt.json", {"id": job_id, "timestamp_utc": sm.now()})
        response = session.delete(url, timeout=(30, 60), allow_redirects=False)
        write_json(folder / "deletion_http.json", {"status": response.status_code, "timestamp_utc": sm.now()})
        sm.response_file(folder / "deletion_response.json", response, {200})
        require(response.json()["job"]["id"] == job_id, "Deletion response job ID differs")
        print("Remote deletion: PASS | Local evidence preserved")
        status = checkpoint(row, manifest_hash)
        print(status, "| Words:", parsed["word_count"], "| Runtime:", round(elapsed, 2),
              "| Timestamp quality:", parsed["timestamp_quality"], "| Zero duration:", parsed["zero_duration"],
              "| Overlaps:", parsed["overlaps"], flush=True)
        require(status == "PASS", "Technical review needed; stopping before further submissions")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument("--case-id", choices=sorted(CASES))
    choose.add_argument("--all", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--available-credits", type=float)
    args = parser.parse_args()
    require(not args.execute or (args.case_id or args.all), "--execute requires explicit --case-id or --all")
    sm.self_test()
    hashes = verify_synthetic()
    rows = inventory()
    manifest_hash = freeze(rows, hashes)
    pending = []
    selected = [r for r in rows if args.case_id is None or r["case_id"] == args.case_id]
    # Check every checkpoint before any new upload, including unselected recordings.
    for row in rows:
        status = checkpoint(row, manifest_hash)
        require(status in {"PASS", "NOT_STARTED"}, "Incomplete/review checkpoint; no new submissions")
        if row in selected:
            print(row["recording"], "|", status)
            if status == "NOT_STARTED":
                pending.append(row)
    seconds = sum(r["duration_seconds"] for r in pending)
    credits = math.ceil(seconds * RATE * 10000) / 10000
    print("\nExperiment:", OUT.name)
    print("Frozen input manifest: PASS")
    print("Manifest SHA256:", manifest_hash)
    print("Selected recordings:", len(selected))
    print("Completed checkpoints:", len(selected) - len(pending))
    print("Pending recordings:", len(pending))
    print("Pending audio seconds:", round(seconds, 3))
    print("Estimated pending credits:", credits)
    print("Reserved evaluation cases used: False")
    if not args.execute:
        print("Eligibility record exists:", (OUT / "eligibility_decision_v1.json").is_file())
        print("\nDRY RUN: PASS | API requests submitted: 0")
        return
    decision_hash = decision()
    require(args.available_credits is not None and math.isfinite(args.available_credits)
            and args.available_credits >= credits + BUFFER, "Insufficient current credits including 1-credit buffer")
    require(bool(os.environ.get("SPEECHMATICS_API_KEY")), "Missing Speechmatics API key")
    for row in pending:
        require(decision() == decision_hash, "Eligibility record changed")
        print("\nSubmitting:", row["recording"], "| Duration:", row["duration_seconds"], flush=True)
        submit(row, manifest_hash, decision_hash)
    print("\nSELECTED DEVELOPMENT EXECUTION: PASS")

if __name__ == "__main__":
    try:
        # Legacy synthetic helper uses paths relative to repository root.
        require(Path.cwd().resolve() == ROOT, "Run from repository root")
        main()
    except Exception as exc:
        print("STOP:", str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
              "| Inspect saved evidence; do not resubmit.", file=sys.stderr)
        sys.exit(1)
