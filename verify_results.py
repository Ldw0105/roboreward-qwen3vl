from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from data import DATA, ROOT, read_rows, sha256
from metrics import paired, parse_score, summarize


RESULTS = ROOT / "results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_indices():
    lock = read_json(DATA / "eval-lock.json")
    for name, digest in lock["manifests"].items():
        require(sha256(DATA / name) == digest, f"Index checksum mismatch: {name}")
    return {r["sample_id"]: r["video_sha256"] for r in read_json(RESULTS / "data-audit.json")}


def verify_predictions(run, manifest, video_hashes):
    directory = RESULTS / run
    rows = read_rows(directory / "predictions.jsonl")
    protocol = read_json(directory / "protocol.json")
    expected = read_rows(DATA / manifest)
    columns = ("sample_id", "task", "reward", "file_name")
    modes = {mode: [row for row in rows if row["mode"] == mode] for mode in protocol["modes"]}
    require(sum(map(len, modes.values())) == len(rows), f"Unknown input mode in {run}")
    for mode, records in modes.items():
        for row, label in zip(records, expected, strict=True):
            require(all(row[key] == label[key] for key in columns), f"Manifest mismatch in {run}/{mode}")
            require(row["prediction"] == parse_score(row["raw_output"]), f"Invalid score parsing in {run}/{mode}")
            require(row["video_sha256"] == video_hashes[row["sample_id"]], f"Video hash mismatch in {run}/{mode}")
            require(row["frames"][-1]["index"] == row["total_frames"] - 1, f"Final frame mismatch in {run}/{mode}")
            count = 1 if mode == "last" else min(protocol["frames"], row["total_frames"])
            require(len(row["frames"]) == count, f"Frame count mismatch in {run}/{mode}")
    scores = {mode: summarize(records) for mode, records in modes.items()}
    scores["last_to_multi"] = paired(modes["last"], modes["multi"])
    require(json.loads(json.dumps(scores)) == read_json(directory / "summary.json"), f"Summary mismatch in {run}")
    print(f"Verified {run}: {len(rows)} saved predictions")


def verify_training():
    training = RESULTS / "train-main"
    summary = read_json(training / "summary.json")
    steps = read_rows(training / "train.jsonl")
    train_index = read_rows(DATA / "train.jsonl")
    require(sha256(DATA / "train.jsonl") == read_json(training / "protocol.json")["train_index_sha256"],
            "Training index checksum mismatch")
    require([s["step"] for s in steps] == list(range(1, summary["update_steps"] + 1)), "Training step mismatch")
    counts = Counter(m["sample_id"] for s in steps for m in s["micro_batches"])
    require(counts == Counter({r["sample_id"]: 2 for r in train_index}), "Training sample coverage mismatch")
    require(sum(counts.values()) == summary["micro_batches"], "Training micro-batch count mismatch")
    for key in ("peak_allocated_mib", "peak_reserved_mib"):
        require(max(step[key] for step in steps) == summary[key], f"Incorrect training {key}")

    for checkpoint in summary["validation"]:
        directory = training / f"step-{checkpoint['step']:04d}"
        metrics = summarize(read_rows(directory / "validation.jsonl"))
        require(all(checkpoint[key] == value for key, value in json.loads(json.dumps(metrics)).items()),
                f"Validation metrics mismatch at step {checkpoint['step']}")
    best = min(summary["validation"], key=lambda v: (v["mae_invalid_penalty_4"], -v["valid_outputs"], v["step"]))
    require(best == summary["selected"], "Selected checkpoint disagrees with validation scores")
    adapter = training / f"step-{best['step']:04d}" / "adapter" / "adapter_model.safetensors"
    digest = sha256(adapter)
    require(digest == summary["selected_adapter_sha256"], "Adapter weights checksum mismatch")
    require(digest == read_json(RESULTS / "test-lora" / "protocol.json")["adapter_sha256"],
            "Adapter weights differ from the tested checkpoint")
    print(f"Verified {len(train_index)} training clips, {len(steps)} steps and the selected adapter")


def main():
    video_hashes = verify_indices()
    verify_training()
    verify_predictions("pilot-paired", "pilot.jsonl", video_hashes)
    verify_predictions("test-base", "test.jsonl", video_hashes)
    verify_predictions("test-lora", "test.jsonl", video_hashes)
    with TemporaryDirectory() as temporary:
        result = Path(temporary) / "comparison"
        subprocess.run([sys.executable, str(ROOT / "compare.py"),
                        "--base", str(RESULTS / "test-base"),
                        "--adapted", str(RESULTS / "test-lora"), "--out", str(result)], check=True)
        archive = RESULTS / "test-comparison"
        require(read_json(result / "summary.json") == read_json(archive / "summary.json"), "Comparison summary mismatch")
        require(read_rows(result / "paired.jsonl") == read_rows(archive / "paired.jsonl"), "Paired records mismatch")
    print("Verified the archived pilot, training, adapter and paired test results.")


if __name__ == "__main__":
    main()
