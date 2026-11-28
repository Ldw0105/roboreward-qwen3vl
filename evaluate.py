import argparse
import json
from pathlib import Path

import torch

from data import read_rows, sha256
from fetch_model import MODEL_DIR
from frames import load_clip
from metrics import paired, parse_score, summarize
from model import DEFAULT_EDGE, DEFAULT_FRAMES, SEED, load_model, predict, runtime_config


def evaluate_rows(model, processor, rows, modes, count, edge, output, *, show_each=False):
    groups = {mode: [] for mode in modes}
    with output.open("x", encoding="utf-8") as handle:
        for index, row in enumerate(rows, 1):
            images, clip = load_clip(row, count, edge)
            for mode in modes:
                keep = slice(-1, None) if mode == "last" else slice(None)
                result = predict(model, processor, row["task"], images[keep])
                record = {
                    **row,
                    "mode": mode,
                    "frames": clip["frames"][keep],
                    "total_frames": clip["total_frames"],
                    "original_size": clip["original_size"],
                    "video_sha256": clip["video_sha256"],
                    **result,
                    "prediction": parse_score(result["raw_output"]),
                }
                groups[mode].append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                if show_each:
                    positions = [frame["index"] for frame in record["frames"]]
                    print(f"{index}/{len(rows)} {row['sample_id']} {mode} frames={positions} "
                          f"label={row['reward']} raw={result['raw_output']!r} "
                          f"pred={record['prediction']} peak={result['peak_allocated_mib']:.1f} MiB", flush=True)
    summary = {mode: summarize(records) for mode, records in groups.items()}
    if "last" in groups and "multi" in groups:
        summary["last_to_multi"] = paired(groups["last"], groups["multi"])
    return summary


def main():
    parser = argparse.ArgumentParser(description="Score paired last-frame and multi-frame RoboReward inputs.")
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_DIR, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--modes", nargs="+", choices=("last", "multi"), default=["last", "multi"])
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--max-edge", type=int, default=DEFAULT_EDGE)
    args = parser.parse_args()
    if args.frames < 2 or args.max_edge < 64 or len(args.modes) != len(set(args.modes)):
        parser.error("Use at least two frames, max-edge of at least 64, and distinct modes")

    rows = read_rows(args.index)
    if not rows:
        parser.error("The index contains no samples")
    if args.index.name == "test.jsonl":
        lock = json.loads((args.index.parent / "eval-lock.json").read_text(encoding="utf-8"))
        if sha256(args.index) != lock["manifests"][args.index.name]:
            raise ValueError("The test manifest differs from the evaluation lock")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    print(f"Loading Qwen model on CUDA; samples={len(rows)}, modes={args.modes}", flush=True)
    model, processor = load_model(args.model, args.adapter)
    config = {
        **runtime_config(),
        "seed": SEED,
        "index": str(args.index),
        "index_sha256": sha256(args.index),
        "frames": args.frames,
        "max_edge": args.max_edge,
        "modes": args.modes,
        "adapter": None if args.adapter is None else str(args.adapter),
        "adapter_sha256": None if args.adapter is None else sha256(args.adapter / "adapter_model.safetensors"),
    }
    (args.out / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    summary = evaluate_rows(model, processor, rows, args.modes, args.frames, args.max_edge,
                            args.out / "predictions.jsonl", show_each=True)
    result = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
