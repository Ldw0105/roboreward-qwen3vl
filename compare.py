import argparse
import json
from pathlib import Path
from data import read_rows
from metrics import paired, summarize


def breakdown(before, after, field):
    result = {}
    for value in sorted({row[field] for row in before}):
        left = [row for row in before if row[field] == value]
        right = [row for row in after if row[field] == value]
        result[str(value)] = {"base": summarize(left), "adapted": summarize(right)}
    return result


def main():
    parser = argparse.ArgumentParser(description="Check and compare identical RoboReward inputs before and after LoRA.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    before_config = json.loads((args.base / "protocol.json").read_text(encoding="utf-8"))
    after_config = json.loads((args.adapted / "protocol.json").read_text(encoding="utf-8"))
    for field, value in before_config.items():
        if field not in {"adapter", "adapter_sha256", "index"} and after_config[field] != value:
            raise ValueError(f"Evaluation configuration changed: {field}")
    if before_config["adapter"] is not None or after_config["adapter"] is None:
        raise ValueError("Expected unadapted model for --base and a saved adapter for --adapted")

    before = read_rows(args.base / "predictions.jsonl")
    after = read_rows(args.adapted / "predictions.jsonl")
    summary = {}
    rows = []
    for mode in before_config["modes"]:
        left = [row for row in before if row["mode"] == mode]
        right = [row for row in after if row["mode"] == mode]
        summary[mode] = {
            "base": summarize(left),
            "adapted": summarize(right),
            "pairing": paired(left, right),
            "per_reward": breakdown(left, right, "reward"),
            "per_source": breakdown(left, right, "source"),
        }
        lookup = {row["sample_id"]: row for row in right}
        for base in left:
            adaptation = lookup[base["sample_id"]]
            target = base["reward"]
            before_score = base["prediction"]
            after_score = adaptation["prediction"]
            before_error = None if before_score is None else abs(before_score - target)
            after_error = None if after_score is None else abs(after_score - target)
            rows.append({
                "sample_id": base["sample_id"],
                "task": base["task"],
                "source": base["source"],
                "file_name": base["file_name"],
                "mode": mode,
                "reward": target,
                "frames": base["frames"],
                "base_raw": base["raw_output"],
                "adapted_raw": adaptation["raw_output"],
                "base_prediction": before_score,
                "adapted_prediction": after_score,
                "base_absolute_error": before_error,
                "adapted_absolute_error": after_error,
            })
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "paired.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for mode, scores in summary.items():
        print(f"{mode}: valid MAE {scores['base']['mae_valid']} -> {scores['adapted']['mae_valid']}; "
              f"paired {scores['pairing']}")


if __name__ == "__main__":
    main()
