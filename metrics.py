from collections import Counter
import re
from statistics import mean


def parse_score(raw):
    score = raw.strip()
    return int(score) if re.fullmatch(r"[1-5]", score) else None


def summarize(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty run")
    valid = [row for row in rows if row["prediction"] is not None]
    errors = [abs(r["prediction"] - r["reward"]) for r in valid]
    return {
        "samples": len(rows),
        "valid_outputs": len(valid),
        "valid_rate": len(valid) / len(rows),
        "mae_valid": mean(errors) if errors else None,
        "mae_invalid_penalty_4": (sum(errors) + 4 * (len(rows) - len(valid))) / len(rows),
        "exact": sum(error == 0 for error in errors),
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in rows),
        "peak_reserved_mib": max(row["peak_reserved_mib"] for row in rows),
        "target_counts": dict(sorted(Counter(r["reward"] for r in rows).items())),
        "prediction_counts": dict(sorted(Counter(r["prediction"] for r in valid).items())),
    }


def paired(left, right):
    left_by_id = {r["sample_id"]: r for r in left}
    right_by_id = {r["sample_id"]: r for r in right}
    if len(left_by_id) != len(left) or len(right_by_id) != len(right) or left_by_id.keys() != right_by_id.keys():
        raise ValueError("Paired predictions must cover the same distinct sample IDs")
    results = []
    for sample_id, first in left_by_id.items():
        second = right_by_id[sample_id]
        for field in ("file_name", "task", "reward", "video_sha256"):
            if first[field] != second[field]:
                raise ValueError(f"Unequal {field} in paired sample {sample_id}")
        if first["frames"][-1] != second["frames"][-1]:
            raise ValueError(f"Unequal final frame in paired sample {sample_id}")
        if first["mode"] == second["mode"] and first["frames"] != second["frames"]:
            raise ValueError(f"Unequal frame sequence in paired sample {sample_id}")
        results.append((first, second))

    valid = [(a, b) for a, b in results if a["prediction"] is not None and b["prediction"] is not None]
    before = [abs(a["prediction"] - a["reward"]) for a, _ in valid]
    after = [abs(b["prediction"] - b["reward"]) for _, b in valid]
    return {
        "paired_samples": len(results),
        "both_valid": len(valid),
        "left_mae_both_valid": mean(before) if before else None,
        "right_mae_both_valid": mean(after) if after else None,
        "improved": sum(b < a for a, b in zip(before, after)),
        "worsened": sum(b > a for a, b in zip(before, after)),
        "tied": sum(b == a for a, b in zip(before, after)),
    }
