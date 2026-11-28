import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import time
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPO = "teetone/RoboReward"
REVISION = "469b9af76e8539e8d2ac553b081307738fd92ca5"
HUB = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
SPLIT_COUNTS = {"train": 45072, "val": 6232, "test": 2831}
SEED = 42


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_once(path, content):
    body = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"The existing manifest differs: {path}")
    else:
        path.write_bytes(body)


def write_rows(name, rows):
    path = DATA / f"{name}.jsonl"
    write_once(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"{path.name}: {len(rows)} | rewards {dict(sorted(Counter(r['reward'] for r in rows).items()))}", flush=True)
    return path


def download(url, path):
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(6):
        try:
            with urlopen(url, timeout=35) as response, partial.open("wb") as output:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, output, length=256 * 1024)
            size = partial.stat().st_size
            if not size or (expected and size != int(expected)):
                raise OSError(f"Incomplete download for {path.name}: {size} bytes")
            partial.replace(path)
            return
        except (OSError, HTTPException):
            if attempt == 5:
                raise
            time.sleep(min(attempt + 1, 5))


def fetch_metadata():
    for split, expected in SPLIT_COUNTS.items():
        path = DATA / f"{split}.metadata.jsonl"
        download(f"{HUB}/{split}/metadata.jsonl", path)
        rows = read_rows(path)
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} rows in {path}, got {len(rows)}")
        print(f"{split}: {len(rows)} | sha256 {sha256(path)}", flush=True)


def sample_rows(split):
    metadata = read_rows(DATA / f"{split}.metadata.jsonl")
    if len(metadata) != SPLIT_COUNTS[split]:
        raise ValueError(f"Unexpected row count in official {split} metadata")
    for index, row in enumerate(metadata):
        file_name = PurePosixPath(row["file_name"])
        source = file_name.parts[0]
        original = re.match(r"(.+_originalsplit_.+?_index_\d+)", file_name.stem)
        if source == "robo_arena":
            episode = file_name.stem.split("_", 1)[0]
        elif original:
            episode = original[1]
        else:
            raise ValueError(f"Episode naming scheme changed: {file_name}")
        reward = row["reward"]
        if type(reward) is not int or reward not in range(1, 6):
            raise ValueError(f"Unexpected reward at {split} row {index}: {reward}")
        yield {
            "sample_id": f"{split}-{index:05d}",
            "split": split,
            "row_index": index,
            "source": source,
            "episode": f"{source}/{episode}",
            "file_name": file_name.as_posix(),
            "task": row["task"],
            "reward": reward,
        }


def task_key(row):
    return " ".join(re.findall(r"\w+", row["task"].casefold()))


def select(split, per_score, arena_per_score, *, seed, exclude=(), forced=()):
    rng = random.Random(seed)
    candidates = list(sample_rows(split))
    rng.shuffle(candidates)
    used_episodes = {row["episode"] for row in (*exclude, *forced)}
    excluded_tasks = {task_key(row) for row in exclude}
    selected = list(forced)
    for score in range(1, 6):
        pools = defaultdict(deque)
        for row in candidates:
            if row["reward"] == score and task_key(row) not in excluded_tasks:
                pools[row["source"]].append(row)
        for arena, quota in ((True, arena_per_score), (False, per_score - arena_per_score)):
            sources = [s for s in sorted(pools) if (s == "robo_arena") == arena]
            rng.shuffle(sources)
            sources = deque(sources)
            quota -= sum(r["reward"] == score and (r["source"] == "robo_arena") == arena for r in forced)
            for _ in range(quota):
                while sources:
                    source = sources.popleft()
                    rows = pools[source]
                    while rows and rows[0]["episode"] in used_episodes:
                        rows.popleft()
                    if rows:
                        row = rows.popleft()
                        used_episodes.add(row["episode"])
                        selected.append(row)
                        if rows:
                            sources.append(source)
                        break
                else:
                    raise ValueError(f"Insufficient unique clips in {split} for reward {score}, RoboArena={arena}")
    regular = selected[len(forced):]
    rng.shuffle(regular)
    return [*forced, *regular]


def video_path(row):
    return DATA / "videos" / row["split"] / row["file_name"]


def fetch_videos(index_paths, workers):
    rows = {video_path(row): row for path in index_paths for row in read_rows(path)}

    def fetch_one(row):
        path = video_path(row)
        relative = quote(f"{row['split']}/{row['file_name']}", safe="/")
        download(f"{HUB}/{relative}", path)
        return path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(fetch_one, rows.values()), 1):
            if count % 10 == 0 or count == len(rows):
                print(f"Videos present: {count}/{len(rows)}", flush=True)


def lock_eval(val_per_score, test_per_score):
    pilot_path = DATA / "pilot.jsonl"
    pilot = read_rows(pilot_path)
    test = select("test", test_per_score, round(test_per_score * 0.375), seed=SEED + 1, exclude=pilot)
    valid = select("val", val_per_score, round(val_per_score / 3), seed=SEED + 2, exclude=pilot + test)
    paths = [pilot_path, write_rows("validation", valid), write_rows("test", test)]
    lock = {
        "repo": REPO,
        "revision": REVISION,
        "seed": SEED,
        "metadata_sha256": {s: sha256(DATA / f"{s}.metadata.jsonl") for s in SPLIT_COUNTS},
        "manifests": {path.name: sha256(path) for path in paths},
        "validation_per_score": val_per_score,
        "test_per_score": test_per_score,
    }
    write_once(DATA / "eval-lock.json", json.dumps(lock, indent=2) + "\n")


def locked_eval_rows():
    lock = json.loads((DATA / "eval-lock.json").read_text(encoding="utf-8"))
    rows = []
    for name, expected in lock["manifests"].items():
        path = DATA / name
        if sha256(path) != expected:
            raise ValueError(f"Evaluation manifest changed since the lock: {name}")
        rows.extend(read_rows(path))
    if sha256(DATA / "train.metadata.jsonl") != lock["metadata_sha256"]["train"]:
        raise ValueError("Official train metadata changed since the evaluation lock")
    return rows


def audit(paths):
    seen_episodes, seen_hashes, seen_tasks = {}, {}, {}
    checks = []
    official = {split: list(sample_rows(split)) for split in SPLIT_COUNTS}
    for path in paths:
        for row in read_rows(path):
            if row != official[row["split"]][row["row_index"]]:
                raise ValueError(f"The row differs from the pinned RoboReward metadata: {row['sample_id']}")
            digest = sha256(video_path(row))
            key = task_key(row)
            if row["episode"] in seen_episodes or digest in seen_hashes:
                matching = seen_episodes.get(row["episode"], seen_hashes.get(digest))
                raise ValueError(f"Duplicate episode or video: {matching} and {row['sample_id']}")
            if key in seen_tasks and seen_tasks[key] != path.name:
                raise ValueError(f"Identical task across evaluation/training manifests: {row['task']}")
            seen_tasks[key] = path.name
            seen_episodes[row["episode"]] = row["sample_id"]
            seen_hashes[digest] = row["sample_id"]
            checks.append({"sample_id": row["sample_id"], "manifest": path.name, "video_sha256": digest})
    return checks


def main():
    parser = argparse.ArgumentParser(description="Stage selected RoboReward clips and preserve their official labels.")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("metadata")
    actions.add_parser("pilot")
    lock = actions.add_parser("lock")
    lock.add_argument("--val-per-score", type=int, default=6)
    lock.add_argument("--test-per-score", type=int, default=8)
    subset = actions.add_parser("train")
    subset.add_argument("--per-score", type=int, required=True)
    subset.add_argument("--name", default="train")
    fetch = actions.add_parser("fetch")
    fetch.add_argument("manifests", type=Path, nargs="+")
    fetch.add_argument("--workers", type=int, default=8)
    verify = actions.add_parser("audit")
    verify.add_argument("manifests", type=Path, nargs="+")
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)

    if args.action == "metadata":
        fetch_metadata()
    elif args.action == "pilot":
        first = next(sample_rows("val"))
        write_rows("smoke", [first])
        write_rows("pilot", select("val", 2, 1, seed=SEED, forced=[first]))
    elif args.action == "lock":
        if min(args.val_per_score, args.test_per_score) < 1:
            parser.error("Each evaluation set needs a positive count per score")
        lock_eval(args.val_per_score, args.test_per_score)
    elif args.action == "train":
        if args.per_score < 1 or Path(args.name).name != args.name:
            parser.error("Provide a positive count per score and a manifest filename stem")
        rows = select("train", args.per_score, round(args.per_score / 3), seed=SEED + 3, exclude=locked_eval_rows())
        write_rows(args.name, rows)
    elif args.action == "fetch":
        fetch_videos(args.manifests, args.workers)
    elif args.action == "audit":
        rows = audit(args.manifests)
        write_once(args.output, json.dumps(rows, indent=2) + "\n")
        print(f"Audited {len(rows)} video hashes, episode identities and instruction overlap", flush=True)


if __name__ == "__main__":
    main()
