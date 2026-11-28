import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import HTTPException
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen


MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
WEIGHT_SIZE = 4_255_140_312
WEIGHT_SHA256 = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
SMALL_FILES = (
    "chat_template.json", "config.json", "generation_config.json", "merges.txt",
    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "video_preprocessor_config.json", "vocab.json",
)
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen3-VL-2B-Instruct"
CHUNK = 16 * 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_small(name):
    path = MODEL_DIR / name
    if path.is_file() and path.stat().st_size:
        return
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}"
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            with urlopen(url, timeout=35) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            partial.replace(path)
            return
        except (OSError, HTTPException):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def download_chunk(parts, urls, start, stop):
    path = parts / str(start)
    size = stop - start
    for attempt in range(12):
        have = path.stat().st_size if path.exists() else 0
        if have == size:
            return size
        if have > size:
            raise ValueError(f"Oversized chunk {path}")
        first = start + have
        end = stop - 1
        url = urls[attempt % len(urls)]
        separator = "&" if "?" in url else "?"
        ranged_url = f"{url}{separator}range_key={first}-{end}-{attempt}"
        request = Request(ranged_url, headers={"Range": f"bytes={first}-{end}", "Accept-Encoding": "identity"})
        try:
            with urlopen(request, timeout=25) as response:
                expected_range = f"bytes {first}-{end}/{WEIGHT_SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise OSError(f"Unexpected response {response.status} {response.headers.get('Content-Range')}")
                with path.open("ab") as output:
                    shutil.copyfileobj(response, output, length=256 * 1024)
        except (OSError, HTTPException) as error:
            if attempt == 11:
                raise OSError(f"Could not download bytes {first}-{end}") from error
            time.sleep(min(attempt + 1, 4))
    if path.stat().st_size != size:
        raise OSError(f"Incomplete chunk {start}-{stop - 1}")
    return size


def main():
    parser = argparse.ArgumentParser(description="Download and verify the pinned Qwen model on Windows or Linux.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--mirror-url", help="Optional alternate URL of the exact same safetensors file")
    args = parser.parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    target = MODEL_DIR / "model.safetensors"
    parts = ROOT / ".cache" / "model-parts"
    parts.mkdir(parents=True, exist_ok=True)
    default_url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/model.safetensors?download=true"
    urls = [args.mirror_url, default_url] if args.mirror_url else [default_url]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        config_jobs = [pool.submit(download_small, name) for name in SMALL_FILES]
        if target.exists():
            if target.stat().st_size != WEIGHT_SIZE or sha256(target) != WEIGHT_SHA256:
                raise ValueError(f"Existing model failed integrity check: {target}")
        else:
            starts = list(range(0, WEIGHT_SIZE, CHUNK))
            jobs = [pool.submit(download_chunk, parts, urls, start, min(start + CHUNK, WEIGHT_SIZE))
                    for start in starts]
            finished = 0
            for count, job in enumerate(as_completed(jobs), 1):
                finished += job.result()
                if count % 8 == 0 or count == len(jobs):
                    print(f"Weights downloaded: {finished / 2**20:.0f}/{WEIGHT_SIZE / 2**20:.0f} MiB", flush=True)
            partial = target.with_suffix(".assembled")
            with partial.open("wb") as output:
                for start in starts:
                    with (parts / str(start)).open("rb") as source:
                        shutil.copyfileobj(source, output, length=4 * 1024 * 1024)
            if partial.stat().st_size != WEIGHT_SIZE or sha256(partial) != WEIGHT_SHA256:
                raise ValueError(f"Assembled model failed integrity check: {partial}")
            partial.replace(target)
            for start in starts:
                (parts / str(start)).unlink()

        for job in config_jobs:
            job.result()
    print(f"Verified {MODEL_ID} at {MODEL_REVISION}: {WEIGHT_SHA256}", flush=True)


if __name__ == "__main__":
    main()
