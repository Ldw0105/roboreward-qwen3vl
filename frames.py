import json

import av
from PIL import Image

from data import ROOT, sha256, video_path


def sample_indices(total, requested):
    count = min(total, requested)
    if count == 1:
        return [total - 1]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def load_clip(row, count, edge):
    video = video_path(row)
    digest = sha256(video)
    cache = ROOT / ".cache" / "frames" / f"n{count}-max{edge}" / digest
    metadata = cache / "frames.json"
    if metadata.exists():
        info = json.loads(metadata.read_text(encoding="utf-8"))
    else:
        info = extract_clip(video, cache, count, edge)
        info["video_sha256"] = digest
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        temporary.replace(metadata)

    images = []
    for frame in info["frames"]:
        path = ROOT / frame["image"]
        if sha256(path) != frame["image_sha256"]:
            raise ValueError(f"Cached RGB frame changed: {path}")
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images, info


def extract_clip(video, cache, count, edge):
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        width, height = stream.width, stream.height
        total = sum(1 for _ in container.decode(video=0))
    if not total:
        raise ValueError(f"Clip has no decodable frames: {video}")

    indices = set(sample_indices(total, count))
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        rate = float(stream.average_rate) if stream.average_rate else None
        for index, frame in enumerate(container.decode(video=0)):
            if index not in indices:
                continue
            image = frame.to_image().convert("RGB")
            image.thumbnail((edge, edge), Image.Resampling.BICUBIC)
            filename = cache / f"frame-{index:05d}.png"
            temporary = filename.with_suffix(".tmp")
            image.save(temporary, format="PNG")
            temporary.replace(filename)
            timestamp = frame.time if frame.time is not None else (index / rate if rate else None)
            frames.append({
                "index": index,
                "timestamp_s": None if timestamp is None else round(timestamp, 6),
                "image": filename.relative_to(ROOT).as_posix(),
                "image_sha256": sha256(filename),
                "size": list(image.size),
            })
    if {frame["index"] for frame in frames} != indices or frames[-1]["index"] != total - 1:
        raise ValueError(f"Decoded frame numbers were inconsistent in {video}")
    return {"total_frames": total, "original_size": [width, height], "fps": rate, "frames": frames}
