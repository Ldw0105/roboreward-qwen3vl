from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

from data import download, sha256


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache" / "wheelhouse"
# Windows can stage Linux/Python 3.10 wheels without installing Linux modules.
PACKAGES = """
sympy==1.13.1
mpmath==1.3.0
jinja2==3.1.6
MarkupSafe==3.0.2
filelock==3.20.0
networkx==3.4.2
fsspec==2025.10.0
typing-extensions==4.15.0
setuptools==80.9.0
packaging==25.0
PyYAML==6.0.3
regex==2025.9.18
requests==2.32.5
certifi==2025.11.12
charset-normalizer==3.4.4
idna==3.11
urllib3==2.5.0
tqdm==4.67.1
tokenizers==0.22.1
safetensors==0.6.2
hf-xet==1.2.0
psutil==7.1.3
""".strip().splitlines()


def priority(filename):
    python, abi, platform = filename.removesuffix(".whl").rsplit("-", 3)[-3:]
    if platform == "any" and "py3" in python.split("."):
        return 1
    if "manylinux" not in platform or "x86_64" not in platform:
        return 0
    if python == "cp310" and abi == "cp310":
        return 3
    if abi == "abi3" and python in ("cp310", "cp39", "cp38", "cp37", "cp36"):
        return 2
    return 0


def stage(requirement):
    package, version = requirement.split("==")
    with urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=20) as response:
        release = json.load(response)
    candidates = [r for r in release["urls"] if r["filename"].endswith(".whl") and not r["yanked"]]
    wheel = max(candidates, key=lambda r: priority(r["filename"]))
    if not priority(wheel["filename"]):
        raise ValueError(f"No Linux Python 3.10 wheel for {requirement}")
    path = CACHE / wheel["filename"]
    download(wheel["url"], path)
    if sha256(path) != wheel["digests"]["sha256"]:
        raise ValueError(f"PyPI checksum mismatch: {path}")
    print(f"Verified {path.name}", flush=True)


def main():
    direct = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(stage, direct + PACKAGES))


if __name__ == "__main__":
    main()
