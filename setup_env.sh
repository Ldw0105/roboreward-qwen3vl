#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

env_dir="${ROBOREWARD_ENV:-$HOME/.venvs/roboreward}"
wheel_dir="${ROBOREWARD_WHEELS:-.cache/wheelhouse}"
bootstrap="${ROBOREWARD_PYTHON:-python3.10}"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$bootstrap" -m venv --copies "$env_dir"
fi

py="$env_dir/bin/python"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_DEFAULT_TIMEOUT=25
pip_links=()
if [[ -d .cache/wheelhouse ]]; then
    pip_links=(--find-links .cache/wheelhouse)
fi
if [[ "${ROBOREWARD_OFFLINE:-0}" == 1 ]]; then
    pip_links+=(--no-index)
fi
if ! "$py" -c 'import torch, torchvision; assert torch.__version__.startswith("2.5.1") and torch.version.cuda == "12.4"' 2>/dev/null; then
    if [[ -f "$wheel_dir/torch-2.5.1-cp310-cp310-manylinux1_x86_64.whl" ]]; then
        "$py" -m pip install "${pip_links[@]}" "$wheel_dir"/torch-2.5.1-cp310-cp310-manylinux1_x86_64.whl \
            "$wheel_dir"/torchvision-0.20.1-cp310-cp310-manylinux1_x86_64.whl \
            "$wheel_dir"/nvidia_*.whl "$wheel_dir"/triton-3.1.0-*.whl \
            "$wheel_dir"/numpy-1.26.4-*.whl "$wheel_dir"/pillow-11.1.0-*.whl
    else
        "$py" -m pip install --index-url https://download.pytorch.org/whl/cu124 'torch==2.5.1' 'torchvision==0.20.1'
        "$py" -m pip install 'numpy==1.26.4' 'Pillow==11.1.0'
    fi
fi
"$py" -m pip install "${pip_links[@]}" -r requirements.txt
"$py" -m pip check
"$py" -c 'import torch, transformers, av, peft; from transformers import Qwen3VLForConditionalGeneration; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16); assert (x @ x)[0, 0].item() == 64; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "Transformers", transformers.__version__, "PyAV", av.__version__, "PEFT", peft.__version__, "GPU", torch.cuda.get_device_name())'
