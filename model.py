import time

import torch
from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration

from fetch_model import MODEL_DIR, MODEL_ID, MODEL_REVISION, WEIGHT_SHA256


SEED = 42
DEFAULT_FRAMES = 4
DEFAULT_EDGE = 256
MAX_NEW_TOKENS = 8
PROMPT = """Judge how far the robot completed the task by the end of the rollout. The image(s) are in chronological order and the last image shows the final state. Use earlier evidence when available to judge what changed and what remains achieved at the end.
Task: {task}
1 = no goal-relevant change at the end.
2 = small but insufficient progress toward the goal.
3 = meaningful progress, with a major requirement or multiple requirements missing.
4 = core goal achieved, with a single minor requirement missing.
5 = all requirements are satisfied.
Return only one digit from 1 to 5."""


def load_model(model_dir=MODEL_DIR, adapter=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires a CUDA device with BF16 support")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    return model.eval(), processor


def messages(task, images):
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": PROMPT.format(task=task)})
    return [{"role": "user", "content": content}]


def prepare_inputs(processor, task, images):
    prompt = processor.apply_chat_template(messages(task, images), tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=images, return_tensors="pt")


def peak_memory():
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3),
    }


@torch.inference_mode()
def predict(model, processor, task, images):
    cpu_inputs = prepare_inputs(processor, task, images)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inputs = cpu_inputs.to(model.device)
    start = time.perf_counter()
    generation = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        pad_token_id=model.generation_config.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    full = model.generate(**inputs, generation_config=generation, use_model_defaults=False, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    prompt_len = inputs.input_ids.shape[1]
    ids = full[0, prompt_len:].tolist()
    return {
        "raw_output": processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "generated_token_ids": ids,
        "input_tokens": prompt_len,
        "generation_seconds": round(elapsed, 4),
        **peak_memory(),
    }


def runtime_config():
    import transformers

    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "weight_sha256": WEIGHT_SHA256,
        "transformers": transformers.__version__,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "attention": "sdpa",
        "prompt_template": PROMPT,
        "decode": {"do_sample": False, "use_model_defaults": False,
                   "max_new_tokens": MAX_NEW_TOKENS, "use_cache": True},
    }
