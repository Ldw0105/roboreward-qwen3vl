import argparse
import json
from pathlib import Path
import random
from statistics import mean
import time

from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch.nn.functional import cross_entropy

from data import DATA, locked_eval_rows, read_rows, sha256, task_key
from evaluate import evaluate_rows
from fetch_model import MODEL_DIR
from frames import load_clip
from model import DEFAULT_EDGE, DEFAULT_FRAMES, SEED, load_model, peak_memory, prepare_inputs, runtime_config


def training_input(processor, row, count, edge):
    images, _ = load_clip(row, count, edge)
    return prepare_inputs(processor, row["task"], images)


def adapter_loss(model, processor, inputs, reward):
    digit = processor.tokenizer.encode(str(reward), add_special_tokens=False)
    if len(digit) != 1 or processor.tokenizer.eos_token_id is None:
        raise ValueError("Training expects a one-token score and a chat EOS token")
    device = model.device
    data = {name: value.to(device) for name, value in inputs.items()}
    target = torch.tensor([*digit, processor.tokenizer.eos_token_id], device=device)
    data["input_ids"] = torch.cat((data["input_ids"], target[:1].view(1, 1)), dim=1)
    data["attention_mask"] = torch.cat((data["attention_mask"], data["attention_mask"].new_ones((1, 1))), dim=1)
    # The final prompt position predicts the score. The score position predicts EOS.
    logits = model(**data, use_cache=False, logits_to_keep=2).logits[0].float()
    return cross_entropy(logits, target)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Train and validate LoRA for RoboReward score generation.")
    parser.add_argument("--train-index", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_DIR, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--max-edge", type=int, default=DEFAULT_EDGE)
    parser.add_argument("--validate-at", type=int, nargs="+", default=[])
    parser.add_argument("--probe", action="store_true", help="Run on the longest sampled inputs and skip validation")
    args = parser.parse_args()
    if min(args.steps, args.grad_accum, args.rank) < 1 or args.lr <= 0 or args.frames < 2 or args.max_edge < 64:
        parser.error("Use positive steps, accumulation, rank, and learning rate, with at least two frames")
    if not args.probe and (not args.validate_at or min(args.validate_at) < 1 or max(args.validate_at) != args.steps):
        parser.error("Include the last training step in --validate-at")

    held_out = locked_eval_rows()
    valid_rows = read_rows(DATA / "validation.jsonl")
    train_rows = read_rows(args.train_index)
    excluded_episodes = {r["episode"] for r in held_out}
    excluded_tasks = {task_key(r) for r in held_out}
    if not train_rows or any(r["split"] != "train" or r["episode"] in excluded_episodes
                             or task_key(r) in excluded_tasks for r in train_rows):
        raise ValueError("Use only official training data disjoint from the locked evaluation rows")

    args.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    print(f"Loading BF16 base for LoRA; {len(train_rows)} training clips", flush=True)
    model, processor = load_model(args.model)
    targets = [name for name, _ in model.named_modules()
               if name.startswith("model.language_model.layers.") and name.endswith((".q_proj", ".v_proj"))]
    if len(targets) != 2 * model.config.text_config.num_hidden_layers:
        raise ValueError("The expected language-model Q and V projections could not be identified")
    model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=targets,
    ))
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".language_model.layers." not in name or ".lora_" not in name for name, _ in trainable):
        raise ValueError("Only LoRA weights in the language model should be trainable")
    parameters = [param for _, param in trainable]
    total_params = sum(param.numel() for param in model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01, foreach=False)
    config = {
        **runtime_config(),
        "seed": SEED,
        "train_index": str(args.train_index),
        "train_index_sha256": sha256(args.train_index),
        "validation_index_sha256": sha256(DATA / "validation.jsonl"),
        "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        "trainable_parameters": sum(param.numel() for param in parameters),
        "total_parameters": total_params,
        "adapter_dtype": str(parameters[0].dtype),
        "targets": targets,
        "label_positions": ["score digit", "chat EOS"],
    }
    write_json(args.out / "protocol.json", config)
    if not args.probe:
        with model.disable_adapter():
            base_validation = evaluate_rows(model.eval(), processor, valid_rows, ["multi"], args.frames, args.max_edge,
                                            args.out / "validation-base.jsonl")["multi"]
        write_json(args.out / "validation-base-summary.json", base_validation)
        print(f"base validation: MAE={base_validation['mae_valid']} "
              f"valid={base_validation['valid_outputs']}/{len(valid_rows)}", flush=True)

    if args.probe:
        prepared = [(row, training_input(processor, row, args.frames, args.max_edge)) for row in train_rows]
        prepared.sort(key=lambda item: item[1].input_ids.shape[1], reverse=True)
        probe_inputs = {row["sample_id"]: inputs for row, inputs in prepared}
        order = [row for row, _ in prepared]
    else:
        probe_inputs = {}
        order = train_rows.copy()
        rng.shuffle(order)

    model.train()
    epoch_pos = 0
    peak_allocated, peak_reserved, longest = 0, 0, 0
    validation = []
    with (args.out / "train.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            batch_rows = []
            losses = []
            for _ in range(args.grad_accum):
                if epoch_pos == len(order):
                    epoch_pos = 0
                    if not args.probe:
                        rng.shuffle(order)
                row = order[epoch_pos]
                epoch_pos += 1
                inputs = probe_inputs.get(row["sample_id"])
                if inputs is None:
                    inputs = training_input(processor, row, args.frames, args.max_edge)
                loss = adapter_loss(model, processor, inputs, row["reward"])
                (loss / args.grad_accum).backward()
                losses.append(loss.detach().item())
                tokens = inputs.input_ids.shape[1]
                longest = max(longest, tokens)
                batch_rows.append({"sample_id": row["sample_id"], "input_tokens": tokens, "reward": row["reward"]})
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            torch.cuda.synchronize()
            peaks = peak_memory()
            peak_allocated = max(peak_allocated, peaks["peak_allocated_mib"])
            peak_reserved = max(peak_reserved, peaks["peak_reserved_mib"])
            record = {"step": step, "loss": mean(losses), "grad_norm": grad_norm, "micro_batches": batch_rows,
                      "seconds": round(time.perf_counter() - started, 4), **peaks}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(f"step {step}/{args.steps} loss={record['loss']:.5f} "
                  f"allocated={peaks['peak_allocated_mib']:.1f} MiB reserved={peaks['peak_reserved_mib']:.1f} MiB", flush=True)

            if not args.probe and step in args.validate_at:
                optimizer.zero_grad(set_to_none=True)
                stage = args.out / f"step-{step:04d}"
                model.save_pretrained(stage / "adapter", safe_serialization=True)
                score = evaluate_rows(model.eval(), processor, valid_rows, ["multi"], args.frames, args.max_edge,
                                      stage / "validation.jsonl")["multi"]
                result = {"step": step, "adapter": str(stage / "adapter"), **score}
                validation.append(result)
                write_json(stage / "validation-summary.json", result)
                print(f"validation step {step}: MAE={score['mae_valid']} valid={score['valid_outputs']}/{len(valid_rows)}", flush=True)
                model.train()

    updated = sum(torch.count_nonzero(p.detach()).item() for name, p in trainable if ".lora_B." in name)
    if not updated:
        raise ValueError("No LoRA B parameter changed from its zero initialization")
    torch.cuda.synchronize()
    summary = {
        "training_clips_available": len(train_rows),
        "trainable_parameters": config["trainable_parameters"],
        "update_steps": args.steps,
        "micro_batches": args.steps * args.grad_accum,
        "longest_prompt_tokens": longest,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "nonzero_lora_b_values": updated,
        "validation": validation,
    }
    if validation:
        winner = min(validation, key=lambda v: (v["mae_invalid_penalty_4"], -v["valid_outputs"], v["step"]))
        summary["selection_metric"] = "Validation MAE with 4-point penalty for invalid output, then validity, then earlier step"
        summary["selected"] = winner
        summary["selected_adapter_sha256"] = sha256(Path(winner["adapter"]) / "adapter_model.safetensors")
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
