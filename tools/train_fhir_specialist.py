#!/usr/bin/env python3
"""Clean-room LoRA trainer for the keel `healthcare-fhir-v1` specialist.

Matches `crates/keel-runtime/src/fhir_pipeline.rs` and `prompt.rs` byte for byte.
Runs locally on Apple Silicon (MPS bf16) or CUDA (bf16), emitting the exact
`keel-lora-v1` `adapter.safetensors` + `adapter_config.json` consumed by
`tools/build_release.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from train_specialist import (
    FORMAT_ADAPTER,
    FORMAT_TRAIN_SUMMARY,
    LORA_TARGETS,
    build_token_plan,
    install_lora,
    resolve_device,
    sha256_file,
    sha256_hex,
    special_token_ids,
    write_json,
)

FHIR_PACK_ID = "healthcare-fhir-v1"
FHIR_PROMPT_FORMAT = "keel-fhir-json-v1"


def render_fhir_example(pack: dict, item: dict) -> dict[str, str]:
    """Matches `keel_runtime::fhir_pipeline::render_fhir_prompt` byte for byte."""
    payload = {
        "doc_type": item["doc_type"],
        "document_text": item["document_text"],
        "prompt_format": pack["prompt_format"],
    }
    payload_json = json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    target_json = json.dumps(item["model_target"], separators=(",", ":"), ensure_ascii=False)
    return {
        "system_segment": f"system\n{pack['system_prompt']}",
        "payload_segment": f"user\n{payload_json}",
        "target": target_json,
    }


def load_fhir_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def train(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    pack = json.loads(Path(args.pack).read_text(encoding="utf-8"))
    if pack.get("pack_id") != FHIR_PACK_ID or pack.get("prompt_format") != FHIR_PROMPT_FORMAT:
        raise ValueError("pack.json is not healthcare-fhir-v1")
    if sha256_hex(pack["system_prompt"].encode("utf-8")) != pack["system_prompt_sha256"]:
        raise ValueError("system_prompt_sha256 mismatch")
    min_seq_len = int(pack["max_input_tokens"]) + int(pack["max_output_tokens"])
    if args.max_seq_len < min_seq_len:
        raise ValueError(
            f"--max-seq-len ({args.max_seq_len}) must be >= max_input_tokens + max_output_tokens ({min_seq_len})"
        )

    records = load_fhir_records(Path(args.train_pool))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    print(f"Device: {device}, dtype: {dtype}, records: {len(records)}", flush=True)

    tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    special = special_token_ids(tokenizer)
    plan_ids = {
        "special": special,
        "encode": lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
    }

    examples = []
    dropped = 0
    for item in records:
        # Stage A rejects negative inputs pre-inference; train strictly on extractable items
        # plus optional abstain examples when --include-negatives is set.
        if item.get("expected_status") != "extract" and not args.include_negatives:
            continue
        ex = render_fhir_example(pack, item)
        input_ids, labels = build_token_plan(plan_ids, ex)
        if len(input_ids) > args.max_seq_len:
            dropped += 1
            continue
        examples.append((input_ids, labels))
    if not examples:
        raise RuntimeError("no_examples_within_max_seq_len")
    print(
        f"Prepared {len(examples)} examples (dropped {dropped} > {args.max_seq_len} tokens)",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=dtype,
        attn_implementation="eager",
    )
    inner_model = getattr(model, "model", model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner_model, attr):
            setattr(inner_model, attr, None)
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)
    targets = install_lora(model, args.rank, args.alpha)
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"Installed LoRA on {len(targets)} modules ({sum(p.numel() for p in lora_params):,} params)",
        flush=True,
    )

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)
    total_steps = (len(examples) * args.epochs + args.grad_accum - 1) // args.grad_accum
    if args.max_steps and args.max_steps < total_steps:
        total_steps = args.max_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1), eta_min=args.lr * 0.05
    )

    model.train()
    t0 = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    running_loss = 0.0
    loss_count = 0

    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        order = list(range(len(examples)))
        random.Random(args.seed + epoch).shuffle(order)
        for step_i, idx in enumerate(order, 1):
            input_ids, labels = examples[idx]
            inp = torch.tensor([input_ids], dtype=torch.long, device=device)
            lbl = torch.tensor([labels], dtype=torch.long, device=device)
            out = model(input_ids=inp, labels=lbl)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu())
            loss_count += 1
            del inp, lbl, out, loss

            if step_i % args.grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if device == "mps":
                    torch.mps.empty_cache()
                global_step += 1
                if global_step % args.log_every == 0 or global_step == total_steps:
                    elapsed = time.monotonic() - t0
                    avg = running_loss / max(loss_count, 1)
                    print(
                        f"epoch {epoch + 1}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    loss_count = 0
                if args.max_steps and global_step >= args.max_steps:
                    stop = True
                    break

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            tensors[f"{name}.lora_A"] = module.lora_A.detach().to("cpu", dtype=torch.float32).contiguous()
            tensors[f"{name}.lora_B"] = module.lora_B.detach().to("cpu", dtype=torch.float32).contiguous()

    adapter_path = out_dir / "adapter.safetensors"
    save_file(tensors, str(adapter_path))
    adapter_sha = sha256_file(adapter_path)

    write_json(
        out_dir / "adapter_config.json",
        {
            "format": FORMAT_ADAPTER,
            "pack_id": FHIR_PACK_ID,
            "base_model": args.base_model,
            "base_model_revision": args.base_model_revision,
            "rank": args.rank,
            "alpha": args.alpha,
            "target_modules": sorted(LORA_TARGETS),
            "modules": sorted(targets),
            "train_max_seq_len": args.max_seq_len,
            "weights_file": "adapter.safetensors",
            "weights_sha256": adapter_sha,
        },
    )
    write_json(
        out_dir / "train_summary.json",
        {
            "format": FORMAT_TRAIN_SUMMARY,
            "pack_id": FHIR_PACK_ID,
            "device": device,
            "dtype": str(dtype),
            "examples": len(examples),
            "dropped": dropped,
            "epochs": args.epochs,
            "steps": global_step,
            "train_max_seq_len": args.max_seq_len,
            "rank": args.rank,
            "alpha": args.alpha,
            "lr": args.lr,
            "seed": args.seed,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "adapter_sha256": adapter_sha,
        },
    )
    print(f"Saved adapter to {out_dir} (sha256={adapter_sha})", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--train-pool", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base-model", default="google/gemma-4-E4B-it")
    p.add_argument("--base-model-revision", default="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=2600)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260410)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--include-negatives", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
