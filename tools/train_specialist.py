#!/usr/bin/env python3
"""Clean-room LoRA trainer for the keel-sql-warehouse-v1 SQL specialist.

The prompt contract is the one that `crates/keel-core/src/reduce.rs` and
`crates/keel-runtime/src/prompt.rs` define. The reduction, the canonical JSON
payload, and the turn layout below match those files byte for byte. The
pure-Python part runs with the standard library only. The training part imports
torch, transformers, safetensors, and tokenizers when it runs.

Checks that need no torch:

    python3 tools/train_specialist.py --check-golden \
        packs/sql-warehouse-v1/golden_vectors.json --pack packs/sql-warehouse-v1/pack.json

Training (needs torch, transformers, safetensors, tokenizers):

    python3 tools/train_specialist.py --model-dir <dir> --train-pool <train.jsonl> \
        --pack <pack.json> --out-dir <dir> [--epochs 1] [--lr 1e-4] [--rank 16] \
        [--alpha 32.0] [--grad-accum 4] [--seed 42] [--device auto] [--max-seq-len 2048]
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time

FORMAT_TRAIN_SUMMARY = "keel-train-summary-v1"
FORMAT_ADAPTER = "keel-lora-v1"
PROMPT_FORMAT = "keel-sql-json-v1"
BOS_TOKEN = "<bos>"
TURN_OPEN = "<|turn>"
TURN_CLOSE = "<turn|>"
SCHEMA_VERSION = 1
MAX_TABLES = 64
MAX_COLUMNS_PER_TABLE = 256
TRAIN_KINDS = ("answerable", "abstain")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
LORA_LAYER = re.compile(r"^(?:model\.language_model|model)\.layers\.\d+\.(?:self_attn|mlp)\.(\w+)$")
IGNORE_INDEX = -100


class ContractError(ValueError):
    """A contract violation. The caller must stop, not repair the data."""


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def fold_ident(raw):
    """ASCII-only fold. It rejects what `keel_core::identifier::fold_ident` rejects."""
    if not isinstance(raw, str) or raw == "":
        raise ContractError("empty_identifier")
    if not raw.isascii():
        raise ContractError("non_ascii_identifier")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ContractError("control_character_identifier")
    return raw.lower()


def fold_table(parts):
    if not isinstance(parts, list) or len(parts) < 2:
        raise ContractError("table_not_fully_qualified")
    return tuple(fold_ident(part) for part in parts)


def normalize_policy(policy):
    """Returns the set of granted (table, column) pairs after folding."""
    if policy.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("unsupported_policy_schema_version")
    grants = set()
    for grant in policy.get("allowed_columns", []):
        pair = (fold_table(grant["table"]), fold_ident(grant["column"]))
        if pair in grants:
            raise ContractError("duplicate_policy_grant_after_folding")
        grants.add(pair)
    return grants


def reduce_effective_schema(policy, schema, rbac_allowlist):
    """Reduces the request schema the way `keel_core::reduce::reduce_schema` does.

    A pair survives when the policy grants it, the request schema has it, the
    allowlist names its table, and the denied list does not name it. The result
    maps each folded table to its sorted columns.
    """
    grants = normalize_policy(policy)
    tables = schema.get("tables", [])
    if len(tables) > MAX_TABLES:
        raise ContractError("too_many_tables")
    request_tables = {}
    for table in tables:
        if len(table.get("columns", [])) > MAX_COLUMNS_PER_TABLE:
            raise ContractError("too_many_columns")
        key = fold_table(table["parts"])
        seen = set()
        columns = []
        for column in table.get("columns", []):
            name = fold_ident(column["name"])
            if name in seen:
                raise ContractError("duplicate_column_after_folding")
            seen.add(name)
            entry = {"name": name, "type": column["type"]}
            if column.get("enum_values") is not None:
                entry["enum_values"] = list(column["enum_values"])
            columns.append(entry)
        if key in request_tables:
            raise ContractError("duplicate_table_after_folding")
        request_tables[key] = columns
    allowed = {fold_table(parts) for parts in rbac_allowlist.get("allowed_tables", [])}
    denied = {
        (fold_table(entry["table"]), fold_ident(entry["column"]))
        for entry in rbac_allowlist.get("denied_columns", [])
    }
    effective = {}
    for key in sorted(request_tables):
        if key not in allowed:
            continue
        kept = [
            column
            for column in request_tables[key]
            if (key, column["name"]) in grants and (key, column["name"]) not in denied
        ]
        if not kept:
            continue
        effective[key] = sorted(kept, key=lambda column: column["name"])
    return effective


def canonical_payload_json(request, effective_schema):
    """The user payload. Keys keep the order of `UserPayload` in `prompt.rs`."""
    tables = []
    for key in sorted(effective_schema):
        columns = effective_schema[key]
        column_views = []
        for column in columns:
            view = {}
            if "enum_values" in column:
                view["enum_values"] = column["enum_values"]
            view["name"] = column["name"]
            view["type"] = column["type"]
            column_views.append(view)
        tables.append({"columns": column_views, "parts": list(key)})
    payload = {
        "as_of": request["as_of"],
        "dialect": request["dialect"],
        "effective_schema": {"tables": tables},
        "question": request["question"],
        "timezone": request["timezone"],
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def render_prompt_v1(pack, request, effective_schema):
    """Renders the public prefix, the user payload, and their digests."""
    system_prompt = pack["system_prompt"]
    public_prefix = f"{BOS_TOKEN}{TURN_OPEN}system\n{system_prompt}{TURN_CLOSE}\n"
    payload_json = canonical_payload_json(request, effective_schema)
    user_payload = f"{TURN_OPEN}user\n{payload_json}{TURN_CLOSE}\n{TURN_OPEN}model\n"
    return {
        "public_prefix": public_prefix,
        "user_payload": user_payload,
        "prefix_sha256": sha256_hex(public_prefix.encode("utf-8")),
        "prompt_sha256": sha256_hex((public_prefix + user_payload).encode("utf-8")),
        "system_segment": f"system\n{system_prompt}",
        "payload_segment": f"user\n{payload_json}",
    }


def render_item(pack, item):
    """Reduces and renders one pool item (a `PoolItemV1`-shaped object)."""
    effective = reduce_effective_schema(item["policy"], item["request"]["schema"],
                                        item["request"]["rbac_allowlist"])
    return render_prompt_v1(pack, item["request"], effective)


def check_pack(pack):
    if pack.get("prompt_format") != PROMPT_FORMAT:
        raise ContractError("prompt_format_unsupported")
    if sha256_hex(pack["system_prompt"].encode("utf-8")) != pack.get("system_prompt_sha256"):
        raise ContractError("system_prompt_sha256_mismatch")


def check_golden(golden_path, pack_path):
    """Checks every golden vector that carries prompt bytes. Returns a summary.

    A vector that carries `prefix_sha256` or `prompt_sha256` must match the
    rendered prompt byte for byte. Every other vector must still render with the
    pack and the policy, so a contract error stops the check.
    """
    with open(pack_path, encoding="utf-8") as handle:
        pack = json.load(handle)
    with open(golden_path, encoding="utf-8") as handle:
        golden = json.load(handle)
    check_pack(pack)
    checked, rendered_only = 0, 0
    for vector in golden["vectors"]:
        request = vector["request"]
        effective = reduce_effective_schema(vector["policy"], request["schema"],
                                            request["rbac_allowlist"])
        prompt = render_prompt_v1(pack, request, effective)
        expected = vector.get("expected", {})
        if "prefix_sha256" in expected or "prompt_sha256" in expected:
            for field in ("public_prefix", "user_payload", "prefix_sha256", "prompt_sha256"):
                if prompt[field] != expected[field]:
                    raise ContractError(f"golden_mismatch:{vector['name']}:{field}")
            checked += 1
        else:
            rendered_only += 1
    return {"vectors": len(golden["vectors"]), "prompt_checked": checked,
            "rendered_only": rendered_only, "pack_id": pack["pack_id"]}


def load_train_records(path):
    """Reads `train.jsonl`. It fails closed on any item that is not an answerable or abstain item."""
    records = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            kind = item.get("kind")
            if kind == "refuse":
                raise ContractError(f"refuse_in_train_pool:line {number}")
            if kind not in TRAIN_KINDS:
                raise ContractError(f"unknown_kind_in_train_pool:line {number}")
            records.append(item)
    if not records:
        raise ContractError("train_pool_empty")
    return records


def target_json(item):
    """The target text. Its key order and separators are fixed."""
    if item["kind"] == "answerable":
        return json.dumps({"status": "sql", "sql": item["gold_sql"]},
                          separators=(",", ":"), ensure_ascii=False)
    if item["kind"] == "abstain":
        return json.dumps({"status": "abstain", "reason_code": item["expected_reason_code"]},
                          separators=(",", ":"), ensure_ascii=False)
    raise ContractError("unsupported_training_kind")


def format_example(pack, item):
    """One training example: the prompt segments and the target text."""
    rendered = render_item(pack, item)
    return {
        "kind": item["kind"],
        "system_segment": rendered["system_segment"],
        "payload_segment": rendered["payload_segment"],
        "target": target_json(item),
    }


def build_token_plan(tokenizer_ids, example):
    """The token ids and labels, in the order that `gemma4.rs` builds them.

    `tokenizer_ids` is a function that encodes plain text. The turn markers and
    the BOS come from `special`, so tenant text can never create a marker.
    """
    special = tokenizer_ids["special"]
    encode = tokenizer_ids["encode"]
    prefix = [special[BOS_TOKEN], special[TURN_OPEN]]
    prefix += encode(example["system_segment"])
    prefix += [special[TURN_CLOSE]]
    prefix += encode("\n")
    payload = [special[TURN_OPEN]]
    payload += encode(example["payload_segment"])
    payload += [special[TURN_CLOSE]]
    payload += encode("\n")
    payload += [special[TURN_OPEN]]
    payload += encode("model\n")
    prompt_ids = prefix + payload
    target_ids = encode(example["target"]) + [special[TURN_CLOSE]]
    input_ids = prompt_ids + target_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + target_ids
    return input_ids, labels


def special_token_ids(tokenizer):
    """Returns the exact ids of the Gemma-4 markers. Each must be a special token."""
    ids = {}
    specials = tokenizer.get_added_tokens_decoder()
    for text in (BOS_TOKEN, TURN_OPEN, TURN_CLOSE):
        token_id = tokenizer.token_to_id(text)
        if token_id is None or token_id not in specials or not specials[token_id].special:
            raise ContractError(f"tokenizer_lacks_special_token:{text}")
        ids[text] = token_id
    return ids


def resolve_device(choice):
    import torch

    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_LORA_CLASS = []


def lora_linear_class():
    """Builds the LoRA wrapper on first use, so the stdlib checks never import torch."""
    if not _LORA_CLASS:
        import torch
        from torch import nn

        class LoRALinear(nn.Module):
            def __init__(self, base, rank, alpha):
                super().__init__()
                self.base = base
                self.scaling = alpha / rank
                dev = base.weight.device
                self.lora_A = nn.Parameter(
                    torch.empty(rank, base.in_features, dtype=torch.float32, device=dev)
                )
                self.lora_B = nn.Parameter(
                    torch.zeros(base.out_features, rank, dtype=torch.float32, device=dev)
                )
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

            def forward(self, x):
                delta = (x.to(torch.float32) @ self.lora_A.t()) @ self.lora_B.t()
                return self.base(x) + (delta * self.scaling).to(x.dtype)

        _LORA_CLASS.append(LoRALinear)
    return _LORA_CLASS[0]


def install_lora(model, rank, alpha):
    """Wraps each text projection in place. Returns the wrapped module names."""
    wrapper = lora_linear_class()
    targets = []
    for name, module in list(model.named_modules()):
        match = LORA_LAYER.match(name)
        if not match or match.group(1) not in LORA_TARGETS:
            continue
        if not hasattr(module, "in_features"):
            continue
        if ".layers." in name and match.group(1) in ("k_proj", "v_proj"):
            layer = int(re.search(r"\.layers\.(\d+)\.", name).group(1))
            if layer >= model_first_shared(model):
                continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child, wrapper(module, rank, alpha))
        targets.append(name)
    return targets


def model_first_shared(model):
    """Layers from this index on reuse an earlier layer's keys and values."""
    text = getattr(model.config, "text_config", model.config)
    layers = int(text.num_hidden_layers)
    shared = int(getattr(text, "num_kv_shared_layers", 0) or 0)
    return layers - shared


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def train(args):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    with open(args.pack, encoding="utf-8") as handle:
        pack = json.load(handle)
    check_pack(pack)
    records = load_train_records(args.train_pool)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tokenizer = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    special = special_token_ids(tokenizer)
    plan_ids = {
        "special": special,
        "encode": lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
    }
    examples, dropped = [], 0
    for item in records:
        example = format_example(pack, item)
        input_ids, labels = build_token_plan(plan_ids, example)
        if len(input_ids) > args.max_seq_len:
            dropped += 1
            continue
        examples.append((input_ids, labels))
    if not examples:
        raise ContractError("no_examples_within_max_seq_len")

    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype)
    model.to(device)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    targets = install_lora(model, args.rank, args.alpha)
    trainable = [p for n, p in model.named_parameters() if n.endswith(("lora_A", "lora_B"))]
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    total_steps = max(1, args.epochs * math.ceil(len(examples) / args.grad_accum))
    warmup_steps = max(1, total_steps // 20)

    def lr_for_step(step_index):
        if step_index < warmup_steps:
            return args.lr * float(step_index + 1) / float(warmup_steps)
        progress = float(step_index - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return args.lr * (0.1 + 0.9 * cosine)

    rng = random.Random(args.seed)
    losses = []
    model.train()
    started = time.time()
    step = 0
    for _ in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order), args.grad_accum):
            window = order[start:start + args.grad_accum]
            total = 0.0
            for position in window:
                input_ids, labels = examples[position]
                ids = torch.tensor([input_ids], device=device)
                lab = torch.tensor([labels], device=device)
                loss = model(input_ids=ids, labels=lab).loss / len(window)
                loss.backward()
                total += float(loss.item())
            step_lr = lr_for_step(step)
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(total)
            step += 1

    os.makedirs(args.out_dir, exist_ok=True)
    tensors = {}
    for name in targets:
        module = model.get_submodule(name)
        tensors[f"{name}.lora_A"] = module.lora_A.detach().to("cpu", torch.float32).contiguous()
        tensors[f"{name}.lora_B"] = module.lora_B.detach().to("cpu", torch.float32).contiguous()
    adapter_path = os.path.join(args.out_dir, "adapter.safetensors")
    save_file(tensors, adapter_path, metadata={"format": FORMAT_ADAPTER})
    config = {
        "format": FORMAT_ADAPTER,
        "rank": args.rank,
        "alpha": args.alpha,
        "scaling": args.alpha / args.rank,
        "target_modules": targets,
        "base_model": os.path.basename(os.path.normpath(args.model_dir)),
    }
    write_json(os.path.join(args.out_dir, "adapter_config.json"), config)
    summary = {
        "format": FORMAT_TRAIN_SUMMARY,
        "pack_sha256": sha256_file(args.pack),
        "train_pool_sha256": sha256_file(args.train_pool),
        "examples": len(examples),
        "dropped_over_max_seq_len": dropped,
        "epochs": args.epochs,
        "optimizer_steps": step,
        "lr": args.lr,
        "rank": args.rank,
        "alpha": args.alpha,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "device": device,
        "max_seq_len": args.max_seq_len,
        "lora_modules": len(targets),
        "loss_per_step": losses,
        "seconds": round(time.time() - started, 3),
        "adapter_sha256": sha256_file(adapter_path),
    }
    write_json(os.path.join(args.out_dir, "training_summary.json"), summary)
    return summary


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-golden", metavar="GOLDEN_JSON")
    parser.add_argument("--pack")
    parser.add_argument("--model-dir")
    parser.add_argument("--train-pool")
    parser.add_argument("--out-dir")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.check_golden:
            if not args.pack:
                raise ContractError("--pack is required with --check-golden")
            print(json.dumps(check_golden(args.check_golden, args.pack), sort_keys=True))
            return 0
        for name in ("model_dir", "train_pool", "pack", "out_dir"):
            if getattr(args, name) is None:
                raise ContractError(f"--{name.replace('_', '-')} is required for training")
        if args.rank < 1 or args.grad_accum < 1 or args.epochs < 1:
            raise ContractError("rank, grad-accum, and epochs must be positive")
        summary = train(args)
        print(json.dumps({"examples": summary["examples"],
                          "adapter_sha256": summary["adapter_sha256"]}, sort_keys=True))
        return 0
    except ContractError as error:
        print(f"train_specialist: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
