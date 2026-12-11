#!/usr/bin/env python3
"""Build Keel release bundles from a Gemma-4 base model and a LoRA adapter.

The steps are:

1. Check that the base README declares `license: apache-2.0`. Otherwise stop.
2. Merge `adapter.safetensors` into the base text weights in float32:
   `W + (alpha / r) * (B @ A)`. Vision and audio towers are skipped.
3. Write a temporary `model-f32.gguf` (GGUF v3, Gemma-4 metadata, tokenizer
   metadata, F32 tensors).
4. For each `--quant`, run `llama-quantize` into `<out-dir>/<quant>/model.gguf`,
   check the result against the Gemma-4 layout that `keel-runtime` loads, copy
   `pack.json`, `config.json`, and `tokenizer.json`, and write `release.json`.
5. Remove the temporary F32 file.

The tensor names, shapes, and metadata follow `crates/keel-runtime/src/gemma4.rs`.
The GGUF writer and parser are in this file, so the tool needs only the standard
library and numpy.

    python3 tools/build_release.py --base-model-dir <dir> --adapter-dir <dir> \
        --pack <pack.json> --out-dir <new-dir> --quant Q8_0 [--quant Q4_K_M] \
        --base-model google/gemma-4-E4B-it \
        --base-model-revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
        [--llama-quantize llama-quantize]
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tomllib

RELEASE_FORMAT_VERSION = 1
LICENSE = "Apache-2.0"
PACK_ID = "sql-warehouse-v1"
FINANCE_PACK_ID = "finance-extract-v1"
GOV_OSCAL_PACK_ID = "gov-oscal-v1"
HEALTHCARE_FHIR_PACK_ID = "healthcare-fhir-v1"
GOV_FOIA_CUI_PACK_ID = "gov-foia-cui-v1"
FOIA_CUI_SPEC_VERSION = "32-cfr-2002-foia-v1"
SUPPORTED_PACK_IDS = (PACK_ID, FINANCE_PACK_ID, GOV_OSCAL_PACK_ID, HEALTHCARE_FHIR_PACK_ID,
                      GOV_FOIA_CUI_PACK_ID)
F32_FILE = "model-f32.gguf"
WEIGHTS_FILE = "model.gguf"
MAX_CONFIG_BYTES = 1 << 20
MAX_TOKENIZER_BYTES = 64 << 20
MAX_PACK_BYTES = 1 << 20

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGNMENT = 32
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
SCALAR_CODES = {UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I", INT32: "i",
                FLOAT32: "f", UINT64: "Q", INT64: "q", FLOAT64: "d"}
INTEGER_TYPES = {UINT8, INT8, UINT16, INT16, UINT32, INT32, UINT64, INT64}

GGML_F32, GGML_Q8_0, GGML_Q5_0, GGML_Q5_1, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K = 0, 8, 6, 7, 12, 13, 14
GGML_TYPES = {
    GGML_F32: ("F32", 1, 4), GGML_Q8_0: ("Q8_0", 32, 34), GGML_Q5_0: ("Q5_0", 32, 22),
    GGML_Q5_1: ("Q5_1", 32, 24), GGML_Q4_K: ("Q4_K", 256, 144), GGML_Q5_K: ("Q5_K", 256, 176),
    GGML_Q6_K: ("Q6_K", 256, 210),
}
K_QUANT_BLOCK = 256
TOKEN_NORMAL, TOKEN_UNKNOWN, TOKEN_CONTROL, TOKEN_USER_DEFINED, TOKEN_UNUSED, TOKEN_BYTE = 1, 2, 3, 4, 5, 6

QUANTIZATIONS = {
    "Q8_0": {
        "format": "gguf-q8_0-v1", "file_type": 7, "primary": GGML_Q8_0,
        "matrix": {GGML_Q8_0}, "fallback": {GGML_Q8_0}, "arguments": [], "fallback_arguments": [],
    },
    "Q4_K_M": {
        "format": "gguf-q4_k_m-v1", "file_type": 15, "primary": GGML_Q4_K,
        "matrix": {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K}, "fallback": {GGML_Q5_0, GGML_Q5_1, GGML_Q8_0},
        "arguments": ["--token-embedding-type", "Q6_K"],
        "fallback_arguments": ["--token-embedding-type", "Q8_0"],
    },
}

GEMMA_MODEL_TYPE = "gemma4"
TEXT_MODEL_TYPE = "gemma4_text"
SLIDING = "sliding_attention"
FULL = "full_attention"
TEXT_PREFIX = "model.language_model"
ROPE_FREQS = "rope_freqs.weight"
UNROTATED_FREQ_FACTOR = 1e30
UNQUANTIZED_MATRICES = {"per_layer_model_proj.weight"}
GLOBAL_PARTS = {
    "embed_tokens.weight": "token_embd.weight",
    "embed_tokens_per_layer.weight": "per_layer_token_embd.weight",
    "per_layer_model_projection.weight": "per_layer_model_proj.weight",
    "per_layer_projection_norm.weight": "per_layer_proj_norm.weight",
    "norm.weight": "output_norm.weight",
}
LAYER_PARTS = {
    "input_layernorm.weight": "attn_norm",
    "self_attn.q_proj.weight": "attn_q",
    "self_attn.k_proj.weight": "attn_k",
    "self_attn.v_proj.weight": "attn_v",
    "self_attn.o_proj.weight": "attn_output",
    "self_attn.q_norm.weight": "attn_q_norm",
    "self_attn.k_norm.weight": "attn_k_norm",
    "post_attention_layernorm.weight": "post_attention_norm",
    "pre_feedforward_layernorm.weight": "ffn_norm",
    "mlp.gate_proj.weight": "ffn_gate",
    "mlp.up_proj.weight": "ffn_up",
    "mlp.down_proj.weight": "ffn_down",
    "post_feedforward_layernorm.weight": "post_ffw_norm",
    "per_layer_input_gate.weight": "inp_gate",
    "per_layer_projection.weight": "proj",
    "post_per_layer_input_norm.weight": "post_norm",
    "layer_scalar": "layer_output_scale",
}
KV_PARTS = {"attn_k", "attn_v", "attn_k_norm"}
FALSE_OR_ABSENT = ("attention_bias", "attention_k_eq_v", "enable_moe_block")
NULL_OR_ABSENT = ("num_experts", "top_k_experts", "expert_intermediate_size",
                  "num_global_key_value_heads", "use_bidirectional_attention",
                  "attn_logit_softcapping", "rope_scaling", "rope_theta", "per_layer_config",
                  "query_pre_attn_scalar")
GEMMA4_VISIBLE_TOKENS = {"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
                         "<|tool_response>", "<tool_response|>", '<|"|>'}
GEMMA4_TOKEN_SCORE = -1000.0
BYTE_TOKEN = re.compile(r"<0x[0-9A-Fa-f]{2}>")
ADAPTER_FORMAT = "keel-lora-v1"


class BuildError(Exception):
    """A check failed. The build stops and removes its temporary files."""


def require(condition, message):
    if not condition:
        raise BuildError(message)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# GGUF v3 writer and parser
# ---------------------------------------------------------------------------

def gguf_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def encode_scalar(value_type, value):
    code = SCALAR_CODES[value_type]
    if value_type in INTEGER_TYPES:
        require(type(value) is int, "GGUF integer values must be integers")
    else:
        require(type(value) in (int, float) and math.isfinite(value), "GGUF float values must be finite")
    try:
        return struct.pack("<" + code, value)
    except (struct.error, OverflowError) as error:
        raise BuildError("GGUF value is out of range for its type") from error


def encode_value(value_type, value):
    if value_type == STRING:
        require(isinstance(value, str), "GGUF strings must be text")
        return gguf_string(value)
    if value_type == BOOL:
        require(type(value) is bool, "GGUF booleans must be bool")
        return b"\x01" if value else b"\x00"
    if value_type == ARRAY:
        item_type, items = value
        require(isinstance(items, list), "GGUF arrays need a list")
        head = struct.pack("<IQ", item_type, len(items))
        if item_type in SCALAR_CODES:
            for item in items:
                encode_scalar(item_type, item)
            return head + struct.pack(f"<{len(items)}{SCALAR_CODES[item_type]}", *items)
        return head + b"".join(encode_value(item_type, item) for item in items)
    require(value_type in SCALAR_CODES, "unsupported GGUF value type")
    return encode_scalar(value_type, value)


def ggml_tensor_bytes(dims, ggml_type):
    require(ggml_type in GGML_TYPES, "unsupported GGML tensor type")
    _, block, size = GGML_TYPES[ggml_type]
    elements = math.prod(dims)
    require(elements > 0 and elements % block == 0, "tensor is not whole quantization blocks")
    return elements // block * size


def gguf_header(metadata, tensors):
    """Encodes a GGUF v3 header. `tensors` is [(name, row-major dims, ggml type)].

    Returns the header bytes and [(name, data offset, byte count)].
    """
    keys = [key for key, _, _ in metadata]
    require(len(set(keys)) == len(keys), "duplicate GGUF metadata key")
    names = [name for name, _, _ in tensors]
    require(len(set(names)) == len(names), "duplicate GGUF tensor name")
    out = bytearray(GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(metadata)))
    for key, value_type, value in metadata:
        out += gguf_string(key) + struct.pack("<I", value_type) + encode_value(value_type, value)
    layout, offset = [], 0
    for name, dims, ggml_type in tensors:
        size = ggml_tensor_bytes(dims, ggml_type)
        out += gguf_string(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *reversed(dims)) + struct.pack("<IQ", ggml_type, offset)
        layout.append((name, offset, size))
        offset += size + (-size % ALIGNMENT)
    out += b"\0" * (-len(out) % ALIGNMENT)
    return bytes(out), layout


def read_gguf_header(handle):
    """Parses a GGUF v3 header from a binary file. Tensor data is not read."""
    def take(count):
        data = handle.read(count)
        require(len(data) == count, "truncated GGUF header")
        return data

    def unpack(code):
        return struct.unpack("<" + code, take(struct.calcsize("<" + code)))[0]

    def read_string():
        length = unpack("Q")
        require(length <= 1 << 30, "GGUF string is too long")
        try:
            return take(length).decode("utf-8")
        except UnicodeDecodeError as error:
            raise BuildError("GGUF string is not UTF-8") from error

    def read_value(value_type, nested=False):
        if value_type == STRING:
            return read_string()
        if value_type == BOOL:
            raw = take(1)[0]
            require(raw in (0, 1), "invalid GGUF boolean")
            return raw == 1
        if value_type == ARRAY:
            require(not nested, "nested GGUF arrays are unsupported")
            item_type, count = unpack("I"), unpack("Q")
            require(count <= 1 << 24, "GGUF array is too long")
            if item_type in SCALAR_CODES:
                code = SCALAR_CODES[item_type]
                raw = take(count * struct.calcsize("<" + code))
                return item_type, list(struct.unpack(f"<{count}{code}", raw))
            return item_type, [read_value(item_type, True) for _ in range(count)]
        require(value_type in SCALAR_CODES, "unsupported GGUF value type")
        return unpack(SCALAR_CODES[value_type])

    require(take(4) == GGUF_MAGIC, "not a GGUF file")
    require(unpack("I") == GGUF_VERSION, "unsupported GGUF version")
    tensor_count, kv_count = unpack("Q"), unpack("Q")
    require(tensor_count <= 1 << 20 and kv_count <= 1 << 16, "GGUF header counts are out of bounds")
    metadata = {}
    for _ in range(kv_count):
        key = read_string()
        require(key not in metadata, f"duplicate GGUF metadata key: {key}")
        value_type = unpack("I")
        metadata[key] = (value_type, read_value(value_type))
    alignment = ALIGNMENT
    if "general.alignment" in metadata:
        value_type, alignment = metadata["general.alignment"]
        require(value_type == UINT32 and alignment > 0 and alignment & (alignment - 1) == 0,
                "invalid general.alignment")
    tensors = []
    for _ in range(tensor_count):
        name = read_string()
        dimensions = unpack("I")
        require(1 <= dimensions <= 4, f"invalid GGUF tensor rank: {name}")
        dims = [unpack("Q") for _ in range(dimensions)]
        ggml_type = unpack("I")
        offset = unpack("Q")
        tensors.append({"name": name, "dims": list(reversed(dims)), "type": ggml_type, "offset": offset})
    position = handle.tell()
    data_offset = position + (-position % alignment)
    return {"metadata": metadata, "tensors": tensors, "alignment": alignment, "data_offset": data_offset}


# ---------------------------------------------------------------------------
# Gemma-4 text layout (mirror of crates/keel-runtime/src/gemma4.rs)
# ---------------------------------------------------------------------------

def invalid_config(name):
    return BuildError(f"invalid Gemma4 configuration {name}")


def positive_real(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def rope_layer(rope, name, rope_type):
    label = f"rope_parameters.{name}"
    layer = rope.get(name)
    require(isinstance(layer, dict) and set(layer) <= {"rope_type", "rope_theta", "partial_rotary_factor"}
            and layer.get("rope_type") == rope_type, invalid_config(label))
    require(positive_real(layer.get("rope_theta")), invalid_config(f"{label}.rope_theta"))
    partial = None
    if "partial_rotary_factor" in layer:
        partial = layer["partial_rotary_factor"]
        require(positive_real(partial) and partial <= 1, invalid_config(f"{label}.partial_rotary_factor"))
    return float(layer["rope_theta"]), partial


def text_shape(config):
    """The validated text decoder shape of a parsed root gemma4 config.json."""
    require(isinstance(config, dict) and config.get("model_type") == GEMMA_MODEL_TYPE,
            invalid_config("model_type"))
    text = config.get("text_config")
    require(isinstance(text, dict), invalid_config("text_config"))
    require(text.get("model_type") == TEXT_MODEL_TYPE, invalid_config("text_config.model_type"))

    def count(name, maximum):
        value = text.get(name)
        require(type(value) is int and 1 <= value <= maximum, invalid_config(name))
        return value

    shape = {"config": config, "text": text}
    for key, name, maximum in (
            ("layers", "num_hidden_layers", 128), ("hidden", "hidden_size", 16_384),
            ("intermediate", "intermediate_size", 65_536), ("heads", "num_attention_heads", 256),
            ("kv_heads", "num_key_value_heads", 256), ("head_dim", "head_dim", 512),
            ("global_head_dim", "global_head_dim", 512),
            ("ple_dim", "hidden_size_per_layer_input", 4096), ("vocab", "vocab_size", 1 << 20),
            ("context", "max_position_embeddings", 1 << 24)):
        shape[key] = count(name, maximum)
    shape["sliding_window"] = count("sliding_window", shape["context"])
    require(shape["heads"] % shape["kv_heads"] == 0, invalid_config("num_key_value_heads"))
    require(shape["head_dim"] % 2 == 0, invalid_config("head_dim"))
    require(shape["global_head_dim"] % 2 == 0, invalid_config("global_head_dim"))
    require(text.get("vocab_size_per_layer_input") == shape["vocab"],
            invalid_config("vocab_size_per_layer_input"))
    layers = shape["layers"]
    shared = text.get("num_kv_shared_layers")
    require(type(shared) is int and 0 <= shared and shared + 2 <= layers,
            invalid_config("num_kv_shared_layers"))
    shape["kv_shared"] = shared
    types = text.get("layer_types")
    require(isinstance(types, list) and len(types) == layers
            and all(kind in (SLIDING, FULL) for kind in types), invalid_config("layer_types"))
    shape["sliding"] = [kind == SLIDING for kind in types]
    first = layers - shared
    require(shared == 0 or (not shape["sliding"][first - 1] and shape["sliding"][first - 2]),
            invalid_config("layer_types"))
    rope = text.get("rope_parameters")
    require(isinstance(rope, dict) and set(rope) == {FULL, SLIDING}, invalid_config("rope_parameters"))
    shape["rope_theta"], partial = rope_layer(rope, FULL, "proportional")
    require(partial is not None, invalid_config("rope_parameters.full_attention"))
    rotated = partial * shape["global_head_dim"] / 2
    require(rotated >= 1 and float(rotated).is_integer(),
            invalid_config("rope_parameters.full_attention.partial_rotary_factor"))
    shape["partial_rotary_factor"] = float(partial)
    shape["rope_local_theta"], local_partial = rope_layer(rope, SLIDING, "default")
    require(local_partial is None or local_partial == 1,
            invalid_config("rope_parameters.sliding_attention.partial_rotary_factor"))
    require(text.get("hidden_activation") == "gelu_pytorch_tanh", invalid_config("hidden_activation"))
    require(text.get("tie_word_embeddings") is True, invalid_config("tie_word_embeddings"))
    require(config.get("tie_word_embeddings") is None or config["tie_word_embeddings"] is True,
            invalid_config("tie_word_embeddings"))
    double_wide = text.get("use_double_wide_mlp", False)
    require(type(double_wide) is bool, invalid_config("use_double_wide_mlp"))
    shape["double_wide"] = double_wide
    for name in FALSE_OR_ABSENT:
        require(text.get(name) is None or text[name] is False, invalid_config(name))
    for name in NULL_OR_ABSENT:
        require(text.get(name) is None, invalid_config(name))
    for key, name in (("rms_norm_eps", "rms_norm_eps"), ("softcap", "final_logit_softcapping")):
        require(positive_real(text.get(name)), invalid_config(name))
        shape[key] = float(text[name])
    return shape


def has_kv(shape, layer):
    return layer < shape["layers"] - shape["kv_shared"]


def head_dim_at(shape, layer):
    return shape["head_dim"] if shape["sliding"][layer] else shape["global_head_dim"]


def intermediate_at(shape, layer):
    if shape["double_wide"] and not has_kv(shape, layer):
        return 2 * shape["intermediate"]
    return shape["intermediate"]


def rotated_pairs(shape):
    return int(shape["partial_rotary_factor"] * shape["global_head_dim"] / 2)


def rope_freqs(shape):
    half = shape["global_head_dim"] // 2
    return [1.0 if pair < rotated_pairs(shape) else UNROTATED_FREQ_FACTOR for pair in range(half)]


def layer_dims(shape, layer, part):
    hidden, ple = shape["hidden"], shape["ple_dim"]
    head_dim = head_dim_at(shape, layer)
    q, kv = shape["heads"] * head_dim, shape["kv_heads"] * head_dim
    inter = intermediate_at(shape, layer)
    return {
        "attn_norm": [hidden], "post_attention_norm": [hidden], "ffn_norm": [hidden],
        "post_ffw_norm": [hidden], "post_norm": [hidden],
        "attn_q": [q, hidden], "attn_k": [kv, hidden], "attn_v": [kv, hidden],
        "attn_output": [hidden, q], "attn_q_norm": [head_dim], "attn_k_norm": [head_dim],
        "ffn_gate": [inter, hidden], "ffn_up": [inter, hidden], "ffn_down": [hidden, inter],
        "inp_gate": [ple, hidden], "proj": [hidden, ple], "layer_output_scale": [1],
    }[part]


def checkpoint_tensors(shape):
    """Text tensors the GGUF carries: Hugging Face name -> (GGUF name, row-major dims)."""
    all_ple = shape["layers"] * shape["ple_dim"]
    global_dims = {
        "token_embd.weight": [shape["vocab"], shape["hidden"]],
        "per_layer_token_embd.weight": [shape["vocab"], all_ple],
        "per_layer_model_proj.weight": [all_ple, shape["hidden"]],
        "per_layer_proj_norm.weight": [shape["ple_dim"]],
        "output_norm.weight": [shape["hidden"]],
    }
    tensors = {f"{TEXT_PREFIX}.{suffix}": (target, global_dims[target])
               for suffix, target in GLOBAL_PARTS.items()}
    for layer in range(shape["layers"]):
        for suffix, part in LAYER_PARTS.items():
            if has_kv(shape, layer) or part not in KV_PARTS:
                tensors[f"{TEXT_PREFIX}.layers.{layer}.{suffix}"] = (
                    f"blk.{layer}.{part}.weight", layer_dims(shape, layer, part))
    return tensors


def expected_tensors(shape):
    """GGUF tensor names and row-major dims that the release must contain."""
    tensors = {target: dims for target, dims in checkpoint_tensors(shape).values()}
    tensors[ROPE_FREQS] = [shape["global_head_dim"] // 2]
    return tensors


def embedding_rows(shape):
    return [shape["hidden"], shape["layers"] * shape["ple_dim"]]


def quantizer_arguments(shape, quantization):
    """llama-quantize options. A forced K type fails on a row that is not whole K blocks."""
    spec = QUANTIZATIONS[quantization]
    if any(row % K_QUANT_BLOCK for row in embedding_rows(shape)):
        return list(spec["fallback_arguments"])
    return list(spec["arguments"])


# ---------------------------------------------------------------------------
# Tokenizer metadata (as llama.cpp reads a Gemma-4 byte-fallback BPE tokenizer)
# ---------------------------------------------------------------------------

def merge_text(entry):
    if isinstance(entry, str):
        parts = entry.split(" ")
        require(len(parts) == 2 and all(parts), "invalid tokenizer merge")
        return entry
    require(isinstance(entry, list) and len(entry) == 2
            and all(isinstance(part, str) and part for part in entry), "invalid tokenizer merge")
    return " ".join(part.replace(" ", "Ġ") for part in entry)


def token_content(value):
    if isinstance(value, dict):
        value = value.get("content")
    require(isinstance(value, str) and value, "invalid special token")
    return value


def tokenizer_metadata(tokenizer, tokenizer_config, config):
    """GGUF tokenizer metadata for a Gemma-4 tokenizer.json and tokenizer_config.json."""
    ids_config = config["text_config"]
    vocab_size = ids_config["vocab_size"]
    model = tokenizer.get("model")
    require(isinstance(model, dict) and model.get("type") == "BPE", "releases need a BPE tokenizer")
    decoder = tokenizer.get("decoder")
    require(model.get("byte_fallback") is True and isinstance(decoder, dict)
            and decoder.get("type") == "Sequence",
            "Gemma4 releases need a byte-fallback BPE tokenizer")
    vocab = model.get("vocab")
    require(isinstance(vocab, dict) and vocab, "invalid tokenizer vocabulary")
    tokens, types = [None] * vocab_size, [None] * vocab_size
    for text, index in vocab.items():
        require(type(index) is int and 0 <= index < vocab_size, "tokenizer id exceeds vocab_size")
        require(tokens[index] is None, "duplicate tokenizer id")
        tokens[index] = text
        types[index] = TOKEN_BYTE if BYTE_TOKEN.fullmatch(text) else TOKEN_NORMAL
    added = tokenizer.get("added_tokens", [])
    require(isinstance(added, list), "invalid tokenizer added_tokens")
    for entry in added:
        require(isinstance(entry, dict) and type(entry.get("id")) is int
                and isinstance(entry.get("content"), str) and entry["content"]
                and type(entry.get("special")) is bool, "invalid tokenizer added token")
        index = entry["id"]
        require(0 <= index < vocab_size, "added token id exceeds vocab_size")
        require(tokens[index] in (None, entry["content"]), "added token conflicts with the vocabulary")
        in_vocab = tokens[index] is not None
        tokens[index] = entry["content"]
        if entry["special"]:
            types[index] = TOKEN_CONTROL
        elif not in_vocab:
            types[index] = TOKEN_USER_DEFINED
    for index in range(vocab_size):
        if tokens[index] is None:
            tokens[index], types[index] = f"[PAD{index}]", TOKEN_UNUSED
        elif tokens[index] in GEMMA4_VISIBLE_TOKENS:
            types[index] = TOKEN_USER_DEFINED
    ids = {text: index for index, text in enumerate(tokens)}
    require(len(ids) == vocab_size, "tokenizer token strings must be unique")
    merges = model.get("merges")
    require(isinstance(merges, list) and merges, "invalid tokenizer merges")
    merges = [merge_text(entry) for entry in merges]

    def special(name):
        value = tokenizer_config.get(name)
        if value is None:
            return None
        text = token_content(value)
        require(text in ids, f"{name} is not in the tokenizer vocabulary")
        return ids[text]

    bos = special("bos_token")
    if bos is None:
        bos = ids_config.get("bos_token_id")
    eos = special("eos_token")
    if eos is None:
        eos = ids_config.get("eos_token_id")
    pad = special("pad_token")
    if pad is None:
        pad = ids_config.get("pad_token_id")
    metadata = [
        ("tokenizer.ggml.model", STRING, GEMMA_MODEL_TYPE),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, tokens)),
        ("tokenizer.ggml.scores", ARRAY, (FLOAT32, [GEMMA4_TOKEN_SCORE] * vocab_size)),
        ("tokenizer.ggml.token_type", ARRAY, (INT32, types)),
        ("tokenizer.ggml.merges", ARRAY, (STRING, merges)),
    ]
    unknown = special("unk_token")
    for key, value in (("bos_token_id", bos), ("eos_token_id", eos),
                       ("unknown_token_id", unknown), ("padding_token_id", pad)):
        if value is not None:
            metadata.append((f"tokenizer.ggml.{key}", UINT32, value))
    metadata += [("tokenizer.ggml.add_bos_token", BOOL, True),
                 ("tokenizer.ggml.add_space_prefix", BOOL, False)]
    template = tokenizer_config.get("chat_template")
    if template is not None:
        require(isinstance(template, str) and template, "chat_template must be a string")
        metadata.append(("tokenizer.chat_template", STRING, template))
    return metadata


def model_metadata(shape, name):
    """The general.* and gemma4.* keys of the F32 GGUF, as the llama.cpp converter writes them."""
    layers = shape["layers"]
    widths = [intermediate_at(shape, layer) for layer in range(layers)]
    if shape["double_wide"]:
        feed_forward = ("gemma4.feed_forward_length", ARRAY, (INT32, widths))
    else:
        feed_forward = ("gemma4.feed_forward_length", UINT32, shape["intermediate"])
    return [
        ("general.architecture", STRING, GEMMA_MODEL_TYPE),
        ("general.name", STRING, name),
        ("general.file_type", UINT32, 0),
        ("general.alignment", UINT32, ALIGNMENT),
        ("gemma4.block_count", UINT32, layers),
        ("gemma4.context_length", UINT32, shape["context"]),
        ("gemma4.embedding_length", UINT32, shape["hidden"]),
        feed_forward,
        ("gemma4.attention.head_count", UINT32, shape["heads"]),
        ("gemma4.attention.head_count_kv", UINT32, shape["kv_heads"]),
        ("gemma4.attention.key_length", UINT32, shape["global_head_dim"]),
        ("gemma4.attention.value_length", UINT32, shape["global_head_dim"]),
        ("gemma4.attention.key_length_swa", UINT32, shape["head_dim"]),
        ("gemma4.attention.value_length_swa", UINT32, shape["head_dim"]),
        ("gemma4.rope.dimension_count", UINT32, shape["global_head_dim"]),
        ("gemma4.rope.dimension_count_swa", UINT32, shape["head_dim"]),
        ("gemma4.rope.freq_base", FLOAT32, shape["rope_theta"]),
        ("gemma4.rope.freq_base_swa", FLOAT32, shape["rope_local_theta"]),
        ("gemma4.attention.layer_norm_rms_epsilon", FLOAT32, shape["rms_norm_eps"]),
        ("gemma4.attention.sliding_window", UINT32, shape["sliding_window"]),
        ("gemma4.attention.sliding_window_pattern", ARRAY, (BOOL, list(shape["sliding"]))),
        ("gemma4.attention.shared_kv_layers", UINT32, shape["kv_shared"]),
        ("gemma4.embedding_length_per_layer_input", UINT32, shape["ple_dim"]),
        ("gemma4.final_logit_softcapping", FLOAT32, shape["softcap"]),
    ]


# ---------------------------------------------------------------------------
# Release validation (mirror of gemma4.rs validate_gguf)
# ---------------------------------------------------------------------------

def f32_bits(value):
    return struct.pack("<f", value)


def validate_release_gguf(path, shape, quantization):
    """Checks model.gguf against the layout that the Rust loader accepts."""
    spec = QUANTIZATIONS[quantization]
    file_size = os.path.getsize(path)
    with open(path, "rb") as handle:
        header = read_gguf_header(handle)
    metadata = header["metadata"]

    def typed(key, value_type):
        entry = metadata.get(key)
        return entry[1] if entry is not None and entry[0] == value_type else None

    require(typed("general.architecture", STRING) == GEMMA_MODEL_TYPE,
            "GGUF architecture must be gemma4")
    require(typed("general.file_type", UINT32) == spec["file_type"],
            "GGUF file type differs from the release quantization")
    require(not any(key.startswith("gemma4.rope.scaling.") for key in metadata),
            "GGUF gemma4.rope.scaling.* is unsupported")
    for suffix, expected in (
            ("block_count", shape["layers"]), ("context_length", shape["context"]),
            ("embedding_length", shape["hidden"]), ("attention.head_count", shape["heads"]),
            ("attention.head_count_kv", shape["kv_heads"]),
            ("attention.key_length", shape["global_head_dim"]),
            ("attention.value_length", shape["global_head_dim"]),
            ("attention.key_length_swa", shape["head_dim"]),
            ("attention.value_length_swa", shape["head_dim"]),
            ("rope.dimension_count", shape["global_head_dim"]),
            ("rope.dimension_count_swa", shape["head_dim"]),
            ("attention.sliding_window", shape["sliding_window"]),
            ("attention.shared_kv_layers", shape["kv_shared"]),
            ("embedding_length_per_layer_input", shape["ple_dim"])):
        require(typed(f"gemma4.{suffix}", UINT32) == expected,
                f"GGUF gemma4.{suffix} differs from config.json")
    widths = [intermediate_at(shape, layer) for layer in range(shape["layers"])]
    entry = metadata.get("gemma4.feed_forward_length")
    if entry is not None and entry[0] == UINT32:
        require(all(width == entry[1] for width in widths),
                "GGUF gemma4.feed_forward_length differs from config.json")
    else:
        array = typed("gemma4.feed_forward_length", ARRAY)
        require(array is not None and array[0] in (UINT32, INT32) and array[1] == widths,
                "GGUF gemma4.feed_forward_length differs from config.json")
    pattern = typed("gemma4.attention.sliding_window_pattern", ARRAY)
    require(pattern is not None and pattern[0] == BOOL and pattern[1] == shape["sliding"],
            "GGUF gemma4.attention.sliding_window_pattern differs from config.json")
    for suffix, expected in (("rope.freq_base", shape["rope_theta"]),
                             ("rope.freq_base_swa", shape["rope_local_theta"]),
                             ("attention.layer_norm_rms_epsilon", shape["rms_norm_eps"]),
                             ("final_logit_softcapping", shape["softcap"])):
        value = typed(f"gemma4.{suffix}", FLOAT32)
        require(value is not None and f32_bits(value) == f32_bits(expected),
                f"GGUF gemma4.{suffix} differs from config.json")
    require(typed("tokenizer.ggml.model", STRING) == GEMMA_MODEL_TYPE,
            "GGUF tokenizer metadata is missing or differs from config.json")
    tokens = typed("tokenizer.ggml.tokens", ARRAY)
    require(tokens is not None and tokens[0] == STRING and len(tokens[1]) == shape["vocab"],
            "GGUF tokenizer metadata is missing or differs from config.json")
    expected = expected_tensors(shape)
    tensors = header["tensors"]
    names = {item["name"] for item in tensors}
    require(len(tensors) == len(expected) and names == set(expected),
            "GGUF tensor names differ from the Gemma4 layout")
    primary_seen, spans = False, []
    start = header["data_offset"]
    for item in tensors:
        name, dims = item["name"], item["dims"]
        require(dims == expected[name], f"GGUF tensor {name} shape differs from config.json")
        ggml_type = item["type"]
        if len(dims) == 1 or name in UNQUANTIZED_MATRICES:
            valid = ggml_type == GGML_F32
        else:
            short_row = dims[1] % K_QUANT_BLOCK != 0
            valid = len(dims) == 2 and ggml_type in (spec["fallback"] if short_row else spec["matrix"])
        require(valid, f"GGUF tensor {name} dtype differs from {spec['format']}")
        primary_seen |= ggml_type == spec["primary"]
        require(item["offset"] % header["alignment"] == 0, f"GGUF tensor {name} is misaligned")
        begin = start + item["offset"]
        end = begin + ggml_tensor_bytes(dims, ggml_type)
        require(end <= file_size, f"GGUF tensor {name} bytes lie outside the file")
        spans.append((begin, end, name))
    require(primary_seen, "GGUF lacks its primary quantized tensor type")
    spans.sort()
    for (_, end, first), (begin, _, second) in zip(spans, spans[1:]):
        require(begin >= end, f"GGUF tensors {first} and {second} overlap")


# ---------------------------------------------------------------------------
# Base weights and the LoRA merge
# ---------------------------------------------------------------------------

def read_bytes(path, limit, label):
    require(os.path.isfile(path), f"missing {label}: {os.path.basename(path)}")
    require(os.path.getsize(path) <= limit, f"{label} is too large")
    with open(path, "rb") as handle:
        return handle.read()


def read_json_file(path, limit, label):
    raw = read_bytes(path, limit, label)
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BuildError(f"invalid {label} JSON") from error
    return value, raw


def check_license(base_dir):
    """Fails closed unless the README front matter declares Apache-2.0."""
    readme = os.path.join(base_dir, "README.md")
    require(os.path.isfile(readme), "base model README.md is missing")
    with open(readme, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    require(lines and lines[0].strip() == "---", "base README.md has no front matter")
    try:
        end = lines.index("---", 1)
    except ValueError as error:
        raise BuildError("base README.md front matter is not closed") from error
    declared = [line.split(":", 1)[1].strip().strip("\"'").lower()
                for line in lines[1:end] if line.split(":", 1)[0].strip() == "license"]
    require(declared == ["apache-2.0"], "base model must declare license: apache-2.0")


class SafetensorsFile:
    """Reads tensors from one safetensors file by range, without loading the file."""

    DTYPES = {"F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": (None, 2)}

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as handle:
            size_raw = handle.read(8)
            require(len(size_raw) == 8, "truncated safetensors header")
            (header_size,) = struct.unpack("<Q", size_raw)
            require(0 < header_size <= 1 << 26, "safetensors header is out of bounds")
            header = json.loads(handle.read(header_size).decode("utf-8"))
        self.data_start = 8 + header_size
        self.entries = {name: value for name, value in header.items() if name != "__metadata__"}

    def names(self):
        return set(self.entries)

    def read(self, name):
        import numpy as np

        entry = self.entries[name]
        dtype = entry["dtype"]
        require(dtype in self.DTYPES, f"unsupported safetensors dtype {dtype} for {name}")
        begin, end = entry["data_offsets"]
        with open(self.path, "rb") as handle:
            handle.seek(self.data_start + begin)
            raw = handle.read(end - begin)
        require(len(raw) == end - begin, f"truncated tensor {name}")
        shape = tuple(entry["shape"])
        if dtype == "BF16":
            bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            values = bits.view(np.float32)
        elif dtype == "F16":
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            values = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        return values.reshape(shape)


class BaseWeights:
    """Maps each text tensor name to the shard that holds it."""

    def __init__(self, base_dir):
        index_path = os.path.join(base_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            index, _ = read_json_file(index_path, MAX_CONFIG_BYTES, "safetensors index")
            weight_map = index.get("weight_map")
            require(isinstance(weight_map, dict) and weight_map, "invalid safetensors index")
            self.location = {name: os.path.join(base_dir, shard) for name, shard in weight_map.items()}
        else:
            single = os.path.join(base_dir, "model.safetensors")
            require(os.path.isfile(single), "base model has no safetensors weights")
            self.location = None
            self.single = single
        self.files = {}

    def path_for(self, name):
        if self.location is None:
            return self.single
        require(name in self.location, f"base tensor is missing: {name}")
        return self.location[name]

    def file(self, path):
        if path not in self.files:
            self.files[path] = SafetensorsFile(path)
        return self.files[path]

    def tensor(self, name):
        handle = self.file(self.path_for(name))
        require(name in handle.names(), f"base tensor is missing: {name}")
        return handle.read(name)


def load_adapter(adapter_dir):
    """Returns (scaling, {module name: (A, B)}) after checking the adapter files."""
    config, _ = read_json_file(os.path.join(adapter_dir, "adapter_config.json"), MAX_CONFIG_BYTES,
                               "adapter_config.json")
    require(config.get("format") == ADAPTER_FORMAT, "adapter format is not keel-lora-v1")
    rank, alpha = config.get("rank"), config.get("alpha")
    require(type(rank) is int and rank >= 1, "adapter rank is invalid")
    require(positive_real(alpha), "adapter alpha is invalid")
    import numpy as np

    path = os.path.join(adapter_dir, "adapter.safetensors")
    adapter = SafetensorsFile(path)
    modules = {}
    for name in adapter.names():
        if name.endswith(".lora_A"):
            module = name[: -len(".lora_A")]
            require(module + ".lora_B" in adapter.names(), f"adapter lacks lora_B for {module}")
            a = adapter.read(name)
            b = adapter.read(module + ".lora_B")
            require(a.ndim == 2 and b.ndim == 2 and a.shape[0] == rank and b.shape[1] == rank,
                    f"adapter shape differs from rank for {module}")
            modules[module] = (a.astype(np.float32), b.astype(np.float32))
    require(modules, "adapter holds no LoRA modules")
    return float(alpha) / rank, modules


def build_plan(shape):
    """Ordered (GGUF name, row-major dims, source) for the F32 GGUF."""
    plan = []
    for hf_name, (target, dims) in checkpoint_tensors(shape).items():
        plan.append((target, dims, hf_name))
    plan.append((ROPE_FREQS, [shape["global_head_dim"] // 2], None))
    return plan


def tensor_data(weights, scaling, modules, hf_name, dims):
    """The F32 bytes of one tensor, with its LoRA delta applied when it has one."""
    import numpy as np

    values = weights.tensor(hf_name)
    require(list(values.shape) == dims, f"base tensor shape differs from config.json: {hf_name}")
    module = hf_name[: -len(".weight")] if hf_name.endswith(".weight") else None
    if module in modules:
        a, b = modules[module]
        require(values.ndim == 2 and b.shape[0] == values.shape[0] and a.shape[1] == values.shape[1],
                f"adapter shape differs from the base weight: {module}")
        values = values + np.float32(scaling) * (b @ a)
    return np.ascontiguousarray(values, dtype="<f4").tobytes()


def check_adapter_targets(modules, shape):
    """Every adapter module must be a text projection of this model."""
    known = {name[: -len(".weight")] for name in checkpoint_tensors(shape) if name.endswith(".weight")}
    for module in modules:
        require(module in known, f"adapter module is not a text projection: {module}")


def write_f32_gguf(path, metadata, plan, weights, scaling, modules, shape):
    tensors = [(name, dims, GGML_F32) for name, dims, _ in plan]
    header, layout = gguf_header(metadata, tensors)
    with open(path, "wb") as handle:
        handle.write(header)
        for (name, dims, source), (layout_name, _, size) in zip(plan, layout):
            if source is None:
                freqs = rope_freqs(shape)
                data = struct.pack(f"<{len(freqs)}f", *freqs)
            else:
                data = tensor_data(weights, scaling, modules, source, dims)
            require(len(data) == size and layout_name == name, f"tensor size differs: {name}")
            handle.write(data)
            handle.write(b"\0" * (-len(data) % ALIGNMENT))


def quantize(quantizer, f32_path, out_path, quantization, shape):
    """Runs llama-quantize with the arguments of this release."""
    command = [quantizer, *quantizer_arguments(shape, quantization), f32_path, out_path, quantization]
    result = subprocess.run(command, stdin=subprocess.DEVNULL, check=False)
    require(result.returncode == 0, f"quantizer failed with exit status {result.returncode}")


def resolve_quantizer(quantizer):
    path = shutil.which(quantizer)
    require(path is not None, f"quantizer not found: {quantizer}")
    return path


def repo_versions(repo_root):
    """The keel-grammar and sqlparser versions that the Rust build compiles against."""
    manifest_path = os.path.join(repo_root, "crates", "keel-grammar", "Cargo.toml")
    root_path = os.path.join(repo_root, "Cargo.toml")
    require(os.path.isfile(manifest_path) and os.path.isfile(root_path),
            "repository manifests are missing; pass --keel-grammar-version and --sqlparser-version")
    with open(manifest_path, "rb") as handle:
        crate = tomllib.load(handle)
    with open(root_path, "rb") as handle:
        root = tomllib.load(handle)
    version = crate.get("package", {}).get("version")
    if isinstance(version, dict):
        version = root.get("workspace", {}).get("package", {}).get("version")
    require(isinstance(version, str) and version, "keel-grammar version is missing")
    grammar_source = os.path.join(repo_root, "crates", "keel-grammar", "src", "lib.rs")
    with open(grammar_source, encoding="utf-8") as handle:
        source = handle.read()
    require("pub const KEEL_GRAMMAR_VERSION: &str = env!(\"CARGO_PKG_VERSION\");" in source,
            "KEEL_GRAMMAR_VERSION is not the crate version")
    match = re.search(r'pub const SQLPARSER_VERSION: &str = "([^"]+)";', source)
    require(match is not None, "SQLPARSER_VERSION is missing from keel-grammar")
    return version, match.group(1)


def oscal_repo_versions(repo_root):
    """The keel-oscal crate version and pinned CATALOG_SHA256."""
    manifest_path = os.path.join(repo_root, "crates", "keel-oscal", "Cargo.toml")
    require(os.path.isfile(manifest_path), "crates/keel-oscal/Cargo.toml is missing")
    with open(manifest_path, "rb") as handle:
        crate = tomllib.load(handle)
    version = crate.get("package", {}).get("version")
    require(isinstance(version, str) and version, "keel-oscal version is missing")
    catalog_source = os.path.join(repo_root, "crates", "keel-oscal", "src", "catalog_data.rs")
    with open(catalog_source, encoding="utf-8") as handle:
        source = handle.read()
    match = re.search(r'pub const CATALOG_SHA256: &str = "([0-9a-f]{64})";', source)
    require(match is not None, "CATALOG_SHA256 is missing from keel-oscal")
    return version, match.group(1)


def fhir_repo_versions(repo_root):
    """The keel-fhir crate version and pinned TERMINOLOGY_SHA256."""
    manifest_path = os.path.join(repo_root, "crates", "keel-fhir", "Cargo.toml")
    require(os.path.isfile(manifest_path), "crates/keel-fhir/Cargo.toml is missing")
    with open(manifest_path, "rb") as handle:
        crate = tomllib.load(handle)
    version = crate.get("package", {}).get("version")
    require(isinstance(version, str) and version, "keel-fhir version is missing")
    term_source = os.path.join(repo_root, "crates", "keel-fhir", "src", "terminology_data.rs")
    with open(term_source, encoding="utf-8") as handle:
        source = handle.read()
    match = re.search(r'pub const TERMINOLOGY_SHA256:\s*&str\s*=\s*"([0-9a-f]{64})";', source)
    require(match is not None, "TERMINOLOGY_SHA256 is missing from keel-fhir")
    return version, match.group(1)


def foia_repo_versions(repo_root):
    """The keel-foia crate version, pinned CATALOG_SHA256, and pinned PACKAGE_SCHEMA_SHA256.

    Each pinned digest must equal the SHA-256 of the raw checked-in file bytes.
    """
    manifest_path = os.path.join(repo_root, "crates", "keel-foia", "Cargo.toml")
    require(os.path.isfile(manifest_path), "crates/keel-foia/Cargo.toml is missing")
    with open(manifest_path, "rb") as handle:
        crate = tomllib.load(handle)
    version = crate.get("package", {}).get("version")
    require(isinstance(version, str) and version, "keel-foia version is missing")
    with open(os.path.join(repo_root, "crates", "keel-foia", "src", "lib.rs"), encoding="utf-8") as handle:
        lib_source = handle.read()
    match = re.search(r'pub const KEEL_FOIA_VERSION:\s*&str\s*=\s*"([^"]+)";', lib_source)
    require(match is not None and match.group(1) == version,
            "KEEL_FOIA_VERSION does not match crates/keel-foia/Cargo.toml")
    catalog_source = os.path.join(repo_root, "crates", "keel-foia", "src", "catalog_data.rs")
    with open(catalog_source, encoding="utf-8") as handle:
        source = handle.read()
    pinned = {}
    for name, rel_path in (
        ("CATALOG_SHA256", ("packs", "gov-foia-cui-v1", "catalog-v1.json")),
        ("PACKAGE_SCHEMA_SHA256", ("schemas", "keel-foia-triage-package-v1.schema.json")),
    ):
        match = re.search(rf'pub const {name}:\s*&str\s*=\s*"([0-9a-f]{{64}})";', source)
        require(match is not None, f"{name} is missing from keel-foia")
        actual = sha256_file(os.path.join(repo_root, *rel_path))
        require(actual == match.group(1), f"{name} does not match raw {'/'.join(rel_path)} bytes")
        pinned[name] = match.group(1)
    return version, pinned["CATALOG_SHA256"], pinned["PACKAGE_SCHEMA_SHA256"]


def verify_foia_golden_token_budget(repo_root, base_model_dir, pack, train_max_seq_len):
    """Assert every FOIA golden positive (including 4-row vectors) fits max_input/max_output tokens."""
    max_in = int(pack["max_input_tokens"])
    max_out = int(pack["max_output_tokens"])
    require(
        max_in + max_out <= train_max_seq_len,
        f"train_max_seq_len ({train_max_seq_len}) < max_input_tokens + max_output_tokens ({max_in + max_out})",
    )
    vectors_path = os.path.join(repo_root, "schemas", "foia-golden-vectors-v1.json")
    require(os.path.isfile(vectors_path), "schemas/foia-golden-vectors-v1.json is missing")
    with open(vectors_path, encoding="utf-8") as handle:
        vectors = json.load(handle)
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return
    sys.path.insert(0, os.path.join(repo_root, "tools"))
    from build_foia_pool import extraction_to_model_target as foia_model_target
    tok = Tokenizer.from_file(os.path.join(base_model_dir, "tokenizer.json"))
    for vec in vectors.get("positive_vectors", []):
        ext = json.loads(vec["expected_extraction_json"])
        target = foia_model_target(vec["doc_type"], vec["document_text"], ext)
        payload = json.dumps(
            {
                "doc_type": vec["doc_type"],
                "document_text": vec["document_text"],
                "prompt_format": pack["prompt_format"],
            },
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=False,
        )
        prompt_text = f"<|turn>system\n{pack['system_prompt']}<turn|>\n<|turn>user\n{payload}<turn|>\n<|turn>model\n"
        target_text = json.dumps(target, separators=(",", ":"), ensure_ascii=False)
        n_in = len(tok.encode(prompt_text, add_special_tokens=True).ids)
        n_out = len(tok.encode(target_text, add_special_tokens=False).ids)
        require(n_in <= max_in, f"golden vector {vec['case_id']} input tokens {n_in} > {max_in}")
        require(n_out <= max_out, f"golden vector {vec['case_id']} output tokens {n_out} > {max_out}")


def verify_fhir_golden_token_budget(repo_root, base_model_dir, pack, train_max_seq_len):
    """Assert largest 4-row FHIR golden vectors fit strictly inside max_input_tokens and max_output_tokens."""
    max_in = int(pack["max_input_tokens"])
    max_out = int(pack["max_output_tokens"])
    require(
        max_in + max_out <= train_max_seq_len,
        f"train_max_seq_len ({train_max_seq_len}) < max_input_tokens + max_output_tokens ({max_in + max_out})",
    )
    vectors_path = os.path.join(repo_root, "schemas", "fhir-golden-vectors-v1.json")
    require(os.path.isfile(vectors_path), "schemas/fhir-golden-vectors-v1.json is missing")
    with open(vectors_path, encoding="utf-8") as handle:
        vectors = json.load(handle)
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return
    sys.path.insert(0, os.path.join(repo_root, "tools"))
    from build_fhir_pool import extraction_to_model_target
    tok = Tokenizer.from_file(os.path.join(base_model_dir, "tokenizer.json"))
    for vec in vectors.get("positive_vectors", []):
        ext = json.loads(vec["expected_extraction_json"])
        target = extraction_to_model_target(vec["document_text"], ext)
        payload = json.dumps(
            {
                "doc_type": vec["doc_type"],
                "document_text": vec["document_text"],
                "prompt_format": pack["prompt_format"],
            },
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=False,
        )
        prompt_text = f"<|turn>system\n{pack['system_prompt']}<turn|>\n<|turn>user\n{payload}<turn|>\n<|turn>model\n"
        target_text = json.dumps(target, separators=(",", ":"), ensure_ascii=False)
        n_in = len(tok.encode(prompt_text, add_special_tokens=True).ids)
        n_out = len(tok.encode(target_text, add_special_tokens=False).ids)
        require(n_in <= max_in, f"golden vector {vec['case_id']} input tokens {n_in} > {max_in}")
        require(n_out <= max_out, f"golden vector {vec['case_id']} output tokens {n_out} > {max_out}")


def write_release(quant, quant_dir, base_model, base_revision, pack_bytes, config_bytes,
                  tokenizer_bytes, versions, pack_id, train_max_seq_len=None):
    weights_path = os.path.join(quant_dir, WEIGHTS_FILE)
    if pack_id == FINANCE_PACK_ID:
        release = {
            "schema_version": RELEASE_FORMAT_VERSION,
            "pack_id": pack_id,
            "pack_kind": "finance_extract",
            "keel_finance_version": versions[0],
            "base_model": base_model,
            "base_model_revision": base_revision,
            "license": LICENSE,
            "quantization": quant,
            "weights_file": WEIGHTS_FILE,
            "weights_sha256": sha256_file(weights_path),
            "weights_bytes": os.path.getsize(weights_path),
            "pack_file": "pack.json",
            "pack_sha256": sha256_bytes(pack_bytes),
            "config_file": "config.json",
            "config_sha256": sha256_bytes(config_bytes),
            "tokenizer_file": "tokenizer.json",
            "tokenizer_sha256": sha256_bytes(tokenizer_bytes),
        }
    elif pack_id == GOV_OSCAL_PACK_ID:
        release = {
            "schema_version": RELEASE_FORMAT_VERSION,
            "pack_id": pack_id,
            "pack_kind": "gov_oscal",
            "keel_oscal_version": versions[0],
            "oscal_version": "1.1.2",
            "catalog_sha256": versions[1],
            "base_model": base_model,
            "base_model_revision": base_revision,
            "license": LICENSE,
            "quantization": quant,
            "weights_file": WEIGHTS_FILE,
            "weights_sha256": sha256_file(weights_path),
            "weights_bytes": os.path.getsize(weights_path),
            "pack_file": "pack.json",
            "pack_sha256": sha256_bytes(pack_bytes),
            "config_file": "config.json",
            "config_sha256": sha256_bytes(config_bytes),
            "tokenizer_file": "tokenizer.json",
            "tokenizer_sha256": sha256_bytes(tokenizer_bytes),
        }
    elif pack_id == HEALTHCARE_FHIR_PACK_ID:
        require(isinstance(train_max_seq_len, int) and train_max_seq_len >= 2560,
                "train_max_seq_len must be >= 2560 for healthcare-fhir-v1")
        release = {
            "schema_version": RELEASE_FORMAT_VERSION,
            "pack_id": pack_id,
            "pack_kind": "healthcare_fhir",
            "keel_fhir_version": versions[0],
            "fhir_version": "4.0.1",
            "terminology_sha256": versions[1],
            "train_max_seq_len": train_max_seq_len,
            "base_model": base_model,
            "base_model_revision": base_revision,
            "license": LICENSE,
            "quantization": quant,
            "weights_file": WEIGHTS_FILE,
            "weights_sha256": sha256_file(weights_path),
            "weights_bytes": os.path.getsize(weights_path),
            "pack_file": "pack.json",
            "pack_sha256": sha256_bytes(pack_bytes),
            "config_file": "config.json",
            "config_sha256": sha256_bytes(config_bytes),
            "tokenizer_file": "tokenizer.json",
            "tokenizer_sha256": sha256_bytes(tokenizer_bytes),
        }
    elif pack_id == GOV_FOIA_CUI_PACK_ID:
        require(isinstance(train_max_seq_len, int) and not isinstance(train_max_seq_len, bool)
                and train_max_seq_len >= 2560,
                "train_max_seq_len must be >= 2560 for gov-foia-cui-v1")
        release = {
            "schema_version": RELEASE_FORMAT_VERSION,
            "pack_id": pack_id,
            "pack_kind": "gov_foia_cui",
            "keel_foia_version": versions[0],
            "foia_cui_spec_version": FOIA_CUI_SPEC_VERSION,
            "catalog_sha256": versions[1],
            "package_schema_sha256": versions[2],
            "train_max_seq_len": train_max_seq_len,
            "base_model": base_model,
            "base_model_revision": base_revision,
            "license": LICENSE,
            "quantization": quant,
            "weights_file": WEIGHTS_FILE,
            "weights_sha256": sha256_file(weights_path),
            "weights_bytes": os.path.getsize(weights_path),
            "pack_file": "pack.json",
            "pack_sha256": sha256_bytes(pack_bytes),
            "config_file": "config.json",
            "config_sha256": sha256_bytes(config_bytes),
            "tokenizer_file": "tokenizer.json",
            "tokenizer_sha256": sha256_bytes(tokenizer_bytes),
        }
    else:
        release = {
            "schema_version": RELEASE_FORMAT_VERSION,
            "pack_id": pack_id,
            "quantization": quant,
            "base_model": base_model,
            "base_model_revision": base_revision,
            "license": LICENSE,
            "keel_grammar_version": versions[0],
            "sqlparser_version": versions[1],
            "weights_file": WEIGHTS_FILE,
            "weights_sha256": sha256_file(weights_path),
            "pack_file": "pack.json",
            "pack_sha256": sha256_bytes(pack_bytes),
            "config_file": "config.json",
            "config_sha256": sha256_bytes(config_bytes),
            "tokenizer_file": "tokenizer.json",
            "tokenizer_sha256": sha256_bytes(tokenizer_bytes),
        }
    with open(os.path.join(quant_dir, "release.json"), "xb") as handle:
        handle.write(canonical_json(release))
    return release


def build(args):
    repo_root = args.repo_root
    check_license(args.base_model_dir)
    config, config_bytes = read_json_file(os.path.join(args.base_model_dir, "config.json"),
                                          MAX_CONFIG_BYTES, "config.json")
    shape = text_shape(config)
    tokenizer, _ = read_json_file(os.path.join(args.base_model_dir, "tokenizer.json"),
                                  MAX_TOKENIZER_BYTES, "tokenizer.json")
    tokenizer_config, _ = read_json_file(os.path.join(args.base_model_dir, "tokenizer_config.json"),
                                         MAX_CONFIG_BYTES, "tokenizer_config.json")
    tokenizer_bytes = read_bytes(os.path.join(args.base_model_dir, "tokenizer.json"),
                                 MAX_TOKENIZER_BYTES, "tokenizer.json")
    pack, pack_bytes = read_json_file(args.pack, MAX_PACK_BYTES, "pack.json")
    pack_id = pack.get("pack_id")
    require(pack_id in SUPPORTED_PACK_IDS and pack.get("schema_version") == 1,
            "pack.json is not a supported keel pack")
    train_max_seq_len = args.train_max_seq_len
    if pack_id == GOV_OSCAL_PACK_ID:
        versions = oscal_repo_versions(repo_root)
    elif pack_id == HEALTHCARE_FHIR_PACK_ID:
        versions = fhir_repo_versions(repo_root)
        adapter_cfg, _ = read_json_file(
            os.path.join(args.adapter_dir, "adapter_config.json"),
            MAX_CONFIG_BYTES,
            "adapter_config.json",
        )
        if train_max_seq_len is None:
            train_max_seq_len = adapter_cfg.get("train_max_seq_len")
        require(isinstance(train_max_seq_len, int), "train_max_seq_len is required for healthcare-fhir-v1")
        verify_fhir_golden_token_budget(repo_root, args.base_model_dir, pack, train_max_seq_len)
    elif pack_id == GOV_FOIA_CUI_PACK_ID:
        require(pack.get("pack_kind") == "gov_foia_cui"
                and pack.get("foia_cui_spec_version") == FOIA_CUI_SPEC_VERSION,
                "pack.json is not a gov-foia-cui-v1 pack")
        versions = foia_repo_versions(repo_root)
        adapter_cfg, _ = read_json_file(
            os.path.join(args.adapter_dir, "adapter_config.json"),
            MAX_CONFIG_BYTES,
            "adapter_config.json",
        )
        require(adapter_cfg.get("pack_id") == GOV_FOIA_CUI_PACK_ID,
                "adapter_config.json was not trained for gov-foia-cui-v1")
        if train_max_seq_len is None:
            train_max_seq_len = adapter_cfg.get("train_max_seq_len")
        require(isinstance(train_max_seq_len, int), "train_max_seq_len is required for gov-foia-cui-v1")
        verify_foia_golden_token_budget(repo_root, args.base_model_dir, pack, train_max_seq_len)
    elif args.keel_grammar_version and args.sqlparser_version:
        versions = (args.keel_grammar_version, args.sqlparser_version)
    else:
        versions = repo_versions(repo_root)
        versions = (args.keel_grammar_version or versions[0], args.sqlparser_version or versions[1])

    out_dir = args.out_dir
    require(not os.path.lexists(out_dir) or os.path.isdir(out_dir), "out-dir must be a directory")
    os.makedirs(out_dir, exist_ok=True)
    quant_dirs = {}
    for quant in args.quant:
        directory = os.path.join(out_dir, quant.lower())
        require(not os.path.lexists(directory), f"release directory exists: {directory}")
        quant_dirs[quant] = directory
    quantizer = resolve_quantizer(args.llama_quantize)
    scaling, modules = load_adapter(args.adapter_dir)
    check_adapter_targets(modules, shape)
    weights = BaseWeights(args.base_model_dir)
    metadata = model_metadata(shape, f"{args.base_model}-keel-{os.path.basename(args.adapter_dir)}") + \
        tokenizer_metadata(tokenizer, tokenizer_config, config)
    f32_path = os.path.join(out_dir, F32_FILE)
    require(not os.path.lexists(f32_path), f"{F32_FILE} must not exist")
    created = []
    try:
        plan = build_plan(shape)
        write_f32_gguf(f32_path, metadata, plan, weights, scaling, modules, shape)
        created.append(f32_path)
        releases = {}
        for quant in args.quant:
            directory = quant_dirs[quant]
            os.makedirs(directory)
            created.append(directory)
            weights_out = os.path.join(directory, WEIGHTS_FILE)
            quantize(quantizer, f32_path, weights_out, quant, shape)
            validate_release_gguf(weights_out, shape, quant)
            with open(os.path.join(directory, "pack.json"), "xb") as handle:
                handle.write(pack_bytes)
            with open(os.path.join(directory, "config.json"), "xb") as handle:
                handle.write(config_bytes)
            with open(os.path.join(directory, "tokenizer.json"), "xb") as handle:
                handle.write(tokenizer_bytes)
            releases[quant] = write_release(quant, directory, args.base_model,
                                            args.base_model_revision, pack_bytes, config_bytes,
                                            tokenizer_bytes, versions, pack_id,
                                            train_max_seq_len=train_max_seq_len)
    except BaseException:
        for path in reversed(created):
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.lexists(path):
                os.unlink(path)
        raise
    finally:
        if os.path.lexists(f32_path):
            os.unlink(f32_path)
    return releases


def parse_args(argv):
    tools = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-model-dir", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--quant", action="append", choices=sorted(QUANTIZATIONS), required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-model-revision", required=True)
    parser.add_argument("--llama-quantize", default="llama-quantize")
    parser.add_argument("--keel-grammar-version")
    parser.add_argument("--sqlparser-version")
    parser.add_argument("--train-max-seq-len", type=int, default=None)
    args = parser.parse_args(argv)
    args.repo_root = os.path.dirname(tools)
    args.quant = list(dict.fromkeys(args.quant))
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        releases = build(args)
    except (BuildError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"build_release: error: {error}", file=sys.stderr)
        return 1
    for quant, release in releases.items():
        print(json.dumps({"quantization": quant, "weights_sha256": release["weights_sha256"]},
                         sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
