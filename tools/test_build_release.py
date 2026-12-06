"""Tests for tools/build_release.py. Run with: python3 -m unittest tools/test_build_release.py -v

The merge tests need numpy and skip when it is missing.
"""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_release as br  # noqa: E402

try:
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


def gemma_config(layers=2, shared=0):
    types = ["sliding_attention" if index % 2 == 0 else "full_attention" for index in range(layers)]
    text = {
        "model_type": "gemma4_text",
        "num_hidden_layers": layers,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "global_head_dim": 8,
        "hidden_size_per_layer_input": 4,
        "vocab_size": 32,
        "vocab_size_per_layer_input": 32,
        "max_position_embeddings": 128,
        "sliding_window": 16,
        "num_kv_shared_layers": shared,
        "layer_types": types,
        "rope_parameters": {
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
                               "partial_rotary_factor": 0.25},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "hidden_activation": "gelu_pytorch_tanh",
        "tie_word_embeddings": True,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
    }
    return {"model_type": "gemma4", "text_config": text}


def tiny_tokenizer():
    vocab = {"<bos>": 0, "<eos>": 1, "<unk>": 2, "a": 3, "b": 4, "<0x41>": 5}
    while len(vocab) < 32:
        vocab[f"t{len(vocab)}"] = len(vocab)
    tokenizer = {
        "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab, "merges": ["a b"]},
        "decoder": {"type": "Sequence"},
        "added_tokens": [{"id": 0, "content": "<bos>", "special": True}],
    }
    tokenizer_config = {"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>"}
    return tokenizer, tokenizer_config


class HeaderRoundTrip(unittest.TestCase):
    def test_written_header_parses_back_with_offsets(self):
        metadata = [
            ("general.architecture", br.STRING, "gemma4"),
            ("gemma4.block_count", br.UINT32, 2),
            ("gemma4.rope.freq_base", br.FLOAT32, 10000.0),
            ("gemma4.attention.sliding_window_pattern", br.ARRAY, (br.BOOL, [True, False])),
            ("tokenizer.ggml.tokens", br.ARRAY, (br.STRING, ["<bos>", "a"])),
        ]
        tensors = [("token_embd.weight", [2, 4], br.GGML_F32), ("output_norm.weight", [4], br.GGML_F32)]
        header, layout = br.gguf_header(metadata, tensors)
        data = b"".join(b"\0" * size + b"\0" * (-size % br.ALIGNMENT) for _, _, size in layout)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.gguf")
            with open(path, "wb") as handle:
                handle.write(header + data)
            with open(path, "rb") as handle:
                parsed = br.read_gguf_header(handle)
        self.assertEqual(parsed["metadata"]["gemma4.block_count"], (br.UINT32, 2))
        self.assertEqual(parsed["metadata"]["gemma4.attention.sliding_window_pattern"],
                         (br.ARRAY, (br.BOOL, [True, False])))
        names = [item["name"] for item in parsed["tensors"]]
        self.assertEqual(names, ["token_embd.weight", "output_norm.weight"])
        self.assertEqual(parsed["tensors"][0]["dims"], [2, 4])
        self.assertEqual(parsed["tensors"][1]["offset"], 32)
        self.assertEqual(parsed["data_offset"] % br.ALIGNMENT, 0)

    def test_duplicate_metadata_key_is_rejected(self):
        with self.assertRaises(br.BuildError):
            br.gguf_header([("k", br.UINT32, 1), ("k", br.UINT32, 2)], [])

    def test_non_gguf_bytes_are_rejected(self):
        with self.assertRaises(br.BuildError):
            br.read_gguf_header(io.BytesIO(b"NOPE" + b"\0" * 32))

    def test_integer_out_of_range_is_rejected(self):
        with self.assertRaises(br.BuildError):
            br.gguf_header([("k", br.UINT32, -1)], [])

    def test_partial_quant_block_is_rejected(self):
        with self.assertRaises(br.BuildError):
            br.gguf_header([], [("w", [3, 5], br.GGML_Q8_0)])


class ShapeAndLayout(unittest.TestCase):
    def test_valid_config_yields_the_text_shape(self):
        shape = br.text_shape(gemma_config())
        self.assertEqual(shape["layers"], 2)
        self.assertEqual(shape["sliding"], [True, False])
        self.assertEqual(br.rotated_pairs(shape), 1)

    def test_wrong_model_type_is_rejected(self):
        config = gemma_config()
        config["model_type"] = "gemma3"
        with self.assertRaises(br.BuildError):
            br.text_shape(config)

    def test_non_tied_embeddings_are_rejected(self):
        config = gemma_config()
        config["text_config"]["tie_word_embeddings"] = False
        with self.assertRaises(br.BuildError):
            br.text_shape(config)

    def test_kv_shared_layers_drop_their_kv_tensors(self):
        shape = br.text_shape(gemma_config(layers=4, shared=2))
        tensors = br.expected_tensors(shape)
        self.assertNotIn("blk.3.attn_k.weight", tensors)
        self.assertIn("blk.1.attn_k.weight", tensors)
        self.assertIn("blk.3.attn_q.weight", tensors)

    def test_expected_tensors_cover_globals_layers_and_rope(self):
        shape = br.text_shape(gemma_config())
        tensors = br.expected_tensors(shape)
        for name in ("token_embd.weight", "per_layer_token_embd.weight", "per_layer_model_proj.weight",
                     "per_layer_proj_norm.weight", "output_norm.weight", "blk.0.attn_q.weight",
                     "blk.1.layer_output_scale.weight", "rope_freqs.weight"):
            self.assertIn(name, tensors)
        self.assertEqual(tensors["token_embd.weight"], [32, 8])
        self.assertEqual(tensors["rope_freqs.weight"], [4])

    def test_rope_freqs_mark_unrotated_pairs(self):
        shape = br.text_shape(gemma_config())
        freqs = br.rope_freqs(shape)
        self.assertEqual(freqs[0], 1.0)
        self.assertEqual(freqs[1], br.UNROTATED_FREQ_FACTOR)

    def test_embedding_rows_gate_the_k_quant_fallback(self):
        shape = br.text_shape(gemma_config())
        self.assertEqual(br.quantizer_arguments(shape, "Q8_0"), [])
        self.assertEqual(br.quantizer_arguments(shape, "Q4_K_M"),
                         ["--token-embedding-type", "Q8_0"])


class BuildPlumbing(unittest.TestCase):
    def test_license_check_accepts_apache_front_matter(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as handle:
                handle.write("---\nlicense: apache-2.0\n---\n# model\n")
            br.check_license(tmp)

    def test_license_check_fails_closed_for_other_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as handle:
                handle.write("---\nlicense: gemma\n---\n")
            with self.assertRaises(br.BuildError):
                br.check_license(tmp)

    def test_license_check_fails_closed_without_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(br.BuildError):
                br.check_license(tmp)

    def test_release_manifest_matches_the_schema_keys(self):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                               "schemas", "keel-release-v1.schema.json"), encoding="utf-8") as handle:
            schema = json.load(handle)
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, br.WEIGHTS_FILE)
            with open(weights, "wb") as handle:
                handle.write(b"weights")
            release = br.write_release("Q8_0", tmp, "google/gemma-4-E4B-it",
                                       "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
                                       b"{}", b"{}", b"{}", ("0.1.0", "0.64.0"), "sql-warehouse-v1")
            with open(os.path.join(tmp, "release.json"), encoding="utf-8") as handle:
                written = json.load(handle)
        self.assertEqual(set(written), set(schema["properties"]))
        self.assertEqual(set(schema["required"]), set(written))
        self.assertEqual(written, release)
        self.assertEqual(written["license"], "Apache-2.0")
        self.assertEqual(written["weights_sha256"], br.sha256_bytes(b"weights"))

    def test_parse_args_rejects_unknown_quantization(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            br.parse_args(["--base-model-dir", "a", "--adapter-dir", "b", "--pack", "c",
                           "--out-dir", "d", "--quant", "Q5_K_M", "--base-model", "x",
                           "--base-model-revision", "y"])

    def test_parse_args_dedupes_quantizations(self):
        args = br.parse_args(["--base-model-dir", "a", "--adapter-dir", "b", "--pack", "c",
                              "--out-dir", "d", "--quant", "Q8_0", "--quant", "Q8_0",
                              "--base-model", "x", "--base-model-revision", "y"])
        self.assertEqual(args.quant, ["Q8_0"])

    def test_tokenizer_metadata_maps_bytes_and_specials(self):
        tokenizer, tokenizer_config = tiny_tokenizer()
        metadata = dict((key, (kind, value)) for key, kind, value in
                        br.tokenizer_metadata(tokenizer, tokenizer_config, gemma_config()))
        tokens = metadata["tokenizer.ggml.tokens"][1][1]
        types = metadata["tokenizer.ggml.token_type"][1][1]
        self.assertEqual(len(tokens), 32)
        self.assertEqual(types[5], br.TOKEN_BYTE)
        self.assertEqual(types[0], br.TOKEN_CONTROL)
        self.assertEqual(metadata["tokenizer.ggml.bos_token_id"], (br.UINT32, 0))
        self.assertEqual(metadata["tokenizer.ggml.merges"][1][1], ["a b"])

    def test_tokenizer_without_byte_fallback_is_rejected(self):
        tokenizer, tokenizer_config = tiny_tokenizer()
        tokenizer["model"]["byte_fallback"] = False
        with self.assertRaises(br.BuildError):
            br.tokenizer_metadata(tokenizer, tokenizer_config, gemma_config())

    def test_write_f32_round_trips_through_the_header_parser(self):
        if not HAVE_NUMPY:
            self.skipTest("numpy is not installed")
        import numpy as np

        shape = br.text_shape(gemma_config())
        metadata = br.model_metadata(shape, "test")
        plan = br.build_plan(shape)

        class ZeroWeights:
            def tensor(self, name):
                dims = [dims for _, dims, source in plan if source == name][0]
                return np.zeros(dims, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model-f32.gguf")
            br.write_f32_gguf(path, metadata, plan, ZeroWeights(), 1.0, {}, shape)
            with open(path, "rb") as handle:
                parsed = br.read_gguf_header(handle)
        names = {item["name"] for item in parsed["tensors"]}
        self.assertEqual(names, set(br.expected_tensors(shape)))
        self.assertEqual(parsed["metadata"]["general.architecture"], (br.STRING, "gemma4"))


@unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
class LoraMerge(unittest.TestCase):
    def test_merge_adds_scaled_low_rank_delta(self):
        import numpy as np

        class FakeWeights:
            def tensor(self, name):
                return np.zeros((4, 3), dtype=np.float32)

        modules = {"model.language_model.layers.0.self_attn.q_proj": (
            np.ones((2, 3), dtype=np.float32), np.ones((4, 2), dtype=np.float32))}
        name = "model.language_model.layers.0.self_attn.q_proj.weight"
        data = br.tensor_data(FakeWeights(), 0.5, modules, name, [4, 3])
        values = np.frombuffer(data, dtype="<f4").reshape(4, 3)
        np.testing.assert_allclose(values, np.full((4, 3), 1.0))

    def test_unrelated_tensor_is_left_intact(self):
        import numpy as np

        class FakeWeights:
            def tensor(self, name):
                return np.arange(6, dtype=np.float32).reshape(2, 3)

        data = br.tensor_data(FakeWeights(), 0.5, {}, "model.language_model.norm.weight", [2, 3])
        values = np.frombuffer(data, dtype="<f4").reshape(2, 3)
        np.testing.assert_array_equal(values, np.arange(6, dtype=np.float32).reshape(2, 3))

    def test_adapter_module_outside_the_text_model_is_rejected(self):
        shape = br.text_shape(gemma_config())
        with self.assertRaises(br.BuildError):
            br.check_adapter_targets({"model.vision_tower.encoder.q_proj": None}, shape)


if __name__ == "__main__":
    unittest.main()
