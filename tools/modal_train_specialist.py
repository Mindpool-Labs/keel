"""Run tools/train_specialist.py on a Modal A100-80GB and write the adapter locally.

The remote function reads the base model from the Modal Volume named by
`KEEL_HF_CACHE_VOLUME` (default `keel-hf-cache`) at
`/cache/gemma-4-e4b-it/<revision>`. It downloads the revision only when that
directory is missing. The trainer runs as a subprocess on the uploaded bytes, and
only the three adapter files come back.

    modal run tools/modal_train_specialist.py --train-pool <train.jsonl> \
        --out-dir <new-dir> [--epochs 1] [--lr 1e-4] [--rank 16] [--alpha 32.0] \
        [--seed 42] [--grad-accum 4] [--max-seq-len 2048]

The output directory must not exist. The command never replaces a file.
"""

import os
import pathlib

import modal

APP_NAME = "keel-sql-warehouse-v1-train"
MODEL_ID = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
CACHE_MOUNT = "/cache"
MODEL_DIR = f"{CACHE_MOUNT}/gemma-4-e4b-it/{MODEL_REVISION}"
REMOTE_TRAINER = "/root/keel/tools/train_specialist.py"
LOCAL_TRAINER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_specialist.py")
DEFAULT_PACK = "packs/sql-warehouse-v1/pack.json"
OUTPUT_FILES = ("adapter.safetensors", "adapter_config.json", "training_summary.json")

CACHE_VOLUME_NAME = os.environ.get("KEEL_HF_CACHE_VOLUME", "keel-hf-cache")
app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.14.1",
        "transformers==5.19.0",
        "safetensors==0.8.0",
        "tokenizers==0.23.2",
        "numpy==2.5.4",
        "Jinja2==3.1.6",
        "huggingface_hub",
        "hf_transfer",
        "accelerate",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(LOCAL_TRAINER, REMOTE_TRAINER)
)


def ensure_model():
    """Returns the local model directory, downloading the pinned revision once if needed."""
    model_dir = pathlib.Path(MODEL_DIR)
    if (model_dir / "config.json").is_file() and (model_dir / "tokenizer.json").is_file():
        return str(model_dir)
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=str(model_dir))
    cache_volume.commit()
    return str(model_dir)


@app.function(
    gpu="A100-80GB",
    image=image,
    volumes={CACHE_MOUNT: cache_volume},
    timeout=6 * 60 * 60,
)
def train_remote(train_bytes: bytes, pack_bytes: bytes, options: dict) -> dict:
    import subprocess
    import sys
    import tempfile

    model_dir = ensure_model()
    work = pathlib.Path(tempfile.mkdtemp(prefix="keel-train-"))
    train_path = work / "train.jsonl"
    pack_path = work / "pack.json"
    out_dir = work / "out"
    train_path.write_bytes(train_bytes)
    pack_path.write_bytes(pack_bytes)
    command = [
        sys.executable,
        REMOTE_TRAINER,
        "--model-dir",
        model_dir,
        "--train-pool",
        str(train_path),
        "--pack",
        str(pack_path),
        "--out-dir",
        str(out_dir),
        "--epochs",
        str(options["epochs"]),
        "--lr",
        str(options["lr"]),
        "--rank",
        str(options["rank"]),
        "--alpha",
        str(options["alpha"]),
        "--seed",
        str(options["seed"]),
        "--grad-accum",
        str(options["grad_accum"]),
        "--max-seq-len",
        str(options["max_seq_len"]),
        "--device",
        "cuda",
    ]
    subprocess.run(command, check=True)
    return {name: (out_dir / name).read_bytes() for name in OUTPUT_FILES}


@app.local_entrypoint()
def main(
    train_pool: str,
    pack: str = DEFAULT_PACK,
    out_dir: str = "adapter-out",
    epochs: int = 1,
    lr: float = 1e-4,
    rank: int = 16,
    alpha: float = 32.0,
    seed: int = 42,
    grad_accum: int = 4,
    max_seq_len: int = 2048,
):
    destination = pathlib.Path(out_dir)
    if destination.exists():
        raise SystemExit(f"output directory must not exist: {out_dir}")
    options = {
        "epochs": epochs,
        "lr": lr,
        "rank": rank,
        "alpha": alpha,
        "seed": seed,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
    }
    files = train_remote.remote(
        pathlib.Path(train_pool).read_bytes(),
        pathlib.Path(pack).read_bytes(),
        options,
    )
    destination.mkdir(parents=True)
    for name in OUTPUT_FILES:
        (destination / name).write_bytes(files[name])
    print(f"wrote {len(files)} files to {out_dir}")
