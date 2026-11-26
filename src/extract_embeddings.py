"""Extract or validate a cache of frozen multilingual E5 embeddings."""
import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src.data import DATASET, DATASET_SHA, MANIFEST, read_data, read_manifest, write_json

CONFIG = Path("configs/phase1.json")
CACHE = Path("cache/embeddings/phase1")
PREFIX = "query: "
PREPROCESSING = {"preprocessing_revision": 1, "prefix": PREFIX, "pooling": "masked_mean_float32",
                 "normalize": "l2", "padding": "dynamic", "truncation": "right",
                 "add_special_tokens": True}


def provenance(config):
    return {**PREPROCESSING, **{key: config[key] for key in ("model", "revision", "max_length")}}


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprints(model_dir):
    names = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "sentencepiece.bpe.model")
    return {name: file_sha256(model_dir / name) for name in names}


def model_snapshot(config):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(config["model"], revision=config["revision"],
                                  allow_patterns=["*.json", "model.safetensors",
                                                  "sentencepiece.bpe.model"],
                                  ignore_patterns=["*/*"]))


class Encoder:
    def __init__(self, config, model_dir, device="auto", precision="auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device)
        if precision == "auto":
            precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16"
                         ) if self.device.type == "cuda" else "fp32"
        if self.device.type == "cpu" and precision != "fp32":
            raise ValueError("CPU extraction requires fp32")
        self.precision = precision
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                      "fp32": torch.float32}[precision]
        self.max_length = config["max_length"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.tokenizer.truncation_side = PREPROCESSING["truncation"]
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                               use_safetensors=True, add_pooling_layer=False)
        self.model.requires_grad_(False).eval().to(self.device)

    def lengths(self, texts):
        result = self.tokenizer([PREFIX + text for text in texts], truncation=False,
                                padding=False, return_length=True, verbose=False)
        return result["length"]

    def embed(self, texts):
        torch = self.torch
        batch = self.tokenizer([PREFIX + text for text in texts], truncation=True,
                               max_length=self.max_length, padding=True, return_tensors="pt")
        batch = batch.to(self.device)
        with torch.inference_mode():
            with torch.autocast(device_type=self.device.type, dtype=self.dtype,
                                enabled=self.precision != "fp32"):
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"]
            pooled = hidden.float().masked_fill(~mask[..., None].bool(), 0).sum(dim=1)
            pooled = pooled / mask.sum(dim=1, keepdim=True)
            return torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()


def load_cache(path, rows, config):
    with np.load(path / "embeddings.npz", allow_pickle=False) as cache:
        data = cache["embeddings"]
        uids = cache["record_uids"].tolist()
    metadata = json.loads((path / "metadata.json").read_text())
    if (uids != [row["record_uid"] for row in rows] or data.shape != (len(rows), 768)
            or data.dtype != np.float32 or not np.isfinite(data).all()
            or not np.allclose(np.linalg.norm(data, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid cached embeddings or record alignment")
    if (metadata["preprocessing"] != provenance(config) or metadata["dataset_sha256"] != DATASET_SHA
            or metadata["archive_sha256"] != file_sha256(path / "embeddings.npz")):
        raise ValueError("Cache model, preprocessing, or source mismatch")
    return data, metadata


def extract(args):
    config = json.loads(args.config.read_text())
    rows = read_data(args.data)
    assignments = read_manifest(rows, args.manifest)
    if args.cache.exists():
        _, metadata = load_cache(args.cache, rows, config)
        if metadata["manifest_sha256"] != sha256(args.manifest.read_bytes()).hexdigest():
            raise ValueError("Cache metadata refers to a different split manifest")
        if args.precision != "auto" and args.precision != metadata["hardware"]["precision"]:
            raise ValueError("Use a new cache directory to change precision")
        if args.device != "auto" and args.device != metadata["hardware"]["device"]:
            raise ValueError("Use a new cache directory to change extraction device")
        print(f"Verified and reused {args.cache}")
        return

    started = perf_counter()
    model_dir = args.model_dir or model_snapshot(config)
    hashes = fingerprints(model_dir)
    encoder = Encoder(config, model_dir, args.device, args.precision)
    texts = [row["text"] for row in rows]
    token_started = perf_counter()
    lengths = np.array(encoder.lengths(texts))
    token_seconds = perf_counter() - token_started
    length_summary = {}
    selections = {"all": np.ones(len(rows), dtype=bool)}
    for split in ("train", "validation", "test"):
        selections[split] = np.array([a["split"] == split for a in assignments])
    for name, selected in selections.items():
        values = lengths[selected]
        clipped = values > encoder.max_length
        length_summary[name] = {
            "rows": len(values), "min": int(values.min()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
            "max": int(values.max()), "truncated": int(clipped.sum()),
            "truncation_rate": float(clipped.mean()),
            "tokens_removed": int(np.maximum(values - encoder.max_length, 0).sum()),
        }
    print(f"Tokenizer profile {length_summary['all']}", flush=True)

    batch_size = config["batch_size"]
    is_cuda = encoder.device.type == "cuda"
    torch = encoder.torch
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(encoder.device)
    extraction_started = perf_counter()
    batches, timings = [], []
    for start in range(0, len(rows), batch_size):
        before = perf_counter()
        batches.append(encoder.embed(texts[start:start + batch_size]))
        timings.append(perf_counter() - before)
    seconds = perf_counter() - extraction_started
    metadata = {
        "dataset_sha256": DATASET_SHA, "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "preprocessing": provenance(config), "snapshot_sha256": hashes,
        "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers", "numpy")},
        "lengths_including_prefix_and_special_tokens": length_summary,
        "hardware": {
            "device": str(encoder.device), "gpu": torch.cuda.get_device_name(encoder.device) if is_cuda else None,
            "gpu_total_mib": torch.cuda.get_device_properties(encoder.device).total_memory / 2**20 if is_cuda else None,
            "precision": encoder.precision, "batch_size": batch_size,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(encoder.device) / 2**20 if is_cuda else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(encoder.device) / 2**20 if is_cuda else None,
            "token_profile_seconds": token_seconds, "extraction_seconds": seconds,
            "rows_per_second": len(rows) / seconds,
            "median_batch_seconds": median(timings[1:-1] or timings),
            "max_batch_seconds": max(timings),
            "seconds_including_model_setup": perf_counter() - started,
        },
    }
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.cache.parent) as staging:
        staged = Path(staging) / "ready"
        staged.mkdir()
        np.savez(staged / "embeddings.npz", embeddings=np.concatenate(batches),
                 record_uids=np.array([row["record_uid"] for row in rows]))
        metadata["archive_sha256"] = file_sha256(staged / "embeddings.npz")
        write_json(staged / "metadata.json", metadata)
        load_cache(staged, rows, config)
        staged.rename(args.cache)
    print(json.dumps(metadata["hardware"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    extract(parser.parse_args())
