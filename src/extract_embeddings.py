"""Extract or validate a cache of frozen text embeddings."""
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
    settings = {**PREPROCESSING, **{key: config[key] for key in ("model", "revision", "max_length")}}
    if config.get("embedding_family") == "qwen3":
        instruction = config.get("instruction", "")
        settings.update(embedding_family="qwen3", embedding_dim=config.get("embedding_dim", 1024),
                        instruction=instruction,
                        prefix=f"Instruct: {instruction}\nQuery:" if instruction else "",
                        pooling="last_token_float32", padding="dynamic_left")
        if "weight_storage" in config:
            settings["weight_storage"] = config["weight_storage"]
    return settings


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def model_filenames(model_dir, config=None):
    names = ("config.json", "tokenizer.json", "tokenizer_config.json")
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
            raise ValueError("Unexpected checkpoint shard path")
        names += (index.name, *shards)
    else:
        names += ("model.safetensors",)
    if not config or config.get("embedding_family") != "qwen3":
        names += ("special_tokens_map.json", "sentencepiece.bpe.model")
    return names


def fingerprints(model_dir, config=None):
    return {name: file_sha256(model_dir / name) for name in model_filenames(model_dir, config)}


def model_snapshot(config):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(config["model"], revision=config["revision"],
                                  allow_patterns=["*.json", "model*.safetensors",
                                                  "sentencepiece.bpe.model"],
                                  ignore_patterns=["*/*"]))


class Encoder:
    def __init__(self, config, model_dir, device="auto", precision="auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        weight_storage = config.get("weight_storage")
        if weight_storage not in (None, "bf16"):
            raise ValueError(f"Unsupported embedding weight storage: {weight_storage}")
        if device == "auto":
            device = "cpu"
            if torch.cuda.is_available():
                device = "hybrid" if weight_storage == "bf16" else "cuda"
        if device == "hybrid" and (weight_storage != "bf16" or not torch.cuda.is_available()):
            raise ValueError("Hybrid extraction requires native BF16 weights and CUDA")
        self.backend = device
        self.device = torch.device("cpu" if device == "hybrid" else device)
        self.cuda_device = torch.device("cuda", torch.cuda.current_device()) if device in ("cuda", "hybrid") else None
        self.gpu_layers = None
        if precision == "auto":
            if weight_storage == "bf16":
                precision = "bf16"
            else:
                precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16"
                             ) if self.device.type == "cuda" else "fp32"
        if self.device.type == "cpu" and (precision == "fp16" or
                                          (precision == "bf16" and weight_storage != "bf16")):
            raise ValueError("CPU extraction supports fp32 or explicit native BF16 weights and compute")
        if weight_storage == "bf16" and precision != "bf16":
            raise ValueError("Native BF16 weights require BF16 compute")
        self.precision = precision
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                      "fp32": torch.float32}[precision]
        self.max_length = config["max_length"]
        settings = provenance(config)
        self.prefix = settings["prefix"]
        self.last_token_pooling = settings["pooling"] == "last_token_float32"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.tokenizer.truncation_side = settings["truncation"]
        if self.last_token_pooling:
            self.tokenizer.padding_side = "left"
        model_args = {"use_cache": False} if self.last_token_pooling else {"add_pooling_layer": False}
        if weight_storage:
            model_args["dtype"] = self.dtype
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                               use_safetensors=True, **model_args)
        if self.model.config.hidden_size != settings.get("embedding_dim", 768):
            raise ValueError("Configured embedding width differs from the checkpoint")
        self.model.requires_grad_(False).eval()
        if device == "hybrid":
            self._dispatch_hybrid()
        else:
            self.model.to(self.device)
        if weight_storage == "bf16" and any(p.dtype != torch.bfloat16 for p in self.model.parameters()):
            raise RuntimeError("Expected every encoder parameter to remain in BF16")
        self.autocast = precision != "fp32" and not weight_storage

    def _dispatch_hybrid(self):
        from accelerate import dispatch_model

        if self.model.config.model_type != "qwen3" or not self.torch.cuda.is_bf16_supported():
            raise ValueError("Hybrid extraction requires a Qwen3 encoder and BF16 CUDA support")
        free_bytes, _ = self.torch.cuda.mem_get_info(self.cuda_device)
        budget = free_bytes - int(1.75 * 2**30)
        mapping = {"embed_tokens": "cpu", "rotary_emb": "cpu", "norm": "cpu"}
        self.gpu_layers = 0
        # Use contiguous CUDA blocks, then finish on CPU, with space for forward buffers.
        for index, layer in enumerate(self.model.layers):
            layer_bytes = sum(p.numel() * p.element_size() for p in layer.parameters())
            if index == self.gpu_layers and index < len(self.model.layers) - 1 and layer_bytes <= budget:
                mapping[f"layers.{index}"] = self.cuda_device.index
                self.gpu_layers += 1
                budget -= layer_bytes
            else:
                mapping[f"layers.{index}"] = "cpu"
        if not self.gpu_layers:
            raise RuntimeError("Insufficient free VRAM for a BF16 transformer block")
        # CPU as the main device executes CPU blocks in place and keeps their weights resident.
        self.model = dispatch_model(self.model, mapping, main_device="cpu")
        for index, layer in enumerate(self.model.layers):
            expected_device = self.cuda_device if index < self.gpu_layers else self.device
            if any(p.device != expected_device for p in layer.parameters()):
                raise RuntimeError(f"Unexpected placement of transformer block {index}")

    def lengths(self, texts):
        result = self.tokenizer([self.prefix + text for text in texts], truncation=False,
                                padding=False, return_length=True, verbose=False)
        return result["length"]

    def embed(self, texts):
        torch = self.torch
        batch = self.tokenizer([self.prefix + text for text in texts], truncation=True,
                               max_length=self.max_length, padding=True, return_tensors="pt")
        batch = batch.to(self.device)
        with torch.inference_mode():
            with torch.autocast(device_type=self.device.type, dtype=self.dtype,
                                enabled=self.autocast):
                hidden = self.model(**batch).last_hidden_state
            if self.last_token_pooling:
                pooled = hidden[:, -1].float()  # Left padding keeps the last real token here.
            else:
                mask = batch["attention_mask"]
                pooled = hidden.float().masked_fill(~mask[..., None].bool(), 0).sum(dim=1)
                pooled = pooled / mask.sum(dim=1, keepdim=True)
            return torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()


def load_cache(path, rows, config):
    with np.load(path / "embeddings.npz", allow_pickle=False) as cache:
        data = cache["embeddings"]
        uids = cache["record_uids"].tolist()
    metadata = json.loads((path / "metadata.json").read_text())
    expected = provenance(config)
    if (uids != [row["record_uid"] for row in rows]
            or data.shape != (len(rows), expected.get("embedding_dim", 768))
            or data.dtype != np.float32 or not np.isfinite(data).all()
            or not np.allclose(np.linalg.norm(data, axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid cached embeddings or record alignment")
    if (metadata["preprocessing"] != expected or metadata["dataset_sha256"] != DATASET_SHA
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
    hashes = fingerprints(model_dir, config)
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
    cuda_device = encoder.cuda_device
    is_cuda = cuda_device is not None
    torch = encoder.torch
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(cuda_device)
    extraction_started = perf_counter()
    batches, timings = [], []
    for start in range(0, len(rows), batch_size):
        before = perf_counter()
        batches.append(encoder.embed(texts[start:start + batch_size]))
        timings.append(perf_counter() - before)
        if config.get("weight_storage") == "bf16" and len(batches) % 25 == 1:
            print(f"Embedded {min(start + batch_size, len(rows))}/{len(rows)} comments "
                  f"in {perf_counter() - extraction_started:.1f}s", flush=True)
    seconds = perf_counter() - extraction_started
    metadata = {
        "dataset_sha256": DATASET_SHA, "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "preprocessing": provenance(config), "snapshot_sha256": hashes,
        "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers", "numpy")},
        "lengths_including_prefix_and_special_tokens": length_summary,
        "hardware": {
            "device": encoder.backend, "gpu": torch.cuda.get_device_name(cuda_device) if is_cuda else None,
            "gpu_total_mib": torch.cuda.get_device_properties(cuda_device).total_memory / 2**20 if is_cuda else None,
            "precision": encoder.precision, "batch_size": batch_size,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(cuda_device) / 2**20 if is_cuda else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(cuda_device) / 2**20 if is_cuda else None,
            "token_profile_seconds": token_seconds, "extraction_seconds": seconds,
            "rows_per_second": len(rows) / seconds,
            "median_batch_seconds": median(timings[1:-1] or timings),
            "max_batch_seconds": max(timings),
            "seconds_including_model_setup": perf_counter() - started,
        },
    }
    if encoder.backend == "hybrid":
        metadata["versions"]["accelerate"] = version("accelerate")
        metadata["hardware"]["gpu_transformer_layers"] = encoder.gpu_layers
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
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "hybrid"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    extract(parser.parse_args())
