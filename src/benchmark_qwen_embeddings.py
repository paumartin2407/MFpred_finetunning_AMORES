"""Measure raw and instructed Qwen BF16 extraction on CPU or CPU plus GPU."""
import argparse
import json
from pathlib import Path
import random
import resource
from time import perf_counter

import numpy as np
import torch

from src.data import DATASET, MANIFEST, read_data, read_manifest, write_json
from src.extract_embeddings import Encoder, provenance


def benchmark(args):
    config = json.loads(args.config.read_text())
    if config.get("embedding_family") != "qwen3" or not config.get("instruction"):
        raise ValueError("Use an instructed Qwen config")
    if config.get("weight_storage") != "bf16":
        raise ValueError("Use a native BF16 Qwen config")
    torch.set_num_threads(args.threads)
    rows = read_data(args.data)
    assignments = read_manifest(rows, args.manifest)
    training = [r["text"] for r, a in zip(rows, assignments) if a["split"] == "train"]
    batch_size = args.batch_size or config["batch_size"]
    sample = random.Random(42).sample(training, batch_size * (args.batches + 1))
    started = perf_counter()
    encoder = Encoder(config, args.model_dir, device=args.device)
    setup = perf_counter() - started
    cuda_device = encoder.cuda_device
    print(f"Loaded in {setup:.1f}s, CUDA transformer blocks: {encoder.gpu_layers}", flush=True)
    results = {}
    embeddings = {}
    for name, condition in (("raw", {**config, "instruction": ""}), ("instructed", config)):
        encoder.prefix = provenance(condition)["prefix"]
        encoder.embed(sample[:batch_size])
        if cuda_device is not None:
            torch.cuda.reset_peak_memory_stats(cuda_device)
        started = perf_counter()
        output = np.concatenate([encoder.embed(sample[i:i + batch_size])
                                 for i in range(batch_size, len(sample), batch_size)])
        seconds = perf_counter() - started
        if (output.shape != (len(sample) - batch_size, config["embedding_dim"])
                or not np.isfinite(output).all()
                or not np.allclose(np.linalg.norm(output, axis=1), 1, atol=1e-5)):
            raise RuntimeError("Unexpected benchmark embedding shape or normalization")
        results[name] = {
            "timed_rows": len(output), "batch_size": batch_size, "seconds": seconds,
            "rows_per_second": len(output) / seconds,
            "corpus_extraction_estimate_seconds": seconds * len(rows) / len(output),
            "peak_gpu_reserved_mib": (torch.cuda.max_memory_reserved(cuda_device) / 2**20
                                      if cuda_device is not None else None),
        }
        embeddings[name] = output
        print(name, json.dumps(results[name]), flush=True)
    report = {
        "model": config["model"], "revision": config["revision"], "device": args.device,
        "precision": encoder.precision, "weight_storage": config["weight_storage"],
        "threads": args.threads, "model_setup_seconds": setup,
        "gpu_transformer_layers": encoder.gpu_layers,
        "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "variants": results,
    }
    if args.embeddings_output:
        np.savez(args.embeddings_output, **embeddings)
    write_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "hybrid"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings-output", type=Path)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--batches", type=int, default=3)
    benchmark(parser.parse_args())
