"""Train Qwen3-Embedding LoRA adapters and supervised AMOR MLP heads on one BF16 GPU."""
import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from peft import LoraConfig, get_peft_model
import torch
from torch import nn
from transformers import AutoModel

from src.data import DATASET, MANIFEST, write_json
from src.extract_embeddings import model_filenames, model_snapshot, provenance
from src.train_encoder import Predictor, evaluation_summary, fit, load_experiment, verify_provenance
from src.train_heads import mlp_head

CONFIG = Path("configs/qwen3-embedding-lora.json")
RUNS = Path("runs/qwen3-embedding-lora")


class QwenLoRAPredictor(Predictor):
    def __init__(self, model_dir, config, task, training):
        nn.Module.__init__(self)
        self.task = task
        encoder = AutoModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            use_cache=False, attn_implementation="sdpa",
        )
        if encoder.config.model_type != "qwen3" or encoder.config.hidden_size != config["embedding_dim"]:
            raise ValueError("Unexpected Qwen3 embedding architecture")
        if training:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.encoder = get_peft_model(encoder, LoraConfig(
            r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["adapter_dropout"],
            target_modules=config["adapter_targets"], bias="none",
        ))
        adapted = sum(hasattr(module, "lora_A") for module in self.encoder.modules())
        if adapted != encoder.config.num_hidden_layers * len(config["adapter_targets"]):
            raise RuntimeError("Unexpected number of Qwen3 attention projections adapted")
        for name, parameter in self.encoder.named_parameters():
            adapter = ".lora_" in name
            if parameter.requires_grad != adapter or parameter.dtype != (
                torch.float32 if adapter else torch.bfloat16
            ):
                raise RuntimeError(f"Unexpected Qwen3 weight dtype or trainability for {name}")
        self.head = mlp_head(encoder.config.hidden_size, config["mlp"])

    def pool(self, batch):
        # With left padding the final position is the last real token for every row.
        last = self.encoder(**batch).last_hidden_state[:, -1].float()
        return nn.functional.normalize(last, p=2, dim=1)


def grid(config):
    for lr, rank, scale in product(config["encoder_lrs"], config["ranks"], config["scales"]):
        alpha = int(rank * scale)
        if alpha != rank * scale:
            raise ValueError("Each rank and scale must give an integer LoRA alpha")
        yield f"lr-{lr:g}-r{rank}-a{alpha}", {
            **config, "encoder_lr": lr, "rank": rank, "alpha": alpha, "scale": scale,
        }


def select_trials(config, task, run):
    candidates = list(grid(config))
    seed = config["selection_seed"]
    trials = [run(name, settings, seed) for name, settings in candidates]
    best = (min if task == "score" else max)(
        range(len(trials)), key=lambda i: trials[i]["best"]["selection_metric"])
    winner, settings = candidates[best]
    selected = [trials[best]]
    selected.extend(run(winner, settings, other) for other in config["seeds"] if other != seed)
    return {"winner": winner, "search": trials, "selected": selected}


def run_trial(path, task, config, seed, data, smoke):
    result_path = path / "result.json"
    if result_path.is_file():
        return json.loads(result_path.read_text())
    print(f"TRIAL {path.name} scale={config['scale']:g}", flush=True)
    result = fit(task, config["encoder_lr"], seed, data, config, path, smoke=smoke,
                 predictor=QwenLoRAPredictor, resume_epochs=True)
    return result


def frozen_comparison(path, metadata):
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    if (report["split"] != "validation" or report["encoder_revision"] != metadata["config"]["revision"]
            or report["dataset_sha256"] != metadata["dataset_sha256"]
            or report["manifest_sha256"] != metadata["manifest_sha256"]):
        raise ValueError(f"Frozen validation report does not match the experiment: {path}")
    return {
        "report": str(path),
        "score_mse": report["tasks"]["score"]["aggregates"]["macro_mse"],
        "gold_label_comparison": report["gold_label_comparison"],
    }


def run(args, config, data, metadata):
    manifest = args.runs / "experiment.json"
    if args.resume:
        saved = json.loads(manifest.read_text())
        verify_provenance(saved, metadata)
        if saved["smoke"] or saved["versions"] != metadata["versions"]:
            raise ValueError("Resume requires a full run and matching package versions")
    else:
        write_json(manifest, {**metadata, "smoke": args.smoke})
        data.tokenizer.save_pretrained(args.runs / "tokenizer")

    started = perf_counter()
    tasks = {}
    for task in ("score", "label"):
        def run_fit(name, settings, seed):
            result = run_trial(args.runs / f"{task}-{name}-seed-{seed}",
                               task, settings, seed, data, args.smoke)
            return {**result, "adapter": {k: settings[k] for k in ("rank", "alpha", "scale")},
                    "adapter_targets": settings["adapter_targets"],
                    "adapter_dropout": settings["adapter_dropout"]}

        if args.smoke:
            # Exercise the largest adapter configuration and use the same batch sizes as the grid.
            name, settings = list(grid(config))[-1]
            result = run_fit(name, settings, config["selection_seed"])
            tasks[task] = {"selected": [result]}
            print(f"ESTIMATE {task}: {result['estimated_epoch_seconds']:.1f}s/epoch, "
                  f"{result['peak_reserved_mib']:.0f} MiB peak reserved", flush=True)
        else:
            tasks[task] = select_trials(config, task, run_fit)
    repetitions = {task: [{"seed": r["seed"], **r["best"]} for r in items["selected"]]
                   for task, items in tasks.items()}
    mse = [r["score_metrics"]["macro_mse"] for r in repetitions["score"]]
    summary = {
        "split": "validation", "smoke": args.smoke, "model": config["model"], "tasks": tasks,
        "score_mse": {"mean": mean(mse), "std": stdev(mse) if len(mse) > 1 else None},
        "gold_label_comparison": evaluation_summary(repetitions),
        "frozen_baseline": None if args.smoke else frozen_comparison(Path(config["frozen_report"]), metadata),
        "wall_seconds_this_invocation": perf_counter() - started,
    }
    write_json(args.runs / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("0.6b", "4b"), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--eval-batch", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("Training requires a single CUDA GPU with native BF16 support")
    config = json.loads(args.config.read_text())
    model_config = config.pop("models")[args.model]
    frozen = json.loads(Path(model_config["frozen_config"]).read_text())
    settings = provenance(frozen)
    if not frozen.get("instruction") or frozen.get("embedding_family") != "qwen3":
        parser.error("Expected an instructed Qwen3 Embedding frozen configuration")
    config = {
        **frozen, **config, **model_config, "embedding_dim": settings["embedding_dim"],
        "weight_storage": "bf16", "effective_batch": frozen["mlp"]["batch_size"],
        "head_lr": frozen["mlp"]["lr"], "weight_decay": frozen["mlp"]["weight_decay"],
    }
    for arg, key in ((args.microbatch, "microbatch"), (args.eval_batch, "eval_batch")):
        if arg is not None:
            if arg < 1:
                parser.error(f"{key} must be positive")
            config[key] = arg
    if config["effective_batch"] % config["microbatch"]:
        parser.error("The microbatch must divide the effective batch size")
    if args.model_dir is None:
        local = Path(f"cache/models/qwen3-embedding-{args.model}")
        args.model_dir = local if local.is_dir() else model_snapshot(config)
    if args.runs is None:
        args.runs = RUNS / (args.model + ("-smoke" if args.smoke else ""))

    torch.set_num_threads(4)
    preprocessing = {**provenance(config), "text_prefix": settings["prefix"]}
    data, metadata = load_experiment(args, config, model_files=model_filenames(args.model_dir, config),
                                     preprocessing=preprocessing, padding_side="left")
    metadata["versions"]["peft"] = version("peft")
    metadata["hardware"]["base_weights"] = "bf16"
    data.tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    if not args.resume:
        args.runs.mkdir(parents=True)
    descriptor = os.open(args.runs, os.O_RDONLY)
    try:
        flock(descriptor, LOCK_EX | LOCK_NB)
        run(args, config, data, metadata)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    main()
