"""Compare LoRA and full E5 fine-tuning with the frozen Phase 1 baseline."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

from peft import LoraConfig, get_peft_model
import torch
from torch import nn
from transformers import AutoModel

from src.data import DATASET, MANIFEST, write_json
from src.extract_embeddings import PREFIX
from src.search import staged_search
from src.train_encoder import (
    Predictor, evaluation_summary, fit, frozen_features, load_experiment, save_weights, verify_provenance,
)
from src.train_heads import mlp_head

CONFIG = Path("configs/e5-adaptation.json")
MODEL_DIR = Path("cache/models/e5-base")
RUNS = Path("runs/e5-adaptation")
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "sentencepiece.bpe.model")
PREPROCESSING = {"revision": 1, "text_prefix": PREFIX, "padding": "dynamic", "truncation": "right",
                 "pooling": "masked_mean_fp32_then_l2", "special_tokens": True}


class E5Predictor(Predictor):
    def __init__(self, model_dir, config, task, training):
        nn.Module.__init__(self)
        self.task = task
        self.adaptation = config["adaptation"]
        self.encoder = AutoModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
            add_pooling_layer=False, attn_implementation="sdpa",
        )
        width = self.encoder.config.hidden_size
        if training:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        if self.adaptation == "lora":
            self.encoder = get_peft_model(self.encoder, LoraConfig(
                r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["dropout"],
                bias="none", target_modules=["query", "value"],
            ))
            adapted = sum(hasattr(module, "lora_A") for module in self.encoder.modules())
            trainable = [name for name, p in self.encoder.named_parameters() if p.requires_grad]
            if (adapted != 2 * self.encoder.config.num_hidden_layers or not trainable
                    or any(".lora_" not in name for name in trainable)):
                raise RuntimeError("Expected LoRA only on E5 query and value projections")
        elif not all(p.requires_grad for p in self.encoder.parameters()):
            raise RuntimeError("Full E5 fine-tuning requires a trainable encoder")
        self.head = mlp_head(width, config["mlp"])

    def pool(self, batch):
        return nn.functional.normalize(super().pool(batch), p=2, dim=1)

    def save_checkpoint(self, destination):
        save_weights(self, destination, trainable_only=self.adaptation == "lora")

    def restore_checkpoint(self, state):
        if self.adaptation == "full":
            self.load_state_dict(state)
            return
        expected = {name for name, p in self.named_parameters() if p.requires_grad}
        if state.keys() != expected:
            raise ValueError("E5 LoRA checkpoint does not match the expected trainable parameters")
        self.load_state_dict(state, strict=False)


def run_trial(args, data, task, seed, name, settings):
    mode = settings["adaptation"]
    suffix = name if seed == settings["selection_seed"] else str(seed)
    destination = args.runs / f"e5-{mode}-{task}-{suffix}"
    if destination.exists():
        if not args.resume:
            raise FileExistsError(destination)
        return json.loads((destination / "result.json").read_text())

    # Keep a partially written fit separate from completed fits that can be reused.
    with TemporaryDirectory(prefix=".fit-", dir=args.runs) as temporary:
        stage = Path(temporary) / destination.name
        result = fit(task, settings["encoder_lr"], seed, data, settings, stage,
                     smoke=args.smoke, frozen=mode == "frozen", predictor=E5Predictor)
        result.update(adaptation=mode, adapter={key: settings[key] for key in ("rank", "alpha", "dropout")}
                      if mode == "lora" else None)
        write_json(stage / "result.json", result)
        stage.rename(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--runs", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--matched-frozen", action="store_true",
                      help="Fit frozen heads with the same schedule as the adapted runs")
    args = parser.parse_args()
    if args.runs is None:
        suffix = "-smoke" if args.smoke else "-frozen" if args.matched_frozen else ""
        args.runs = RUNS.with_name(RUNS.name + suffix)
    config = json.loads(args.config.read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("E5 adaptation requires a CUDA GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    data, metadata = load_experiment(args, config, model_files=MODEL_FILES, preprocessing=PREPROCESSING)
    metadata["versions"]["peft"] = version("peft")
    if args.resume:
        saved = json.loads((args.runs / "experiment.json").read_text())
        verify_provenance(saved, metadata)
        if saved.get("smoke") or saved.get("matched_frozen") or saved["versions"] != metadata["versions"]:
            raise ValueError("Resume requires the original full-run package versions")
    else:
        args.runs.mkdir(parents=True, exist_ok=False)
        write_json(args.runs / "experiment.json", {**metadata, "smoke": args.smoke,
                                                  "matched_frozen": args.matched_frozen})
        data.tokenizer.save_pretrained(args.runs / "tokenizer")

    started = perf_counter()
    results = {}
    modes = config["modes"]
    if args.matched_frozen:
        data.pooled, extraction = frozen_features(data, {**config, "adaptation": "frozen"},
                                                   predictor=E5Predictor)
        modes = {"frozen": {"encoder_lr": 0.0}}
    for mode, mode_config in modes.items():
        results[mode] = {}
        for task in ("score", "label"):
            settings = {**config, **mode_config, **mode_config.get("task_overrides", {}).get(task, {}),
                        "adaptation": mode}

            def run(name, seed, trial_settings):
                print(f"E5 {mode} {task} {name} seed={seed}", flush=True)
                return run_trial(args, data, task, seed, name, trial_settings)

            if args.matched_frozen:
                results[mode][task] = {"selected": [run("baseline", seed, settings)
                                                      for seed in config["seeds"]]}
            elif args.smoke:
                first = settings["encoder_lrs"][0]
                result = run("smoke", config["selection_seed"], {**settings, "encoder_lr": first})
                results[mode][task] = {"selected": [result]}
            else:
                results[mode][task] = staged_search(
                    settings, "encoder_lr", settings["encoder_lrs"], run,
                    lambda record: record["best"]["selection_metric"], maximize=task == "label",
                )
    summary = {"split": "validation", "smoke": args.smoke, "modes": results,
               "wall_seconds_this_invocation": perf_counter() - started}
    if args.matched_frozen:
        summary["embedding_extraction"] = extraction
    for mode, tasks in results.items():
        repetitions = {task: [{"seed": r["seed"], **r["best"]} for r in items["selected"]]
                       for task, items in tasks.items()}
        scores = [r["score_metrics"]["macro_mse"] for r in repetitions["score"]]
        tasks["score_mse"] = {"mean": mean(scores), "std": stdev(scores) if len(scores) > 1 else None}
        tasks["gold_label_comparison"] = evaluation_summary(repetitions)
        print(mode, "score MSE", mean(scores), "direct label macro-F1",
              tasks["gold_label_comparison"]["direct_classifier"]["aggregates"]["macro_f1"]["mean"])
    write_json(args.runs / "summary.json", summary)


if __name__ == "__main__":
    main()
