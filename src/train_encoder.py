"""Fine-tune EuroBERT for Phase 2 and evaluate its two predictions of gold labels."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import DATASET, DATASET_SHA, LABELS, MANIFEST, PRIMARY, read_data, read_manifest, write_json, write_jsonl
from src.evaluate import prediction_rows
from src.extract_embeddings import file_sha256
from src.metrics import decisions, evaluate_labels, score_argmax, score_metrics
from src.search import staged_search
from src.train_heads import mlp_head

CONFIG = Path("configs/phase2.json")
MODEL_DIR = Path("cache/models/eurobert-210m")
RUNS = Path("runs/phase2")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
MODEL_FILES = (*TOKENIZER_FILES, "config.json", "configuration_eurobert.py",
               "modeling_eurobert.py", "model.safetensors")


class Predictor(nn.Module):
    def __init__(self, model_dir, config, task, training):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=True,
            use_safetensors=True, attn_implementation="sdpa")
        if training:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.head = mlp_head(self.encoder.config.hidden_size, config["mlp"])
        self.task = task

    def forward(self, batch):
        mask = batch["attention_mask"]
        hidden = self.encoder(**batch).last_hidden_state.float()
        pooled = hidden.masked_fill(~mask[..., None].bool(), 0).sum(dim=1)
        return self.head(pooled / mask.sum(dim=1, keepdim=True)).float()

    def prediction(self, batch):
        logits = self(batch)
        return logits.sigmoid() if self.task == "score" else logits.softmax(dim=-1)


def tokenize(rows, config, model_dir, splits):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.truncation_side = "right"
    texts = [r["text"] for r in rows]
    lengths = np.asarray(tokenizer(texts, truncation=False, return_length=True, verbose=False)["length"])
    encoded = tokenizer(texts, truncation=True, max_length=config["max_length"])
    features = [dict(input_ids=ids, attention_mask=mask)
                for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])]
    summary = {}
    for name, ids in {"all": list(range(len(rows))), **splits}.items():
        values = lengths[ids]
        summary[name] = {
            "rows": len(ids), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": int(values.max()),
            "truncated": int((values > config["max_length"]).sum()),
            "truncation_rate": float(np.mean(values > config["max_length"])),
        }
    return tokenizer, features, summary, lengths


def batches(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def model_input(data, indices):
    return data.tokenizer.pad([data.features[i] for i in indices], padding=True,
                              return_tensors="pt").to(data.device)


def load_experiment(args, config):
    rows = read_data(args.data)
    assignments = read_manifest(rows, args.manifest)
    splits = {name: [i for i, row in enumerate(assignments) if row["split"] == name]
              for name in ("train", "validation", "test")}
    tokenizer, features, lengths, raw_lengths = tokenize(rows, config, args.model_dir, splits)
    targets = np.asarray([row[PRIMARY] for row in rows], dtype=np.float64)
    labels = [LABELS.index(row["gold_label"]) if row["gold_label"] is not None else -1
              for row in rows]
    device = torch.device("cuda")
    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    data = SimpleNamespace(
        tokenizer=tokenizer, features=features, rows=rows, splits=splits, device=device,
        targets=targets, gold=np.asarray(labels),
        y={"score": torch.as_tensor(targets, device=device, dtype=torch.float32),
           "label": torch.as_tensor(labels, device=device, dtype=torch.long)},
        precision=precision, dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
        model_dir=args.model_dir, raw_lengths=raw_lengths,
    )
    props = torch.cuda.get_device_properties(device)
    metadata = {
        "config": config, "dataset_sha256": DATASET_SHA,
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "class_order": LABELS, "lengths_with_special_tokens": lengths,
        "model_files": {name: file_sha256(args.model_dir / name) for name in MODEL_FILES},
        "preprocessing": {"revision": 1, "text_prefix": "", "padding": "dynamic",
                          "truncation": "right", "pooling": "masked_mean_fp32", "special_tokens": True},
        "hardware": {"gpu": props.name, "total_mib": props.total_memory / 2**20,
                     "precision": precision, "cuda": torch.version.cuda},
        "versions": {name: version(name) for name in ("torch", "transformers", "numpy", "tokenizers",
                                                      "scikit-learn", "safetensors")},
    }
    return data, metadata


def optimizer_for(model, config, encoder_lr):
    groups = []
    for module, lr in ((model.encoder, encoder_lr), (model.head, config["head_lr"])):
        for decay in (True, False):
            # All EuroBERT and head normalization weights and biases are one-dimensional.
            groups.append({"params": [p for p in module.parameters() if (p.ndim > 1) == decay],
                           "lr": lr, "weight_decay": config["weight_decay"] if decay else 0.0})
    return torch.optim.AdamW(groups, fused=True)


def step(model, task, example_ids, data, config, optimizer, scheduler, scaler):
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=data.device)
    for ids in batches(example_ids, config["microbatch"]):
        batch = model_input(data, ids)
        y = data.y[task][ids]
        with torch.autocast("cuda", dtype=data.dtype):
            logits = model(batch)
        if task == "score":
            loss = nn.functional.mse_loss(logits.sigmoid(), y, reduction="sum") / len(LABELS)
        else:
            loss = nn.functional.cross_entropy(logits, y, reduction="sum")
        scaler.scale(loss / len(example_ids)).backward()
        loss_sum += loss.detach()
    scaler.unscale_(optimizer)
    norm = nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"],
                                   error_if_nonfinite=not scaler.is_enabled())
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= previous_scale
    if updated:
        scheduler.step()
    return loss_sum, updated, norm


@torch.inference_mode()
def predict(model, data, indices, batch_size):
    model.eval()
    values = []
    started = perf_counter()
    for ids in batches(indices, batch_size):
        batch = model_input(data, ids)
        with torch.autocast("cuda", dtype=data.dtype):
            values.append(model.prediction(batch).cpu().numpy())
    output = np.concatenate(values)
    if (output.shape != (len(indices), len(LABELS)) or not np.isfinite(output).all()
            or np.any((output < 0) | (output > 1))):
        raise ValueError("Invalid numerical predictions from EuroBERT")
    return output, perf_counter() - started


def evaluate_predictions(task, data, indices, values):
    labels, ties = score_argmax(values) if task == "score" else decisions(values)
    report = {
        "gold_label_method": "score_argmax" if task == "score" else "direct_classifier",
        "label_metrics": evaluate_labels(data.rows, indices, labels),
        "predicted_maximum_ties": int(ties.sum()),
        "resolved_predicted_maximum_ties": int(ties[data.gold[indices] >= 0].sum()),
    }
    if task == "score":
        report["score_metrics"] = score_metrics(data.targets[indices], values)
    return report, labels, ties


def memory():
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def save_weights(model, destination):
    staged = destination.with_suffix(".tmp")
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, staged)
    staged.replace(destination)


def fit(task, encoder_lr, seed, data, config, directory, smoke=False):
    started = perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Predictor(data.model_dir, config, task, training=True).to(data.device)
    if hasattr(model.encoder, "lm_head") or not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Unexpected encoder trainability or vocabulary head")
    if not model.encoder.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing was not enabled")
    train_ids = [i for i in data.splits["train"] if task == "score" or data.gold[i] >= 0]
    val_ids = data.splits["validation"]
    actual_train_count, actual_val_count = len(train_ids), len(val_ids)
    sampler = random.Random(seed)
    if smoke:
        longest = max(train_ids, key=lambda i: data.raw_lengths[i])
        train_ids = sampler.sample([i for i in train_ids if i != longest], 96)
        train_ids.insert(0, longest)
        val_ids = sampler.sample([i for i in val_ids if data.gold[i] >= 0], 32)
        val_ids += sampler.sample([i for i in data.splits["validation"] if data.gold[i] < 0], 8)
    epochs = 1 if smoke else config["epochs"]
    planned_updates = epochs * math.ceil(len(train_ids) / config["effective_batch"])
    warmup = math.ceil(planned_updates * config["warmup_fraction"])
    optimizer = optimizer_for(model, config, encoder_lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, planned_updates)
    scaler = torch.amp.GradScaler("cuda", enabled=data.precision == "fp16")
    print(f"START {task} seed={seed} encoder_lr={encoder_lr:g} training_rows={len(train_ids)}",
          flush=True)
    best_quality, best_epoch, updates = math.inf, 0, 0
    curve, timings = [], []
    checkpoint = directory / "model.safetensors"
    directory.mkdir(parents=True)
    if smoke:
        tracked = (model.encoder.layers[0].self_attn.q_proj.weight, model.head[-1].weight)
        initial = [weight.detach().clone() for weight in tracked]
    for epoch in range(1, epochs + 1):
        start_epoch = perf_counter()
        if not smoke:
            sampler.shuffle(train_ids)
        model.train()
        total_loss = torch.zeros((), device=data.device)
        for group in batches(train_ids, config["effective_batch"]):
            began = perf_counter()
            loss, updated, norm = step(model, task, group, data, config, optimizer, scheduler, scaler)
            total_loss += loss
            updates += int(updated)
            if smoke:
                torch.cuda.synchronize()
                timings.append((len(group), perf_counter() - began))
                if not torch.isfinite(norm).item() or norm.item() <= 0:
                    raise RuntimeError("Smoke check expected a finite, nonzero gradient norm")
                print(f"SMOKE {task} examples={len(group)} grad_norm={norm.item():.5f} "
                      f"seconds={timings[-1][1]:.2f}", flush=True)
        train_loss = total_loss.item() / len(train_ids)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Nonfinite training loss for {task} at epoch {epoch}")
        values, prediction_time = predict(model, data, val_ids, config["eval_batch"])
        metrics, labels, ties = evaluate_predictions(task, data, val_ids, values)
        criterion = (metrics["score_metrics"]["macro_mse"] if task == "score"
                     else metrics["label_metrics"]["macro_f1"])
        quality = criterion if task == "score" else -criterion
        curve.append({"epoch": epoch, "train_loss": train_loss, "selection_metric": criterion,
                      "optimizer_updates": updates, "seconds": perf_counter() - start_epoch})
        print(f"EPOCH {task} seed={seed} lr={encoder_lr:g} epoch={epoch} "
              f"train_loss={train_loss:.6f} validation={criterion:.6f} "
              f"seconds={curve[-1]['seconds']:.2f}", flush=True)
        if quality < best_quality:
            best_quality, best_epoch = quality, epoch
            best_metrics = {
                **metrics, "best_epoch": epoch, "selection_metric": criterion,
                "eval_batch": config["eval_batch"], "prediction_seconds": prediction_time,
            }
            if not smoke:
                save_weights(model, checkpoint)
                write_json(directory / "validation_metrics.json", best_metrics)
                write_jsonl(directory / "validation_predictions.jsonl",
                            prediction_rows(data.rows, val_ids, task, values, labels, ties))
        write_json(directory / "curve.json", curve)
        if epoch - best_epoch >= config["patience"]:
            break
    result = {
        "task": task, "directory": directory.name, "seed": seed, "encoder_lr": encoder_lr,
        "hyperparameters": {"encoder_lr": encoder_lr, "head_lr": config["head_lr"],
                            "weight_decay": config["weight_decay"], "mlp": config["mlp"]},
        "criterion": "macro_mse" if task == "score" else "macro_f1",
        "best": best_metrics, "epochs": len(curve), "optimizer_updates": updates,
        "planned_updates": planned_updates, "warmup_updates": warmup,
        "encoder_parameters": sum(p.numel() for p in model.encoder.parameters()),
        "head_parameters": sum(p.numel() for p in model.head.parameters()),
        "train_rows": len(train_ids), "wall_seconds": perf_counter() - started,
        "optimizer": "fused_torch_AdamW", **memory(),
    }
    if smoke:
        if updates != planned_updates or any(torch.equal(w, old) for w, old in zip(tracked, initial)):
            raise RuntimeError("Smoke check expected full optimizer updates to encoder and head")
        full_times = [time for count, time in timings[1:] if count == config["effective_batch"]]
        seconds = median(full_times)
        result["smoke_updates"] = [{"examples": count, "seconds": time} for count, time in timings]
        result["estimated_epoch_seconds"] = (
            seconds * math.ceil(actual_train_count / config["effective_batch"])
            + prediction_time * actual_val_count / len(val_ids)
        )
    write_json(directory / "result.json", result)
    return result


def evaluation_summary(results_by_task):
    from statistics import mean, stdev

    summary = {}
    for task, results in results_by_task.items():
        method = "score_argmax" if task == "score" else "direct_classifier"
        values = [{key: result["label_metrics"][key]
                   for key in ("accuracy", "macro_f1", "candidate_set_accuracy")}
                  for result in results]
        aggregate = {}
        for key in values[0]:
            scores = [v[key] for v in values]
            aggregate[key] = {"mean": mean(scores) if scores[0] is not None else None,
                              "std": stdev(scores) if len(scores) > 1 and scores[0] is not None else None}
        summary[method] = {"aggregates": aggregate, "per_seed": [
            {"seed": result["seed"], **v} for result, v in zip(results, values)
        ]}
    return summary


def train(args, data, config, metadata):
    args.runs.mkdir(parents=True, exist_ok=False)
    write_json(args.runs / "experiment.json", metadata)
    print(json.dumps({"lengths_with_special_tokens": metadata["lengths_with_special_tokens"],
                      "hardware": metadata["hardware"]}), flush=True)
    if args.smoke:
        smoke_results = [fit(task, config["encoder_lrs"][1], config["selection_seed"], data, config,
                             args.runs / task, smoke=True) for task in ("score", "label")]
        write_json(args.runs / "summary.json", {"status": "smoke_passed", "tasks": smoke_results})
        return
    data.tokenizer.save_pretrained(args.runs / "tokenizer")
    state = {"status": "running", "tasks": {}}
    state_path = args.runs / "progress.json"
    write_json(state_path, state)
    started = perf_counter()
    try:
        for task in ("score", "label"):
            task_state = state["tasks"][task] = {"search": [], "selected": []}

            def fit_trial(name, seed, settings):
                searching = seed == config["selection_seed"]
                directory = args.runs / (f"p2-{task}-search-{name}" if searching else f"p2-{task}-{seed}")
                result = fit(task, settings["encoder_lr"], seed, data, settings, directory)
                task_state["search" if searching else "selected"].append(result)
                write_json(state_path, state)
                return result

            task_state.update(staged_search(
                config, "encoder_lr", config["encoder_lrs"], fit_trial,
                lambda run: run["best"]["selection_metric"], maximize=task == "label",
            ))
            write_json(state_path, state)
        val_ids = data.splits["validation"]
        resolved = int(np.count_nonzero(data.gold[val_ids] >= 0))
        state["validation_gold_label_comparison"] = {
            "resolved_rows": resolved, "tied_rows": len(val_ids) - resolved,
            **evaluation_summary({task: [{"seed": item["seed"], **item["best"]}
                                         for item in progress["selected"]]
                                  for task, progress in state["tasks"].items()}),
        }
        state["status"] = "complete"
        state["wall_seconds"] = perf_counter() - started
        write_json(state_path, state)
        print(f"COMPLETE Phase 2 in {state['wall_seconds']:.1f} seconds", flush=True)
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = f"{type(exc).__name__}: {exc}"
        write_json(state_path, state)
        raise


def test_selected(args, data, config, metadata):
    saved = json.loads((args.runs / "experiment.json").read_text())
    for key in ("config", "dataset_sha256", "manifest_sha256", "class_order", "model_files", "preprocessing"):
        if saved[key] != json.loads(json.dumps(metadata[key])):
            raise ValueError(f"Evaluation provenance mismatch for {key}")
    if metadata["hardware"]["precision"] != saved["hardware"]["precision"]:
        raise ValueError("Test extraction precision differs from validation precision")
    state = json.loads((args.runs / "progress.json").read_text())
    if state["status"] != "complete":
        raise ValueError("Finish validation selection before evaluating on the locked test set")
    indices = data.splits["test"]
    results = {}
    for task, task_state in state["tasks"].items():
        results[task] = []
        for run in task_state["selected"]:
            directory = args.runs / run["directory"]
            settings = {**config, **run.get("hyperparameters", {})}
            model = Predictor(data.model_dir, settings, task, training=False)
            model.load_state_dict(load_file(directory / "model.safetensors"))
            model.to(data.device)
            values, seconds = predict(model, data, indices, config["eval_batch"])
            del model
            report, labels, ties = evaluate_predictions(task, data, indices, values)
            report.update(seed=run["seed"], eval_batch=config["eval_batch"], prediction_seconds=seconds)
            results[task].append(report)
            write_json(directory / "test_metrics.json", report)
            write_jsonl(directory / "test_predictions.jsonl",
                        prediction_rows(data.rows, indices, task, values, labels, ties))
    write_json(args.runs / "test_summary.json", {
        "split": "test", "manifest_sha256": metadata["manifest_sha256"], "rows": len(indices),
        "tasks": results, "gold_label_comparison": evaluation_summary(results),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--runs", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    args.runs = args.runs or (RUNS.with_name("phase2-smoke") if args.smoke else RUNS)
    config = json.loads(args.config.read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 2 requires a CUDA GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    data, metadata = load_experiment(args, config)
    if args.evaluate_test:
        test_selected(args, data, config, metadata)
    else:
        train(args, data, config, metadata)


if __name__ == "__main__":
    main()
