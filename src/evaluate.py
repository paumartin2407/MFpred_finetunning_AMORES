"""Evaluate saved Phase 1 predictors on validation or the explicitly requested test split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.data import DATASET, DATASET_SHA, LABELS, MANIFEST, PRIMARY, read_data, read_manifest, write_json, write_jsonl
from src.extract_embeddings import CACHE, CONFIG, load_cache
from src.metrics import decisions, evaluate_labels, score_argmax, score_metrics
from src.train_heads import RUNS, predict_head, restore_head


def prediction_rows(rows, indices, task, values, predicted, ties):
    for i, vector, label, tied in zip(indices, values, predicted, ties):
        row = rows[i]
        yield {
            "record_uid": row["record_uid"], "valid": True, "predicted_label": LABELS[label],
            "predicted_maximum_tie": bool(tied), "gold_label": row["gold_label"],
            "gold_label_status": row["gold_label_status"],
            "gold_label_candidates": row["gold_label_candidates"],
            **({"scores": vector.tolist(), "target": row[PRIMARY]} if task == "score"
               else {"probabilities": vector.tolist()}),
        }


def evaluate(args):
    started = perf_counter()
    config = json.loads(args.config.read_text())
    rows = read_data(args.data)
    assignments = read_manifest(rows, args.manifest)
    embeddings, cache = load_cache(args.cache, rows, config)
    selection = json.loads((args.runs / "selection.json").read_text())
    manifest_hash = sha256(args.manifest.read_bytes()).hexdigest()
    if (selection["config"] != config or selection["dataset_sha256"] != DATASET_SHA
            or cache != selection["cache"] or cache["manifest_sha256"] != manifest_hash
            or selection["manifest_sha256"] != manifest_hash):
        raise ValueError("Training, evaluation configuration, split, or embedding provenance mismatch")
    indices = np.array([i for i, a in enumerate(assignments) if a["split"] == args.split])
    target = np.array([rows[i][PRIMARY] for i in indices], dtype=np.float64)
    majority = selection["baselines"]["train_majority"]
    zero = np.zeros_like(target)
    average = np.broadcast_to(selection["baselines"]["train_mean"], target.shape)
    report = {
        "split": args.split, "rows": len(indices), "class_order": LABELS,
        "dataset_sha256": DATASET_SHA, "manifest_sha256": manifest_hash,
        "encoder_revision": config["revision"], "inference_batch": len(indices),
        "head_cpu_threads": selection["cpu_threads"], "score_argmax_tie_break": "smallest_class_index",
        "std_definition": "sample standard deviation across seeds",
        "baselines": {
            "zero": score_metrics(target, zero), "train_mean": score_metrics(target, average),
            "train_majority": {"prediction": LABELS[majority],
                               **evaluate_labels(rows, indices, np.full(len(indices), majority))},
        },
        "tasks": {},
    }
    torch.set_num_threads(selection["cpu_threads"])
    with threadpool_limits(selection["cpu_threads"]):
        for task, entry in selection["tasks"].items():
            repetitions = []
            for info in entry["repetitions"]:
                directory = args.runs / info["directory"]
                settings = json.loads((directory / "predictor.json").read_text())
                if settings != info:
                    raise ValueError(f"Predictor metadata mismatch in {directory}")
                head = restore_head(directory, settings)
                before = perf_counter()
                values = predict_head(head, settings["family"], task, embeddings[indices])
                duration = perf_counter() - before
                if (values.shape != target.shape or not np.isfinite(values).all()
                        or np.any((values < 0) | (values > 1))):
                    raise ValueError("Invalid numerical predictions")
                predicted, ties = score_argmax(values) if task == "score" else decisions(values)
                labels = evaluate_labels(rows, indices, predicted)
                resolved = np.array([rows[i]["gold_label_status"] == "resolved" for i in indices])
                metrics = {
                    "seed": info["seed"], "head_prediction_seconds": duration,
                    "predicted_maximum_ties": int(ties.sum()),
                    "resolved_predicted_maximum_ties": int(ties[resolved].sum()),
                    "label_metrics": labels,
                }
                if task == "score":
                    metrics["score_metrics"] = score_metrics(target, values)
                write_json(directory / f"{args.split}_metrics.json", metrics)
                write_jsonl(directory / f"{args.split}_predictions.jsonl",
                            prediction_rows(rows, indices, task, values, predicted, ties))
                repetitions.append(metrics)
            aggregates = {}
            names = {"label_metrics": ("macro_f1", "accuracy", "candidate_set_accuracy")}
            if task == "score":
                names["score_metrics"] = ("macro_mse", "macro_mae")
            for group, fields in names.items():
                for field in fields:
                    values = [r[group][field] for r in repetitions]
                    if values[0] is None:
                        aggregates[field] = {"mean": None, "std": None}
                    else:
                        aggregates[field] = {"mean": mean(values),
                                             "std": stdev(values) if len(values) > 1 else None}
            report["tasks"][task] = {"selected": entry["selected"], "repetitions": repetitions,
                                     "aggregates": aggregates}
    comparisons = {}
    for method, task in (("score_argmax", "score"), ("direct_classifier", "label")):
        entry = report["tasks"][task]
        comparisons[method] = {
            "aggregates": {metric: entry["aggregates"][metric]
                           for metric in ("macro_f1", "accuracy", "candidate_set_accuracy")},
            "per_seed": [
                {"seed": run["seed"], **{k: run["label_metrics"][k]
                                        for k in ("macro_f1", "accuracy", "candidate_set_accuracy")}}
                for run in entry["repetitions"]
            ],
        }
    resolved_count = sum(rows[i]["gold_label_status"] == "resolved" for i in indices)
    report["gold_label_comparison"] = {
        "resolved_rows": resolved_count, "tied_rows": len(indices) - resolved_count,
        **comparisons,
    }
    report["wall_seconds"] = perf_counter() - started
    output = args.report or args.runs / f"{args.split}_summary.json"
    write_json(output, report)
    print(f"{args.split}: {len(indices)} rows, report {output}")
    for task, entry in report["tasks"].items():
        print(task, entry["aggregates"])
    print(f"Evaluation: {report['wall_seconds']:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--report", type=Path)
    evaluate(parser.parse_args())
