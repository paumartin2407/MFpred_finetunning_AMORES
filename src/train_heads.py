"""Select Phase 1 heads on validation and save seed-specific predictors."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import joblib
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import DATASET, DATASET_SHA, LABELS, MANIFEST, PRIMARY, read_data, read_manifest, write_json
from src.extract_embeddings import CACHE, CONFIG, load_cache
from src.metrics import label_metrics, score_metrics

RUNS = Path("runs/phase1")


def mlp_head(width, settings):
    return nn.Sequential(nn.Linear(width, settings["hidden"]), nn.GELU(),
                         nn.Dropout(settings["dropout"]), nn.Linear(settings["hidden"], len(LABELS)))


def predict_head(model, family, task, embeddings):
    if family == "mlp":
        with torch.inference_mode():
            logits = model.eval()(torch.from_numpy(embeddings))
            return (logits.sigmoid() if task == "score" else logits.softmax(dim=1)).numpy()
    if task == "score":
        return np.clip(model.predict(embeddings), 0, 1)
    probabilities = np.zeros((len(embeddings), len(LABELS)))
    probabilities[:, model.classes_] = model.predict_proba(embeddings)
    return probabilities


def restore_head(directory, settings):
    if settings["family"] == "mlp":
        state = torch.load(directory / "head.pt", weights_only=True, map_location="cpu")
        model = mlp_head(state["0.weight"].shape[1], settings["parameters"])
        model.load_state_dict(state)
        return model.eval()
    return joblib.load(directory / "head.joblib")


def criterion(task, y, predicted):
    if task == "score":
        return score_metrics(y, predicted)["macro_mse"]
    return label_metrics(y, predicted.argmax(axis=1))["macro_f1"]


def fit_head(task, family, parameters, seed, x_train, y_train, x_val, y_val):
    started = perf_counter()
    info = {"family": family, "parameters": parameters, "seed": seed}
    if family == "linear":
        if task == "score":
            model = Ridge(alpha=parameters["alpha"], solver="cholesky").fit(x_train, y_train)
            info.update(solver="cholesky", optimizer_updates=0)
        else:
            model = LogisticRegression(C=parameters["C"], solver="lbfgs", max_iter=2000,
                                       random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x_train, y_train)
            info.update(solver="lbfgs", optimizer_iterations=int(model.n_iter_.max()))
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = mlp_head(x_train.shape[1], parameters)
        optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["lr"],
                                      weight_decay=parameters["weight_decay"])
        loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                            batch_size=parameters["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        loss_fn = nn.MSELoss() if task == "score" else nn.CrossEntropyLoss()
        curve = []
        best = float("inf")
        for epoch in range(1, parameters["epochs"] + 1):
            model.train()
            total = 0
            for x, y in loader:
                optimizer.zero_grad()
                output = model(x)
                loss = loss_fn(output.sigmoid() if task == "score" else output, y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(x)
            value = criterion(task, y_val, predict_head(model, family, task, x_val))
            curve.append({"epoch": epoch, "train_loss": total / len(x_train), "validation": value})
            quality = value if task == "score" else -value
            if quality < best:
                best, best_epoch = quality, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= parameters["patience"]:
                break
        model.load_state_dict(best_state)
        info.update(optimizer="AdamW", optimizer_updates=len(curve) * len(loader),
                    best_epoch=best_epoch, training_curve=curve)
    info["validation"] = criterion(task, y_val, predict_head(model, family, task, x_val))
    info["fit_seconds"] = perf_counter() - started
    return model, info


def train(args):
    if args.runs.exists():
        raise FileExistsError(f"{args.runs} already exists. Use a fresh --runs directory.")
    started = perf_counter()
    config = json.loads(args.config.read_text())
    rows = read_data(args.data)
    splits = read_manifest(rows, args.manifest)
    embeddings, cache = load_cache(args.cache, rows, config)
    manifest_hash = sha256(args.manifest.read_bytes()).hexdigest()
    if cache["manifest_sha256"] != manifest_hash:
        raise ValueError("Cache manifest mismatch")
    gold = np.array([LABELS.index(row["gold_label"]) if row["gold_label"] is not None else -1
                     for row in rows], dtype=np.int64)
    scores = np.array([row[PRIMARY] for row in rows], dtype=np.float64)
    train_rows = np.array([a["split"] == "train" for a in splits])
    val_rows = np.array([a["split"] == "validation" for a in splits])
    counts = Counter(gold[train_rows & (gold >= 0)])
    report = {
        "dataset_sha256": DATASET_SHA, "manifest_sha256": manifest_hash,
        "class_order": LABELS, "target": PRIMARY, "config": config, "cache": cache,
        "head_device": "cpu", "cpu_threads": args.threads, "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "scikit-learn", "numpy", "joblib",
                                              "scipy", "threadpoolctl")},
        "baselines": {"train_mean": scores[train_rows].mean(axis=0).tolist(),
                      "train_majority": int(max(sorted(counts), key=counts.get))},
        "tasks": {},
    }
    args.runs.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with TemporaryDirectory(dir=args.runs.parent) as temporary, threadpool_limits(args.threads):
        staged = Path(temporary) / "ready"
        mlp_only = config.get("head_family") == "mlp"
        for task, targets, candidates in (
            ("score", scores, [] if mlp_only else [{"alpha": alpha} for alpha in config["ridge_alphas"]]),
            ("label", gold, [] if mlp_only else [{"C": c} for c in config["logistic_cs"]]),
        ):
            eligible = targets >= 0 if task == "label" else np.ones(len(rows), dtype=bool)
            tr, va = train_rows & eligible, val_rows & eligible
            train_targets = targets[tr].astype(np.float32) if task == "score" else targets[tr]
            data = embeddings[tr], train_targets, embeddings[va], targets[va]
            grid = [("linear", settings) for settings in candidates]
            if mlp_only or args.include_mlp:
                grid.append(("mlp", config["mlp"]))
            trials = [fit_head(task, family, settings, config["debug_seed"], *data)[1]
                      for family, settings in grid]
            selected = min(trials, key=lambda t: t["validation"] if task == "score"
                           else -t["validation"])
            task_report = {"criterion": "macro_mse" if task == "score" else "macro_f1",
                           "trials": trials, "selected": selected, "repetitions": []}
            report["tasks"][task] = task_report
            for seed in config["seeds"]:
                model, info = fit_head(task, selected["family"], selected["parameters"], seed, *data)
                directory = staged / f"p1-{task}-{'annotation-trust' if task == 'score' else 'gold'}-{seed}"
                directory.mkdir(parents=True)
                family = selected["family"]
                if family == "mlp":
                    torch.save(model.state_dict(), directory / "head.pt")
                else:
                    joblib.dump(model, directory / "head.joblib")
                before = predict_head(model, family, task, embeddings[va])
                after = predict_head(restore_head(directory, info), family, task, embeddings[va])
                np.testing.assert_array_equal(before, after)
                info.update({
                    "task": task, "directory": directory.name, "labels": LABELS,
                    "dataset_sha256": DATASET_SHA, "manifest_sha256": manifest_hash,
                    "preprocessing": cache["preprocessing"], "snapshot_sha256": cache["snapshot_sha256"],
                    "embedding_archive_sha256": cache["archive_sha256"],
                    "extraction_precision": cache["hardware"]["precision"], "criterion": task_report["criterion"],
                    "versions": report["versions"], "target": PRIMARY if task == "score" else "gold_label",
                    "postprocessing": ("clip_to_[0,1]" if family == "linear" else "sigmoid")
                    if task == "score" else "softmax_then_argmax",
                })
                write_json(directory / "predictor.json", info)
                task_report["repetitions"].append(info)
        report["wall_seconds"] = perf_counter() - started
        write_json(staged / "selection.json", report)
        staged.rename(args.runs)
    for task, result in report["tasks"].items():
        selected = result["selected"]
        print(task, selected["family"], selected["parameters"], result["criterion"],
              selected["validation"])
    print(f"Selection and repetitions: {report['wall_seconds']:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--include-mlp", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    train(parser.parse_args())
