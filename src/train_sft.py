"""Train, resume, and evaluate the Phase 3 Qwen QLoRA adapters."""
import argparse
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev
from time import perf_counter

from datasets import Dataset
from huggingface_hub import snapshot_download
import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback,
    GenerationConfig, TrainerCallback, set_seed,
)
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from src.data import DATASET, DATASET_SHA, LABELS, MANIFEST, PRIMARY, read_data, read_manifest, write_json, write_jsonl
from src.extract_embeddings import file_sha256
from src.metrics import evaluate_labels, score_argmax, score_metrics
from src.search import staged_search
from src.sft_data import PROMPT_REVISION, SYSTEM, TASK_INSTRUCTIONS, parse_prediction, prompt_for, training_example

CONFIG = Path("configs/phase3.json")
MODEL_DIR = Path("cache/models/qwen3-4b")
RUNS = Path("runs/phase3")
TASKS = ("score", "label")
PREPROCESSING_FILES = ("config.json", "generation_config.json", "tokenizer.json",
                       "tokenizer_config.json", "model.safetensors.index.json")


def model_directory(config, supplied, prepare_only):
    if supplied is not None:
        return supplied
    files = ("tokenizer.json", "tokenizer_config.json") if prepare_only else PREPROCESSING_FILES
    if all((MODEL_DIR / file).is_file() for file in files):
        if prepare_only or len(list(MODEL_DIR.glob("model-*.safetensors"))) == 3:
            return MODEL_DIR
    patterns = list(files) if prepare_only else [*files, "model-*.safetensors"]
    return Path(snapshot_download(config["model"], revision=config["revision"], allow_patterns=patterns))


def make_dataset(rows, indices, prepared, task, tokenizer, config):
    results = [training_example(tokenizer, prepared[i][0], task, prepared[i][1], rows[i], config)
               for i in indices]
    dataset = Dataset.from_list(results)
    return dataset, [len(x["input_ids"]) for x in results]


def prepare(rows, splits, tokenizer, config):
    result = {}
    for task in TASKS:
        prompts = [prompt_for(tokenizer, row["text"], task, config) for row in rows]
        summary = {}
        for name, ids in {"all": list(range(len(rows))), **splits}.items():
            lengths = [prompts[i][2] for i in ids]
            shortened = sum(len(prompts[i][1]) < prompts[i][2] for i in ids)
            summary[name] = {
                "rows": len(ids), "original_prompt_median": float(np.median(lengths)),
                "original_prompt_p95": float(np.percentile(lengths, 95)),
                "original_prompt_max": max(lengths), "shortened_comments": shortened,
                "truncation_rate": shortened / len(ids),
            }
        result[task] = (prompts, summary)
    return result


def load_model(model_dir, dtype, config, adapter=None, *, base_only=False):
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, dtype=dtype,
        attn_implementation="sdpa", device_map={"": torch.cuda.current_device()},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
    )
    if not model.is_loaded_in_4bit or any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("Expected a 4-bit model entirely on CUDA")
    model.config.use_cache = False
    # Use the same base dtypes for adapter training and later evaluation.
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=adapter is None and not base_only,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if base_only:
        return model.eval()
    if adapter is not None:
        return PeftModel.from_pretrained(model, adapter).eval()
    model = get_peft_model(model, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    ))
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".lora_" not in name for name in trainable):
        raise RuntimeError("Expected only LoRA weights to be trainable")
    if not model.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing was not enabled")
    return model


@torch.inference_mode()
def generate(model, tokenizer, task, prompts, indices, config, dtype, *, checkpoint=None):
    was_training = model.training
    model.eval()
    outputs = []
    generated_tokens = 0
    prior_seconds = 0.0
    if checkpoint is not None and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        outputs, generated_tokens, prior_seconds = (saved[k] for k in ("outputs", "tokens", "seconds"))
        if len(outputs) > len(indices) or (len(outputs) != len(indices)
                                           and len(outputs) % config["eval_batch"]):
            raise ValueError(f"Generation checkpoint does not align with evaluation batches in {checkpoint}")
    device = model.device
    started = perf_counter()
    gen = GenerationConfig(
        do_sample=False, max_new_tokens=config["generation_tokens"][task],
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    try:
        for start in range(len(outputs), len(indices), config["eval_batch"]):
            group = indices[start:start + config["eval_batch"]]
            items = [prompts[i][1] for i in group]
            width = max(map(len, items))
            input_ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(x)) + x for x in items],
                                     device=device)
            attention = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in items],
                                     device=device)
            # k-bit preparation upcasts the tied output projection to FP32.
            with torch.autocast("cuda", dtype=dtype):
                suffixes = model.generate(
                    input_ids=input_ids, attention_mask=attention, generation_config=gen,
                    use_model_defaults=False, do_sample=False,
                )[:, width:].tolist()
            for suffix in suffixes:
                if tokenizer.eos_token_id in suffix:
                    stop = suffix.index(tokenizer.eos_token_id)
                    generated_tokens += stop + 1
                    suffix = suffix[:stop]
                else:
                    generated_tokens += len(suffix)
                outputs.append(tokenizer.decode(suffix, skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False))
            if checkpoint is not None:
                seconds = prior_seconds + perf_counter() - started
                staged = checkpoint.with_suffix(".tmp")
                write_json(staged, {"outputs": outputs, "tokens": generated_tokens, "seconds": seconds})
                staged.replace(checkpoint)
                if (start // config["eval_batch"] + 1) % 25 == 0 or len(outputs) == len(indices):
                    print(f"GENERATE {task} {len(outputs)}/{len(indices)} seconds={seconds:.1f}", flush=True)
    finally:
        model.train(was_training)
    return outputs, prior_seconds + perf_counter() - started, generated_tokens


def assess(rows, indices, outputs, task, train_mean):
    if len(indices) != len(outputs):
        raise ValueError("Generated outputs do not match evaluation rows")
    parsed = [parse_prediction(text, task) for text in outputs]
    valid = np.array([x is not None for x in parsed])
    report = {"rows": len(indices), "valid_rows": int(valid.sum()), "validity": float(valid.mean())}
    if task == "score":
        raw_scores = np.asarray([x if x is not None else [np.nan] * len(LABELS) for x in parsed])
        predictions, ties = score_argmax(raw_scores, valid=valid)
        target = np.array([rows[i][PRIMARY] for i in indices])
        report["score_metrics_valid"] = score_metrics(target[valid], raw_scores[valid]) if valid.any() else None
        report["score_metrics_fallback"] = score_metrics(target, np.where(valid[:, None], raw_scores, train_mean))
        report["score_baselines"] = {"zero": score_metrics(target, np.zeros_like(target)),
                                     "train_mean": score_metrics(target, np.broadcast_to(train_mean, target.shape))}
    else:
        predictions = np.array([x if x is not None else -1 for x in parsed])
        ties = np.zeros(len(indices), dtype=bool)
    report["label_metrics"] = evaluate_labels(rows, indices, predictions)
    report["predicted_maximum_ties"] = int(ties.sum())
    records = []
    for i, output, value, ok, pred, tie in zip(indices, outputs, parsed, valid, predictions, ties):
        row = rows[i]
        records.append({
            "record_uid": row["record_uid"], "raw_output": output, "valid": bool(ok),
            "predicted_label": LABELS[pred] if pred >= 0 else None, "predicted_maximum_tie": bool(tie),
            "gold_label": row["gold_label"], "gold_label_status": row["gold_label_status"],
            "gold_label_candidates": row["gold_label_candidates"],
            **({"scores": value, "target": row[PRIMARY]} if task == "score" else {}),
        })
    return report, records


class GeneratedEvaluationTrainer(SFTTrainer):
    def __init__(self, *, generated_eval, **kwargs):
        self.generated_eval = generated_eval
        super().__init__(**kwargs)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        report, predictions = self.generated_eval(self.model)
        path = Path(self.args.output_dir) / "validation" / f"step-{self.state.global_step}"
        write_json(path / "metrics.json", report)
        write_jsonl(path / "predictions.jsonl", predictions)
        labels = report["label_metrics"]
        metrics = {"validity": report["validity"], "macro_f1": labels["macro_f1"],
                   "accuracy": labels["accuracy"]}
        if "score_metrics_fallback" in report:
            metrics["macro_mse_fallback"] = report["score_metrics_fallback"]["macro_mse"]
        namespaced = {f"{metric_key_prefix}_{key}": value for key, value in metrics.items()}
        self.log(namespaced)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, namespaced)
        return namespaced


class SmokeGradients(TrainerCallback):
    verified = False

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if self.verified:
            return
        grads = [param.grad for param in model.parameters() if param.requires_grad and param.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads):
            raise RuntimeError("Smoke training produced missing or non-finite LoRA gradients")
        if not any(torch.count_nonzero(g).item() for g in grads):
            raise RuntimeError("Smoke training produced zero LoRA gradients")
        self.verified = True


def resume_checkpoint(directory):
    state_files = ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                   "scheduler.pt", "trainer_state.json", "rng_state.pth")
    checkpoints = [p for p in directory.glob("checkpoint-*")
                   if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
    complete = [p for p in checkpoints if all((p / name).is_file() for name in state_files)]
    if checkpoints and not complete:
        raise RuntimeError(f"No complete resume checkpoint in {directory}")
    return str(max(complete, key=lambda p: int(p.name.removeprefix("checkpoint-")))) if complete else None


def run_fit(task, seed, directory, examples, validation_prompts, evaluate_generated, tokenizer,
            model_dir, config, dtype, smoke, resume):
    hyperparameters = {key: config[key] for key in (
        "learning_rate", "lora_rank", "lora_alpha", "lora_dropout",
    )}
    if (directory / "result.json").exists():
        if not resume:
            raise FileExistsError(f"Completed run already exists at {directory}")
        result = json.loads((directory / "result.json").read_text())
        if result.get("hyperparameters", hyperparameters) != hyperparameters:
            raise ValueError(f"Saved trial hyperparameters differ in {directory}")
        return {"directory": directory.name, "hyperparameters": hyperparameters, **result}

    checkpoint = resume_checkpoint(directory) if resume else None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    model = load_model(model_dir, dtype, config)
    gradient_probe = SmokeGradients() if smoke else None
    callbacks = [EarlyStoppingCallback(early_stopping_patience=config["patience"])]
    if smoke:
        callbacks.append(gradient_probe)
    trainable, total = model.get_nb_trainable_parameters()
    adapted_modules = sum(hasattr(module, "lora_A") for module in model.modules())
    metric = "macro_mse_fallback" if task == "score" else "macro_f1"
    trainer = GeneratedEvaluationTrainer(
        generated_eval=evaluate_generated,
        model=model, processing_class=tokenizer, train_dataset=examples,
        eval_dataset=validation_prompts,
        data_collator=DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id,
                                                     completion_only_loss=True),
        callbacks=callbacks,
        args=SFTConfig(
            output_dir=str(directory), dataset_kwargs={"skip_prepare_dataset": True},
            max_length=config["max_length"], completion_only_loss=True, packing=False,
            per_device_train_batch_size=config["microbatch"],
            gradient_accumulation_steps=config["gradient_accumulation"],
            per_device_eval_batch_size=config["eval_batch"],
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
            learning_rate=config["learning_rate"], optim="paged_adamw_8bit",
            lr_scheduler_type="linear", warmup_ratio=config["warmup_ratio"],
            weight_decay=config["weight_decay"], max_grad_norm=config["gradient_clip"],
            num_train_epochs=1 if smoke else config["epochs"],
            seed=seed, data_seed=seed, report_to="none", remove_unused_columns=False,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model=metric,
            greater_is_better=task == "label",
            logging_steps=1 if smoke else 10, save_only_model=False,
            restore_callback_states_from_checkpoint=True, disable_tqdm=True,
        ),
    )
    print(f"START {task} seed={seed} {hyperparameters} rows={len(examples)} trainable={trainable:,} "
          f"adapted_modules={adapted_modules} resume={bool(checkpoint)}", flush=True)
    started = perf_counter()
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    wall = perf_counter() - started
    if smoke and (not gradient_probe.verified or trainer.state.global_step < 2
                  or not math.isfinite(train_result.training_loss)):
        raise RuntimeError("Smoke training did not complete multiple finite optimizer updates")
    trainer.save_model(str(directory / "adapter"))
    best_step = Path(trainer.state.best_model_checkpoint).name.removeprefix("checkpoint-")
    best_dir = directory / "validation" / f"step-{best_step}"
    result = {
        "task": task, "target": PRIMARY if task == "score" else "gold_label",
        "seed": seed, "train_rows": len(examples),
        "directory": directory.name, "hyperparameters": hyperparameters,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_step": best_dir.name, "criterion": metric,
        "optimizer": "paged_adamw_8bit", "optimizer_updates": trainer.state.global_step,
        "wall_seconds": wall, "trainable_parameters": trainable, "total_parameters": total,
        "adapted_modules": adapted_modules,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "validation": json.loads((best_dir / "metrics.json").read_text()),
        "training_history": trainer.state.log_history,
    }
    staged = directory / "result.tmp"
    write_json(staged, result)
    staged.replace(directory / "result.json")
    return result


def summarize(results):
    result = {}
    for task, runs in results.items():
        method = "score_argmax" if task == "score" else "direct_classifier"
        per_seed = []
        for seed, report in runs:
            value = {"seed": seed, "validity": report["validity"],
                     **{name: report["label_metrics"][name]
                        for name in ("accuracy", "macro_f1", "candidate_set_accuracy")}}
            if task == "score":
                value.update(macro_mse_fallback=report["score_metrics_fallback"]["macro_mse"],
                             macro_mae_fallback=report["score_metrics_fallback"]["macro_mae"])
            per_seed.append(value)
        totals = {}
        for key in per_seed[0].keys() - {"seed"}:
            values = [line[key] for line in per_seed if line[key] is not None]
            totals[key] = {"mean": mean(values) if values else None,
                           "std": stdev(values) if len(values) > 1 else None}
        result[method] = {"per_seed": per_seed, "aggregates": totals}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--runs", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--evaluate-test", action="store_true")
    mode.add_argument("--evaluate-base", action="store_true", help="Evaluate the untuned model on validation")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.runs is None:
        suffix = "-smoke" if args.smoke else "-base" if args.evaluate_base else ""
        args.runs = RUNS.with_name(RUNS.name + suffix)
    config = json.loads(args.config.read_text())
    search_enabled = "learning_rates" in config or "search_followups" in config
    if not args.prepare_only and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Run Phase 3 on one visible CUDA GPU. Select one with CUDA_VISIBLE_DEVICES.")
    torch.set_num_threads(4)
    model_dir = model_directory(config, args.model_dir, args.prepare_only)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    rows = read_data(args.data)
    manifest = read_manifest(rows, args.manifest)
    splits = {split: [i for i, item in enumerate(manifest) if item["split"] == split]
              for split in ("train", "validation", "test")}
    prepared = prepare(rows, splits, tokenizer, config)
    train_ids = {"score": splits["train"],
                 "label": [i for i in splits["train"] if rows[i]["gold_label_status"] == "resolved"]}
    train_mean = np.mean([rows[i][PRIMARY] for i in splits["train"]], axis=0)
    train_examples = {}
    profile = {}
    for task, (prompts, stats) in prepared.items():
        profile[task] = {"prompts": stats}
        if args.evaluate_base:
            continue
        ids = train_ids[task]
        if args.smoke:
            longest = max(ids, key=lambda i: len(prompts[i][1]))
            selection_seed = config.get("selection_seed", config["seeds"][0])
            ids = [longest] + random.Random(selection_seed).sample([i for i in ids if i != longest], 32)
        dataset, lengths = make_dataset(rows, ids, prompts, task, tokenizer, config)
        train_examples[task] = dataset
        profile[task]["supervised_length"] = {
            "rows": len(lengths), "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)), "max": max(lengths),
        }
    print(json.dumps(profile, ensure_ascii=False), flush=True)
    if args.prepare_only:
        if args.runs != RUNS:
            write_json(args.runs / "token_profile.json", profile)
        return

    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    props = torch.cuda.get_device_properties(0)
    metadata = {
        "config": config, "dataset_sha256": DATASET_SHA,
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "class_order": list(LABELS), "length_profile": profile,
        "prompt": {"revision": PROMPT_REVISION, "system": SYSTEM, "instructions": TASK_INSTRUCTIONS,
                   "chat_template": tokenizer.chat_template},
        "base_preprocessing_sha256": {name: file_sha256(model_dir / name) for name in PREPROCESSING_FILES},
        "hardware": {"gpu": props.name, "vram_mib": props.total_memory / 2**20, "precision": precision,
                     "cuda": torch.version.cuda},
        "versions": {name: version(name) for name in ("torch", "transformers", "accelerate", "trl",
                                                      "peft", "bitsandbytes", "datasets", "tokenizers")},
        "smoke": args.smoke,
    }
    if args.evaluate_base:
        metadata["model_variant"] = "untuned_base"
    experiment = args.runs / "experiment.json"
    resuming_base = args.evaluate_base and experiment.is_file()
    if args.resume or args.evaluate_test or resuming_base:
        saved = json.loads(experiment.read_text())
        provenance_keys = ("config", "dataset_sha256", "manifest_sha256", "class_order", "prompt",
                           "base_preprocessing_sha256", "versions", "smoke")
        if any(saved[key] != metadata[key] for key in provenance_keys):
            raise ValueError("Saved run provenance differs from the requested run")
        if saved["hardware"]["precision"] != precision:
            raise ValueError("Saved run precision differs from this GPU's selected precision")
        if resuming_base and saved.get("model_variant") != metadata["model_variant"]:
            raise ValueError("Choose an output directory for an untuned base run")
    else:
        args.runs.mkdir(parents=True, exist_ok=False)
        write_json(experiment, metadata)
        tokenizer.save_pretrained(args.runs / "tokenizer")

    partition = "test" if args.evaluate_test else "validation"
    ids = splits[partition]
    selected_for_test = {}
    if args.evaluate_test:
        summary_path = args.runs / "summary.json"
        if not summary_path.is_file():
            raise ValueError("Finish Phase 3 validation selection before running locked test evaluation")
        validation_summary = json.loads(summary_path.read_text())
        selected_for_test = validation_summary.get("selected_fits", {})
    if args.smoke:
        rng = random.Random(config.get("selection_seed", config["seeds"][0]))
        ids = (rng.sample([i for i in ids if rows[i]["gold_label_status"] == "resolved"], 8)
               + rng.sample([i for i in ids if rows[i]["gold_label_status"] == "tie"], 4))
    result_by_task = {task: [] for task in TASKS}
    searches, selected_fits = {}, {}
    started = perf_counter()
    if args.evaluate_base:
        torch.cuda.reset_peak_memory_stats()
        base_model = load_model(model_dir, dtype, config, base_only=True)
    for task in (reversed(TASKS) if args.evaluate_base else TASKS):
        prompts = prepared[task][0]
        task_dir = args.runs / task

        def evaluate_generated(model):
            outputs, seconds, token_count = generate(model, tokenizer, task, prompts, ids, config, dtype,
                                                      checkpoint=(task_dir / "generation.json"
                                                                  if args.evaluate_base else None))
            metrics, records = assess(rows, ids, outputs, task, train_mean)
            metrics.update(generation_seconds=seconds, generation_tokens=token_count,
                           inference_batch=config["eval_batch"])
            return metrics, records

        if args.evaluate_base:
            metrics_path = task_dir / "validation_metrics.json"
            predictions_path = task_dir / "validation_predictions.jsonl"
            if metrics_path.is_file() and predictions_path.is_file():
                print(f"Reusing completed base {task} evaluation", flush=True)
                result_by_task[task].append((None, json.loads(metrics_path.read_text())))
                continue
            before = perf_counter()
            metrics, records = evaluate_generated(base_model)
            result_by_task[task].append((None, metrics))
            write_jsonl(predictions_path, records)
            write_json(metrics_path, metrics)
            print(f"BASE {task} validity={metrics['validity']:.4f} "
                  f"macro_f1={metrics['label_metrics']['macro_f1']:.4f} "
                  f"seconds={perf_counter() - before:.1f}", flush=True)
            continue

        if args.evaluate_test:
            runs = selected_for_test.get(task, [
                {"seed": seed, "directory": f"p3-{task}-{seed}"} for seed in config["seeds"]
            ])
            for run in runs:
                directory = args.runs / run["directory"]
                model = load_model(model_dir, dtype, config, adapter=directory / "adapter")
                metrics, records = evaluate_generated(model)
                write_json(directory / "test_metrics.json", metrics)
                write_jsonl(directory / "test_predictions.jsonl", records)
                result_by_task[task].append((run["seed"], metrics))
                del model
                gc.collect()
                torch.cuda.empty_cache()
            continue

        validation_prompts = Dataset.from_dict({"input_ids": [prompts[i][1] for i in ids]})
        selection_seed = config.get("selection_seed", config["seeds"][0])

        def fit_trial(name, seed, settings):
            run_name = (f"p3-{task}-search-{name}" if search_enabled and seed == selection_seed and not args.smoke
                        else f"p3-{task}-{seed}")
            fit = run_fit(task, seed, args.runs / run_name, train_examples[task], validation_prompts,
                          evaluate_generated, tokenizer, model_dir, settings, dtype, args.smoke, args.resume)
            gc.collect()
            torch.cuda.empty_cache()
            return fit

        if args.smoke:
            selected = [fit_trial("smoke", selection_seed, config)]
        elif not search_enabled:
            selected = [fit_trial("baseline", seed, config) for seed in config["seeds"]]
        else:
            def validation_value(run):
                report = run["validation"]
                return (report["score_metrics_fallback"]["macro_mse"] if task == "score"
                        else report["label_metrics"]["macro_f1"])

            search = staged_search(
                config, "learning_rate", config.get("learning_rates", [config["learning_rate"]]),
                fit_trial, validation_value, maximize=task == "label",
            )
            searches[task] = {"winner": search["winner"], "candidates": search["search"]}
            selected = search["selected"]
        selected_fits[task] = [{key: fit[key] for key in ("seed", "directory", "hyperparameters")}
                               for fit in selected]
        result_by_task[task] = [(fit["seed"], fit["validation"]) for fit in selected]

    resolved = sum(rows[i]["gold_label_status"] == "resolved" for i in ids)
    summary = {
        "split": partition, "resolved_rows": resolved, "tied_rows": len(ids) - resolved,
        "gold_label_comparison": summarize(result_by_task),
        "wall_seconds": perf_counter() - started,
        "runs": {task: [{"seed": seed, **result} for seed, result in runs]
                 for task, runs in result_by_task.items()},
    }
    if args.evaluate_base:
        summary.update(model_variant="untuned_base",
                       dataset_sha256=metadata["dataset_sha256"],
                       manifest_sha256=metadata["manifest_sha256"],
                       hardware=metadata["hardware"],
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    elif not args.evaluate_test:
        summary.update(search=searches, selected_fits=selected_fits)
    write_json(args.runs / ("test_summary.json" if args.evaluate_test else "summary.json"), summary)
    print(json.dumps({"status": "complete", "wall_seconds": summary["wall_seconds"],
                      "gold_label_comparison": summary["gold_label_comparison"]}), flush=True)


if __name__ == "__main__":
    main()
