# AMOR moral prediction: implementation guide

Prepared: 26 November 2026.

## 1. Scope and experiment matrix

Compare three model families for two separate tasks: predict a ten-dimensional confidence-adjusted support vector, and predict a single derived gold category from Spanish comment text. Run phases 1 and 2 on an 8 GB GPU and phase 3 on a 16 GB GPU. Hardware configurations below are starting targets, not measured memory guarantees.

| Phase | Primary model | Adaptation | Hardware | Score experiment | Gold-label experiment |
|---|---|---|---|---|---|
| 1 | `intfloat/multilingual-e5-base` | Frozen embeddings; train small heads | 8 GB; heads can use CPU | P1-score | P1-label |
| 2 | `EuroBERT/EuroBERT-210m` | Full encoder fine-tuning plus head | 8 GB | P2-score | P2-label |
| 3 | `Qwen/Qwen3-4B-Instruct-2507` | Supervised instruction tuning with 4-bit QLoRA | 16 GB | P3-score | P3-label |

The six experiments above are primary. Start each task from its original pretrained checkpoint; phases are comparisons, not sequential training of one model. Use `moral_vector_annotation_trust` as the primary vector target. Repeating score experiments with `moral_vector_annotator_mean_trust` is a separate target-construction ablation.

Optional extensions, after primary results: frozen EuroBERT-210m for a controlled frozen-versus-adapted comparison; `Qwen/Qwen3-Embedding-0.6B` as an alternative phase-1 representation; EuroBERT-610m with adapters as a capacity experiment. Do not include these in the initial tuning budget.

## 2. Dataset contract

### 2.1 Files and provenance

Input: `AMOR-Corpus_V2-global-enriched.jsonl`, supplied alongside this guide. Definitions: `AMOR-Corpus_V2-global-enriched.metadata.json`.

The enriched file preserves all records, ordering, and original fields from the [AMOR V2 global JSONL](https://zenodo.org/records/17045203). Each nonblank line is a complete JSON object.

| Property | Value before any data audit or deduplication |
|---|---:|
| Records | 3,068 |
| Distinct Reddit comment IDs | 3,062 |
| Records with a unique gold label | 2,756 |
| Records with unresolved gold ties | 312 |
| Vector dimensions | 10 |
| File size | 5,527,663 bytes |

SHA-256 of this enriched file:

```text
8882d3416908fa46cadb011d1fc6e14ada9adc5c4cd142a1342dc2c4c9936d06
```

Some repeated comment IDs have different texts. Never deduplicate by ID alone. Counts above describe supplied records, not independently verified unique comments.

### 2.2 Original and added fields

| Field | Meaning and use |
|---|---|
| `Corpus` | Corpus identifier, `AMOR` |
| `reddit_comment_id` | Source comment identifier; not guaranteed unique in this export |
| `subreddit`, `author`, `date` | Source metadata; not predictor inputs |
| `reddit_entry` | Reddit post identifier; used to group discussion threads when splitting |
| `reddit_father_comment_id` | Parent comment/post identifier |
| `text` | The only source-content input to the models |
| `annotators` | Individual judgments, each with `annotator` and an `annotation` list containing `moral`, `polarity`, and `trust` |
| `moral_vector_labels` | Ordered category names for both vectors |
| `moral_vector_annotator_mean_trust` | Original method: weighted agreement using each annotator's mean trust |
| `moral_vector_annotation_trust` | New method: direct confidence-adjusted support per category |
| `gold_label` | Unique category under the new method, or JSON `null` if tied |
| `gold_label_candidates` | Surviving candidates after weighted support and raw-count tie-breaking |
| `gold_label_status` | `resolved` or `tie` |

Use this exact vector order and class-index mapping:

```text
0 care/attention
1 equality/equity
2 Proportionality
3 Loyalty
4 Authority
5 Purity
6 Freedom
7 Honor
8 Property
9 none
```

`none` means Non-moral. Preserve the dataset identifiers and capitalization in machine-readable outputs. Polarity is ignored for the ten-dimensional targets. An explicit `none` contributes to Non-moral; an omitted foundation is not a Non-moral vote. Different annotators can assign moral categories and Non-moral to the same text.

### 2.3 Vector definitions

Let N be the number of annotators for a comment, I(a,k) indicate that annotator a selected category k, and confidence weights be low=1, medium=2, high=3. In the supplied global file, each annotator selects each category at most once.

**Original vector: annotator-mean-trust weighted agreement.**

```text
w_a = mean confidence weight across all entries selected by annotator a
v_original[k] = sum_a(w_a * I(a,k)) / sum_a(w_a)
```

This averages trust within an annotator's assessment, including explicit `none`, and transfers that average to all presence/absence decisions.

**Primary vector: direct annotation-trust support.**

```text
S[k] = sum_a(I(a,k) * confidence_weight(a,k))
v_primary[k] = S[k] / (3 * N)
```

Each selected category retains its own trust. A missing selection contributes zero. All-high unanimous selections score 1; all-medium unanimous selections score 2/3. Scores are bounded but do not have to sum to one. They combine selection frequency and confidence, not calibrated probabilities of objective moral presence.

The old 0.25–0.75 ambiguity rule is not applicable as a disagreement measure for the primary vector. Retain raw frequency if consensus analysis is needed.

### 2.4 Gold-label rule

1. Select categories with the largest S[k], equivalently the largest primary-vector component.
2. Among those categories, prefer the largest raw annotator selection count.
3. Preserve any remaining tie: `gold_label=null`, candidates retained. There is no polarity tie-break.

The vector alone cannot recover a raw-count tie-break. Use the provided gold label during classification training; do not regenerate it with a plain vector `argmax`. A predicted vector can still yield an argmax decision for evaluation against uniquely resolved gold labels.

## 3. Shared data preparation and splits

1. Validate the checksum, schema, finite vector values in [0,1], category order, gold/candidate consistency, and nonempty annotation lists. Verify supplied vector calculations on a sample or all records.
2. Assign a stable internal `record_uid`, for example source checksum plus one-based source line. Keep it outside model inputs.
3. Audit repeated IDs, exact duplicate records, and repeated texts. Group them together for splitting. Initially retain supplied records; any later duplicate-removal policy must be documented and applied identically across all phases, with revised counts.
4. Construct leakage groups as connected components joining records that share a nonempty Reddit post ID, a repeated comment ID, or an exact normalized text. Normalize text only for duplicate detection, for example Unicode NFC plus whitespace normalization; do not strip negation or punctuation. Inspect unusually large components.
5. Reserve approximately 20% of records as a locked grouped test set. Split the remaining development portion 80:20 into training and validation: approximately 64%/16%/20% overall. Group sizes mean exact ratios are not guaranteed.
6. Use seed 42 for split construction. Seek reasonable class coverage using training/validation label summaries; never split a component to achieve balance. Document classes with inadequate support.
7. Save one split manifest and reuse it for all phases. Score tasks use all eligible rows in each partition; primary gold-label tasks use only rows with `gold_label_status=resolved` within those same partitions. Tied rows form a separate evaluation subset.

Keep Spanish text in its original form. Do not translate, lowercase by default, remove accents, or remove stopwords. Metadata, original judgments, target vectors, and gold labels must never appear as input features. Fixed task instructions are allowed for the LLM.

Count tokenizer lengths for each backbone before choosing limits. Report truncation rates separately for each model. Token budgets are not directly equivalent across tokenizers; document visible-text differences and consider a matched-text sensitivity experiment if truncation is substantial.

## 4. Training objectives

### 4.1 Primary score objective

Target: ten floats from `moral_vector_annotation_trust`.

For numerical heads, use ten independent sigmoids and equally weighted mean squared error:

```text
prediction = sigmoid(head(representation))
loss = mean_over_examples_and_10_categories((prediction - target)^2)
```

Do not use softmax, normalize targets to sum to one, or enforce mutual exclusion between Non-moral and foundations. No extra confidence weighting of the loss is needed initially: confidence already contributes to the target. Class-weighted losses are optional ablations because they change the optimization objective.

A ridge-regression baseline may predict outside [0,1]; clip at inference and evaluate the clipped outputs, explicitly recording this postprocessing.

### 4.2 Gold-label objective

For numerical classifiers, use ten logits and ordinary multiclass cross-entropy. Keep the full fixed class mapping, even if a rare category is absent from a small subset. For generative classification, use answer-token cross-entropy on the category identifier.

Do not train on null gold labels in the primary classification experiment. Do not arbitrarily choose a winner for ties. A tie-aware training extension requires a separately specified objective.

### 4.3 Gold-label prediction from the score model

In each phase, convert the predicted ten-dimensional support vector to a single category by taking the index of its highest score in the fixed category order. Compare this prediction with the dedicated gold-label classifier on the same validation records and, after selection, on the same locked test records. This evaluation uses the existing score model and requires no additional head or training run.

| Phase | Source of scores for argmax | Direct comparison |
|---|---|---|
| 1 | Frozen E5 score head | Frozen E5 label head |
| 2 | Fine-tuned EuroBERT score head | Fine-tuned EuroBERT label head |
| 3 | Strictly parsed ten-score Qwen completion | Qwen label completion |

Keep model selection on the primary task criteria. Score models are selected by validation macro-MSE, and label models by validation macro-F1. Evaluate the score model's argmax from its predicted vector and use the supplied gold label as the reference. Compute regression errors only from the score model's support predictions.

## 5. Phase 1 — frozen sentence embeddings, 8 GB GPU

### Model and technique

Use [multilingual E5-base](https://huggingface.co/intfloat/multilingual-e5-base), approximately 278M parameters. It is trained for text embeddings; use its documented pooling and prefix conventions. For feature-based prediction, prepend `query: ` to each comment. Its card documents this convention for classification features.

There is no encoder fine-tuning in this phase. Extract embeddings in evaluation mode with gradient tracking disabled and cache them by record UID. It is safe to cache frozen embeddings for all splits, but fit all learned preprocessing and heads on training rows only.

### Aimed configuration

| Component | Configuration |
|---|---|
| Encoder execution | One 8 GB GPU; mixed precision if supported |
| Maximum length | 256 tokens initially, including prefix and special tokens |
| Extraction batch | Start at 8; increase only after measuring peak memory |
| Pooling | Attention-mask-aware mean pooling following the model implementation |
| Embedding normalization | L2 normalize consistently; cache as float32 |
| Encoder gradients | Disabled |
| Head execution | CPU or GPU |

Primary compact baselines: ridge regression for scores and L2-regularized logistic regression for labels. Tune ridge alpha over {0.1, 1, 10, 100}, and logistic C over {0.1, 1, 10}, selecting on validation metrics. Fit any optional standardization only on training embeddings.

Also train a small neural head if the linear baseline is insufficient:

```text
embedding → Linear(embedding_dim, 128) → GELU → Dropout(0.1) → Linear(128, 10)
```

For scores, append sigmoid; for labels, use logits. Start with AdamW, learning rate 1e-3, batch 32, weight decay 1e-4, maximum 100 epochs, validation patience 10. Select head type using validation only; distinguish linear and MLP runs in reports.

Save cached embeddings, record mapping, preprocessing, trained head, and encoder revision. The saved predictor must include enough information to reproduce prefixing, pooling, normalization, and head inference.

### Frozen Qwen3 embeddings with and without instructions

The [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) recommends English instructions for multilingual inputs. The raw variant embeds the original Spanish comment. The instructed variant uses a single English instruction for both tasks, in the documented `Instruct: …\nQuery:…` format. The exact wording is stored in `configs/qwen3-embedding-instructed.json`. Both variants use left padding, last-token pooling, and L2 normalization. They train separate 128-unit MLP heads using the Phase 1 objectives, seeds, and early-stopping settings.

Run these commands for each variant, starting with `raw` and then using `instructed`.

```bash
variant=raw
config="configs/qwen3-embedding-$variant.json"
embeddings="cache/embeddings/qwen3-embedding-$variant"
output="runs/qwen3-embedding-$variant"
.venv/bin/python -m src.extract_embeddings --config "$config" --cache "$embeddings" --device cuda
.venv/bin/python -m src.train_heads --config "$config" --cache "$embeddings" --runs "$output"
.venv/bin/python -m src.evaluate --config "$config" --cache "$embeddings" --runs "$output" \
  --report "reports/qwen3-embedding-$variant-validation.json"
```

#### Qwen3 Embedding 4B and 8B

The `configs/qwen3-embedding-{4b,8b}-{raw,instructed}.json` configurations reuse the 0.6B instructions, split, and MLP settings. The larger models output 2,560 and 4,096 dimensions, respectively. Both use their original frozen BF16 weights. Embeddings are pooled, normalized, and saved in FP32.

Benchmark each downloaded checkpoint with `--device cpu` and `--device hybrid` at the configured extraction batch size. Hybrid mode uses Accelerate from the Phase 3 environment to run contiguous blocks on CUDA and the remaining blocks on the CPU. Weights stay on the device that executes them. Use the faster verified backend for the extraction commands above.

```bash
size=4b
.venv-phase3/bin/python -m src.benchmark_qwen_embeddings \
  --config "configs/qwen3-embedding-$size-instructed.json" \
  --model-dir "cache/models/qwen3-embedding-$size" \
  --device hybrid --output "runs/qwen3-embedding-$size-run/hybrid-benchmark.json"
```

### Supervised LoRA on instructed Qwen3 embeddings

Train separate adapters and 128-unit MLP heads for score regression and gold-label classification for Qwen3-Embedding-0.6B and 4B. Keep the original base weights frozen in BF16 on a single CUDA GPU and use gradient checkpointing. Reuse the instructed frozen configurations for the checkpoint revision, prompt, left padding, sequence limit, normalized last-token pooling and MLP architecture. Regression trains on all training rows using sigmoid scores and MSE. Classification trains on resolved training labels using cross-entropy.

For each model and task, run the full cross-product of adapter learning rate (1e-4 or 3e-4), rank (8 or 16), and standard LoRA scale (1× or 2×) with seed 42. Set alpha to rank times scale. Adapt the query and value projections with dropout 0.05. Use AdamW, a head learning rate of 1e-3, effective batch size 32, and a linear schedule with warmup over the first 1% of the planned updates. Cap each fit at 100 epochs with validation patience 10. Select each winner by validation macro-MSE for scores or direct classification macro-F1 and repeat it with seeds 43 and 44. The full grid contains 32 search fits and eight repetitions.

Run the 4B smoke check first on the 16 GB machine. It uses the largest adapter configuration and includes the longest training comment for each task. It checks updates and checkpoint restoration and reports peak reserved VRAM and an estimate of the time for one full epoch per task.

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/cache/huggingface"
.venv-phase3/bin/python -u -m src.train_qwen_embedding_lora --model 4b --smoke
```

Run the grids sequentially on the GPU after the smoke check passes.

```bash
mkdir -p runs
set -o pipefail
.venv-phase3/bin/python -u -m src.train_qwen_embedding_lora --model 0.6b 2>&1 | tee -a runs/qwen3-lora-0.6b.log &&
.venv-phase3/bin/python -u -m src.train_qwen_embedding_lora --model 4b 2>&1 | tee -a runs/qwen3-lora-4b.log
```

The default model directories are `cache/models/qwen3-embedding-0.6b` and `cache/models/qwen3-embedding-4b`. If absent, the trainer fetches the pinned checkpoint into the Hugging Face cache. Use `--model-dir` for an existing copy elsewhere. If the smoke check runs out of memory, retry with smaller `--microbatch` and `--eval-batch` values and a fresh `--runs` directory. Gradient accumulation keeps the effective training batch at 32. The default microbatches are 8 for 0.6B and 4 for 4B.

Each model writes a separate directory under `runs/qwen3-embedding-lora`. Add `--resume` and keep the original configuration and output path to reuse finished fits and restart the active fit from its last completed epoch. Each fit saves its best adapter and head in `model.safetensors` and its latest training state in `epoch.pt`. The model summary reports macro-MSE, direct label metrics, and gold-label metrics from the highest score. It includes the matching instructed frozen validation report when available locally.

### E5 encoder adaptation

Compare the published frozen E5 runs with supervised LoRA and full fine-tuning. All variants use the same initial checkpoint, `query: ` prefix, masked mean pooling, L2 normalization, split, targets, and MLP architecture. The adapted runs use a six-epoch cap and validation patience of two. Their newly initialized heads use AdamW at `1e-3`.

For each task, try two adaptation learning rates with seed 42. LoRA applies rank-8 adapters to each attention block's query and value projections, using alpha 16 and dropout 0.05. Full fine-tuning updates all encoder parameters. Select the score runs by validation MSE and the label runs by validation macro-F1. Repeat each winner with seeds 43 and 44.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/cache/huggingface" \
  .venv-phase3/bin/python -u -m src.train_e5
```

The command saves results in `runs/e5-adaptation`. Add `--resume` to reuse completed fits and restart an interrupted fit. Use `--smoke` to run four short GPU checks in a separate directory. Use `--matched-frozen` for a second frozen baseline trained under the same six-epoch schedule as the adapted runs. The historical Phase 1 frozen result had a longer training budget.

The longer follow-up reuses each task's winning adaptation settings and number of warmup updates. It starts from the same pretrained E5 checkpoint and trains new heads with a 100-epoch cap and 10-epoch validation patience. Its linear learning-rate decay spans the longer schedule.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/cache/huggingface" \
  .venv-phase3/bin/python -u -m src.train_e5 \
  --config configs/e5-adaptation-long.json --runs runs/e5-adaptation-long
```

## 6. Phase 2 — fine-tuned EuroBERT, 8 GB GPU

### Model and technique

Use [EuroBERT-210m](https://huggingface.co/EuroBERT/EuroBERT-210m). Load the encoder rather than retaining the vocabulary-prediction head. Follow the checkpoint's loading requirements and pin its revision. Add masked mean pooling and use the 128-unit MLP architecture selected in Phase 1 for both tasks (`Linear → GELU → Dropout(0.1) → Linear`). Reuse this head and pooling in any optional frozen EuroBERT comparison of encoder adaptation.

Primary technique: full fine-tuning of the encoder and head. Mixed precision, gradient accumulation, and gradient checkpointing reduce memory pressure without intentionally changing the set of trainable parameters. The masked-LM head is not part of this task.

### Aimed configuration

| Setting | Value |
|---|---|
| Input length | 256 tokens initially |
| Microbatch | 1 |
| Gradient accumulation | 32 |
| Effective batch size | 32 on one GPU |
| Precision | BF16 if supported; otherwise FP16 with appropriate gradient scaling |
| Gradient checkpointing | Enabled |
| Padding | Dynamic, using a correct attention mask |
| Optimizer | AdamW; separate encoder and head parameter groups |
| Encoder / head learning rate | 2e-5 / 1e-4 |
| Weight decay | 0.01, excluding biases and normalization parameters |
| Warmup / schedule | 10% of optimizer steps; linear decay |
| Head dropout | 0.1 |
| Gradient clipping | Maximum norm 1.0 |
| Maximum epochs | 10 |
| Validation and checkpointing | Every epoch; patience 2 |

Average the loss correctly across accumulation steps, handle the final incomplete batch, and advance the learning-rate scheduler on optimizer updates. Compute score MSE in float32 for numerical stability.

Select score checkpoints by validation macro-MSE and label checkpoints by validation macro-F1. For each task at seed 42, start with encoder learning rates `1e-5`, `2e-5`, and `3e-5`. At the best encoder rate, run two separate fits. One increases weight decay from `0.01` to `0.1` and the other increases MLP dropout from `0.1` to `0.2`. Pick the best of all five and repeat it with seeds 43 and 44. This gives seven fits per task and fourteen in total. Verify that a full optimizer step fits in GPU memory.

### Frozen EuroBERT comparison

After the full fine-tuning run finishes, train the heads on cached masked-mean representations from the unchanged pretrained EuroBERT encoder. This uses the selected full fine-tuning head settings, split, schedule, and seeds. It saves the head weights and validation predictions to `runs/phase2-frozen`. Use `--reference-runs` if the completed full fine-tuning run was saved outside `runs/phase2`.

```bash
HF_HOME="$PWD/cache/huggingface" CUDA_VISIBLE_DEVICES=0 \
  .venv/bin/python -u -m src.train_encoder --freeze-encoder
```

### Memory fallback sequence

At microbatch 1, first confirm the masked-LM head is absent and activations are not retained for logging. Then try an 8-bit optimizer; record it as a configuration change. If needed, use LoRA adapters in the encoder's attention projections plus a fully trainable task head. A starting adapter rank is 8 or 16; inspect actual module names and trainable parameter counts before running.

Reducing length to 128 is another option only after measuring truncation. LoRA, optimizer changes, and shortening inputs must be labeled separately from the primary full-fine-tuning run. They are not guaranteed to produce identical performance. With approximately 3,000 examples, controlling overfitting is as important as fitting memory.

## 7. Phase 3 — generative instruction tuning, 16 GB GPU

### Model and technique

Use [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), the non-thinking instruction checkpoint. Train separate score and label adapters from the same base model.

Use supervised fine-tuning with QLoRA: freeze the quantized base and train low-rank adapters. Follow [PEFT's quantized-training procedure](https://huggingface.co/docs/peft/developer_guides/quantization), including preparing the model for k-bit training before attaching adapters. This saves base-weight, gradient, and optimizer-state memory; it is not full fine-tuning.

### Aimed configuration

| Setting | Value |
|---|---|
| Base quantization | 4-bit NF4 |
| Double quantization | Enabled |
| Compute precision | BF16 if supported; otherwise FP16 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Adapter placement | PEFT `target_modules="all-linear"`; verify matched modules and frozen base |
| Microbatch / accumulation | 1 / 16 |
| Effective batch size | 16 |
| Maximum total training length | 512 tokens initially: instructions + comment + completion |
| Gradient checkpointing | Enabled; disable training KV cache |
| Optimizer | Paged AdamW 8-bit if supported |
| Learning rate | 1e-4 |
| Warmup / schedule | 10% of optimizer steps; linear decay |
| Weight decay / gradient clipping | 0.01 / maximum norm 1.0 |
| Maximum epochs / patience | 5 / 2 validation checks |
| Packing | Disabled initially to simplify masking and debugging |

Use a single-device training setup and a compatible pinned package stack. Do not rely on inference-oriented automatic CPU offloading to make the intended training configuration fit. Test actual backward passes and peak reserved memory. Start with rank 8 if rank 16 does not fit; record the change.

### Training examples and prompt contract

Use a fixed Spanish instruction, brief category definitions consistent with the annotation documentation, the exact category order, and the comment in a clearly delimited field. The definitions and prompt must be fixed using development data only. Do not request explanations or supply targets within the prompt.

For score prediction, specify that outputs are independent confidence-adjusted annotator support, not a probability distribution, and need not sum to one. Completion format:

```json
{"scores":[0.067,0.733,0.333,0.533,0.000,0.200,0.000,0.800,0.600,0.000]}
```

The example above is the rounded primary vector of the first dataset record. Serialize training targets to three decimals, but retain original floats for evaluation. The resulting per-component rounding error is at most 0.0005. Never include category names in an order different from the dataset mapping.

For label prediction, require a bare identifier, for example:

```text
Honor
```

Use the base model's chat template. Represent each example as prompt plus assistant completion and apply loss to completion tokens only, using the supported [TRL SFT configuration](https://huggingface.co/docs/trl/sft_trainer). Verify that prompt and padding tokens are masked with -100, completion tokens remain supervised, and end-of-answer handling is correct. Do not mask genuine end-of-answer tokens merely because padding shares their token ID.

Inspect length distributions and reserve room for the answer. Truncate only comment content if necessary, retaining the task instruction and complete target. At inference, never provide the reference answer; allow sufficient new tokens for the structured vector.

### Objective and evaluation consequences

Standard generative SFT minimizes answer-token cross-entropy, including number tokens for scores. It does not directly optimize numerical MSE. Therefore generate validation outputs at every checkpoint and select by numerical metrics plus validity, not token loss alone.

Use deterministic decoding with sampling disabled. Parse exactly ten finite numbers in [0,1] in a strict JSON object; for labels, accept only a valid category identifier after stripping surrounding whitespace. Do not silently clip out-of-range generative answers, fill missing values with zero, or retry indefinitely. Report first-pass validity. A separate constrained-decoding variant is allowed if documented consistently.

An untuned prompted Qwen baseline is useful: it measures the benefit of adapter training. Attaching a numerical regression head to Qwen would change the architecture and belongs in a separate experiment.

### Running Phase 3

From the project directory on the 16 GB CUDA machine, create a separate Python 3.12 environment and install the tested CUDA 12.8 package set.

```bash
uv venv --python 3.12 .venv-phase3
uv pip sync --python .venv-phase3/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match requirements-phase3-cu128.txt
```

Copy the unchanged enriched JSONL and split manifest with the code and configuration. The command fetches the pinned Qwen revision if the snapshot is absent. Pass `--model-dir` to use a local copy of that revision.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/cache/huggingface" \
  .venv-phase3/bin/python -u -m src.train_sft --smoke

CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/cache/huggingface" \
  .venv-phase3/bin/python -u -m src.train_sft
```

For each task at seed 42, the full command first tries learning rates `5e-5`, `1e-4`, and `2e-4` at rank 16. At the best rate, it tests two alternatives separately. One uses rank 8 and alpha 16 to preserve the alpha-to-rank ratio. The other raises LoRA dropout from `0.05` to `0.1` at the original rank and alpha. The best of all five candidates is repeated with seeds 43 and 44, for fourteen fits across the two tasks and six selected adapters.

Validation runs at each epoch. Score checkpoint selection uses macro-MSE on all validation rows with the training-mean fallback for invalid numerical outputs. The label task uses macro-F1. Both report first-pass validity and the score-derived versus direct label comparison. Add `--resume` to the full command to skip completed fits and continue the interrupted fit from its most recent saved epoch. The separate `--evaluate-test` command reads the selected adapters after validation is complete and should be used at the shared final test stage.

Run the untuned Qwen baseline with the same pinned checkpoint, 4-bit settings, prompts, greedy decoding, and validation split. The command writes metrics and predictions to `runs/phase3-base`. After an interruption, rerun it to reuse completed results and continue from the last saved generation batch.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/cache/huggingface" \
  .venv-phase3/bin/python -u -m src.train_sft --evaluate-base
```

## 8. Evaluation and comparison protocol

### Scores

Report equally weighted macro-MSE across ten dimensions, macro-MAE, and per-category MSE, MAE, and R-squared. Report undefined R-squared for constant-target subsets rather than inventing a value. Include an always-zero baseline and a training-set mean-vector baseline. Rare categories can otherwise look good through near-zero predictions.

For generative outputs, report validity coverage and errors on valid outputs together. For an all-record numerical comparison, predeclare a fallback: use the training-set mean vector for invalid outputs and report this fallback-adjusted MSE separately. Never rank a model only on its valid subset while competitors are scored on every record. For gold labels, invalid generations count as incorrect.

For the score-derived label, use the smallest class index when predicted maxima tie exactly and report the tie count. For Qwen, an invalid first-pass score completion yields a missing label and counts as incorrect in the all-record label comparison. The training-mean fallback applies only to fallback-adjusted numerical error. Use the shared score-to-label rule in `src/metrics.py` after validating the generated completion.

### Gold labels

Report the direct and score-derived predictions side by side for every phase on the same record UIDs. On resolved-label records, report macro-F1 across all ten classes, accuracy, per-class precision/recall/F1 and support, and a confusion matrix. Use zero for undefined precision, recall, and F1. Include an invalid-prediction column when needed. On tied records, report candidate-set accuracy separately for each method. An invalid prediction counts as a miss on this subset as well. Save both predictions by record UID and report per-seed results and their mean and standard deviation.

### Repetition and hardware reporting

Use one seed for pipeline debugging, then seeds 42, 43, and 44 for the selected configuration. Keep split assignments fixed across seeds. Report mean and standard deviation, along with per-seed results. Bootstrap intervals, if used, should resample discussion/leakage groups rather than assume independent rows.

GPU differences do not invalidate predictive comparisons. They do invalidate an unqualified wall-clock speed comparison. Record GPU model, peak allocated/reserved VRAM, training duration, inference batch and latency, precision, and optimizer. Benchmark all trained models on one common machine if making efficiency rankings.

Keep reasonable and disclosed hyperparameter-search budgets; different architectures need not have identical optimal learning rates or effective batch sizes. For a same-model memory comparison, hold effective batch size, data order, sequence length, schedule, and objective fixed and change microbatch/accumulation only.

## 9. Implementation structure and reproducibility

Suggested project layout; scripts listed here are to be implemented, not supplied executables:

```text
amor-experiments/
  data/AMOR-Corpus_V2-global-enriched.jsonl
  data/AMOR-Corpus_V2-global-enriched.metadata.json
  manifests/splits.jsonl
  configs/phase1.yaml
  configs/phase2.yaml
  configs/phase3.yaml
  src/validate_data.py
  src/build_splits.py
  src/extract_embeddings.py
  src/train_heads.py
  src/train_encoder.py
  src/train_sft.py
  src/evaluate.py
  cache/embeddings/
  runs/<phase>-<task>-<target>-<seed>/
  reports/
```

Use separate virtual environments on the two machines with recorded compatible versions. Phases 1/2 need PyTorch, Transformers, Sentence Transformers, NumPy, scikit-learn, and data/metric utilities. Phase 3 additionally needs PEFT, TRL, Accelerate, and a working bitsandbytes installation. Optional attention kernels are hardware dependent; establish correctness before adding them.

Freeze actual package versions and model/tokenizer commit revisions after a successful smoke run, rather than using unpinned latest versions. Record the dataset checksum, preprocessing revision, category mapping, split manifest checksum, all seeds, and configuration for every run.

Every run should save:

- Model/head or adapter weights and the exact base-model revision.
- Tokenizer, pooling, normalization, class mapping, and prompt template as appropriate.
- Resolved hyperparameters, optimizer-update count, training curves, and best-checkpoint criterion.
- Predictions keyed by record UID, reference targets, and validity/tie flags.
- Per-category and aggregate metrics plus hardware measurements.

For a fair initial study, run the primary vector first and keep the original-vector ablation separately named. Never continue a gold-label model from a score-fine-tuned checkpoint without labeling it as an additional transfer-learning experiment.

## 10. Execution checklist

1. Validate input and audit duplicates; create and freeze grouped splits.
2. Establish zero/mean-vector and majority-class baselines using training data only.
3. Run phase 1 extraction and head training; validate caching and evaluation alignment.
4. Smoke-test phase 2 on a small training subset: confirm gradients, finite losses, and memory for multiple optimizer steps. Then run full training and validation.
5. Transfer the unchanged dataset, split manifest, target mapping, and code revision to the 16 GB machine.
6. Smoke-test phase 3: inspect rendered chat examples, loss masks, truncation, trainable parameter counts, and generated outputs. Then train adapters.
7. Select configurations using validation only, repeat selected runs across seeds, and lock all inference/postprocessing rules.
8. Evaluate the six primary models on the locked test set. For each phase, compare the score-derived label and direct classifier on those same records. Save outputs and report uncertainty, rare-class behavior, ties, and generative validity.
9. Run optional target-construction, frozen-EuroBERT, or larger-model ablations only as separately identified experiments.

## References

- [AMOR V2 dataset record](https://zenodo.org/records/17045203)
- [Multilingual E5-base: model, pooling, and prefix conventions](https://huggingface.co/intfloat/multilingual-e5-base)
- [EuroBERT-210m model card](https://huggingface.co/EuroBERT/EuroBERT-210m)
- [EuroBERT paper](https://arxiv.org/html/2503.05500v2)
- [EuroBERT authors on removing the masked-LM head](https://huggingface.co/EuroBERT/EuroBERT-210m/discussions/23)
- [Qwen3-4B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [PEFT: quantization and QLoRA](https://huggingface.co/docs/peft/developer_guides/quantization)
- [TRL: supervised fine-tuning and completion-only loss](https://huggingface.co/docs/trl/sft_trainer)

Model capabilities and library mechanisms follow the linked primary documentation. Hyperparameters, split policies, fallback rules, and experiment ordering in this guide are proposed study decisions and require validation on this dataset.
