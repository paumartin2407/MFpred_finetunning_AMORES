"""Validate the enriched source and prepare a shared grouped split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean
import unicodedata

DATASET = Path("AMOR-Corpus_V2-global-enriched.jsonl")
DATASET_SHA = "8882d3416908fa46cadb011d1fc6e14ada9adc5c4cd142a1342dc2c4c9936d06"
MANIFEST = Path("manifests/splits.jsonl")
LABELS = ("care/attention", "equality/equity", "Proportionality", "Loyalty",
          "Authority", "Purity", "Freedom", "Honor", "Property", "none")
PRIMARY = "moral_vector_annotation_trust"
ORIGINAL = "moral_vector_annotator_mean_trust"
TRUST = {"low": 1, "medium": 2, "high": 3}
SPLITS = ("train", "validation", "test")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def validate_row(row):
    for field in ("Corpus", "reddit_comment_id", "reddit_entry", "subreddit", "author",
                  "reddit_father_comment_id", "date", "text"):
        if not isinstance(row[field], str):
            raise ValueError(f"{field} must be a string")
    if row["Corpus"] != "AMOR" or not row["text"].strip():
        raise ValueError("Invalid corpus identifier or empty text")
    if row["moral_vector_labels"] != list(LABELS):
        raise ValueError("Unexpected class order")
    annotators = row["annotators"]
    if not isinstance(annotators, list) or not annotators:
        raise ValueError("Missing annotators")
    support, counts, original = Counter(), Counter(), Counter()
    total = 0
    seen = set()
    for annotator in annotators:
        identifier = annotator["annotator"]
        entries = annotator["annotation"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Invalid or repeated annotator")
        seen.add(identifier)
        if not isinstance(entries, list) or not entries:
            raise ValueError("Empty annotator assessment")
        weights = {}
        for entry in entries:
            label = entry["moral"]
            if label not in LABELS or label in weights or not isinstance(entry["polarity"], str):
                raise ValueError("Invalid or repeated annotation category, or invalid polarity")
            weights[label] = TRUST[entry["trust"]]
        weight = mean(weights.values())
        total += weight
        support.update(weights)
        counts.update(weights.keys())
        for label in weights:
            original[label] += weight
    expected = {
        PRIMARY: [support[label] / (3 * len(annotators)) for label in LABELS],
        ORIGINAL: [original[label] / total for label in LABELS],
    }
    for field, vector in expected.items():
        supplied = row[field]
        if (not isinstance(supplied, list) or len(supplied) != len(LABELS)
                or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in supplied)
                or any(not math.isclose(a, b, abs_tol=1e-12) for a, b in zip(supplied, vector))):
            raise ValueError(f"Invalid or inconsistent {field}")
    best = max((support[label], counts[label]) for label in LABELS)
    candidates = [label for label in LABELS if (support[label], counts[label]) == best]
    gold = candidates[0] if len(candidates) == 1 else None
    supplied_candidates = row["gold_label_candidates"]
    if (not isinstance(supplied_candidates, list)
            or any(label not in LABELS for label in supplied_candidates)
            or sorted(supplied_candidates) != sorted(candidates) or row["gold_label"] != gold
            or row["gold_label_status"] != ("resolved" if gold is not None else "tie")):
        raise ValueError("Inconsistent gold label, status, or candidates")


def read_data(path=DATASET):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DATASET_SHA:
        raise ValueError(f"Unexpected source checksum for {path}")
    rows = []
    for line, raw_line in enumerate(raw.split(b"\n"), 1):
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line)
            validate_row(row)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid source line {line}: {exc}") from exc
        rows.append(dict(row, record_uid=f"{DATASET_SHA}:{line}"))
    return rows


def normalized_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def leakage_groups(rows):
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owners = {}
    for i, row in enumerate(rows):
        for field, value in (("post", row["reddit_entry"].strip()),
                             ("comment", row["reddit_comment_id"].strip()),
                             ("text", normalized_text(row["text"]))):
            if value:
                first = owners.setdefault((field, value), i)
                a, b = root(i), root(first)
                parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    return list(groups.values())


def resolve_splits(rows, groups, seed=42):
    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    test_target = round(len(rows) * 0.2)
    cut = 0
    n_test = 0
    for group in shuffled:
        if abs(n_test + len(group) - test_target) > abs(n_test - test_target):
            break
        n_test += len(group)
        cut += 1
    test, dev = shuffled[:cut], shuffled[cut:]

    # Choose a validation partition using development proportions only.
    strata = (*LABELS, None)
    group_counts = {g[0]: Counter(rows[i]["gold_label"] for i in g) for g in dev}
    totals = sum(group_counts.values(), Counter())
    target = round((len(rows) - n_test) * 0.2)
    best_quality = math.inf
    for _ in range(256):
        rng.shuffle(dev)
        validation = []
        size = 0
        observed = Counter()
        for group in dev:
            if abs(size + len(group) - target) > abs(size - target):
                break
            validation.append(group)
            observed.update(group_counts[group[0]])
            size += len(group)
        penalty = sum(100 for label in LABELS
                      if totals[label] and observed[label] in (0, totals[label]))
        quality = penalty + (size - target) ** 2 + sum(
            (observed[k] - 0.2 * totals[k]) ** 2 / max(1, 0.2 * totals[k]) for k in strata)
        if quality < best_quality:
            best_quality = quality
            best_validation = list(validation)

    assignments = [None] * len(rows)
    test_ids = {g[0] for g in test}
    validation_ids = {g[0] for g in best_validation}
    for group in groups:
        split = "test" if group[0] in test_ids else (
            "validation" if group[0] in validation_ids else "train")
        for i in group:
            assignments[i] = {"record_uid": rows[i]["record_uid"],
                              "group_uid": rows[group[0]]["record_uid"], "split": split}
    return assignments


def read_manifest(rows, path=MANIFEST):
    assignments = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [a["record_uid"] for a in assignments] != [r["record_uid"] for r in rows]:
        raise ValueError("Manifest rows do not match dataset record UIDs and order")
    if {a["split"] for a in assignments} != set(SPLITS):
        raise ValueError("Invalid manifest partitions")
    for group in leakage_groups(rows):
        if (len({assignments[i]["split"] for i in group}) != 1
                or any(assignments[i]["group_uid"] != rows[group[0]]["record_uid"] for i in group)):
            raise ValueError("Manifest leakage group mismatch")
    return assignments


def prepare(data, manifest, audit_path):
    rows = read_data(data)
    groups = leakage_groups(rows)
    assignments = resolve_splits(rows, groups)
    if manifest.exists():
        if read_manifest(rows, manifest) != assignments:
            raise ValueError("Existing locked manifest differs from deterministic split")
    else:
        write_jsonl(manifest, assignments)
    repeats = {}
    for key, values in {
        "comment_id": (r["reddit_comment_id"] for r in rows),
        "exact_text": (r["text"] for r in rows),
        "normalized_text": (normalized_text(r["text"]) for r in rows),
        "exact_record": (json.dumps({k: v for k, v in r.items() if k != "record_uid"},
                                    sort_keys=True) for r in rows),
    }.items():
        counts = Counter(values)
        repeats[key] = {"repeated_keys": sum(n > 1 for n in counts.values()),
                        "rows_in_repeats": sum(n for n in counts.values() if n > 1),
                        "excess_rows": sum(n - 1 for n in counts.values())}
    id_texts = defaultdict(set)
    for row in rows:
        id_texts[row["reddit_comment_id"]].add(row["text"])
    partitions = {}
    for split in SPLITS:
        indices = [i for i, a in enumerate(assignments) if a["split"] == split]
        counts = Counter(rows[i]["gold_label"] for i in indices)
        partitions[split] = dict(rows=len(indices), tied=counts[None],
                                 groups=len({assignments[i]["group_uid"] for i in indices}),
                                 resolved={k: counts[k] for k in LABELS})
    write_json(audit_path, {
        "dataset_sha256": DATASET_SHA, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "rows": len(rows), "distinct_comment_ids": len(id_texts), "split_seed": 42, "groups": len(groups),
        "largest_groups": [
            {"group_uid": rows[g[0]]["record_uid"], "rows": len(g),
             "posts": len({rows[i]["reddit_entry"] for i in g}),
             "unique_ids": len({rows[i]["reddit_comment_id"] for i in g}),
             "normalized_texts": len({normalized_text(rows[i]["text"]) for i in g})}
            for g in sorted(groups, key=len, reverse=True)[:10]
        ],
        "duplicates": repeats, "repeated_ids_with_different_texts": sum(
            len(texts) > 1 for texts in id_texts.values()), "partitions": partitions,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--audit", type=Path, default=Path("reports/data_audit.json"))
    args = parser.parse_args()
    prepare(args.data, args.manifest, args.audit)
