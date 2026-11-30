"""Phase 1 checks, with an opt-in real-encoder integration test."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.data import LABELS, PRIMARY, leakage_groups, read_data, read_manifest, resolve_splits, validate_row, write_json
from src.extract_embeddings import CONFIG, Encoder, file_sha256, fingerprints, load_cache, provenance
from src.metrics import evaluate_labels, score_argmax, score_metrics
from src.train_heads import fit_head, predict_head


class PhaseOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_data()
        cls.config = json.loads(CONFIG.read_text())

    def test_source_and_frozen_manifest(self):
        manifest = read_manifest(self.rows)
        self.assertEqual(len(self.rows), 3068)
        self.assertEqual(resolve_splits(self.rows, leakage_groups(self.rows)), manifest)
        for split, expected in (("train", 1963), ("validation", 491), ("test", 614)):
            rows = [r for r, item in zip(self.rows, manifest) if item["split"] == split]
            self.assertEqual(len(rows), expected)
            self.assertEqual({r["gold_label"] for r in rows if r["gold_label"]}, set(LABELS))

    def test_grouping_is_transitive(self):
        rows = [
            {"reddit_entry": "post1", "reddit_comment_id": "a", "text": "Nunca."},
            {"reddit_entry": "post1", "reddit_comment_id": "b", "text": "Sí. Eso."},
            {"reddit_entry": "post2", "reddit_comment_id": "b", "text": "Otra."},
            {"reddit_entry": "post3", "reddit_comment_id": "c", "text": "Si\u0301.\t Eso."},
            {"reddit_entry": "", "reddit_comment_id": "", "text": "Nunca"},
            {"reddit_entry": "", "reddit_comment_id": "", "text": "¡Nunca!"},
        ]
        self.assertEqual(leakage_groups(rows), [[0, 1, 2, 3], [4], [5]])

    def test_vector_and_gold_validation(self):
        row = next(r for r in self.rows if r["gold_label"] is not None
                   and LABELS[int(np.argmax(r[PRIMARY]))] != r["gold_label"])
        validate_row(row)
        incorrect = deepcopy(row)
        incorrect["gold_label"] = LABELS[int(np.argmax(row[PRIMARY]))]
        with self.assertRaises(ValueError):
            validate_row(incorrect)
        incorrect = deepcopy(row)
        incorrect[PRIMARY][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_row(incorrect)

    def test_cache_rejects_uid_reordering_and_wrong_archive(self):
        rows = self.rows[:2]
        archive = np.eye(2, 768, dtype=np.float32)
        uids = [r["record_uid"] for r in rows]
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            archive_path = path / "embeddings.npz"
            np.savez(archive_path, embeddings=archive, record_uids=uids)
            write_json(path / "metadata.json", {
                "preprocessing": provenance(self.config), "dataset_sha256": uids[0].split(":")[0],
                "archive_sha256": file_sha256(archive_path),
            })
            np.testing.assert_array_equal(load_cache(path, rows, self.config)[0], archive)
            with self.assertRaisesRegex(ValueError, "alignment"):
                load_cache(path, rows[::-1], self.config)
            np.savez(archive_path, embeddings=archive[::-1], record_uids=uids)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_cache(path, rows, self.config)

    def test_qwen_cache_is_specific_to_the_instruction(self):
        raw = json.loads(Path("configs/qwen3-embedding-raw.json").read_text())
        instructed = json.loads(Path("configs/qwen3-embedding-instructed.json").read_text())
        self.assertEqual(provenance(raw)["prefix"], "")
        self.assertEqual(provenance(instructed)["prefix"],
                         f"Instruct: {instructed['instruction']}\nQuery:")
        rows = self.rows[:2]
        uids = [r["record_uid"] for r in rows]
        archive = np.eye(2, 1024, dtype=np.float32)
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            archive_path = path / "embeddings.npz"
            np.savez(archive_path, embeddings=archive, record_uids=uids)
            write_json(path / "metadata.json", {
                "preprocessing": provenance(raw), "dataset_sha256": uids[0].split(":")[0],
                "archive_sha256": file_sha256(archive_path),
            })
            np.testing.assert_array_equal(load_cache(path, rows, raw)[0], archive)
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                load_cache(path, rows, instructed)

    def test_sharded_qwen_provenance_identifies_every_weight_file(self):
        config = json.loads(Path("configs/qwen3-embedding-8b-instructed.json").read_text())
        self.assertEqual(provenance(config)["embedding_dim"], 4096)
        self.assertEqual(provenance(config)["weight_storage"], "bf16")
        with TemporaryDirectory() as temporary:
            model = Path(temporary)
            files = ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
            for name in files:
                (model / name).write_text(name)
            index = model / "model.safetensors.index.json"
            write_json(index, {"weight_map": {"a": files[-2], "b": files[-1], "c": files[-1]}})
            expected = {name: file_sha256(model / name) for name in (*files, index.name)}
            self.assertEqual(fingerprints(model, config), expected)

    def test_score_ranges_and_ties(self):
        scores = np.zeros((2, 10))
        scores[:, (1, 7)] = 0.5
        label, tie = score_argmax(scores)
        np.testing.assert_array_equal(label, [1, 1])
        self.assertTrue(tie.all())
        report = score_metrics(scores, scores)
        self.assertEqual(report["macro_mse"], 0)
        self.assertIsNone(report["per_class"][LABELS[1]]["r_squared"])
        rows = [
            {"gold_label": LABELS[1], "gold_label_candidates": [LABELS[1]]},
            {"gold_label": None, "gold_label_candidates": [LABELS[1], LABELS[7]]},
        ]
        metrics = evaluate_labels(rows, [0, 1], label)
        self.assertEqual(metrics["candidate_set_accuracy"], 1)
        self.assertEqual(metrics["macro_f1"], 0.1)
        self.assertEqual(metrics["confusion_matrix"][1][1], 1)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), 1)

    def test_score_argmax_counts_invalid_vectors_as_incorrect(self):
        scores = np.zeros((3, 10))
        scores[:, -1] = 1
        scores[1, 0] = np.nan
        labels, ties = score_argmax(scores, valid=[True, True, False])
        np.testing.assert_array_equal(labels, [9, -1, -1])
        self.assertFalse(ties.any())
        rows = [
            {"gold_label": LABELS[9], "gold_label_candidates": [LABELS[9]]},
            {"gold_label": LABELS[9], "gold_label_candidates": [LABELS[9]]},
            {"gold_label": None, "gold_label_candidates": [LABELS[0], LABELS[9]]},
        ]
        metrics = evaluate_labels(rows, [0, 1, 2], labels)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["candidate_set_accuracy"], 0)
        self.assertIsNone(metrics["confusion_matrix_columns"][-1])
        self.assertEqual(metrics["confusion_matrix"][9][-1], 1)

    def test_logistic_keeps_fixed_class_order(self):
        x = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
        y = np.array([2, 5, 2, 5], dtype=np.int64)
        head, _ = fit_head("label", "linear", {"C": 1}, 42, x, y, x, y)
        p = predict_head(head, "linear", "label", x)
        self.assertEqual(p.shape, (4, 10))
        np.testing.assert_array_equal(p.argmax(axis=1), y)
        np.testing.assert_allclose(p.sum(axis=1), 1)

    @unittest.skipUnless(os.getenv("AMOR_E5_GPU_TEST"), "set AMOR_E5_GPU_TEST to the local model directory")
    def test_real_e5_against_documented_recipe(self):
        import torch

        torch.set_num_threads(4)
        encoder = Encoder(self.config, Path(os.environ["AMOR_E5_GPU_TEST"]), "cuda", "fp32")
        texts = [self.rows[i]["text"] for i in (0, 1, 4)]
        self.assertFalse(encoder.model.training)
        self.assertTrue(all(not p.requires_grad for p in encoder.model.parameters()))
        batch = encoder.tokenizer(["query: " + t for t in texts], max_length=256, padding=True,
                                  truncation=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = encoder.model(**batch).last_hidden_state
            mask = batch["attention_mask"][..., None]
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            reference = torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
        actual = encoder.embed(texts)
        np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=1e-5)
        np.testing.assert_allclose(actual[0], encoder.embed(texts[:1])[0], atol=1e-6)
        lengths = encoder.lengths(texts)
        np.testing.assert_array_equal(lengths, mask.sum(dim=1).flatten().cpu().numpy())


if __name__ == "__main__":
    unittest.main()
