"""Regression checks for the staged Phase 2 and Phase 3 searches."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from src.search import staged_search


class StagedSearchTests(unittest.TestCase):
    def test_phase2_followups_are_independent_and_repeat_the_score_winner(self):
        config = json.loads(Path("configs/phase2.json").read_text())
        original = deepcopy(config)
        fits = []
        values = {"lr-1e-05": 0.04, "lr-2e-05": 0.03, "lr-3e-05": 0.035,
                  "weight-decay": 0.025, "mlp-dropout": 0.032}

        def fit(name, seed, settings):
            row = {"name": name, "seed": seed, "encoder_lr": settings["encoder_lr"],
                   "weight_decay": settings["weight_decay"], "mlp": settings["mlp"],
                   "validation": values[name]}
            fits.append(row)
            return row

        result = staged_search(config, "encoder_lr", config["encoder_lrs"], fit,
                               lambda row: row["validation"], maximize=False)
        self.assertEqual(len(result["search"]), 5)
        self.assertEqual([r["seed"] for r in fits], [42, 42, 42, 42, 42, 43, 44])
        self.assertEqual([r["encoder_lr"] for r in fits[3:]], [2e-5] * 4)
        self.assertEqual(result["winner"], "weight-decay")
        self.assertEqual(fits[4]["weight_decay"], 0.01)
        self.assertEqual(fits[4]["mlp"], {"hidden": 128, "dropout": 0.2})
        self.assertTrue(all(r["weight_decay"] == 0.1 and r["mlp"]["dropout"] == 0.1
                            for r in result["selected"]))
        self.assertEqual(config, original)

    def test_phase3_followups_preserve_scaling_and_repeat_the_label_winner(self):
        config = json.loads(Path("configs/phase3.json").read_text())
        values = {"lr-5e-05": 0.22, "lr-0.0001": 0.23, "lr-0.0002": 0.25,
                  "lora-rank": 0.27, "lora-dropout": 0.29}

        def fit(name, seed, settings):
            return {"name": name, "seed": seed, "validation": values[name],
                    **{key: settings[key] for key in ("learning_rate", "lora_rank",
                                                      "lora_alpha", "lora_dropout")}}

        result = staged_search(config, "learning_rate", config["learning_rates"], fit,
                               lambda row: row["validation"], maximize=True)
        rank, dropout = result["search"][3:]
        self.assertEqual(rank["learning_rate"], dropout["learning_rate"])
        self.assertEqual((rank["lora_rank"], rank["lora_alpha"], rank["lora_dropout"]), (8, 16, 0.05))
        self.assertEqual((dropout["lora_rank"], dropout["lora_alpha"], dropout["lora_dropout"]), (16, 32, 0.1))
        self.assertEqual(result["winner"], "lora-dropout")
        self.assertEqual([row["seed"] for row in result["selected"]], [42, 43, 44])
        self.assertTrue(all(row["learning_rate"] == 2e-4 and row["lora_dropout"] == 0.1
                            for row in result["selected"]))


if __name__ == "__main__":
    unittest.main()
