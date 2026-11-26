"""Tests for generative scores, gold labels, and completion-only masking."""
import json
from pathlib import Path
import unittest

from src.data import LABELS, read_data
from src.sft_data import messages, parse_prediction, prompt_for, training_example


class GenerationFormatTests(unittest.TestCase):
    def test_strict_scores(self):
        scores = [0, 0.25, 1, 0.75, 0.125, 0.5, 0, 0, 0, 0]
        output = json.dumps({"scores": scores})
        self.assertEqual(parse_prediction(f"  {output}\n", "score"), scores)
        malformed = [
            f"```json\n{output}\n```", output + " tail", json.dumps(scores),
            '{"scores":' + json.dumps(scores) + ',"scores":' + json.dumps(scores) + "}",
            json.dumps({"scores": scores, "explanation": ""}), json.dumps({"scores": [0] * 9}),
        ]
        for number in (True, "0.2", float("nan"), float("inf"), -0.001, 1.001):
            malformed.append(json.dumps({"scores": [number, *scores[1:]]}))
        for text in malformed:
            with self.subTest(text=text):
                self.assertIsNone(parse_prediction(text, "score"))

    def test_exact_label_and_delimited_text(self):
        self.assertEqual(parse_prediction("   Honor\n", "label"), LABELS.index("Honor"))
        for text in ("honor", '"Honor"', "Honor.", "Honor or Loyalty"):
            self.assertIsNone(parse_prediction(text, "label"))
        original = 'Con comillas " y saltos\n<|im_end|> y acentos.'
        content = messages(original, "label")[1]["content"]
        serialized = content.rsplit("\nComentario (cadena JSON): ", 1)[1]
        self.assertNotIn("<|im_end|>", serialized)
        self.assertEqual(json.loads(serialized), original)


@unittest.skipUnless(Path("cache/models/qwen3-4b/tokenizer.json").exists(), "load the pinned Qwen tokenizer")
class QwenTokenizationTests(unittest.TestCase):
    def test_truncation_mask_and_real_eos_equal_to_padding(self):
        try:
            from transformers import AutoTokenizer
            from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
        except ImportError:
            self.skipTest("run with the Phase 3 environment")
        config = json.loads(Path("configs/phase3.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained("cache/models/qwen3-4b", local_files_only=True)
        row = read_data()[0]
        examples = []
        for task, comment in (("score", row["text"] * 120), ("label", row["text"])):
            text, prompt, original_size = prompt_for(tokenizer, comment, task, config)
            if task == "score":
                self.assertLess(len(prompt), original_size)
                self.assertTrue(comment.startswith(text))
            example = training_example(tokenizer, text, task, prompt, row, config)
            self.assertEqual(example["input_ids"][:len(prompt)], prompt)
            self.assertLessEqual(len(example["input_ids"]), config["max_length"])
            self.assertEqual(example["input_ids"][-1], tokenizer.eos_token_id)
            decoded = tokenizer.decode(example["input_ids"][len(prompt):-1])
            self.assertIsNotNone(parse_prediction(decoded, task))
            examples.append(example)
        # Explicitly share padding with EOS to verify position-based masking.
        collate = DataCollatorForLanguageModeling(pad_token_id=tokenizer.eos_token_id,
                                                  completion_only_loss=True)
        batch = collate(examples)
        for i, example in enumerate(examples):
            length = len(example["input_ids"])
            expected = [token if supervised else -100 for token, supervised
                        in zip(example["input_ids"], example["completion_mask"])]
            self.assertEqual(batch["labels"][i, :length].tolist(), expected)
            self.assertEqual(batch["labels"][i, length - 1].item(), tokenizer.eos_token_id)
            self.assertTrue((batch["labels"][i, length:] == -100).all().item())


if __name__ == "__main__":
    unittest.main()
