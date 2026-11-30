"""Predict AMOR targets from one original comment using a trusted saved head."""
import argparse
import json
from pathlib import Path

from src.data import LABELS
from src.extract_embeddings import Encoder, fingerprints, model_snapshot, provenance
from src.metrics import decisions
from src.train_heads import predict_head, restore_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictor", type=Path)
    parser.add_argument("text")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "hybrid"), default="auto")
    parser.add_argument("--precision", choices=("saved", "fp32", "bf16", "fp16"), default="saved")
    args = parser.parse_args()
    settings = json.loads((args.predictor / "predictor.json").read_text())
    config = settings["preprocessing"]
    if provenance(config) != config or settings["labels"] != list(LABELS):
        raise ValueError("Incompatible predictor preprocessing or class order")
    model_dir = args.model_dir or model_snapshot(config)
    if fingerprints(model_dir, config) != settings["snapshot_sha256"]:
        raise ValueError("Encoder or tokenizer files differ from the saved predictor")
    precision = settings["extraction_precision"] if args.precision == "saved" else args.precision
    encoder = Encoder(config, model_dir, args.device, precision)
    head = restore_head(args.predictor, settings)
    task = settings["task"]
    values = predict_head(head, settings["family"], task, encoder.embed([args.text]))
    predicted, ties = decisions(values)
    key = "scores" if task == "score" else "probabilities"
    print(json.dumps({"class_order": LABELS, key: values[0].tolist(),
                      "predicted_label": LABELS[predicted[0]], "predicted_maximum_tie": bool(ties[0]),
                      "precision": precision}, ensure_ascii=False))


if __name__ == "__main__":
    main()
