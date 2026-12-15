"""Run inference with a trained character-CNN language identifier."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

try:  # Support both `python src/predict.py` and package-based test imports.
    from .data import encode_text
    from .model import CharacterCNN
except ImportError:  # pragma: no cover - exercised by the CLI entry point.
    from data import encode_text
    from model import CharacterCNN


def load_predictor(checkpoint_path: Path, device: torch.device):
    """Load the project checkpoint and return a ready-to-use model bundle."""
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    vocab = checkpoint["vocab"]
    classes = checkpoint["classes"]
    max_length = int(checkpoint["max_length"])
    model = CharacterCNN(len(vocab), len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, classes, max_length


def predict_text(model, text: str, vocab: dict, classes: list[str],
                 max_length: int, device: torch.device, top_k: int = 3):
    """Return top-k language labels and uncalibrated softmax scores."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not text.strip():
        raise ValueError("text must contain at least one non-whitespace character")
    if top_k > len(classes):
        raise ValueError(f"top_k cannot exceed the number of classes ({len(classes)})")
    token_ids = torch.tensor(
        [encode_text(text, vocab, max_length)], dtype=torch.long, device=device
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(token_ids), dim=1)[0]
    values, indices = torch.topk(probabilities, k=top_k)
    return [
        {"language": classes[index], "score": float(value)}
        for value, index in zip(values.cpu().tolist(), indices.cpu().tolist())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to character_cnn.pt produced by src/train.py")
    parser.add_argument("--text", required=True,
                        help="Text whose language should be identified")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"checkpoint does not exist: {args.model}")
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    model, vocab, classes, max_length = load_predictor(args.model, device)
    predictions = predict_text(
        model, args.text, vocab, classes, max_length, device, args.top_k
    )
    print("Predictions (softmax scores are not calibrated probabilities):")
    for item in predictions:
        print(f"{item['language']}: {item['score']:.4f}")


if __name__ == "__main__":
    main()
