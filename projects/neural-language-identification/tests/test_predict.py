import pytest
import torch

from src.data import build_char_vocab
from src.model import CharacterCNN
from src.predict import load_predictor, predict_text


def test_predict_text_returns_sorted_scores():
    texts = ["hello world", "bonjour monde", "hola mundo"]
    vocab = build_char_vocab(texts)
    classes = ["en", "es", "fr"]
    model = CharacterCNN(len(vocab), len(classes))
    model.eval()

    predictions = predict_text(
        model, "hello", vocab, classes, 32, torch.device("cpu"), top_k=2
    )

    assert len(predictions) == 2
    assert predictions[0]["score"] >= predictions[1]["score"]
    assert all(0.0 <= item["score"] <= 1.0 for item in predictions)


def test_predict_text_rejects_blank_text_and_invalid_top_k():
    vocab = build_char_vocab(["hello"])
    model = CharacterCNN(len(vocab), 2)

    with pytest.raises(ValueError, match="non-whitespace"):
        predict_text(model, "   ", vocab, ["en", "fr"], 16, torch.device("cpu"))

    with pytest.raises(ValueError, match="top_k"):
        predict_text(model, "hello", vocab, ["en", "fr"], 16, torch.device("cpu"), 3)


def test_checkpoint_round_trip_for_inference(tmp_path):
    texts = ["hello", "bonjour", "hola"]
    vocab = build_char_vocab(texts)
    classes = ["en", "es", "fr"]
    model = CharacterCNN(len(vocab), len(classes))
    checkpoint_path = tmp_path / "character_cnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": vocab,
            "classes": classes,
            "max_length": 32,
        },
        checkpoint_path,
    )

    loaded_model, loaded_vocab, loaded_classes, max_length = load_predictor(
        checkpoint_path, torch.device("cpu")
    )
    predictions = predict_text(
        loaded_model, "hello", loaded_vocab, loaded_classes,
        max_length, torch.device("cpu"), top_k=1
    )

    assert len(predictions) == 1
    assert predictions[0]["language"] in classes
