import torch
from src.data import build_char_vocab, encode_text
from src.model import CharacterCNN

def test_character_encoding_is_fixed_length_and_handles_unknowns():
    vocab = build_char_vocab(["hello"])
    encoded = encode_text("hello?", vocab, max_length=12)
    assert len(encoded) == 12
    assert encoded[5] == vocab["<UNK>"]
    assert encoded[-1] == vocab["<PAD>"]

def test_character_cnn_output_shape_and_gradients():
    model = CharacterCNN(vocab_size=20, num_classes=4)
    logits = model(torch.randint(0, 20, (3, 32)))
    assert logits.shape == (3, 4)
    logits.sum().backward()
    assert model.classifier.weight.grad is not None

from src.data import stratified_split


def test_split_is_reproducible_disjoint_and_covers_all_rows():
    texts = [f"sample {i}" for i in range(80)]
    labels = [label for label in ("en", "es", "fr", "de") for _ in range(20)]
    first = stratified_split(texts, labels, seed=19)
    second = stratified_split(texts, labels, seed=19)
    assert first[3] == second[3]
    train, valid, test = first[:3]
    assert len(train[0]) == 64
    assert len(valid[0]) == 8
    assert len(test[0]) == 8
    assert set(train[0]).isdisjoint(valid[0])
    assert set(train[0]).isdisjoint(test[0])
    assert set(valid[0]).isdisjoint(test[0])
