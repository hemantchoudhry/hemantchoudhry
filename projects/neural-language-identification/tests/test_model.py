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
