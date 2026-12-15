"""Train and evaluate a character-CNN language identifier."""
from __future__ import annotations
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from data import LanguageDataset, build_char_vocab, load_texts_and_labels, stratified_split
from model import CharacterCNN

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def evaluate(model, loader, device, class_names):
    model.eval()
    targets, predictions, confidences = [], [], []
    with torch.no_grad():
        for token_ids, labels in loader:
            logits = model(token_ids.to(device))
            probabilities = torch.softmax(logits, dim=1)
            confidences.extend(probabilities.max(dim=1).values.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "report": classification_report(
            targets, predictions, labels=list(range(len(class_names))),
            target_names=class_names, output_dict=True, zero_division=0
        ),
    }
    return metrics, targets, predictions, confidences


def main(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    texts, labels = load_texts_and_labels(args.dataset, args.dataset_revision)
    train, valid, test, split_indices = stratified_split(texts, labels, args.seed)
    vocab = build_char_vocab(train[0])  # fit on training text only
    classes = sorted(set(labels)); label_to_id = {label: idx for idx, label in enumerate(classes)}
    def loader(partition, shuffle):
        ds = LanguageDataset(*partition, vocab, label_to_id, args.max_length)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)
    train_loader, valid_loader, test_loader = loader(train, True), loader(valid, False), loader(test, False)
    model = CharacterCNN(len(vocab), len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_f1, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); running_loss = 0.0; examples = 0
        for token_ids, targets in train_loader:
            token_ids, targets = token_ids.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(token_ids), targets)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0); optimizer.step()
            running_loss += loss.item() * targets.size(0); examples += targets.size(0)
        vm, _, _, _ = evaluate(model, valid_loader, device, classes)
        row = {"epoch": epoch, "train_loss": running_loss / max(examples, 1),
               "validation_accuracy": vm["accuracy"], "validation_macro_f1": vm["macro_f1"]}
        history.append(row); print(json.dumps(row))
        if vm["macro_f1"] > best_f1:
            best_f1 = vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience: break
    if best_state is None: raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state); test_metrics, test_targets, test_predictions, test_confidences = evaluate(model, test_loader, device, classes)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "vocab": vocab, "classes": classes,
                "max_length": args.max_length}, out / "character_cnn.pt")
    with (out / "split_indices.json").open("w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, **split_indices}, f, indent=2)
    with (out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "dataset_revision": args.dataset_revision, "seed": args.seed, "device": str(device),
                   "source_split": "train", "official_validation_and_test_splits_used": False,
                   "train_size": len(train[0]), "validation_size": len(valid[0]),
                   "test_size": len(test[0]), "best_validation_macro_f1": best_f1,
                   "test": test_metrics, "history": history}, f, indent=2)
    with (out / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "true_label", "predicted_label", "confidence", "correct"])
        for text, true_id, pred_id, confidence in zip(
            test[0], test_targets, test_predictions, test_confidences
        ):
            writer.writerow([
                text, classes[true_id], classes[pred_id], confidence,
                true_id == pred_id,
            ])
    matrix = confusion_matrix(
        test_targets, test_predictions, labels=list(range(len(classes)))
    )
    with (out / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label", *classes])
        for label, row in zip(classes, matrix.tolist()):
            writer.writerow([label, *row])
    print(json.dumps({"test_accuracy": test_metrics["accuracy"], "test_macro_f1": test_metrics["macro_f1"],
                      "test_weighted_f1": test_metrics["weighted_f1"]}, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="papluca/language-identification")
    parser.add_argument("--dataset-revision", default=None, help="Optional immutable Hugging Face dataset commit revision.")
    parser.add_argument("--epochs", type=int, default=20); parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128); parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=256); parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="artifacts"); parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.max_length < 7:
        parser.error("epochs/patience must be positive and max-length must be at least 7")
    main(args)
