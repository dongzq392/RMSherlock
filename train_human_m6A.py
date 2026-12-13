import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from evo import Evo
from peft import LoraConfig, TaskType
from evo_lora import get_peft_model_custom


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "human_m6A"
TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "val.csv"
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_PATH = OUTPUT_DIR / "human_m6A_lora_head.pth"
LOG_PATH = OUTPUT_DIR / "human_m6A_training_log.json"

EXPECTED_SEQUENCE_LENGTH = 2001
MODEL_INPUT_LENGTH = 2000
BATCH_SIZE = 1


class EvoWithHeader(nn.Module):
    def __init__(self, device, hidden_size=512, num_classes=1):
        super().__init__()
        evo_model = Evo("evo-1-131k-base")
        model, tokenizer = evo_model.model, evo_model.tokenizer
        model.to(device)
        model.eval()

        peft_config = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.1,
            task_type=TaskType.CAUSAL_LM,
            target_modules=["l1", "l2"],
        )
        self.evo_model = get_peft_model_custom(model, peft_config)
        self.tokenizer = tokenizer
        self.header = nn.Linear(hidden_size, num_classes).to(torch.bfloat16)

    def forward(self, input_ids):
        logits, _ = self.evo_model(input_ids)
        return self.header(logits[:, 1000, :])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    # pandas reads .csv.zst when the zstandard package is installed.
    df = pd.read_csv(path, compression="infer")

    if {"positive_sequence", "negative_sequence"}.issubset(df.columns):
        positive = df["positive_sequence"].dropna().astype(str).tolist()
        negative = df["negative_sequence"].dropna().astype(str).tolist()
        sequences = positive + negative
        labels = [1] * len(positive) + [0] * len(negative)
        return sequences, labels

    if {"sequence", "label"}.issubset(df.columns):
        clean = df.dropna(subset=["sequence", "label"])
        sequences = clean["sequence"].astype(str).tolist()
        labels = clean["label"].astype(int).tolist()
        if not set(labels).issubset({0, 1}):
            raise ValueError(f"{path}: label column must contain only 0 and 1.")
        return sequences, labels

    raise ValueError(
        f"Unsupported columns in {path}. Expected either "
        "'positive_sequence'/'negative_sequence' or 'sequence'/'label'. "
        f"Found: {list(df.columns)}"
    )


def prepare_dataset(path, tokenizer):
    sequences, labels = read_split_csv(path)
    input_ids_list, valid_labels = [], []
    skipped = 0

    for index, (sequence, label) in enumerate(zip(sequences, labels)):
        sequence = str(sequence).strip().upper()
        if not sequence or len(sequence) != EXPECTED_SEQUENCE_LENGTH:
            skipped += 1
            continue

        try:
            token_ids = tokenizer.tokenize(sequence)
            if len(token_ids) < MODEL_INPUT_LENGTH:
                skipped += 1
                continue
            input_ids_list.append(torch.as_tensor(token_ids, dtype=torch.long))
            valid_labels.append(int(label))
        except Exception as exc:
            print(f"Skipping sequence {index}: tokenization failed: {exc}")
            skipped += 1

    if not input_ids_list:
        raise ValueError(f"No valid sequences in {path}.")

    print(
        f"{path.name}: retained={len(valid_labels)}, skipped={skipped}, "
        f"positive={sum(valid_labels)}, negative={len(valid_labels)-sum(valid_labels)}"
    )
    return TensorDataset(
        torch.stack(input_ids_list),
        torch.tensor(valid_labels, dtype=torch.float32),
    )


def calculate_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities > 0.5).astype(np.int64)

    metrics = {
        "accuracy": float((predictions == labels).mean()),
        "TP": int(((predictions == 1) & (labels == 1)).sum()),
        "TN": int(((predictions == 0) & (labels == 0)).sum()),
        "FP": int(((predictions == 1) & (labels == 0)).sum()),
        "FN": int(((predictions == 0) & (labels == 1)).sum()),
    }
    metrics["auc"] = (
        float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2 else None
    )
    return metrics


def run_epoch(model, loader, criterion, device, optimizer=None, mode="Validation"):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all, probabilities_all = [], []

    for batch_index, (batch_inputs, batch_labels) in enumerate(loader):
        batch_inputs = batch_inputs.to(device)
        batch_labels = batch_labels.to(device).float()

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(batch_inputs[:, :MODEL_INPUT_LENGTH])
            loss = criterion(logits, batch_labels.reshape_as(logits))
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        probabilities = torch.sigmoid(logits).detach().float().cpu().numpy().reshape(-1)
        labels = batch_labels.detach().cpu().numpy().reshape(-1)
        probabilities_all.extend(probabilities.tolist())
        labels_all.extend(labels.tolist())

        if batch_index % 10 == 0:
            print(f"{mode} batch {batch_index}: loss={loss.item():.4f}")

    metrics = calculate_metrics(labels_all, probabilities_all)
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


def save_lightweight_checkpoint(model, path):
    state = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.state_dict().items()
        if "lora_A" in name
        or "lora_B" in name
        or name.startswith("header.")
    }

    missing = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and name not in state
    ]
    if missing:
        raise RuntimeError(
            "Some trainable parameters are missing from the lightweight "
            f"checkpoint: {missing}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"Saved final lightweight checkpoint: {path} "
          f"({path.stat().st_size / 1024**2:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Train the human m6A classifier.")
    parser.add_argument("--train-data", type=Path, default=TRAIN_FILE)
    parser.add_argument("--val-data", type=Path, default=VAL_FILE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = EvoWithHeader(device).to(device)
    train_dataset = prepare_dataset(args.train_data, model.tokenizer)
    val_dataset = prepare_dataset(args.val_data, model.tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    history = []

    #Due to the high cost of training time and the high degree of fit in the first round of training, the performance improvement in the second round of training is minimal.
    #Considering these factors, this work only conducts 2 epochs of training.
    for epoch in range(1, 3):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_metrics = run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, mode="Train"
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, device,
            optimizer=None, mode="Validation"
        )

        print(f"Train: {train_metrics}")
        print(f"Validation: {val_metrics}")
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })

    # Save once, after the second epoch.
    save_lightweight_checkpoint(model, CHECKPOINT_PATH)
    LOG_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("Training completed.")


if __name__ == "__main__":
    main()
