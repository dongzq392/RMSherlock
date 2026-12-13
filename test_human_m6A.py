import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from evo import Evo
from peft import LoraConfig, TaskType
from evo_lora import get_peft_model_custom


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "human_m6A"
TEST_FILE = DATA_DIR / "test.csv"
CHECKPOINT_PATH = ROOT / "outputs" / "human_m6A_lora_head.pth"
RESULT_PATH = ROOT / "outputs" / "human_m6A_test_results.json"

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


def read_test_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {path}")

    df = pd.read_csv(path, compression="infer")

    if {"positive_sequence", "negative_sequence"}.issubset(df.columns):
        positive = df["positive_sequence"].dropna().astype(str).tolist()
        negative = df["negative_sequence"].dropna().astype(str).tolist()
        return positive + negative, [1] * len(positive) + [0] * len(negative)

    if {"sequence", "label"}.issubset(df.columns):
        clean = df.dropna(subset=["sequence", "label"])
        sequences = clean["sequence"].astype(str).tolist()
        labels = clean["label"].astype(int).tolist()
        if not set(labels).issubset({0, 1}):
            raise ValueError("The label column must contain only 0 and 1.")
        return sequences, labels

    raise ValueError(
        "Unsupported test CSV columns. Expected either "
        "'positive_sequence'/'negative_sequence' or 'sequence'/'label'. "
        f"Found: {list(df.columns)}"
    )


def prepare_test_dataset(path, tokenizer):
    sequences, labels = read_test_csv(path)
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
        raise ValueError(f"No valid test sequences in {path}.")

    print(
        f"Test data: retained={len(valid_labels)}, skipped={skipped}, "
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
        "auc": float(roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2 else None,
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Test the human m6A classifier.")
    parser.add_argument("--test-data", type=Path, default=TEST_FILE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = EvoWithHeader(device).to(device)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=False)

    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys}")

    missing_trainable = [
        key for key in incompatible.missing_keys
        if "lora_A" in key or "lora_B" in key or key.startswith("header.")
    ]
    if missing_trainable:
        raise RuntimeError(f"Checkpoint is missing trainable parameters: {missing_trainable}")

    model.eval()
    dataset = prepare_test_dataset(args.test_data, model.tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    labels_all, probabilities_all = [], []

    with torch.no_grad():
        for batch_index, (batch_inputs, batch_labels) in enumerate(loader):
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device).float()

            logits = model(batch_inputs[:, :MODEL_INPUT_LENGTH])
            loss = criterion(logits, batch_labels.reshape_as(logits))
            total_loss += loss.item()

            probabilities = torch.sigmoid(logits).float().cpu().numpy().reshape(-1)
            labels = batch_labels.cpu().numpy().reshape(-1)
            probabilities_all.extend(probabilities.tolist())
            labels_all.extend(labels.tolist())

            if batch_index % 10 == 0:
                print(f"Test batch {batch_index}: loss={loss.item():.4f}")

    metrics = calculate_metrics(labels_all, probabilities_all)
    metrics["loss"] = total_loss / max(len(loader), 1)
    metrics["n_test"] = len(dataset)

    print("\nTest results")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Results saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()
