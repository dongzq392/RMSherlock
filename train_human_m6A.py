import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

from evo import Evo
from peft import LoraConfig, TaskType
from evo_lora import get_peft_model_custom


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "human_m6A"
MODEL = ROOT / "model"

EXPECTED_SEQUENCE_LENGTH = 2001
MODEL_INPUT_LENGTH = 2001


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
        model = get_peft_model_custom(model, peft_config)
        self.evo_model = model
        self.tokenizer = tokenizer
        self.header = nn.Linear(hidden_size, num_classes).to(torch.bfloat16)

    def forward(self, input_ids):
        logits, _ = self.evo_model(input_ids)
        output = self.header(logits[:, 1000, :])
        return output


def prepare_dataset(sequences, labels, tokenizer, device, max_len=EXPECTED_SEQUENCE_LENGTH):
    input_ids_list = []
    labels_list = []
    skipped = 0
    processed = 0

    for i, (seq, label) in enumerate(zip(sequences, labels)):
        if pd.isna(seq) or seq is None:
            skipped += 1
            continue

        seq = str(seq).strip().upper()
        if len(seq) != max_len:
            print(
                f"Warning: Abnormal sequence length at line {i}: "
                f"{len(seq)}, expected {max_len}, skipping"
            )
            skipped += 1
            continue

        try:
            tokens = tokenizer.tokenize(seq)
            if len(tokens) != MODEL_INPUT_LENGTH:
                print(
                    f"Warning: Tokenized length at line {i}: "
                    f"{len(tokens)}, expected {MODEL_INPUT_LENGTH}, skipping"
                )
                skipped += 1
                continue
            input_ids = torch.tensor(tokens, dtype=torch.long).to(device)
            input_ids_list.append(input_ids)
            labels_list.append(int(label))
            processed += 1
        except Exception as exc:
            print(f"Warning: Tokenization failed at line {i}: {exc}, skipping")
            skipped += 1

        if processed > 0 and processed % 1000 == 0:
            print(f"{processed} items processed, {skipped} items skipped")

    print(
        f"\nPreprocessing completed: successfully processed {processed} "
        f"items, skipped {skipped} items"
    )

    if not input_ids_list:
        raise ValueError("No valid sequence data is available!")

    input_ids_tensor = torch.stack(input_ids_list)
    labels_tensor = torch.tensor(labels_list, dtype=torch.float32).to(device)
    return input_ids_tensor, labels_tensor, processed, skipped


def load_dataset(path, tokenizer, device):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, compression="infer")

    if {"positive_sequence", "negative_sequence"}.issubset(df.columns):
        positive = df["positive_sequence"].dropna().tolist()
        negative = df["negative_sequence"].dropna().tolist()
        sequences = positive + negative
        labels = [1] * len(positive) + [0] * len(negative)
    elif {"sequence", "label"}.issubset(df.columns):
        valid = df.dropna(subset=["sequence", "label"])
        sequences = valid["sequence"].tolist()
        labels = valid["label"].astype(int).tolist()
    else:
        raise ValueError(
            f"Unsupported columns in {path}: {list(df.columns)}. "
            "Expected positive_sequence/negative_sequence or sequence/label."
        )

    if not set(labels).issubset({0, 1}):
        raise ValueError(f"Labels in {path} must be binary (0/1).")

    inputs, targets, _, _ = prepare_dataset(
        sequences, labels, tokenizer, device
    )
    return TensorDataset(inputs, targets)


def train_epoch(model, dataloader, criterion, optimizer, device, use_range):
    model.train()

    total_loss = 0
    correct = 0
    total = 0
    TP = 0
    TN = 0
    FP = 0
    FN = 0
    all_labels = []
    all_probs = []

    for batch_idx, (batch_input, batch_labels) in enumerate(dataloader):
        batch_input = batch_input.to(device)
        batch_labels = batch_labels.to(device).float()

        optimizer.zero_grad()
        outputs = model(batch_input[:, 0:MODEL_INPUT_LENGTH])
        probabilities = torch.sigmoid(outputs)

        loss = criterion(outputs, batch_labels.reshape_as(outputs))
        predicted = (probabilities.reshape(-1) > 0.5).long()
        all_probs.extend(probabilities.detach().cpu().float().reshape(-1).numpy())
        all_labels.extend(batch_labels.cpu().float().numpy())

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        correct += (predicted == batch_labels).sum().item()
        TP += ((predicted == 1) & (batch_labels == 1)).sum().item()
        TN += ((predicted == 0) & (batch_labels == 0)).sum().item()
        FP += ((predicted == 1) & (batch_labels == 0)).sum().item()
        FN += ((predicted == 0) & (batch_labels == 1)).sum().item()
        total += batch_labels.size(0)

        if batch_idx % 10 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")

    return (
        total_loss / len(dataloader), correct / total,
        TP, TN, FP, FN, all_labels, all_probs
    )


def evaluate_epoch(model, dataloader, criterion, device, use_range, mode="Validation"):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    TP = 0
    TN = 0
    FP = 0
    FN = 0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_idx, (batch_input, batch_labels) in enumerate(dataloader):
            batch_input = batch_input.to(device)
            batch_labels = batch_labels.to(device).float()

            outputs = model(batch_input[:, 0:MODEL_INPUT_LENGTH])
            probabilities = torch.sigmoid(outputs)
            loss = criterion(outputs, batch_labels.reshape_as(outputs))
            predicted = (probabilities.reshape(-1) > 0.5).long()

            all_probs.extend(probabilities.detach().cpu().float().reshape(-1).numpy())
            all_labels.extend(batch_labels.cpu().float().numpy())
            total_loss += loss.item()

            correct += (predicted == batch_labels).sum().item()
            TP += ((predicted == 1) & (batch_labels == 1)).sum().item()
            TN += ((predicted == 0) & (batch_labels == 0)).sum().item()
            FP += ((predicted == 1) & (batch_labels == 0)).sum().item()
            FN += ((predicted == 0) & (batch_labels == 1)).sum().item()
            total += batch_labels.size(0)

            if batch_idx % 10 == 0:
                print(f"batch:{batch_idx}, Loss:{loss.item():.4f}")

    accuracy = correct / total
    print(f"{mode} set accuracy: {accuracy:.4f}")

    return (
        total_loss / len(dataloader), accuracy,
        TP, TN, FP, FN, all_labels, all_probs
    )


def report(name, result):
    loss, acc, tp, tn, fp, fn, labels, probs = result
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    print(
        f"{name}: Loss={loss:.4f}, Accuracy={acc:.4f}, "
        f"TP={tp}, TN={tn}, FP={fp}, FN={fn}, AUC={auc:.4f}"
    )


def save_lightweight_checkpoint(model, save_path):
    lightweight_state_dict = {
        name: param.detach().cpu().clone()
        for name, param in model.state_dict().items()
        if "lora_A" in name
        or "lora_B" in name
        or name.startswith("header.")
    }

    missing_params = [
        name for name, param in model.named_parameters()
        if param.requires_grad and name not in lightweight_state_dict
    ]
    if missing_params:
        raise RuntimeError(f"Missing trainable parameters: {missing_params}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lightweight_state_dict, save_path)
    print(f"Saved lightweight checkpoint: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-data", type=Path, default=DATA / "train.csv")
    parser.add_argument("--val-data", type=Path, default=DATA / "val.csv")
    args = parser.parse_args()

    device = args.device
    full_model = EvoWithHeader(device).to(device)

    train_dataset = load_dataset(args.train_data, full_model.tokenizer, device)
    val_dataset = load_dataset(args.val_data, full_model.tokenizer, device)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    MODEL.mkdir(parents=True, exist_ok=True)

    #Due to the high cost of training time and the high degree of fit in the first round of training, the performance improvement in the second round of training is minimal.
    #Considering these factors, this work only conducts 2 epochs of training.
    for epoch in range(1, 3):
        optimizer = AdamW(
            full_model.parameters(),
            lr=1e-4,
            weight_decay=0.01
        )

        train_result = train_epoch(
            full_model, train_loader, criterion,
            optimizer, device, slice(0, 512)
        )
        report(f"Epoch {epoch} training", train_result)

        val_result = evaluate_epoch(
            full_model, val_loader, criterion,
            device, slice(0, 512), mode="Validation"
        )
        report(f"Epoch {epoch} validation", val_result)

    # Save only one final lightweight checkpoint after both epochs.
    save_lightweight_checkpoint(
        full_model,
        MODEL / "human_m6A.pth"
    )


if __name__ == "__main__":
    main()
