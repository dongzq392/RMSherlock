import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    matthews_corrcoef, roc_auc_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evo import Evo
from peft import LoraConfig, TaskType
from evo_lora import get_peft_model_custom

DATA = ROOT / "data" / "heat_shock_m6A"
MODEL = ROOT / "model"
CHECKPOINT = MODEL / "heat_shock_m6A.pth"

SEQUENCE_LENGTH = 2001
CENTER_INDEX = 1000
CONDITION_MAP = {"control": 0, "hypoxia": 1, "0": 0, "1": 1}


class EvoWithHeader(nn.Module):
    def __init__(self, device, hidden_size=512, num_classes=1):
        super().__init__()
        evo_model = Evo("evo-1-131k-base")
        model, tokenizer = evo_model.model, evo_model.tokenizer
        model.to(device)
        model.eval()

        if not callable(getattr(model.config, "to_dict", None)):
            model.config.to_dict = lambda: dict(model.config)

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
        return self.header(logits[:, CENTER_INDEX, :])


class ConditionedEvo(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.tokenizer = base_model.tokenizer

        self.condition_branch = nn.Sequential(
            nn.Linear(base_model.header.in_features + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.condition_branch[-1].weight)
        nn.init.zeros_(self.condition_branch[-1].bias)

        self._center_features = None
        self._capture_handle = base_model.header.register_forward_pre_hook(
            self._capture_header_input
        )

    def _capture_header_input(self, module, inputs):
        self._center_features = inputs[0]

    def forward(self, input_ids, conditions):
        self._center_features = None
        original_logits = self.base_model(input_ids)
        features = self._center_features
        self._center_features = None

        if features is None or features.ndim != 2:
            raise RuntimeError("Could not capture center-site features.")

        condition_features = conditions.to(
            device=features.device, dtype=features.dtype
        ).reshape(-1, 1)

        fused_features = torch.cat([features, condition_features], dim=-1)
        condition_logits = self.condition_branch(fused_features.float())
        return original_logits.reshape(-1, 1) + condition_logits


def load_dataset(path, tokenizer):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path, compression="infer")
    required = {"sequence", "label", "condition"}
    if missing := required - set(frame.columns):
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path.name}: empty dataset")

    frame = frame.copy()
    conditions = frame["condition"].astype(str).str.strip().str.lower()
    frame["condition"] = conditions.map(CONDITION_MAP)
    labels = pd.to_numeric(frame["label"], errors="raise")

    if frame["condition"].isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{path.name}: invalid binary condition or label")

    frame["condition"] = frame["condition"].astype(int)
    frame["label"] = labels.astype(int)
    frame["sequence"] = frame["sequence"].astype(str).str.strip().str.upper()

    token_ids = torch.empty((len(frame), SEQUENCE_LENGTH), dtype=torch.long)
    for i, seq in enumerate(frame["sequence"]):
        if len(seq) != SEQUENCE_LENGTH:
            raise ValueError(f"{path.name}: row {i + 2} is not 2001 nt")

        tokens = torch.as_tensor(tokenizer.tokenize(seq), dtype=torch.long)
        if tokens.ndim != 1 or tokens.numel() != SEQUENCE_LENGTH:
            raise ValueError(f"{path.name}: row {i + 2} has invalid token length")
        token_ids[i] = tokens

    dataset = TensorDataset(
        token_ids,
        torch.tensor(frame["label"].to_numpy(), dtype=torch.float32),
        torch.tensor(frame["condition"].to_numpy(), dtype=torch.long),
    )
    return dataset, frame


def calculate_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.size == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities.")

    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels, predicted, labels=[0, 1]
    ).ravel()
    two_classes = np.unique(labels).size == 2

    return {
        "accuracy": float((labels == predicted).mean()),
        "auc": float(roc_auc_score(labels, probabilities)) if two_classes else np.nan,
        "auprc": float(average_precision_score(labels, probabilities)) if two_classes else np.nan,
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all, probabilities_all = [], []

    with torch.set_grad_enabled(training):
        for step, (input_ids, labels, conditions) in enumerate(loader, 1):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            conditions = conditions.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(input_ids, conditions).reshape(-1).float()
            loss = criterion(logits, labels.float())

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.numel()
            labels_all.extend(labels.detach().cpu().tolist())
            probabilities_all.extend(torch.sigmoid(logits.detach()).cpu().tolist())

            if training and step % 10 == 0:
                print(f"Batch {step}/{len(loader)}: Loss={loss.item():.4f}")

    metrics = calculate_metrics(labels_all, probabilities_all)
    metrics["loss"] = total_loss / len(labels_all)
    return metrics, np.asarray(labels_all, dtype=int), np.asarray(probabilities_all)


def report(name, metrics):
    print(name + ": " + ", ".join(
        f"{key}={value:.4f}" if isinstance(value, (float, np.floating)) else f"{key}={value}"
        for key, value in metrics.items()
    ))


def is_lightweight_key(name):
    return (
        "lora_A" in name
        or "lora_B" in name
        or name.startswith("base_model.header.")
        or name.startswith("condition_branch.")
    )


def save_lightweight_checkpoint(model, path):
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if is_lightweight_key(name)
    }
    missing = {
        name for name, param in model.named_parameters()
        if param.requires_grad and name not in state
    }
    if missing:
        raise RuntimeError(f"Missing trainable parameters: {sorted(missing)}")
    if not all(any(part in key for key in state) for part in (
        "lora_A", "lora_B", "base_model.header.", "condition_branch."
    )):
        raise RuntimeError("Incomplete adapter or prediction heads.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_lightweight_checkpoint(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    expected = {k for k in model.state_dict() if is_lightweight_key(k)}
    missing = expected - state.keys()
    if missing:
        raise RuntimeError(f"Missing checkpoint parameters: {sorted(missing)}")

    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected parameters: {result.unexpected_keys}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-data", type=Path, default=DATA / "train_split.csv.zst")
    parser.add_argument("--validation-data", type=Path, default=DATA / "validation_split.csv")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    for path in (args.train_data, args.validation_data):
        if not path.is_file():
            raise FileNotFoundError(path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    full_model = ConditionedEvo(EvoWithHeader(args.device)).to(args.device)
    train_data, train_frame = load_dataset(args.train_data, full_model.tokenizer)
    val_data, val_frame = load_dataset(args.validation_data, full_model.tokenizer)

    site_columns = ["chrom", "position", "strand"]
    if all(set(site_columns).issubset(frame.columns) for frame in (train_frame, val_frame)):
        train_sites = set(train_frame[site_columns].itertuples(index=False, name=None))
        val_sites = set(val_frame[site_columns].itertuples(index=False, name=None))
        if train_sites & val_sites:
            raise ValueError("Training and validation sets share genomic sites.")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        [p for p in full_model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=1e-4,
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics, _, _ = run_epoch(
            full_model, train_loader, criterion, args.device, optimizer
        )
        val_metrics, _, _ = run_epoch(
            full_model, val_loader, criterion, args.device
        )
        report(f"Epoch {epoch} training", train_metrics)
        report(f"Epoch {epoch} validation", val_metrics)

    save_lightweight_checkpoint(full_model, args.checkpoint)
    print(f"Saved: {args.checkpoint}")


if __name__ == "__main__":
    main()
