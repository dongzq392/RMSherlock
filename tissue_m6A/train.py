import argparse
import json
import random
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix, matthews_corrcoef,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evo import Evo
from peft import LoraConfig, TaskType
from evo_lora import get_peft_model_custom

DATA = ROOT / "data" / "tissue_m6A"
MODEL = ROOT / "model"
CHECKPOINT = MODEL / "tissue_m6A.pt"

TRAIN_TISSUES = ("heart", "liver", "brain")
TEST_TISSUE = "kidney"
FEATURE_COLS = ["ATAC_coverage", "ATAC_mean_logCPM", "ATAC_peak_count"]

SEQ_LEN, CENTER_IDX, EVO_DIM = 2001, 1000, 512
SEED, BATCH_SIZE = 42, 1
LR_LORA, LR_NEW, WEIGHT_DECAY = 1e-5, 1e-4, 0.01
VAL_RATIO = 0.15
THRESHOLD = 0.5


class EvoATAC(nn.Module):
    def __init__(self, device):
        super().__init__()
        evo_model = Evo("evo-1-131k-base")
        backbone, self.tokenizer = evo_model.model, evo_model.tokenizer
        backbone.to(device)
        backbone.eval()

        if not callable(getattr(backbone.config, "to_dict", None)):
            backbone.config.to_dict = lambda: dict(backbone.config)

        peft_config = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.1,
            task_type=TaskType.CAUSAL_LM,
            target_modules=["l1", "l2"],
        )
        self.evo_model = get_peft_model_custom(backbone, peft_config)

        self.seq_proj = nn.Sequential(
            nn.Linear(EVO_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.atac_proj = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.fusion = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, input_ids, atac):
        result = self.evo_model(input_ids)
        states = result[0] if isinstance(result, (tuple, list)) else result
        if (
            not isinstance(states, torch.Tensor)
            or states.ndim != 3
            or states.shape[1] <= CENTER_IDX
            or states.shape[-1] != EVO_DIM
        ):
            raise RuntimeError("Unexpected Evo output shape.")

        seq_feat = self.seq_proj(states[:, CENTER_IDX, :].float())
        atac_feat = self.atac_proj(atac.float())
        return self.fusion(torch.cat([seq_feat, atac_feat], dim=-1)).squeeze(-1)


def read_samples(directory, kind):
    path = directory / f"{kind}.csv"
    archive = directory / f"{kind}.zip"

    if path.is_file():
        return pd.read_csv(path)

    if archive.is_file():
        with ZipFile(archive) as zf:
            members = [
                name for name in zf.namelist()
                if name.lower().endswith(".csv")
                and not name.startswith("__MACOSX/")
                and not Path(name).name.startswith("._")
            ]
            if len(members) != 1:
                matches = [
                    name for name in members
                    if Path(name).name.lower() == f"{kind}.csv"
                ]
                if len(matches) != 1:
                    raise ValueError(f"Expected one unambiguous CSV in {archive}")
                members = matches
            with zf.open(members[0]) as handle:
                return pd.read_csv(handle)

    raise FileNotFoundError(f"Neither {path} nor {archive} exists.")


def load_tissue(tissue, data_dir=DATA):
    parts = []
    for kind, label in (("positive", 1), ("negative", 0)):
        frame = read_samples(Path(data_dir) / tissue, kind)
        required = ["sequence"] + FEATURE_COLS
        if missing := set(required) - set(frame.columns):
            raise ValueError(f"{tissue}/{kind}: missing columns {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{tissue}/{kind}: empty file")

        frame = frame[required].copy()
        valid = (
            frame["sequence"].astype("string").str.fullmatch(r"[ACGT]{2001}").fillna(False)
            & frame["sequence"].astype("string").str[CENTER_IDX].eq("A").fillna(False)
        )
        for col in FEATURE_COLS:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        valid &= np.isfinite(frame[FEATURE_COLS].to_numpy(dtype=np.float64)).all(axis=1)
        valid &= frame["ATAC_peak_count"].ge(0)
        if not valid.all():
            raise ValueError(f"{tissue}/{kind}: {(~valid).sum()} invalid rows.")
        frame["label"] = label
        frame["tissue"] = tissue
        parts.append(frame)

    return pd.concat(parts, ignore_index=True)


def split_training_data(frame, seed=SEED):
    strata = frame["tissue"] + "_" + frame["label"].astype(str)
    train, val = train_test_split(
        frame, test_size=VAL_RATIO, random_state=seed, stratify=strata
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)


def atac_array(frame):
    x = frame[FEATURE_COLS].to_numpy(dtype=np.float32).copy()
    x[:, 2] = np.log1p(x[:, 2])
    return x


def fit_atac_scaler(frame):
    scaler = StandardScaler().fit(atac_array(frame))
    return {
        "columns": FEATURE_COLS.copy(),
        "peak_count_log1p": True,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }


def transform_atac(frame, scaler):
    if scaler["columns"] != FEATURE_COLS or scaler["peak_count_log1p"] is not True:
        raise ValueError("Incompatible ATAC scaler configuration.")
    mean = np.asarray(scaler["mean"], dtype=np.float64)
    scale = np.asarray(scaler["scale"], dtype=np.float64)
    if (
        mean.shape != (3,) or scale.shape != (3,)
        or not np.isfinite(mean).all() or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Invalid ATAC scaler statistics.")
    # Match StandardScaler.transform on float32 inputs.
    x = atac_array(frame)
    x -= mean
    x /= scale
    return x


def encode_one(tokenizer, sequence):
    raw = tokenizer.tokenize(sequence)
    if isinstance(raw, dict):
        raw = raw["input_ids"]
    ids = torch.as_tensor(raw, dtype=torch.long).reshape(-1)
    if ids.numel() != SEQ_LEN:
        raise ValueError(f"Expected {SEQ_LEN} tokens, got {ids.numel()}.")
    return ids


class M6ADataset(Dataset):
    def __init__(self, frame, scaler, tokenizer):
        self.sequences = frame["sequence"].tolist()
        self.atac = torch.from_numpy(transform_atac(frame, scaler))
        self.labels = torch.tensor(frame["label"].to_numpy(), dtype=torch.float32)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return encode_one(self.tokenizer, self.sequences[i]), self.atac[i], self.labels[i]


def compute_metrics(labels, probabilities, loss):
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if not y.size or not np.isfinite(p).all():
        raise ValueError("Empty or non-finite predictions.")
    pred = (p >= THRESHOLD).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    binary = len(np.unique(y)) == 2
    return {
        "loss": float(loss),
        "ACC": float(accuracy_score(y, pred)),
        "AUC": float(roc_auc_score(y, p)) if binary else float("nan"),
        "AUPRC": float(average_precision_score(y, p)) if binary else float("nan"),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    labels, probabilities = [], []

    with torch.set_grad_enabled(training):
        for step, (ids, atac, y) in enumerate(loader, 1):
            ids, atac, y = ids.to(device), atac.to(device), y.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(ids, atac)
                loss = criterion(logits.float(), y)

            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * y.numel()
            labels.extend(y.detach().cpu().int().tolist())
            probabilities.extend(torch.sigmoid(logits.detach().float()).cpu().tolist())

            if training and step % 10 == 0:
                print(f"Batch {step}/{len(loader)}, Loss={loss.item():.4f}", flush=True)

    if not labels:
        raise ValueError("Empty DataLoader.")
    metrics = compute_metrics(labels, probabilities, loss_sum / len(labels))
    return metrics, np.asarray(labels), np.asarray(probabilities)


def report(name, metrics):
    print(name + ": " + ", ".join(
        f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
        for key, value in metrics.items()
    ), flush=True)


def is_lightweight_key(name):
    return (
        "lora_A" in name or "lora_B" in name
        or name.startswith(("seq_proj.", "atac_proj.", "fusion."))
    )


def save_lightweight_checkpoint(model, path, scaler, epoch, val_auc):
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
        "lora_A", "lora_B", "seq_proj.", "atac_proj.", "fusion."
    )):
        raise RuntimeError("Incomplete lightweight checkpoint.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "trainable_state_dict": state,
        "atac_scaler": scaler,
        "epoch": epoch,
        "val_AUROC": val_auc,
        "features": FEATURE_COLS,
        "model_name": "evo-1-131k-base",
        "lora_config": {
            "r": 4, "lora_alpha": 8, "lora_dropout": 0.1,
            "target_modules": ["l1", "l2"],
        },
    }, tmp)
    tmp.replace(path)


def load_lightweight_checkpoint(model, path, scaler_path=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get(
        "trainable_state_dict",
        checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint)),
    )
    expected = {k for k in model.state_dict() if is_lightweight_key(k)}
    missing = expected - state.keys()
    if missing:
        raise RuntimeError(f"Missing checkpoint parameters: {sorted(missing)}")

    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {result.unexpected_keys}")

    scaler = checkpoint.get("atac_scaler")
    if scaler is None:
        if scaler_path is None:
            raise ValueError("Checkpoint has no ATAC scaler. Provide --scaler with the original training scaler JSON.")
        with open(scaler_path, encoding="utf-8") as handle:
            scaler = json.load(handle)
    return scaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    train_all = pd.concat(
        [load_tissue(t, args.data_dir) for t in TRAIN_TISSUES], ignore_index=True
    )
    train_df, val_df = split_training_data(train_all, args.seed)
    scaler = fit_atac_scaler(train_df)
    print(f"Training: {len(train_df)}, Validation: {len(val_df)}")

    model = EvoATAC(device).to(device)
    train_loader = DataLoader(
        M6ADataset(train_df, scaler, model.tokenizer),
        batch_size=args.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        M6ADataset(val_df, scaler, model.tokenizer),
        batch_size=args.batch_size, shuffle=False,
    )

    trainable_lora = [
        p for n, p in model.named_parameters()
        if n.startswith("evo_model.") and p.requires_grad
    ]
    trainable_head = [
        p for n, p in model.named_parameters()
        if not n.startswith("evo_model.") and p.requires_grad
    ]
    if not trainable_lora or not trainable_head:
        raise RuntimeError("LoRA or fusion parameters are not trainable.")
    if any(p.requires_grad and not is_lightweight_key(n)
           for n, p in model.named_parameters()):
        raise RuntimeError("Unexpected unfrozen backbone parameters.")

    optimizer = AdamW([
        {"params": trainable_lora, "lr": LR_LORA},
        {"params": trainable_head, "lr": LR_NEW},
    ], weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    train_metrics, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
    val_metrics, _, _ = run_epoch(model, val_loader, criterion, device)
    report("Epoch 1 training", train_metrics)
    report("Epoch 1 validation", val_metrics)

    save_lightweight_checkpoint(
        model, args.checkpoint, scaler, epoch=1, val_auc=val_metrics["AUC"]
    )
    print(f"Saved: {args.checkpoint}")


if __name__ == "__main__":
    main()
