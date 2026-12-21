import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import (
    DATA, CHECKPOINT, TEST_TISSUE, BATCH_SIZE, THRESHOLD,
    EvoATAC, M6ADataset, load_tissue, load_lightweight_checkpoint,
    run_epoch, report,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--scaler", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "kidney_test_predictions.csv",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    device = torch.device(args.device)
    frame = load_tissue(TEST_TISSUE, args.data_dir)

    model = EvoATAC(device).to(device)
    scaler = load_lightweight_checkpoint(model, args.checkpoint, args.scaler)
    model.eval()

    dataset = M6ADataset(frame, scaler, model.tokenizer)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    metrics, labels, probabilities = run_epoch(
        model, loader, nn.BCEWithLogitsLoss(), device
    )
    report("Kidney test", metrics)

    predictions = frame.copy()
    predictions["true_label"] = labels
    predictions["probability"] = probabilities
    predictions["predicted_label"] = (probabilities >= THRESHOLD).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
