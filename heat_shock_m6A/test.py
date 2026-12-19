import argparse
from pathlib import Path

import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader

from train_heat_shock_m6A import (
    DATA, CHECKPOINT, EvoWithHeader, ConditionedEvo,
    load_dataset, load_lightweight_checkpoint,
    run_epoch, calculate_metrics, report,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", type=Path, default=DATA / "test_split.csv")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "test_predictions.csv",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for path in (args.data, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    model = ConditionedEvo(EvoWithHeader(args.device)).to(args.device)
    load_lightweight_checkpoint(model, args.checkpoint)
    model.eval()

    dataset, frame = load_dataset(args.data, model.tokenizer)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    metrics, labels, probabilities = run_epoch(
        model, loader, nn.BCEWithLogitsLoss(), args.device
    )
    report("Overall test", metrics)

    for condition, name in [(0, "Control"), (1, "Hypoxia")]:
        mask = frame["condition"].to_numpy() == condition
        if mask.any():
            report(name, calculate_metrics(labels[mask], probabilities[mask]))

    predictions = frame.copy()
    predictions["true_label"] = labels
    predictions["predicted_probability"] = probabilities
    predictions["predicted_label"] = (probabilities >= 0.5).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
