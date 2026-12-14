import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train_human_m6A import (
    EvoWithHeader,
    load_dataset,
    evaluate_epoch,
    report,
    DATA,
    MODEL,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MODEL / "human_m6A.pth"
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        default=DATA / "test.csv"
    )
    args = parser.parse_args()

    model = EvoWithHeader(args.device).to(args.device)

    state = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True
    )

    expected = {
        key for key in model.state_dict()
        if "lora_A" in key
        or "lora_B" in key
        or key.startswith("header.")
    }
    missing = expected - state.keys()
    if missing:
        raise RuntimeError(
            f"Missing adapter/head parameters: {sorted(missing)}"
        )

    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(
            f"Unexpected checkpoint keys: {result.unexpected_keys}"
        )

    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    test_dataset = load_dataset(
        args.test_data,
        model.tokenizer,
        args.device
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False
    )

    test_result = evaluate_epoch(
        model,
        test_loader,
        criterion,
        args.device,
        slice(0, 512),
        mode="Test"
    )
    report("Human m6A independent test", test_result)


if __name__ == "__main__":
    main()
