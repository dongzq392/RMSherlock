import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from train_pan_species_m6A import EvoWithHeader, load_dataset, evaluate_epoch, report, DATA, MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=MODEL / "pan_species_m6A.pth")
    args = parser.parse_args()
    model = EvoWithHeader(args.device).to(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    expected = {k for k in model.state_dict() if "lora_A" in k or "lora_B" in k or k.startswith("header.")}
    missing = expected - state.keys()
    if missing:
        raise RuntimeError(f"Missing adapter/head parameters: {sorted(missing)}")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {result.unexpected_keys}")
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    for species in ("SaccharomycesCerevisiae", "SusScrofa"):
        dataset = load_dataset(DATA / f"{species}.txt", model.tokenizer, args.device)
        loader = DataLoader(dataset, batch_size=1, shuffle=False)
        report(species, evaluate_epoch(model, loader, criterion, args.device, slice(0, 512), mode="Test"))

if __name__ == "__main__":
    main()
