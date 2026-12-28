"""Train the BEV model on recorded episodes; writes bev.pt, bev.onnx and metrics.json."""

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from data import IGNORE, Episodes
from metrics import Metrics
from model import FREE, OCCUPIED, UNKNOWN, BevModel, export
from scenario_runner import bev
from torch.nn import functional as F

# Few cells are occupied, and missing one is worse than a false alarm.
CLASS_WEIGHTS = {FREE: 1.0, OCCUPIED: 5.0, UNKNOWN: 1.0}
GRID_VALUES = np.zeros(3, dtype=np.int8)
GRID_VALUES[[FREE, OCCUPIED, UNKNOWN]] = bev.FREE, bev.OCCUPIED, bev.UNKNOWN


def validate(model, loader, device):
    model.eval()
    metrics = Metrics()
    with torch.inference_mode():
        for images, labels in loader:
            probability = model(images.to(device)).softmax(1)[:, OCCUPIED].cpu().numpy()
            for p, label in zip(probability, labels.numpy()):
                metrics.add(p, GRID_VALUES[label])
    return metrics.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=pathlib.Path, nargs="+", required=True)
    parser.add_argument("--val", type=pathlib.Path, nargs="+", required=True,
                        help="record these in another building: neighbouring poses in the "
                             "same one look alike and hide overfitting")
    parser.add_argument("--output", type=pathlib.Path, default="/models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    shared = {p.resolve() for p in args.train} & {p.resolve() for p in args.val}
    if shared:
        parser.error(f"used for both training and validation: {', '.join(map(str, shared))}")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, validation = Episodes(args.train, augment=True), Episodes(args.val)
    if len(training) < args.batch:
        parser.error(f"{len(training)} training samples do not fill a batch")
    options = {"batch_size": args.batch, "num_workers": args.workers,
               "pin_memory": device.type == "cuda"}
    train_loader = torch.utils.data.DataLoader(
        training, shuffle=True, drop_last=True, **options)
    val_loader = torch.utils.data.DataLoader(validation, **options)

    model = BevModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.rate, total_steps=args.epochs * len(train_loader))
    weights = torch.tensor([CLASS_WEIGHTS[c] for c in range(3)], device=device)
    print(f"{len(training)} training and {len(validation)} validation samples on {device}",
          flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        total = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                scores = model(images)
            loss = F.cross_entropy(scores.float(), labels, weights, ignore_index=IGNORE)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"the loss became {loss.item()} in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        result = {"epoch": epoch, "loss": total / len(train_loader),
                  **validate(model, val_loader, device),
                  "seconds": round(time.monotonic() - started, 1)}
        print(json.dumps(result), flush=True)
        if (result["iou"] or 0.0) > best:
            best = result["iou"] or 0.0
            torch.save(model.state_dict(), args.output / "bev.pt")
            export(model, args.output / "bev.onnx")
            (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
