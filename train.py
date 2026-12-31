import argparse
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from data import load_split
from metrics import evaluate, predict
from model import AVFusion, BalancedLoss


def train_epoch(model, loss_fn, optimizer, data, generator):
    model.train()
    device = data["labels"].device
    n = len(data["labels"])
    order = torch.randperm(n, generator=generator).to(device)
    totals = torch.zeros(4, device=device)
    for ids in order.split(16):
        video = data["video"].index_select(0, ids)
        audio = data["audio"].index_select(0, ids)
        labels = data["labels"].index_select(0, ids)
        optimizer.zero_grad(set_to_none=True)
        losses = loss_fn(model(video, audio), labels)
        if not losses[0].isfinite():
            raise FloatingPointError("Nonfinite training loss")
        losses[0].backward()
        optimizer.step()
        totals += torch.stack(losses).detach() * len(ids)
    return (totals / n).tolist()


def train(train_data, val_data, seed, output, device, save_all):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = AVFusion().to(device)
    counts = torch.bincount(train_data["labels"].cpu(), minlength=3)
    loss_fn = BalancedLoss(counts).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5)
    generator = torch.Generator().manual_seed(seed)
    best = (float("-inf"), float("-inf"))
    with (output / "epochs.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "balance", "kl", "similarity",
                         "val_loss", "val_acc", "val_macro_f1"])
        for epoch in range(1, 21):
            losses = train_epoch(model, loss_fn, optimizer, train_data, generator)
            logits = predict(model, val_data["video"])
            labels = val_data["labels"]
            val_loss = F.cross_entropy(logits, labels).item()
            predicted = logits.argmax(1)
            acc = (predicted == labels).float().mean().item() * 100
            macro = evaluate(labels, predicted)["metrics"]["Macro-F1"]
            if save_all:
                torch.save(model.state_dict(), output / f"epoch_{epoch:02d}.pth")
            if (macro, -val_loss) > best:
                best = (macro, -val_loss)
                best_epoch = epoch
                torch.save(model.state_dict(), output / "validation.pth")
            writer.writerow([epoch, *losses, val_loss, acc, macro])
            log.flush()
            print(f"seed={seed} epoch={epoch:02d} loss={losses[0]:.5f} "
                  f"val_acc={acc:.2f} val_macro_f1={macro:.4f} best={best_epoch}")
    selection = dict(seed=seed, epoch=best_epoch, val_macro_f1=best[0], val_loss=-best[1])
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[43])
    parser.add_argument("--save-all", action="store_true", help="Also save one checkpoint per epoch")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA-enabled PyTorch installation")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    for seed in args.seeds:
        if (args.output / f"seed_{seed}").exists():
            parser.error("Run already exists. Choose a new --output directory.")
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    print("GPU", torch.cuda.get_device_name(device), "PyTorch", torch.__version__)
    train_names, training = load_split(args.data, "train", device)
    val_names, validation = load_split(args.data, "val", device)
    if set(train_names).intersection(val_names):
        raise ValueError("Training and validation splits overlap")
    print("Training samples", len(train_names), "validation samples", len(val_names))
    selections = [
        train(training, validation, seed, args.output / f"seed_{seed}", device, args.save_all)
        for seed in args.seeds
    ]
    best = max(selections, key=lambda row: (row["val_macro_f1"], -row["val_loss"]))
    print("Best validation checkpoint:", args.output / f"seed_{best['seed']}" / "validation.pth")


if __name__ == "__main__":
    main()
