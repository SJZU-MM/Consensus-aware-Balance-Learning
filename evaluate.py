import argparse
import csv
import json
from pathlib import Path

import torch

from data import CLASSES, load_split
from metrics import evaluate, predict
from model import AVFusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/epoch_08.pth"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = AVFusion()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(args.device)
    names, data = load_split(args.data, args.split, args.device)
    logits = predict(model, data["video"])
    report = evaluate(data["labels"], logits.argmax(1))
    output = args.output or Path("results") / args.split
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["f_name", "label", "prediction", *CLASSES])
        for name, label, prob in zip(names, data["labels"].tolist(), logits.softmax(1).tolist()):
            writer.writerow([name, label, prob.index(max(prob)), *prob])
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "evaluation.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
