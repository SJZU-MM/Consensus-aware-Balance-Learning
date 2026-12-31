import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import AUDIO_DIM, VISUAL_DIM

CLASSES = ("educative", "others", "suggestive")


def manifest(root, split):
    path = root / "feature_csv" / f"{split}.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    names = set()
    for row in rows:
        name, label = row["f_name"], int(row["gt_label"])
        if not name or name in names or Path(name).name != name or row["s_name"] != split:
            raise ValueError(f"Invalid or duplicate sample in {path}: {name}")
        if label not in range(3) or row["c_name"] != CLASSES[label]:
            raise ValueError(f"Label mismatch for {name}")
        names.add(name)
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def pool(array, dim):
    frames = torch.from_numpy(array).float().reshape(-1, dim)
    if not len(frames):
        raise ValueError("Empty feature sequence")
    if len(frames) > 800:
        indices = torch.linspace(0, len(frames) - 1, 800).round().long()
        frames = frames.index_select(0, indices)
    elif len(frames) < 800:
        frames = F.interpolate(
            frames.T.unsqueeze(0), size=800, mode="linear", align_corners=True
        ).squeeze(0).T
    # 99 complete windows and one mean over the final 8 valid frames.
    complete = F.avg_pool1d(frames.T.unsqueeze(0), 16, 8).squeeze(0).T
    tail = frames[-8:].mean(0, keepdim=True)
    pooled = torch.cat((complete, tail))
    if pooled.shape != (100, dim):
        raise ValueError(f"Expected 100 pooled features, got {pooled.shape}")
    return pooled


def load_split(root, split, device):
    rows = manifest(root, split)
    video, audio = [], []
    for row in rows:
        key = Path(split) / row["c_name"] / row["f_name"]
        visual = np.load(root / "feature_v" / f"{key}.npy", allow_pickle=False)
        video.append(pool(visual, VISUAL_DIM))
        if split == "train":
            with np.load(root / "feature_a" / f"{key}.npz", allow_pickle=False) as archive:
                audio.append(pool(archive["frame_feature"], AUDIO_DIM))

    tensors = {
        "video": torch.stack(video),
        "labels": torch.tensor([int(row["gt_label"]) for row in rows]),
    }
    if audio:
        tensors["audio"] = torch.stack(audio)
    if not all(torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError(f"Nonfinite data in {split}")
    return [row["f_name"] for row in rows], {k: v.to(device) for k, v in tensors.items()}
