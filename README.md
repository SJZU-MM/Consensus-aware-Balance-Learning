# Consensus-aware Balance Learning for Sexually Suggestive Video Classification

A PyTorch implementation of [Consensus-aware Balance Learning for Sexually Suggestive Video Classification](https://iccvm.org/2025/papers/lncs/291.pdf) (CVM 2025).

The model uses audio features to guide visual representation learning during training. Validation and testing require only visual features.

## Setup

Tested with Python 3.10, PyTorch 2.1.2+cu118, and NumPy 1.26.4 on an NVIDIA GeForce RTX 4090. Training requires CUDA. Evaluation supports both CUDA and CPU.

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

## Data

Prepare the SexTok split files and precomputed CLIP and AST features in the following directory structure.

```text
data/
├── feature_csv/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── feature_v/
│   ├── train/<class>/<f_name>.npy
│   ├── val/<class>/<f_name>.npy
│   └── test/<class>/<f_name>.npy
└── feature_a/
    └── train/<class>/<f_name>.npz
```

The dataset and feature extraction models are not included. Each CSV contains one row per video. The reference split uses 700 training, 100 validation, and 200 test videos.

```csv
f_name,s_name,c_name,gt_label
video_001,train,educative,0
video_002,train,others,1
video_003,train,suggestive,2
```

- `f_name` is the video ID without a file extension. `s_name` is `train`, `val`, or `test`.
- `c_name` matches the `<class>` directory. The label mapping is `educative` → 0, `others` → 1, and `suggestive` → 2.
- Visual features are 512-dimensional CLIP embeddings stored in NumPy `.npy` files.
- Audio features are 768-dimensional AST embeddings stored under the key `frame_feature` in `.npz` files.

The loader resamples each sequence to 800 frames and averages 16-frame windows with a stride of 8. It uses 99 complete windows and averages the final 8 valid frames for the 100th time step.

## Repository Structure

```text
.
├── weights/
│   └── best.pth
├── data.py             # Feature loading and temporal sampling
├── model.py            # Audio and visual encoders, classifier, and losses
├── metrics.py          # Classification metrics and confusion matrix
├── train.py            # Training and validation
├── evaluate.py         # Checkpoint evaluation
├── requirements.txt
├── .gitignore
└── README.md
```

## Training

Run the following command from the repository root. It trains the model with seed 43 and saves the checkpoint with the highest validation Macro-F1.

```bash
python train.py --data data
```

The default run writes `epochs.csv`, `selection.json`, and `validation.pth` to `runs/seed_43/`. Ties in validation Macro-F1 are resolved by lower validation loss, then by the earlier epoch.

To retain all 20 checkpoints, including epoch 8, use a separate output directory.

```bash
python train.py --data data --seeds 43 --save-all --output runs/all_epochs
```

The following settings follow [Sections 4.3 and 4.7 of the paper](https://iccvm.org/2025/papers/lncs/291.pdf#page=6).

| Parameter | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 6 × 10⁻⁵ |
| Batch size | 16 |
| Sequence length before pooling | 800 |
| Window size / stride | 16 / 8 |
| Sequence length after pooling | 100 |
| Distribution consistency weight (λ₁) | 0.01 |
| Feature consistency weight (λ₂) | 0.9 |
| Maximum class margin (θ) | 0.5 |
| Target-class scale (β) | 30 |

This release trains for 20 epochs. Each modality has a single-layer LSTM with 512 hidden units and a 256-dimensional Gaussian representation. The two branches draw independent standard Gaussian noise. The variance layer uses an initial bias of 1.0 and adds 0.001 after ReLU. The classifier uses a 512 → 128 → 3 MLP. The balanced loss applies the margin and scale to the true class after softmax.

## Testing

Evaluate the released checkpoint on the test set.

```bash
python evaluate.py --data data --split test --checkpoint weights/epoch_08.pth
```

After default training, evaluate the validation-selected checkpoint in a separate output directory.

```bash
python evaluate.py --data data --split test --checkpoint runs/seed_43/validation.pth --output results/validation_selected
```

Use `--split val` to evaluate the validation set or `--device cpu` to run on CPU. By default, the script writes `predictions.csv` and `evaluation.json` to `results/<split>/`.

Accuracy, Macro metrics, and per-class F1 use all samples. The primary Micro metrics exclude samples whose true label is `others`. The `alt_micro` field also reports precision, recall, and F1 when predictions of either target class on true `others` samples count as false positives.

## Results

The following scores are the authors' reported results for the proposed method on SexTok, taken from the **Ours** rows in [Tables 1 and 2 of the original paper](https://iccvm.org/2025/papers/lncs/291.pdf#page=6).

### Table 1. Overall classification performance

| Accuracy | Micro-P | Micro-R | Micro-F1 | Macro-P | Macro-R | Macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 86% | 97% | 81% | 88% | 85% | 84% | 84% |

### Table 2. F1 by class

| Suggestive | Educative | Others |
| ---: | ---: | ---: |
| 81% | 82% | 90% |

## Pretrained Weights

The separately distributed checkpoint comes from the reproduction run with seed 43. Place it at `weights/epoch_08.pth` and run `python evaluate.py` to obtain its test scores. To recreate this checkpoint, use `runs/all_epochs/seed_43/epoch_08.pth` from the `--save-all` command above.

Epoch 8 was selected after reviewing test accuracy and agreement with the published results. The default training command selects `validation.pth` using validation data only.

## Citation

If you use this implementation in your research, please cite the [published paper](https://doi.org/10.1007/978-981-96-5809-1_10).

```bibtex
@inproceedings{zhou2025consensus,
  author    = {Zhou, Di and Li, Jiahui and Wang, Haiying and Burns, Matthew and Liu, Meng},
  title     = {Consensus-Aware Balance Learning for Sexually Suggestive Video Classification},
  booktitle = {Computational Visual Media},
  series    = {Lecture Notes in Computer Science},
  volume    = {15663},
  pages     = {173--191},
  year      = {2025},
  publisher = {Springer},
  doi       = {10.1007/978-981-96-5809-1_10}
}
```
