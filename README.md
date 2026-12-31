# Consensus-aware Balance Learning for Sexually Suggestive Video Classification

A PyTorch implementation of [Consensus-aware Balance Learning for Sexually Suggestive Video Classification](https://iccvm.org/2025/papers/lncs/291.pdf) (CVM 2025).

## Setup

Use Python 3.10. Training requires CUDA. Testing works on CPU or GPU.

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

## Data

Provide the SexTok split files and precomputed features under `data/`. For testing, only `test.csv` and the test visual features are required.

```text
data/
├── feature_csv/{train,val,test}.csv
├── feature_v/{train,val,test}/<class>/<f_name>.npy
└── feature_a/train/<class>/<f_name>.npz
```

Use the CSV header `f_name,s_name,c_name,gt_label` with rows such as `video_001,test,educative,0`.
Class folders are `educative` (0), `others` (1), and `suggestive` (2).
Visual files contain 512-D CLIP features. Audio files store 768-D AST features under `frame_feature`.

## Training

```bash
python train.py --data data
```

The best validation checkpoint is saved to `runs/seed_43/best.pth`.

## Testing

Run the included reproduction checkpoint from the repository root.

```bash
python evaluate.py --data data --checkpoint weights/best.pth
```

To test your own model, replace `weights/best.pth` with `runs/seed_43/best.pth`. Predictions and metrics are saved to `results/test/`.

## Results

SexTok results reported in [Tables 1 and 2 of the original paper](https://iccvm.org/2025/papers/lncs/291.pdf#page=6).

| Accuracy | Micro-P | Micro-R | Micro-F1 | Macro-P | Macro-R | Macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 86% | 97% | 81% | 88% | 85% | 84% | 84% |

| Suggestive F1 | Educative F1 | Others F1 |
| ---: | ---: | ---: |
| 81% | 82% | 90% |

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
