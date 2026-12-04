# Training and evaluation

Inference requires only the released checkpoint. The following is optional and intended for researchers with an NVIDIA GPU (originally RTX 3090, Ubuntu 24.04, Python 3.12, PyTorch 2.7.1 + CUDA 12.6, Ultralytics 8.3.161). Use a fresh project directory, at least 20 GB free disk, the exact source archive and a compatible driver. The training scripts are Linux/GPU-oriented; Windows/CPU is intended for inference and evaluation, not this full training pipeline.

## Evaluate the released checkpoint

After preparing the dataset as described in DATA.md and installing the dependencies:

```bash
python evaluate.py --split test --device cpu
python evaluate.py --split warehouse_test --device 0 --batch 4
```

The evaluator uses Ultralytics AP plus separate one-to-one class-specific IoU>=0.5 matching at the frozen confidence thresholds. Results are saved to `predictions/`. CPU/GPU precision differences may affect numbers slightly.

## Train a new checkpoint

Download the original `yolo11m.pt` from the official Ultralytics assets release if automatic download is unavailable. Use the same dataset archive and run from the repository root:

```bash
python prepare_data.py
python train_base.py
python train_final.py
```

The first training stage initializes from standard pretrained YOLO11m weights (640 px, 80 planned epochs, AdamW, LR 0.001). The second stage adapts to warehouse images (800 px, 40 planned epochs, AdamW, LR 0.00025, patience 12, seed 42, mosaic 0.30), evaluates candidates on validation and freezes the selected thresholds before optional historical tests. The archived training ended after 27 adaptation epochs. Exact hyperparameters are in `results/training_args.yaml`.

The original selection code is retained with portable project paths and neutral stage names. The first stage now skips intermediate test evaluation; final validation selection uses the same rule. A newly trained initialization checkpoint is accepted and its hash is recorded; stochastic training and GPU/library differences prevent bitwise reproduction. Only the selected released weight is distributed, not intermediate checkpoints. Retraining does not overwrite the release asset under `weights/`.

The final stage requires the exact source ZIP digest and a CUDA GPU with at least 20 GiB visible memory. Model/threshold selection uses general and warehouse validation sets; historical test evaluation can be disabled with `PETRO_HISTORICAL_TEST=0 python train_final.py`. The original training pipeline and the new portable inference/evaluation wrappers have not been rerun in this packaging environment.
