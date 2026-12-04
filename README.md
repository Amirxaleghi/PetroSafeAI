# PetroSafeAI

Vision-based safety helmet detection for industrial environments. The released detector identifies visible helmeted heads (`Helmet`) and visible heads without safety helmets (`No_Helmet`) using a fine-tuned YOLO11m model. It is a research prototype, not a certified safety system.

## Quick start

1. Download the source from **Code → Download ZIP** and extract it, or clone this repository.
2. Download `petrosafeai-helmet.pt` from the repository's **Releases → v1.0.0 → Assets**. Create a `weights` folder beside `predict.py` and place the file there.
3. Install Python 3.12 (64-bit recommended). Open a terminal in the project directory. CPU-only inference is supported by the interface; a CUDA-enabled NVIDIA GPU is recommended for speed.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe predict.py --source "C:\path\to\photo.jpg"
```

Linux/macOS (CPU):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python predict.py --source /path/to/photo.jpg
```

For GPU use, install the matching PyTorch CUDA build using https://pytorch.org/get-started/locally/ and check `torch.cuda.is_available()` before selecting `--device 0`. Example commands (after activating the environment):

```bash
python predict.py --source photo.jpg --device 0
python predict.py --source recording.mp4 --device cpu
python predict.py --source 0 --device cpu
```

Press Q to stop the webcam. Results are saved under `predictions/`. Video output has no audio. The inference script verifies the exact released weight SHA-256 before loading it. Only load trusted PyTorch checkpoints. No dataset or training is needed for inference.

## Model and evaluation

| Setting | Value |
|---|---|
| Architecture | Ultralytics YOLO11m |
| Input size | 800 px |
| Classes | 0 Helmet; 1 No_Helmet |
| Helmet confidence threshold | 0.45 |
| No_Helmet confidence threshold | 0.40 |
| NMS IoU / max detections | 0.70 / 300 |
| Training entries | 5,987 (5,417 unique images) |
| Adaptation optimizer | AdamW, initial LR 0.00025 |
| Planned / completed adaptation epochs | 40 / 27 |

Archived results for the released checkpoint:

| Metric | General test (706 images) | Warehouse test (72 frames) |
|---|---:|---:|
| mAP@0.50 | 97.41% | 92.60% |
| mAP@0.50:0.95 | 70.07% | 51.05% |
| No_Helmet precision (fixed threshold) | 91.57% | 94.00% |
| No_Helmet recall (fixed threshold) | 94.21% | 79.66% |
| No_Helmet TP / FP / FN | 684 / 63 / 42 | 47 / 3 / 12 |

The AP metrics and fixed-threshold operational metrics are different measures. Test splits were previously used for historical comparison, not fresh blinded tests. Warehouse frames originate from one camera/video; the results cannot establish generalization across industrial sites. No oil-and-gas field validation has been completed. An absence of detections does not establish compliance.

An additional cross-domain diagnostic on a separate port/augmented image dataset (509 retained test images) gave No_Helmet precision 87.24% and recall 57.63% (1,779 missed of 4,199). Custom mAP@0.50 was 46.17%, computed differently from the Ultralytics AP above. These results highlight domain shift; they do not establish site-level generalization. See `results/external_domain_diagnostic.json` and source DOI https://doi.org/10.5281/zenodo.17698258.

![Archived training curves](results/training_curves.png)

The released checkpoint was selected after experimentation with multiple training and inference settings, using validation data for selection. See [model card](docs/MODEL_CARD.md), [data and attribution](docs/DATA.md), [training and evaluation](docs/TRAINING.md), and the [archived metrics](results/summary.json).

## Citation and licensing

Use the citation information in `CITATION.cff` and cite the original dataset and Ultralytics YOLO11. Dataset files are not included. The intended public release license is AGPL-3.0, subject to the project owner's approval and addition of the official license text before publication. See [license notice](docs/LICENSE_NOTICE.md). The dataset has its own license and attribution requirements.

## Safety

This research model detects visible heads, not PPE fit, other protective equipment, identity or overall safety. Human review and site-specific validation remain necessary before any operational use.
