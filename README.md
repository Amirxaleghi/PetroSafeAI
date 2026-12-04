# PetroSafeAI

**Deep Learning-Based Safety Helmet Detection for Industrial Environments**

![Version](https://img.shields.io/badge/Version-v1.0.0-blue)
[![Tests](https://github.com/Amirxaleghi/PetroSafeAI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Amirxaleghi/PetroSafeAI/actions/workflows/tests.yml)
![Model](https://img.shields.io/badge/Model-YOLO11m-orange)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red)
![License](https://img.shields.io/badge/License-AGPL--3.0-green)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)

## Overview

PetroSafeAI is a deep learning-based computer vision project designed for automated safety helmet detection in industrial environments.

The project uses a fine-tuned Ultralytics YOLO11m object detection model to identify two classes:

- **Helmet:** Visible heads wearing safety helmets.
- **No_Helmet:** Visible heads without safety helmets.

The system supports image, video, and real-time webcam inference, providing a research foundation for AI-assisted occupational safety monitoring.

PetroSafeAI is a research prototype and is not a certified industrial safety system.

## Detection Examples

The following images demonstrate actual inference results generated using the released PetroSafeAI v1.0.0 model.

| Helmet Detection | No Helmet Detection |
|:---:|:---:|
| ![Helmet Detection](examples/helmet_detection.jpg) | ![No Helmet Detection](examples/no_helmet_detection.jpg) |
| Three helmeted heads detected | One head without a safety helmet detected |
| Confidence: 0.88, 0.90, 0.89 | Confidence: 0.83 |

These examples illustrate multi-object detection and both supported detection classes in construction-related scenes.

Displayed confidence scores represent individual predictions, not overall model accuracy. These qualitative examples do not constitute independent performance validation.

## Key Features

- YOLO11m-based object detection
- Safety helmet and no-helmet detection
- Image, video, and real-time webcam inference
- CPU and NVIDIA GPU support
- Pretrained model weights
- Class-specific confidence thresholds
- Configurable inference parameters
- Automatic saving of detection results
- Model weight integrity verification using SHA-256
- Training and evaluation scripts
- Dataset preparation tools
- Cross-domain performance analysis
- Technical and research documentation

## Official Release

**Current Version: v1.0.0 – Research Release**

- [Official Release Page](https://github.com/Amirxaleghi/PetroSafeAI/releases/tag/v1.0.0)
- [Download Pretrained Model Weights](https://github.com/Amirxaleghi/PetroSafeAI/releases/download/v1.0.0/petrosafeai-helmet.pt)
- [Download Source Code](https://github.com/Amirxaleghi/PetroSafeAI/archive/refs/tags/v1.0.0.zip)

The pretrained model is available as a separate release asset.

No dataset download or model retraining is required for inference.

## Model Specifications

| Specification | Value |
|---|---|
| Project | PetroSafeAI |
| Architecture | Ultralytics YOLO11m |
| Framework | PyTorch |
| Task | Object Detection |
| Number of Classes | 2 |
| Class 0 | Helmet |
| Class 1 | No_Helmet |
| Parameters | 20,054,550 |
| Layers | 231 |
| Reported Computational Complexity | 68.3 GFLOPs |
| Configured Input Size | 800 px |
| Helmet Confidence Threshold | 0.45 |
| No_Helmet Confidence Threshold | 0.40 |
| NMS IoU Threshold | 0.70 |
| Maximum Detections | 300 |
| Model Format | PyTorch (.pt) |
| Model Filename | petrosafeai-helmet.pt |
| File Size | 40,516,012 bytes |

## Model Training

The released detector was developed through experimentation with multiple training and inference configurations.

| Training Parameter | Value |
|---|---|
| Base Architecture | YOLO11m |
| Training Entries | 5,987 |
| Unique Training Images | 5,417 |
| Adaptation Optimizer | AdamW |
| Initial Learning Rate | 0.00025 |
| Planned Adaptation Epochs | 40 |
| Completed Adaptation Epochs | 27 |

The released checkpoint was selected using validation data during the model development process.

### Training Curves

![Archived training curves](results/training_curves.png)

Additional information about the training methodology is available in [Training and Evaluation](docs/TRAINING.md).

## Model Performance

The following results represent the archived evaluation metrics for the released checkpoint.

| Metric | General Test | Warehouse Test |
|---|---:|---:|
| Test Samples | 706 images | 72 frames |
| mAP@0.50 | 97.41% | 92.60% |
| mAP@0.50:0.95 | 70.07% | 51.05% |
| No_Helmet Precision | 91.57% | 94.00% |
| No_Helmet Recall | 94.21% | 79.66% |
| No_Helmet True Positives | 684 | 47 |
| No_Helmet False Positives | 63 | 3 |
| No_Helmet False Negatives | 42 | 12 |

Precision and recall values reported for the No_Helmet class correspond to fixed-threshold operational metrics. These metrics should be distinguished from Average Precision (AP), which summarizes performance across confidence thresholds.

The test splits were previously used for historical comparison and do not constitute fresh blinded test sets.

The warehouse evaluation frames originate from a single camera/video source. Therefore, these results do not establish generalization across different industrial facilities.

## External Cross-Domain Evaluation

An additional cross-domain diagnostic evaluation was conducted on a separate port/augmented image dataset to investigate model behavior under domain shift.

| Metric | External Dataset |
|---|---:|
| Retained Test Images | 509 |
| No_Helmet Precision | 87.24% |
| No_Helmet Recall | 57.63% |
| Custom mAP@0.50 | 46.17% |
| No_Helmet Ground Truth Instances | 4,199 |
| Missed No_Helmet Instances | 1,779 |

The custom mAP@0.50 calculation used in this diagnostic differs from the Ultralytics AP calculation reported in the primary evaluation.

These results demonstrate the potential impact of domain shift and highlight the importance of site-specific validation before practical deployment.

Additional information:

- [External Domain Diagnostic Results](results/external_domain_diagnostic.json)
- [External Dataset – Zenodo](https://doi.org/10.5281/zenodo.17698258)

## Getting Started

### 1. Download the Project

Clone the repository:

```bash
git clone https://github.com/Amirxaleghi/PetroSafeAI.git
cd PetroSafeAI
```

Alternatively, select **Code → Download ZIP** on the repository page and extract the downloaded archive.

For the exact published version, download the source code from the [v1.0.0 Release](https://github.com/Amirxaleghi/PetroSafeAI/releases/tag/v1.0.0).

### 2. Download the Pretrained Model

Download:

[petrosafeai-helmet.pt](https://github.com/Amirxaleghi/PetroSafeAI/releases/download/v1.0.0/petrosafeai-helmet.pt)

Create a directory named `weights` beside `predict.py` and place the downloaded model inside it.

The relevant project structure should be:

```text
PetroSafeAI/
├── predict.py
├── requirements.txt
├── README.md
├── weights/
│   └── petrosafeai-helmet.pt
├── docs/
└── results/
```

### 3. Install Python

Python 3.12 (64-bit) is recommended.

Download Python from:

https://www.python.org/downloads/

### 4. Install Dependencies

#### Windows (PowerShell)

Open PowerShell in the project directory and run:

```powershell
py -3.12 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### Linux/macOS (CPU)

```bash
python3.12 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

For NVIDIA GPU acceleration, install the appropriate CUDA-enabled PyTorch build for your system.

Official PyTorch installation guide:

https://pytorch.org/get-started/locally/

CUDA availability can be checked using:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Usage

The following commands assume that the virtual environment has been activated.

On Windows PowerShell, activate the environment using:

```powershell
.\.venv\Scripts\Activate.ps1
```

Alternatively, use `.\.venv\Scripts\python.exe` instead of `python` in the following commands without activating the environment.

### Image Detection

```bash
python predict.py --source photo.jpg --device cpu
```

### Video Detection

```bash
python predict.py --source recording.mp4 --device cpu
```

### Real-Time Webcam Detection

```bash
python predict.py --source 0 --device cpu
```

Press **Q** to stop webcam inference.

### NVIDIA GPU Inference

```bash
python predict.py --source photo.jpg --device 0
```

A compatible CUDA-enabled PyTorch installation is required.

### Inference with an Absolute File Path

Windows:

```powershell
python predict.py --source "C:\path\to\photo.jpg"
```

Linux/macOS:

```bash
python predict.py --source /path/to/photo.jpg
```

### Detection Results

Inference results are automatically saved under:

```text
predictions/
```

Saved video outputs do not include audio.

No dataset preparation or model training is required to run the pretrained detector.

## Model Weight Integrity

The released pretrained model can be verified using its SHA-256 checksum.

**Filename:** `petrosafeai-helmet.pt`

**File size:** 40,516,012 bytes

**SHA-256:**

```text
69f698233f4e9607d97892d0fcdae657f6deda3f030628740c26d31adc3666f4
```

### Verify on Windows (PowerShell)

```powershell
Get-FileHash .\weights\petrosafeai-helmet.pt -Algorithm SHA256
```

### Verify on Windows (Command Prompt)

```cmd
certutil -hashfile weights\petrosafeai-helmet.pt SHA256
```

### Verify on Linux

```bash
sha256sum weights/petrosafeai-helmet.pt
```

### Verify on macOS

```bash
shasum -a 256 weights/petrosafeai-helmet.pt
```

The calculated checksum should match the SHA-256 value provided above.

The inference script also verifies the expected checksum before loading the released checkpoint.

Only load trusted PyTorch model files.

## Documentation

Additional technical information and research documentation are available in the following files:

| Document | Description |
|---|---|
| [Model Card](docs/MODEL_CARD.md) | Model characteristics, intended use, and limitations |
| [Data and Attribution](docs/DATA.md) | Dataset information and attribution |
| [Training and Evaluation](docs/TRAINING.md) | Training methodology and evaluation details |
| [Archived Results](results/summary.json) | Archived model performance metrics |
| [External Domain Diagnostic](results/external_domain_diagnostic.json) | Cross-domain evaluation results |
| [License Notice](docs/LICENSE_NOTICE.md) | Licensing and attribution information |
| [Citation Information](CITATION.cff) | Research citation information |

## Intended Applications

PetroSafeAI provides a research foundation for computer vision applications such as:

- Industrial safety monitoring
- Personal protective equipment detection
- AI-assisted occupational safety inspection
- Manufacturing and warehouse safety research
- Industrial computer vision research
- Workplace safety analytics
- Development of intelligent safety monitoring systems

These applications represent potential research and development directions rather than validated operational deployments.

## Research Status and Limitations

PetroSafeAI v1.0.0 is an initial research release.

Model performance may vary depending on:

- Lighting conditions
- Camera position and viewing angle
- Image resolution
- Partial occlusion
- Distance from the camera
- Helmet appearance and design
- Environmental conditions
- Differences between training and deployment domains

No oil-and-gas field validation has been completed.

The model detects visible heads and their apparent helmet status. It does not evaluate helmet fit, other protective equipment, personal identity, or overall workplace safety.

An absence of detections does not establish safety compliance.

Further site-specific validation, independent evaluation, and human supervision are required before operational deployment.

## Future Development

Potential future research directions include:

- Improvement of No_Helmet recall under domain shift
- Evaluation across multiple industrial environments
- Expansion of industrial training datasets
- Optimization of inference speed
- Improved robustness under challenging environmental conditions
- Integration with industrial camera systems
- Investigation of additional PPE detection capabilities
- Development of intelligent safety monitoring dashboards

## Citation

If you use PetroSafeAI in academic research, publications, or related development projects, please cite the project using the information provided in [CITATION.cff](CITATION.cff).

Repository:

https://github.com/Amirxaleghi/PetroSafeAI

Please also acknowledge the original datasets and the Ultralytics YOLO11 framework where applicable.

## License

The v1.0.0 release declares the GNU Affero General Public License v3.0 (AGPL-3.0).

See [LICENSE](LICENSE) and [License Notice](docs/LICENSE_NOTICE.md) for additional information.

Dataset files are not included in this repository and remain subject to their respective licenses and attribution requirements.

## Acknowledgments

- Ultralytics YOLO11
- PyTorch
- OpenCV
- Original dataset authors and contributors
- Open-source computer vision and machine learning communities

## Safety Disclaimer

PetroSafeAI is intended for research and educational purposes.

It is not a certified safety system and must not replace professional safety supervision, established industrial safety procedures, or regulatory compliance requirements.

Any practical deployment requires independent validation under the intended operating conditions.

---

**PetroSafeAI | Artificial Intelligence for Industrial Safety Research | v1.0.0**
