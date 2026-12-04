# Dataset and attribution

Download the original archive from Mendeley Data (version 1): https://data.mendeley.com/datasets/3gsccdgbjw/1 — DOI: https://doi.org/10.17632/3gsccdgbjw.1.

Álvarez Sánchez, Arturo; García González, Sergio; Cruz García, David; Villarrubia González, Gabriel (2026), *Helmet Detection Dataset for Industrial Warehouses: Hard Hat Workers Extended with Proprietary Warehouse Video Frames*, Mendeley Data, V1. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.

Original Hard Hat Workers dataset: Northeastern University, China, distributed via https://universe.roboflow.com/object-detection/hard-hat-workers. The accompanying dataset documentation declares CC0 for the base dataset. Warehouse video frames are from Esalab, Universidad de Salamanca. Cite the original sources and respect privacy and source-specific terms. This repository does not redistribute images or annotations.

The published source contains 7,830 images (7,035 general, 795 warehouse). COCO source categories 0=head, 1=helmet were converted to YOLO classes 1=No_Helmet, 0=Helmet. Exact duplicates and possible cross-split near duplicates were screened. The warehouse split remains chronological: training frames 1–570, validation 581–733, test 744–815, with gaps of ten frames. All are from one video.

| Split | General | Warehouse | Total |
|---|---:|---:|---:|
| Training, unique | 4847 | 570 | 5417 |
| Validation | 1404 | 153 | 1557 |
| Historical test | 706 | 72 | 778 |

Each warehouse training frame is included twice to increase domain representation, making 5,987 training entries. This does not create independent observations. The deduplication heuristic does not prove scene independence or perfect annotation quality.

Place the original downloaded ZIP (not its extracted folder) at `downloads/helmet_dataset_v1.zip`, then run `python prepare_data.py` in the repository. The exact archived ZIP SHA-256 is `f506db54ad03383ee1a4b1afaba36bddbd3348b45c6076940d1f9838cffb2b96`; repackaging the ZIP changes its digest. The final training script requires the matching archive. If the source changes, do not claim exact reproduction. Evaluation should be performed on the recorded source splits.
## External Cross-Domain Diagnostic Dataset

Benítez, Ignacio (2025). *Helmet image data for risk and safety monitoring in port environments*. Zenodo, Version 1.

DOI: https://doi.org/10.5281/zenodo.17698258

The dataset was used for external cross-domain diagnostic evaluation. It was not included in the released model's training dataset.

The source contains augmented images and references underlying datasets with separate licensing and attribution requirements.

See `results/external_domain_diagnostic.json` for the archived evaluation settings and results.
