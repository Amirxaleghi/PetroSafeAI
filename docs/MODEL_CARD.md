# Model card

**Model:** PetroSafeAI public release 1.0.0, YOLO11m, two-class bounding-box detector. The release asset is the unchanged archived selected checkpoint.

**Intended use:** research, education and supervised experimental detection of visible helmeted or unhelmeted heads in industrial images and video.

**Not intended:** automated enforcement, personnel identification, safety certification, or replacement of human supervision. A missing detection is not proof of compliance. Occlusion, distant heads, lighting, camera angles, different helmet types and domain shift can cause errors.

**Evaluation:** see `results/summary.json` for the original metrics. General and fixed-camera warehouse splits were previously used for historical comparison, so are not independent blind tests. The warehouse samples are correlated frames from one source video. The no-helmet recall in the warehouse historical test is 79.66% (12 missed of 59); the general historical test has 42 missed of 726. The model has not been validated on an independent oil-and-gas site.

An additional cross-domain diagnostic on a separate port/augmented image dataset (509 retained test images) gave No_Helmet precision 87.24% and recall 57.63% (1,779 missed of 4,199). Custom mAP@0.50 was 46.17%, computed differently from the Ultralytics AP above. These results highlight domain shift; they do not establish site-level generalization. See `results/external_domain_diagnostic.json` and source DOI https://doi.org/10.5281/zenodo.17698258.

**Limitations:** no calibration guarantee across sites; no measurement of latency on every user device; no published personal data. Validate thresholds, privacy controls, alarm handling, false-negative risks and site-specific performance before operational use.

**Checkpoint integrity:** SHA-256 is stored in `config.json` and checked by `predict.py` and `evaluate.py` before loading. The weight file is not modified when repackaged.
