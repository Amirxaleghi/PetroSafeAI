"""Evaluate the released model on the prepared source splits."""
import argparse
import json
from pathlib import Path
from predict import load_config, verify_weight, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["valid", "warehouse_valid", "test", "warehouse_test"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/petrosafeai-helmet.pt")
    args = parser.parse_args()
    config = load_config()
    verify_weight(args.weights, config)
    from ultralytics import YOLO
    import numpy as np
    from train_base import ground_truth, match, counts_at

    data = ROOT / "dataset"
    ready = json.loads((data / "ready.json").read_text())
    expected = set(ready["files"][args.split])
    model = YOLO(str(args.weights))
    common = dict(imgsz=config["imgsz"], conf=0.001, iou=config["predict_nms_iou"],
                  max_det=config["max_det"], device=args.device, half=args.device != "cpu", batch=args.batch)
    result = model.val(data=str(data / (args.split + ".yaml")), workers=0, plots=False, **common)
    ap = dict(mAP50=float(result.box.map50), mAP50_95=float(result.box.map),
              precision=float(result.box.mp), recall=float(result.box.mr))
    matches, counts, seen = [], [0, 0], set()
    for r in model.predict(str(data / "images" / args.split), stream=True, verbose=False,
                           agnostic_nms=False, **common):
        name = Path(r.path).name
        if name not in expected or name in seen:
            raise ValueError(f"Unexpected image: {name}")
        seen.add(name)
        h, w = r.orig_shape
        gt = ground_truth(data / "labels" / args.split / (Path(name).stem + ".txt"), w, h)
        for c in range(2):
            counts[c] += int((gt[:, 4] == c).sum())
        b = r.boxes
        pred = np.column_stack((b.xyxy.float().cpu().numpy(), b.conf.float().cpu().numpy(),
                                b.cls.float().cpu().numpy())) if b is not None and len(b) else np.empty((0, 6))
        matches.extend(match(gt, pred))
    if seen != expected:
        raise ValueError("Evaluation split incomplete")
    thresholds = [config["thresholds"][n] for n in ("Helmet", "No_Helmet")]
    report = dict(split=args.split, images=len(seen), ap=ap,
                  operating_points=counts_at(matches, counts, thresholds))
    out = ROOT / "predictions" / (args.split + "_metrics.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
