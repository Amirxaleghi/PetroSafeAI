"""Run the released helmet detector on a local image, video or webcam."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def verify_weight(path, config):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != config["weight_sha256"]:
        raise ValueError("Weight SHA-256 mismatch; use the official release asset.")


def filter_result(result, config):
    """Apply the two operational confidence thresholds after class-aware NMS."""
    boxes = result.boxes
    if boxes is not None and len(boxes):
        scores, classes = boxes.conf, boxes.cls
        thresholds = config["thresholds"]
        keep = ((classes == 0) & (scores >= thresholds["Helmet"])) | (
            (classes == 1) & (scores >= thresholds["No_Helmet"]))
        result.boxes = boxes[keep]
    return result


def prediction(model, frame, config, device):
    result = model.predict(frame, imgsz=config["imgsz"], conf=0.001,
                           iou=config["predict_nms_iou"], max_det=config["max_det"],
                           device=device, half=device != "cpu", agnostic_nms=False,
                           verbose=False)[0]
    return filter_result(result, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Image/video path, or 0 for webcam")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/petrosafeai-helmet.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions")
    parser.add_argument("--device", default="cpu", help="cpu or CUDA index, e.g. 0")
    parser.add_argument("--show", action="store_true", help="Display the live/video result; Q quits")
    args = parser.parse_args()
    config = load_config()
    verify_weight(args.weights, config)

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if dict(model.names) != {0: "Helmet", 1: "No_Helmet"}:
        raise ValueError("Unexpected model classes")
    args.output.mkdir(parents=True, exist_ok=True)
    source = 0 if args.source == "0" else args.source
    if source != 0 and not Path(source).is_file():
        parser.error("Source file not found")
    if source != 0 and Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        frame = cv2.imread(source)
        if frame is None:
            raise ValueError("Could not read image")
        result = prediction(model, frame, config, args.device)
        out = args.output / (Path(source).stem + "_detected.jpg")
        if not cv2.imwrite(str(out), result.plot()):
            raise OSError(f"Could not write {out}")
        print(out)
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise OSError("Could not open video source")
    writer = None
    out = args.output / ("webcam_detected.mp4" if source == 0 else Path(source).stem + "_detected.mp4")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 240:
            fps = 25.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated = prediction(model, frame, config, args.device).plot()
            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise OSError("Could not open output video writer")
            writer.write(annotated)
            if args.show or source == 0:
                cv2.imshow("PetroSafeAI", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show or source == 0:
            cv2.destroyAllWindows()
    if writer is None:
        raise RuntimeError("No frames decoded")
    print(out)


if __name__ == "__main__":
    main()
