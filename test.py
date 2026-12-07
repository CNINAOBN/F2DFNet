"""Evaluate the F2DFNet FULL checkpoint on paired optical–SAR images."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/best.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "configs/m4_sar.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plots", action="store_true", help="Save evaluation plots")
    parser.add_argument("--project", type=Path, default=ROOT / "runs/test")
    parser.add_argument("--name", default="F2DFNet-FULL-M4-SAR")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.weights.is_file():
        raise SystemExit(
            f"Checkpoint not found: {args.weights}. "
            "Download the checkpoint for your dataset as listed in README.md."
        )

    from ultralytics import YOLO

    metrics = YOLO(str(args.weights.resolve()), task="obb").val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=args.plots,
        project=str(args.project.resolve()),
        name=args.name,
    )
    print(f"mAP50:    {100 * metrics.box.map50:.4f}%")
    print(f"mAP75:    {100 * metrics.box.map75:.4f}%")
    print(f"mAP50-95: {100 * metrics.box.map:.4f}%")


if __name__ == "__main__":
    main()
