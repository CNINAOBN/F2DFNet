"""Train the F2DFNet FULL oriented detector on paired optical–SAR images."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "configs/f2dfnet_full.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "configs/m4_sar.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/m4_sar_full_train.yaml")
    parser.add_argument("--device", default="0", help="GPU index, comma-separated indices, or cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=ROOT / "runs/train")
    parser.add_argument("--name", default="F2DFNet-FULL-M4-SAR")
    parser.add_argument("--epochs", type=int, help="Override the training configuration")
    parser.add_argument("--batch", type=int, help="Override the training configuration")
    parser.add_argument("--imgsz", type=int, help="Override the training configuration")
    return parser.parse_args()


def main():
    args = parse_args()

    from ultralytics import YOLO
    from ultralytics.utils import yaml_load

    settings = yaml_load(args.config)
    settings.update(
        data=str(args.data.resolve()),
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
    )
    for option in ("epochs", "batch", "imgsz"):
        value = getattr(args, option)
        if value is not None:
            settings[option] = value

    YOLO(str(args.model.resolve()), task="obb").train(**settings)


if __name__ == "__main__":
    main()
