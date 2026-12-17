"""Fine-tune YOLO to detect the cricket ball, from a dataset in YOLO format
(e.g. a Roboflow Universe export in 'YOLOv11' / 'YOLOv8' format).

The dataset may contain several classes (ball, bat, stumps, player...). Only the
ball class is kept: a single-class model learns the tiny ball better.

Usage (Colab, GPU runtime):
    python scripts/train_ball_detector.py --data /content/datasets/cricket-ball/data.yaml
    # quick check that everything runs:  --epochs 1 --imgsz 640
Then use the printed best.pt with track_balls.py --model.
"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml


def ball_only_dataset(data_yaml: Path, out: Path, ball_name: str | None) -> Path:
    """Copy the dataset's label files keeping only the ball class (as class 0);
    images are linked, not copied. Returns the new data.yaml."""
    cfg = yaml.safe_load(data_yaml.read_text())
    names = cfg["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if ball_name:
        ball = [i for i, n in names.items() if str(n).lower() == ball_name.lower()]
    else:
        ball = [i for i, n in names.items() if "ball" in str(n).lower()]
    if not ball:
        sys.exit(f"no ball class found in {names}; pass --ball-class with the right name")
    print(f"classes in dataset: {names}\nkeeping as 'ball': {[names[i] for i in ball]}")

    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    new = {"path": str(out.resolve()), "names": {0: "ball"}}
    counts = {}
    for split in ("train", "val", "test"):
        if split not in cfg or not cfg[split]:
            continue
        rel = str(cfg[split])
        # Roboflow exports say '../train/images' although the folders sit next to data.yaml
        tries = [Path(rel), root / rel, data_yaml.parent / rel,
                 data_yaml.parent / rel.replace("../", "", 1), root / rel.replace("../", "", 1)]
        img_dir = next((t.resolve() for t in tries if t.exists()), None)
        if img_dir is None:
            print(f"  {split}: folder not found ({rel}), skipped")
            continue
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        o_img, o_lbl = out / split / "images", out / split / "labels"
        o_img.mkdir(parents=True, exist_ok=True)
        o_lbl.mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            dst = o_img / img.name
            if not dst.exists():
                try:
                    dst.symlink_to(img.resolve())
                except OSError:
                    shutil.copy(img, dst)
            lines = []
            lf = lbl_dir / (img.stem + ".txt")
            if lf.exists():
                for line in lf.read_text().splitlines():
                    parts = line.split()
                    if parts and int(float(parts[0])) in ball:
                        lines.append(" ".join(["0"] + parts[1:]))
            (o_lbl / (img.stem + ".txt")).write_text("\n".join(lines))
            n_img += 1
            n_box += len(lines)
        new[split] = f"{split}/images"
        counts[split] = (n_img, n_box)
    for split, (ni, nb) in counts.items():
        print(f"  {split}: {ni} images, {nb} ball boxes")
    if "val" not in new:
        new["val"] = new["train"]
        print("  (no validation split: validating on train - add one for honest numbers)")
    path = out / "data.yaml"
    path.write_text(yaml.safe_dump(new, sort_keys=False))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml of the downloaded dataset")
    ap.add_argument("--ball-class", help="exact class name of the ball (default: any name containing 'ball')")
    ap.add_argument("--model", default="yolo11s.pt", help="starting weights (yolo11n.pt is faster, yolo11m.pt better)")
    ap.add_argument("--imgsz", type=int, default=1280, help="the ball is tiny: train at high resolution")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = as large as the GPU allows")
    ap.add_argument("--name", default="ball")
    ap.add_argument("--work", default="datasets/ball_only")
    args = ap.parse_args()

    from ultralytics import YOLO
    data = ball_only_dataset(Path(args.data), Path(args.work), args.ball_class)
    model = YOLO(args.model)
    model.train(data=str(data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                patience=20, name=args.name, exist_ok=True,
                scale=0.3, mosaic=1.0, fliplr=0.5)      # mild zoom: keep the ball small
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(data), imgsz=args.imgsz, verbose=False)
    print(f"\nball detector: precision {metrics.box.mp:.3f}  recall {metrics.box.mr:.3f}  "
          f"mAP50 {metrics.box.map50:.3f}")
    print(f"best weights: {best}")
    print(f"next: python scripts/track_balls.py ... --model {best}")


if __name__ == "__main__":
    main()
