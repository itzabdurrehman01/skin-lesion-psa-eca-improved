"""End-to-end experiment runner.

    python -m skinlesion.run --data-root <ISIC2019 folder> --out results            # baseline + improved + ablation
    python -m skinlesion.run --download --out results                                # fetch ISIC 2019 via kagglehub
    python -m skinlesion.run --synthetic --epochs 1 --out results_smoke              # CPU smoke test (fake images)

Writes results/<config>/{best_model.pt,results.json,history.csv,...}, results/robustness.json,
results/figures/*.png and results/comparison.{csv,md}.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import CLASSES, get_config
from .data import build_manifest, build_splits, download_isic2019, make_synthetic_dataset


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def prepare_data(args, cfg, out: Path):
    split_dir = out / "splits"
    if (split_dir / "test.csv").exists() and not args.synthetic:
        log(f"Re-using splits in {split_dir}")
        return [pd.read_csv(split_dir / f"{n}.csv") for n in ("train", "val", "test")]
    if args.synthetic:
        df = make_synthetic_dataset(out / "synthetic_images", per_class=args.synthetic_per_class)
        df = df.sample(frac=1, random_state=0)
        pos = df.groupby("class_name").cumcount() / df.groupby("class_name")["image"].transform("count")
        tr, va, te = df[pos < 0.6], df[(pos >= 0.6) & (pos < 0.8)], df[pos >= 0.8]
    else:
        root = download_isic2019() if args.download else Path(args.data_root)
        log(f"Dataset root: {root}")
        labels = build_manifest(root, extract_dir=Path(args.work_dir) / "extracted")
        log(f"Labelled images: {len(labels)}")
        tr, va, te = build_splits(labels, cfg, Path(args.work_dir) / "cache256")
    split_dir.mkdir(parents=True, exist_ok=True)
    for n, d in zip(("train", "val", "test"), (tr, va, te)):
        d.to_csv(split_dir / f"{n}.csv", index=False)
    counts = pd.DataFrame({n: d.class_name.value_counts().reindex(CLASSES).fillna(0).astype(int)
                           for n, d in zip(("train", "val", "test"), (tr, va, te))})
    counts["total"] = counts.sum(1)
    counts.to_csv(split_dir / "class_counts.csv")
    log("Split class counts:\n" + counts.to_string())
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def gradcam_gallery(out: Path, names, test_df, per_class=1, seed=0):
    """One test image per class: original | Grad-CAM of each model, with predicted labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from .gradcam import explain, load_checkpoint

    models = {n: load_checkpoint(out / n / "best_model.pt") for n in names if (out / n / "best_model.pt").exists()}
    if not models:
        return
    parts = [test_df[test_df.class_name == c] for c in CLASSES]
    rows = pd.concat([g.sample(min(per_class, len(g)), random_state=seed) for g in parts if len(g)]).reset_index(drop=True)
    ncol = 1 + len(models)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.1 * ncol, 3.1 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, row in rows.iterrows():
        img = Image.open(row.image_path).convert("RGB")
        first = True
        for c, (n, (m, cfg, _)) in enumerate(models.items()):
            e = explain(m, cfg, img)
            if first:
                axes[r, 0].imshow(e["view"]); axes[r, 0].set_title(f"true: {row.class_name}", fontsize=10); first = False
            pred = CLASSES[e["pred_idx"]]
            ok = "OK" if pred == row.class_name else "x"
            axes[r, c + 1].imshow(e["overlay"])
            axes[r, c + 1].set_title(f"{n}: {pred} {e['probs'][e['pred_idx']]:.2f} [{ok}]", fontsize=9,
                                     color="green" if ok == "OK" else "red")
        for a in axes[r]:
            a.axis("off")
    plt.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    plt.savefig(out / "figures" / "gradcam_gallery.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="folder containing the ISIC 2019 images + ground-truth CSV")
    ap.add_argument("--download", action="store_true", help="download ISIC 2019 with kagglehub")
    ap.add_argument("--synthetic", action="store_true", help="fake images, for a quick CPU code check only")
    ap.add_argument("--synthetic-per-class", type=int, default=12)
    ap.add_argument("--out", default="results")
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--configs", nargs="+", default=["baseline", "improved", "improved_no_pretrain"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--max-per-class", type=int, default=-1, help="-1 keeps the preset (3000); 0 = all images")
    ap.add_argument("--no-pretrained", action="store_true", help="never download ImageNet weights (offline)")
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="do not retrain configs that already have results.json")
    args = ap.parse_args(argv)
    if not (args.data_root or args.download or args.synthetic):
        ap.error("give --data-root, --download or --synthetic")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    over = {}
    if args.epochs: over["epochs"] = args.epochs
    if args.batch_size: over["batch_size"] = args.batch_size
    if args.num_workers is not None: over["num_workers"] = args.num_workers
    if args.max_per_class >= 0: over["max_per_class"] = args.max_per_class or None
    cfgs = [get_config(n, **over) for n in args.configs]
    if args.synthetic:
        cfgs = [replace(c, batch_size=min(c.batch_size, 16)) for c in cfgs]
    if args.no_pretrained:
        cfgs = [replace(c, pretrained=False) for c in cfgs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    tr, va, te = prepare_data(args, cfgs[0], out)

    from .engine import train_and_evaluate
    for cfg in cfgs:
        if args.skip_existing and (out / cfg.name / "results.json").exists():
            log(f"[{cfg.name}] results exist - skipped"); continue
        train_and_evaluate(cfg, tr, va, te, out / cfg.name, device, log)

    if not args.skip_robustness:
        from .gradcam import load_checkpoint
        from .robustness import robustness_report
        rob = json.load(open(out / "robustness.json")) if (out / "robustness.json").exists() else {}
        for cfg in cfgs:
            log(f"Robustness - {cfg.name}")
            model, mcfg, _ = load_checkpoint(out / cfg.name / "best_model.pt", device)
            mcfg = replace(mcfg, num_workers=cfg.num_workers)
            rob[cfg.name] = robustness_report(model, mcfg, te, device, log=log)
        json.dump(rob, open(out / "robustness.json", "w"), indent=2)

    gradcam_gallery(out, [c.name for c in cfgs], te)
    from .compare import build_all
    build_all(out)
    log(f"Done. Results in {out.resolve()}")


if __name__ == "__main__":
    main()
