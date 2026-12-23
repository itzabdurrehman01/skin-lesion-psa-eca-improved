"""Test the image analyser the way people use it: files on disk, in many formats, some of them wrong.

    python scripts/test_uploads.py [--lab results_lab] [--per-class 12]

1. Broken, tiny and mislabelled files must be refused with a clear message, never crash.
2. The same lesion saved as PNG, JPEG, WebP, BMP, transparent, rotated by EXIF... must give (nearly) the same reading.
3. Unseen test images saved as 600x450 JPEGs: accuracy and alert rate must be in line with the full test set.
4. Pictures that are not skin must be reported as unfamiliar.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.lab.data import CLASSES, load_display  # noqa: E402
from skinlesion.lab.diagnose import MALIGNANT, Analyser, BadImage, open_image  # noqa: E402

fails = []


def check(ok, text):
    print(("  ok    " if ok else "  FAIL  ") + text, flush=True)
    if not ok:
        fails.append(text)


def save(im, fmt="PNG", **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def not_skin():
    """Pictures that are clearly not lesions, made here or taken from installed packages and Windows."""
    rng = np.random.default_rng(0)
    page = Image.new("RGB", (800, 600), "white")
    d = ImageDraw.Draw(page)
    for y in range(40, 560, 24):
        d.text((40, y), "Deep Learning lab report, results and discussion " * 2, fill="black")
    chart = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(chart)
    for i, h in enumerate([120, 300, 210, 380]):
        d.rectangle([60 + 140 * i, 440 - h, 150 + 140 * i, 440], fill=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][i])
    out = {"page of text": page, "bar chart": chart, "random noise": Image.fromarray(rng.integers(0, 255, (300, 300, 3), np.uint8)),
           "plain blue": Image.new("RGB", (400, 300), "#1E60C8"), "plain black": Image.new("RGB", (400, 300), "black"),
           "green gradient": Image.fromarray(np.dstack([np.zeros((256, 256)), np.tile(np.arange(256), (256, 1)), np.full((256, 256), 60)]).astype(np.uint8))}
    import matplotlib
    hopper = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    if hopper.exists():
        out["portrait photo"] = Image.open(hopper).convert("RGB")
    for p in sorted(Path("C:/Windows/Web").rglob("*.jpg"))[:6]:
        try:
            out[f"wallpaper {p.stem}"] = Image.open(p).convert("RGB").resize((800, 500))
        except OSError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(ROOT / "results_lab"))
    ap.add_argument("--per-class", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(8)
    imgs, y = load_display(split="test")

    print("1. files that must be refused")
    good = save(Image.fromarray(imgs[0]).resize((600, 450)), "JPEG")
    for name, raw in {"empty file": b"", "text renamed .jpg": b"hello, not an image", "half a JPEG": good[:len(good) // 3],
                      "PDF renamed .png": b"%PDF-1.7\n%junk", "damaged PNG": save(Image.fromarray(imgs[0]))[:60] + b"\0" * 400,
                      "10 x 10 pixels": save(Image.new("RGB", (10, 10), "pink")), "100 megapixels": save(Image.new("L", (10000, 10000)))}.items():
        try:
            open_image(raw)
            check(False, f"{name}: accepted")
        except BadImage as e:
            check(True, f"{name}: {e}")
        except Exception as e:
            check(False, f"{name}: crashed with {type(e).__name__}: {e}")

    tool = Analyser(Path(a.lab))
    print("2. one lesion in many formats")
    im = Image.fromarray(imgs[np.flatnonzero(y == CLASSES.index("MEL"))[4]]).resize((600, 450), Image.BICUBIC)
    base = tool.analyse(open_image(save(im)))
    exif = Image.Exif()
    exif[274] = 6
    variants = {"JPEG 90": save(im, "JPEG", quality=90), "JPEG 60": save(im, "JPEG", quality=60), "WebP": save(im, "WEBP", quality=90),
                "BMP": save(im, "BMP"), "transparent PNG": save(im.convert("RGBA")), "CMYK JPEG": save(im.convert("CMYK"), "JPEG", quality=95),
                "256-colour PNG": save(im.convert("P", palette=Image.ADAPTIVE)), "phone photo with EXIF turn": save(im.rotate(90, expand=True), "JPEG", quality=95, exif=exif),
                "upside down": save(im.rotate(180)), "mirrored": save(ImageOps.mirror(im)), "4x larger": save(im.resize((2400, 1800), Image.BICUBIC), "JPEG")}
    for name, raw in variants.items():
        r = tool.analyse(open_image(raw))
        gap = float(np.abs(r.probs - base.probs).max())
        check(gap < 0.15, f"{name}: {r.code} {r.confidence:.0%}, largest change {gap:.3f}")
    for name, v in {"greyscale": im.convert("L"), "16-bit greyscale": Image.fromarray((np.asarray(im.convert("L")).astype(np.uint16) * 200)),
                    "very wide panorama": im.resize((1800, 200)), "very tall": im.resize((150, 1200))}.items():
        r = tool.analyse(open_image(save(v)))
        check(abs(float(r.probs.sum()) - 1) < 1e-4 and np.isfinite(r.cam).all() and np.isfinite(r.saliency).all(),
              f"{name}: runs, {r.code} {r.confidence:.0%}{', unfamiliar' if r.unfamiliar else ''}")

    print("3. unseen test lesions as 600x450 JPEG uploads")
    rng = np.random.default_rng(1)
    ok, alert, unfam, tot = {}, [], 0, 0
    for i, c in enumerate(CLASSES):
        pool = np.flatnonzero(y == i)
        take = rng.choice(pool, min(a.per_class, len(pool)), replace=False)
        rs = [tool.analyse(open_image(save(Image.fromarray(imgs[j]).resize((600, 450), Image.BICUBIC), "JPEG", quality=92))) for j in take]
        ok[c] = np.mean([r.code == c for r in rs])
        unfam += sum(r.unfamiliar for r in rs)
        tot += len(rs)
        if c in MALIGNANT:
            alert += [r.alert for r in rs]
        print(f"        {c}: {ok[c]:.0%} right of {len(rs)}")
    bal, ref = float(np.mean(list(ok.values()))), tool.meta["test"]["balanced_accuracy"]
    check(abs(bal - ref) < 0.12, f"balanced accuracy on uploads {bal:.3f}, full test set {ref:.3f}")
    sens = tool.meta["alert_test"]["sensitivity"]
    check(abs(np.mean(alert) - sens) < 0.2, f"alert on {np.mean(alert):.0%} of malignant uploads, full test set {sens:.0%}")
    check(unfam / tot < 0.06, f"{unfam} of {tot} real lesions wrongly called unfamiliar")

    print("4. pictures that are not skin")
    for name, v in not_skin().items():
        r = tool.analyse(open_image(save(v)))
        check(r.unfamiliar, f"{name}: difference {r.distance:.1f} (limit {tool.meta['distance_limit']:.1f})")

    print(f"\n{len(fails)} problem(s)" if fails else "\nAll upload checks passed")
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
