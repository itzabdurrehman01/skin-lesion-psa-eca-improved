"""Test the image analyser the way people use it: files on disk, in many formats, some of them wrong.

    python scripts/test_uploads.py [--lab results_lab] [--per-class 12]

1. Broken, tiny and mislabelled files must be refused with a clear message, never crash.
2. The same lesion saved as PNG, JPEG, WebP, BMP, transparent, rotated by EXIF... must give (nearly) the same reading.
3. Unseen test images saved as 600x450 JPEGs: accuracy and alert rate must be in line with the full test set.
4. Pictures that are not skin (posters, documents, screens, photos) must be turned away. None of them was used to train the gate.
5. Lesions photographed with other dermatoscopes (ISIC 2019) must not be turned away by the gate.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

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
    # the gate trains on the other wallpaper folders
    for p in [q for d in ("Wallpaper/ThemeC", "Wallpaper/ThemeD", "Wallpaper/Spotlight", "Screen") for q in sorted((Path("C:/Windows/Web") / d).glob("*.jpg"))]:
        try:
            out[f"wallpaper {p.stem}"] = Image.open(p).convert("RGB").resize((800, 500))
        except OSError:
            pass
    return out


def posters(lesion):
    """Posters drawn by code that shares nothing with scripts/train_gate.py."""
    def font(size):
        try:
            return ImageFont.truetype("segoeui.ttf", size)
        except OSError:
            return ImageFont.load_default(size)

    def draw(bg, ink, accent, title, w=900, h=1270, disc=False, photo=None):
        im = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, 190], fill=accent)
        d.text((50, 50), title, font=font(76), fill=bg)
        (d.ellipse if disc else d.rectangle)([w * 0.2, h * 0.24, w * 0.8, h * 0.62], fill=accent)
        if photo is not None:
            im.paste(photo.resize((int(w * 0.5), int(h * 0.3))), (int(w * 0.25), int(h * 0.28)))
        for i in range(8):
            d.text((60, h * 0.67 + i * h * 0.033), "Join us this Friday at the main hall, entry free for everyone", font=font(30), fill=ink)
        return im
    sets = {"cream": ("#F5E6D3", "#402010", "#B5473A"), "pink": ("#F2C6C0", "#5A1F1F", "#8B3A3A"), "black": ("#101010", "#FFFFFF", "#E0B020"),
            "white and blue": ("#FFFFFF", "#102040", "#1E60C8"), "skin tones": ("#E8B89A", "#3A1C10", "#7A4030"), "green": ("#0F5132", "#FFFFFF", "#F4D35E")}
    out = {}
    for n, (bg, ink, acc) in sets.items():
        out[f"poster, {n}"] = draw(bg, ink, acc, "SCIENCE DAY")
        out[f"poster with disc, {n}"] = draw(bg, ink, acc, "ART NIGHT", disc=True)
        out[f"landscape poster, {n}"] = draw(bg, ink, acc, "SUMMER FEST", 1400, 950, disc=True)
        out[f"skin cancer poster with a lesion photo, {n}"] = draw(bg, ink, acc, "SKIN CANCER", photo=lesion)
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
    others = not_skin() | posters(Image.fromarray(imgs[3]))
    for p in sorted((ROOT / "results" / "figures").glob("*.png")) + sorted((ROOT / "results_lab" / "figures").glob("*.png")):
        others[f"figure {p.stem}"] = Image.open(p).convert("RGB")
    by_gate = by_both = posters_out = posters_all = 0
    missed = []
    for name, v in others.items():
        r = tool.analyse(open_image(save(v)))
        by_gate += r.skin < tool.gate.meta["threshold"]
        by_both += r.unfamiliar
        if "poster" in name:
            posters_all += 1
            posters_out += r.unfamiliar and r.skin < tool.gate.meta["threshold"]
        if not r.unfamiliar:
            missed.append(name)
        check(r.unfamiliar, f"{name}: {r.skin:.0%} lesion, difference {r.distance:.0f}" + ("" if r.unfamiliar else f"  -> read as {r.code} {r.confidence:.0%}"))
    check(by_gate >= 0.95 * len(others), f"the gate alone turns away {by_gate} of {len(others)} (it is the only check on the ISIC and Inside pages)")

    print("5. ISIC 2019 lesions from other dermatoscopes")
    isic = []
    gallery = ROOT / "results" / "figures" / "gradcam_gallery.png"
    if gallery.exists():
        g = Image.open(gallery).convert("RGB")
        for i, c in enumerate(("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")):
            v = tool.gate.score(g.crop((34, 46 + i * 400, 389, 400 + i * 400)))
            isic.append(v >= tool.gate.meta["threshold"])
            check(isic[-1], f"{c}: {v:.0%} lesion")

    json.dump({"lesions": tot, "lesions_turned_away": int(unfam), "balanced_accuracy": bal, "others": len(others), "others_refused_by_gate": int(by_gate),
               "others_refused_by_both": int(by_both), "posters": posters_all, "posters_refused": int(posters_out), "missed": missed,
               "isic": len(isic), "isic_accepted": int(sum(isic))}, open(Path(a.lab) / "gate" / "uploads.json", "w"), indent=1)

    print(f"\n{len(fails)} problem(s)" if fails else "\nAll upload checks passed")
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
