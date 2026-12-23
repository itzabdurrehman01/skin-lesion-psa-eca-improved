"""Train the gatekeeper that keeps posters, documents and ordinary photos away from the diagnosis networks.

    python scripts/train_gate.py            # about 10 minutes on a laptop CPU

Lesions: the DermaMNIST training images, varied in colour, zoom, sharpness and with the round black border some dermatoscopes give.
Not lesions: pictures drawn here (posters, also skin-coloured ones and ones that contain lesion photos, documents, charts, screens,
patterns, noise) and crops of the photos in --photos (default: part of the Windows wallpapers). The other wallpapers are for testing only.
The threshold is set on validation lesions so that 0.5 % of them are turned away.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.lab.data import augment, load_display  # noqa: E402
from skinlesion.lab.gate import build, prepare, tiny  # noqa: E402

WORDS = ("event free join us friday music art sale workshop health science design summer club open day university research results "
         "method data model learning skin care doctor clinic join today visit register now food travel film night").split()
FONTS = []
for _n in ("arial.ttf", "arialbd.ttf", "georgia.ttf", "impact.ttf", "comic.ttf", "times.ttf", "verdana.ttf", "consola.ttf"):
    try:
        FONTS.append((_n, {s: ImageFont.truetype(_n, s) for s in (8, 11, 15, 22, 32, 46, 64)}))
    except OSError:
        pass
if not FONTS:
    FONTS = [("default", {s: ImageFont.load_default(s) for s in (8, 11, 15, 22, 32, 46, 64)})]


def colour(r, skin=0.3):
    if r.random() < skin:                       # skin, pink and brown tones, so colour alone cannot decide
        h, s, v = r.uniform(0, 0.11), r.uniform(0.1, 0.65), r.uniform(0.35, 1)
    else:
        h, s, v = r.random(), r.random() ** 0.7, r.random() ** 0.5
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, s, v))


def cloud(r, w, h):
    """Smooth coloured texture, like out-of-focus photo backgrounds."""
    k = int(r.integers(2, 24))
    a = np.array([colour(r) for _ in range(k * k)], np.uint8).reshape(k, k, 3)
    return Image.fromarray(a).resize((w, h), Image.BICUBIC)


def background(r, w, h, photos):
    u = r.random()
    if u < 0.55:
        return Image.new("RGB", (w, h), colour(r) if r.random() < 0.7 else "white")
    if u < 0.75:
        a, b = np.array(colour(r), float), np.array(colour(r), float)
        t = np.linspace(0, 1, h)[:, None, None] if r.random() < 0.5 else np.linspace(0, 1, w)[None, :, None]
        return Image.fromarray(np.broadcast_to(a + (b - a) * t, (h, w, 3)).astype(np.uint8))
    return photo(r, w, h, photos) if photos and u < 0.9 else cloud(r, w, h)


def photo(r, w, h, photos):
    p = photos[int(r.integers(len(photos)))]
    s = r.uniform(0.15, 1) ** 0.7
    cw, ch = int(p.width * s), int(p.height * s)
    x, y = int(r.integers(0, p.width - cw + 1)), int(r.integers(0, p.height - ch + 1))
    im = p.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BILINEAR)
    if r.random() < 0.4:                        # tint towards another colour
        im = Image.blend(im, Image.new("RGB", (w, h), colour(r, 0.6)), r.uniform(0.1, 0.45))
    return im


def words(r, n):
    t = " ".join(WORDS[int(i)] for i in r.integers(0, len(WORDS), n))
    return t.upper() if r.random() < 0.4 else t.capitalize()


def shape(r, d, w, h, big=0.7):
    a, b = sorted(r.uniform(0, w, 2)), sorted(r.uniform(0, h, 2))
    if r.random() < 0.3:                        # one large central disc: the hardest shape, because it resembles a lesion
        rad = r.uniform(0.15, 0.45) * min(w, h)
        a, b = [w / 2 - rad, w / 2 + rad], [h / 2 - rad, h / 2 + rad]
    box, c = [a[0], b[0], a[1] + 2, b[1] + 2], colour(r)
    k = r.random()
    if k < 0.4:
        d.rectangle(box, fill=c)
    elif k < 0.75:
        d.ellipse(box, fill=c)
    else:
        d.polygon([(float(r.uniform(0, w)), float(r.uniform(0, h))) for _ in range(3)], fill=c)


def poster(r, photos, lesions):
    w, h = (256, int(r.integers(180, 360)))
    im = background(r, w, h, photos)
    d = ImageDraw.Draw(im)
    for _ in range(int(r.integers(0, 6))):
        shape(r, d, w, h)
    for _ in range(int(r.integers(0, 3))):      # pictures on the poster, sometimes of lesions
        pw, ph = int(r.uniform(0.2, 0.6) * w), int(r.uniform(0.15, 0.5) * h)
        src = Image.fromarray(lesions[int(r.integers(len(lesions)))]) if r.random() < 0.5 or not photos else photo(r, pw, ph, photos)
        im.paste(src.resize((pw, ph)), (int(r.integers(0, w - pw)), int(r.integers(0, h - ph))))
    ink = colour(r) if r.random() < 0.4 else ("black" if r.random() < 0.5 else "white")
    f = FONTS[int(r.integers(len(FONTS)))][1]
    y = int(r.integers(2, h // 3))
    for _ in range(int(r.integers(1, 3))):
        d.text((int(r.integers(2, 60)), y), words(r, int(r.integers(1, 4))), font=f[int(r.choice([32, 46, 64]))], fill=ink)
        y += int(r.integers(36, 90))
    for _ in range(int(r.integers(0, 9))):
        d.text((int(r.integers(2, 90)), y), words(r, 6), font=f[int(r.choice([11, 15, 22]))], fill=ink)
        y += int(r.integers(13, 26))
    return im


def document(r, photos, lesions):
    w, h = 256, int(r.integers(190, 360))
    im = Image.new("RGB", (w, h), "white" if r.random() < 0.8 else colour(r))
    d, f = ImageDraw.Draw(im), FONTS[int(r.integers(len(FONTS)))][1]
    cols, y0 = int(r.integers(1, 3)), int(r.integers(8, 40))
    d.text((14, 4), words(r, 4), font=f[22], fill="black")
    for c in range(cols):
        y = y0 + 14
        while y < h - 14:
            if r.random() < 0.05:
                d.rectangle([14 + c * 124, y, 14 + c * 124 + 100, y + 44], fill=colour(r))
                y += 50
            d.text((14 + c * 124, y), words(r, 9 // cols), font=f[8 if cols == 2 else 11], fill=(30, 30, 30))
            y += int(r.integers(10, 16))
    return im


def chart(r, photos, lesions):
    w, h = 256, 192
    im = Image.new("RGB", (w, h), "white" if r.random() < 0.7 else colour(r))
    d = ImageDraw.Draw(im)
    n, k = int(r.integers(3, 12)), r.random()
    if k < 0.4:
        for i in range(n):
            d.rectangle([20 + i * 220 / n, h - 20 - r.uniform(5, 150), 20 + (i + 0.7) * 220 / n, h - 20], fill=colour(r))
    elif k < 0.7:
        for _ in range(int(r.integers(1, 5))):
            d.line([(20 + i * 220 / n, float(r.uniform(15, h - 25))) for i in range(n + 1)], fill=colour(r), width=int(r.integers(1, 4)))
    else:
        a = 0.0
        while a < 360:
            b = a + r.uniform(20, 140)
            d.pieslice([48, 16, 208, 176], a, min(b, 360), fill=colour(r))
            a = b
    d.line([(18, 8), (18, h - 18), (w - 8, h - 18)], fill="black")
    return im


def screen(r, photos, lesions):
    w, h = 256, int(r.integers(140, 200))
    im = Image.new("RGB", (w, h), colour(r, 0.05) if r.random() < 0.5 else "#F4F4F8")
    d, f = ImageDraw.Draw(im), FONTS[0][1]
    d.rectangle([0, 0, w, int(r.integers(8, 24))], fill=colour(r))
    if r.random() < 0.6:
        d.rectangle([0, 0, int(r.integers(30, 80)), h], fill=colour(r))
    for _ in range(int(r.integers(3, 12))):
        x, y = int(r.integers(30, w - 40)), int(r.integers(20, h - 20))
        d.rounded_rectangle([x, y, x + int(r.integers(20, 120)), y + int(r.integers(8, 60))], 4, fill=colour(r))
        d.text((x + 3, y + 2), words(r, 2), font=f[8], fill="black")
    return im


def pattern(r, photos, lesions):
    w = h = 128
    k = r.random()
    if k < 0.2:
        return Image.new("RGB", (w, h), colour(r))
    if k < 0.4:
        n = int(r.integers(2, 128))
        return Image.fromarray(r.integers(0, 256, (n, n, 3), np.uint8)).resize((w, h), Image.NEAREST)
    if k < 0.6:
        im = Image.new("RGB", (w, h), colour(r))
        d, s = ImageDraw.Draw(im), int(r.integers(4, 30))
        c = colour(r)
        for i in range(-h, w + h, 2 * s):
            d.line([(i, 0), (i + (h if r.random() < 0.5 else 0), h)], fill=c, width=s)
        return im
    im = background(r, w, h, photos)
    d = ImageDraw.Draw(im)
    for _ in range(int(r.integers(1, 9))):
        shape(r, d, w, h)
    return im


def collage(r, photos, lesions):
    n, m = int(r.integers(2, 6)), int(r.integers(2, 5))
    im = Image.new("RGB", (n * 64, m * 64), colour(r) if r.random() < 0.5 else "white")
    g = int(r.integers(0, 10))
    for i in range(n):
        for j in range(m):
            im.paste(Image.fromarray(lesions[int(r.integers(len(lesions)))]).resize((64 - g, 64 - g)), (i * 64 + g // 2, j * 64 + g // 2))
    return im


def plain_photo(r, photos, lesions):
    return photo(r, 256, int(r.integers(150, 256)), photos) if photos else cloud(r, 256, 192)


KINDS = [(poster, 0.42), (plain_photo, 0.18), (document, 0.1), (chart, 0.07), (screen, 0.08), (pattern, 0.1), (collage, 0.05)]


def not_lesions(n, seed, photos, lesions):
    r = np.random.default_rng(seed)
    fs, ps = zip(*KINDS)
    out = np.empty((n, 64, 64, 3), np.uint8)
    for i in range(n):
        im = fs[int(r.choice(len(fs), p=ps))](r, photos, lesions)
        if r.random() < 0.15:
            im = im.filter(ImageFilter.GaussianBlur(float(r.uniform(0.5, 4))))
        if r.random() < 0.15:                   # photographed at an angle
            im = im.rotate(float(r.uniform(-20, 20)), fillcolor=colour(r))
        out[i] = tiny(im)
    return torch.from_numpy(out).permute(0, 3, 1, 2)


def vary_lesions(x, g):
    """Lesion photos as other dermatoscopes and phones would give them. x: uint8 batch, returns uint8 floats 0..255."""
    n, r = len(x), lambda *s: torch.rand(*s, generator=g)
    x = augment(x.float() / 255, "strong", g)
    zoom = 1 - 0.45 * r(n) * (r(n) < 0.5)       # closer crops
    th = torch.zeros(n, 2, 3)
    th[:, 0, 0], th[:, 1, 1] = zoom, zoom * (0.85 + 0.3 * r(n))
    x = F.grid_sample(x, F.affine_grid(th, list(x.shape), align_corners=False), padding_mode="reflection", align_corners=False)
    x = x * (0.75 + 0.5 * r(n, 1, 1, 1)) * (0.88 + 0.24 * r(n, 3, 1, 1))
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * (0.5 + 1.0 * r(n, 1, 1, 1))
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    ring = (xx ** 2 + yy ** 2).sqrt()[None, None] > (0.7 + 0.6 * r(n, 1, 1, 1))
    x = torch.where(ring & (r(n, 1, 1, 1) < 0.3), 0.04 * torch.ones(1), x)
    soft = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = torch.where(r(n, 1, 1, 1) < 0.2, soft, x)
    x = x + torch.randn(x.shape, generator=g) * 0.03 * (r(n, 1, 1, 1) < 0.3)
    return x.clamp(0, 1) * 255


def jitter_negatives(x, g):
    n = len(x)
    k = torch.randint(0, 4, (1,), generator=g).item()
    x = torch.rot90(x.float(), k, (2, 3)) if torch.rand(1, generator=g) < 0.5 else x.float()
    return (x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, generator=g)) * (0.9 + 0.2 * torch.rand(n, 3, 1, 1, generator=g))).clamp(0, 255)


@torch.no_grad()
def scores(model, x):
    model.eval()
    return torch.cat([sum(model(prepare(torch.rot90(b, k, (2, 3)))).softmax(1)[:, 1] for k in range(4)) / 4 for b in x.split(256)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(ROOT / "results_lab"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--negatives", type=int, default=7000)
    ap.add_argument("--photos", nargs="*", default=["C:/Windows/Web/Wallpaper/ThemeA", "C:/Windows/Web/Wallpaper/ThemeB",
                                                    "C:/Windows/Web/Wallpaper/Windows", "C:/Windows/Web/touchkeyboard"])
    a = ap.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(0)
    t0 = time.time()
    photos = []
    for d in a.photos:
        for p in sorted(Path(d).glob("*.jpg")):
            im = Image.open(p).convert("RGB")
            im.thumbnail((600, 600))
            photos.append(im)
    (tr, _), (va, _), (te, _) = (load_display(split=s) for s in ("train", "val", "test"))
    neg = not_lesions(a.negatives, 0, photos, tr)
    nval, ntest = not_lesions(1000, 1, photos, va), not_lesions(1000, 2, photos, te)
    print(f"{len(photos)} photos, {len(neg)} pictures that are not lesions, drawn in {time.time() - t0:.0f} s", flush=True)
    pos, pval, ptest = (torch.from_numpy(x).permute(0, 3, 1, 2) for x in (tr, va, te))
    model, g = build(), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-2)
    half, steps = 64, len(neg) // 64
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * steps)
    y = torch.cat([torch.ones(half), torch.zeros(half)]).long()
    for ep in range(a.epochs):
        model.train()
        ip, ineg, tot = torch.randperm(len(pos), generator=g).repeat(2), torch.randperm(len(neg), generator=g), 0.0
        for s in range(steps):
            j = slice(s * half, (s + 1) * half)
            x = torch.cat([vary_lesions(pos[ip[j]], g), jitter_negatives(neg[ineg[j]], g)])
            loss = F.cross_entropy(model(prepare(x)), y, label_smoothing=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}: loss {tot / steps:.4f}  {time.time() - t0:.0f} s", flush=True)
    sp, sn, st, snt = scores(model, pval), scores(model, nval), scores(model, ptest), scores(model, ntest)
    thr = float(np.clip(np.percentile(sp, 0.5), 0.3, 0.9))
    meta = {"threshold": thr, "val_lesions_accepted": float((sp >= thr).mean()), "val_others_refused": float((sn < thr).mean()),
            "test_lesions_accepted": float((st >= thr).mean()), "test_others_refused": float((snt < thr).mean()),
            "minutes": (time.time() - t0) / 60}
    out = Path(a.lab) / "gate"
    out.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    json.dump(meta, open(out / "gate.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
