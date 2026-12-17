"""ISIC 2019 data pipeline.

`build_splits` reproduces the Assignment-2 notebook (cells 2-4) step for step - same class cap, same
`random_state=42` sampling, same stratified 60/20/20 `train_test_split` - so baseline and improved
models are trained and tested on exactly the same images as the Assignment-2 run.
"""
from __future__ import annotations

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .config import CLASSES, RunConfig

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG_EXT = {".jpg", ".jpeg", ".png"}
KAGGLE_HANDLE = "alifshahariar/isic-2019-dataset-full"


# ------------------------------------------------------------------ dataset discovery / manifest
def _scan(root: Path):
    imgs, csvs, zips = {}, [], []
    for dp, _, fns in os.walk(root):
        for f in fns:
            p = Path(dp) / f
            ext = p.suffix.lower()
            if ext in IMG_EXT:
                imgs.setdefault(p.stem.replace("_downsampled", ""), p)
            elif ext == ".csv":
                csvs.append(p)
            elif ext == ".zip":
                zips.append(p)
    return imgs, csvs, zips


def download_isic2019() -> Path:
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_HANDLE))


def build_manifest(data_root: str | Path, extract_dir: str | Path | None = None) -> pd.DataFrame:
    """Return DataFrame[image, class_name, orig_path] from the ISIC 2019 ground-truth CSV (one-hot)."""
    data_root = Path(data_root)
    image_index, csv_files, nested = _scan(data_root)
    if len(image_index) < 1000 and nested and extract_dir:
        extract_dir = Path(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        for z in nested:
            zipfile.ZipFile(z).extractall(extract_dir)
        i2, c2, _ = _scan(extract_dir)
        image_index.update(i2)
        csv_files += c2
    norm = lambda s: s.lower().replace("_", "").replace("-", "").replace(" ", "")
    prio = sorted(csv_files, key=lambda p: (0 if "groundtruth" in norm(p.name) else 1 if "train" in norm(p.name) else 2, p.name))
    sid = lambda x: Path(str(x)).stem.replace("_downsampled", "")
    labels = None
    for csv in prio:
        try:
            df = pd.read_csv(csv, low_memory=False)
        except Exception:
            continue
        idc = next((c for c in ["image", "image_name", "isic_id", "image_id", "id"] if c in df.columns), None)
        if idc is None:
            continue
        cand = [c for c in df.columns if c != idc and pd.api.types.is_numeric_dtype(df[c])
                and df[c].dropna().isin([0, 1]).all() and df[c].sum() > 0]
        if len(cand) >= 2 and df[cand].sum(axis=1).eq(1).mean() > 0.99:
            df = df[df[cand].sum(axis=1).eq(1)]
            labels = pd.DataFrame({"image": df[idc].map(sid), "class_name": df[cand].idxmax(axis=1)})
            break
    if labels is None:
        raise FileNotFoundError(f"No one-hot ISIC ground-truth CSV found under {data_root}")
    labels = labels[labels.class_name.isin(CLASSES)].drop_duplicates("image").reset_index(drop=True)
    labels["orig_path"] = labels["image"].map(image_index)
    labels = labels.dropna(subset=["orig_path"]).reset_index(drop=True)
    labels["orig_path"] = labels["orig_path"].astype(str)
    return labels


def build_splits(labels: pd.DataFrame, cfg: RunConfig, cache_dir: str | Path, workers: int = 8):
    """Cap classes, cache at Resize(256) as JPEG q95, stratified 60/20/20 split (seed 42) - as Assignment 2."""
    from sklearn.model_selection import train_test_split

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cap = cfg.max_per_class
    sampled = pd.concat([g.sample(n=min(len(g), cap), random_state=cfg.seed) if cap else g
                         for _, g in labels.groupby("class_name")]).reset_index(drop=True)
    resize = transforms.Resize(cfg.resize_short)

    def _cache(args):
        src, dst = args
        if not dst.exists():
            with Image.open(src) as im:
                resize(im.convert("RGB")).save(dst, "JPEG", quality=95)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_cache, [(Path(r.orig_path), cache_dir / f"{r.image}.jpg") for r in sampled.itertuples()]))
    sampled["image_path"] = [str(cache_dir / f"{i}.jpg") for i in sampled["image"]]
    tr, rest = train_test_split(sampled, test_size=1 - cfg.split[0], random_state=cfg.seed, stratify=sampled["class_name"])
    va, te = train_test_split(rest, test_size=cfg.split[2] / (cfg.split[1] + cfg.split[2]), random_state=cfg.seed,
                              stratify=rest["class_name"])
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


# ------------------------------------------------------------------ transforms
def eval_transform(cfg: RunConfig):
    return transforms.Compose([transforms.Resize(cfg.resize_short), transforms.CenterCrop(cfg.image_size),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def train_transform(cfg: RunConfig):
    if cfg.augmentation == "paper":  # Liu et al.: Resize(256) -> RandomCrop(224) -> RandomHorizontalFlip
        return transforms.Compose([transforms.Resize(cfg.resize_short), transforms.RandomCrop(cfg.image_size),
                                   transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    if cfg.augmentation == "strong":  # dermoscopy has no canonical orientation; colour/illumination vary by device
        return transforms.Compose([
            transforms.Resize(cfg.resize_short),
            transforms.RandomRotation(180),
            transforms.RandomResizedCrop(cfg.image_size, scale=(0.5, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.03),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])
    raise ValueError(cfg.augmentation)


class ISICDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf, pre_tf=None):
        self.paths = df["image_path"].tolist()
        c2i = {c: i for i, c in enumerate(CLASSES)}
        self.y = [c2i[c] for c in df["class_name"]]
        self.tf, self.pre_tf = tf, pre_tf  # pre_tf: optional PIL perturbation (robustness tests)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            if self.pre_tf is not None:
                im = self.pre_tf(im)
            return self.tf(im), self.y[i]


def make_loaders(train_df, val_df, test_df, cfg: RunConfig, device_type: str = "cuda"):
    pin = device_type == "cuda"
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    pw = cfg.num_workers > 0
    tr = ISICDataset(train_df, train_transform(cfg))
    sampler = None
    if cfg.extra.get("balanced_sampler"):
        cnt = np.bincount(tr.y, minlength=len(CLASSES))
        w = (1.0 / np.maximum(cnt, 1))[tr.y]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), generator=g)
    train_loader = DataLoader(tr, cfg.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=cfg.num_workers,
                              pin_memory=pin, generator=g, persistent_workers=pw, drop_last=False)
    val_loader = DataLoader(ISICDataset(val_df, eval_transform(cfg)), cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=pin, persistent_workers=pw)
    test_loader = DataLoader(ISICDataset(test_df, eval_transform(cfg)), cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader


def class_counts(df: pd.DataFrame) -> np.ndarray:
    return df["class_name"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_numpy()


def make_synthetic_dataset(root: str | Path, per_class: int = 12, size: int = 256, seed: int = 0) -> pd.DataFrame:
    """Tiny fake dataset (coloured blobs) used ONLY by the smoke test to exercise the code path on CPU."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for ci, c in enumerate(CLASSES):
        for j in range(per_class):
            yy, xx = np.mgrid[:size, :size]
            cx, cy, r = rng.integers(80, 176), rng.integers(80, 176), rng.integers(30, 70)
            mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
            img = np.full((size, size, 3), (210, 170, 150), np.uint8)
            col = np.array([(ci * 31) % 255, (ci * 67) % 255, (ci * 113) % 255], np.uint8)
            img[mask] = col
            img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            p = root / f"SYN_{c}_{j:03d}.jpg"
            Image.fromarray(img).save(p, quality=90)
            rows.append({"image": p.stem, "class_name": c, "image_path": str(p)})
    return pd.DataFrame(rows)
