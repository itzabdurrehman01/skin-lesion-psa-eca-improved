"""Train the DermaMNIST model zoo and the controlled experiments on a CPU.

    python scripts/train_lab.py                       # everything, about 40 minutes on a laptop CPU
    python scripts/train_lab.py --part zoo            # only the model zoo
    python scripts/train_lab.py --part experiments    # only the one-factor experiments
    python scripts/train_lab.py --part main           # only the two 64 px models used to analyse uploaded images
    python scripts/train_lab.py --quick               # 2 epochs on 600 images, to check the pipeline

Results go to results_lab/<run>/ (model.pt, history.csv, metrics.json, test_probs.npy); the app reads them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.lab.data import DEFAULT_PATH, URL, load  # noqa: E402
from skinlesion.lab.train import RunSpec, train  # noqa: E402

# ------------------------------------------------------------------ model zoo: same data, rising capacity
ZOO = [
    RunSpec("softmax", "softmax", "Softmax regression", epochs=20, dropout=0.0, note="A linear model on raw pixels."),
    RunSpec("mlp", "mlp", "Multilayer perceptron", epochs=20, dropout=0.3, note="Two hidden layers (512, 256)."),
    RunSpec("cnn", "cnn", "Simple CNN", width=32, epochs=20, note="Four conv stages, 32 to 256 channels."),
    RunSpec("resnet20", "resnet20", "ResNet-20", epochs=12, dropout=0.0, note="Residual network for small images."),
    RunSpec("psa_eca_baseline", "psa_eca", "PSA-ECA, original recipe", epochs=15, optimizer="adam", scheduler="constant",
            weight_decay=0.0, dropout=0.0, select="accuracy",
            note="The paper's recipe: plain cross-entropy, Adam, model picked by validation accuracy."),
    RunSpec("psa_eca_improved", "psa_eca", "PSA-ECA, improved recipe", epochs=15, loss="focal", aug="strong",
            dropout=0.3, weight_decay=1e-2, warmup_epochs=1, select="macro_f1",
            note="Our improvement: class-balanced focal loss, strong augmentation, AdamW + cosine, picked by macro-F1."),
]

# ------------------------------------------------------------------ main models: the pair behind the app's "Analyse an image" page
_MAIN = dict(arch="cnn", group="main", width=32, size=64, epochs=40, lr=2e-3, weight_decay=1e-2, warmup_epochs=1, aug="strong", dropout=0.3)
MAIN = [
    RunSpec("main_ce", title="CNN 64 px, cross-entropy", note="Tuned for overall accuracy.", **_MAIN),
    RunSpec("main_focal", title="CNN 64 px, class-balanced focal loss", loss="focal", note="Tuned for the rare classes.", **_MAIN),
]

# ------------------------------------------------------------------ experiments: change one factor of a reference CNN
REF = RunSpec("ref", "cnn", "Reference CNN", group="", width=16, epochs=15)


def exp(group, variant, name, **kw):
    return replace(REF, name=f"exp_{name}", group=group, variant=variant, title=f"{group}: {variant}", **kw)


EXPERIMENTS = [
    exp("Optimiser", "SGD", "opt_sgd", optimizer="sgd", lr=0.05),
    exp("Optimiser", "SGD + momentum", "opt_momentum", optimizer="momentum", lr=0.05),
    exp("Optimiser", "Adam", "opt_adam", optimizer="adam"),
    exp("Optimiser", "AdamW", "ref"),
    exp("Learning rate", "0.0001", "lr_1e-4", lr=1e-4),
    exp("Learning rate", "0.001", "lr_1e-3_ref"),
    exp("Learning rate", "0.01", "lr_1e-2", lr=1e-2),
    exp("Learning rate", "0.1", "lr_1e-1", lr=1e-1),
    exp("LR schedule", "Constant", "sched_constant", scheduler="constant"),
    exp("LR schedule", "Step decay", "sched_step", scheduler="step"),
    exp("LR schedule", "Cosine", "sched_cosine_ref"),
    exp("Class imbalance", "Cross-entropy", "imb_ce_ref"),
    exp("Class imbalance", "Weighted cross-entropy", "imb_wce", loss="wce"),
    exp("Class imbalance", "Class-balanced focal loss", "imb_focal", loss="focal"),
    exp("Class imbalance", "Balanced sampling", "imb_sampler", sampler="balanced"),
    exp("Regularisation", "None", "reg_none", aug="none", dropout=0.0, weight_decay=0.0),
    exp("Regularisation", "Dropout", "reg_dropout", aug="none", dropout=0.5, weight_decay=0.0),
    exp("Regularisation", "Augmentation", "reg_aug", aug="strong", dropout=0.0, weight_decay=0.0),
    exp("Regularisation", "All three", "reg_all", aug="strong", dropout=0.5, weight_decay=5e-3),
    exp("Batch normalisation", "With BN", "bn_on_ref"),
    exp("Batch normalisation", "Without BN", "bn_off", bn=False),
    exp("Batch size", "16", "bs_16", batch_size=16),
    exp("Batch size", "64", "bs_64_ref"),
    exp("Batch size", "256", "bs_256", batch_size=256),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results_lab"))
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--part", choices=["all", "zoo", "experiments", "main"], default="all")
    ap.add_argument("--only", nargs="*", help="run names to train")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    if not Path(a.data).exists():
        sys.exit(f"Dataset missing: {a.data}\nDownload it from {URL} into the data folder.")
    datasets = {}

    def data_for(size):
        if size not in datasets:
            datasets[size] = load(a.data, size=size, limit=600 if a.quick else None)
        return datasets[size]

    runs = (ZOO if a.part in ("all", "zoo") else []) + (EXPERIMENTS if a.part in ("all", "experiments") else []) \
        + (MAIN if a.part in ("all", "main") else [])
    # runs marked _ref share the reference recipe: train it once and copy
    out = Path(a.out)
    done_ref = None
    for spec in runs:
        if a.only and spec.name not in a.only:
            continue
        if a.quick:
            spec = replace(spec, epochs=2)
        d = out / spec.name
        is_ref = spec.name.startswith("exp_") and (spec.name.endswith("_ref") or spec.name == "exp_ref")
        if a.skip_existing and (d / "metrics.json").exists():
            print(f"skip {spec.name}")
            if is_ref and done_ref is None:
                done_ref = d
            continue
        t = time.time()
        if is_ref and done_ref is not None:  # identical recipe: reuse the trained reference
            d.mkdir(parents=True, exist_ok=True)
            for f in ("model.pt", "history.csv", "test_probs.npy"):
                (d / f).write_bytes((done_ref / f).read_bytes())
            m = json.load(open(done_ref / "metrics.json"))
            m["name"], m["spec"] = spec.name, spec.to_dict()
            json.dump(m, open(d / "metrics.json", "w"), indent=1)
            print(f"{spec.name}: copied from the reference run")
            continue
        res = train(spec, data_for(spec.size), d)
        if is_ref:
            done_ref = d
        print(f"== {spec.name}: test acc {res['test']['accuracy']:.4f}  macro-F1 {res['test']['macro_f1']:.4f}  "
              f"({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
