"""Experiment configurations.

`baseline` reproduces the Assignment-2 run exactly (Liu et al. 2025 re-implementation, FAST_MODE budget).
`improved` keeps the SAME architecture, dataset, split, image size, batch size and epoch budget and
changes only what is needed to address the limitations found in Assignment 2 (see README / report):

  L1  Class imbalance  -> DF and SCC recall = 0.00, AK recall = 0.12 in the baseline.
      Fix: class-balanced focal loss (Cui et al. 2019 effective-number weights + Lin et al. 2017 focal term)
           and model selection by validation macro-F1 instead of accuracy.
  L2  Weak feature learning / under-fitting from scratch -> train acc only 0.49 after 10 epochs.
      Fix: transfer learning - ImageNet ResNet-50 weights loaded into every layer whose shape matches
           (stem, all 1x1 convs and shortcuts of stages 1-3); PSA-ECA layers stay randomly initialised.
  L3  Sensitivity to image variations -> baseline uses only random crop + horizontal flip.
      Fix: dermoscopy-appropriate augmentation (vertical flip, 0-180 deg rotation, scale crop, colour jitter).
  L4  No explainability -> Grad-CAM on the last PSA stage (used in the report and in the app).

An ablation config (`improved_no_pretrain`) isolates the effect of L1+L3 from the transfer learning in L2.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic nevus",
    "BCC": "Basal cell carcinoma",
    "AK": "Actinic keratosis",
    "BKL": "Benign keratosis",
    "DF": "Dermatofibroma",
    "VASC": "Vascular lesion",
    "SCC": "Squamous cell carcinoma",
}
MALIGNANT = {"MEL", "BCC", "AK", "SCC"}  # same grouping as the Assignment-3 analysis (AK = pre-malignant)

# Liu et al. (2025), Sci. Rep. 15:6116, Table 5 (ISIC 2019)
PAPER_RESULTS = {"accuracy": 0.776, "precision": 0.685, "recall": 0.642, "macro_f1": 0.654}


@dataclass
class RunConfig:
    name: str = "baseline"
    description: str = ""
    # data (identical for every run so the comparison is fair)
    seed: int = 42
    image_size: int = 224
    resize_short: int = 256
    max_per_class: int | None = 3000          # Assignment-2 FAST_MODE cap
    split: tuple = (0.6, 0.2, 0.2)
    batch_size: int = 32
    epochs: int = 10
    num_workers: int = 2
    # model
    pretrained: bool = False                  # ImageNet transfer into matching layers
    dropout: float = 0.0                      # before the classifier
    # optimisation
    optimizer: str = "adam"                   # adam | adamw
    lr: float = 1e-4
    weight_decay: float = 0.0
    scheduler: str = "none"                   # none | cosine
    warmup_epochs: int = 0
    grad_clip: float | None = None
    amp: bool = True
    # loss / imbalance
    loss: str = "ce"                          # ce | focal
    focal_gamma: float = 2.0
    class_weighting: str = "none"             # none | inverse | effective
    cb_beta: float = 0.999
    label_smoothing: float = 0.0
    # augmentation
    augmentation: str = "paper"               # paper | strong
    # model selection
    select_metric: str = "accuracy"           # accuracy | macro_f1
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["split"] = list(self.split)
        return d

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        d = dict(d)
        if "split" in d:
            d["split"] = tuple(d["split"])
        known = RunConfig.__dataclass_fields__.keys()
        return RunConfig(**{k: v for k, v in d.items() if k in known})


BASELINE = RunConfig(
    name="baseline",
    description="Assignment-2 re-implementation of Liu et al. (2025): trained from scratch, Adam 1e-4, "
                "plain cross-entropy, crop + horizontal flip, best epoch chosen by validation accuracy.",
)

IMPROVED = replace(
    BASELINE,
    name="improved",
    description="Same PSA-ECA architecture + ImageNet transfer into matching layers, class-balanced focal loss, "
                "dermoscopy augmentation, AdamW + cosine schedule, dropout 0.3, selection by validation macro-F1.",
    pretrained=True,
    dropout=0.3,
    optimizer="adamw",
    lr=3e-4,
    weight_decay=1e-2,
    scheduler="cosine",
    warmup_epochs=1,
    grad_clip=5.0,
    loss="focal",
    class_weighting="effective",
    augmentation="strong",
    select_metric="macro_f1",
)

ABLATION = replace(
    IMPROVED,
    name="improved_no_pretrain",
    description="Ablation: the improved recipe WITHOUT ImageNet transfer (isolates imbalance handling + augmentation).",
    pretrained=False,
)

PRESETS = {c.name: c for c in (BASELINE, IMPROVED, ABLATION)}


def get_config(name: str, **overrides) -> RunConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown config '{name}'. Choose from {list(PRESETS)}")
    return replace(PRESETS[name], **overrides)
