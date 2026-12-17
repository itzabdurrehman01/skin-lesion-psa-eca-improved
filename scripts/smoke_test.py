"""End-to-end code check on CPU with synthetic images (no GPU, no dataset, no ImageNet download).

    python scripts/smoke_test.py

Trains baseline / improved / ablation for 1 epoch on ~100 fake images, then evaluates them, runs the
robustness test, builds the figures, comparison table and report, and checks the ImageNet weight
mapping with a randomly initialised torchvision ResNet-50. The numbers are meaningless.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torchvision.models import resnet50  # noqa: E402

from skinlesion.models import PaperSkinNet, count_flops, load_imagenet_weights  # noqa: E402
from skinlesion.run import main  # noqa: E402


def check_transfer():
    m = PaperSkinNet(8, dropout=0.3)
    ref = resnet50(weights=None).state_dict()
    rep = load_imagenet_weights(m, ref)
    sd = m.state_dict()
    assert torch.equal(sd["stem.0.weight"], ref["conv1.weight"])
    assert torch.equal(sd["layer3.5.body.6.weight"], ref["layer3.5.conv3.weight"])
    assert torch.equal(sd["layer2.0.short.0.weight"], ref["layer2.0.downsample.0.weight"])
    print("transfer mapping OK:", rep)
    print("GFLOPs/image:", count_flops(m) / 1e9)


if __name__ == "__main__":
    keep = "--keep" in sys.argv
    check_transfer()
    out = Path(tempfile.mkdtemp(prefix="skin_smoke_"))
    try:
        main(["--synthetic", "--synthetic-per-class", "10", "--epochs", "2", "--num-workers", "0", "--no-pretrained",
              "--out", str(out)])
        sys.path.insert(0, str(ROOT / "scripts"))
        import build_report
        build_report.main(out, out / "report_smoke.docx")
        for f in ["summary.json", "comparison.csv", "comparison.md", "robustness.json", "figures/metrics_comparison.png",
                  "figures/confusion_matrices.png", "figures/robustness.png", "figures/gradcam_gallery.png",
                  "improved/best_model.pt", "report_smoke.docx"]:
            assert (out / f).exists(), f"missing {f}"
        print(f"\nSMOKE TEST PASSED - outputs in {out}")
        if not keep:
            shutil.rmtree(out, ignore_errors=True)
    except Exception:
        print("outputs kept in", out)
        raise
