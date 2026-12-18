"""Model zoo for small dermatoscope images, from a linear classifier to a compact PSA-ECA network.

Convolutional models expose  .features(x) -> last feature map and .head(f) -> logits (used by Grad-CAM);
every model exposes          .embed(x)    -> penultimate vector (used by the embedding plot).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import InvertedResidualPSA, PSABottleneck


class Softmax(nn.Module):
    """Multinomial logistic regression on raw pixels: the simplest possible baseline."""
    conv = False

    def __init__(self, k, size=32, **_):
        super().__init__()
        self.fc = nn.Linear(3 * size * size, k)

    def embed(self, x):
        return x.flatten(1)

    def forward(self, x):
        return self.fc(x.flatten(1))


class MLP(nn.Module):
    """Fully connected network with two hidden layers. It sees pixels, not neighbourhoods."""
    conv = False

    def __init__(self, k, size=32, dropout=0.3, bn=True, **_):
        super().__init__()
        norm = (lambda c: nn.BatchNorm1d(c)) if bn else (lambda c: nn.Identity())
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(3 * size * size, 512), norm(512), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(512, 256), norm(256), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, k)

    def embed(self, x):
        return self.body(x)

    def forward(self, x):
        return self.fc(self.drop(self.body(x)))


class SimpleCNN(nn.Module):
    """Four conv-BN-ReLU stages with max-pooling, global average pooling and a linear head."""
    conv = True

    def __init__(self, k, dropout=0.3, bn=True, width=32, **_):
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c)) if bn else (lambda c: nn.Identity())

        def stage(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=not bn), norm(cout), nn.ReLU(inplace=True))

        w = width
        self.conv1, self.conv2, self.conv3, self.conv4 = stage(3, w), stage(w, 2 * w), stage(2 * w, 4 * w), stage(4 * w, 8 * w)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(8 * w, k)

    def features(self, x):
        x = self.pool(self.conv1(x))
        x = self.pool(self.conv2(x))
        x = self.pool(self.conv3(x))
        return self.conv4(x)

    def head(self, f):
        return self.fc(self.drop(f.mean((2, 3))))

    def embed(self, x):
        return self.features(x).mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.short(x))


class ResNet20(nn.Module):
    """ResNet-20 for small images (He et al. 2016, Sec. 4.2): 3 stages x 3 residual blocks, 16/32/64 channels."""
    conv = True

    def __init__(self, k, dropout=0.0, **_):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        layers, c = [], 16
        for w, s in [(16, 1), (32, 2), (64, 2)]:
            for i in range(3):
                layers.append(BasicBlock(c, w, s if i == 0 else 1))
                c = w
        self.layer1, self.layer2, self.layer3 = (nn.Sequential(*layers[i:i + 3]) for i in (0, 3, 6))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, k)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def features(self, x):
        return self.layer3(self.layer2(self.layer1(self.stem(x))))

    def head(self, f):
        return self.fc(self.drop(f.mean((2, 3))))

    def embed(self, x):
        return self.features(x).mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


class PSAECAMini(nn.Module):
    """A compact version of the paper's network: the same Improved-PSA bottlenecks (depthwise 3/5/7/9 kernels + ECA)
    and inverted-residual PSA block, with fewer channels and blocks so it trains on a CPU."""
    conv = True

    def __init__(self, k, dropout=0.0, **_):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.stage1 = PSABottleneck(32, 16)
        self.stage2 = nn.Sequential(PSABottleneck(64, 32, 2), PSABottleneck(128, 32))
        self.stage3 = nn.Sequential(PSABottleneck(128, 64, 2), InvertedResidualPSA(256, 512, 256))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, k)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.groups == 1 and m.kernel_size != (1,):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def features(self, x):
        return self.stage3(self.stage2(self.stage1(self.stem(x))))

    def head(self, f):
        return self.fc(self.drop(f.mean((2, 3))))

    def embed(self, x):
        return self.features(x).mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


ARCHS = {"softmax": Softmax, "mlp": MLP, "cnn": SimpleCNN, "resnet20": ResNet20, "psa_eca": PSAECAMini}
ARCH_LABEL = {"softmax": "Softmax regression", "mlp": "Multilayer perceptron", "cnn": "Simple CNN",
              "resnet20": "ResNet-20", "psa_eca": "PSA-ECA (compact)"}


def build(arch: str, k: int = 7, **kw) -> nn.Module:
    return ARCHS[arch](k, **kw)
