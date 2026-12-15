"""Architectures neuronales fidèles à Garcin et al. (ICML 2022) et Cao et al. (NeurIPS 2019).

Contient :
  - CosineLinear : couche de classification normalisée L2 (Wang et al., 2018 ; Cao et al., 2019)
  - DenseNetCIFAR : DenseNet 40-40 (Huang et al., 2017 ; Berrada et al., 2018 ; Garcin et al., 2022)
  - ResNet32CIFAR : ResNet-32 CIFAR (He et al., 2016 ; Cao et al., 2019 LDAM pour CIFAR-100-LT)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# COUCHE DE CLASSIFICATION COSINUS (NORMALISATION L2)
# ============================================================================
class CosineLinear(nn.Module):
    """Couche linéaire normalisée en norme L2 : s_k = scale * <w_k/||w_k||, h/||h||>.

    Empêche le réseau d'écraser les marges inégales m_y en gonflant ||w_k|| ou ||h||.
    """

    def __init__(self, in_features: int, num_classes: int, scale: float = 50.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_norm = F.normalize(h, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(h_norm, w_norm)


def _make_head(in_features: int, num_classes: int, use_cosine: bool, cosine_scale: float) -> nn.Module:
    if use_cosine:
        return CosineLinear(in_features, num_classes, scale=cosine_scale)
    return nn.Linear(in_features, num_classes)


# ============================================================================
# DENSENET 40-40 POUR CIFAR (Huang et al., 2017 ; Berrada et al., 2018 ; Garcin et al., 2022)
# ============================================================================
class _BottleneckLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        inter_channels = 4 * growth_rate
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(inter_channels)
        self.conv2 = nn.Conv2d(inter_channels, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        return torch.cat([x, out], dim=1)


class _BasicDenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        return torch.cat([x, out], dim=1)


class _Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(F.relu(self.bn(x), inplace=True))
        return F.avg_pool2d(out, kernel_size=2, stride=2)


class DenseNetCIFAR(nn.Module):
    """DenseNet-BC 40-40 (depth=40, growth_rate=40, compression=0.5).

    Architecture exacte utilisée dans Berrada et al. (ICLR 2018) et Garcin et al. (ICML 2022)
    sur CIFAR-100 (~1,8 M de paramètres).
    """

    def __init__(
        self,
        depth: int = 40,
        growth_rate: int = 40,
        reduction: float = 0.5,
        bottleneck: bool = True,
        num_classes: int = 100,
        use_cosine: bool = False,
        cosine_scale: float = 50.0,
    ):
        super().__init__()
        if bottleneck:
            assert (depth - 4) % 6 == 0, "Pour DenseNet-BC, (depth - 4) doit être multiple de 6"
            n_layers = (depth - 4) // 6
            block_cls = _BottleneckLayer
            num_channels = 2 * growth_rate
        else:
            assert (depth - 4) % 3 == 0, "Pour DenseNet, (depth - 4) doit être multiple de 3"
            n_layers = (depth - 4) // 3
            block_cls = _BasicDenseLayer
            num_channels = 16

        self.conv1 = nn.Conv2d(3, num_channels, kernel_size=3, padding=1, bias=False)

        self.block1, num_channels = self._make_block(block_cls, num_channels, growth_rate, n_layers)
        out_c = int(math.floor(num_channels * reduction))
        self.trans1 = _Transition(num_channels, out_c)
        num_channels = out_c

        self.block2, num_channels = self._make_block(block_cls, num_channels, growth_rate, n_layers)
        out_c = int(math.floor(num_channels * reduction))
        self.trans2 = _Transition(num_channels, out_c)
        num_channels = out_c

        self.block3, num_channels = self._make_block(block_cls, num_channels, growth_rate, n_layers)
        self.bn_final = nn.BatchNorm2d(num_channels)
        self.feature_dim = num_channels
        self.fc = _make_head(num_channels, num_classes, use_cosine=use_cosine, cosine_scale=cosine_scale)

        self._init_weights()

    @staticmethod
    def _make_block(block_cls, in_channels: int, growth_rate: int, n_layers: int):
        layers = []
        c = in_channels
        for _ in range(n_layers):
            layers.append(block_cls(c, growth_rate))
            c += growth_rate
        return nn.Sequential(*layers), c

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.trans1(self.block1(out))
        out = self.trans2(self.block2(out))
        out = F.relu(self.bn_final(self.block3(out)), inplace=True)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.extract_features(x)
        return self.fc(h)

    @torch.no_grad()
    def classifier_weight_norms(self) -> torch.Tensor:
        """Retourne ||w_k||_2 pour chaque classe k (diagnostic du biais long-tail / Berrada)."""
        return self.fc.weight.detach().float().norm(p=2, dim=1).cpu()


# ============================================================================
# RESNET-32 CIFAR (Cao et al., 2019 — standard CIFAR-100-LT)
# ============================================================================
class _ResBlockCIFAR(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.shortcut(x), inplace=True)
        return out


class ResNet32CIFAR(nn.Module):
    """ResNet-32 pour images 32x32 (He et al., 2016 ; benchmark LDAM CIFAR-100-LT)."""

    def __init__(
        self,
        num_classes: int = 100,
        use_cosine: bool = False,
        cosine_scale: float = 50.0,
        width_mult: int = 1,
    ):
        super().__init__()
        c1, c2, c3 = 16 * width_mult, 32 * width_mult, 64 * width_mult
        self.in_planes = c1
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.layer1 = self._make_layer(c1, 5, stride=1)
        self.layer2 = self._make_layer(c2, 5, stride=2)
        self.layer3 = self._make_layer(c3, 5, stride=2)
        self.feature_dim = c3
        self.fc = _make_head(c3, num_classes, use_cosine=use_cosine, cosine_scale=cosine_scale)
        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_ResBlockCIFAR(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        return F.adaptive_avg_pool2d(out, 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))

    @torch.no_grad()
    def classifier_weight_norms(self) -> torch.Tensor:
        return self.fc.weight.detach().float().norm(p=2, dim=1).cpu()


def build_model(
    arch: str = "densenet40",
    num_classes: int = 100,
    use_cosine: bool = False,
    cosine_scale: float = 50.0,
) -> nn.Module:
    arch_l = arch.lower()
    if arch_l in ("densenet40", "densenet40_40", "densenet-bc-40-40"):
        return DenseNetCIFAR(
            depth=40,
            growth_rate=40,
            reduction=0.5,
            bottleneck=True,
            num_classes=num_classes,
            use_cosine=use_cosine,
            cosine_scale=cosine_scale,
        )
    if arch_l in ("resnet32", "resnet32_cifar"):
        return ResNet32CIFAR(
            num_classes=num_classes,
            use_cosine=use_cosine,
            cosine_scale=cosine_scale,
            width_mult=1,
        )
    if arch_l in ("resnet32_w2", "wideresnet32"):
        return ResNet32CIFAR(
            num_classes=num_classes,
            use_cosine=use_cosine,
            cosine_scale=cosine_scale,
            width_mult=2,
        )
    raise ValueError(f"Architecture inconnue : {arch}")
