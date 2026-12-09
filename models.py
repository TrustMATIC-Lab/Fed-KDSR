"""Dilated temporal-convolutional backbone for SAS-FCIL (torch implementation).

The module is a drop-in replacement for the two backbone construction points of
the frozen SAS-FCIL engines:

* PU engines build their raw backbone through ``pu_base.build_unified_model``
  and expect a backbone that maps ``(B, 1, 4096)`` to a 256-d feature.
* HUST engines instantiate ``Backbone256()`` directly and expect the forward
  output ``(B, 256, 1)`` after global average pooling.

``TCNBackbone()`` satisfies both: it takes no required arguments, exposes
``out_dim``, and returns the globally pooled ``(B, out_dim, 1)`` tensor. The
arithmetic specification (parameter count, receptive field, GroupNorm modules)
lives in ``tcn_spec.py`` so it can be checked without torch.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import tcn_spec as spec
from vendor_pu.native_model import ExpandableCosineClassifier

RELEASE = spec.RELEASE
IDENTITY = spec.IDENTITY


def _group_norm(channels: int) -> nn.Module:
    groups = min(8, int(channels))
    while groups > 1 and int(channels) % groups != 0:
        groups -= 1
    return nn.GroupNorm(max(1, groups), int(channels))


class TCNBlock(nn.Module):
    """Two dilated convolutions with a residual shortcut and GroupNorm."""

    def __init__(self, cin: int, cout: int, dilation: int, stride: int) -> None:
        super().__init__()
        self.cin = int(cin)
        self.cout = int(cout)
        self.dilation = int(dilation)
        self.stride = int(stride)
        padding = self.dilation
        self.conv1 = nn.Conv1d(
            self.cin,
            self.cout,
            spec.BLOCK_KERNEL,
            stride=self.stride,
            padding=padding,
            dilation=self.dilation,
            bias=False,
        )
        self.norm1 = _group_norm(self.cout)
        self.conv2 = nn.Conv1d(
            self.cout,
            self.cout,
            spec.BLOCK_KERNEL,
            stride=1,
            padding=padding,
            dilation=self.dilation,
            bias=False,
        )
        self.norm2 = _group_norm(self.cout)
        if self.stride != 1 or self.cin != self.cout:
            self.shortcut: Optional[nn.Module] = nn.Sequential(
                nn.Conv1d(self.cin, self.cout, 1, stride=self.stride, bias=False),
                _group_norm(self.cout),
            )
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.shortcut is None else self.shortcut(x)
        out = F.relu(self.norm1(self.conv1(x)), inplace=True)
        out = self.norm2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class TCNBackbone(nn.Module):
    """Dilated TCN backbone with the SAS-FCIL feature width."""

    def __init__(
        self,
        out_dim: int = spec.FEATURE_DIM,
        channels: Optional[List[Any]] = None,
        dilations: Optional[List[int]] = None,
        strides: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        layout = self._resolve_layout(channels, dilations, strides)
        self.out_dim = int(out_dim)
        if int(layout[-1][1]) != self.out_dim:
            raise ValueError(
                "last block width %d does not match out_dim %d"
                % (int(layout[-1][1]), self.out_dim)
            )
        self.stem = nn.Sequential(
            nn.Conv1d(
                1,
                layout[0][0],
                spec.STEM_KERNEL,
                stride=spec.STEM_STRIDE,
                padding=spec.STEM_PADDING,
                bias=False,
            ),
            _group_norm(layout[0][0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(
                spec.POOL_KERNEL,
                stride=spec.POOL_STRIDE,
                padding=spec.POOL_PADDING,
            ),
        )
        for i, (cin, cout, dilation, stride) in enumerate(layout, 1):
            setattr(self, 'layer%d' % i, nn.Sequential(TCNBlock(cin, cout, dilation, stride)))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.identity = IDENTITY
        self._initialize_weights()

    @staticmethod
    def _resolve_layout(
        channels: Optional[List[Any]],
        dilations: Optional[List[int]],
        strides: Optional[List[int]],
    ) -> List[Any]:
        if channels is None:
            layout = [
                [int(cin), int(cout)]
                for cin, cout in spec.CHANNELS
            ]
        else:
            layout = [[int(pair[0]), int(pair[1])] for pair in channels]
        dilations = (
            [int(value) for value in spec.DILATIONS]
            if dilations is None
            else [int(value) for value in dilations]
        )
        strides = (
            [int(value) for value in spec.STRIDES]
            if strides is None
            else [int(value) for value in strides]
        )
        if not (len(layout) == len(dilations) == len(strides)):
            raise ValueError("channel, dilation and stride lists must have equal length")
        return [
            (pair[0], pair[1], dilations[index], strides[index])
            for index, pair in enumerate(layout)
        ]

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise RuntimeError("TCNBackbone expects (B, 1, L) or (B, L), got %s" % (tuple(x.shape),))
        out = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.pool(out)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pre-pooling feature map (used by the preflight shape check)."""
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))

    def extra_metadata(self) -> Dict[str, Any]:
        return {
            "backbone": IDENTITY,
            "backbone_family": "TCN",
            "out_dim": int(self.out_dim),
            "parameter_count": int(sum(p.numel() for p in self.parameters())),
            "groupnorm_modules": int(
                sum(1 for m in self.modules() if isinstance(m, nn.GroupNorm))
            ),
            "conv_modules": int(
                sum(1 for m in self.modules() if isinstance(m, nn.Conv1d))
            ),
            "receptive_field": int(spec.receptive_field()),
        }


def build_tcn_backbone(out_dim: int = spec.FEATURE_DIM, **kwargs: Any) -> TCNBackbone:
    """Factory used by the PU patch path and by server preflight."""
    return TCNBackbone(out_dim=out_dim, **kwargs)


def expected_groupnorm_modules() -> int:
    return int(spec.groupnorm_modules())


def _self_check() -> Dict[str, Any]:
    model = TCNBackbone()
    observed = int(sum(p.numel() for p in model.parameters()))
    if observed != spec.EXPECTED_BACKBONE_PARAMETERS:
        raise AssertionError(
            "TCN parameter count %d != %d"
            % (observed, spec.EXPECTED_BACKBONE_PARAMETERS)
        )
    if int(sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))) != spec.EXPECTED_GROUPNORM_MODULES:
        raise AssertionError("TCN GroupNorm count mismatch")
    with torch.no_grad():
        features = model(torch.zeros(2, 1, spec.WINDOW_LENGTH))
        raw = model.feature_map(torch.zeros(2, 1, spec.WINDOW_LENGTH))
    if tuple(features.shape) != (2, spec.FEATURE_DIM, 1):
        raise AssertionError("TCN pooled output shape %s" % (tuple(features.shape),))
    if tuple(raw.shape) != (2, spec.FEATURE_DIM, spec.EXPECTED_FEATURE_LENGTH):
        raise AssertionError("TCN feature map shape %s" % (tuple(raw.shape),))
    return {
        "release": RELEASE,
        "identity": IDENTITY,
        "parameter_count": observed,
        "groupnorm_modules": spec.EXPECTED_GROUPNORM_MODULES,
        "receptive_field": spec.EXPECTED_RECEPTIVE_FIELD,
        "pooled_shape": list(features.shape),
        "feature_map_shape": list(raw.shape),
    }


class BiasFreeLowRankResidual(nn.Module):
    """Original rank-4 client-local Stable path."""

    def __init__(self, width: int, rank: int, init_seed: int, preserve_rng_fn: Any) -> None:
        super().__init__()
        self.width, self.rank = int(width), int(rank)
        with preserve_rng_fn():
            torch.manual_seed(int(init_seed))
            self.down = nn.Linear(self.width, self.rank, bias=False)
            self.up = nn.Linear(self.rank, self.width, bias=False)
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5.0))
            nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            if int(x.shape[1]) != self.width:
                raise RuntimeError("2D residual width mismatch: %s" % (tuple(x.shape),))
            return x + self.up(F.gelu(self.down(x)))
        if x.ndim >= 3:
            if int(x.shape[1]) != self.width:
                raise RuntimeError("channel residual width mismatch: %s" % (tuple(x.shape),))
            y = x.movedim(1, -1)
            y = y + self.up(F.gelu(self.down(y)))
            return y.movedim(-1, 1)
        raise RuntimeError("unsupported residual ndim=%d" % x.ndim)


class PrivateLowRankFeatureAdapter(nn.Module):
    """Original rank-8 client-private feature adapter."""

    def __init__(self, feature_dim: int, rank: int) -> None:
        super().__init__()
        self.feature_dim, self.rank = int(feature_dim), int(rank)
        self.down = nn.Linear(self.feature_dim, self.rank, bias=True)
        self.up = nn.Linear(self.rank, self.feature_dim, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.up(F.gelu(self.down(features)))


class FedKDSRReadout(nn.Module):
    """Compose TCN, cosine classifier and the four client-local Stable paths.

    Pass a client's Private adapter for the personalized readout; omit it for
    the Shared readout. The original training engine manages the four local
    Stable states and constructs its own training model in runtime/.
    """

    def __init__(self, backbone: nn.Module, classifier: nn.Module, stable_slots: nn.ModuleList) -> None:
        super().__init__()
        if len(stable_slots) != 4:
            raise ValueError("Fed-KDSR PU expects four client-local Stable paths")
        self.backbone = backbone
        self.classifier = classifier
        self.stable_slots = stable_slots

    def forward(self, x: torch.Tensor, client_id: int, private_adapter: Optional[nn.Module] = None,
                stable_enabled: bool = True) -> torch.Tensor:
        if int(client_id) not in range(4):
            raise ValueError("client_id must be between 0 and 3")
        features = self.backbone(x).flatten(1)
        if stable_enabled:
            features = self.stable_slots[int(client_id)](features)
        if private_adapter is not None:
            features = private_adapter(features)
        return self.classifier(features)


if __name__ == "__main__":
    import json

    print(json.dumps(_self_check(), indent=2, sort_keys=True))
