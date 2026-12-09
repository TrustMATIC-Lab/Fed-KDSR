"""Pure-Python TCN specification for SAS-FCIL.

No torch import: this module is safe to import with the standard library so the
local verifier can check the arithmetic without a PyTorch installation.

Identity
--------
SAS-FCIL TCN backbone: stem Conv1d(1 -> w0, k=15, s=2) + GroupNorm + ReLU +
MaxPool(3, 2, 1), then four dilated residual blocks with kernel 3 and dilations
1/2/4/8, output widths 64/128/256/256, and global average pooling to 256 features.
The convolutional receptive field excludes GroupNorm's temporal statistics and
the final global pooling. Symmetric padding makes this a noncausal window model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

RELEASE = "SAS_FCIL_TCN_BACKBONE_20261106_V2"
IDENTITY = "SAS-FCIL-TCN-32_64_128_256-K15-S2-D1_2_4_8-D256"

WINDOW_LENGTH = 4096
FEATURE_DIM = 256
STEM_KERNEL = 15
STEM_STRIDE = 2
STEM_PADDING = 7
POOL_KERNEL = 3
POOL_STRIDE = 2
POOL_PADDING = 1
BLOCK_KERNEL = 3
WIDTHS: Tuple[int, ...] = (32, 64, 128, 256)
CHANNELS: Tuple[Tuple[int, int], ...] = (
    (32, 64),
    (64, 128),
    (128, 256),
    (256, 256),
)
DILATIONS: Tuple[int, ...] = (1, 2, 4, 8)
STRIDES: Tuple[int, ...] = (2, 2, 2, 1)

# Expected values are asserted by verify_tcn_local.py and re-derived on the
# server from the constructed module; they are not tuning knobs.
EXPECTED_BACKBONE_PARAMETERS = 827552
EXPECTED_RECEPTIVE_FIELD = 1547
EXPECTED_GROUPNORM_MODULES = 12
EXPECTED_FEATURE_LENGTH = 128


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(int(maximum), int(channels))
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(1, groups)


def blocks() -> List[Dict[str, int]]:
    """Return the residual-block layout with resolved input/output channels."""
    layout: List[Dict[str, int]] = []
    for (cin, cout), dilation, stride in zip(CHANNELS, DILATIONS, STRIDES):
        layout.append(
            {
                "cin": int(cin),
                "cout": int(cout),
                "dilation": int(dilation),
                "stride": int(stride),
            }
        )
    return layout


def block_parameters(cin: int, cout: int, stride: int) -> int:
    total = cin * cout * BLOCK_KERNEL          # first dilated convolution
    total += 2 * cout                          # GroupNorm
    total += cout * cout * BLOCK_KERNEL        # second dilated convolution
    total += 2 * cout                          # GroupNorm
    if stride != 1 or cin != cout:
        total += cin * cout                    # 1x1 downsample
        total += 2 * cout                      # GroupNorm on the shortcut
    return int(total)


def parameter_count() -> int:
    total = WIDTHS[0] * STEM_KERNEL + 2 * WIDTHS[0]
    for block in blocks():
        total += block_parameters(block["cin"], block["cout"], block["stride"])
    return int(total)


def groupnorm_modules() -> int:
    count = 1
    for block in blocks():
        count += 2
        if block["stride"] != 1 or block["cin"] != block["cout"]:
            count += 1
    return int(count)


def output_length(length: int = WINDOW_LENGTH) -> int:
    value = length
    value = (value + 2 * STEM_PADDING - STEM_KERNEL) // STEM_STRIDE + 1
    value = (value + 2 * POOL_PADDING - POOL_KERNEL) // POOL_STRIDE + 1
    for block in blocks():
        dilation = block["dilation"]
        padding = dilation
        effective = dilation * (BLOCK_KERNEL - 1) + 1
        value = (value + 2 * padding - effective) // block["stride"] + 1
        value = (value + 2 * padding - effective) // 1 + 1
    return int(value)


def receptive_field() -> int:
    field = 1
    jump = 1
    field += (STEM_KERNEL - 1) * jump
    jump *= STEM_STRIDE
    field += (POOL_KERNEL - 1) * jump
    jump *= POOL_STRIDE
    for block in blocks():
        dilation = block["dilation"]
        field += (BLOCK_KERNEL - 1) * dilation * jump
        jump *= block["stride"]
        field += (BLOCK_KERNEL - 1) * dilation * jump
    return int(field)


def spec() -> Dict[str, Any]:
    return {
        "release": RELEASE,
        "identity": IDENTITY,
        "window_length": WINDOW_LENGTH,
        "feature_dim": FEATURE_DIM,
        "stem": {
            "kernel": STEM_KERNEL,
            "stride": STEM_STRIDE,
            "padding": STEM_PADDING,
            "pool_kernel": POOL_KERNEL,
            "pool_stride": POOL_STRIDE,
            "pool_padding": POOL_PADDING,
        },
        "blocks": blocks(),
        "widths": list(WIDTHS),
        "dilations": list(DILATIONS),
        "strides": list(STRIDES),
        "block_kernel": BLOCK_KERNEL,
        "normalization": "GroupNorm(max 8 groups, decreasing until divisible)",
        "groupnorm_groups": {int(w): _group_count(w) for w in sorted(set(WIDTHS))},
        "backbone_parameters": parameter_count(),
        "groupnorm_modules": groupnorm_modules(),
        "receptive_field": receptive_field(),
        "receptive_field_fraction": round(receptive_field() / float(WINDOW_LENGTH), 6),
        "feature_length": output_length(),
        "comparison": {
            "resnet18_1d_backbone_parameters": 963744,
            "note": "0.858x the 1-D ResNet-18 backbone; same feature width and head",
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(spec(), indent=2, sort_keys=True))
