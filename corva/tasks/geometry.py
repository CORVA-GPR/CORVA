"""Check xywh exports against recorded resize transforms without using labels."""
from __future__ import annotations

import math

from .common import ContractError, finite, integer, require


# Maximum coordinate error in original-image pixels.
PIXEL_TOLERANCE = 1e-6


def _numbers(values, size, name):
    require(isinstance(values, (list, tuple)) and len(values) == size, f"invalid {name}")
    result = []
    for value in values:
        if isinstance(value, str):  # accept decimal strings from serialized traces
            try:
                value = float(value)
            except ValueError as exc:
                raise ContractError(f"invalid decimal {name}") from exc
        result.append(finite(value, name))
    return result


def _size(trace, name):
    size = trace.get(name)
    require(isinstance(size, (list, tuple)) and len(size) == 2, f"invalid {name}")
    for value in size:
        integer(value, name, 1)
        finite(value, name)
    return tuple(size)


def check_resize(exported_xywh, trace, *, image_size_wh=None):
    """Measure the maximum coordinate error against the inverse transform.

    The pre-export xywh prediction and resize parameters must be recorded by
    the pipeline. Agreement tests their consistency, not their provenance or
    semantic accuracy. A declaration alone provides no transform evidence.
    """
    require(isinstance(trace, dict), "resize_trace must be an object")
    require(trace.get("operation", "pure_resize") == "pure_resize"
            and trace.get("crop_xywh") is None
            and trace.get("padding_ltrb", [0] * 4) == [0] * 4,
            "resize_trace requires a pure resize without crop or padding")
    original = _size(trace, "input_size_wh")
    resized = _size(trace, "output_size_wh")
    if image_size_wh is not None:
        require(original == tuple(image_size_wh), "resize_trace input size differs from original image")
    scales = _numbers(trace.get("scale_xy"), 2, "resize scale")
    require(all(scale > 0 and abs(src * scale - dst) <= PIXEL_TOLERANCE
                for src, scale, dst in zip(original, scales, resized)),
            "resize scale disagrees with recorded image dimensions")
    encoded = _numbers(trace.get("encoded_box_xywh"), 4, "resized xywh")
    exported = _numbers(exported_xywh, 4, "exported xywh")
    for box, (width, height) in ((encoded, resized), (exported, original)):
        x, y, w, h = box
        require(x >= 0 and y >= 0 and w > 0 and h > 0
                and x + w <= width + PIXEL_TOLERANCE and y + h <= height + PIXEL_TOLERANCE,
                "resize_trace box lies outside its frame")
    inverse = [value / scale for value, scale in zip(encoded, scales * 2)]
    residual = max(abs(actual - expected) for actual, expected in zip(exported, inverse))
    require(math.isfinite(residual), "non-finite transform residual")
    return {"inverse_xywh": inverse, "max_transform_residual_px": residual,
            "transform_consistency": residual <= PIXEL_TOLERANCE}
