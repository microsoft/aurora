"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import functools
import math
from typing import Optional, TypeVar

import torch
from einops import rearrange
from timm.models.vision_transformer import trunc_normal_
from torch import nn

__all__ = [
    "unpatchify",
    "check_lat_lon_dtype",
    "maybe_adjust_windows",
    "check_window_alignment",
    "init_weights",
    "fp16_safe_scaled_dot_product_attention",
]


def unpatchify(x: torch.Tensor, V: int, H: int, W: int, P: int) -> torch.Tensor:
    """Unpatchify hidden representation.

    Args:
        x (torch.Tensor): Patchified input of shape `(B, L, C, V * P^2)` where `P` is the
            patch size.
        V (int): Number of variables.
        H (int): Number of latitudes.
        W (int): Number of longitudes.
        P (int): Patch size.

    Returns:
        torch.Tensor: Unpatchified representation of shape `(B, V, C, H, W)`.
    """
    assert x.dim() == 4, f"Expected 4D tensor, but got {x.dim()}D."
    B, C = x.size(0), x.size(2)
    H = H // P
    W = W // P
    assert x.size(1) == H * W
    assert x.size(-1) == V * P**2

    x = x.reshape(shape=(B, H, W, C, P, P, V))
    x = rearrange(x, "B H W C P1 P2 V -> B V C H P1 W P2")
    x = x.reshape(shape=(B, V, C, H * P, W * P))
    return x


def check_lat_lon_dtype(lat: torch.Tensor, lon: torch.Tensor) -> None:
    """Assert that `lat` and `lon` are at least `float32`s."""
    assert lat.dtype in [torch.float32, torch.float64], f"Latitude num. unstable: {lat.dtype}."
    assert lon.dtype in [torch.float32, torch.float64], f"Longitude num. unstable: {lon.dtype}."


T = TypeVar("T", tuple[int, int], tuple[int, int, int])


def maybe_adjust_windows(window_size: T, shift_size: T, res: T) -> tuple[T, T]:
    """Adjust the window size and shift size if the input resolution is smaller than the window
    size."""
    err_msg = f"Expected same length, found {len(window_size)}, {len(shift_size)} and {len(res)}."
    assert len(window_size) == len(shift_size) == len(res), err_msg

    mut_shift_size, mut_window_size = list(shift_size), list(window_size)
    for i in range(len(res)):
        if res[i] <= window_size[i]:
            mut_shift_size[i] = 0
            mut_window_size[i] = res[i]

    new_window_size: T = tuple(mut_window_size)  # type: ignore[assignment]
    new_shift_size: T = tuple(mut_shift_size)  # type: ignore[assignment]

    assert min(new_window_size) > 0, f"Window size must be positive. Found {new_window_size}."
    assert min(new_shift_size) >= 0, f"Shift size must be non-negative. Found {new_shift_size}."

    return new_window_size, new_shift_size


def _latent_heights(h: int, num_stages: int) -> list[int]:
    """Heights of the latent grid at every encoder stage. `PatchMerging3D` pads odd heights."""
    hs = [h]
    for _ in range(num_stages - 1):
        hs.append((hs[-1] + hs[-1] % 2) // 2)
    return hs


def _misaligned_stage(
    start: int, h: int, global_h: int, window_height: int, num_stages: int
) -> Optional[int]:
    """Find the first encoder stage at which a band of a global grid is windowed differently.

    Every argument is counted in patches. The band consists of the patch rows `start` to
    `start + h - 1` of a global grid with `global_h` patch rows.

    In every Swin block, the latent grid is padded to a multiple of the window height, and
    :func:`aurora.model.swin3d.get_two_sidded_padding` puts half of the padding at the top. The
    window a row falls into is therefore determined by the top padding. Rows of the band are
    grouped into windows like in the global run if and only if, at every stage, the top paddings
    differ by the offset of the band modulo the window height. Moreover, the band must start on an
    even row before every patch merging, otherwise different rows are merged.

    Returns:
        int or None: Index of the first stage at which the windows of the band do not line up with
            the windows of the global grid. `None` if the windows line up at all stages.
    """
    band_hs = _latent_heights(h, num_stages)
    global_hs = _latent_heights(global_h, num_stages)
    for k, (hb, hg) in enumerate(zip(band_hs, global_hs)):
        if start % 2**k:
            return k
        offset = start // 2**k
        # `maybe_adjust_windows` shrinks the window and disables shifting for small grids.
        if (hb <= window_height) != (hg <= window_height):
            return k
        wh = min(window_height, hg)
        top_band = ((-hb) % wh) // 2
        top_global = ((-hg) % wh) // 2
        if (top_band - top_global - offset) % wh:
            return k
    return None


@functools.lru_cache(maxsize=32)
def _alignment(
    start: int, h: int, global_h: int, window_height: int, num_stages: int
) -> tuple[Optional[int], Optional[tuple[int, int]]]:
    """Cached version of :func:`_misaligned_stage` that also finds the smallest band that contains
    the given band and that is aligned. All arguments and outputs are counted in patches."""
    stage = _misaligned_stage(start, h, global_h, window_height, num_stages)
    if stage is None:
        return None, None
    best: Optional[tuple[int, int]] = None
    for s in range(start, -1, -1):
        if best is not None and start + h - s >= best[1]:
            break
        for e in range(start + h, global_h + 1):
            if best is not None and e - s >= best[1]:
                break
            if _misaligned_stage(s, e - s, global_h, window_height, num_stages) is None:
                best = (s, e - s)
                break
    return stage, best


def check_window_alignment(
    lat: torch.Tensor,
    patch_size: int,
    window_height: int,
    num_stages: int,
) -> Optional[str]:
    """Check whether a batch that covers only part of the globe is windowed like a global batch.

    If a batch covers a latitude band of a regular global grid, then the Swin backbone groups the
    latent rows into windows differently than it would for the full globe, unless the band is
    chosen carefully. In that case, the prediction differs from the prediction for the full globe
    everywhere in the band, not only near its edges. See
    https://github.com/microsoft/aurora/issues/87.

    Args:
        lat (torch.Tensor): Latitudes of the batch after cropping to a multiple of the patch size.
        patch_size (int): Patch size.
        window_height (int): Height of the windows of the Swin backbone.
        num_stages (int): Number of encoder stages of the Swin backbone.

    Returns:
        str or None: A message that explains the misalignment and how to fix it, or `None` if the
            windows line up or if the latitudes are not part of a regular global grid.
    """
    if lat.dim() != 1 or len(lat) < 2:
        return None
    lat = lat.detach().to("cpu", torch.float64)
    spacing = lat[:-1] - lat[1:]
    res = spacing.mean().item()
    if not torch.allclose(spacing, torch.full_like(spacing, res), rtol=1e-3, atol=0):
        return None

    # Determine the shape of the global grid after `Batch.crop` and the position of the band.
    global_rows = 180 / res + 1
    start_row = (90 - lat[0].item()) / res
    if abs(global_rows - round(global_rows)) > 1e-3 or abs(start_row - round(start_row)) > 1e-3:
        return None
    global_rows, start_row = round(global_rows), round(start_row)
    if global_rows % patch_size > 1:
        # `Batch.crop` would reject the global grid, so there is nothing to compare to.
        return None
    global_rows -= global_rows % patch_size
    rows = len(lat)
    if rows % patch_size or start_row + rows > global_rows:
        return None

    lat_first, lat_last = lat[0].item(), lat[-1].item()
    explanation = (
        f"The batch covers the latitudes from {lat_first:.2f} to {lat_last:.2f}, "
        f"but the windows of the Swin backbone do not line up with the windows for the full globe"
    )
    if start_row % patch_size:
        explanation += ", because the patches do not line up"
        # Look for an aligned band that contains the batch, rounded outwards to whole patches.
        s0 = start_row // patch_size
        h0 = -(-(start_row + rows) // patch_size) - s0
        stage, best = _alignment(s0, h0, global_rows // patch_size, window_height, num_stages)
        if stage is None:
            best = (s0, h0)
    else:
        stage, best = _alignment(
            start_row // patch_size,
            rows // patch_size,
            global_rows // patch_size,
            window_height,
            num_stages,
        )
        if stage is None:
            return None
        explanation += f" (first at encoder stage {stage + 1})"
    explanation += (
        ". The prediction will therefore differ from the prediction for the full globe everywhere "
        "in the batch, not only near its edges."
    )
    if best is not None:
        s, h = best
        north = 90 - s * patch_size * res
        south = 90 - ((s + h) * patch_size - 1) * res
        explanation += (
            f" The smallest band that contains the batch and that does line up runs from "
            f"{north:.2f} to {south:.2f}."
        )
    explanation += (
        " See https://microsoft.github.io/aurora/beware.html#running-aurora-on-part-of-the-globe."
    )
    return explanation


def fp16_safe_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention with float16 overflow protection.

    Equivalent to :func:`torch.nn.functional.scaled_dot_product_attention`, but clamps intermediate
    attention weights when running in float16 to prevent overflow or inf values that can appear with
    large sequence lengths.
    """
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    # Multiply scale into the key (instead of the result) to keep magnitudes lower.
    attn_weight = query @ (key.transpose(-2, -1) * scale_factor)
    if attn_weight.dtype == torch.float16:
        max_val = torch.finfo(attn_weight.dtype).max
        clamp_value = torch.where(torch.isinf(attn_weight).any(), max_val - 1000, max_val)
        attn_weight = torch.clamp(attn_weight, min=-clamp_value, max=clamp_value)
    if attn_mask is not None:
        attn_weight = attn_weight + attn_mask
    attn_weight = torch.softmax(attn_weight, dim=-1)
    if dropout_p > 0.0:
        attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value


def init_weights(m: nn.Module):
    """Initialise weights of a module with a truncated normal distribution.

    `nn.LayerNorm` is initialised with a `weight` of 1 and a `bias` of 0.

    Args:
        m (torch.nn.Module): Module.
    """
    if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)
