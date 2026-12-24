"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import warnings
from datetime import datetime

import pytest
import torch

from aurora import Aurora, Batch, Metadata
from aurora.model.swin3d import compute_3d_shifted_window_mask, pad_3d, window_partition_3d
from aurora.model.util import _latent_heights, _misaligned_stage, check_window_alignment

WS = (2, 6, 12)


def lat_band(north: float, south: float, res: float = 0.25) -> torch.Tensor:
    n = round((north - south) / res) + 1
    return torch.linspace(north, south, n, dtype=torch.float64)


def check(lat: torch.Tensor) -> str | None:
    return check_window_alignment(lat, patch_size=4, window_height=6, num_stages=3)


def test_global_grid_is_aligned() -> None:
    assert check(lat_band(90, -90)[:-1]) is None


def test_band_from_pole_aligned() -> None:
    # 336 rows: 84, 42, and 21 latent rows at the three stages.
    assert check(lat_band(90, 6.25)) is None


def test_band_from_pole_misaligned_at_stage_3() -> None:
    # 384 rows: 24 latent rows at stage 3 without padding, whereas the global grid has one row of
    # padding at the top.
    msg = check(lat_band(90, -5.75))
    assert msg is not None
    assert "stage 3" in msg
    assert "everywhere" in msg
    # The suggested band must contain the batch and must itself be aligned.
    assert "from 90.00 to -" in msg


def test_band_misaligned_at_stage_1() -> None:
    msg = check(lat_band(80, 10.25))
    assert msg is not None
    assert "stage 1" in msg


def test_patches_do_not_line_up() -> None:
    msg = check(lat_band(89.5, 9.75))
    assert msg is not None
    assert "patches do not line up" in msg
    assert "from 90.00" in msg


@pytest.mark.parametrize(
    "lat",
    [
        torch.tensor([90.0]),  # Too short to say anything.
        lat_band(90, 6.25)[None].repeat(3, 1),  # Not one dimensional.
        lat_band(89.875, 6.125),  # Not on the global grid.
        torch.tensor([90.0, 89.0, 87.5, 87.0]),  # Not regular.
    ],
)
def test_not_applicable(lat: torch.Tensor) -> None:
    assert check(lat) is None


def test_suggested_band_is_aligned() -> None:
    for north, south in [(90, -5.75), (80, 10.25), (66, 10.25), (50, -29.75), (89.5, 9.75)]:
        msg = check(lat_band(north, south))
        assert msg is not None
        suggestion = msg.split("runs from ")[1].split(". See")[0]
        sug_north, sug_south = (float(x) for x in suggestion.split(" to "))
        assert sug_north >= north and sug_south <= south
        assert check(lat_band(sug_north, sug_south)) is None


def _neighbourhoods(row_ids: torch.Tensor, shifted: bool) -> dict[int, frozenset[int]]:
    """For every latent row, find the global rows that it attends to.

    The latent rows are labelled with the global row IDs, and the labels are pushed through exactly
    the operations that :class:`aurora.model.swin3d.Swin3DTransformerBlock` applies before
    attention.
    """
    C, W = 4, 24
    H = row_ids.numel()
    ss = tuple(w // 2 for w in WS) if shifted else (0, 0, 0)
    x = row_ids.view(1, 1, H, 1, 1).expand(1, C, H, W, 1).clone().float() + 1  # 0 is padding.
    if shifted:
        x = torch.roll(x, shifts=tuple(-s for s in ss), dims=(1, 2, 3))
        _, img_mask = compute_3d_shifted_window_mask(C, H, W, WS, ss, x.device, x.dtype)
    pad = ((-C) % WS[0], (-H) % WS[1], (-W) % WS[2])
    n_tokens = WS[0] * WS[1] * WS[2]
    windows = window_partition_3d(pad_3d(x, pad), WS).reshape(-1, n_tokens)
    if shifted:
        groups = window_partition_3d(img_mask, WS).reshape(-1, n_tokens)
    else:
        groups = torch.zeros_like(windows)
    out: dict[int, set[int]] = {}
    for window, group in zip(windows, groups):
        for g in group.unique():
            rows = {int(r) - 1 for r in window[group == g] if r > 0}
            for r in rows:
                out.setdefault(r, set()).update(rows)
    return {k: frozenset(v) for k, v in out.items()}


@pytest.mark.parametrize(
    "start, h",
    [(0, 84), (0, 96), (10, 70), (0, 108), (24, 84), (25, 84), (48, 60), (24, 36), (0, 120)],
)
def test_rule_matches_swin_windowing(start: int, h: int) -> None:
    """Rows far enough from the edges of the band should attend to exactly the same global rows as
    in the global run if and only if the rule says that the band is aligned. Counted in patches."""
    global_h = 180
    # The mask groups at the edges and the wrap-around of the shift reach this far into the band.
    margin = WS[1] + WS[1] // 2 - 1
    matches = True
    for k, (hb, hg) in enumerate(zip(_latent_heights(h, 3), _latent_heights(global_h, 3))):
        if start % 2**k:
            matches = False
            break
        if hb <= 2 * margin + WS[1]:
            continue  # No interior left to compare.
        offset = start // 2**k
        for shifted in [False, True]:
            n_global = _neighbourhoods(torch.arange(hg), shifted)
            n_band = _neighbourhoods(torch.arange(offset, offset + hb), shifted)
            for r in range(offset + margin, min(offset + hb, hg) - margin):
                matches &= n_global[r] == n_band[r]
    aligned = _misaligned_stage(start, h, global_h, WS[1], 3) is None
    assert aligned == matches


@pytest.fixture(scope="module")
def global_batch() -> Batch:
    """Random batch on the global 0.25 degrees grid, but with only 48 longitudes."""
    gen = torch.Generator().manual_seed(1)
    h, w = 720, 48
    return Batch(
        surf_vars={k: torch.randn(1, 2, h, w, generator=gen) for k in ("2t", "10u", "10v", "msl")},
        static_vars={k: torch.randn(h, w, generator=gen) for k in ("lsm", "z", "slt")},
        atmos_vars={
            k: torch.randn(1, 2, 4, h, w, generator=gen) for k in ("z", "u", "v", "t", "q")
        },
        metadata=Metadata(
            lat=torch.linspace(90, -89.75, h),
            lon=torch.arange(0, 12, 0.25),
            time=(datetime(2020, 6, 1, 12, 0),),
            atmos_levels=(100, 250, 500, 850),
        ),
    )


def _rows(batch: Batch, r0: int, r1: int) -> Batch:
    return Batch(
        surf_vars={k: v[..., r0:r1, :] for k, v in batch.surf_vars.items()},
        static_vars={k: v[r0:r1, :] for k, v in batch.static_vars.items()},
        atmos_vars={k: v[..., r0:r1, :] for k, v in batch.atmos_vars.items()},
        metadata=Metadata(
            lat=batch.metadata.lat[r0:r1],
            lon=batch.metadata.lon,
            time=batch.metadata.time,
            atmos_levels=batch.metadata.atmos_levels,
        ),
    )


@pytest.fixture(scope="module")
def tiny_model() -> Aurora:
    model = Aurora(
        encoder_depths=(1, 1, 1),
        encoder_num_heads=(1, 2, 4),
        decoder_depths=(1, 1, 1),
        decoder_num_heads=(4, 2, 1),
        embed_dim=16,
        num_heads=1,
        use_lora=False,
    )
    model.eval()
    # Many layers are initialised such that the backbone initially does nothing. Perturb all
    # parameters to make sure that the windows matter.
    gen = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    return model


def test_model_warns_if_misaligned(tiny_model: Aurora, global_batch: Batch) -> None:
    with pytest.warns(UserWarning, match="do not line up"), torch.inference_mode():
        tiny_model(_rows(global_batch, 0, 384))


def test_model_does_not_warn_if_aligned(tiny_model: Aurora, global_batch: Batch) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with torch.inference_mode():
            tiny_model(_rows(global_batch, 0, 336))
            tiny_model(global_batch)


def test_aligned_band_reproduces_global_prediction(tiny_model: Aurora, global_batch: Batch) -> None:
    """Away from the edge of the band, an aligned band should give exactly the prediction for the
    full globe, whereas a misaligned band should not."""
    rows = slice(80, 120)  # 70 to 60.25 degrees north, far from the southern edge of every band.
    with warnings.catch_warnings(), torch.inference_mode():
        warnings.simplefilter("ignore")
        pred_global = tiny_model(global_batch).surf_vars["2t"][..., rows, :]
        for r1, aligned in [(336, True), (384, False), (352, False)]:
            pred_band = tiny_model(_rows(global_batch, 0, r1)).surf_vars["2t"][..., rows, :]
            assert torch.equal(pred_band, pred_global) == aligned, r1
