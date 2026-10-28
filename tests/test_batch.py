"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.interpolate import RegularGridInterpolator as RGI

from tests.conftest import SavedBatch

from aurora import Batch, Metadata
from aurora.batch import interpolate


def interpolate_numpy(
    v: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    lat_new: np.ndarray,
    lon_new: np.ndarray,
) -> np.ndarray:
    """Like :func:`aurora.batch.interpolate`, but with SciPy and for NumPy tensors."""

    # Implement periodic longitudes in `lon`.
    assert (np.diff(lon) > 0).all()
    lon = np.concatenate((lon[-1:] - 360, lon, lon[:1] + 360))

    # Merge all batch dimensions into one.
    batch_shape = v.shape[:-2]
    v = v.reshape(-1, *v.shape[-2:])

    # Loop over all batch elements.
    vs_regridded = []
    for vi in v:
        # Implement periodic longitudes in `vi`.
        vi = np.concatenate((vi[:, -1:], vi, vi[:, :1]), axis=1)

        rgi = RGI(
            (lat, lon),
            vi,
            method="linear",
            bounds_error=False,  # Allow out of bounds, for the latitudes.
            fill_value=None,  # Extrapolate latitudes if they are out of bounds.
        )
        lat_new_grid, lon_new_grid = np.meshgrid(
            lat_new,
            lon_new,
            indexing="ij",
            sparse=True,
        )
        vs_regridded.append(rgi((lat_new_grid, lon_new_grid)))

    # Recreate the batch dimensions.
    v_regridded = np.stack(vs_regridded, axis=0)
    v_regridded = v_regridded.reshape(*batch_shape, lat_new.shape[0], lon_new.shape[0])

    return v_regridded


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_regrid(device: str) -> None:
    """Test regridding from an irregular grid against SciPy, and that the result stays on the
    device and is differentiable."""
    # Construct a batch on an irregular grid. The poles need extrapolation and longitude zero
    # falls between the last and first columns.
    lat = torch.tensor([75.0, 0.0, -60.0], device=device)
    lon = torch.tensor([30.0, 103.0, 238.0, 305.0], device=device)
    field = torch.arange(12.0, device=device).reshape(4, 3).T.requires_grad_()
    masked = field.detach().clone()
    masked[0, 1] = float("nan")
    batch = Batch(
        surf_vars={"2t": field[None, None]},
        static_vars={"z": field, "masked": masked},
        atmos_vars={"t": torch.stack((field, 2 * field))[None, None]},
        metadata=Metadata(lat=lat, lon=lon, time=(datetime(2023, 1, 1),), atmos_levels=(500, 850)),
    )

    # Regrid and test the device of the new coordinates.
    result = batch.regrid(45)
    assert result.metadata.lat.device == field.device
    assert result.metadata.lon.device == field.device

    # Test all variables against SciPy.
    coords = [
        c.cpu().double().numpy() for c in (lat, lon, result.metadata.lat, result.metadata.lon)
    ]
    for inputs, outputs in (
        (batch.surf_vars, result.surf_vars),
        (batch.static_vars, result.static_vars),
        (batch.atmos_vars, result.atmos_vars),
    ):
        for key, value in inputs.items():
            expected = interpolate_numpy(value.detach().cpu().double().numpy(), *coords)
            assert outputs[key].device == field.device
            assert outputs[key].dtype == torch.float32
            np.testing.assert_allclose(outputs[key].detach().cpu(), expected, rtol=1e-6, atol=1e-6)

    # Test the gradient of a weighted sum. Each interpolated basis field is a column of the linear
    # interpolation operator.
    basis = np.eye(field.numel()).reshape(-1, *field.shape)
    columns = interpolate_numpy(basis, *coords).reshape(field.numel(), -1)
    weights = torch.arange(40.0, device=device).reshape(5, 8)
    (result.static_vars["z"] * weights).sum().backward()
    expected_grad = (columns @ weights.cpu().numpy().ravel()).reshape(field.shape)
    np.testing.assert_allclose(field.grad.cpu(), expected_grad, rtol=1e-6, atol=1e-5)


def test_interpolate_rejects_invalid_coordinates() -> None:
    lat = torch.tensor([30.0, -30.0])
    lon = torch.tensor([0.0, 180.0])
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    v = torch.ones(2, 2)
    with pytest.raises(ValueError, match="must be vectors"):
        interpolate(v, lat_grid, lon_grid, lat, lon)
    with pytest.raises(ValueError, match="at least two latitudes"):
        interpolate(v[:1], lat[:1], lon, lat, lon)


def test_interpolation(test_input_output: tuple[Batch, SavedBatch]) -> None:
    batch, _ = test_input_output

    # Regridding to the same resolution shouldn't change the data.
    batch_regridded = batch.regrid(0.45)
    batch_regridded = batch_regridded.crop(4)  # Regridding added the south pole. Remove it again.

    for k in batch.surf_vars:
        np.testing.assert_allclose(
            batch.surf_vars[k],
            batch_regridded.surf_vars[k],
            rtol=5e-6,
        )
    for k in batch.static_vars:
        np.testing.assert_allclose(
            batch.static_vars[k],
            batch_regridded.static_vars[k],
            atol=1e-7,
        )
    for k in batch.atmos_vars:
        np.testing.assert_allclose(
            batch.atmos_vars[k],
            batch_regridded.atmos_vars[k],
            rtol=5e-6,
        )

    np.testing.assert_allclose(batch.metadata.lat, batch_regridded.metadata.lat, atol=1e-10)
    np.testing.assert_allclose(batch.metadata.lon, batch_regridded.metadata.lon, atol=1e-10)


def test_save_load(test_input_output: tuple[Batch, SavedBatch], tmp_path: Path) -> None:
    batch, _ = test_input_output

    batch.to_netcdf(tmp_path / "batch.nc")
    batch_loaded = Batch.from_netcdf(tmp_path / "batch.nc")

    for k in batch.surf_vars:
        np.testing.assert_allclose(batch.surf_vars[k], batch_loaded.surf_vars[k])
    for k in batch.static_vars:
        np.testing.assert_allclose(batch.static_vars[k], batch_loaded.static_vars[k])
    for k in batch.atmos_vars:
        np.testing.assert_allclose(batch.atmos_vars[k], batch_loaded.atmos_vars[k])

    np.testing.assert_allclose(batch.metadata.lat, batch_loaded.metadata.lat)
    np.testing.assert_allclose(batch.metadata.lon, batch_loaded.metadata.lon)
    assert batch.metadata.time == batch_loaded.metadata.time
    assert batch.metadata.atmos_levels == batch_loaded.metadata.atmos_levels
    assert batch.metadata.rollout_step == batch_loaded.metadata.rollout_step


def test_batch_rejects_metadata_time_length_mismatch(
    test_input_output: tuple[Batch, SavedBatch],
) -> None:
    batch, _ = test_input_output
    bad_metadata = dataclasses.replace(batch.metadata, time=batch.metadata.time * 2)
    with pytest.raises(ValueError, match=r"`time`"):
        dataclasses.replace(batch, metadata=bad_metadata)


def test_batch_rejects_atmos_levels_mismatch(test_input_output: tuple[Batch, SavedBatch]) -> None:
    batch, _ = test_input_output
    bad_metadata = dataclasses.replace(
        batch.metadata, atmos_levels=batch.metadata.atmos_levels[:-1]
    )
    with pytest.raises(ValueError, match=r"`atmos_levels`"):
        dataclasses.replace(batch, metadata=bad_metadata)


_LEVELS = (100, 250, 500, 850)


def _metadata(n_lat: int = 17, n_lon: int = 32, n_levels: int = 4) -> Metadata:
    return Metadata(
        lat=torch.linspace(90, -90, n_lat),
        lon=torch.linspace(0, 360, n_lon + 1)[:-1],
        time=(datetime(2020, 6, 1, 12, 0),),
        atmos_levels=_LEVELS[:n_levels],
    )


def _batch(metadata: Metadata | None = None) -> Batch:
    return Batch(
        surf_vars={"2t": torch.randn(1, 2, 17, 32)},
        static_vars={"lsm": torch.randn(17, 32)},
        atmos_vars={"z": torch.randn(1, 2, 4, 17, 32)},
        metadata=metadata if metadata is not None else _metadata(),
    )


@pytest.mark.parametrize("n_lat, n_lon", [(9, 32), (17, 16), (18, 32), (17, 33)])
def test_mismatching_lat_lon_and_spatial_shape(n_lat: int, n_lon: int) -> None:
    # The encoder only asserts this. That assertion carries no message and is removed under
    # `python -O`, so the mismatch reaches the caller as a bare `AssertionError` at best.
    with pytest.raises(ValueError, match="describe a grid of shape"):
        _batch(_metadata(n_lat=n_lat, n_lon=n_lon))


def test_matrix_lat_lon_is_accepted() -> None:
    metadata = _metadata()
    metadata.lat = metadata.lat[:, None].expand(17, 32)
    metadata.lon = metadata.lon[None, :].expand(17, 32)
    assert _batch(metadata).spatial_shape == (17, 32)


def test_mismatching_matrix_lat_lon() -> None:
    metadata = _metadata(n_lat=18)
    metadata.lat = metadata.lat[:, None].expand(18, 32)
    metadata.lon = metadata.lon[None, :].expand(18, 32)
    with pytest.raises(ValueError, match="latitude and longitude matrices"):
        _batch(metadata)


def test_inconsistent_spatial_shape_between_variables() -> None:
    with pytest.raises(AssertionError, match="same spatial shape"):
        dataclasses.replace(_batch(), static_vars={"lsm": torch.randn(9, 32)})


def test_inconsistent_history_between_variables() -> None:
    with pytest.raises(AssertionError, match="same history size"):
        dataclasses.replace(_batch(), atmos_vars={"z": torch.randn(1, 3, 4, 17, 32)})


def test_derived_batches_stay_valid(test_input_output: tuple[Batch, SavedBatch]) -> None:
    # The operations that construct new batches must not trip the validation.
    batch, _ = test_input_output
    for derived in (batch.to("cpu"), batch.crop(4), batch.regrid(0.45)):
        assert derived.spatial_shape == next(iter(derived.surf_vars.values())).shape[-2:]
