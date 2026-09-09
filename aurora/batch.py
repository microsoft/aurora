"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable, Iterable, List

import numpy as np
import torch

from aurora.normalisation import (
    normalise_atmos_var,
    normalise_surf_var,
    unnormalise_atmos_var,
    unnormalise_surf_var,
)

__all__ = ["Metadata", "Batch", "tile_batch", "split_batch"]


@dataclasses.dataclass
class Metadata:
    """Metadata in a batch.

    Args:
        lat (:class:`torch.Tensor`): Latitudes.
        lon (:class:`torch.Tensor`): Longitudes.
        time (tuple[datetime, ...]): For every batch element, the time.
        atmos_levels (tuple[int | float, ...]): Pressure levels for the atmospheric variables in
            hPa.
        rollout_step (int, optional): How many roll-out steps were used to produce this prediction.
            If equal to `0`, which is the default, then this means that this is not a prediction,
            but actual data. This field is automatically populated by the model and used to use a
            separate LoRA for every roll-out step. Generally, you are safe to ignore this field.
    """

    lat: torch.Tensor
    lon: torch.Tensor
    time: tuple[datetime, ...]
    atmos_levels: tuple[int | float, ...]
    rollout_step: int = 0

    def __post_init__(self):
        if not (torch.all(self.lat <= 90) and torch.all(self.lat >= -90)):
            raise ValueError("Latitudes must be in the range [-90, 90].")
        if not (torch.all(self.lon >= 0) and torch.all(self.lon < 360)):
            raise ValueError("Longitudes must be in the range [0, 360).")

        # Validate vector-valued latitudes and longitudes:
        if self.lat.dim() == self.lon.dim() == 1:
            if not torch.all(self.lat[1:] - self.lat[:-1] < 0):
                raise ValueError("Latitudes must be strictly decreasing.")
            if not torch.all(self.lon[1:] - self.lon[:-1] > 0):
                raise ValueError("Longitudes must be strictly increasing.")

        # Validate matrix-valued latitudes and longitudes:
        elif self.lat.dim() == self.lon.dim() == 2:
            if not torch.all(self.lat[1:, :] - self.lat[:-1, :]):
                raise ValueError("Latitudes must be strictly decreasing along every column.")
            if not torch.all(self.lon[:, 1:] - self.lon[:, :-1] > 0):
                raise ValueError("Longitudes must be strictly increasing along every row.")

        else:
            raise ValueError(
                "The latitudes and longitudes must either both be vectors or both be matrices."
            )


@dataclasses.dataclass
class Batch:
    """A batch of data.

    Args:
        surf_vars (dict[str, :class:`torch.Tensor`]): Surface-level variables with shape
            `(b, t, h, w)`.
        static_vars (dict[str, :class:`torch.Tensor`]): Static variables with shape `(h, w)`.
        atmos_vars (dict[str, :class:`torch.Tensor`]): Atmospheric variables with shape
            `(b, t, c, h, w)`.
        metadata (:class:`Metadata`): Metadata associated to this batch.
    """

    surf_vars: dict[str, torch.Tensor]
    static_vars: dict[str, torch.Tensor]
    atmos_vars: dict[str, torch.Tensor]
    metadata: Metadata

    def __post_init__(self):
        b = next(iter(self.surf_vars.values())).shape[0]  # First dim. of (b, t, h, w)
        c = next(iter(self.atmos_vars.values())).shape[-3]  # Pressure-level dim. of (b, t, c, h, w)

        if len(self.metadata.time) != b:
            raise ValueError(
                f"`time` has length {len(self.metadata.time)}, but the batch size "
                f"is {b}. `time` must contain exactly one entry per batch element."
            )
        if len(self.metadata.atmos_levels) != c:
            raise ValueError(
                f"`atmos_levels` has length {len(self.metadata.atmos_levels)}, but the "
                f"atmospheric variables have {c} pressure levels. These must be equal."
            )

        surf = tuple(self.surf_vars.values())
        static = tuple(self.static_vars.values())
        atmos = tuple(self.atmos_vars.values())

        # Every variable must describe the same grid. Compare the last two dimensions rather than
        # the full shape: the static variables are `(h, w)` here but are expanded to `(b, t, h, w)`
        # inside the model, and the decoder constructs a batch before the history dimension is
        # inserted.
        spatial_shape = _consistent(
            (tuple(v.shape[-2:]) for v in surf + static + atmos if v.dim() >= 2),
            "spatial shape",
            "surface-level, static and atmospheric variables",
        )

        # The history dimension is only present on fully shaped variables, so check it only where
        # it exists.
        _consistent(
            [v.shape[1] for v in surf if v.dim() == 4]
            + [v.shape[1] for v in atmos if v.dim() == 5],
            "history size",
            "surface-level and atmospheric variables",
        )

        if spatial_shape is not None:
            self._check_lat_lon(*spatial_shape)

    def _check_lat_lon(self, h: int, w: int) -> None:
        """Check that the latitudes and longitudes describe an `h` by `w` grid."""
        lat, lon = self.metadata.lat, self.metadata.lon

        # :meth:`Metadata.__post_init__` has already checked that the latitudes and longitudes are
        # either both vectors or both matrices.
        if lat.dim() == 1:
            if lat.shape[0] != h or lon.shape[0] != w:
                raise ValueError(
                    f"The latitudes and longitudes describe a grid of shape "
                    f"{(lat.shape[0], lon.shape[0])}, but the variables have spatial shape "
                    f"{(h, w)}."
                )
        elif tuple(lat.shape) != (h, w) or tuple(lon.shape) != (h, w):
            raise ValueError(
                f"The latitude and longitude matrices have shapes {tuple(lat.shape)} and "
                f"{tuple(lon.shape)}, but the variables have spatial shape {(h, w)}."
            )

    @property
    def spatial_shape(self) -> tuple[int, int]:
        """Get the spatial shape from an arbitrary surface-level variable."""
        return next(iter(self.surf_vars.values())).shape[-2:]

    def normalise(
        self,
        surf_stats: dict[str, tuple[float, float]],
    ) -> "Batch":
        """Normalise all variables in the batch.

        Args:
            surf_stats (dict[str, tuple[float, float]]): For these surface-level variables, adjust
                the normalisation to the given tuple consisting of a new location and scale.

        Returns:
            :class:`.Batch`: Normalised batch.
        """
        return Batch(
            surf_vars={
                k: normalise_surf_var(v, k, stats=surf_stats) for k, v in self.surf_vars.items()
            },
            static_vars={
                k: normalise_surf_var(v, k, stats=surf_stats) for k, v in self.static_vars.items()
            },
            atmos_vars={
                k: normalise_atmos_var(v, k, self.metadata.atmos_levels)
                for k, v in self.atmos_vars.items()
            },
            metadata=self.metadata,
        )

    def unnormalise(
        self,
        surf_stats: dict[str, tuple[float, float]],
    ) -> "Batch":
        """Unnormalise all variables in the batch.

        Args:
            surf_stats (dict[str, tuple[float, float]]): For these surface-level variables, adjust
                the normalisation to the given tuple consisting of a new location and scale.

        Returns:
            :class:`.Batch`: Unnormalised batch.
        """
        return Batch(
            surf_vars={
                k: unnormalise_surf_var(v, k, stats=surf_stats) for k, v in self.surf_vars.items()
            },
            static_vars={
                k: unnormalise_surf_var(v, k, stats=surf_stats) for k, v in self.static_vars.items()
            },
            atmos_vars={
                k: unnormalise_atmos_var(v, k, self.metadata.atmos_levels)
                for k, v in self.atmos_vars.items()
            },
            metadata=self.metadata,
        )

    def crop(self, patch_size: int) -> "Batch":
        """Crop the variables in the batch to patch size `patch_size`."""
        h, w = self.spatial_shape

        if w % patch_size != 0:
            raise ValueError("Width of the data must be a multiple of the patch size.")

        if h % patch_size == 0:
            return self
        elif h % patch_size == 1:
            return Batch(
                surf_vars={k: v[..., :-1, :] for k, v in self.surf_vars.items()},
                static_vars={k: v[..., :-1, :] for k, v in self.static_vars.items()},
                atmos_vars={k: v[..., :-1, :] for k, v in self.atmos_vars.items()},
                metadata=Metadata(
                    lat=self.metadata.lat[:-1],
                    lon=self.metadata.lon,
                    atmos_levels=self.metadata.atmos_levels,
                    time=self.metadata.time,
                    rollout_step=self.metadata.rollout_step,
                ),
            )
        else:
            raise ValueError(
                f"There can at most be one latitude too many, "
                f"but there are {h % patch_size} too many."
            )

    def _fmap(self, f: Callable[[torch.Tensor], torch.Tensor]) -> "Batch":
        return Batch(
            surf_vars={k: f(v) for k, v in self.surf_vars.items()},
            static_vars={k: f(v) for k, v in self.static_vars.items()},
            atmos_vars={k: f(v) for k, v in self.atmos_vars.items()},
            metadata=Metadata(
                lat=f(self.metadata.lat),
                lon=f(self.metadata.lon),
                atmos_levels=self.metadata.atmos_levels,
                time=self.metadata.time,
                rollout_step=self.metadata.rollout_step,
            ),
        )

    def to(self, device: str | torch.device) -> "Batch":
        """Move the batch to another device."""
        return self._fmap(lambda x: x.to(device))

    def type(self, t: type) -> "Batch":
        """Convert everything to type `t`."""
        return self._fmap(lambda x: x.type(t))

    def regrid(self, res: float) -> "Batch":
        """Regrid the batch to a `res` degrees resolution.

        This uses bilinear interpolation. The result is `float32`, stays on the device of the
        batch, and is differentiable.

        This function is not optimised for accuracy. Use at your own risk.
        """

        shape = (round(180 / res) + 1, round(360 / res))
        device = self.metadata.lat.device
        lat_new = torch.from_numpy(np.linspace(90, -90, shape[0])).to(device)
        lon_new = torch.from_numpy(np.linspace(0, 360, shape[1], endpoint=False)).to(device)
        interpolate_res = partial(
            interpolate,
            lat=self.metadata.lat,
            lon=self.metadata.lon,
            lat_new=lat_new,
            lon_new=lon_new,
        )

        return Batch(
            surf_vars={k: interpolate_res(v) for k, v in self.surf_vars.items()},
            static_vars={k: interpolate_res(v) for k, v in self.static_vars.items()},
            atmos_vars={k: interpolate_res(v) for k, v in self.atmos_vars.items()},
            metadata=Metadata(
                lat=lat_new,
                lon=lon_new,
                atmos_levels=self.metadata.atmos_levels,
                time=self.metadata.time,
                rollout_step=self.metadata.rollout_step,
            ),
        )

    def to_netcdf(self, path: str | Path) -> None:
        """Write the batch to a file.

        This requires `xarray` and `netcdf4` to be installed.
        """
        try:
            import xarray as xr
        except ImportError as e:
            raise RuntimeError("`xarray` must be installed.") from e

        ds = xr.Dataset(
            {
                **{
                    f"surf_{k}": (("batch", "history", "latitude", "longitude"), _np(v))
                    for k, v in self.surf_vars.items()
                },
                **{
                    f"static_{k}": (("latitude", "longitude"), _np(v))
                    for k, v in self.static_vars.items()
                },
                **{
                    f"atmos_{k}": (("batch", "history", "level", "latitude", "longitude"), _np(v))
                    for k, v in self.atmos_vars.items()
                },
            },
            coords={
                "latitude": _np(self.metadata.lat),
                "longitude": _np(self.metadata.lon),
                "time": list(self.metadata.time),
                "level": list(self.metadata.atmos_levels),
                "rollout_step": self.metadata.rollout_step,
            },
        )
        # Enable compression and chunking to reduce file size.
        encoding = {}
        for name, var in ds.data_vars.items():
            enc: dict = {"zlib": True, "complevel": 4}
            dims = var.dims
            chunks: dict = {}
            if "history" in dims:
                chunks["history"] = 1
            if "level" in dims:
                chunks["level"] = 1
            if chunks:
                enc["chunksizes"] = tuple(chunks.get(d, s) for d, s in zip(dims, var.shape))
            encoding[name] = enc
        ds.to_netcdf(path, encoding=encoding)

    @classmethod
    def from_netcdf(cls, path: str | Path) -> "Batch":
        """Load a batch from a file."""
        try:
            import xarray as xr
        except ImportError as e:
            raise RuntimeError("`xarray` must be installed.") from e

        ds = xr.load_dataset(path, engine="netcdf4")

        surf_vars: List[str] = []
        static_vars: List[str] = []
        atmos_vars: List[str] = []

        for k in ds:
            if k.startswith("surf_"):
                surf_vars.append(k.removeprefix("surf_"))
            elif k.startswith("static_"):
                static_vars.append(k.removeprefix("static_"))
            elif k.startswith("atmos_"):
                atmos_vars.append(k.removeprefix("atmos_"))

        return Batch(
            surf_vars={k: torch.from_numpy(ds[f"surf_{k}"].values) for k in surf_vars},
            static_vars={k: torch.from_numpy(ds[f"static_{k}"].values) for k in static_vars},
            atmos_vars={k: torch.from_numpy(ds[f"atmos_{k}"].values) for k in atmos_vars},
            metadata=Metadata(
                lat=torch.from_numpy(ds.latitude.values),
                lon=torch.from_numpy(ds.longitude.values),
                time=tuple(ds.time.values.astype("datetime64[s]").tolist()),
                atmos_levels=tuple(ds.level.values),
                rollout_step=int(ds.rollout_step.values),
            ),
        )


def tile_batch(batch: Batch, n: int) -> Batch:
    """Tile `batch` along the batch dimension `n` times.

    Use `split_batch` to split the tiled batch, or a prediction for it, back into `n` batches.

    Args:
        batch (:class:`aurora.Batch`): The batch to tile.
        n (int): Number of times to tile.

    Returns:
        :class:`aurora.Batch`: `batch` tiled `n` times along the batch dimension.
    """
    return dataclasses.replace(
        batch,
        surf_vars={k: v.repeat(n, *([1] * (v.dim() - 1))) for k, v in batch.surf_vars.items()},
        atmos_vars={k: v.repeat(n, *([1] * (v.dim() - 1))) for k, v in batch.atmos_vars.items()},
        metadata=dataclasses.replace(batch.metadata, time=batch.metadata.time * n),
    )


def split_batch(batch: Batch, n: int) -> list[Batch]:
    """Split `batch` into `n` equally sized batches along the batch dimension.

    This undoes `tile_batch`.

    Args:
        batch (:class:`aurora.Batch`): The batch to split.
        n (int): Number of batches to split into.

    Returns:
        list[:class:`aurora.Batch`]: `batch` split into `n` equally sized batches.

    Raises:
        ValueError: If the batch size of `batch` is not divisible by `n`.
    """
    batch_size = next(iter(batch.surf_vars.values())).shape[0]
    b, remainder = divmod(batch_size, n)
    if remainder != 0:
        raise ValueError(f"Batch size `{batch_size}` must be divisible by `n = {n}`.")
    time = batch.metadata.time
    return [
        dataclasses.replace(
            batch,
            surf_vars={k: v[m * b : (m + 1) * b] for k, v in batch.surf_vars.items()},
            atmos_vars={k: v[m * b : (m + 1) * b] for k, v in batch.atmos_vars.items()},
            metadata=dataclasses.replace(batch.metadata, time=time[m * b : (m + 1) * b]),
        )
        for m in range(n)
    ]


def _consistent(values: Iterable, what: str, of_what: str) -> object | None:
    """Check that `values` are all equal.

    Args:
        values (iterable): Values to compare.
        what (str): Description of the values, used in the error message.
        of_what (str): Description of where the values came from, used in the error message.

    Returns:
        object or None: The common value, or `None` if `values` is empty.
    """
    unique = set(values)
    if len(unique) > 1:
        raise ValueError(
            f"The {of_what} must all have the same {what}, but found {sorted(unique)}."
        )
    return unique.pop() if unique else None


def _np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def interpolate(
    v: torch.Tensor,
    lat: torch.Tensor,
    lon: torch.Tensor,
    lat_new: torch.Tensor,
    lon_new: torch.Tensor,
) -> torch.Tensor:
    """Interpolate a variable `v` with latitudes `lat` and longitudes `lon` to new latitudes
    `lat_new` and new longitudes `lon_new`.

    Like in :class:`.Metadata`, `lat` must be strictly decreasing and `lon` strictly increasing.
    """
    # Validate the input.
    if not lat.dim() == lon.dim() == 1:
        raise ValueError("The latitudes and longitudes must be vectors.")
    if len(lat) < 2 or len(lon) < 1:
        raise ValueError("Interpolation requires at least two latitudes and one longitude.")
    if v.shape[-2:] != (len(lat), len(lon)):
        raise ValueError(
            f"The spatial shape `{tuple(v.shape[-2:])}` of the variable must match the "
            f"`{len(lat)}` latitudes and `{len(lon)}` longitudes."
        )

    # Perform the interpolation in double precision on the device of `v`.
    lat = lat.to(v.device, torch.float64)
    lon = lon.to(v.device, torch.float64)
    lat_new = lat_new.to(v.device, torch.float64)
    lon_new = lon_new.to(v.device, torch.float64)

    # Interpolate along the latitudes. These are decreasing, so flip them and undo the flip in the
    # indices.
    i, w = _neighbours(lat.flip(0), lat_new)
    i = len(lat) - 1 - i
    w = w[:, None]
    v = (1 - w) * v[..., i, :] + w * v[..., i - 1, :]

    # Interpolate along the longitudes. Implement periodic longitudes by padding `lon` with one
    # point on either side and wrapping the indices back.
    i, w = _neighbours(torch.cat((lon[-1:] - 360, lon, lon[:1] + 360)), lon_new)
    v = (1 - w) * v[..., (i - 1) % len(lon)] + w * v[..., i % len(lon)]

    return v.float()


def _neighbours(x: torch.Tensor, x_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For increasing `x`, find `i` and `w` such that `x_new = (1 - w) * x[i] + w * x[i + 1]`."""
    # Clamp the indices to extrapolate outside of the range of `x`.
    i = torch.searchsorted(x, x_new, right=True).clamp(1, len(x) - 1) - 1
    return i, (x_new - x[i]) / (x[i + 1] - x[i])
