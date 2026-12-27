"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import numpy as np
import pytest

from aurora.tracker import extrapolate


@pytest.mark.parametrize(
    "lons, next_lon",
    [
        ([304.0, 302.0, 300.0], 298.0),  # Does not wrap around
        ([356.0, 358.0, 0.0], 2.0),  # Crosses the prime meridian eastward
        ([2.0, 0.0, 358.0], 356.0),  # Crosses the prime meridian westward
        ([-60.0, 298.0, 296.0], 294.0),  # Initial longitude in the range [-180, 180)
    ],
)
def test_extrapolate_longitudes(lons: list[float], next_lon: float) -> None:
    lat, lon = extrapolate([-15.0, -16.0, -17.0], lons)
    np.testing.assert_allclose((lat, lon % 360), (-18.0, next_lon))
