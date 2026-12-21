"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
import os
from datetime import datetime, timedelta
from typing import cast

import numpy as np
import pytest
import torch
import torch.distributed as dist

from tests.conftest import SavedBatch, SavedMetadata

from aurora import Aurora, AuroraAirPollution, AuroraSmallPretrained, Batch, Metadata


@pytest.fixture(scope="session")
def aurora_small() -> Aurora:
    model = AuroraSmallPretrained(use_lora=True)
    model.load_checkpoint(strict=False)  # LoRA parameters not available.
    model = model.double()
    model.eval()
    return model


def test_aurora_small(aurora_small: Aurora, test_input_output: tuple[Batch, SavedBatch]) -> None:
    batch, test_output = test_input_output

    # Run the test with batch size two.
    batch_metadata = dataclasses.replace(batch.metadata, time=batch.metadata.time * 2)
    batch = dataclasses.replace(
        batch,
        surf_vars={k: v.repeat(2, 1, 1, 1) for k, v in batch.surf_vars.items()},
        atmos_vars={k: v.repeat(2, 1, 1, 1, 1) for k, v in batch.atmos_vars.items()},
        metadata=batch_metadata,
    )
    test_output = cast(SavedBatch, dict(test_output))  #  Copy before mutating.
    test_output["surf_vars"] = {k: v.repeat(2, axis=0) for k, v in test_output["surf_vars"].items()}
    test_output["atmos_vars"] = {
        k: v.repeat(2, axis=0) for k, v in test_output["atmos_vars"].items()
    }
    test_metadata = cast(SavedMetadata, dict(test_output["metadata"]))
    test_metadata["time"] = test_metadata["time"] * 2  # Repeat list to double length
    test_output["metadata"] = test_metadata

    with torch.inference_mode():
        pred = aurora_small.forward(batch)

    def assert_approx_equality(v_out: np.ndarray, v_ref: np.ndarray, tol: float) -> None:
        err = np.abs(v_out - v_ref).mean()
        mag = np.abs(v_ref).mean()
        assert err / mag <= tol

    # For some reason, wind speed and specific humidity are more numerically unstable, so we use a
    # higher tolerance of 0.5% there.
    tolerances = {
        "2t": 1e-4,
        "10u": 5e-3,
        "10v": 5e-3,
        "msl": 1e-4,
        "u": 5e-3,
        "v": 5e-3,
        "t": 1e-4,
        "q": 5e-3,
    }

    # Check the outputs.
    for k in pred.surf_vars:
        assert_approx_equality(
            pred.surf_vars[k].numpy(),
            test_output["surf_vars"][k],
            tolerances[k],
        )
    for k in pred.static_vars:
        assert_approx_equality(
            pred.static_vars[k].numpy(),
            batch.static_vars[k].numpy(),
            1e-7,  # Tolerance for double to float conversion in normalisation back and forth
        )
    for k in pred.atmos_vars:
        assert_approx_equality(
            pred.atmos_vars[k].numpy(),
            test_output["atmos_vars"][k],
            tolerances[k],
        )

    np.testing.assert_allclose(pred.metadata.lon, test_output["metadata"]["lon"])
    np.testing.assert_allclose(pred.metadata.lat, test_output["metadata"]["lat"])
    assert pred.metadata.atmos_levels == tuple(test_output["metadata"]["atmos_levels"])
    assert pred.metadata.time == tuple(test_output["metadata"]["time"])


@pytest.mark.skipif(
    os.name == "nt",  # Checks if we're running on Windows.
    reason=(
        "DDP test suddenly started failing with error "
        "`RuntimeError: makeDeviceForHostname(): unsupported gloo device` on Windows."
    ),
)
def test_aurora_small_ddp(
    aurora_small: Aurora, test_input_output: tuple[Batch, SavedBatch]
) -> None:
    batch, test_output = test_input_output

    if not dist.is_initialized():
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        dist.init_process_group("gloo", rank=0, world_size=1)

    aurora_small = torch.nn.parallel.DistributedDataParallel(aurora_small)

    # Just test that it runs.
    with torch.inference_mode():
        aurora_small.forward(batch)


def test_aurora_small_decoder_init() -> None:
    aurora_small = AuroraSmallPretrained(use_lora=True)

    # Check that the decoder heads are properly initialised. The biases should be zero, but the
    # weights shouldn't.
    for layer in [
        *aurora_small.decoder.surf_heads.values(),
        *aurora_small.decoder.atmos_heads.values(),
    ]:
        assert not torch.all(layer.weight == 0)
        assert torch.all(layer.bias == 0)


def test_aurora_small_lat_lon_matrices(
    aurora_small: Aurora, test_input_output: tuple[Batch, SavedBatch]
) -> None:
    batch, test_output = test_input_output

    with torch.inference_mode():
        pred = aurora_small.forward(batch)

        # Modify the batch to have a latitude and longitude matrices.
        n_lat = len(batch.metadata.lat)
        n_lon = len(batch.metadata.lon)
        batch.metadata.lat = batch.metadata.lat[:, None].expand(n_lat, n_lon)
        batch.metadata.lon = batch.metadata.lon[None, :].expand(n_lat, n_lon)

        pred_matrix = aurora_small.forward(batch)

    # Check the outputs.
    for k in pred.surf_vars:
        np.testing.assert_allclose(
            pred.surf_vars[k],
            pred_matrix.surf_vars[k],
            rtol=1e-5,
        )
    for k in pred.static_vars:
        np.testing.assert_allclose(
            pred.static_vars[k],
            pred_matrix.static_vars[k],
            rtol=1e-5,
        )
    for k in pred.atmos_vars:
        np.testing.assert_allclose(
            pred.atmos_vars[k],
            pred_matrix.atmos_vars[k],
            rtol=1e-5,
        )


def test_aurora_small_flags(test_input_output: tuple[Batch, SavedBatch]) -> None:
    batch, test_output = test_input_output

    flag_collections: list[dict] = [
        {},
        {"stabilise_level_agg": True},
        {"timestep": timedelta(hours=12)},
    ]

    preds = []
    for flags in flag_collections:
        model = AuroraSmallPretrained(use_lora=True, **flags)
        model.load_checkpoint(
            "microsoft/aurora",
            "aurora-0.25-small-pretrained.ckpt",
            strict=False,  # LoRA parameters not available.
        )
        model = model.double()
        model.eval()
        with torch.inference_mode():
            preds.append(model.forward(batch).normalise(model.surf_stats))

    # Check that all predictions are different.
    for i, pred1 in enumerate(preds):
        for pred2 in preds[i + 1 :]:
            for k in pred1.surf_vars:
                assert not np.allclose(
                    pred1.surf_vars[k],
                    pred2.surf_vars[k],
                    rtol=5e-2,
                )
            for k in pred1.static_vars:
                np.testing.assert_allclose(
                    pred1.static_vars[k],
                    pred2.static_vars[k],
                    rtol=1e-5,
                )
            for k in pred1.atmos_vars:
                assert not np.allclose(
                    pred1.atmos_vars[k],
                    pred2.atmos_vars[k],
                    rtol=5e-2,
                )


def test_aurora_air_pollution_batch_size() -> None:
    """Test that `AuroraAirPollution` predicts differences for a batch size above one."""
    # Construct a small model.
    model = AuroraAirPollution(
        encoder_depths=(2, 2),
        encoder_num_heads=(4, 8),
        decoder_depths=(2, 2),
        decoder_num_heads=(8, 4),
        embed_dim=64,
        num_heads=4,
        use_lora=False,
    )

    # Construct a batch with batch size two.
    batch = Batch(
        surf_vars={k: torch.randn(2, 2, 12, 24) for k in model.surf_vars},
        static_vars={k: torch.randn(12, 24) for k in model.static_vars},
        atmos_vars={k: torch.randn(2, 2, 4, 12, 24) for k in model.atmos_vars},
        metadata=Metadata(
            lat=torch.linspace(90, -90, 12),
            lon=torch.linspace(0, 360, 24 + 1)[:-1],
            time=(datetime(2020, 6, 1, 12, 0),) * 2,
            atmos_levels=(100, 250, 500, 850),
        ),
    )

    # Test that the prediction keeps the batch size.
    with torch.inference_mode():
        pred = model.forward(batch)
    assert pred.surf_vars["pm1"].shape == (2, 1, 12, 24)
    assert pred.atmos_vars["co"].shape == (2, 1, 4, 12, 24)
