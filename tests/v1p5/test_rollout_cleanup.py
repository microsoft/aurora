"""Copyright (c) Microsoft Corporation. Licensed under the MIT license.

Tests for the state left behind by interrupted roll-outs.
"""

from functools import partial

import pytest
import torch

from ._helpers import _OUTPUT_ONLY_SURF, _SURF_VARS, _make_batch, _make_small_v1p5
from aurora import rollout, rollout_ensemble


@pytest.mark.parametrize("rollout_fn", [rollout, partial(rollout_ensemble, num_ensemble_members=2)])
def test_rollout_cleanup(rollout_fn):
    model = _make_small_v1p5(stochastic=True).eval()
    batch = _make_batch(surf_vars=tuple(v for v in _SURF_VARS if v not in _OUTPUT_ONLY_SURF))

    # Start a roll-out and stop after the first prediction.
    preds = rollout_fn(model, batch, steps=1, fine_lead_times=[3.0, 6.0])
    with torch.inference_mode():
        next(preds)
    assert model.backbone._accumulate_noise

    # Closing the roll-out should disable noise accumulation.
    preds.close()
    assert not model.backbone._accumulate_noise
