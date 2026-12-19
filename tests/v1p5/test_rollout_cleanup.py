"""Regression checks for state left behind by interrupted forecast generators."""

import pytest
import torch

from ._helpers import _OUTPUT_ONLY_SURF, _SURF_VARS, _make_batch, _make_small_v1p5
from .test_ensemble import _unzero_adaptive_layer_norms
from aurora import rollout, rollout_ensemble


@pytest.mark.parametrize("ending", ["close", "throw", "bad_generator", "exhaust"])
@pytest.mark.parametrize("ensemble", [False, True])
def test_rollout_cleanup_restores_independent_forward(ending, ensemble):
    torch.manual_seed(17)
    model = _make_small_v1p5(stochastic=True)
    # Match upstream ensemble tests: zero-initialised conditioning hides noise effects.
    _unzero_adaptive_layer_norms(model)
    model.eval()
    batch = _make_batch(surf_vars=tuple(v for v in _SURF_VARS if v not in _OUTPUT_ONLY_SURF))
    before = {k: v.clone() for k, v in model.state_dict().items()}

    with torch.inference_mode():
        reference = model.forward(
            batch, lead_times=torch.tensor([6.0]), generator=torch.Generator().manual_seed(123)
        )
        kwargs = dict(
            steps=1,
            fine_lead_times=[3.0, 6.0],
            generator=() if ending == "bad_generator" else torch.Generator().manual_seed(456),
        )
        predictions = (
            rollout_ensemble(model, batch, num_ensemble_members=2, **kwargs)
            if ensemble
            else rollout(model, batch, **kwargs)
        )
        if ending == "bad_generator":
            with pytest.raises(ValueError, match="generator"):
                next(predictions)
        elif ending == "exhaust":
            assert len(list(predictions)) == 2
        else:
            next(predictions)
            assert model.backbone._noise_cache_size == 2
            if ending == "close":
                predictions.close()
            else:
                with pytest.raises(RuntimeError, match="cancelled"):
                    predictions.throw(RuntimeError("cancelled"))

        assert model.backbone._noise_cache_size == 0
        assert not model.backbone._accumulate_noise
        assert not model.backbone._noise_cache
        actual = model.forward(
            batch, lead_times=torch.tensor([6.0]), generator=torch.Generator().manual_seed(123)
        )

    for values, expected in (
        (actual.surf_vars, reference.surf_vars),
        (actual.atmos_vars, reference.atmos_vars),
    ):
        for k in values:
            torch.testing.assert_close(values[k], expected[k], rtol=0, atol=0)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
