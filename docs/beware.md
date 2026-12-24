# Beware!

When using Aurora, there are a few things to watch out for.

Did you experience an issue that should be listed here, but currently is not?
Please let us know by [opening an issue](https://github.com/microsoft/aurora/issues/new)!

## Sensitivity to Data

Our hope is that Aurora generally produces sensible predictions.
However, there is no guarantee that it will.

If you require optimal performance,
then the data that you use needs to be exactly right.
This means that you should provide
exactly the right variables
at exactly the right pressure levels
from exactly the right source.

This also means that the performance of the model will be sensitive to how the
data is regridded.
For optimal performance, you should ensure that the data is regridded
exactly like the data seen during pretraining and fine-tuning.

(t0-vs-analysis)=
## HRES IFS T0 Versus HRES IFS Analysis

HRES IFS T0 is _not_ the same as HRES IFS analysis.
Crucially, the analysis product includes an additional surface assimilation step.

Specific versions of Aurora require specific versions of HRES IFS:
Aurora 0.25° Fine-Tuned requires IFS HRES T0,
and Aurora 0.1° Fine-Tuned requires IFS HRES analysis.

## Running Aurora on Part of the Globe

You can run Aurora on a batch that covers only part of the globe,
e.g. to save memory.
Be aware that the prediction will then differ from the prediction for the full globe,
and not only near the edges of the batch.
One reason is that the Swin backbone groups the latent grid into windows,
and that this grouping depends on the size of the batch.
Unless the batch is chosen carefully,
every window contains different neighbours than in a run on the full globe.
Aurora warns you when this happens and suggests the smallest band of latitudes
that contains your batch and that is grouped into windows like the full globe.

Even if the windows line up,
the windows that touch an edge of the batch are different,
and this difference spreads inwards with every block and every roll-out step.
For the best agreement with a run on the full globe,
let the batch start at one of the poles,
use all longitudes,
and keep the region you care about far from the edges of the batch.
See [issue #87](https://github.com/microsoft/aurora/issues/87) for a discussion.

## Deterministic and Reproducible Output

If you require deterministic and reproducible output,
you should do two things:

1. Set `torch.use_deterministic_algorithms(True)` to make PyTorch operations deterministic.

2. Set `model.eval()` to disable drop-out.

## Loading a Checkpoint Onto an Extended Model

If you changed the model and added or removed parameters, you need to set `strict=False` when
loading a checkpoint `Aurora.load_checkpoint(..., strict=False)`.
Importantly, enabling or disabling LoRA for a model that was trained respectively without or
with LoRA changes the parameters!
