# MiniTwinLab tutorial

Two tiny scripts that explain the whole MiniTwinLab pipeline on one page each.
They use a small synthetic cohort, so you can read the entire flow end to end
without wading through the full project first. Start with `01`, then read `02`.

Both files carry the same one lesson: **a method that reads the whole trajectory,
and in particular the worst point a patient reached, beats one that only sees a
snapshot or an average.** That is the toy version of why the sequence models in
the full project beat the bag-of-features baseline.

Synthetic data only. Not for clinical use.

## The two files

### `01_pipeline_rules_only.py`

The pipeline with no machine learning at all. It needs nothing installed beyond
the Python standard library (`random` and `math`). Every step is a small,
readable function: generate a cohort, build features, score with two hand-written
rules (a "snapshot" rule and a "trajectory" rule), compare them with accuracy and
a hand-rolled AUROC, and explain one patient by occlusion. This is the place to
understand the logic before any models appear.

```bash
python tutorial/01_pipeline_rules_only.py
```

### `02_pipeline_with_models.py`

The same pipeline, but the trajectory rule is replaced by a real model: a small
PyTorch Transformer with attention pooling, trained on the spot. The snapshot rule
is kept so you can watch the trained model beat it, which is the same lesson as
`01`. The comments explain each neural-network piece (the linear layers, the
Transformer encoder, the attention pool, Adam, the loss) as it appears.

Requirements: `torch` and `numpy` (both already in the project). No internet and
no downloads. It trains on CPU in about half a minute.

```bash
python tutorial/02_pipeline_with_models.py
```

## How the two files map onto the full project

| Tutorial piece | Full project |
|---|---|
| `make_patient` and the cohort loop | `src/minitwin/data/synthetic_generator.py` |
| `visit_estimate` (averaging present readouts) | `src/minitwin/models/encoders.py` plus fusion |
| `snapshot_score` (last and mean only) | the random forest baseline, `models/baseline.py` |
| `trajectory_score` rule, then the `TrajectoryNet` Transformer | `models/temporal_transformer.py` and `models/multimodal_attention.py` |
| `accuracy` and `auroc` by hand | `training/metrics.py` |
| `explain` (blank a modality, re-score) | `explainability/attribution.py` |

The shape of the pipeline is identical in all three. The tutorials trade accuracy
and realism for something you can read in a few minutes.

## A note on the numbers

The exact accuracy and AUROC values will shift a little with your machine and your
library versions, since the cohort is random (seeded) and the model is trained
with floating-point math. What stays put is the ordering: the trajectory method
ends up ahead of the snapshot method on AUROC, for the reason described above.
