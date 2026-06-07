# Architecture and design notes

This is a short tour of how the pieces fit together and why I made a few of the
less obvious choices. The README has the motivation and the results. This file is
for someone reading the code.

## Data flow

```
generate_cohort(cfg, seed)
   -> list[patient dict], meta
split_patients(...)            train / val / test, by patient
fit_scaler(train_patients)     mean and std for continuous modalities, train only
MiniTwinDataset(patients, meta)
   -> precomputes one tensor bundle per patient
collate_patients(batch)
   -> pads to (B, T_max, ...) and builds visit_mask, times, presence masks
```

Everything downstream consumes the batch dict produced by `collate_patients`.

## The batch dictionary

A collated batch has, for a batch size B and a padded length T:

- `labs`, `pathology`, `imaging`: float tensors `(B, T, dim)`, already standardized.
- `genomics`: long tensor `(B, T, n_fields)` of category indices.
- `text`: float tensor `(B, T, vocab)` of bag-of-words counts.
- `{modality}_present`: float masks `(B, T)`, 1 if that modality was recorded at
  that visit.
- `visit_mask`: float `(B, T)`, 1 for a real visit and 0 for padding.
- `times`: float `(B, T)`, visit time in years since the first visit.
- `label`: float `(B,)`.
- `patient_id`, `length`: bookkeeping.

A key invariant: every real visit has at least one modality present (the generator
guarantees labs are always there), so no visit is fully empty. This is what keeps
the attention from ever seeing an all-masked row.

## Token layout in the cross-attention model

The multimodal model turns a patient into a dense token tensor of shape
`(B, 1 + T*M, d)` where M is the number of modalities. The CLS token sits at slot
0, and modality `m` at visit `t` sits at slot `1 + t*M + m`. The padding mask marks
a slot as ignored when that modality was absent at that visit (or the visit is
padding). The CLS slot is never masked.

Each token is the sum of three things: the modality encoder output, a
modality-type embedding (so the model knows a labs token from an imaging token),
and a Time2Vec embedding of the visit time (so it knows when). Keeping these
additive and per-token is what lets the model reason about "this modality at this
time" rather than a pre-mixed vector.

I used a hand-written attention block rather than `nn.TransformerEncoder` for one
reason: I wanted the attention weights out, so the explanation code can read how
much CLS attended to each token. The block is otherwise a standard pre-norm
transformer layer.

## Time encoding

`Time2Vec` maps a scalar time to a vector with one linear component and several
periodic components. It is a light way to give the model a sense of both absolute
time and rhythm without committing to fixed sinusoidal positions, which do not fit
irregular visit times well.

## Missingness

Two kinds of missingness coexist. Whole modalities can be absent at a visit, which
is handled by the presence masks and, in the cross-attention model, by simply not
attending to absent tokens. On top of that, the robustness suite can inject extra
missingness or drop a modality entirely at evaluation time to see how the model
copes. The generator's own missingness is informative (imaging appears more when
severity is high), so the models can in principle learn to use presence itself as
a feature, and the temporal model is given explicit presence flags to make that
easy.

## Uncertainty

`predict_with_uncertainty` runs the model several times with dropout left on
(Monte Carlo dropout). `enable_dropout` flips only the dropout layers back to train
mode while everything else stays in eval. The spread across samples is reported as
a standard deviation, and the entropy of the mean probability is reported as a
second, complementary number. Neither is a calibrated probability, they are
relative signals.

## Explanations

There are three attribution paths, and they are not equally trustworthy:

- Classical feature importance for the baseline.
- Attention from CLS for the cross-attention model. Cheap, but attention is only
  ever a hint about importance.
- Occlusion for both deep models: blank a modality or a visit, measure how much the
  prediction moves. This is model agnostic and answers the question a clinician
  would actually ask, so it is what the patient narrative is built on.

## Configuration

`config.py` is a small set of dataclasses (`DataConfig`, `ModelConfig`,
`TrainConfig`, wrapped in `ExperimentConfig`) plus a YAML loader that tolerates
unknown keys. The output directory structure (data, checkpoints, logs, metrics,
figures) is derived from one `output_dir`. The generator's behavior, including the
label weighting and the modality noise levels, lives entirely in `DataConfig`, so
the synthetic benchmark is fully specified by the config.
