# Single-model CARCA late score fusion

This variant trains one CARCA model from scratch with separate ID, image, and
text item encoders and shared CARCA sequence/scoring layers. It supports three
fusion modes:

- `simple`: train with the equal-weight average of modality scores; at final
  evaluation, select score normalization and fixed global weights on
  validation data, matching the simple-fusion strategy in
  `late_fusion/evaluate_beauty_late_fusion.py`.
- `gated`: train a candidate-wise three-way softmax score gate end-to-end and
  evaluate that learned gate directly.
- `gated2`: train a candidate-wise sigmoid gate between the ID score and the
  average of the image and text scores, then evaluate that learned gate
  directly.

Each mode gets its own run directory by default:
`runs/simple_late_fusion/beauty1`, `runs/gated_late_fusion/beauty1`, and
`runs/gated2_late_fusion/beauty1`.

The interaction split comes from `beauty1_id`; image and text item features
are loaded from `beauty1_image` and `beauty1_text`, respectively. Their item
indices are aligned to the shared ID dataset by item ID. Existing repository
code is imported but not modified.

## Cluster run

Use the locked config from the existing fusion run to inherit its model and
training settings, and submit this command through the cluster's normal job
launcher:

```bash
python late_fusion/carca_single_model/run.py \
  --template-config runs/beauty1_fusion/proxyrca/config-lock.json \
  --fusion simple
```

For the gated model, submit the same command with `--fusion gated`:

```bash
python late_fusion/carca_single_model/run.py \
  --template-config runs/beauty1_fusion/proxyrca/config-lock.json \
  --fusion gated
```

For the ID-versus-content gate, use `--fusion gated2`:

```bash
python late_fusion/carca_single_model/run.py \
  --template-config runs/beauty1_fusion/proxyrca/config-lock.json \
  --fusion gated2
```

The runner deliberately uses `beauty1_id` for training, validation, and test
data. This is the shared interaction split used by the existing late-fusion
evaluator. Validation candidate sampling and test candidate generation come
from the existing `EvalDataset`, using the settings in the template config.
The new run writes its checkpoint, logs, metrics, and locked config under the
requested run directory.

Test metrics are saved in each run directory's `data/results_mean.json`.
Simple fusion also writes its selected normalization, fixed weights, and
validation metrics to `data/fusion_selection.json`.
