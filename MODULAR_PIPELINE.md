# Modular wave-height pipeline

The modular pipeline preserves the original baseline definition:

```text
[u10, v10] from t-seq_len+1 through t -> swh at t
```

This is represented explicitly by `forecast_horizon: 0`.

## Components

- `wave_height/config.py`: the single experiment configuration schema.
- `wave_height/data/`: CSV validation, time cropping, windows, scaling, datasets
  and data loaders.
- `wave_height/models/`: model-only components and the model registry.
- `wave_height/engine/`: generic training, evaluation, prediction and checkpoint
  handling.
- `wave_height/pipeline.py`: orchestration shared by command-line and future
  batch experiments.
- `run_pipeline.py`: the unified train/predict command.

## Train the baseline

```bash
python3 run_pipeline.py train --config configs/lstm_baseline.json
```

Optional overrides:

```bash
python3 run_pipeline.py train \
  --config configs/lstm_baseline.json \
  --output-root data/outputs_modular \
  --run-name my_run \
  --device cpu
```

The default configuration performs a chronological split before creating
windows:

```text
first 85% of the 2024 CSV -> train
last 15% of the 2024 CSV  -> validation
2025-02 CSV               -> test
```

Scalers are fitted on the train split only. Each epoch evaluates train and
validation, the best checkpoint is selected by validation RMSE, and the test
set is evaluated only after model selection.

Set both `data.validation_ratio` to `0` and
`trainer.selection_split` to `"test"` only when reproducing the legacy
test-as-validation behavior.

## Experiment artifacts

By default each execution creates a timestamped directory:

```text
data/outputs_modular/
└── lstm_baseline_current_time_YYYYMMDD_HHMMSS/
    ├── config.json
    ├── manifest.json
    ├── metrics.json
    ├── history.csv
    ├── predictions.json
    ├── predictions.csv
    └── checkpoints/
        ├── best.pt
        └── last.pt
```

Checkpoint format version 2 stores the model and optimizer states, model/data
configuration, scaler states, split time ranges, best validation epoch, final
test metrics and training history. The loader remains compatible with format
version 1 and the original project checkpoints.

## Predict

Both modular and legacy checkpoints are supported:

```bash
python3 run_pipeline.py predict \
  --checkpoint data/outputs_lstm_point/best_model.pt \
  --test-csv data/point_timeseries_25Feb.csv \
  --output-json data/outputs_modular/legacy_predictions.json \
  --device cpu
```

## Run consistency tests

```bash
python3 -m unittest discover -s tests -v
```

The suite compares the modular implementation against the legacy
implementation for:

- current-time sliding-window indices;
- scaler values and normalized arrays;
- real training/test CSV tensors;
- LSTM forward output;
- optimizer/training-loop updates and metrics;
- predictions from the existing legacy checkpoint;
- chronological train/validation/test isolation;
- versioned checkpoint contents and standardized artifact layout;
- an end-to-end modular training and checkpoint smoke test.

## Adding a model

Implement only the shared tensor contract and register the class:

```python
@register_model("my_model")
class MyModel(ForecastModel):
    def forward(self, x):
        # x: [batch, sequence, features]
        # return: [batch, 1]
        ...
```

The DataModule, Trainer, Evaluator, Predictor and checkpoint pipeline can then
be reused without model-specific branches.
