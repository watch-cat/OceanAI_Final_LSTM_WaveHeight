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
  --output-dir data/outputs_modular/my_run \
  --device cpu
```

The default configuration intentionally uses the existing test set as the
selection split to reproduce the legacy behavior. A chronological validation
split should replace this in the next refactoring stage.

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
