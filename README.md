# CIRF-Net

## Environment Setup

Python 3.10+ is recommended.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

> If GPU training is required, please install the appropriate PyTorch version according to your CUDA version.

## Quick Start

### 1. Train Models

Run training with the default configuration:

```bash
python main.py
```

The system will load parameters from:

```text
config.yaml
```

by default.

### Specify a Configuration File

```bash
python main.py --config config_m4.yaml
```

### Specify Multiple Models

```bash
python main.py --models LSTM,Transformer,Autoformer
```

### Specify Multiple Forecast Horizons

```bash
python main.py --pred_steps 6,12,24
```

### Complete Example

```bash
python main.py --config config_m4.yaml --models LSTM,Transformer --pred_steps 6,12,24
```

## Data Preparation

The framework reads time-series data from CSV files by default:

```text
dataset/
└── example.csv
```

## Configuration Parameters

### Data-Related Parameters

| Parameter     | Description                  |
| ------------- | ---------------------------- |
| `csv_path`    | Path to the dataset file     |
| `target_col`  | Target column for prediction |
| `date_col`    | Name of the timestamp column |
| `train_ratio` | Training set ratio           |
| `val_ratio`   | Validation set ratio         |
| `test_ratio`  | Test set ratio               |

### Sequence Parameters

| Parameter    | Description                         |
| ------------ | ----------------------------------- |
| `seq_len`    | Input sequence length               |
| `pred_steps` | Forecast horizon (prediction steps) |
| `stride`     | Sliding window stride               |

### Feature Engineering

| Parameter        | Description                                     |
| ---------------- | ----------------------------------------------- |
| `use_lgbm`       | Whether to use LightGBM-based feature selection |
| `top_k_features` | Number of selected important features           |
| `normalize`      | Whether to normalize the data                   |
| `scaler_type`    | Type of data scaler                             |

### Training Parameters

| Parameter       | Description                       |
| --------------- | --------------------------------- |
| `batch_size`    | Batch size                        |
| `num_epochs`    | Maximum number of training epochs |
| `learning_rate` | Learning rate                     |
| `weight_decay`  | Weight decay coefficient          |
| `early_stop`    | Whether to enable early stopping  |
| `patience`      | Early stopping patience           |

### Model Parameters

| Parameter     | Description              |
| ------------- | ------------------------ |
| `model_type`  | Model name               |
| `hidden_size` | Hidden layer dimension   |
| `num_layers`  | Number of network layers |
| `dropout`     | Dropout rate             |

### Output Parameters

| Parameter        | Description                             |
| ---------------- | --------------------------------------- |
| `save_dir`       | Directory for saving models and results |
| `save_best_only` | Save only the best-performing model     |
| `log_interval`   | Logging frequency                       |
|                  |                                         |
