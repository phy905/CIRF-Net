import os
import time
import numpy as np
import yaml
import joblib
import json
from pathlib import Path
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from datetime import datetime

from models.registry import get_model
from utils.sys_util import create_save_dir, log_system_info, print_and_save, set_seed
from utils.dataset_util import load_data, EnvDataset
from utils.sys_util import Timer
from utils.train_util import EarlyStopping, evaluate_metrics


def prepare_env(data_cfg, model_cfg):
    return {
        "csv_path": data_cfg["csv_path"],
        "use_lgbm": data_cfg["use_lgbm"],
        "top_k_features": data_cfg["top_k_features"],
        "target_col": data_cfg["target_col"],
        "cycle": data_cfg["cycle"],
        "seq_len": int(model_cfg["seq_len"]),
        "pred_steps": int(model_cfg["pred_steps"]),
    }, data_cfg["target_col"]


def prepare_m4(data_cfg, model_cfg):
    group = data_cfg.get("m4_group", "Hourly")
    params = {
        "group": group,
        "seq_len": int(model_cfg["seq_len"]),
        "pred_steps": int(model_cfg["pred_steps"]),
        "data_dir": data_cfg.get("m4_data_dir", "data"),
        "selected_series": data_cfg.get("m4_selected_series", None),
        "max_series": data_cfg.get("m4_max_series", None),
    }
    return params, f"M4_{group}"


def prepare_generic_csv(data_cfg, model_cfg):
    return {
        "csv_path": data_cfg["csv_path"],
        "target_col": data_cfg["target_col"],
        "cycle": data_cfg["cycle"],
        "seq_len": int(model_cfg["seq_len"]),
        "pred_steps": int(model_cfg["pred_steps"]),
    }, data_cfg["target_col"]


STRATEGY_MAP = {
    "env": prepare_env,
    "weather": prepare_generic_csv,
}


def experiment_process(cfg):
    timer = Timer()
    
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    env_cfg = cfg["env"]

    data_source = data_cfg.get("source", "env").lower()
    seq_len = int(model_cfg["seq_len"])
    pred_steps = int(model_cfg["pred_steps"])
    batch_size = train_cfg["batch_size"]
    num_epochs = train_cfg["num_epochs"]
    lr = float(train_cfg["lr"])
    enable_early_stop = float(train_cfg["early_stop"])
    device = torch.device(env_cfg["device"] if torch.cuda.is_available() else "cpu")
    seed = env_cfg["seed"]
    set_seed(seed)

    strategy_func = STRATEGY_MAP.get(data_source)
    if not strategy_func:
        raise ValueError(f"Unknown data source: {data_source}")
    data_params, target_col = strategy_func(data_cfg, model_cfg)

    model_type = model_cfg["type"]
    save_dir = create_save_dir(
        base_dir=os.path.join(
            "runs",
            model_type,
            f"{data_source}_{target_col.replace(' ', '_')}_l{str(seq_len)}_p{str(pred_steps)}_e{str(num_epochs)}",
        )
    )
    with open(os.path.join(save_dir, "config.json"), 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False)
    log_file = os.path.join(save_dir, "training_log.txt")


    data_params["log_file"] = log_file
    _log_setup_info(
        log_file,
        data_source,
        data_params,
        seq_len,
        pred_steps,
        batch_size,
        lr,
        num_epochs,
        seed,
    )

    start_time = time.time()

    print_and_save("Loading dataset...", log_file, emoji_prefix="📥")
    (
        X_seq,
        y_seq,
        x_mark,
        y_mark,
        feature_cols,
        target_col,
        _,
        _,
        y_raw,
        y_raw_sliding,
        cycle_index,
    ) = load_data(data_source=data_source, **data_params)
    print_and_save(
        f"Loaded {len(X_seq)} samples, feature dim = {len(feature_cols)}, pred_steps = {pred_steps}",
        log_file,
        emoji_prefix="  ",
    )
    print_and_save(
        f"Target column: {target_col}",
        log_file,
        emoji_prefix="  ",
    )

    dataset = EnvDataset(
        X_seq, y_seq, x_mark, y_mark, y_raw_sliding, cycle_index
    )

    train_ds, val_ds, test_ds = _split_dataset(dataset, train_cfg["split_ratio"], log_file)
    train_idx, val_idx, test_idx = train_ds.indices, val_ds.indices, test_ds.indices

    raw_dataset = train_ds.dataset 

    print_and_save("Normalizing datasets separately to avoid leakage...", log_file, emoji_prefix="⚖️")

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    _process_and_update(raw_dataset, train_idx, scaler_X, scaler_y, is_fit=True, save_dir=save_dir, log_file=log_file)
    print_and_save("Train set normalized (Fit).", log_file)
    print_and_save(f"Scaler Mean: {scaler_y.mean_}", log_file)
    print_and_save(f"Scaler Scale: {scaler_y.scale_}", log_file)

    _process_and_update(raw_dataset, val_idx, scaler_X, scaler_y, is_fit=False, save_dir=save_dir, log_file=log_file)
    print_and_save("Val set normalized (Transform).", log_file)

    _process_and_update(raw_dataset, test_idx, scaler_X, scaler_y, is_fit=False, save_dir=save_dir, log_file=log_file)
    print_and_save("Test set normalized (Transform).", log_file)

    train_loader = DataLoader(train_ds, batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False)

    model = _build_model(model_type, feature_cols, model_cfg, device, log_file)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr)
    early_stopping = EarlyStopping(
        patience=int(train_cfg["patience"]),
        min_delta=float(train_cfg["min_delta"]),
        save_path=os.path.join(save_dir, "best.pt"),
        log_file=log_file
    )

    print_and_save("Starting training...", log_file, emoji_prefix="🚀")
    train_losses, val_losses, train_times = [], [], []
    warm_up_records = 10
    train_times = []
    
    for epoch in range(num_epochs):
        model.train()
        if epoch >= warm_up_records:
            timer.reset()
        epoch_train_loss = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            model_type,
            int(model_cfg["pred_steps"]),
            int(model_cfg["seq_len"]),
        )
        if epoch >= warm_up_records:
            epoch_time = timer.elapsed()
            train_times.append(epoch_time)
        train_losses.append(epoch_train_loss)

        model.eval()
        val_loss, y_true_val, y_pred_val, y_raw_val = _evaluate_epoch(
            model,
            val_loader,
            criterion,
            device,
            model_type,
            model_cfg["pred_steps"],
            model_cfg["seq_len"],
            scaler_y=None
        )
        val_losses.append(val_loss)

        y_true_cat = np.concatenate(y_true_val, axis=0)
        y_pred_cat = np.concatenate(y_pred_val, axis=0)
        y_raw_cat = np.concatenate(y_raw_val, axis=0)
        metrics = evaluate_metrics(y_true_cat, y_pred_cat)
        _log_epoch_info(
            log_file,
            epoch,
            num_epochs,
            epoch_train_loss,
            val_loss,
            metrics,
            train_times,
            warm_up_records,
        )

        early_stopping(val_loss, model)
        if enable_early_stop and early_stopping.early_stop:
                print_and_save("Early stopping triggered.", log_file, emoji_prefix="🛑")
                break

    print_and_save(" ", log_file)
    print_and_save("Evaluating on test set...", log_file, emoji_prefix="🧪")
    model.load_state_dict(torch.load(early_stopping.save_path, map_location=device))
    test_metrics, inference_time, y_true_test, y_pred_test, y_raw_test = _run_test(
        model,
        test_loader,
        criterion,
        device,
        model_type,
        model_cfg["pred_steps"],
        model_cfg["seq_len"],
        log_file,
        scaler_y=None
    )

    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, remainder = divmod(remainder, 60)
    seconds = remainder
    formatted_time = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"

    print_and_save(
        f"Total Experiment Time: {formatted_time} \n Final Test Metrics: {test_metrics}",
        log_file,
        emoji_prefix="\n"
    )


def _process_and_update(raw_dataset, subset_indices, scaler_x, scaler_y, is_fit=False, save_dir="", log_file=None):
    X_sub = raw_dataset.X[subset_indices].numpy()
    y_sub = raw_dataset.y[subset_indices].numpy()
    
    n_samples, n_features, n_seq_len = X_sub.shape
    X_flat = X_sub.transpose(0, 2, 1).reshape(-1, n_features)
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    if is_fit:
        scale_x_path = Path(save_dir).joinpath("scaler_x.pkl")
        X_scaled_flat = scaler_x.fit_transform(X_flat)
        joblib.dump(scaler_x, scale_x_path) 
        print_and_save(f"Scaler X saved successfully: {scale_x_path}.", log_file=log_file, emoji_prefix="💾")
    else:
        X_scaled_flat = scaler_x.transform(X_flat)
    
    X_scaled = X_scaled_flat.reshape(n_samples, n_seq_len, n_features).transpose(0, 2, 1)
    
    y_flat = y_sub.reshape(-1, 1)
    if is_fit:
        scale_y_path = Path(save_dir).joinpath("scaler_y.pkl")
        y_scaled_flat = scaler_y.fit_transform(y_flat)
        joblib.dump(scaler_y, scale_y_path)
        print_and_save(f"Scaler Y saved successfully: {scale_y_path}.", log_file=log_file, emoji_prefix="💾")
    else:
        y_scaled_flat = scaler_y.transform(y_flat)
    y_scaled = y_scaled_flat.reshape(y_sub.shape)
    
    raw_dataset.X[subset_indices] = torch.from_numpy(X_scaled).float()
    raw_dataset.y[subset_indices] = torch.from_numpy(y_scaled).float()


def _log_setup_info(
    log_file, data_source, data_params, seq_len, pred_steps, batch_size, lr, num_epochs, seed
):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print_and_save(f"Training run: {now}", log_file, emoji_prefix="📋")
    print_and_save(f"Data source: {data_source}", log_file, emoji_prefix="📁")
    if data_source in ["env", "weather"]:
        print_and_save(f"CSV: {data_params['csv_path']}", log_file, emoji_prefix="📄")
    print_and_save(
        f"Seq_len={seq_len}, Pred_steps={pred_steps}, Batch_size={batch_size}, lr={lr}, Epochs={num_epochs}, Seed={seed}", 
        log_file,
        emoji_prefix="⚙️ "
    )
        
    log_system_info(log_file)
    print(f"📁 Save directory: {os.path.dirname(log_file)}")


def _split_dataset(dataset, split_ratio, log_file = None):
    num_examples = len(dataset)
    train_size = int(num_examples * split_ratio[0])
    val_size = int(num_examples * split_ratio[1])
    test_size = num_examples - train_size - val_size
    print_and_save(
            f"Dataset split: train={train_size}, val={val_size}, test={test_size} | {split_ratio}",
            log_file,
            emoji_prefix = "  " if log_file else "",
        )
    
    train_ds = torch.utils.data.Subset(dataset, range(0, train_size))
    val_ds = torch.utils.data.Subset(dataset, range(train_size, train_size + val_size))
    test_ds = torch.utils.data.Subset(dataset, range(train_size + val_size, train_size + val_size + test_size))
    return train_ds, val_ds, test_ds


def _build_model(model_type, feature_cols, model_cfg, device, log_file):
    model_class = get_model(model_type)
    model = model_class(
        enc_in=len(feature_cols),
        input_size=int(model_cfg["seq_len"]),
        pred_steps=int(model_cfg["pred_steps"]),
    ).to(device)
    print_and_save(
        f"Model: {model_type}, Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M",
        log_file=log_file,
        emoji_prefix="🧩",
    )
    print_and_save(
        f"{model}",
        log_file=log_file,
    )
    return model


def _forward_step(model, batch, device, model_type, pred_steps, seq_len):
    X_batch, y_batch, x_mark, y_mark, y_raw, cycle_index = batch
    X_batch = X_batch.to(device)
    y_batch = y_batch.to(device)
    
    pred_steps_int = int(pred_steps)

    label_len = seq_len // 2
    history_part = X_batch[:, :, -label_len:] # [B, C, label_len]

    future_part = torch.zeros(
        [X_batch.shape[0], X_batch.shape[1], pred_steps_int], device=device
    )
    dec_inp_raw = torch.cat([history_part, future_part], dim=2)

    if model_type in [
        "Transformer",
        "iTransformer",
        "TimesNet",
        "TimeMixer", 
    ]:
        x_mark = x_mark.to(device)
        y_mark = y_mark.to(device)
        output = model(X_batch, x_mark, y_mark)
    elif model_type in [
        "LstmMambaLightAttnRcf"
    ]:
        output = model(X_batch, cycle_index)
    else:
        output = model(X_batch)

    return output, y_batch, y_raw


def _train_epoch(
    model, dataloader, criterion, optimizer, device, model_type, pred_steps, seq_len
):
    total_loss = 0
    for batch in dataloader:
        optimizer.zero_grad()
        y_pred, y_true, y_raw = _forward_step(
            model, batch, device, model_type, pred_steps, seq_len
        )
        loss = criterion(y_pred, y_true)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def _log_epoch_info(
    log_file,
    epoch,
    num_epochs,
    train_loss,
    val_loss,
    metrics,
    train_times,
    warm_up_records,
):
    print_and_save(" ", log_file=log_file)
    log_msg = f"Epoch {epoch+1}/{num_epochs}"
    print_and_save(log_msg, log_file=log_file, emoji_prefix="> ")
    log_msg = f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"

    metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    log_msg += f" | {metric_str}"
    print_and_save(log_msg, log_file=log_file, emoji_prefix="  ")

    if epoch >= warm_up_records and train_times:
        avg_time = sum(train_times) / len(train_times)
        log_msg = f"Avg Time: {avg_time:.2f}s/epoch"
        print_and_save(log_msg, log_file=log_file, emoji_prefix="  ")
    else:
        log_msg = f"Timing warm-up... ({warm_up_records - epoch - 1} epochs left)"
        print_and_save(log_msg, log_file=log_file, emoji_prefix="  ")


def _evaluate_epoch(
    model, dataloader, criterion, device, model_type, pred_steps, seq_len, scaler_y=None
):
    total_loss = 0
    y_true_all, y_pred_all, y_raw_all = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            y_pred, y_true, y_raw = _forward_step(
                model, batch, device, model_type, pred_steps, seq_len
            )
            loss = criterion(y_pred, y_true)
            total_loss += loss.item()


            y_pred_np = y_pred.cpu().detach().numpy()
            y_true_np = y_true.cpu().numpy()

            if scaler_y is not None:
                try:
                    y_pred_inv = scaler_y.inverse_transform(y_pred_np)
                    y_true_inv = scaler_y.inverse_transform(y_true_np)
                except ValueError:
                    y_pred_inv = scaler_y.inverse_transform(y_pred_np.reshape(-1, 1)).reshape(y_pred_np.shape)
                    y_true_inv = scaler_y.inverse_transform(y_true_np.reshape(-1, 1)).reshape(y_true_np.shape)
            else:
                y_pred_inv = y_pred_np
                y_true_inv = y_true_np

            y_true_all.append(y_true_inv)
            y_pred_all.append(y_pred_inv)
            y_raw_all.append(y_raw.cpu().numpy())

    return total_loss / len(dataloader), y_true_all, y_pred_all, y_raw_all


def _run_test(model, test_loader, criterion, device, model_type, pred_steps, seq_len, log_file=None, scaler_y=None):
    start_time = time.time()
    test_loss, y_true_test, y_pred_test, y_raw_test = _evaluate_epoch(
        model, test_loader, criterion, device, model_type, pred_steps, seq_len, scaler_y=scaler_y
    )
    inference_time = (time.time() - start_time) / len(test_loader)

    y_true_cat = np.concatenate(y_true_test, axis=0)
    y_pred_cat = np.concatenate(y_pred_test, axis=0)
    y_raw_cat = np.concatenate(y_raw_test, axis=0)
    metrics = evaluate_metrics(y_true_cat, y_pred_cat)
    print_and_save(
        f"Test Results: {metrics}",
        log_file=log_file,
        emoji_prefix="✅" if log_file else "",
    )
    print_and_save(
        f"Inference Time: {inference_time*1000:.2f}ms/batch",
        log_file=log_file,
        emoji_prefix="  " if log_file else "",
    )
    return metrics, inference_time, y_true_test, y_pred_test, y_raw_test

def main(config_path="config.yaml", models=None, pred_steps=None):
    if not os.path.isfile(config_path):
        print(f"Error: Configuration file '{config_path}' does not exist.")
        return

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Configuration file '{config_path}' not found.")
        return
    except PermissionError:
        print(f"Error: No permission to read configuration file '{config_path}'.")
        return
    except yaml.YAMLError as e:
        print(f"Error: Configuration file '{config_path}' has incorrect format. YAML parsing failed: {e}")
        return
    except Exception as e:
        print(f"Error: An unknown error occurred while reading the configuration file: {e}")
        return

    if cfg is None:
        print(f"Warning: Configuration file '{config_path}' is empty or contains only comments.")
        return

    try:
        if models is not None:
            for i, model in enumerate(models):
                cfg["model"]["type"] = model

                if pred_steps is not None:
                    for j, ps in enumerate(pred_steps):
                        cfg["model"]["pred_steps"] = ps
                        print("*" * 15)
                        print(
                            f"Current progress {(i)*len(pred_steps)+j+1}/{len(models)*len(pred_steps)}: Model {model} - Prediction Steps {ps}"
                        )
                        experiment_process(cfg)
                else:
                    print(f"Current progress {i+1}/{len(models)}: Model {model}")
                    experiment_process(cfg)
        else:
            experiment_process(cfg)
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"Error occurred during training! Error details: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run experiment with config file.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--models", type=str, default=None, help="Model list separated by comma"
    )
    parser.add_argument(
        "--pred_steps",
        type=str,
        default=None,
        help="Prediction steps separated by comma",
    )
    parser.add_argument(
        "--pre_set",
        type=bool,
        default=True,
        help="The parameters have already been set in the code",
    )
    args = parser.parse_args()

    if args.pre_set:
        main(
            args.config,
            None if args.models is None else args.models.split(","),
            None if args.pred_steps is None else args.pred_steps.split(","),
        )
    else:
        models = [
            "LSTM",
            "TimesNet",
            "TimeMixer",
            "Transformer",
            "LstmMambaLightRcfFft",
            "GRU",
            "DLinear",
            "RLinear",
            "Mamba",
            "Amplifier",
            "iTransformer",
        ]
        pred_steps = [12, 24]
        main(args.config, models=models, pred_steps=pred_steps)
