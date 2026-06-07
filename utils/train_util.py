import numpy as np
import torch
from pathlib import Path
from utils.sys_util import print_and_save
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class EarlyStopping:
    def __init__(
        self, patience=10, min_delta=0.0, save_path="checkpoint.pt", verbose=True, log_file="early_stopping.log"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.verbose = verbose
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False
        self.log_file = log_file

    def __call__(self, val_loss, model):
        save_path = Path(self.save_path)
        torch.save(model.state_dict(), save_path.with_name("last.pt"))
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), save_path)
            if self.verbose:
                print_and_save(
                    f"[EarlyStopping] Validation loss improved → {val_loss:.6f}. Model saved.",
                    log_file=self.log_file,
                    emoji_prefix="✅"
                )
        else:
            self.counter += 1
            if self.verbose:
                print_and_save(
                    f"[EarlyStopping] No improvement for {self.counter} epochs (best {self.best_loss:.6f}).",
                    log_file=self.log_file,
                    emoji_prefix="⚠️"
                )
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print_and_save(
                        f"[EarlyStopping] Stopping training (patience={self.patience}).",
                        log_file=self.log_file,
                        emoji_prefix="🛑"
                    )


def _ensure_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    return np.array(x)


def evaluate_metrics(y_true, y_pred):
    y_true = _ensure_numpy(y_true).flatten()
    y_pred = _ensure_numpy(y_pred).flatten()
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    return {"MSE": mse, "RMSE": rmse.item(), "MAE": mae, "R2": r2, "MAPE": mape.item()}
