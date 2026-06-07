import os
import platform
import psutil
import torch
import time
import random
import numpy as np
from datetime import datetime


class Timer:
    def __init__(self):
        self.reset()
    def reset(self):
        self.start = time.perf_counter()
    def elapsed(self):
        return time.perf_counter() - self.start


def log_system_info(log_file):
    with open(log_file, "a") as f:
        f.write("\n===== System Environment Info =====\n")
        f.write(
            f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
        )
        f.write(f"Python: {platform.python_version()}\n")
        f.write(f"PyTorch: {torch.__version__}\n")
        f.write(f"CUDA Available: {torch.cuda.is_available()}\n")
        if torch.cuda.is_available():
            f.write(f"CUDA Version: {torch.version.cuda}\n")
            f.write(f"cuDNN Version: {torch.backends.cudnn.version()}\n")
            f.write(f"GPU Count: {torch.cuda.device_count()}\n")
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                mem_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                f.write(f"  GPU{i}: {gpu_name} ({mem_total:.1f} GB)\n")
        else:
            f.write("GPU: Not Available\n")

        f.write(f"CPU: {platform.processor()}\n")
        f.write(
            f"CPU Cores (Logical/Physical): {psutil.cpu_count(logical=True)}/{psutil.cpu_count(logical=False)}\n"
        )
        f.write(f"RAM: {psutil.virtual_memory().total / 1024**3:.2f} GB\n")

        f.write("\n Library Versions:\n")
        import numpy as np

        f.write(f"  NumPy: {np.__version__}\n")
        import pandas as pd

        f.write(f"  Pandas: {pd.__version__}\n")
        import lightgbm as lgb

        f.write(f"  LightGBM: {lgb.__version__}\n")
        import sklearn

        f.write(f"  Scikit-Learn: {sklearn.__version__}\n")

        f.write("=====================================\n\n")


def create_save_dir(base_dir="runs"):
    os.makedirs(base_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def set_seed(seed: int = 20):
    random.seed(seed)
    
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    os.environ['PYTHONHASHSEED'] = str(seed)


def print_and_save(message: str, log_file: str | None, mode: str = 'a', emoji_prefix: str = ""):
    console_output = f"{emoji_prefix} {message}" if emoji_prefix else message

    print(console_output)

        dir_name = os.path.dirname(log_file)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name)
        
        with open(log_file, mode=mode, encoding='utf-8') as f:
            f.write(message + "\n")