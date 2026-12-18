#!/usr/bin/env python3
"""
CSE303 Algorithm Analysis - Course Project
"Experimental Analysis of Time, Memory, Energy and Performance Complexity
 in Artificial Intelligence Algorithms"  --  Topic 2: Deep Learning (CIFAR-10)

One command runs the whole experiment:
  * 4 models of increasing complexity: MLP, SmallCNN, MediumCNN, ResNet18
  * several training-set sizes (scaling study)
  * several repetitions with fixed seeds (mean +- std)
  * separate measurement of TRAINING and INFERENCE for
        time, peak RAM, peak GPU memory, energy (J) and CO2
  * Accuracy / Precision / Recall / F1 (macro)
  * parameter count and theoretical MACs per image
  * CSV files + publication-ready figures

Usage:
  python run_experiments.py --quick          # 2-3 minute smoke test
  python run_experiments.py                  # full experiment
  python run_experiments.py --plot-only      # redraw figures from saved CSV

Results are appended after every single run, so an interrupted experiment
can simply be restarted and it continues where it stopped.
"""
import argparse
import csv
import gc
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import psutil
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.abspath(__file__))
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10


# =============================================================================
# Models (ordered by increasing complexity)
# =============================================================================
class MLP(nn.Module):
    """Fully connected baseline: 3072 -> 512 -> 256 -> 10."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def conv_bn_relu(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """2 conv layers (16, 32 filters) + linear classifier."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 16), nn.MaxPool2d(2),   # 16x16
            conv_bn_relu(16, 32), nn.MaxPool2d(2),  # 8x8
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, NUM_CLASSES))

    def forward(self, x):
        return self.classifier(self.features(x))


class MediumCNN(nn.Module):
    """6 conv layers (32-32-64-64-128-128) + 2 linear layers (VGG-style)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 32), conv_bn_relu(32, 32), nn.MaxPool2d(2),     # 16x16
            conv_bn_relu(32, 64), conv_bn_relu(64, 64), nn.MaxPool2d(2),    # 8x8
            conv_bn_relu(64, 128), conv_bn_relu(128, 128), nn.MaxPool2d(2),  # 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def resnet18_cifar():
    """Standard ResNet-18 adapted to 32x32 inputs (3x3 stem, no max-pool)."""
    m = torchvision.models.resnet18(weights=None, num_classes=NUM_CLASSES)
    m.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


MODEL_BUILDERS = {
    "MLP": MLP,
    "SmallCNN": SmallCNN,
    "MediumCNN": MediumCNN,
    "ResNet18": resnet18_cifar,
}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model):
    """Theoretical multiply-accumulate operations for ONE 32x32 image (forward pass).
    Conv2d: H_out*W_out*C_out*(C_in/groups)*k_h*k_w ; Linear: in*out."""
    macs = 0

    def conv_hook(m, _i, o):
        nonlocal macs
        macs += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, _i, o):
        nonlocal macs
        macs += o.numel() * m.in_features

    hooks = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    return macs


# =============================================================================
# Device helpers
# =============================================================================
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    """GPU work is asynchronous: wait for it before reading the clock."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def gpu_tensor_mem(device):
    """Bytes currently held by live tensors (allocator cache excluded).
    This is what 'VRAM in use' means for the model."""
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_allocated()
    return 0


def gpu_driver_mem(device):
    """Bytes reserved by the GPU driver / caching allocator (>= tensor memory)."""
    if device.type == "mps":
        return torch.mps.driver_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_reserved()
    return 0


def model_bytes(model):
    return sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))


class GpuPeak:
    """Peak GPU memory of one phase.
    CUDA has an exact peak counter (reset here). MPS has none, so the tensor
    memory is sampled at the moments it is highest: after the forward pass
    (activations alive), after backward (gradients) and after the optimizer
    step (Adam states); during inference after every layer."""

    def __init__(self, device):
        self.device = device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.peak = gpu_tensor_mem(device)
        self.driver_peak = gpu_driver_mem(device)

    def sample(self):
        self.peak = max(self.peak, gpu_tensor_mem(self.device))
        self.driver_peak = max(self.driver_peak, gpu_driver_mem(self.device))

    def result(self):
        self.sample()
        if self.device.type == "cuda":
            self.peak = max(self.peak, torch.cuda.max_memory_allocated())
        return self.peak, self.driver_peak


def free_gpu(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Measurement helpers
# =============================================================================
class PeakRSS:
    """Samples the resident memory (RAM) of this process in a background thread."""

    def __init__(self, interval=0.02):
        self.proc = psutil.Process()
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._t = None

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self.start_rss = self.peak = self.proc.memory_info().rss
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


class PowerMetricsMeter:
    """Real power measurement on Apple Silicon using macOS `powermetrics`.

    Runs `sudo powermetrics` once for the whole experiment and integrates the
    combined CPU+GPU+ANE power over the time window of each phase:
        E = sum(P_i * dt)  ~=  P_avg * T
    Requires a cached sudo ticket (run `sudo -v` right before starting).
    """

    method = "powermetrics"
    RE_CPU = re.compile(r"^CPU Power:\s*([\d.]+)\s*mW")
    RE_GPU = re.compile(r"^GPU Power:\s*([\d.]+)\s*mW")
    RE_ALL = re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")

    def __init__(self, interval_ms=200):
        self.interval_ms = interval_ms
        self.samples = []  # (timestamp_mid, combined_W, cpu_W, gpu_W)
        self.lock = threading.Lock()
        self.proc = None
        self.idle_w = 0.0

    @staticmethod
    def available():
        if sys.platform != "darwin" or not shutil.which("powermetrics"):
            return False
        return subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0

    def start(self):
        self.proc = subprocess.Popen(
            ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power",
             "-i", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()
        deadline = time.time() + 10
        while not self.samples and time.time() < deadline:
            time.sleep(0.1)
        if not self.samples:
            self.stop()
            raise RuntimeError("powermetrics produced no samples")

    def _reader(self):
        cpu = gpu = 0.0
        half = self.interval_ms / 2000.0
        for line in self.proc.stdout:
            line = line.strip()
            if m := self.RE_CPU.match(line):
                cpu = float(m.group(1)) / 1000
            elif m := self.RE_GPU.match(line):
                gpu = float(m.group(1)) / 1000
            elif m := self.RE_ALL.match(line):
                with self.lock:
                    self.samples.append((time.perf_counter() - half, float(m.group(1)) / 1000, cpu, gpu))

    def measure_idle(self, seconds=10):
        t0 = time.perf_counter()
        time.sleep(seconds)
        self.idle_w = self._window(t0, time.perf_counter())[0]
        return self.idle_w

    def _window(self, t0, t1):
        time.sleep(self.interval_ms / 1000 * 1.5)  # let the last sample arrive
        with self.lock:
            s = [x for x in self.samples if t0 <= x[0] <= t1]
            if not s and self.samples:  # phase shorter than one sample
                mid = (t0 + t1) / 2
                s = [min(self.samples, key=lambda x: abs(x[0] - mid))]
        if not s:
            return float("nan"), float("nan"), float("nan")
        arr = np.array(s)
        return arr[:, 1].mean(), arr[:, 2].mean(), arr[:, 3].mean()

    def begin(self):
        return time.perf_counter()

    def end(self, t0, t1=None):
        t1 = t1 or time.perf_counter()
        dur = t1 - t0
        p_all, p_cpu, p_gpu = self._window(t0, t1)
        return {
            "energy_j": p_all * dur,
            "energy_net_j": max(p_all - self.idle_w, 0.0) * dur,
            "avg_power_w": p_all,
            "cpu_energy_j": p_cpu * dur,
            "gpu_energy_j": p_gpu * dur,
        }

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class CodeCarbonMeter:
    """Fallback: CodeCarbon (estimates power when no hardware counter is available)."""

    method = "codecarbon"

    def __init__(self, country="TUR"):
        from codecarbon import OfflineEmissionsTracker  # noqa: F401  (import check)
        self.country = country
        self.idle_w = 0.0

    def start(self):
        pass

    def measure_idle(self, seconds=10):
        return 0.0

    def begin(self):
        from codecarbon import OfflineEmissionsTracker
        tr = OfflineEmissionsTracker(country_iso_code=self.country, save_to_file=False,
                                     log_level="error", measure_power_secs=1)
        tr.start()
        return (tr, time.perf_counter())

    def end(self, token, t1=None):
        tr, t0 = token
        tr.stop()
        dur = (t1 or time.perf_counter()) - t0
        e = tr.final_emissions_data.energy_consumed * 3.6e6  # kWh -> J
        return {"energy_j": e, "energy_net_j": e, "avg_power_w": e / dur if dur else float("nan"),
                "cpu_energy_j": tr.final_emissions_data.cpu_energy * 3.6e6,
                "gpu_energy_j": tr.final_emissions_data.gpu_energy * 3.6e6}

    def stop(self):
        pass


class NoMeter:
    method = "none"
    idle_w = 0.0

    def start(self): pass
    def stop(self): pass
    def measure_idle(self, seconds=10): return 0.0
    def begin(self): return None

    def end(self, *_a, **_k):
        n = float("nan")
        return {"energy_j": n, "energy_net_j": n, "avg_power_w": n, "cpu_energy_j": n, "gpu_energy_j": n}


def make_meter(kind):
    if kind in ("auto", "powermetrics"):
        if PowerMetricsMeter.available():
            m = PowerMetricsMeter()
            try:
                m.start()
                return m
            except RuntimeError as e:
                print(f"[energy] powermetrics failed: {e}")
        elif kind == "powermetrics":
            sys.exit("powermetrics needs sudo: run `sudo -v` first, then start again.")
        else:
            print("[energy] powermetrics not available (no cached sudo). "
                  "For REAL measurements run `sudo -v` before this script.")
    if kind in ("auto", "codecarbon"):
        try:
            return CodeCarbonMeter()
        except ImportError:
            print("[energy] codecarbon not installed.")
    print("[energy] WARNING: energy will NOT be measured.")
    return NoMeter()


# =============================================================================
# Data
# =============================================================================
def load_cifar10(data_dir):
    try:  # python.org builds on macOS ship without root certificates
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    tr = torchvision.datasets.CIFAR10(data_dir, train=True, download=True)
    te = torchvision.datasets.CIFAR10(data_dir, train=False, download=True)
    to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
    return to_t(tr.data), torch.tensor(tr.targets), to_t(te.data), torch.tensor(te.targets)


def stratified_subset(y, fraction, seed=0):
    """Same class balance at every size; smaller subsets are nested in larger ones."""
    y = y.numpy()
    idx = []
    for c in range(NUM_CLASSES):
        ci = np.where(y == c)[0]
        ci = np.random.default_rng(seed + c).permutation(ci)
        idx.append(ci[: int(round(len(ci) * fraction))])
    return torch.from_numpy(np.sort(np.concatenate(idx)))


class Normalizer:
    def __init__(self, device):
        self.mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)

    def __call__(self, xb):
        return (xb.float().div_(255.0) - self.mean) / self.std


# =============================================================================
# Training / inference
# =============================================================================
def train(model, x, y, args, device, norm, seed):
    """Mini-batch Adam training. Returns final epoch loss and (peak tensor, peak driver) GPU memory."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    n = len(x)
    gp = GpuPeak(device)
    final_loss = float("nan")
    for _ep in range(args.epochs):
        perm = torch.randperm(n, generator=g).to(device)
        total = torch.zeros((), device=device)
        for bi, i in enumerate(range(0, n, args.batch_size)):
            b = perm[i:i + args.batch_size]
            xb, yb = norm(x[b]), y[b]
            probe = bi < 3 or bi % 10 == 0
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            if probe:
                gp.sample()  # activations of the whole forward pass are alive here
            loss.backward()
            if probe:
                gp.sample()  # gradients
            opt.step()
            if probe:
                gp.sample()  # optimizer (Adam m, v) states
            total += loss.detach() * len(b)
        final_loss = (total / n).item()
    return final_loss, gp.result()


@torch.no_grad()
def predict(model, x, args, device, norm):
    """One full pass over x; returns the predicted labels (on the device)."""
    model.eval()
    preds = [model(norm(x[i:i + args.eval_batch_size])).argmax(1)
             for i in range(0, len(x), args.eval_batch_size)]
    return torch.cat(preds)


@torch.no_grad()
def inference_peak_memory(model, x, args, device, norm):
    """Peak GPU memory of inference = weights + activations of one batch.
    Measured in a separate, untimed pass with a hook after every layer
    (hooks would slow down the timed passes). Data tensors are excluded."""
    model.eval()
    free_gpu(device)
    base_other = gpu_tensor_mem(device) - model_bytes(model)  # data etc., not the model
    gp = GpuPeak(device)
    hooks = [m.register_forward_hook(lambda *_: gp.sample())
             for m in model.modules() if not list(m.children())]
    try:
        predict(model, x[: args.eval_batch_size * 2], args, device, norm)
        sync(device)
    finally:
        for h in hooks:
            h.remove()
    peak, driver = gp.result()
    return max(peak - base_other, 0), driver


def measure_inference(model, x, args, device, norm, meter):
    """Time / energy / memory of ONE inference pass over x.

    A single pass of a small model lasts only a few milliseconds, shorter than
    the 200 ms power-sampling interval, so its energy cannot be measured
    directly. We therefore repeat full passes until at least
    `args.infer_min_seconds` have elapsed and divide the totals by the number
    of passes:  T_pass = T_total / k ,  E_pass = E_total / k.
    """
    model.eval()
    predict(model, x[: args.eval_batch_size], args, device, norm)  # warm-up, not measured
    sync(device)
    peak_gpu, driver_gpu = inference_peak_memory(model, x, args, device, norm)
    free_gpu(device)
    passes = 0
    with PeakRSS() as ram:
        tok = meter.begin()
        t0 = time.perf_counter()
        while True:
            preds = predict(model, x, args, device, norm)
            sync(device)
            passes += 1
            if time.perf_counter() - t0 >= args.infer_min_seconds:
                break
        t1 = time.perf_counter()
    e = meter.end(tok, t1)
    t_pass = (t1 - t0) / passes
    return {
        "preds": preds.cpu().numpy(), "passes": passes, "time_s": t_pass,
        "latency_ms_per_img": t_pass / len(x) * 1000,
        "energy_j": e["energy_j"] / passes, "energy_net_j": e["energy_net_j"] / passes,
        "cpu_energy_j": e["cpu_energy_j"] / passes, "gpu_energy_j": e["gpu_energy_j"] / passes,
        "avg_power_w": e["avg_power_w"],
        "peak_gpu": peak_gpu, "driver_gpu": driver_gpu, "ram_peak": ram.peak, "ram_delta": ram.peak - ram.start_rss,
    }


# =============================================================================
# Experiment driver
# =============================================================================
FIELDS = [
    "model", "params", "model_size_mb", "macs_per_image", "data_fraction", "n_train", "n_test", "repeat", "seed",
    "epochs", "batch_size", "device", "energy_method",
    "train_time_s", "infer_time_s", "infer_passes", "train_throughput_img_s", "infer_latency_ms_per_img",
    "peak_ram_train_mb", "peak_ram_infer_mb", "ram_delta_train_mb", "ram_delta_infer_mb",
    "peak_gpu_mem_train_mb", "peak_gpu_mem_infer_mb", "gpu_driver_mem_train_mb", "gpu_driver_mem_infer_mb",
    "train_energy_j", "infer_energy_j", "train_energy_net_j", "infer_energy_net_j",
    "train_cpu_energy_j", "train_gpu_energy_j", "infer_cpu_energy_j", "infer_gpu_energy_j",
    "train_avg_power_w", "infer_avg_power_w", "train_co2_g", "infer_co2_g",
    "accuracy", "precision", "recall", "f1", "final_train_loss", "timestamp",
]
INFER_FIELDS = [
    "model", "params", "macs_per_image", "repeat", "seed", "test_fraction", "n_test", "device",
    "energy_method", "infer_passes", "infer_time_s", "infer_latency_ms_per_img",
    "infer_energy_j", "infer_energy_net_j", "infer_avg_power_w", "peak_gpu_mem_infer_mb",
    "ram_delta_infer_mb", "accuracy", "f1", "timestamp",
]


def system_info(device, meter):
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""
    import sklearn
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.platform()})",
        "machine_model": sh(["sysctl", "-n", "hw.model"]) if sys.platform == "darwin" else platform.node(),
        "cpu": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) if sys.platform == "darwin" else platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "psutil": psutil.__version__,
        "device": str(device),
        "energy_method": meter.method,
        "idle_power_w": round(meter.idle_w, 3),
        "note_memory": ("Apple Silicon uses unified memory (CPU and GPU share the same RAM). "
                        "peak_gpu_mem_* = peak tensor memory of the model (weights, gradients, "
                        "optimizer state, activations; dataset tensors excluded), sampled with "
                        "torch.mps.current_allocated_memory. gpu_driver_mem_* = Metal driver "
                        "reservation (torch.mps.driver_allocated_memory), includes cache.")
        if device.type == "mps" else "",
    }
    try:
        import codecarbon
        info["codecarbon"] = codecarbon.__version__
    except ImportError:
        pass
    return info


def is_empty(path):
    return not os.path.exists(path) or os.path.getsize(path) == 0


def read_header(path):
    with open(path, newline="") as f:
        return next(csv.reader(f), None)


def backup_stale_results(files):
    """Guard against result files written by an OLDER version of this script.

    New rows are appended to existing CSVs (to resume an interrupted run). If an
    existing file has a different header, appending would (a) shift the columns
    and crash the report step at the very end, and (b) mix measurements taken
    with an older, different method. In that case ALL result CSVs are moved
    aside together (they describe the same runs) and the experiment restarts
    from scratch. Nothing is deleted."""
    stale = [path for path, fields in files if not is_empty(path) and read_header(path) != fields]
    if not stale:
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    print("[results] Found result files from an older version of this script "
          f"(different columns): {', '.join(os.path.basename(x) for x in stale)}")
    for path, _ in files:
        if os.path.exists(path):
            backup = f"{os.path.splitext(path)[0]}.old-{stamp}.csv"
            os.replace(path, backup)
            print(f"[results]   moved {os.path.basename(path)} -> {os.path.basename(backup)}")
    print("[results] Starting from scratch with the current format.\n")


def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["model"], float(r["data_fraction"]), int(r["repeat"]), int(r["epochs"]))
                for r in csv.DictReader(f)}


def run(args):
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    raw_csv = os.path.join(args.out, "raw_results.csv")
    inf_csv = os.path.join(args.out, "inference_scaling.csv")
    print(f"Device: {device}  |  output: {args.out}")
    backup_stale_results([(raw_csv, FIELDS), (inf_csv, INFER_FIELDS)])  # before anything slow

    print("Loading CIFAR-10 ...")
    xtr, ytr, xte, yte = load_cifar10(os.path.join(ROOT, "data"))
    if args.test_subset:
        keep = stratified_subset(yte, args.test_subset, seed=123)
        xte, yte = xte[keep], yte[keep]
    xte_d, yte_np = xte.to(device), yte.numpy()
    norm = Normalizer(device)

    # static model info (parameters, MACs) -> theoretical complexity
    model_info = []
    for name in args.models:
        m = MODEL_BUILDERS[name]()
        model_info.append({"model": name, "params": count_params(m),
                           "model_size_mb": round(count_params(m) * 4 / 2**20, 3),  # float32 weights
                           "macs_per_image": count_macs(m)})
    with open(os.path.join(args.out, "model_info.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "params", "model_size_mb", "macs_per_image"])
        w.writeheader()
        w.writerows(model_info)
    minfo = {d["model"]: d for d in model_info}
    for d in model_info:
        print(f"  {d['model']:10s} params={d['params']:>11,d}  MACs/img={d['macs_per_image']:>13,d}")

    meter = make_meter(args.energy)
    try:
        if meter.method == "powermetrics":
            print(f"Measuring idle power for {args.idle_seconds}s (do not touch the computer) ...")
            print(f"  idle power = {meter.measure_idle(args.idle_seconds):.2f} W")
        with open(os.path.join(args.out, "system_info.json"), "w") as f:
            json.dump({**system_info(device, meter), "config": vars(args)}, f, indent=2)

        # untimed warm-up: the first run of each model on the GPU compiles kernels,
        # which would otherwise inflate the first measured repetition
        print("Warm-up (not measured) ...")
        wa = argparse.Namespace(**{**vars(args), "epochs": 1})
        widx = stratified_subset(ytr, 0.01, seed=0)
        for name in args.models:
            set_seed(0)
            m = MODEL_BUILDERS[name]().to(device)
            train(m, xtr[widx].to(device), ytr[widx].to(device), wa, device, norm, 0)
            predict(m, xte_d[: args.eval_batch_size * 2], args, device, norm)
            del m
            free_gpu(device)

        done = load_done(raw_csv)
        new_file = is_empty(raw_csv)
        # repeats are the OUTER loop so that thermal drift is spread over all models
        plan = [(r, fr, mn) for r in range(args.repeats) for fr in args.fractions for mn in args.models]
        todo = [p for p in plan if (p[2], p[1], p[0], args.epochs) not in done]
        print(f"{len(plan) - len(todo)} runs already done, {len(todo)} to go.\n")

        new_inf = is_empty(inf_csv)
        with open(raw_csv, "a", newline="") as f, open(inf_csv, "a", newline="") as fi:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            iwriter = csv.DictWriter(fi, fieldnames=INFER_FIELDS)
            if new_file:
                writer.writeheader()
            if new_inf:
                iwriter.writeheader()
            for k, (rep, frac, name) in enumerate(todo, 1):
                row, inf_rows = one_run(name, frac, rep, args, device, norm, meter,
                                        xtr, ytr, xte_d, yte_np, minfo[name])
                iwriter.writerows(inf_rows)
                fi.flush()
                writer.writerow(row)
                f.flush()
                print(f"[{k}/{len(todo)}] {name:10s} frac={frac:<5} rep={rep}  "
                      f"train={row['train_time_s']:.1f}s infer={row['infer_time_s']:.2f}s  "
                      f"E_train={row['train_energy_j']:.0f}J  acc={row['accuracy']:.3f}")
                if args.cooldown and k < len(todo):
                    time.sleep(args.cooldown)
    finally:
        meter.stop()

    make_reports(args.out)


def one_run(name, frac, rep, args, device, norm, meter, xtr, ytr, xte_d, yte_np, info):
    seed = args.seed + rep
    idx = stratified_subset(ytr, frac, seed=0)
    x, y = xtr[idx].to(device), ytr[idx].to(device)
    free_gpu(device)
    base_data = gpu_tensor_mem(device)  # dataset tensors only; excluded from model memory
    set_seed(seed)
    model = MODEL_BUILDERS[name]().to(device)

    # ---------------- training ----------------
    sync(device)
    with PeakRSS() as ram_tr:
        tok = meter.begin()
        t0 = time.perf_counter()
        loss, (gpu_tr, drv_tr) = train(model, x, y, args, device, norm, seed)
        gpu_tr = max(gpu_tr - base_data, 0)
        sync(device)
        t1 = time.perf_counter()
    e_tr = meter.end(tok, t1)
    t_train = t1 - t0

    # free everything that only training needs (data, gradients, optimizer state,
    # cached blocks) so the inference memory is not polluted by training
    model.zero_grad(set_to_none=True)
    del x, y
    free_gpu(device)

    # ---------------- inference (full test set) ----------------
    inf = measure_inference(model, xte_d, args, device, norm, meter)
    preds = inf["preds"]
    acc = accuracy_score(yte_np, preds)
    p, r, f1, _ = precision_recall_fscore_support(yte_np, preds, average="macro", zero_division=0)
    co2 = lambda j: j / 3.6e6 * args.carbon_intensity * 1000  # J -> kWh -> g CO2
    mb = 1 / 2**20
    now = datetime.now().isoformat(timespec="seconds")

    # ---------------- inference scaling with the TEST set size ----------------
    # inference cost is O(n_test * MACs) and does not depend on n_train,
    # so it is measured once per repetition, on the model trained on the largest set
    inf_rows = []
    if frac == max(args.fractions):
        yte_t = torch.from_numpy(yte_np)
        for tf in sorted(args.test_fractions):
            if tf >= 1.0:
                r_inf, y_sub = inf, yte_np
            else:
                sub = stratified_subset(yte_t, tf, seed=123).to(device)
                r_inf = measure_inference(model, xte_d[sub], args, device, norm, meter)
                y_sub = yte_np[sub.cpu().numpy()]
            inf_rows.append({
                "model": name, "params": info["params"], "macs_per_image": info["macs_per_image"],
                "repeat": rep, "seed": seed, "test_fraction": tf, "n_test": len(y_sub),
                "device": str(device), "energy_method": meter.method,
                "infer_passes": r_inf["passes"], "infer_time_s": r_inf["time_s"],
                "infer_latency_ms_per_img": r_inf["latency_ms_per_img"],
                "infer_energy_j": r_inf["energy_j"], "infer_energy_net_j": r_inf["energy_net_j"],
                "infer_avg_power_w": r_inf["avg_power_w"], "peak_gpu_mem_infer_mb": r_inf["peak_gpu"] * mb,
                "ram_delta_infer_mb": r_inf["ram_delta"] * mb,
                "accuracy": accuracy_score(y_sub, r_inf["preds"]),
                "f1": precision_recall_fscore_support(y_sub, r_inf["preds"], average="macro",
                                                      zero_division=0)[2],
                "timestamp": now,
            })

    del model
    free_gpu(device)
    row = {
        "model": name, "params": info["params"], "model_size_mb": info["model_size_mb"],
        "macs_per_image": info["macs_per_image"],
        "data_fraction": frac, "n_train": len(idx), "n_test": len(yte_np), "repeat": rep, "seed": seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "device": str(device),
        "energy_method": meter.method,
        "train_time_s": t_train, "infer_time_s": inf["time_s"], "infer_passes": inf["passes"],
        "train_throughput_img_s": len(idx) * args.epochs / t_train,
        "infer_latency_ms_per_img": inf["latency_ms_per_img"],
        "peak_ram_train_mb": ram_tr.peak * mb, "peak_ram_infer_mb": inf["ram_peak"] * mb,
        "ram_delta_train_mb": (ram_tr.peak - ram_tr.start_rss) * mb,
        "ram_delta_infer_mb": inf["ram_delta"] * mb,
        "peak_gpu_mem_train_mb": gpu_tr * mb, "peak_gpu_mem_infer_mb": inf["peak_gpu"] * mb,
        "gpu_driver_mem_train_mb": drv_tr * mb, "gpu_driver_mem_infer_mb": inf["driver_gpu"] * mb,
        "train_energy_j": e_tr["energy_j"], "infer_energy_j": inf["energy_j"],
        "train_energy_net_j": e_tr["energy_net_j"], "infer_energy_net_j": inf["energy_net_j"],
        "train_cpu_energy_j": e_tr["cpu_energy_j"], "train_gpu_energy_j": e_tr["gpu_energy_j"],
        "infer_cpu_energy_j": inf["cpu_energy_j"], "infer_gpu_energy_j": inf["gpu_energy_j"],
        "train_avg_power_w": e_tr["avg_power_w"], "infer_avg_power_w": inf["avg_power_w"],
        "train_co2_g": co2(e_tr["energy_j"]), "infer_co2_g": co2(inf["energy_j"]),
        "accuracy": acc, "precision": p, "recall": r, "f1": f1, "final_train_loss": loss,
        "timestamp": now,
    }
    return row, inf_rows


# =============================================================================
# Summaries and figures
# =============================================================================
METRICS = [
    ("train_time_s", "Training time (s)"),
    ("infer_time_s", "Inference time (s)"),
    ("peak_ram_train_mb", "Peak RAM, training (MB)"),
    ("peak_gpu_mem_train_mb", "Peak GPU memory, training (MB)"),
    ("train_energy_j", "Training energy (J)"),
    ("infer_energy_j", "Inference energy (J)"),
    ("accuracy", "Accuracy"),
    ("f1", "Macro F1-score"),
]


def make_reports(out):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = pd.read_csv(os.path.join(out, "raw_results.csv"))
    order = [m for m in MODEL_BUILDERS if m in set(raw["model"])]
    num = raw.select_dtypes("number").columns.drop(["repeat", "seed"], errors="ignore")
    g = raw.groupby(["model", "data_fraction", "n_train"])[list(num.drop(["n_train", "data_fraction"]))]
    summ = g.agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ["model"] = pd.Categorical(summ["model"], order, ordered=True)
    summ = summ.sort_values(["model", "n_train"])
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)

    # paper-ready table (mean ± std) for every data size
    cols = [("params", "Params", "{:,.0f}"), ("macs_per_image", "MACs/img", "{:,.0f}"),
            ("train_time_s", "Train time (s)", "{:.2f}"), ("infer_time_s", "Infer. time (s)", "{:.3f}"),
            ("peak_ram_train_mb", "Peak RAM (MB)", "{:.0f}"), ("peak_gpu_mem_train_mb", "GPU mem train (MB)", "{:.0f}"),
            ("peak_gpu_mem_infer_mb", "GPU mem infer. (MB)", "{:.0f}"),
            ("train_energy_j", "Train energy (J)", "{:.1f}"), ("infer_energy_j", "Infer. energy (J)", "{:.2f}"),
            ("accuracy", "Accuracy", "{:.4f}"), ("f1", "F1", "{:.4f}")]
    rows = []
    for _, r in summ.iterrows():
        d = {"Model": r["model"], "n_train": int(r["n_train"])}
        for c, label, fmt in cols:
            m, s = r[f"{c}_mean"], r[f"{c}_std"]
            d[label] = fmt.format(m) if c in ("params", "macs_per_image") else \
                f"{fmt.format(m)} ± {fmt.format(0 if pd.isna(s) else s)}"
        rows.append(d)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(os.path.join(out, "table_mean_std.csv"), index=False)
    with open(os.path.join(out, "table_mean_std.md"), "w") as f:
        f.write("| " + " | ".join(tbl.columns) + " |\n|" + "---|" * len(tbl.columns) + "\n")
        for _, r in tbl.iterrows():
            f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")

    # empirical scaling exponent: time ~ c * n^k  (theory predicts k ≈ 1 for fixed epochs)
    exps = []
    for m in order:
        s = summ[summ["model"] == m]
        if len(s) >= 2:
            row = {"model": m}
            for c in ("train_time_s", "train_energy_j", "peak_ram_train_mb"):
                v = s[f"{c}_mean"].to_numpy()
                if np.all(np.isfinite(v)) and np.all(v > 0):
                    row[f"exponent_{c}"] = np.polyfit(np.log(s["n_train"]), np.log(v), 1)[0]
            exps.append(row)
    if exps:
        pd.DataFrame(exps).to_csv(os.path.join(out, "scaling_exponents.csv"), index=False)

    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})
    markers = dict(zip(MODEL_BUILDERS, "osD^"))

    def scaling(ax, col, label):
        for m in order:
            s = summ[summ["model"] == m]
            ax.errorbar(s["n_train"], s[f"{col}_mean"], yerr=s[f"{col}_std"].fillna(0),
                        marker=markers[m], capsize=3, label=m)
        ax.set_xlabel("Training set size n")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    # 1) individual scaling curves + one overview grid
    for col, label in METRICS:
        if summ[f"{col}_mean"].notna().any():
            fig, ax = plt.subplots(figsize=(4.8, 3.4))
            scaling(ax, col, label)
            ax.legend(fontsize=8)
            fig.savefig(os.path.join(fig_dir, f"scaling_{col}.png"))
            plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    for ax, (col, label) in zip(axes.flat, METRICS):
        scaling(ax, col, label)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Time–Space–Energy–Performance scaling with training set size (mean ± std)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "scaling_overview.png"))
    plt.close(fig)

    full = summ[summ["n_train"] == summ["n_train"].max()]

    # 2) trade-off plots at the largest data size
    def tradeoff(xcol, xlabel, fname, logx=True):
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        for _, r in full.iterrows():
            ax.errorbar(r[f"{xcol}_mean"], r["accuracy_mean"], xerr=r[f"{xcol}_std"], yerr=r["accuracy_std"],
                        marker=markers[r["model"]], capsize=3, ms=8, label=r["model"])
            ax.annotate(r["model"], (r[f"{xcol}_mean"], r["accuracy_mean"]),
                        textcoords="offset points", xytext=(6, -10), fontsize=8)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy")
        ax.set_title(f"Performance–cost trade-off (n = {int(full['n_train'].max()):,})", fontsize=9)
        ax.grid(alpha=0.3, which="both")
        fig.savefig(os.path.join(fig_dir, fname))
        plt.close(fig)

    if full["train_energy_j_mean"].notna().any():
        tradeoff("train_energy_j", "Training energy (J, log scale)", "tradeoff_accuracy_vs_train_energy.png")
        tradeoff("infer_energy_j", "Inference energy (J, log scale)", "tradeoff_accuracy_vs_infer_energy.png")
    tradeoff("train_time_s", "Training time (s, log scale)", "tradeoff_accuracy_vs_train_time.png")
    tradeoff("infer_latency_ms_per_img", "Inference latency (ms / image, log scale)",
             "tradeoff_accuracy_vs_latency.png")
    tradeoff("params", "Number of parameters (log scale)", "tradeoff_accuracy_vs_params.png")

    # 3) theory vs measurement: theoretical work W = 3 * epochs * n * MACs  vs measured time
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for m in order:
        s = summ[summ["model"] == m]
        work = 3 * s["epochs_mean"] * s["n_train"] * s["macs_per_image_mean"]  # fwd + ~2x bwd
        ax.errorbar(work, s["train_time_s_mean"], yerr=s["train_time_s_std"].fillna(0),
                    marker=markers[m], capsize=3, label=m)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Theoretical training work  3·E·n·MACs  (log)")
    ax.set_ylabel("Measured training time (s, log)")
    ax.set_title("Theoretical complexity vs. measured time", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(fig_dir, "theory_vs_measured_time.png"))
    plt.close(fig)

    # 4) cost breakdown at full data: train vs inference energy, bar chart
    if full["train_energy_j_mean"].notna().any():
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
        for ax, (col, label) in zip(axes, [("train_energy_j", "Training energy (J)"),
                                           ("infer_energy_j", "Inference energy per pass (J)"),
                                           ("peak_gpu_mem_train_mb", "Peak GPU memory, training (MB)"),
                                           ("peak_gpu_mem_infer_mb", "Peak GPU memory, inference (MB)")]):
            ax.bar(full["model"].astype(str), full[f"{col}_mean"], yerr=full[f"{col}_std"], capsize=4)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "bars_full_data.png"))
        plt.close(fig)

    # 5) inference scaling with the TEST set size (theory: T_inf = O(n_test * MACs))
    inf_path = os.path.join(out, "inference_scaling.csv")
    if os.path.exists(inf_path):
        inf = pd.read_csv(inf_path).drop_duplicates(["model", "repeat", "test_fraction"], keep="last")
        cols_i = ["infer_time_s", "infer_energy_j", "infer_latency_ms_per_img",
                  "peak_gpu_mem_infer_mb", "accuracy"]
        si = inf.groupby(["model", "n_test"])[cols_i].agg(["mean", "std"])
        si.columns = [f"{a}_{b}" for a, b in si.columns]
        si = si.reset_index()
        si["model"] = pd.Categorical(si["model"], order, ordered=True)
        si = si.sort_values(["model", "n_test"])
        si.to_csv(os.path.join(out, "inference_scaling_summary.csv"), index=False)

        iexp = []
        for m in order:
            s = si[si["model"] == m]
            if len(s) >= 2:
                row = {"model": m}
                for c in ("infer_time_s", "infer_energy_j"):
                    v = s[f"{c}_mean"].to_numpy()
                    if np.all(np.isfinite(v)) and np.all(v > 0):
                        row[f"exponent_{c}_vs_n_test"] = np.polyfit(np.log(s["n_test"]), np.log(v), 1)[0]
                iexp.append(row)
        if iexp:
            pd.DataFrame(iexp).to_csv(os.path.join(out, "inference_scaling_exponents.csv"), index=False)

        panels = [("infer_time_s", "Inference time per pass (s)"),
                  ("infer_energy_j", "Inference energy per pass (J)"),
                  ("peak_gpu_mem_infer_mb", "Peak GPU memory, inference (MB)")]
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
        for ax, (col, label) in zip(axes, panels):
            for m in order:
                s = si[si["model"] == m]
                ax.errorbar(s["n_test"], s[f"{col}_mean"], yerr=s[f"{col}_std"].fillna(0),
                            marker=markers[m], capsize=3, label=m)
            ax.set_xlabel("Test set size n_test")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("Inference scaling with the number of test images (mean ± std)")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "inference_scaling.png"))
        plt.close(fig)

    print(f"\nSummary tables and figures written to {out}")


# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODEL_BUILDERS), choices=list(MODEL_BUILDERS))
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 1.0],
                    help="fractions of the 50,000 training images")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=None,
                    help="inference batch size (default: same as --batch-size, so memory is comparable)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--energy", default="auto", choices=["auto", "powermetrics", "codecarbon", "none"])
    ap.add_argument("--carbon-intensity", type=float, default=0.44,
                    help="grid carbon intensity in kg CO2/kWh (approx. Turkey; cite your source)")
    ap.add_argument("--idle-seconds", type=int, default=10)
    ap.add_argument("--cooldown", type=float, default=5, help="pause (s) between runs")
    ap.add_argument("--test-subset", type=float, default=0, help="use a fraction of the test set (0 = all)")
    ap.add_argument("--test-fractions", nargs="+", type=float, default=[0.25, 0.5, 1.0],
                    help="test-set fractions for the inference scaling study")
    ap.add_argument("--infer-min-seconds", type=float, default=3.0,
                    help="repeat inference passes for at least this long, then divide by the pass count")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (~2-3 min)")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if a.eval_batch_size is None:
        a.eval_batch_size = a.batch_size
    if a.quick:
        a.fractions, a.repeats, a.epochs, a.cooldown = [0.02, 0.04], 2, 1, 0
        a.test_subset, a.idle_seconds, a.infer_min_seconds = 0.2, 3, 1.0
        a.out = os.path.join(ROOT, "results_quick")
    return a


if __name__ == "__main__":
    args = parse_args()
    if args.plot_only:
        make_reports(args.out)
    else:
        run(args)
