# CSE303 – Time / Memory / Energy / Performance Analysis of Deep Learning Models

Topic 2 (Deep Learning), dataset CIFAR-10, hardware MacBook Pro M3 (GPU = MPS).

## Models (in the order used in the experiment)
| Model | Parameters | MACs / image |
|---|---|---|
| MLP | 1,707,274 | 1.7 M |
| SmallCNN | 25,626 | 1.6 M |
| MediumCNN | 814,570 | 39.2 M |
| ResNet18 | 11,173,962 | 555.4 M |

## Running

Go to the project folder in the terminal:
```bash
cd ~/Desktop/cse303_dl_project
```

**1) Quick test (~2–3 min).** Checks that everything works; results are written to the `results_quick/` folder.
```bash
.venv/bin/python run_experiments.py --quick
```

**2) Main experiment (~3–3.5 hours).** First enter your password; this is required for real energy measurement (powermetrics):
```bash
sudo -v
```
Immediately afterwards:
```bash
caffeinate -i .venv/bin/python run_experiments.py
```
- `caffeinate -i` prevents the Mac from going to sleep while the experiment runs.
- Keep the charger plugged in, close other programs, and do not touch the computer during the first 10 s (idle power is measured).
- If you see `idle power = ... W` on the screen, real measurement is working. If it says `powermetrics not available`, you started without running `sudo -v`: stop with Ctrl+C and start again.
- If it is interrupted, start it again with the same command; it continues where it stopped.

**3) To only redraw the figures:**
```bash
.venv/bin/python run_experiments.py --plot-only
```

## Experiment protocol (for the Methodology section of the report)
- Data sizes: 25% / 50% / 100% of the training set (12,500 / 25,000 / 50,000 images), class-balanced and nested subsets
- Test: all 10,000 images
- 5 repetitions (seeds 42–46), results as mean ± std
- Adam, lr = 1e-3, batch 128 (same for training and inference), 10 epochs, no data augmentation (same for all models)
- Repetitions in the outermost loop: warm-up and thermal effects are distributed equally across all models
- Each model is warmed up once before measurement, so GPU kernel compilation is not included in the measurement
- **Time:** `time.perf_counter` + `torch.mps.synchronize()`
- **Inference time and energy:** Full passes over the test set are repeated for at least 3 s, and the total value is divided by the number of passes (`infer_passes`). A single pass takes ~10 ms for small models, which is much shorter than the 200 ms power measurement interval, so it cannot be measured directly.
- **GPU memory (`peak_gpu_mem_*`):** Peak tensor memory belonging to the model. In training: weights + gradients + Adam states + activations; in inference: weights + activations. Dataset tensors are excluded.
  - Sampled with `torch.mps.current_allocated_memory()` after the forward, backward and optimizer steps in training, and after each layer in inference.
  - After training ends, gradients, training data and cache are freed, and inference memory is measured from this clean state.
  - The `gpu_driver_mem_*` columns give the total space allocated by the Metal driver (including cache) for information only.
- **Energy:** CPU+GPU+ANE power is measured every 200 ms with macOS `powermetrics`, E = Σ P·Δt. The `*_net_j` columns are the energy with idle power subtracted. Without sudo it falls back to the CodeCarbon estimate; which one was used is written in the `energy_method` column.
- **Inference scaling:** The model trained with the largest training set is additionally measured on 25% / 50% / 100% of the test set (2,500 / 5,000 / 10,000 images). Theory: T_inf = O(n_test · MACs).
- **CO₂:** energy × 0.44 kg CO₂/kWh. This is an approximate value for Turkey; cite its source in the report or change it with `--carbon-intensity`.

## What must be stated in the report (Methodology / Limitations)
- **Energy measurement:** Real power measurement is only done on a Mac, using `powermetrics` with `sudo -v`. On another computer or without sudo, CodeCarbon is used and the result is partly based on estimation. `powermetrics` also does not measure from the wall socket: it gives the CPU+GPU+ANE power from the chip's own counters and covers the consumption of the **whole system**, not only this program. For this reason the `net` energy with idle power subtracted is also reported.
- **RAM:** `peak_ram_*` is the memory of the whole Python process (Python, PyTorch, dataset), not only the model. `ram_delta_*` shows the increase during measurement. On Apple Silicon, RAM and GPU memory are shared (unified memory); the real memory cost of the model is in the `peak_gpu_mem_*` columns.
- **Inference and training data size:** Since the test set is fixed (10,000), inference time is not expected to change as the training data grows. Inference cost is O(n_test · MACs) and independent of n_train. A flat line is consistent with theory. The scaling on the inference side is shown against test size in the `inference_scaling.png` figure.
- **Memory and data size:** GPU memory is independent of data size; theoretically it is expected to be O(parameters + batch · activations).

## Outputs (`results/`)
| File | Content |
|---|---|
| `raw_results.csv` | All measurements of every individual run |
| `summary.csv` | Mean and std per model × data size |
| `table_mean_std.md / .csv` | "mean ± std" table to put in the paper |
| `model_info.csv` | Number of parameters, model size (MB), MACs |
| `inference_scaling.csv` / `_summary.csv` | Inference time, energy and memory by test size |
| `inference_scaling_exponents.csv` | Measured k for T_inf ∝ n_testᵏ (theory: k ≈ 1) |
| `figures/inference_scaling.png` | Inference time, energy and memory by test size |
| `scaling_exponents.csv` | Measured k for time ∝ nᵏ (theory: k ≈ 1) |
| `system_info.json` | Hardware, operating system, library versions, idle power |
| `figures/scaling_*.png` | Scaling curves by data size |
| `figures/tradeoff_*.png` | Accuracy – cost trade-off figures |
| `figures/theory_vs_measured_time.png` | Theoretical work (3·E·n·MACs) – measured time |
| `figures/bars_full_data.png` | Energy and memory comparison at full data |
