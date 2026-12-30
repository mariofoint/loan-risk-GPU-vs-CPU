# Loan Default Inference: CPU vs CUDA vs TensorRT

Is a GPU actually faster for serving a small tabular model? This project trains a loan default classifier in PyTorch, exports it to ONNX, and measures inference latency on three ONNX Runtime backends from batch size 1 to 10,000.

**Result: the CPU had the lowest latency at every batch size tested.** The CUDA gap narrowed from about 93x at batch size 1 to about 1.6x at 10,000. For a model this small, transfer and launch overhead outweigh the parallel speedup.

![Latency per sample vs batch size](batch_scaling_plot.png)

## Results

Mean latency per sample, in milliseconds (lower is better):

| Batch size | CPU | CUDA | TensorRT |
|---:|---:|---:|---:|
| 1 | **0.273** | 25.335 | 3435.350 |
| 10 | **0.0148** | 0.625 | 63.988 |
| 100 | **0.0221** | 0.0413 | 6.257 |
| 1,000 | **0.0011** | 0.0129 | 0.635 |
| 5,000 | **0.0005** | 0.0020 | 0.161 |
| 10,000 | **0.0005** | 0.0008 | 0.092 |

### What the numbers show

- **The model is too small to need a GPU.** It has three linear layers (128, 64 and 1 units), so there is little arithmetic to spread across GPU cores.
- **Batching helps the GPU most.** Fixed costs such as data transfer and kernel launch are shared across more samples as the batch grows.
- **The TensorRT figures are mostly startup cost.** Each value averages three runs with no warm-up, so the first run's engine build is included. They describe cold-start latency, not steady-state speed.

### Limits of this benchmark

- Three runs per batch size is a small sample, so small differences may be noise.
- The table covers cold-start behavior. Run `plot_batch_scaling.py --warmup 10` to measure steady-state latency instead.
- A larger model would shift the balance toward the GPU.

## Pipeline

```
LendingClub CSV -> preprocess -> train (PyTorch) -> export (ONNX) -> simplify -> benchmark
```

| Script | Purpose |
|---|---|
| `data_checker.py` | Print the class balance of the raw data |
| `preprocess.py` | Clean, one-hot encode, split 80/20 and scale |
| `train.py` | Train the classifier (full batch, 100 epochs, Adam) |
| `evaluate.py` | Report accuracy, precision, recall and ROC AUC |
| `export_to_onnx.py` | Export to ONNX with a dynamic batch size |
| `simplify_onnx.py` | Simplify the ONNX graph |
| `benchmark.py` | Measure sustained latency at one batch size |
| `plot_batch_scaling.py` | Measure and plot latency across batch sizes |
| `common.py` | Shared paths and model definition |

## Dataset

[LendingClub accepted loans, 2007-2018](https://www.kaggle.com/datasets/wordsforthewise/lending-club) from Kaggle.

- **Target:** `Fully Paid` (0) or `Charged Off` (1). Loans without a final outcome are dropped.
- **Features:** loan amount, term, interest rate, annual income, debt-to-income ratio and loan purpose.

The classes are imbalanced, so `evaluate.py` prints the majority-class baseline next to the accuracy.

## Run it

Requires Python 3.10 or newer. The CUDA and TensorRT benchmarks also need an NVIDIA GPU with [CUDA](https://developer.nvidia.com/cuda-downloads) and [TensorRT](https://developer.nvidia.com/tensorrt) installed. Without them, the scripts skip those backends.

```bash
git clone https://github.com/mariofoint/loan-risk-GPU-vs-CPU.git
cd loan-risk-GPU-vs-CPU

python -m venv venv
source venv/bin/activate      # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset and save it as `data/raw/accepted_2007_to_2018Q4.csv`, then run:

```bash
python scripts/preprocess.py
python scripts/train.py
python scripts/evaluate.py
python scripts/export_to_onnx.py
python scripts/simplify_onnx.py
python scripts/benchmark.py
python scripts/plot_batch_scaling.py
```

Data and models are written to `data/` and `models/`, which Git ignores.

## Next steps

- Report steady-state and cold-start latency separately
- Repeat the benchmark with a larger model to find where the GPU overtakes the CPU
- Compare FP32, FP16 and INT8 precision

## Built with

PyTorch, ONNX, ONNX Runtime, CUDA, TensorRT, pandas, scikit-learn, Matplotlib

## Author

Mario Lucido · [Portfolio](https://mariofoint.github.io/)
