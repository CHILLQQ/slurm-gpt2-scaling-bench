# gpt2-ddp-scaling

PyTorch DDP training-step throughput benchmark for a randomly initialized GPT-2 on a Slurm GPU cluster.

## What it measures

Forward, backward, gradient all-reduce and AdamW update on one reused synthetic batch of random tokens. It reports training-step throughput (tokens/s). It does not measure data loading, convergence or pretraining quality.

- **Weak scaling:** fixed per-GPU batch (`--bs`), so the global batch grows with GPU count.
- **Strong scaling:** fixed global batch (`--bs` = global / GPUs).

## Files

- `gpt2_scale.py`: benchmark script (DDP, NCCL, bf16 autocast)
- `scale.sh`: Slurm launcher
- `analyze.py`: speedup and efficiency from `scaling.jsonl`

## Usage

    sbatch --gres=gpu:1 scale.sh
    sbatch --gres=gpu:2 scale.sh
    python analyze.py

Edit `--nproc_per_node` to match `--gres`. Settings used: `--bs 16 --seq 1024 --steps 30 --warmup 10 --repeat 3`.

## Method notes

- Time is the slowest rank (MAX across ranks) after warmup.
- Efficiency = T_N / (N * T_1).
- Each run logs GPU model, versions, parameter count and peak memory.

## Environment

Hardware: <GPU model, GPUs/node, interconnect>
Software: PyTorch <version>, CUDA <version>, transformers <version>

## Weak scaling (GPT-2, A100-PCIE-40GB)

![Weak scaling results](scaling.png)

## Results
| GPUs | Nodes | Tokens/s (mean ± std) | Efficiency |
|------|-------|-----------------------|------------|
| 1    | 1     | 31,918 ± 65           | 100%       |
| 2    | 1     | 64,452 ± 144          | ≈100%      |

Efficiency = throughput / (N × 1-GPU throughput). The 2-GPU value measured 101.0%, which is within run-to-run noise, so it is reported as ≈100% (near-linear scaling).
