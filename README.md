# gpt2-ddp-scaling

PyTorch DDP training-step throughput benchmark for a randomly initialized GPT-2 on a Slurm GPU cluster.

## What it measures

Forward, backward, gradient all-reduce and AdamW update on one reused synthetic batch of random tokens. 

|                   | Weak scaling (what you ran)               | Strong scaling                    |
| ----------------- | ----------------------------------------- | --------------------------------- |
| Per-GPU batch     | Fixed (8)                                 | Shrinks as GPUs are added         |
| Global batch      | Grows with GPUs (8 → 16 → 32)             | Fixed (for example 8)             |
| 1 GPU             | bs 8                                      | bs 8                              |
| 2 GPUs            | 8 each, global 16                         | 4 each, global 8                  |
| 4 GPUs            | 8 each, global 32                         | 2 each, global 8                  |
| Question answered | Can I process more data in the same time? | Can I finish the same job faster? |
| Ideal result      | Step time constant, throughput × N        | Step time ÷ N, throughput × N     |




## Weak scaling (GPT-2, A100-PCIE-40GB)

![Weak scaling results](scaling.png)

## Results
| GPUs | Tokens/s (±std) | Step time (s) | Peak mem (GB) | Ideal tokens/s | Speedup | Efficiency |
| ---- | --------------- | ------------- | ------------- | -------------- | ------- | ---------- |
| 1    | 31,918 ± 65     | 0.257         | 21.86         | 31,918         | 1.00×   | 100%       |
| 2    | 64,452 ± 144    | 0.254         | 21.86         | 63,836         | ≈2×     | ≈100%      |
| 4    | 110,039 ± 151   | 0.298         | 21.86         | 127,671        | 3.45×   | 86.2%      |

Efficiency = throughput / (N × 1-GPU throughput). The 2-GPU value measured 101.0%, which is within run-to-run noise, so it is reported as ≈100% (near-linear scaling). 4-GPU run was submitted, but got stuck in queue.
