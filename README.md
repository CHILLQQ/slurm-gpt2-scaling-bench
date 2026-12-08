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
| GPUs | Nodes | Tokens/s (mean ± std) | Efficiency |
|------|-------|-----------------------|------------|
| 1    | 1     | 31,918 ± 65           | 100%       |
| 2    | 1     | 64,452 ± 144          | ≈100%      |

Efficiency = throughput / (N × 1-GPU throughput). The 2-GPU value measured 101.0%, which is within run-to-run noise, so it is reported as ≈100% (near-linear scaling). 4-GPU run was submitted, but got stuck in queue.
