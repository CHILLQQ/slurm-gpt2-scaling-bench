#!/bin/bash
#SBATCH --job-name=gpt2-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=smoke_%j.out

source /cluster/home/mpetro03/miniconda3/etc/profile.d/conda.sh
conda activate /cluster/home/mpetro03/miniconda3/envs/bdl_2022f_env

python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"

torchrun --standalone --nproc_per_node=1 gpt2_scale.py \
  --steps 5 --warmup 2 --repeat 1 --bs 4 --seq 512 --out smoke.jsonl
