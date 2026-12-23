#!/usr/bin/env bash
set -eu
cd /root/shared-nvme/gennet-bc
source /root/venv/bin/activate
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax" XLA_PYTHON_CLIENT_MEM_FRACTION=.80
export TF_GPU_ALLOCATOR=cuda_malloc_async

exec python -u ppo_train_league.py \
  --run rl04_league_sparse \
  --init runs/rl04_macro/latest_ema.npz \
  --fast-boss runs/rl01_stream/latest_ema.npz \
  --macro-boss runs/rl04_macro/latest_ema.npz \
  --envs 256 \
  --steps 256 \
  --batch 128 \
  --accum 8 \
  --keep-frac 0.50 \
  --gae-lambda 0.95 \
  --critic-warmup 15 \
  --iters 1500 \
  --lr 2e-5 \
  --lr-end 3e-6 \
  --critic-lr 8e-5 \
  --kl-start 0.005 \
  --kl-end 0.001 \
  --ent-start 0.001 \
  --ent-end 0.0003 \
  --aux-start 1.0 \
  --aux-end 0.0 \
  --aux-anneal-frac 0.50 \
  --pool-every 100 \
  --pool-size 6 \
  --opp-hold-iters 4 \
  --eval-every 100 \
  --eval-steps 768 \
  --save-every 50 \
  --export-every 50 \
  "$@"
