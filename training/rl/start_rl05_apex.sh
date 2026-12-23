#!/usr/bin/env bash
set -eu
cd /root/shared-nvme/gennet-bc
source /root/venv/bin/activate
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax" XLA_PYTHON_CLIENT_MEM_FRACTION=.80
export TF_GPU_ALLOCATOR=cuda_malloc_async

# Stage 2C Apex Pure-Sparse League (100% w_aux=0.0 throughout):
#   40% sym + 25% frozen fast-rush brother (rl01) + 20% frozen Stage 2B champion + 15% sticky EMA pool
exec python -u ppo_train_league.py \
  --run rl05_apex_sparse \
  --init runs/rl04_league_sparse/champion_s2b_it1500_ema.npz \
  --fast-boss runs/rl01_stream/latest_ema.npz \
  --macro-boss runs/rl04_league_sparse/champion_s2b_it1500_ema.npz \
  --envs 256 \
  --steps 256 \
  --batch 128 \
  --accum 8 \
  --keep-frac 0.50 \
  --gae-lambda 0.95 \
  --critic-warmup 10 \
  --iters 2000 \
  --lr 1e-5 \
  --lr-end 1e-6 \
  --critic-lr 5e-5 \
  --kl-start 0.001 \
  --kl-end 0.0002 \
  --ent-start 0.0005 \
  --ent-end 0.0002 \
  --aux-start 0.0 \
  --aux-end 0.0 \
  --aux-anneal-frac 1.0 \
  --pool-every 100 \
  --pool-size 6 \
  --opp-hold-iters 4 \
  --eval-every 100 \
  --eval-steps 768 \
  --save-every 50 \
  --export-every 50 \
  --seed 109 \
  "$@"
