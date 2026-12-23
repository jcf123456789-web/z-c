#!/usr/bin/env bash
set -eu
cd /root/shared-nvme/gennet-bc
source /root/venv/bin/activate
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax" XLA_PYTHON_CLIENT_MEM_FRACTION=.80
export TF_GPU_ALLOCATOR=cuda_malloc_async

# Usage:
#   150-iter Gate short run:   bash start_rl04.sh --stop-at 150
#   Resume to full 1500 iters: bash start_rl04.sh --resume
exec python -u ppo_train_macro.py \
  --run rl04_macro \
  --init runs/bc01/best.npz \
  --bosses runs/rl01_stream/snapshots/ema_00150.npz,runs/rl01_stream/snapshots/ema_00550.npz,runs/rl01_stream/latest_ema.npz \
  --eval-boss runs/rl01_stream/latest_ema.npz \
  --envs 256 \
  --steps 256 \
  --batch 128 \
  --accum 8 \
  --keep-frac 0.50 \
  --gae-lambda 0.95 \
  --critic-warmup 30 \
  --iters 1500 \
  --lr 3e-5 \
  --lr-end 5e-6 \
  --kl-start 0.015 \
  --kl-end 0.002 \
  --ent-start 0.002 \
  --ent-end 0.0005 \
  --aux-start 1.0 \
  --aux-end 1.0 \
  --aux-anneal-frac 0.50 \
  --pool-every 100 \
  --pool-size 6 \
  --opp-hold-iters 4 \
  --promote-wr 0.45 \
  --promote-caps 0.80 \
  --min-level-iters 15 \
  --eval-every 100 \
  --eval-steps 768 \
  --save-every 50 \
  --export-every 50 \
  "$@"
