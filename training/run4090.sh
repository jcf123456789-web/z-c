#!/usr/bin/env bash
# Launch inside extracted folder. One GPU, no automatic billing or instance control.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export JAX_COMPILATION_CACHE_DIR="$PWD/.jax"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mode=${1:-bench}
batch=${BATCH:-256}
lanes=${LANES:-128}
run=${RUN:-bc}
len=${LENGTH:-64}
args=(--lanes "$lanes" --batch "$batch" --length "$len")
python -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu" and "4090" in jax.devices()[0].device_kind'
case "$mode" in
  verify-all) python -u audit.py --n 0 --batch 512 ;;
  verify) python -u audit.py --n 1000 --batch 128 ;;
  bench)
    python -u fit.py "${args[@]}" --benchmark --blocks 8 --run "bench-${batch}-${lanes}-$(date +%s)" ;;
  start|resume|pilot|continue)
    extra=()
    if [[ "$mode" == resume || "$mode" == continue ]]; then extra+=(--resume); fi
    if [[ "$mode" == pilot ]]; then extra+=(--stop-at "${STOP_AT:-128}"); fi
    python -u fit.py "${args[@]}" --run "$run" --blocks "${BLOCKS:-12288}" --eval-every 128 --save-every 32 "${extra[@]}" ;;
  val|test) python -u evaluate.py --run "$run" --split "$mode" ;;
  play) python -u play.py --backend jax --weights "runs/$run/best.npz" --ticks 150 --trace "runs/$run/actions.jsonl" ;;
  *) echo "usage: bash run4090.sh {verify|verify-all|bench|pilot|start|resume|val|test|play}" >&2; exit 2 ;;
esac

