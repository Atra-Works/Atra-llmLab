#!/bin/bash
# Qwen3.8-27B-FP8 on vLLM for the M1 teacher (PLAN_M1 §4, §8 B1/B2). Runs ON the box (g6e.2xlarge, 1x L40S 48 GB).
# Same base config as runs/cotgen/run.sh (max-model-len 16384, prefix caching, max-logprobs 20) plus:
#   --reasoning-parser qwen3 : structured output (format-P grammar) applies only after </think>
#   grammar backend xgrammar : flag chosen from the installed vLLM version (>= 0.10.2 structured-outputs-config, else
#                              guided-decoding-backend; < 0.9 also needs --enable-reasoning). teacher.py picks the matching request
#                              field from GET /version.
# usage: bash serve.sh [port]   -> logs ~/vllm.log, returns when /v1/models answers (exit 1 after 20 min)
set -u
PORT=${1:-8000}; VV=${VV:-$HOME/vv}; MODEL=${MODEL:-/home/ubuntu/qwen38-fp8}
export PATH=$VV/bin:/usr/local/cuda/bin:$PATH   # fp8 KV JIT kernels need ninja/nvcc
VER=$($VV/bin/python -c "import vllm; print(vllm.__version__)") || { echo "vllm not importable"; exit 1; }
HELP=$($VV/bin/vllm serve --help=all 2>/dev/null || $VV/bin/vllm serve --help 2>/dev/null)
ge(){ printf '%s\n%s\n' "$2" "$1" | sort -V -C; }   # ge A B : A >= B
if ge "$VER" 0.10.2 && grep -q -- '--structured-outputs-config' <<<"$HELP"; then
  SO=(--structured-outputs-config '{"backend":"xgrammar"}')
elif grep -q -- '--guided-decoding-backend' <<<"$HELP"; then
  SO=(--guided-decoding-backend xgrammar)
else
  SO=(); echo "WARN: no structured-output backend flag found in vllm $VER help; using server default"
fi
RP=(--reasoning-parser qwen3); ge "$VER" 0.9.0 || RP=(--enable-reasoning --reasoning-parser qwen3)
echo "vllm $VER -> ${SO[*]} ${RP[*]}" | tee ~/serve_flags.txt
[ "${FOREGROUND:-0}" = 1 ] || { pgrep -f "[v]llm serve" >/dev/null && { echo "vllm already running"; exit 0; }; }
# Throughput (measured 2026-12-04 on vLLM 0.34 / Qwen3.8 hybrid linear-attention model): with prefix caching the mamba cache runs
# in 'align' mode with 832-token blocks -> only 134 blocks -> ~22 running seqs (KV-bound, 130 gen tok/s). Defaults below:
# prefix caching OFF (hit rate was only 23 %), fp8 KV, 0.95 util, 160 seqs (mamba blocks: 218 at 0.95; one per running seq). PREFIX_CACHE=1 restores the old setting.
PC=(--no-enable-prefix-caching); [ "${PREFIX_CACHE:-0}" = 1 ] && PC=(--enable-prefix-caching)
ARGS=(serve $MODEL --served-model-name qwen --max-model-len 16384 --gpu-memory-utilization ${GPU_UTIL:-0.95} \
  --max-logprobs 20 "${PC[@]}" --kv-cache-dtype ${KV_DTYPE:-fp8} --max-num-seqs ${MAX_SEQS:-160} \
  --max-num-batched-tokens ${MAX_BATCHED:-16384} --port $PORT --seed 0 ${VLLM_EXTRA:-} "${RP[@]}" "${SO[@]}")
# Prewarm (once per instance): disks cloned from a snapshot lazy-load every block from S3 on first read -> read the model and the
# venv in parallel (16 streams) before vLLM touches them. Marker ~/m1/prewarmed_<instance-id>.
IID=$(cat ~/m1/iid 2>/dev/null || hostname)
if [ ! -f ~/m1/prewarmed_$IID ]; then
  T0=$(date +%s)
  { ls -S $MODEL/*.safetensors | xargs -P 4 -I{} dd if={} of=/dev/null bs=16M status=none; } &
  find $VV -type f -size +64k -print0 | xargs -0 -P 12 -n 64 cat > /dev/null 2>&1
  find $MODEL $VV -type f -print0 | xargs -0 -P 16 -n 256 cat > /dev/null 2>&1
  wait; mkdir -p ~/m1; touch ~/m1/prewarmed_$IID; echo "prewarm done in $(( $(date +%s) - T0 )) s"
fi
# FOREGROUND=1 (systemd m1vllm.service): exec in the foreground so systemd supervises and restarts it
[ "${FOREGROUND:-0}" = 1 ] && exec $VV/bin/vllm "${ARGS[@]}"
nohup $VV/bin/vllm serve $MODEL --served-model-name qwen --max-model-len 16384 --gpu-memory-utilization ${GPU_UTIL:-0.95} \
  --max-logprobs 20 "${PC[@]}" --kv-cache-dtype ${KV_DTYPE:-fp8} --max-num-seqs ${MAX_SEQS:-160} \
  --max-num-batched-tokens ${MAX_BATCHED:-16384} --port $PORT --seed 0 ${VLLM_EXTRA:-} \
  "${RP[@]}" "${SO[@]}" > ~/vllm.log 2>&1 < /dev/null &
for i in $(seq 1 120); do curl -s -m 3 localhost:$PORT/v1/models | grep -q qwen && { echo "vllm up ($((i*10)) s)"; exit 0; }; sleep 10; done
echo "vllm did not come up; tail ~/vllm.log:"; tail -20 ~/vllm.log; exit 1
