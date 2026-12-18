#!/bin/bash
# Usage: serve_vllm.sh MODEL [vllm serve flags...]
#
# Runs `vllm serve MODEL flags...` in place of this shell (exec), so a signal sent to this
# process reaches the server. Everything else (cache dirs, ports, GPU masks, vLLM's log
# config) comes from the caller's environment. OnlineVLLMInference runs this script.
set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 MODEL [vllm serve flags...]" >&2
    exit 1
fi

MODEL=$1
shift

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false

echo "$(date) vllm serve ${MODEL} $*"
exec vllm serve "${MODEL}" "$@"
