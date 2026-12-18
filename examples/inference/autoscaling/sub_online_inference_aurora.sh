#!/bin/bash -l
#PBS -N el-online-autoscale
#PBS -l select=2
#PBS -l walltime=01:00:00
#PBS -q debug
#PBS -A <project_name>
#PBS -l filesystems=home:flare
#PBS -j oe
# OnlineVLLMPool autoscaling with vLLM servers behind the pool's router (online_inference.py),
# run twice: weights staged to each server's node by the pool, then read from Lustre.
# Submit from the directory that holds venv/ and online_inference.py; results land in
# results_<job>_{staged,lustre}.
cd $PBS_O_WORKDIR

set -e

module load frameworks
module load xpu-smi  # get_gpus() runs xpu-smi
module list

# Experiment settings: online_inference.py reads all of these from the environment
export MODEL=meta-llama/Llama-3.1-8B-Instruct
export TP_SIZE=1
export DATA_TYPE=bfloat16
export BATCH_SIZE=16
export MAX_OUTPUT_TOKENS=128
export ENGINES_PER_NODE=12      # the pool's max_actors = this x nodes
export IDLE_TIMEOUT=30          # seconds before an idle extra server is retired
export HF_HOME=/flare/datasets/model-weights   # shared: weights are in $HF_HOME/hub
export NODE_LOCAL_CACHE=/tmp/model_cache       # where the pool stages them on each node

NODES=$(cat ${PBS_NODEFILE} | wc -l)

if [[ ! -e "$HF_HOME/hub/models--${MODEL//\//--}" ]]; then
    echo "Did not find model $HF_HOME/hub/models--${MODEL//\//--}"
    exit 1
fi

# Pre-build the vLLM model-info cache and copy it to every node (weights are the pool's job)
mpicc -O2 -o ./bcast /flare/datasets/softwares/bcast/bcast.c
export VLLM_CACHE_ROOT=/tmp/vllm_cache
echo "Building vLLM model-info cache in ${VLLM_CACHE_ROOT} ..."
python /flare/datasets/softwares/vllm/vllm_build_model_cache.py
mpiexec -np "${NODES}" -ppn 1 --cpu-bind numa ./bcast --no-root-write $VLLM_CACHE_ROOT /tmp

export TMPDIR=/tmp
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ZE_FLAT_DEVICE_HIERARCHY=FLAT

source ${PWD}/venv/bin/activate
JOB=${PBS_JOBID%%.*}

echo "=== stage_weights=1 ==="
STAGE_WEIGHTS=1 OUTPUT_DIR=${PBS_O_WORKDIR}/results_${JOB}_staged python online_inference.py

# Drop the staged copies, so the second run really reads Lustre
mpiexec -np "${NODES}" -ppn 1 rm -rf ${NODE_LOCAL_CACHE}

echo "=== stage_weights=0 ==="
STAGE_WEIGHTS=0 OUTPUT_DIR=${PBS_O_WORKDIR}/results_${JOB}_lustre python online_inference.py
