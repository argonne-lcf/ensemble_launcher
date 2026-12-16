#!/bin/bash -l
#PBS -N el-autoscale
#PBS -l select=2
#PBS -l walltime=01:00:00
#PBS -q debug
#PBS -A <project_name>
#PBS -l filesystems=home:flare
#PBS -j oe
# ActorPool autoscaling with vLLM engines (inference.py). Submit from the directory that holds
# venv/ and inference.py; the plot and csv land in OUTPUT_DIR.
cd $PBS_O_WORKDIR

set -e

# Load the modules
module load frameworks
module load mpifileutils
module load xpu-smi
module list

# Make sure HF Token is set
if [[ -z "${HF_TOKEN}" ]]; then
    echo "Error: HF_TOKEN is not set" >&2
    exit 1
fi

# Experiment settings: inference.py reads all of these from the environment
export MODEL=meta-llama/Llama-3.1-8B-Instruct
export TP_SIZE=1
export DATA_TYPE=bfloat16
export BATCH_SIZE=16
export MAX_OUTPUT_TOKENS=128
export ENGINES_PER_NODE=12      # the pool's max_actors = this x nodes
export IDLE_TIMEOUT=30          # seconds before an idle extra engine is retired
export OUTPUT_DIR=${PBS_O_WORKDIR}/results_${PBS_JOBID%%.*}

NODES=$(cat ${PBS_NODEFILE} | wc -l)

# Compile bcast
mpicc -O2 -o ./bcast /flare/datasets/softwares/bcast/bcast.c

# Copy the venv to /tmp on the nodes
mpiexec -np "${NODES}" -ppn 1 --cpu-bind numa ./bcast --no-root-write \
  ${PWD}/venv /tmp

# Move model weights to /tmp on the nodes
MODEL_DIR="models--${MODEL//\//--}"
MODEL_FLARE_PATH=/flare/datasets/model-weights/hub/$MODEL_DIR
if [[ ! -e "$MODEL_FLARE_PATH" ]]; then
    echo "Did not find model $MODEL_FLARE_PATH"
    exit 1
fi
MODEL_TMP_PATH=/tmp/hf_home/hub/
mpiexec -np "${NODES}" -ppn 1 --cpu-bind numa ./bcast \
  $MODEL_FLARE_PATH $MODEL_TMP_PATH
export HF_HOME=/tmp/hf_home     # the actors' cache_dir: weights are in $HF_HOME/hub

# Pre-build vLLM model-info caches and move to other nodes
export VLLM_CACHE_ROOT=/tmp/hf_home/hub/.vllm_cache
echo "Building vLLM model-info cache in ${VLLM_CACHE_ROOT} ..."
python /flare/datasets/softwares/vllm/vllm_build_model_cache.py
echo "Cache build complete."
mpiexec -np "${NODES}" -ppn 1 --cpu-bind numa ./bcast --no-root-write \
  $VLLM_CACHE_ROOT /tmp/hf_home/hub

# Other env variables
export TMPDIR=/tmp
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ZE_FLAT_DEVICE_HIERARCHY=FLAT

# Run the experiment
source ${PWD}/venv/bin/activate
python inference.py
