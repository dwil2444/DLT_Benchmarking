#!/bin/bash
#SBATCH --job-name=Olmo3-7Binstruct_h100_eval
#SBATCH --output=./slurm_output/%x_%j_%J.log
#SBATCH --error=./slurm_output/%x_%j_%J.err
#SBATCH --partition=gpu
#SBATCH --nodelist=serval09
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=12G
#SBATCH --gres=gpu:2
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=czm5kz@virginia.edu
#SBATCH -t 72:00:00

set -euo pipefail
mkdir -p ./slurm_output

echo "Running on node: ${HOSTNAME}"

# GPU info
nvidia-smi
num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
gpu_ids=$(seq -s, 0 $(($num_gpus - 1)))
export CUDA_VISIBLE_DEVICES=$gpu_ids
echo "CUDA DEVICES: $CUDA_VISIBLE_DEVICES"

# # Threading and Hugging Face cache
# export OMP_NUM_THREADS=$(($(nproc) / 2))
# export HF_HOME="/bigtemp/czm5kz"
# export HF_DATASETS_CACHE="$HF_HOME/datasets"
# export TRANSFORMERS_CACHE="$HF_HOME/hub"
# export HF_TOKEN_PATH="$HF_HOME/token"
# #export HF_TOKEN=$(cat "$HF_TOKEN_PATH")

# config.remote.mk
# OUTPUT_DIR := $(ROOT_DIR)/outputs/$(MODEL_ID)/$(DATASET_NAME)/$(HOSTNAME)
# LOG_DIR := $(ROOT_DIR)/logs/$(MODEL_ID)/$(DATASET_NAME)/$(HOSTNAME)

# OUTPUT_DIR := $(ROOT_DIR)/outputs/$(MODEL_ID)/$(DATASET_NAME)/$(HOSTNAME)
# LOG_DIR := $(ROOT_DIR)/logs/$(MODEL_ID)/$(DATASET_NAME)/$(HOSTNAME)

# export HF_HOME="/bigtemp/czm5kz"
# export HF_DATASETS_CACHE="$HF_HOME/datasets"
# export TRANSFORMERS_CACHE="$HF_HOME/hub"
# export HF_TOKEN_PATH="$HF_HOME/token"

# export OMP_NUM_THREADS=$(shell expr $(shell nproc) / 2)
# export CUDA_VISIBLE_DEVICES=$(shell seq -s, 0 $(shell nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | awk '{print $$1 - 1}'))



# Load modules & Conda
source /etc/profile.d/modules.sh
source /sw/ubuntu2204/ebu082024/software/common/core/miniforge/24.7.1-py3.11/etc/profile.d/conda.sh

if conda env list | grep -q "syntactic_clustering"; then
    conda activate syntactic_clustering
else
    echo "Conda env 'syntactic_clustering' not found!" >&2
    exit 1
fi

WORK_DIR="/u/czm5kz/Research/DLT_Benchmarking"
cd ${WORK_DIR}

which python
python -V

start=$(date +%s)

# use Makefile
# make CONFIG=remote MODEL="Qwen/Qwen2.5-32B-Instruct" DATASET_NAME=qasrl srl_qa

make MODEL=allenai/Olmo-3-7B-Instruct DATASET_NAME=gsm8k batch_instruct_qa

end=$(date +%s)
secs=$((end-start))
printf 'Runtime: %dh:%dm:%ds\n' $((secs/3600)) $((secs%3600/60)) $((secs%60))

conda deactivate
echo "Job completed successfully at $(date)"