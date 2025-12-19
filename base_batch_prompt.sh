#!/bin/bash
#SBATCH --job-name=mmlu_h100_base
#SBATCH --output=./slurm_output/%x_%j_%J.log
#SBATCH --error=./slurm_output/%x_%j_%J.err
#SBATCH --partition=gpu
#SBATCH --nodelist=serval07
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=8G
#SBATCH --gres=gpu:2
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --mail-user=dw3zn@virginia.edu
#SBATCH -t 72:00:00

set -euo pipefail
mkdir -p ./slurm_output

# Parse model argument
MODEL=${1:-"meta-llama/Llama-4-Scout-17B-16E"}
MODEL_PREFIX=$(echo "$MODEL" | cut -d'/' -f1)

echo "Using model: $MODEL"
echo "Model prefix: $MODEL_PREFIX"

echo "Running on node: ${HOSTNAME}"

# GPU info
num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
gpu_ids=$(seq -s, 0 $(($num_gpus - 1)))
export CUDA_VISIBLE_DEVICES=$gpu_ids
echo "CUDA DEVICES: $CUDA_VISIBLE_DEVICES"

# Threading and Hugging Face cache
export OMP_NUM_THREADS=$(($(nproc) / 2))
export HF_HOME="/p/saliencyoracle/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export HF_TOKEN_PATH="$HF_HOME/token"
export HF_TOKEN=$(cat "$HF_TOKEN_PATH")

# Load modules & Conda
source /etc/profile.d/modules.sh
source /sw/ubuntu2204/ebu082024/software/common/core/miniforge/24.7.1-py3.11/etc/profile.d/conda.sh

if conda env list | grep -q "llm_env"; then
    conda activate llm_env
else
    echo "Conda env 'llm_env' not found!" >&2
    exit 1
fi

WORK_DIR="/u/dw3zn/GitHub_Repos/DLT_Benchmarking/"
cd ${WORK_DIR}

which python
python -V

start=$(date +%s)

# use Makefile
# make CONFIG=remote MODEL="Qwen/Qwen2.5-32B-Instruct" DATASET_NAME=qasrl srl_qa

make CONFIG=remote MODEL="$MODEL" DATASET_NAME=mmlu batch_base_qa

end=$(date +%s)
secs=$((end-start))
printf 'Runtime: %dh:%dm:%ds\n' $((secs/3600)) $((secs%3600/60)) $((secs%60))

conda deactivate
echo "Job completed successfully at $(date)"
