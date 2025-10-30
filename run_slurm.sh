#!/bin/bash
#SBATCH --job-name=llm_a100_eval
#SBATCH --output=./slurm_output/%x_%j_%J.log
#SBATCH --error=./slurm_output/%x_%j_%J.err
#SBATCH --partition=gpu
#SBATCH --reservation=dw3zn_110
#SBATCH --qos=csresnolim
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --mail-user=czm5kz@virginia.edu
#SBATCH -t 24:00:00

set -euo pipefail
mkdir -p ./slurm_output

echo "Running on node: ${HOSTNAME}"

# GPU info
num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
gpu_ids=$(seq -s, 0 $(($num_gpus - 1)))
export CUDA_VISIBLE_DEVICES=$gpu_ids
echo "CUDA DEVICES: $CUDA_VISIBLE_DEVICES"

nvidia-smi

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

if conda env list | grep -q "syntactic_clustering"; then
    conda activate syntactic_clustering
else
    echo "Conda env 'syntactic_clustering' not found!" >&2
    exit 1
fi

WORK_DIR="DLT_Benchmarking/"
cd ${WORK_DIR}

which python
python -V

start=$(date +%s)

# use Makefile
#make quoref_qa
python3 test_file.py

end=$(date +%s)
secs=$((end-start))
printf 'Runtime: %dh:%dm:%ds\n' $((secs/3600)) $((secs%3600/60)) $((secs%60))

conda deactivate
echo "Job completed successfully at $(date)"