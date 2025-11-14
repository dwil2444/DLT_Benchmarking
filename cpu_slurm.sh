#!/bin/bash
#SBATCH --job-name=metric_plots
#SBATCH --output=./slurm_output/%x_%j_%J.log
#SBATCH --error=./slurm_output/%x_%j_%J.err
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=5G
#SBATCH -t 72:00:00

conda activate syntactic_clustering
make DATASET_NAME="wiki_auto" benchmark 