#!/bin/bash
#SBATCH --reservation=dw3zn_110
#SBATCH --qos=csresnolim
#SBATCH -p gpu
#SBATCH --output=.dump/slurm.out
#SBATCH -e .dump/slurm.err

conda activate syntactic_clustering
make quoref_qa