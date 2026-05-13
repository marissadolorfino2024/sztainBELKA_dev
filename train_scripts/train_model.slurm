#!/bin/bash
#SBATCH --job-name=train80
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=04-00:00:00
#SBATCH --mem=56g
#SBATCH --output=train80.out
#SBATCH --error=train80.err
#SBATCH --account=tsztain_owned1
#SBATCH --partition=spgpu2

time python 80randomsize_train.py 1
time python 80randomsize_train.py 2
