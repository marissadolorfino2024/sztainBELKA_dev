#!/bin/bash
#SBATCH --job-name=non-inv
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --mem=56g
#SBATCH --output=non-invariant_bbmodels.out
#SBATCH --error=non-invariant_bbmodels.err
#SBATCH --account=tsztain_owned1
#SBATCH --partition=spgpu2

time python remove_nonhits_train_non-invariant.py 0
time python remove_nonhits_train_non-invariant.py 1
time python remove_nonhits_train_non-invariant.py 2


