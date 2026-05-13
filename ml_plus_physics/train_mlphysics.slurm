#!/bin/bash
#SBATCH --job-name=train
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=30:00
#SBATCH --mem=56g
#SBATCH --output=ml_and_physics_updated/physics_inference.out
#SBATCH --error=ml_and_physics_updated/physics_inference.err
#SBATCH --account=tsztain_owned1
#SBATCH --partition=spgpu2

echo "inference on physics models"
time python physics_submit.py
echo "inference on benchmark models"
time python physics_benchmark_submit.py
echo "inference on physics per methodmodels"
time python physics_perMethod_submit.py
# echo "training on plips"
# time python physics_perMethod_train.py
# echo "training benchmark"
# time python physics_benchmark_train.py
# echo "training physics aggregated"
# time python physics_train.py
