#!/bin/bash
#SBATCH --job-name=trainp
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=1:00:00
#SBATCH --mem=56g
#SBATCH --output=ml_and_physics_updated/physics_inference_method.out
#SBATCH --error=ml_and_physics_updated/physics_inference_method.err
#SBATCH --account=tsztain_owned1
#SBATCH --partition=spgpu2

# time python physics_submit.py
# time python physics_benchmark_submit.py
echo "training on plips"
time python physics_perMethod_train.py
# echo "training benchmark"
# time python physics_benchmark_train.py
