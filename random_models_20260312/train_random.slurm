#!/bin/bash

# for id in 0 1 2 3 4 5 
for id in 0
do
    cat <<EOF > train_rando.sh
#!/bin/bash
#SBATCH --job-name=random_${id}
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=04-00:00:00
#SBATCH --mem=100g
#SBATCH --output=random_models_20260312/random_${id}.out
#SBATCH --error=random_models_20260312/random_${id}.err
#SBATCH --account=tsztain_owned1
#SBATCH --partition=spgpu2

time python randomsplit_train.py $id
EOF
    # submit the job
    sbatch train_rando.sh
    rm train_rando.sh
done


