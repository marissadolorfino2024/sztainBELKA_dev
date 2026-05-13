#!/bin/python

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import torch
from torch.utils.data import DataLoader

from utils import *
from datasets import TrainBBFPDataset_v1
from models import *
import sys

# percentage of data to train on
percent_decimal = float(0.80)

# sample number
sample = sys.argv[1]

# Check if CUDA (GPU support) is available and set device
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using device: cuda, with {torch.cuda.device_count()} GPUs available")
else:
    device = torch.device("cpu")
    print("Using device: cpu")

fingerprint_length = 1024

train_initial = pd.read_csv('/nfs/turbo/umms-tsztain/train.csv')
# shuffle dataframe
train_initial = train_data.sample(frac=1).reset_index(drop=True)

# sample only 80% of the training data
trainsize = int(len(train_initial) * percent_decimal)
train_data =  train_initial[:trainsize]

# save a csv of the leftout training data
leftout = train_initial[trainsize:]
leftout.to_csv(f'20perc_leftout_{sample}.csv')

# print(f'wrote leftout molecules to csv.')

print('Loaded training data.')

#bbs_1, bbs_2, bbs_3 = load_bb_train_dicts(reverse=True)
bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length) 
bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)

train_bb_indices = train_data[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles']].to_numpy()
target_list = [('BRD4', 'binds_BRD4'), ('HSA', 'binds_HSA'), ('sEH', 'binds_sEH')]
#target_list = [('BRD4', 'binds_BRD4'), ('HSA', 'binds_HSA')]
batch_size = 10000
for target, target_col in target_list:
    print(f'Starting training on {target}')
    target_labels = train_data[target_col].to_numpy()

    #positive_indices = [train_bb_indices[x] for x in np.where(target_labels == 1)[0]]
    #negative_indices = [train_bb_indices[x] for x in np.where(target_labels == 0)[0]]

    target_dataset = TrainBBFPDataset_v1(train_bb_indices, bbs_1_fp, bbs_2_fp, bbs_3_fp, target_labels)
    target_dataloader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True)

    print(f'for {target}, the train dataset size is: {len(target_dataset)}')

    model = BBFP_PermInvarNN_v3(fingerprint_length).to(device)
        
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.BCEWithLogitsLoss()

    # Training loop
    num_epochs = 10
    for epoch in range(num_epochs):
        '''
        # Randomly select negative samples, you can adjust the size ratio as needed
        sampled_negative = np.random.choice(len(negative_indices), size=len(positive_indices), replace=False)
        batch_indices = np.concatenate((positive_indices, [negative_indices[x] for x in sampled_negative]))
        batch_labels = np.zeros(len(batch_indices), dtype=int)
        batch_labels[:len(positive_indices)] = 1

        # Create dataset and dataloader with the selected indices
        target_dataset = TrainBBFPDataset_v1(batch_indices, bbs_1_fp, bbs_2_fp, bbs_3_fp, batch_labels)
        target_dataloader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True)
        '''

        running_loss = 0.0
        for i, (batch_fp, batch_labels) in enumerate(target_dataloader):
            batch_fp = batch_fp.to(device)
            batch_labels = batch_labels.to(device)

            # Forward pass
            outputs = model(batch_fp).squeeze()
            loss = criterion(outputs, batch_labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Print average loss every 100 batches
            if (i + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{i+1}], Loss: {running_loss / 100:.4f}')
                running_loss = 0.0

        # Print loss after each epoch
        print(f'Epoch [{epoch+1}/{num_epochs}] completed, Loss: {running_loss / len(target_dataloader)}')

    torch.save(model, f'models/mlp_05aug2025_rand{sample}_{percent_decimal}_{target}.pth')