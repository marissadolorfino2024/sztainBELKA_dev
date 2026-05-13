#!/bin/python

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import torch
from torch.utils.data import DataLoader
from datasets import TrainBBFPDataset_v1, CustomTrainBBFPDataset_v1

from utils import *
from datasets import TrainBBFPDataset_v1
from models import *
import sys

percent_non_hits = float(sys.argv[1])
model_num = sys.argv[2]

# all the hits should always be in the dataset 

# check if CUDA is available and set device
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f'using device cude with {torch.cuda.device_count()} GPUs available')
else:
    device = torch.device("cpu")
    print('using device cpu')
    
fingerprint_length = 1024

# load all of the hits
brd4_hits = pd.read_csv('all_hits_for_BRD4.csv')
hsa_hits = pd.read_csv('all_hits_for_HSA.csv')
seh_hits = pd.read_csv('all_hits_for_sEH.csv')

train_hits = pd.concat([brd4_hits, hsa_hits, seh_hits], ignore_index=True)

# load the non_hits for training, add the hits and nonhits to a single training set
brd4_nonhits = pd.read_csv('all_nonhits_for_BRD4.csv')
hsa_nonhits = pd.read_csv('all_nonhits_for_HSA.csv')
seh_nonhits = pd.read_csv('all_nonhits_for_sEH.csv')

# subset these nonhits based on percentage of non_hits to add
brd4_nonhits = brd4_nonhits.sample(frac=1).reset_index(drop=True).sample(frac=percent_non_hits).reset_index(drop=True)
hsa_nonhits = hsa_nonhits.sample(frac=1).reset_index(drop=True).sample(frac=percent_non_hits).reset_index(drop=True)
seh_nonhits = seh_nonhits.sample(frac=1).reset_index(drop=True).sample(frac=percent_non_hits).reset_index(drop=True)

train_brd4 = pd.concat([brd4_hits, brd4_nonhits], ignore_index=True)
train_brd = train_brd4.sample(frac=1).reset_index(drop=True)
train_hsa = pd.concat([hsa_hits, hsa_nonhits], ignore_index=True)
train_hsa = train_hsa.sample(frac=1).reset_index(drop=True)
train_seh = pd.concat([seh_hits, seh_nonhits], ignore_index=True)
train_seh = train_seh.sample(frac=1).reset_index(drop=True)

# load bb train dicts and generate the fingerprint dictionaries
bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length) 
bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)

target_list = [('BRD4', train_brd4), ('HSA', train_hsa), ('sEH', train_seh)]
batch_size = 10000
for target, target_df in target_list:
    print(f'starting training on {target}')
    all_bb_indices = target_df[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles']].to_numpy()
    target_labels = target_df[f'binds_{target}'].to_numpy()
    
    target_dataset = TrainBBFPDataset_v1(all_bb_indices, bbs_1_fp, bbs_2_fp, bbs_3_fp, target_labels)
    target_dataloader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True)
    
    print(f'for {target}, the train dataset size is: {len(target_dataset)}')
    
    model = BBFP_PermInvarNN_v3(fingerprint_length).to(device)
        
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.BCEWithLogitsLoss()

    # Training loop
    num_epochs = 10
    for epoch in range(num_epochs):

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

    torch.save(model, f'models/mlp_19nov2025_nonhits_added_{model_num}_{percent_non_hits}_{target}.pth')