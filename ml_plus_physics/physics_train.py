#!/bin/python

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import torch
from torch.utils.data import DataLoader
import random

from utils import *
from datasets import CustomTrainBBFPDataset_v1_plip
from models import *
import sys

def is_valid_plip(s):
    """Check if string contains only 0s and 1s, no whitespace, not empty"""
    if not isinstance(s, str):
        return False
    s = s.strip()
    return bool(s) and all(c in '01' for c in s)

# Check if CUDA (GPU support) is available and set device
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using device: cuda, with {torch.cuda.device_count()} GPUs available")
else:
    device = torch.device("cpu")
    print("Using device: cpu")

fingerprint_length = 1024

# load the test data
# test_data = pd.read_csv('/nfs/turbo/umms-tsztain/testsolutions_formatted.csv')
test_data = pd.read_csv('data/test.csv')
solutions = pd.read_csv('solution_with_groups.csv')
solutions = solutions[['id', 'binds']]

for gset in ['kin', 'share']:
    for prot in ['BRD4', 'sEH']:
        plips = pd.read_csv(f'ml_and_physics_updated/plip_fingerprints_{prot}_formatted.csv_wide.csv')
        
        # get ids for subsetting 
        if gset == 'kin':
            if prot == 'BRD4':
                ids_for_train = pd.read_csv('ml_and_physics_updated/brd_kin0_ids_docked.csv')
            else:
                ids_for_train = pd.read_csv('ml_and_physics_updated/seh_kin0_ids_docked.csv')
                
        else:
            if prot == 'BRD4':
                ids_for_train = pd.read_csv('ml_and_physics_updated/brd_share_ids_docked.csv')
            else:
                ids_for_train = pd.read_csv('ml_and_physics_updated/seh_share_ids_docked.csv')
        
        ids_for_train = ids_for_train[['id']]
        print(ids_for_train.columns)
        
        plips = pd.merge(ids_for_train, plips, on='id', how='left')
        plips = plips.drop_duplicates(subset=['id'], keep='first')
        plips['set'] = 0
        print(f'length of train set: {len(plips)}')
        
        plips = pd.merge(plips, test_data, on='id', how='left')
        plips = pd.merge(plips, solutions, on='id', how='left')
        
        # load bb training dicts and generate the fingerprint dictionaries
        bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

        bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
        bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length) 
        bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)
        
        # load bb test dicts and generate the fingerprint dictionaries
        bbs_1_test, bbs_2_test, bbs_3_test = load_bb_test_dicts(reverse=False)
        print(bbs_1_test)
        
        plips['buildingblock1_smiles'] = [bbs_1_test.get(i, np.nan) for i in plips['buildingblock1_smiles']]
        plips['buildingblock2_smiles'] = [bbs_2_test.get(i, np.nan) for i in plips['buildingblock2_smiles']]
        plips['buildingblock3_smiles'] = [bbs_3_test.get(i, np.nan) for i in plips['buildingblock3_smiles']]
        
        bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts(reverse=True)

        bbs_1_test_ecfp = generate_fp_dict(bbs_1_test_reverse, 'ECFP4', fingerprint_length)
        bbs_2_test_ecfp = generate_fp_dict(bbs_2_test_reverse, 'ECFP4', fingerprint_length)
        bbs_3_test_ecfp = generate_fp_dict(bbs_3_test_reverse, 'ECFP4', fingerprint_length)
        
        # load indices for testing
        all_bb_indices = plips[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'boltz_plipfp', 'rosetta_plipfp', 'XP_plipfp', 'set']].to_numpy()
        print(f"LENGTH OF ALL_BB_INDICES: {len(all_bb_indices)}")
        target_list = [(prot, 'binds')]
        
        plength = len(plips['boltz_plipfp'][0])
        print(f'length of plips: {plength}')
        
        plips = plips[
            (plips['boltz_plipfp'].str.len() == plength) & 
            (plips['rosetta_plipfp'].str.len() == plength) & 
            (plips['XP_plipfp'].str.len() == plength)
        ]
        
        plips = plips[
            plips['boltz_plipfp'].apply(is_valid_plip) & 
            plips['rosetta_plipfp'].apply(is_valid_plip) & 
            plips['XP_plipfp'].apply(is_valid_plip)
        ]
        
        print(f'length after filtering for wrong length plips: {len(plips)}')

        plips = plips.reset_index(drop=True)
        plip1 = plips[f'boltz_plipfp'].astype('string').reset_index(drop=True)
        plip2 = plips['rosetta_plipfp'].astype('string').reset_index(drop=True)
        plip3 = plips['XP_plipfp'].astype('string').reset_index(drop=True)
        
        p_types = [type(item).__name__ for item in plip3 if type(item).__name__ != 'str']
        print(p_types)
        
        batch_size = 10000
        for target, target_col in target_list:
            print(f'Starting training on {target}')
            target_labels = plips[target_col].to_numpy()
            print(f"LENGTH OF TARGET_LABELS: {len(target_labels)}")
            set_labels = plips['set'].to_numpy()

            target_dataset = CustomTrainBBFPDataset_v1_plip(all_bb_indices, bbs_1_fp, bbs_2_fp, bbs_3_fp, bbs_1_test_ecfp, bbs_2_test_ecfp, bbs_3_test_ecfp, target_labels, plip1, plip2, plip3, set_labels)
            target_dataloader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True)
            
            print(f'for {target}, the train dataset size is: {len(target_dataset)}')
            
            model = BBFP_PermInvarNN_v3_physics(fingerprint_length, plength).to(device)
                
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

            torch.save(model, f'/nfs/turbo/umms-tsztain/physics_ml_belka/mlp_physics_{prot}_{gset}_plip_combined.pth')

