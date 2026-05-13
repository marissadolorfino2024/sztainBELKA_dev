#!/bin/python

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from utils import *
from datasets import TrainBBFPDataset_v1, CustomTrainBBFPDataset_v1
from models import *
import sys

# Check if CUDA (GPU support) is available and set device
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using device: cuda, with {torch.cuda.device_count()} GPUs available")
else:
    device = torch.device("cpu")
    print("Using device: cpu")

fingerprint_length = 1024

# parent_dir = sys.argv[1]

for perc in [0.1, 0.25, 0.5, 0.75, 1.0]:
    for modelnum in [0, 1, 2]:
        # load the non-triazine data per protein
        brd4 = pd.read_csv(f'kin0_training_datasets/nontri_spiking_datasets_balanced_{perc}/brd4_trainset_{modelnum}_formatted.csv')
        brd4['set'] = 0
        hsa = pd.read_csv(f'kin0_training_datasets/nontri_spiking_datasets_balanced_{perc}/hsa_trainset_{modelnum}_formatted.csv')
        hsa['set'] = 0
        seh = pd.read_csv(f'kin0_training_datasets/nontri_spiking_datasets_balanced_{perc}/seh_trainset_{modelnum}_formatted.csv')
        seh['set'] = 0

        print('loaded all of the training data.')

        # load the bb train dictionaries and generate the fingerprint dictionaries
        bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

        bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
        bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length)
        bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)

        # load the bb test dicts and generate the fingerprint dictionaries
        bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts_version(version=1, reverse=True)

        bbs_1_test_ecfp = generate_fp_dict(bbs_1_test_reverse, 'ECFP4', fingerprint_length)
        bbs_2_test_ecfp = generate_fp_dict(bbs_2_test_reverse, 'ECFP4', fingerprint_length)
        bbs_3_test_ecfp = generate_fp_dict(bbs_3_test_reverse, 'ECFP4', fingerprint_length)

        # load the bb_indices for the triazine molecules for training
        brd4_indices = brd4[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles']].to_numpy()

        hsa_indices = hsa[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles']].to_numpy()

        seh_indices = seh[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles']].to_numpy()

        # data preparation
        #all_bb_indices = trainset[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles']].to_numpy()
        target_list = [('BRD4', 'binds_BRD4', brd4, brd4_indices), ('HSA', 'binds_HSA', hsa, hsa_indices), ('sEH', 'binds_sEH', seh, seh_indices)]

        # training loops
        batch_size = 10000
        for target, target_col, target_df, indices in target_list:
            print(f'training started for {target}')
            target_labels = np.array(list(target_df[f'binds']))
            set_labels = np.array(list(target_df['set']))
            
            print(f'length of target labels {len(target_labels)}, length of set labels {len(set_labels)}, length of indices {len(indices)}')
            
            target_dataset = CustomTrainBBFPDataset_v1(indices, bbs_1_fp, bbs_2_fp, bbs_3_fp, bbs_1_test_ecfp, bbs_2_test_ecfp, bbs_3_test_ecfp, target_labels, set_labels)
            target_dataloader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True)
            
            print(f'for {target}, the train dataset size is {len(target_dataset)}')
            
            # load the model to device
            model = BBFP_PermInvarNN_v3(fingerprint_length).to(device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = torch.nn.BCEWithLogitsLoss()
            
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

            torch.save(model, f'nontri_spiking_datasets_balanced_{perc}/mlp_kin0_only_{target}_{perc}_model{modelnum}.pth')

