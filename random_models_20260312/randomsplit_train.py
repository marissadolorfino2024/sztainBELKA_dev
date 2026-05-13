#!/bin/python

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import torch
from torch.utils.data import DataLoader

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
random_id = sys.argv[1]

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
brd4_nonhits = brd4_nonhits.sample(frac=1).reset_index(drop=True).sample(frac=0.1).reset_index(drop=True)
hsa_nonhits = hsa_nonhits.sample(frac=1).reset_index(drop=True).sample(frac=0.1).reset_index(drop=True)
seh_nonhits = seh_nonhits.sample(frac=1).reset_index(drop=True).sample(frac=0.1).reset_index(drop=True)

train_brd4 = pd.concat([brd4_hits, brd4_nonhits], ignore_index=True)
train_brd = train_brd4.sample(frac=1).reset_index(drop=True)
train_hsa = pd.concat([hsa_hits, hsa_nonhits], ignore_index=True)
train_hsa = train_hsa.sample(frac=1).reset_index(drop=True)
train_seh = pd.concat([seh_hits, seh_nonhits], ignore_index=True)
train_seh = train_seh.sample(frac=1).reset_index(drop=True)

# add a column to the train data called set, and say 1 for training, 0 for test
train_brd = train_brd.assign(set=1)
train_seh = train_seh.assign(set=1)
train_hsa = train_hsa.assign(set=1)
print('added set column to train dfs', flush=True)

# load the test data
test_data = pd.read_csv('data/test.csv')
print('Loaded test data.', flush=True)

# load bb training dicts and generate the fingerprint dictionaries
bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length) 
bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)

# load bb test dicts and generate the fingerprint dictionaries
bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts(reverse=False)
print(bbs_1_test_reverse)

# test_data['buildingblock1_smiles'] = [bbs_1_test_reverse.get(i, np.nan) for i in test_data['buildingblock1_smiles']]
# test_data['buildingblock2_smiles'] = [bbs_2_test_reverse.get(i, np.nan) for i in test_data['buildingblock2_smiles']]
# test_data['buildingblock3_smiles'] = [bbs_3_test_reverse.get(i, np.nan) for i in test_data['buildingblock3_smiles']]

print(f'length of test data before replaced bbs with ids {len(test_data)}')

test_data['buildingblock1_smiles'] = [bbs_1_test_reverse.get(i, np.nan) for i in test_data['buildingblock1_smiles']]
test_data['buildingblock2_smiles'] = [bbs_2_test_reverse.get(i, np.nan) for i in test_data['buildingblock2_smiles']]
test_data['buildingblock3_smiles'] = [bbs_3_test_reverse.get(i, np.nan) for i in test_data['buildingblock3_smiles']]

print(f'length of test data after replaced bbs with ids {len(test_data)}')
# remove nan values from test
test_data = test_data.dropna()
print(f'length of test data after remvoing nan: {len(test_data)}')

bbs_1_test, bbs_2_test, bbs_3_test = load_bb_test_dicts(reverse=True)

bbs_1_test = generate_fp_dict(bbs_1_test, 'ECFP4', fingerprint_length)
bbs_2_test = generate_fp_dict(bbs_2_test, 'ECFP4', fingerprint_length)
bbs_3_test = generate_fp_dict(bbs_3_test, 'ECFP4', fingerprint_length)

print('printing the test fingerprint dictionary:')
print(bbs_1_test)

# separate test data by protein,
test_brd = test_data[test_data['protein_name']=='BRD4']
test_seh = test_data[test_data['protein_name']=='sEH']
test_hsa = test_data[test_data['protein_name']=='HSA']

# add a column to the test data called set, and say 1 for training, 0 for test
test_brd = test_brd.assign(set=0)
test_seh = test_seh.assign(set=0)
test_hsa = test_hsa.assign(set=0)
print('added set column to test dfs', flush=True)

# add an id to the train data 'split_group' = 'train'
# the columns should then be # ,buildingblock1_smiles,buildingblock2_smiles,buildingblock3_smiles,binds_BRD4
train_brd['split_group'] = 'train'
train_hsa['split_group'] = 'train'
train_seh['split_group'] = 'train'

# remove the empty first column from train sets
train_brd = train_brd.iloc[:, 1:]
train_hsa = train_hsa.iloc[:, 1:]
train_seh = train_seh.iloc[:, 1:]

# merge test data with solutions to get binds and split group (on id and protein_name)
solutions = pd.read_csv('solution_with_groups.csv')
test_brd = pd.merge(test_brd, solutions, on=['id', 'protein_name'])
test_seh = pd.merge(test_seh, solutions, on=['id', 'protein_name'])
test_hsa = pd.merge(test_hsa, solutions, on=['id', 'protein_name'])

# change binds to binds_${protein}
test_brd = test_brd.rename(columns={'binds': 'binds_BRD4'})
test_seh = test_seh.rename(columns={'binds': 'binds_sEH'})
test_hsa = test_hsa.rename(columns={'binds': 'binds_HSA'})

print(test_brd.head())
print(test_brd.columns)

# remove protein_name and id and usage and molecule_smiles column from test data
test_brd = test_brd[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'binds_BRD4', 'set', 'split_group']]
test_seh = test_seh[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'binds_sEH', 'set', 'split_group']]
test_hsa = test_hsa[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'binds_HSA', 'set', 'split_group']]

# add to train data, then sample 80% for training, 20% for testing
all_data_brd = pd.concat([train_brd, test_brd], ignore_index=True)
all_data_brd = all_data_brd.sample(frac=1).reset_index(drop=True)
all_data_seh = pd.concat([train_seh, test_seh], ignore_index=True)
all_data_seh = all_data_seh.sample(frac=1).reset_index(drop=True)
all_data_hsa = pd.concat([train_hsa, test_hsa], ignore_index=True)
all_data_hsa = all_data_hsa.sample(frac=1).reset_index(drop=True)

train_size = int(len(all_data_brd) * 0.80)
finaltrain_brd = all_data_brd[:train_size]
finaltest_brd = all_data_brd[train_size:]

finaltrain_brd.to_csv(f'random_models_20260312/train_set_brd4_{random_id}.csv')
finaltest_brd.to_csv(f'random_models_20260312/test_set_brd4_{random_id}.csv')

train_size = int(len(all_data_seh) * 0.80)
finaltrain_seh = all_data_seh[:train_size]
finaltest_seh = all_data_seh[train_size:]


finaltrain_seh.to_csv(f'random_models_20260312/train_set_seh_{random_id}.csv')
finaltest_seh.to_csv(f'random_models_20260312/test_set_seh_{random_id}.csv')

train_size = int(len(all_data_hsa) * 0.80)
finaltrain_hsa = all_data_hsa[:train_size]
finaltest_hsa = all_data_hsa[train_size:]

finaltrain_hsa.to_csv(f'random_models_20260312/train_set_hsa_{random_id}.csv')
finaltest_hsa.to_csv(f'random_models_20260312/test_set_hsa_{random_id}.csv')

target_list = [('BRD4', finaltrain_brd), ('sEH', finaltrain_seh), ('HSA', finaltrain_hsa)]
batch_size = 10000
for target, target_df in target_list:
    print(f'Starting training on {target}')
    all_bb_indices = target_df[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'set']].to_numpy()
    target_labels = target_df[f'binds_{target}'].to_numpy()
    set_labels = target_df['set'].to_numpy()

    target_dataset = CustomTrainBBFPDataset_v1(all_bb_indices, bbs_1_fp, bbs_2_fp, bbs_3_fp, bbs_1_test, bbs_2_test, bbs_3_test, target_labels, set_labels)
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

    torch.save(model, f'random_models_20260312/mlp_20260312_{target}_{random_id}.pth')