#!/bin/python

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import numpy as np

from joblib import Parallel, delayed

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

import torch
from torch.utils.data import DataLoader

from utils import *
from datasets import TrainBBFPDataset_v1, CustomTrainBBFPDataset_v1
from models import *
import sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

test_set = pd.read_csv(sys.argv[1]) # read in the csv file containing the molecules in the test set 
test_set['set'] = 0

fingerprint_length = 1024
target_list = ['BRD4', 'HSA', 'sEH']
model_prefix = sys.argv[2] # model prefix for the trained model

# load bb training dicts and generate the fingerprint dictionaries
bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length) 
bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)

# load bb test dicts and generate the fingerprint dictionaries
bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts_version(version=1, reverse=True)

bbs_1_test_ecfp = generate_fp_dict(bbs_1_test_reverse, 'ECFP4', fingerprint_length)
bbs_2_test_ecfp = generate_fp_dict(bbs_2_test_reverse, 'ECFP4', fingerprint_length)
bbs_3_test_ecfp = generate_fp_dict(bbs_3_test_reverse, 'ECFP4', fingerprint_length)

# print(bbs_1_test_ecfp)

# load the test indices
test_indices = test_set[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'set']].to_numpy()
target_list = ['BRD4', 'HSA', 'sEH']
predictions_df = pd.DataFrame()

test_fps = []
for index in test_indices:
    if index[3] == 1: # 1 is training, 0 is testing (in the original BELKA split)
        fp1 = bbs_1_fp[index[0]]
        fp2 = bbs_2_fp[index[1]]
        fp3 = bbs_3_fp[index[2]]
        
    else:
        fp1 = bbs_1_test_ecfp[index[0]]
        fp2 = bbs_2_test_ecfp[index[1]]
        fp3 = bbs_3_test_ecfp[index[2]]
    
    test_fps.append(np.concatenate([fp1, fp2, fp3], axis=0))

# prepare input tensors
input_tensor = torch.tensor(np.array(test_fps), dtype=torch.float32)
input_tensor = input_tensor.to(device)
chunks = torch.split(input_tensor, 87373)

# testing molecules for all three molecules
# load models for each specific protein
brd4_model = torch.load(model_prefix + 'BRD4' + '.pth', weights_only=False)
brd4_model.to(device)
brd4_model.eval() # set to evaluation mode

hsa_model = torch.load(model_prefix + 'HSA' + '.pth', weights_only=False)
hsa_model.to(device)
hsa_model.eval() # set to evaluation mode

seh_model = torch.load(model_prefix + 'sEH' + '.pth', weights_only=False)
seh_model.to(device)
seh_model.eval() # set to evaluation mode

brd4s = np.empty((0,))
hsas = np.empty((0,))
sehs = np.empty((0,))

with torch.no_grad():
    for input_tensor in chunks: 
        brd4_outputs = brd4_model(input_tensor)
        brd4_preds = torch.sigmoid(brd4_outputs).cpu()
        brd4s = np.append(brd4s, brd4_preds)
        
        hsa_outputs = hsa_model(input_tensor)
        hsa_preds = torch.sigmoid(hsa_outputs).cpu()
        hsas = np.append(hsas, hsa_preds)
        
        seh_outputs = seh_model(input_tensor)
        seh_preds = torch.sigmoid(seh_outputs).cpu()
        sehs = np.append(sehs, seh_preds)
    
predictions_df['brd_preds'] = np.round(brd4s, 3)
predictions_df['hsa_preds'] = np.round(hsas, 3)
predictions_df['seh_preds'] = np.round(sehs, 3)

# print(list(test_set[test_set['protein_name'] == 'BRD4']['binds']))

brd4_df = test_set[test_set['protein_name'] == 'BRD4']
hsa_df = test_set[test_set['protein_name'] == 'HSA']
seh_df = test_set[test_set['protein_name'] == 'sEH']


# add the solution for each protein in the corresponding column
predictions_df['binds_BRD4'] = list(brd4_df['binds'])
predictions_df['binds_HSA'] = list(hsa_df['binds'])
predictions_df['binds_sEH'] = list(seh_df['binds'])

predictions_df.to_csv(f'{model_prefix}_allTargets.csv', index=False)