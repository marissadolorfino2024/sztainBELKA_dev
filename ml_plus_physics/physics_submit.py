#!/bin/python

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

from utils import *
from models import *

from joblib import Parallel, delayed

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import torch
from torch.utils.data import DataLoader

from utils import *
from datasets import TrainBBFPDataset_v1, CustomTrainBBFPDataset_v1_plip
from models import *
import sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
fingerprint_length = 1024

def is_valid_plip(s):
    """Check if string contains only 0s and 1s, no whitespace, not empty"""
    if not isinstance(s, str):
        return False
    s = s.strip()
    return bool(s) and all(c in '01' for c in s)

# load the test data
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

        predictions_df = pd.DataFrame()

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
        
        target_test = plips
        target_test_indices = plips[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'set', 'boltz_plipfp', 'rosetta_plipfp', 'XP_plipfp']].to_numpy()

        if gset == 'kin':
            mset = 'share'
        elif gset == 'share':
            mset = 'kin'
            
        plips1 = list(plips['boltz_plipfp'])
        plips2 = list(plips['rosetta_plipfp'])
        plips3 = list(plips['XP_plipfp'])
        
        # Load model once per target (outside the batch loop)
        target_model = torch.load(f'/nfs/turbo/umms-tsztain/physics_ml_belka/mlp_physics_{prot}_{mset}_plip_combined.pth', weights_only=False)
        target_model.to(device)
        target_model.eval()

        batch_size = 10000
        total_samples = len(target_test_indices)
        print(f'total samples for testing: {(total_samples)}')
        all_predictions = []

        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)
            batch_indices = target_test_indices[start_idx:end_idx]
            
            batch_fps = []
            for idx, index in enumerate(batch_indices):
                fp1 = bbs_1_test_ecfp[index[0]]
                fp2 = bbs_2_test_ecfp[index[1]]
                fp3 = bbs_3_test_ecfp[index[2]]
                
                plip1 = plips1[idx]
                plip2 = plips2[idx]
                plip3 = plips3[idx]
                
                plip1 = [int(bit) for bit in plip1] 
                plip1 = np.array(plip1, dtype=np.float32)
                
                plip2 = [int(bit) for bit in plip2]
                plip2 = np.array(plip2, dtype=np.float32)
                
                plip3 = [int(bit) for bit in plip3]  
                plip3 = np.array(plip3, dtype=np.float32)
                
                plip = np.minimum(plip1+plip2+plip3,1)
                
                batch_fps.append(np.concatenate([fp1, fp2, fp3, plip], axis=0))
            
            input_tensor = torch.tensor(np.array(batch_fps), dtype=torch.float32)
            input_tensor = input_tensor.to(device)
            
            with torch.no_grad():
                outputs = target_model(input_tensor)
                predictions = torch.sigmoid(outputs)
            
            predictions_cpu = predictions.cpu().numpy()
            all_predictions.extend(predictions_cpu)

        target_test = target_test.copy()
        target_test['pred'] = np.round(all_predictions, 3)

        predictions_df = pd.concat([predictions_df, target_test], ignore_index=True)

        # Clean up GPU memory
        del target_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        predictions_df = predictions_df[['id', 'pred']]
        predictions_df.to_csv(f'ml_and_physics_updated/mlp_physics_{prot}_trained{mset}_inf{gset}_allTargets.csv', index=False)