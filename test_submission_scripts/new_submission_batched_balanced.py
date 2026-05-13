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
from datasets import TrainBBFPDataset_v1, CustomTrainBBFPDataset_v1
from models import *
import sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

test_same_hinge = pd.read_csv(sys.argv[1])

# test_diff_hinge = pd.read_csv('nontri_spiking_datasets_balanced/nontri_testset_formatted.csv') 

fingerprint_length = 1024
target_list = ['BRD4', 'HSA', 'sEH']
model_prefix = sys.argv[2]

# combine the dataframes
# test_same_hinge = pd.concat([test_same_hinge, test_diff_hinge], ignore_index=True)

bbs_1_test, bbs_2_test, bbs_3_test = load_bb_test_dicts_version(version=1, reverse=False)
bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts_version(version=1, reverse=True)
bbs_1_test_original, bbs_2_test_original, bbs_3_test_original = load_bb_test_dicts(reverse=False)

# test_same_hinge['buildingblock1_id'] = [bbs_1_test_original[i] for i in test_same_hinge['buildingblock1_smiles']]
# test_same_hinge['buildingblock2_id'] = [bbs_2_test_original[i] for i in test_same_hinge['buildingblock2_smiles']]
# test_same_hinge['buildingblock3_id'] = [bbs_3_test_original[i] for i in test_same_hinge['buildingblock3_smiles']]

bbs_1_test_ecfp = generate_fp_dict(bbs_1_test_reverse, 'ECFP4', fingerprint_length)
bbs_2_test_ecfp = generate_fp_dict(bbs_2_test_reverse, 'ECFP4', fingerprint_length)
bbs_3_test_ecfp = generate_fp_dict(bbs_3_test_reverse, 'ECFP4', fingerprint_length)

predictions_df = pd.DataFrame()

for target in target_list:
    target_test = test_same_hinge[test_same_hinge['protein_name'] == target]
    
    if len(target_test) == 0:
        continue
        
    target_test_indices = target_test[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildblock3_smiles']].to_numpy()
    
    # Load model once per target (outside the batch loop)
    target_model = torch.load(model_prefix + target + '.pth', weights_only=False)
    target_model.to(device)
    target_model.eval()
    
    batch_size = 10000
    total_samples = len(target_test_indices)
    all_predictions = []
    
    for start_idx in range(0, total_samples, batch_size):
        end_idx = min(start_idx + batch_size, total_samples)
        batch_indices = target_test_indices[start_idx:end_idx]
        
        batch_fps = []
        for index in batch_indices:
            fp1 = bbs_1_test_ecfp[index[0]]
            fp2 = bbs_2_test_ecfp[index[1]]
            fp3 = bbs_3_test_ecfp[index[2]]
            batch_fps.append(np.concatenate([fp1, fp2, fp3], axis=0))
        
        input_tensor = torch.tensor(np.array(batch_fps), dtype=torch.float32)
        input_tensor = input_tensor.to(device)
        
        with torch.no_grad():
            outputs = target_model(input_tensor)
            predictions = torch.sigmoid(outputs)
        
        predictions_cpu = predictions.cpu().numpy()
        all_predictions.extend(predictions_cpu)
    
    target_test = target_test.copy()
    target_test['binds'] = np.round(all_predictions, 3)
    
    predictions_df = pd.concat([predictions_df, target_test], ignore_index=True)
    
    # Clean up GPU memory
    del target_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

predictions_df = predictions_df[['id', 'binds']]
predictions_df.to_csv(f'{model_prefix}allTargets.csv', index=False)
