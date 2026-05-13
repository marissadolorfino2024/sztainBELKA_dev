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

testfile = pd.read_csv(sys.argv[1])
model_index = sys.argv[2]
print(f'loaded the test set')

model_prefix = 'random_models_20260312/mlp_20260312_'
fingerprint_length = 1024

# load the training and test bb dictionaries for loading ecfp4 fingerprints
bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)

bbs_1_fp = generate_fp_dict(bbs_1, 'ECFP4', fingerprint_length)
bbs_2_fp = generate_fp_dict(bbs_2, 'ECFP4', fingerprint_length) 
bbs_3_fp = generate_fp_dict(bbs_3, 'ECFP4', fingerprint_length)

bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts(reverse=True)

bbs_1_test_ecfp = generate_fp_dict(bbs_1_test_reverse, 'ECFP4', fingerprint_length)
bbs_2_test_ecfp = generate_fp_dict(bbs_2_test_reverse, 'ECFP4', fingerprint_length)
bbs_3_test_ecfp = generate_fp_dict(bbs_3_test_reverse, 'ECFP4', fingerprint_length)

print('loaded the bb dictionaries and generated ecfp4 fingerprints')

# target/column list
target_list = zip(['BRD4', 'HSA', 'sEH'], ['BRD4', 'HSA', 'seh'])

all_predictions = []
# create the predictions dataframe
for model_prot, target in target_list:
    print(f'starting inference on target: {target}')
    
    protein_testfile = testfile[testfile['protein_name']==target]
    
    if len(protein_testfile) == 0:
        continue
    
    print(f'length of the testset for {target}: {len(protein_testfile)}')
    
    target_test_indices = protein_testfile[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'set']].to_numpy()
    
    # Load model once per target (outside the batch loop)
    target_model = torch.load(model_prefix + model_prot + '_' + model_index + '.pth', weights_only=False)
    target_model.to(device)
    target_model.eval()
    
    batch_size = 10000
    total_samples = len(target_test_indices)
    
    for start_idx in range(0, total_samples, batch_size):
        end_idx = min(start_idx + batch_size, total_samples)
        batch_indices = target_test_indices[start_idx:end_idx]
        
        batch_fps = []
        for index in batch_indices:
            if index[3] == 0:
                fp1 = bbs_1_test_ecfp[index[0]]
                fp2 = bbs_2_test_ecfp[index[1]]
                fp3 = bbs_3_test_ecfp[index[2]]
                batch_fps.append(np.concatenate([fp1, fp2, fp3], axis=0))
                
            else:
                fp1 = bbs_1_fp[index[0]]
                fp2 = bbs_2_fp[index[1]]
                fp3 = bbs_3_fp[index[2]]
                batch_fps.append(np.concatenate([fp1, fp2, fp3], axis=0))
        
        input_tensor = torch.tensor(np.array(batch_fps), dtype=torch.float32)
        input_tensor = input_tensor.to(device)
        
        with torch.no_grad():
            outputs = target_model(input_tensor)
            predictions = torch.sigmoid(outputs)
        
        predictions_cpu = predictions.cpu().numpy()
        all_predictions.extend(predictions_cpu)
        
    # Clean up GPU memory
    del target_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# write predictions to file
predictions_df = testfile.copy()
predictions_df[f'preds'] = np.round(all_predictions, 3)
predictions_df.to_csv(f'{model_prefix}_{model_index}.csv', index=False)
