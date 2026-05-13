#!/bin/python

import pandas as pd
import glob
import pandas as pd
import pickle
from rdkit import Chem
from rdkit.Chem import SaltRemover
from functools import lru_cache
from utils import *
import os
import sys

column_names = ['index', 'id', 'buildingblock1', 'buildingblock2', 'buildingblock3', 'molecule_smiles', 'protein']

bbs_1_test_original, bbs_2_test_original, bbs_3_test_original = load_bb_test_dicts(reverse=False)

solutions = pd.read_csv('/nfs/turbo/umms-tsztain/solution_with_groups.csv')

for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
    # for file in glob.glob(f'nontri_spiking_datasets_balanced_{frac}/*trainset*'):
    for file in glob.glob(f'nontri_spiking_datasets_balanced_{frac}/*testset*'):
        df = pd.read_csv(file, header=None, names=column_names)

        df['buildingblock1_smiles'] = [bbs_1_test_original[i] for i in df['buildingblock1']]
        df['buildingblock2_smiles'] = [bbs_2_test_original[i] for i in df['buildingblock2']]
        df['buildingblock3_smiles'] = [bbs_3_test_original[i] for i in df['buildingblock3']]
        
        df = pd.merge(df, solutions, on='id', how='inner')

        df.to_csv(f'{file[:-4]}_formatted.csv')
    

