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

device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

test = pd.read_csv(sys.argv[1])
print('loaded the test set')

fingerprint_length = 1024
target_list = ['BRD4', 'HSA', 'sEH']
model_prefix = sys.argv[2]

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



