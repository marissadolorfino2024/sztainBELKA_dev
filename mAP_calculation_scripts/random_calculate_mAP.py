#!/bin/python

import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
import sys

# takes as input prediction df from a newsplit BELKA training run and outputs average precision over each protein + the averages across all 3
df = pd.read_csv(sys.argv[1])

scores = []
for pred_col, tru_col in zip(['brd_preds', 'hsa_preds', 'seh_preds'], ['binds_BRD4', 'binds_HSA', 'binds_sEH']):
    pred = list(df[pred_col])
    true = list(df[tru_col])
    
    ap = average_precision_score(true, pred)
    scores.append(ap)
    print(f"average precision for {pred_col}: {ap:.4f}")
    
mean_ap = np.mean(scores)
print(f"mean average precision: {mean_ap:.4f}")