#!/bin/python

import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
import sys
import glob

# takes as inpput prediction df and outputs average precision over each protein + averages across all 3 proteins

models = []
nontri_percs = []
brd_aps = []
hsa_aps = []
seh_aps = []
mean_aps = []

# get the solutions df
solution_df = pd.read_csv('/nfs/turbo/umms-tsztain/solution_with_groups.csv')

# rename the binds column
solution_df = solution_df.rename(columns={"binds":"binds_true"})

for file in glob.glob('*.csv'):
    df = pd.read_csv(file)
    
    df = pd.merge(df, solution_df, on='id')
    
    model = file.split('2025_')[1]
    model = model.split('_all')[0]
    
    nontri_perc = file.split('_nontri_added_balanced_1_')[1]
    nontri_perc = nontri_perc.split('_all')[0]
    
    models.append(model)
    nontri_percs.append(nontri_perc)
    
    scores = []
    for protein in ['BRD4', 'HSA', 'sEH']:
        df_prot = df[df['protein_name']==protein]
        
        preds = list(df_prot['binds'])
        true = list(df_prot['binds_true'])
        
        ap = average_precision_score(true, preds)
        scores.append(ap)
        
        if protein == 'BRD4':
            brd_aps.append(ap)
            
        elif protein == 'HSA':
            hsa_aps.append(ap)
            
        else:
            seh_aps.append(ap)
            
    # calculate the mean across the proteins
    mean_ap = np.mean(scores)
    mean_aps.append(mean_ap)
    print(f'mean average precision for model {model}: {mean_ap:.4f}')
    
# zip the data, convert to pandas dataframe, and write to csv file
data = zip(models, nontri_percs, brd_aps, hsa_aps, seh_aps, mean_aps)

df = pd.DataFrame(data, columns=['model', 'nontri_percentage', 'brd4_ap', 'hsa_ap', 'seh_ap', 'mAP'])

df.to_csv('nontri_added_model_performance.csv')