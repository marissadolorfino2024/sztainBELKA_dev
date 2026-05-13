#!/bin/python

import numpy as np
import pandas as pd
import pandas.api.types
import sklearn.metrics
import sys
import kaggle_metric_utilities


class ParticipantVisibleError(Exception):
    pass


#def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
def score(testframe: str, solution_col: str, submission_col: str) -> float:
    '''
    Calculates the average of mAP score across each protein-group combination.
    This metric only applies to Leash Bio - Predict New Medicines with BELKA
    https://www.kaggle.com/competitions/leash-BELKA
    Pseudocode:
    1. Calculate mAP at each protein-group combination
    2. Return average of Step 1
    '''
    
    # join to get smiles
    # get uniqueness by smiles
    # make smile:group dictionary. fill in missing values with 'train'
    
    testframe = pd.read_csv(testframe)

    protein_names = testframe['protein_name'].unique().tolist()
    split_groups = testframe['split_group'].unique().tolist()

    scores = []
    shared = []
    nonshared = []
    kin0 = []
    
    for protein_name in protein_names:
        for split_group in split_groups:
            select = (testframe['protein_name'] == protein_name) & (testframe['split_group'] == split_group)
            if len(testframe.loc[select]) > 0: # not all combinations are present in the Public split
                score = kaggle_metric_utilities.safe_call_score(
                    sklearn.metrics.average_precision_score,
                    testframe.loc[select, 'binds'].values,
                    testframe.loc[select, 'preds'].values)
                scores.append(score)
                
                if split_group == 'non_share':
                    nonshared.append(score)
                elif split_group == 'share':
                    shared.append(score)
                else:
                    kin0.append(score)
                    
                print(f"score for {protein_name} and {split_group}: {score:.3f}")

    return np.mean(scores), np.mean(shared), np.mean(nonshared), np.mean(kin0)

if __name__ == "__main__":
    
    submission_csv = sys.argv[1] # should be a csv
    solcol = 'binds' # column name identifying the id of the molecule (most likely "id"), should be a string
    predcol = 'preds' # column name identifying the id of the molecule (most likely "id"), should be a string
    
    # # convert csv files to pandas dataframes
    # sub_df = pd.read_csv(submission_csv)
    
    map_score, shared, nonshare, kin = score(submission_csv, solcol, predcol)
    
    print(f"mean average precision score: {map_score:.3f}")
    print()
    print(f"shared mean average precision score: {shared:.3f}")
    print()
    print(f"nonshared mean average precision score: {nonshare:.3f}")
    print()
    print(f"kin0 mean average precision score: {kin:.3f}")
    print()
    
    
    