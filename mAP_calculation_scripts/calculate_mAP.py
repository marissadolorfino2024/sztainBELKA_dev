#!/bin/python

import numpy as np
import pandas as pd
import pandas.api.types
import sklearn.metrics
import sys
import kaggle_metric_utilities


class ParticipantVisibleError(Exception):
    pass


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    '''
    Calculates the average of mAP score across each protein-group combination.
    This metric only applies to Leash Bio - Predict New Medicines with BELKA
    https://www.kaggle.com/competitions/leash-BELKA
    Pseudocode:
    1. Calculate mAP at each protein-group combination
    2. Return average of Step 1
    '''

    target = 'binds'
    
    # Filter both DataFrames to only include matching rows
    # Get the intersection of IDs
    common_ids = set(solution[row_id_column_name]).intersection(set(submission[row_id_column_name]))
    
    # Filter both DataFrames to only include common IDs
    solution = solution[solution[row_id_column_name].isin(common_ids)]
    submission = submission[submission[row_id_column_name].isin(common_ids)]
    
    # Sort both DataFrames by the row_id_column_name to ensure alignment
    solution = solution.sort_values(by=row_id_column_name).reset_index(drop=True)
    submission = submission.sort_values(by=row_id_column_name).reset_index(drop=True)
    
    # Now remove the ID column as in your original code
    del solution[row_id_column_name]
    del submission[row_id_column_name]
    
    # Run basic QC checks on the inputs
    if not pandas.api.types.is_numeric_dtype(submission.values):
        raise ParticipantVisibleError('All submission values must be numeric')

    if not np.isfinite(submission.values).all():
        raise ParticipantVisibleError('All submission values must be finite')

    if submission.min().min() < 0:
        raise ParticipantVisibleError('All target values must be at least zero')

    if submission.max().max() > 1:
        raise ParticipantVisibleError('All target values must be no greater than one')

    protein_names = solution['protein_name'].unique().tolist()
    split_groups = solution['split_group'].unique().tolist()

    scores = []
    shared = []
    nonshared = []
    kin0 = []
    
    for protein_name in protein_names:
        for split_group in split_groups:
            select = (solution['protein_name'] == protein_name) & (solution['split_group'] == split_group)
            if len(solution.loc[select]) > 0: # not all combinations are present in the Public split
                # FIX: Use .iloc with the indices from the boolean mask
                indices = select[select].index
                score = kaggle_metric_utilities.safe_call_score(
                    sklearn.metrics.average_precision_score,
                    solution.loc[select, target].values,
                    submission.iloc[indices].values)  # Use iloc with the same indices
                scores.append(score)
                
                if split_group == 'non_share':
                    nonshared.append(score)
                elif split_group == 'share':
                    shared.append(score)
                else:
                    kin0.append(score)
                    
                print(f"score for {protein_name} and {split_group}: {score:.3f}")

    # Handle empty lists by converting to NaN or 0
    shared_mean = np.mean(shared) if shared else np.nan
    nonshared_mean = np.mean(nonshared) if nonshared else np.nan
    kin0_mean = np.mean(kin0) if kin0 else np.nan
    
    return np.mean(scores), shared_mean, nonshared_mean, kin0_mean

if __name__ == "__main__":
    
    solution_csv = sys.argv[1] # should be a csv
    submission_csv = sys.argv[2] # should be a csv
    row_column_name = sys.argv[3] # column name identifying the id of the molecule (most likely "id"), should be a string
    
    # convert csv files to pandas dataframes
    solution_df = pd.read_csv(solution_csv)
    sub_df = pd.read_csv(submission_csv, usecols=['id','binds'])
    sub_df = sub_df.dropna()
    print(f'length of submission: {len(sub_df)}')
    
    map_score, shared, nonshare, kin = score(solution_df, sub_df, row_column_name)
    
    print(f"mean average precision score: {map_score:.3f}")
    print()
    print(f"shared mean average precision score: {shared:.3f}")
    print()
    print(f"nonshared mean average precision score: {nonshare:.3f}")
    print()
    print(f"kin0 mean average precision score: {kin:.3f}")
    print()
    
    
    