#!/bin/python

import pandas as pd
import glob

def pivot_df(csvf):
    df = pd.read_csv(csvf)
    methods = ['boltz', 'rosetta', 'XP']
    df_wide = df[['id', 'file_name', 'split_group', 'molecule_smiles']].drop_duplicates()

    for method in methods:
        method_df = df[df['method'] == method][['id', 'plipfp']].rename(
            columns={'plipfp': f'{method}_plipfp'}
        )
        df_wide = df_wide.merge(method_df, on='id', how='left')
    
    return df_wide
    
for cfile in glob.glob('*_formatted.csv'):
    new_df = pivot_df(cfile)
    new_df.to_csv(f'{cfile}_wide.csv')