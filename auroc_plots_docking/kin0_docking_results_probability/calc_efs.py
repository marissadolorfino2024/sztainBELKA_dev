#!/bin/python

import pandas as pd
import numpy as np
import sys

def ef(df, sols, ef):
    df = df.rename(columns={'binds': 'preds'})
    df = pd.merge(df, sols, on='id')
    df['preds'] = df['preds'].astype(float)
    
    df = df.sort_values('preds', ascending=False).reset_index(drop=True)
    
    ef = ef/100 # get the percentage as a fraction
    n_rows = int(len(df) * ef)
    
    top_df = df.head(n_rows)
    
    active_top = len([p for p in top_df['binds'] if p == 1])
    total_top = n_rows
    
    active_total = len([p for p in df['binds'] if p == 1])
    total_db = len(df)
    
    factor = ((active_top/total_top) / (active_total/total_db))
    
    return factor
    
def main():
    df = pd.read_csv(sys.argv[1])
    sols = pd.read_csv('../../solution_with_groups.csv')
    
    print(f'calculating enrichment factors for {sys.argv[1]}')
    
    f05 = ef(df, sols, 0.5)
    print(f'ef for 0.5%: {f05}')
    
    f1 = ef(df, sols, 1)
    print(f'ef for 1%: {f1}')
    
    f5 = ef(df, sols, 5)
    print(f'ef for 5%: {f5}')
    
    f10 = ef(df, sols, 10)
    print(f'ef for 10%: {f10}')
    
    f20 = ef(df, sols, 10)
    print(f'ef for 20%: {f20}')
    
if __name__ == '__main__':
    main()


