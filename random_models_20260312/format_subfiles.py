#!/bin/python

import pandas as pd
import glob

for file in glob.glob('*20260312__*'):
    df = pd.read_csv(file)

    df['test-train'] = ['train' if x == 'train' else 'test' for x in df['split_group']]
    df['split_group'] = ['share' if x == 'train' else x for x in df['split_group']]
    df.to_csv(f'{file[:-4]}_formatted.csv')
    print(f'wrote formatted df to: {file[:-4]}_formatted.csv')
     
