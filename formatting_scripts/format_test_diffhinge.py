#!/bin/python

import pandas as pd

# formatting the test diff hinge in the correct form for training models

# load the non-triazine molecule set
diff = pd.read_csv('test_diff_hinge.csv')

# remove the building smiles columns and protein name column
diff = diff.drop(diff.columns[[1, 2, 3, 5]], axis=1)

print(f'length before removing multiplicates {len(diff)}')

# remove duplicates based on the 'molecule_smiles' column
diff = diff.drop_duplicates(subset=['molecule_smiles'])

print(f'length after removign multiplicates {len(diff)}')

# load formatted test csv
formatted = pd.read_csv('testsolutions_formatted.csv')

# merge on "molecule_smiles" column
df = pd.merge(diff, formatted, on='molecule_smiles', how='left')

df.to_csv('test_diffhinge_formatted.csv')
