#!/bin/python

import pandas as pd
import pickle
from rdkit import Chem
from rdkit.Chem import SaltRemover
from functools import lru_cache
from utils import *
import os
import sys
import numpy as np

# test molecules already processed?... 
# # optimized helper functions for SMILE cleaning:
# @lru_cache(maxsize=None)  # Cache repeated SMILES conversions
# def smiles_to_mol(smiles):
#     """Convert SMILES to RDKit Mol object with caching."""
#     return Chem.MolFromSmiles(smiles)

# def replace_substruct(mol, target_smiles):
#     """Replace substructure in a molecule (optimized)."""
#     target_mol = smiles_to_mol(target_smiles)
#     if not target_mol:
#         return Chem.MolToSmiles(mol)  # Fallback if target is invalid
    
#     indices = mol.GetSubstructMatch(target_mol)
#     if not indices:
#         return Chem.MolToSmiles(mol)
    
#     editable_mol = Chem.EditableMol(mol)
#     for a_idx in sorted(indices, reverse=True):
#         editable_mol.RemoveAtom(a_idx)
#     return Chem.MolToSmiles(editable_mol.GetMol())

input_file = 'solution_with_groups.csv'
output_file = f'{input_file[:-4]}_bbids.csv'

test = pd.read_csv('/scratch/tsztain_owned_root/tsztain_owned1/shared_data/sztain_belka/data/test.csv') 

toformat = pd.read_csv(input_file)
print(f'solutions before modifying: {len(toformat)}')
print(toformat.columns)

bbs_1, bbs_2, bbs_3 = load_bb_train_dicts_version(version=1, reverse=True)
print(bbs_1)

added_bbs = pd.merge(toformat, test, on=['id', 'protein_name'])

# load bb dictionaries for the test set
bbs_1_test_reverse, bbs_2_test_reverse, bbs_3_test_reverse = load_bb_test_dicts_version(version=1, reverse=False)
print(bbs_1_test_reverse)

added_bbs['buildingblock1_id'] = [bbs_1_test_reverse.get(i, np.nan) for i in added_bbs['buildingblock1_smiles']]
added_bbs['buildingblock2_id'] = [bbs_2_test_reverse.get(i, np.nan) for i in added_bbs['buildingblock2_smiles']]
added_bbs['buildingblock3_id'] = [bbs_3_test_reverse.get(i, np.nan) for i in added_bbs['buildingblock3_smiles']]

print(f'after adding bb ids: {len(added_bbs)}')
print(added_bbs.columns)

added_bbs = added_bbs.dropna()
print(f'after removing nans: {len(added_bbs)}')
added_bbs.to_csv(output_file, index=False)

# # drop the old smiles columns:
# newtest = newtest.drop(columns=['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles'])

# # rename the bb1 bb2 and bb3 id columns to smiles columns 
# newtest = newtest.rename(columns={'buildingblock1_id': 'buildingblock1_smiles', 'buildingblock2_id': 'buildingblock2_smiles', 'buildingblock3_id': 'buildingblock3_smiles'})

# print(f"length after mapping: {len(newtest)}", flush=True)

# print()

# print(f'columns of the dataframe before pivoting: {list(newtest.columns)}')

# # First, check for duplicates
# newtest = newtest.drop_duplicates(subset=['molecule_smiles', 'protein_name'], keep='first')

# print(f"Data length after deduplication: {len(newtest)}", flush=True)

# # Now pivot should work
# pivoted = newtest.pivot(
#     index=['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'molecule_smiles'],
#     columns='protein_name',
#     values='binds'
# ).add_prefix('binds_').reset_index()

# required_proteins = ['BRD4', 'HSA', 'sEH']

# # Fill NA values with 0 instead of dropping rows
# for protein in required_proteins:
#     col_name = f'binds_{protein}'
#     if col_name in pivoted.columns:
#         pivoted[col_name] = pivoted[col_name].fillna(0)
#     else:
#         # If the column doesn't exist at all, create it with all zeros
#         pivoted[col_name] = 0

# result = pivoted

# print(f'columns in the resulting dataframe: {result.columns}')

# result = result[['buildingblock1_smiles', 'buildingblock2_smiles', 'buildingblock3_smiles', 'molecule_smiles', 'binds_BRD4', 'binds_HSA', 'binds_sEH']]

# print(f"Final length after pivoting: {len(result)}", flush=True)

# result['binds_BRD4'] = result['binds_BRD4'].astype(int)
# result['binds_HSA'] = result['binds_HSA'].astype(int)
# result['binds_sEH'] = result['binds_sEH'].astype(int)

# result.to_csv(output_file, index=False)
# print("Successfully wrote file", flush=True)

