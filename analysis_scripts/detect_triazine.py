#!/bin/python

import glob
from rdkit import Chem
import pandas as pd

def find_tri(mole_smile):
    mol = Chem.MolFromSmiles(mole_smile)
    
    tri_sub = Chem.MolFromSmiles('c1ncncn1')
    
    return mol.HasSubstructMatch(tri_sub)

triazine_non = []

for file in ['20perc_leftout_1.csv', '20perc_leftout_2.csv', '20perc_leftout_3.csv', '20perc_leftout_4.csv']:
    tris = 0
    nons = 0
    df = pd.read_csv(file)
    for smi in list(df['molecule_smiles']):
        if find_tri(smi) == True:
            tris += 1
        else:
            nons += 1
            
    triazine_non.append([tris, nons])
    
print(triazine_non)