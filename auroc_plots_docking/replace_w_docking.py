#!/bin/python

import pandas as pd

ml = pd.read_csv('../best_models_may4/mlp_4may2024_allTargets.csv')
brd = pd.read_csv('kin0_docking_results_probability/brd4_rosetta_probability_corrected_formatted.csv')
brdmap = dict(zip(brd['id'], brd['binds']))
ml['pred'] = ml['id'].map(brdmap).fillna(ml['pred'])
ml.to_csv('4may2024_mlp_w_Rosetta_brd4kin0.csv', index=False)


ml = pd.read_csv('../best_models_may4/mlp_4may2024_allTargets.csv') 
seh = pd.read_csv('kin0_docking_results_probability/seh_rosetta_probability_corrected_formatted.csv')
sehmap = dict(zip(seh['id'], seh['binds']))
ml['pred'] = ml['id'].map(sehmap).fillna(ml['pred'])
ml.to_csv('4may2024_mlp_w_Rosetta_sehkin0.csv', index=False)

