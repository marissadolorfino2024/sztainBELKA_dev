#!/bin/python

import pandas as pd
import numpy as np
import pyarrow
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import average_precision_score, precision_recall_curve

from matplotlib import font_manager
import matplotlib.pyplot as plt

font_path = '/home/mdolo/helvetica-255/Helvetica.ttf'
font_manager.fontManager.addfont(font_path)
prop = font_manager.FontProperties(fname=font_path)


import matplotlib.pylab as pylab
params = {'font.family': 'sans-serif',
          'font.sans-serif': prop.get_name(),
         'legend.fontsize': '12',
         'figure.figsize': (12,12),
         'axes.labelsize': '24',
         'axes.titlesize': '24',
         'xtick.labelsize': '24',
         'ytick.labelsize': '24'}
pylab.rcParams.update(params)

#### BRD4
solutions = pd.read_csv('../../solution_with_groups.csv')

mlp_brd4 = pd.read_csv('../../best_models_may4/mlp_4may2024_allTargets.csv')
mlp_brd4 = mlp_brd4.merge(solutions, on='id')
mlp_brd4 = mlp_brd4[mlp_brd4['split_group']=='kin0']
mlp_brd4 = mlp_brd4[mlp_brd4['protein_name']=='BRD4']
mlp_brd4 = mlp_brd4[['binds', 'pred']].dropna()

boltz_brd4 = pd.read_csv('brd4_rerun_affinity_kin0_boltz.csv')
boltz_brd4 = boltz_brd4.rename(columns={'binary_affinity': 'pred'})
boltz_brd4 = boltz_brd4.merge(solutions, on='id')
boltz_brd4 = boltz_brd4[['binds', 'pred']].dropna()

rosetta_brd4 = pd.read_csv('brd4_rosetta_probability_corrected_formatted.csv')
rosetta_brd4 = rosetta_brd4.rename(columns={'binds': 'pred'})
rosetta_brd4 = rosetta_brd4.merge(solutions, on='id')
rosetta_brd4 = rosetta_brd4[['binds', 'pred']].dropna()

schrodinger_brd4 = pd.read_csv('brd4_schrodinger_kin0_probability.csv')
schrodinger_brd4 = schrodinger_brd4.rename(columns={'binds': 'pred'})
schrodinger_brd4 = schrodinger_brd4.merge(solutions, on='id')
schrodinger_brd4 = schrodinger_brd4[['binds', 'pred']].dropna()

brd4_predictions = [mlp_brd4, boltz_brd4, rosetta_brd4, schrodinger_brd4]
colors = ['lightgray', 'lightpink', 'magenta', 'lightskyblue']
names = ['mlp', 'boltz2', 'rosetta', 'schrodinger']

protein = 'BRD4'
# plot the auroc
plt.figure()
plt.plot([0,1], [0,1], color='gray', lw=5, ls='--', label=f'Random (AUC=.5)')
for df, c, name in zip(brd4_predictions, colors, names):
    y_true = df['binds'] # the true binary labels
    y_scores = df['pred'] # the predicted binding (values between 0 and 1)
    # calculate false positive rate, true positive rate, and thresholds
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    # calculate the AUROC score
    roc_auc = roc_auc_score(y_true, y_scores)
    plt.plot(fpr, tpr, color=c, lw=5, label=f'{name} kin0 {roc_auc:.5f}')
    
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'{protein} kin0')
plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
plt.savefig(f'{protein}_kin0_auroc.png', transparent=True)

# then plot the histograms
for df, c, name in zip(brd4_predictions, colors, names):
    plt.figure()
    binds_1 = df[df['binds'] == 1]['pred']
    binds_0 = df[df['binds'] == 0]['pred']
    plt.hist(binds_1, bins=20, alpha=0.5, color='magenta', label='hit', density=True)
    plt.hist(binds_0, bins=20, alpha=0.5, color='lightpink', label='nonhit', density=True)
    plt.xlabel('Binary Affinity')
    plt.ylabel('Density')
    plt.title(f'{protein} - {name} discrimination')
    plt.ylim([0,16])
    plt.legend()
    plt.savefig(f'{protein}_{name}_hist.png', transparent=True)

#### SEH
solutions = pd.read_csv('../../solution_with_groups.csv')

mlp_seh = pd.read_csv('../../best_models_may4/mlp_4may2024_allTargets.csv')
mlp_seh = mlp_seh.merge(solutions, on='id')
mlp_seh = mlp_seh[mlp_seh['split_group']=='kin0']
mlp_seh = mlp_seh[mlp_seh['protein_name']=='sEH']
mlp_seh = mlp_seh[['binds', 'pred']].dropna()

boltz_seh = pd.read_csv('seh_affinity_predictions_boltz2.csv')
boltz_seh = boltz_seh.rename(columns={'binary_affinity': 'pred'})
boltz_seh = boltz_seh.merge(solutions, on='id')
boltz_seh = boltz_seh[['binds', 'pred']].dropna()

rosetta_seh = pd.read_csv('seh_rosetta_probability_corrected_formatted.csv')
rosetta_seh = rosetta_seh.rename(columns={'binds': 'pred'})
rosetta_seh = rosetta_seh.merge(solutions, on='id')
rosetta_seh = rosetta_seh[['binds', 'pred']].dropna()

schrodinger_seh = pd.read_csv('seh_schrodinger_kin0_probability.csv')
schrodinger_seh = schrodinger_seh.rename(columns={'binds': 'pred'})
schrodinger_seh = schrodinger_seh.merge(solutions, on='id')
schrodinger_seh = schrodinger_seh[['binds', 'pred']].dropna()

seh_predictions = [mlp_seh, boltz_seh, rosetta_seh, schrodinger_seh]
colors = ['lightgray', 'lightpink', 'magenta', 'lightskyblue']
names = ['mlp', 'boltz2', 'rosetta', 'schrodinger']

protein = 'sEH'
# plot the auroc
plt.figure()
plt.plot([0,1], [0,1], color='gray', lw=5, ls='--', label=f'Random (AUC=.5)')
for df, c, name in zip(seh_predictions, colors, names):
    y_true = df['binds'] # the true binary labels
    y_scores = df['pred'] # the predicted binding (values between 0 and 1)
    # calculate false positive rate, true positive rate, and thresholds
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    # calculate the AUROC score
    roc_auc = roc_auc_score(y_true, y_scores)
    plt.plot(fpr, tpr, color=c, lw=5, label=f'{name} kin0 {roc_auc:.5f}')
    
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'{protein} kin0')
plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
plt.savefig(f'{protein}_kin0_auroc.png', transparent=True)

# then plot the histograms
for df, c, name in zip(seh_predictions, colors, names):
    binds_1 = df[df['binds'] == 1]['pred']
    binds_0 = df[df['binds'] == 0]['pred']
    plt.figure()
    plt.hist(binds_1, bins=20, alpha=0.5, color='magenta', label='hit', density=True)
    plt.hist(binds_0, bins=20, alpha=0.5, color='lightpink', label='nonhit', density=True)
    plt.xlabel('Binary Affinity')
    plt.ylabel('Density')
    plt.title(f'{protein} - {name} discrimination')
    plt.legend()
    plt.ylim([0,16])
    plt.savefig(f'{protein}_{name}_hist.png', transparent=True)