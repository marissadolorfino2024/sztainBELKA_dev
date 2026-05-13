#!/bin/python

import pandas as pd
import numpy as np
import pyarrow
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from matplotlib import font_manager
import matplotlib.pylab as pylab

# Font configuration
font_path = '/home/mdolo/helvetica-255/Helvetica.ttf'
font_manager.fontManager.addfont(font_path)
prop = font_manager.FontProperties(fname=font_path)

# Plot parameters
params = {
    'font.family': 'sans-serif',
    'font.sans-serif': prop.get_name(),
    'legend.fontsize': '12',
    'figure.figsize': (12, 12),
    'axes.labelsize': '24',
    'axes.titlesize': '24',
    'xtick.labelsize': '24',
    'ytick.labelsize': '24'
}
pylab.rcParams.update(params)

# Load solutions
solutions_df = pd.read_csv('/nfs/turbo/umms-tsztain/solution_with_groups.csv')
solutions_df['id'] = solutions_df['id'].astype(int)

# Model predictions
model_preds = pd.read_csv('../best_models_may4/mlp_4may2024_allTargets.csv')
model_preds['id'] = model_preds['id'].astype(int)
model_preds['pred'] = model_preds['pred'].astype(float)
model = '4may2024_mlp'
print(f'Model pred length: {len(model_preds)}')

# Load docking predictions
def load_docking_data(prefix, protein, docking_method, pred_name):
    """Load and preprocess docking prediction data"""
    df = pd.read_csv(f'{prefix}_w_{docking_method}_{protein}kin0.csv')
    df['id'] = df['id'].astype(int)
    df[f'{pred_name.lower()}_pred'] = df[f'{pred_name.lower()}_pred'].astype(float)
    df = df.merge(solutions_df, on='id')
    return df[df['split_group'] == 'kin0']

# Load all docking data
docking_data = {
    'BRD4': {
        'boltz': load_docking_data('4may2024_mlp', 'brd4', 'Boltz', 'boltz'),
        'rosetta': load_docking_data('4may2024_mlp', 'brd4', 'Rosetta', 'rosetta'),
        'schrod': load_docking_data('4may2024_mlp', 'brd4', 'Schrodinger', 'schrod')
    },
    'sEH': {
        'boltz': load_docking_data('4may2024_mlp', 'seh', 'Boltz', 'boltz'),
        'rosetta': load_docking_data('4may2024_mlp', 'seh', 'Rosetta', 'rosetta'),
        'schrod': load_docking_data('4may2024_mlp', 'seh', 'Schrodinger', 'schrod')
    }
}

# Merge model predictions with solutions
model_preds = model_preds.merge(solutions_df, on='id')

def calculate_roc_metrics(y_true, y_scores):
    """Calculate ROC curve and AUC score"""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    return fpr, tpr, auc

def plot_roc_curves(protein_name, model_preds, docking_data, model):
    """Plot ROC curves for a given protein"""
    
    # Colors and labels for plotting
    plot_configs = [
        ('mlp', 'lightgray', 5),
        ('rosetta', 'magenta', 5),
        ('boltz', 'lightpink', 5),
        ('schrod', 'lightskyblue', 5)
    ]
    
    plt.figure()
    
    # MLP predictions
    mlp_mask = (model_preds['split_group'] == 'kin0') & (model_preds['protein_name'] == protein_name)
    fpr_mlp, tpr_mlp, auc_mlp = calculate_roc_metrics(
        model_preds[mlp_mask]['binds'],
        model_preds[mlp_mask]['pred']
    )
    plt.plot(fpr_mlp, tpr_mlp, color='lightgray', lw=5, label=f'mlp ({auc_mlp:.5f})')
    
    # Docking predictions
    for method, color, lw in plot_configs[1:]:  # Skip MLP
        df = docking_data[protein_name][method]
        if len(df) > 0:
            fpr, tpr, auc = calculate_roc_metrics(
                df['binds'],
                df[f'{method}_pred']
            )
            plt.plot(fpr, tpr, color=color, lw=lw, label=f'{method} ({auc:.5f})')
            print(f"{protein_name} - {method}: AUC = {auc:.5f}, n = {len(df)}")
    
    # Diagonal line
    plt.plot([0, 1], [0, 1], color='gray', lw=5, linestyle='--')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{protein_name} Docking')
    plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
    plt.savefig(f"AUROC_kin0docking_{model}_{protein_name}.png", transparent=True)
    plt.close()

# Generate plots for both proteins
for protein in ['BRD4', 'sEH']:
    plot_roc_curves(protein, model_preds, docking_data, model)