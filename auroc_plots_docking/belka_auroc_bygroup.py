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

# contains binary solutions for the test set (by id)
solutions_df = pd.read_csv('../solution_with_groups.csv')

# test_df = pd.read_csv('/scratch/tsztain_owned_root/tsztain_owned1/shared_data/sztain_belka/data/test.csv') # contains smiles and ids for all proteins 

# # contains smiles and ids of the test molecules and for each protein
# testdiff = pd.read_csv('/nfs/turbo/umms-tsztain/test_diff_hinge.csv')
# testsame = pd.read_csv('/nfs/turbo/umms-tsztain/test_same_hinge.csv')

# solution_df_test = pd.merge(solutions_df, test_df, on='id', how='left')
# print(len(solution_df_test))

model_preds = pd.read_csv('../best_models_may4/mlp_4may2024_allTargets.csv')
model = '4may2024_mlp'
print(f'model pred length {len(model_preds)}')

analysis_df = pd.merge(model_preds, solutions_df, on='id')
print(len(analysis_df))
print(analysis_df.columns)
print(analysis_df.head())
# print(analysis_df.head())

brd4_analysis = analysis_df[analysis_df['protein_name'] == 'BRD4'] 

hsa_analysis = analysis_df[analysis_df['protein_name'] == 'HSA']

seh_analysis = analysis_df[analysis_df['protein_name'] == 'sEH']

groups = ['kin0', 'share', 'non_share']

####### Calculating and plotting AUROC for entire dataset, then by protein ######

y_true = analysis_df[analysis_df['split_group'] == 'kin0']['binds'] # the true binary labels
y_scores =  analysis_df[analysis_df['split_group'] == 'kin0']['pred'] # the predicted binding (values between 0 and 1)

# calculate false positive rate, true positive rate, and thresholds
fpr_kin0, tpr_kin0, thresholds_kin0 = roc_curve(y_true, y_scores)

# calculate the AUROC score
roc_auc_kin0 = roc_auc_score(y_true, y_scores)

y_true = analysis_df[analysis_df['split_group'] == 'share']['binds'] # the true binary labels
y_scores =  analysis_df[analysis_df['split_group'] == 'share']['pred'] # the predicted binding (values between 0 and 1)

# calculate false positive rate, true positive rate, and thresholds
fpr_share, tpr_share, thresholds_share = roc_curve(y_true, y_scores)

# calculate the AUROC score
roc_auc_share = roc_auc_score(y_true, y_scores)

y_true = analysis_df[analysis_df['split_group'] == 'non_share']['binds'] # the true binary labels
y_scores =  analysis_df[analysis_df['split_group'] == 'non_share']['pred'] # the predicted binding (values between 0 and 1)

# calculate false positive rate, true positive rate, and thresholds
fpr_nshare, tpr_nshare, thresholds_nshare = roc_curve(y_true, y_scores)

# calculate the AUROC score
roc_auc_nshare = roc_auc_score(y_true, y_scores)

plt.figure()
plt.plot(fpr_kin0, tpr_kin0, color='lightskyblue', lw=5, label=f'kin0 ROC curve (area = {roc_auc_kin0:.5f})')
plt.plot(fpr_share, tpr_share, color='lightpink', lw=5, label=f'share bb ROC curve (area = {roc_auc_share:.5f})')
plt.plot(fpr_nshare, tpr_nshare, color='magenta', lw=5, label=f'non-share bb ROC curve (area = {roc_auc_nshare:.5f})')
plt.plot([0, 1], [0, 1], color='gray', lw=5, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'Receiver Operating Characteristic (ROC) for model: {model}')
# plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
plt.savefig(f"AUROC_test_triVSnontri_bysplit_{model}.png", transparent=True)

for protein, df in zip(['brd4', 'hsa', 'seh'], [brd4_analysis, hsa_analysis, seh_analysis]):
    y_true = df[df['split_group'] == 'kin0']['binds'] # the true binary labels
    y_scores = df[df['split_group'] == 'kin0']['pred'] # the predicted binding (values between 0 and 1)

    # calculate false positive rate, true positive rate, and thresholds
    fpr_kin0, tpr_kin0, thresholds_kin0 = roc_curve(y_true, y_scores)

    # calculate the AUROC score
    roc_auc_kin0 = roc_auc_score(y_true, y_scores)

    y_true = df[df['split_group'] == 'share']['binds'] # the true binary labels
    y_scores =  df[df['split_group'] == 'share']['pred'] # the predicted binding (values between 0 and 1)

    # calculate false positive rate, true positive rate, and thresholds
    fpr_share, tpr_share, thresholds_share = roc_curve(y_true, y_scores)

    # calculate the AUROC score
    roc_auc_share = roc_auc_score(y_true, y_scores)

    y_true = df[df['split_group'] == 'non_share']['binds'] # the true binary labels
    y_scores = df[df['split_group'] == 'non_share']['pred'] # the predicted binding (values between 0 and 1)

    # calculate false positive rate, true positive rate, and thresholds
    fpr_nshare, tpr_nshare, thresholds_nshare = roc_curve(y_true, y_scores)

    # calculate the AUROC score
    roc_auc_nshare = roc_auc_score(y_true, y_scores)

    plt.figure()
    plt.plot(fpr_kin0, tpr_kin0, color='lightskyblue', lw=5, label=f'kin0 ROC curve (area = {roc_auc_kin0:.5f})')
    plt.plot(fpr_share, tpr_share, color='lightpink', lw=5, label=f'share bb ROC curve (area = {roc_auc_share:.5f})')
    plt.plot(fpr_nshare, tpr_nshare, color='magenta', lw=5, label=f'non-share bb ROC curve (area = {roc_auc_nshare:.5f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=5, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic (ROC) for protein: {protein} and model: {model}')
    # plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
    plt.savefig(f"AUROC_test_triVSnontri_bysplit_{model}_{protein}.png", transparent=True)
    


####### Calculating and plotting precision recall curve for entire dataset, then by protein ######
y_true = analysis_df[analysis_df['split_group'] == 'kin0']['binds'] # the true binary labels
y_scores =  analysis_df[analysis_df['split_group'] == 'kin0']['pred'] # the predicted binding (values between 0 and 1)

# calculate the baseline (fraction of positive examples in the dataset)
baseline_kin0 = len(analysis_df[(analysis_df['split_group'] == 'kin0') & (analysis_df['binds'] == 1)]) / len(analysis_df[analysis_df['split_group'] == 'kin0'])

# calculate precision, recall, and thresholds
precision_kin0, recall_kin0, thresholds_kin0 = precision_recall_curve(y_true, y_scores)

# calculate the average precision score
ps_kin0 = average_precision_score(y_true, y_scores)

y_true = analysis_df[analysis_df['split_group'] == 'share']['binds'] # the true binary labels
y_scores =  analysis_df[analysis_df['split_group'] == 'share']['pred'] # the predicted binding (values between 0 and 1)

# calculate the baseline (fraction of positive examples in the dataset)
baseline_share = len(analysis_df[(analysis_df['split_group'] == 'share') & (analysis_df['binds'] == 1)]) / len(analysis_df[analysis_df['split_group'] == 'share'])

# calculate precision, recall, and thresholds
precision_share, recall_share, thresholds_kin0 = precision_recall_curve(y_true, y_scores)

# calculate the average precision score
ps_share = average_precision_score(y_true, y_scores)

y_true = analysis_df[analysis_df['split_group'] == 'non_share']['binds'] # the true binary labels
y_scores =  analysis_df[analysis_df['split_group'] == 'non_share']['pred'] # the predicted binding (values between 0 and 1)

# calculate the baseline (fraction of positive examples in the dataset)
baseline_nshare = len(analysis_df[(analysis_df['split_group'] == 'non_share') & (analysis_df['binds'] == 1)]) / len(analysis_df[analysis_df['split_group'] == 'non_share'])

# calculate precision, recall, and thresholds
precision_nshare, recall_nshare, thresholds_nshare = precision_recall_curve(y_true, y_scores)

# calculate the average precision score
ps_nshare = average_precision_score(y_true, y_scores)

plt.figure()
plt.plot(recall_kin0, precision_kin0, color='lightskyblue', lw=5, label=f'kin0 precision recall curve (AP = {ps_kin0:.5f})')
plt.plot(recall_share, precision_share, color='lightpink', lw=5, label=f'share bb precision recall curve (AP = {ps_share:.5f})')
plt.plot(recall_nshare, precision_nshare, color='magenta', lw=5, label=f'non-share bb precision recall curve (AP = {ps_nshare:.5f})')
plt.hlines(y=baseline_kin0, xmin=0.0, xmax=1.0, color='lightgray', lw=5, linestyle='--', label=f'kin0 baseline (AP = {baseline_kin0:.5f})')
plt.hlines(y=baseline_share, xmin=0.0, xmax=1.0, color='gray', lw=5, linestyle='--', label=f'share bb baseline (AP = {baseline_share:.5f})')
plt.hlines(y=baseline_nshare, xmin=0.0, xmax=1.0, color='darkgray', lw=5, linestyle='--', label=f'non-share bb baseline (AP = {baseline_nshare:.5f})')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision Recall Curve for model: {model}')
#plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
plt.savefig(f"PrecisionRecall_test_triVSnontri_{model}.png", transparent=True)


for protein, df in zip(['brd4', 'hsa', 'seh'], [brd4_analysis, hsa_analysis, seh_analysis]):
    y_true = df[df['split_group'] == 'kin0']['binds'] # the true binary labels
    y_scores = df[df['split_group'] == 'kin0']['pred'] # the predicted binding (values between 0 and 1)

    # calculate the baseline (fraction of positive examples in the dataset)
    baseline_kin0 = len(df[(df['split_group'] == 'kin0') & (df['binds'] == 1)]) / len(df[df['split_group'] == 'kin0'])

    # calculate precision, recall, and thresholds
    precision_kin0, recall_kin0, thresholds_kin0 = precision_recall_curve(y_true, y_scores)

    # calculate the average precision score
    ps_kin0 = average_precision_score(y_true, y_scores)

    y_true = df[df['split_group'] == 'share']['binds'] # the true binary labels
    y_scores = df[df['split_group'] == 'share']['pred'] # the predicted binding (values between 0 and 1)

    # calculate the baseline (fraction of positive examples in the dataset)
    baseline_share = len(df[(df['split_group'] == 'share') & (df['binds'] == 1)]) / len(df[df['split_group'] == 'share'])

    # calculate precision, recall, and thresholds
    precision_share, recall_share, thresholds_kin0 = precision_recall_curve(y_true, y_scores)

    # calculate the average precision score
    ps_share = average_precision_score(y_true, y_scores)

    y_true = df[df['split_group'] == 'non_share']['binds'] # the true binary labels
    y_scores = df[df['split_group'] == 'non_share']['pred'] # the predicted binding (values between 0 and 1)

    # calculate the baseline (fraction of positive examples in the dataset)
    baseline_nshare = len(df[(df['split_group'] == 'non_share') & (df['binds'] == 1)]) / len(df[df['split_group'] == 'non_share'])

    # calculate precision, recall, and thresholds
    precision_nshare, recall_nshare, thresholds_nshare = precision_recall_curve(y_true, y_scores)

    # calculate the average precision score
    ps_nshare = average_precision_score(y_true, y_scores)

    plt.figure()
    plt.plot(recall_kin0, precision_kin0, color='lightskyblue', lw=5, label=f'kin0 precision recall curve (AP = {ps_kin0:.5f})')
    plt.plot(recall_share, precision_share, color='lightpink', lw=5, label=f'share bb precision recall curve (AP = {ps_share:.5f})')
    plt.plot(recall_nshare, precision_nshare, color='magenta', lw=5, label=f'non-share bb precision recall curve (AP = {ps_nshare:.5f})')
    plt.hlines(y=baseline_kin0, xmin=0.0, xmax=1.0, color='lightgray', lw=5, linestyle='--', label=f'kin0 baseline (AP = {baseline_kin0:.5f})')
    plt.hlines(y=baseline_share, xmin=0.0, xmax=1.0, color='gray', lw=5, linestyle='--', label=f'share bb baseline (AP = {baseline_share:.5f})')
    plt.hlines(y=baseline_nshare, xmin=0.0, xmax=1.0, color='darkgray', lw=5, linestyle='--', label=f'non-share bb baseline (AP = {baseline_nshare:.5f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision Recall Curve for model protein: {protein} and model: {model}')
    # plt.legend(loc="lower right", fancybox=True, framealpha=1.0)
    plt.savefig(f"PrecisionRecall_test_triVSnontri_{model}_{protein}.png", transparent=True)