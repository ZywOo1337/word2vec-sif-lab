from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parent/'research/results'
metrics=pd.read_csv(r/'sts_cluster_metrics.csv');grid=pd.read_csv(r/'sensitivity_dev.csv').pivot(index='k',columns='a',values='spearman')
names=['Average','Average+PC','SIF Weighted','Full SIF'];colors=['#8a98a4','#5a7591','#c28b47','#167e85']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
fig,axes=plt.subplots(1,2,figsize=(10.8,3.8),layout='constrained')
for j,(name,col) in enumerate(zip(names,colors)):
    z=metrics[metrics.method==name].iloc[0]
    axes[0].errorbar(z.spearman,j,xerr=np.array([[z.spearman-z.spearman_lo],[z.spearman_hi-z.spearman]]),fmt='o',color=col,capsize=3)
axes[0].set_yticks(range(4),names);axes[0].invert_yaxis();axes[0].set(xlabel='Spearman correlation (95% cluster bootstrap CI)',title='(a) STS Benchmark test: n = 1,379');axes[0].grid(axis='x',alpha=.18)
im=axes[1].imshow(grid.to_numpy(),aspect='auto',cmap='YlGnBu',vmin=.58,vmax=.72)
for i in range(4):
    for j in range(7):axes[1].text(j,i,f'{grid.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if grid.iloc[i,j]>.67 else 'black')
axes[1].set_xticks(range(7),['1e-5','3e-5','1e-4','3e-4','1e-3','3e-3','1e-2'],rotation=40);axes[1].set_yticks(range(4),range(4));axes[1].set(xlabel='Smoothing parameter a',ylabel='Removed directions k',title='(b) Development set only: n = 1,500');fig.colorbar(im,ax=axes[1],label='Spearman correlation',shrink=.85)
fig.savefig(r/'fig_sts_ablation_sensitivity.png',dpi=300);plt.close(fig)
print('Cluster confidence interval figure updated')
