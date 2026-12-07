"""Reviewer-requested daily portfolio SD comparison from frozen tables."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.paper_figures import MODELS,LABELS,CELLS,cell,save

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(Path(a.data)/'table_S3_absolute_sd_and_vif.csv')
    f=f[f.weighting.eq('normalized')]
    assert len(f)==25
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axs=plt.subplots(1,3,figsize=(10,3.6),sharey=True,layout='constrained')
    for ax,c in zip(axs,CELLS[:3]):
        q=cell(f,c).set_index('model').reindex(MODELS)
        x=np.arange(5)
        ax.bar(x-.18,q.independent_sd_pct,.36,label='Independence reference',color='#9e9e9e')
        ax.bar(x+.18,q.portfolio_sd_pct,.36,label='Synchronized',color='#0072B2')
        ax.set_xticks(x,LABELS,rotation=30,ha='right');ax.set_title(c[-1])
    axs[0].set_ylabel('Relative daily portfolio SD (%)')
    axs[-1].legend(fontsize=7)
    save(fig,o,'fig6_absolute_risk')
    fig,axs=plt.subplots(1,2,figsize=(8,3.5),sharey=True,layout='constrained')
    for ax,y in zip(axs,[2012,2018]):
        q=f[(f.dataset=='ComStock')&(f.train_year==y)].pivot(index='model',columns='policy',values='portfolio_sd_pct').reindex(MODELS)
        q.plot.bar(ax=ax,color=['#0072B2','#D55E00'],rot=25)
        ax.set_xticklabels(LABELS,rotation=25,ha='right');ax.set_xlabel('');ax.set_title(f'Training year {y}');ax.legend(fontsize=7,title='')
    axs[0].set_ylabel('Relative daily portfolio SD (%)')
    save(fig,o,'figS2_absolute_risk_calendar')
    print(json.dumps(dict(figures=2,files=len(list(o.iterdir())),note='Separate descriptive medians, not paired superiority or savings confidence intervals. Visual review pending.')))
if __name__=='__main__':main()
