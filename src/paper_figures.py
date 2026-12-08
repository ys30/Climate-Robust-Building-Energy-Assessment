"""Publication figure candidates generated exclusively from frozen paper tables."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MODELS=['M0_weekly_profile','M1_TOWT_like','M2_OpenDSM','M3_GAM_like','M4_XGBoost']
LABELS=['Weekly','TOWT-like','OpenDSM','GAM-like','XGBoost']
COLORS=['#555555','#0072B2','#D55E00','#009E73','#CC79A7']
CELLS=[('BDG2','observed_fixed',2016,2017,'BDG2 2016–2017'),('ComStock','literal_clock',2012,2018,'ComStock 2012–2018'),('ComStock','literal_clock',2018,2012,'ComStock 2018–2012'),('ComStock','noleap_positional',2012,2018,'No-leap 2012–2018'),('ComStock','noleap_positional',2018,2012,'No-leap 2018–2012')]
def cell(f,c):
    d,p,t,y,_=c
    return f[(f.dataset==d)&(f.policy==p)&(f.train_year==t)&(f.test_year==y)]
def save(fig,o,name):
    for ext in ['pdf','png','svg']:
        fig.savefig(o/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    g2=pd.read_csv(d/'table_g2_balanced_vif.csv')
    g3=pd.read_csv(d/'table_g3_calibration.csv')
    g4=pd.read_csv(d/'table_g4_screening.csv')
    models=pd.read_csv(d/'table_comstock_models.csv')
    assert len(g2)==100 and len(g3)==20 and len(g4)==25 and len(models)==20
    fig,axs=plt.subplots(1,3,figsize=(10,3.4),sharey=True,layout='constrained')
    for ax,c in zip(axs,CELLS[:3]):
        z=cell(g2,c)
        for m,l,col in zip(MODELS,LABELS,COLORS):
            q=z[z.model==m].sort_values('n')
            assert list(q.n)==[2,5,10,20] and np.isfinite(q.estimate).all(), (c,m)
            ax.plot(q.n,q.estimate,marker='o',label=l,color=col,linewidth=1.4)
        ax.axhline(1,color='0.5',ls='--');ax.set_xticks([2,5,10,20]);ax.set_xlabel('Buildings per portfolio');ax.set_title(c[-1])
    axs[0].set_ylabel('Daily variance inflation factor')
    axs[-1].legend(fontsize=7,loc='upper left')
    save(fig,o,'fig1_balanced_scaling')
    fig,axs=plt.subplots(1,3,figsize=(10,3.6),sharey=True,layout='constrained')
    for ax,c in zip(axs,CELLS[:3]):
        q=cell(g2,c).query('n==20').set_index('model').reindex(MODELS)
        assert np.isfinite(q[['estimate','lo','hi']]).all().all(), c
        for i,(m,col) in enumerate(zip(MODELS,COLORS)):
            z=q.loc[m];ax.errorbar(z.estimate,i,xerr=[[z.estimate-z.lo],[z.hi-z.estimate]],fmt='o',color=col,capsize=3)
        ax.axvline(1,color='0.5',ls='--');ax.set_title(c[-1]);ax.set_xlabel('Daily VIF')
    axs[0].set_yticks(range(5),LABELS);axs[0].invert_yaxis()
    save(fig,o,'fig2_cluster_intervals')
    fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,metric,title in zip(axs,['cvrmse','abs_error'],['Hourly CVRMSE','Absolute cumulative error']):
        q=models[models.policy.eq('literal_clock')].pivot(index='model',columns='train_year',values=metric).reindex(MODELS)*100
        q.plot.bar(ax=ax,color=['#0072B2','#D55E00'],rot=25)
        ax.set_xticklabels(LABELS);ax.set_ylabel(title+' (%)');ax.set_xlabel('');ax.legend(title='Training year',fontsize=7)
    save(fig,o,'fig3_model_accuracy')
    fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,metric,title in zip(axs,['covered','interval_score'],['Empirical coverage','Interval score']):
        q=g3.pivot(index='model',columns='method',values=metric).reindex(MODELS)
        if metric=='covered':q=q*100
        q.plot.bar(ax=ax,rot=25);ax.set_xticklabels(LABELS);ax.set_xlabel('');ax.set_ylabel(title+(' (%)' if metric=='covered' else ''));ax.legend(fontsize=6,title='')
        if metric=='covered':ax.axhline(90,color='0.4',ls='--')
    save(fig,o,'fig4_calibration')
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    x=np.arange(5)
    for i,c in enumerate(CELLS):
        screen_cell=(c[0],'observed',*c[2:]) if c[0]=='BDG2' else c
        z=cell(g4,screen_cell)
        assert len(z)==5 and set(z.model)==set(MODELS), f'Incomplete screening cell: {screen_cell}'
        q=z.set_index('model').reindex(MODELS)
        assert np.isfinite(q.delta_same_sites).all(), f'Nonfinite screening values: {screen_cell}'
        ax.bar(x+(i-2)*.15,q.delta_same_sites*100,width=.14,label=c[-1])
    ax.axhline(0,color='0.4');ax.set_xticks(x,LABELS);ax.set_ylabel('Accepted minus baseline error rate (pp)');ax.legend(fontsize=7,ncol=2)
    save(fig,o,'fig5_screening_sensitivity')
    fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,year in zip(axs,[2012,2018]):
        q=models[models.train_year.eq(year)].pivot(index='model',columns='policy',values='cvrmse').reindex(MODELS)*100
        q.plot.bar(ax=ax,color=['#0072B2','#D55E00'],rot=25);ax.set_xticklabels(LABELS);ax.set_xlabel('');ax.set_ylabel('CVRMSE (%)');ax.set_title(f'Training year {year}');ax.legend(fontsize=7,title='')
    save(fig,o,'figS1_calendar_sensitivity')
    print(json.dumps(dict(figures=6,files=len(list(o.iterdir())),note='Candidate figures from frozen tables; visual and manuscript review pending.')))
if __name__=='__main__':main()
