"""Scientific plots from verified revision artifacts; no manuscript content.
Export plot-level source tables and input hashes for local publication layout.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.paper_figures import save,MODELS,LABELS,COLORS,CELLS,cell

def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    manifest=[]
    def read(path):
        p=d/path;manifest.append(dict(path=str(path),sha256=hashlib.sha256(p.read_bytes()).hexdigest()));return pd.read_csv(p)
    q=read('spatial/date_block_contrasts.csv')
    # Resolve explicit column names used by the inference producer.
    def pick(frame,*options):
        for k in options:
            if k in frame:return k
        raise ValueError(f'Missing {options}; available {list(frame.columns)}')
    block=pick(q,'block','block_days')
    delta=pick(q,'delta','contrast','difference','within_minus_distinct')
    lo=pick(q,'lo','ci_lo','lower');hi=pick(q,'hi','ci_hi','upper')
    z=q[q[block].eq(14)].set_index('model').reindex(MODELS)
    assert len(z)==5 and np.isfinite(z[[delta,lo,hi]]).all().all()
    fig,ax=plt.subplots(figsize=(6,3.4),layout='constrained')
    for i,(m,col) in enumerate(zip(MODELS,COLORS)):
        a=z.loc[m];ax.errorbar(a[delta],i,xerr=[[a[delta]-a[lo]],[a[hi]-a[delta]]],fmt='o',color=col,capsize=4)
    ax.axvline(0,color='0.5',ls='--');ax.set_yticks(range(5),LABELS);ax.invert_yaxis()
    ax.set_xlabel('Within-site minus distinct-weather between-site correlation')
    ax.set_title('Fixed cohort; 14-day conditional bootstrap')
    z.to_csv(o/'spatial_plot_data.csv');save(fig,o,'spatial_dependence')
    z=read('frozen/table_g2_balanced_vif.csv')
    fig,axs=plt.subplots(1,3,figsize=(10,3.5),sharey=True,layout='constrained')
    for ax,c in zip(axs,CELLS[:3]):
        for m,l,col in zip(MODELS,LABELS,COLORS):
            a=cell(z,c).query('model==@m').sort_values('n')
            assert list(a.n)==[2,5,10,20]
            ax.plot(a.n,a.estimate,marker='o',color=col,label=l)
        ax.axhline(1,color='0.5',ls='--');ax.set_xticks([2,5,10,20]);ax.set_xlabel('Buildings');ax.set_title(c[-1]+'\n'+('5 weather groups' if c[0]=='BDG2' else '10 weather groups'))
    axs[0].set_ylabel('Normalized daily VIF');axs[-1].legend(fontsize=7)
    z.to_csv(o/'scaling_plot_data.csv',index=False);save(fig,o,'portfolio_scaling')
    z=read('risk/table_S3_absolute_sd_and_vif.csv').query("weighting=='normalized'")
    fig,axs=plt.subplots(1,3,figsize=(10,3.6),sharey=True,layout='constrained')
    for ax,c in zip(axs,CELLS[:3]):
        a=cell(z,c).set_index('model').reindex(MODELS);assert np.isfinite(a[['portfolio_sd_pct','independent_sd_pct']]).all().all()
        ax.bar(np.arange(5)-.18,a.portfolio_sd_pct,.36,label='Joint');ax.bar(np.arange(5)+.18,a.independent_sd_pct,.36,label='Independent reference')
        ax.set_xticks(range(5),['M0','M1','M2','M3','M4']);ax.set_title(c[-1])
    axs[0].set_ylabel('Daily SD (% of training daily energy)');axs[-1].legend(fontsize=7)
    z.to_csv(o/'absolute_risk_plot_data.csv',index=False);save(fig,o,'absolute_daily_risk')
    z=read('interval/baseline_interval_summary.csv').query('n==5 and level==0.9 and block==7')
    methods=['B0_iid','B1_independent','B2_synchronous','U4_BPA_RSS'];assert len(z)==8 and z.sites.eq(9).all()
    fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,metric,title in zip(axs,['covered','interval_score'],['Coverage (%)','Interval score']):
        a=z.pivot(index='method',columns='model',values=metric).reindex(methods)
        if metric=='covered':a*=100
        a.plot.bar(ax=ax,rot=0,color=COLORS[:2]);ax.set_xticklabels(['B0','B1','B2','U4']);ax.set_xlabel('');ax.set_ylabel(title);ax.legend(['M0','M1'])
        if metric=='covered':ax.axhline(90,color='0.4',ls='--');ax.set_ylim(0,100)
    z.to_csv(o/'baseline_interval_plot_data.csv',index=False);save(fig,o,'baseline_interval_comparison')
    z=read('forecast/forecast_summary.csv').query("weighting=='raw' and horizon==30 and n==5 and stride==7")
    fig,axs=plt.subplots(1,2,figsize=(8,3.8),sharey=True,layout='constrained')
    ms=[m for m in MODELS if m!='M2_OpenDSM'];methods=['P1_full_covariance','P2_half_shrinkage','P3_quarter_shrinkage']
    for ax,design in zip(axs,['within_site','mixed_random']):
        a=z[z.design.eq(design)].pivot(index='model',columns='method',values='delta_sd_error').reindex(index=ms,columns=methods)
        assert np.isfinite(a).all().all()
        a.plot.bar(ax=ax,rot=0,color=['#0072B2','#D55E00','#009E73']);handles=list(ax.containers);assert len(handles)==3;ax.set_xticklabels(['M0','M1','M3','M4']);ax.set_xlabel('');ax.axhline(0,color='0.4',label='_nolegend_')
        ax.set_title(design.replace('_',' '));ax.legend(handles,['Full','0.5 off-diagonal','0.25 off-diagonal'],fontsize=7)
    axs[0].set_ylabel('Change in absolute log SD error vs diagonal')
    z.to_csv(o/'transfer_plot_data.csv',index=False);save(fig,o,'temporal_transfer')
    z=read('calendar/paired_portfolio_contrasts.csv').query("n==20 and weighting=='raw' and horizon==1 and test_year==2018")
    fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,metric,title in zip(axs,['vif','portfolio_sd'],['Change in VIF','Change in normalized daily SD']):
        a=z.pivot(index='model',columns='policy',values=metric).reindex(ms);assert np.isfinite(a).all().all()
        a=a.reindex(columns=['literal_clock','noleap_positional']);a.plot.bar(ax=ax,rot=0,color=['#0072B2','#D55E00']);handles=list(ax.containers);assert len(handles)==2;ax.set_xticklabels(['M0','M1','M3','M4']);ax.set_xlabel('');ax.set_ylabel(title);ax.axhline(0,color='0.4',label='_nolegend_');ax.legend(handles,['Literal','No-leap'],fontsize=8)
    z.to_csv(o/'calendar_plot_data.csv',index=False);save(fig,o,'matched_calendar_sensitivity')
    pd.DataFrame(manifest).to_csv(o/'figure_input_hashes.csv',index=False)
    print('Six scientific plots; 18 image files; six plot source tables and input hashes.')
if __name__=='__main__':main()
