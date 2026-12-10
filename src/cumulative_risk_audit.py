"""Frozen portfolio design-effect and cumulative-risk audit; no model refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hashlib

def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    manifest=[]; summaries=[]; support=[]
    for dataset,path,group,extra in [
        ('BDG2','bdg2/cross_site_portfolios.csv.gz','site_set',['design']),
        ('ComStock','comstock/portfolio.csv.gz','county',['policy','train_year','test_year'])]:
        p=d/path
        manifest.append(dict(dataset=dataset,file=path,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        f=pd.read_csv(p)
        f=f[f.horizon.isin([1,7,30])].copy()
        keys=extra+['n','model','weighting','horizon']
        assert not f.duplicated(keys+[group,'subset']).any()
        assert (f.independent_variance>0).all()
        assert np.allclose(f.vif,f.joint_variance/f.independent_variance,rtol=1e-10,atol=1e-10)
        f['equal_variance_vif']=1+(f.n-1)*f.rho_mean
        f['equal_variance_error']=f.equal_variance_vif-f.vif
        f['abs_equal_variance_error']=f.equal_variance_error.abs()
        f['cross_covariance_ratio']=f.vif-1
        f['sd_ratio']=np.sqrt(f.vif.clip(lower=0))
        # Per-record implied independent SD, not ratio of separately aggregated medians.
        if 'independent_sd' not in f:
            f['independent_sd']=f.portfolio_sd/f.sd_ratio.where(f.sd_ratio>0)
        f['portfolio_sd_per_day']=f.portfolio_sd/f.horizon
        f['independent_sd_per_day']=f.independent_sd/f.horizon
        vals=['vif','equal_variance_vif','equal_variance_error','abs_equal_variance_error','rho_mean','rho_weighted','rho_p10','rho_p90','cross_covariance_ratio','sd_ratio','portfolio_sd','independent_sd','portfolio_sd_per_day','independent_sd_per_day']
        t=f.groupby(keys+[group],dropna=False)[vals].median().reset_index()
        s=t.groupby(keys,dropna=False).agg(geographic_strata=(group,'nunique'),**{v:(v,'median') for v in vals}).reset_index()
        c=f.groupby(keys,dropna=False).agg(records=('subset','size'),subsets=('subset','nunique'),min_windows=('windows','min'),max_windows=('windows','max')).reset_index()
        s=s.merge(c,on=keys,validate='one_to_one')
        s.insert(0,'dataset',dataset);summaries.append(s)
        t.insert(0,'dataset',dataset);t.to_csv(o/f'{dataset}_strata.csv',index=False)
        # Coverage grid explicitly distinguishes unavailable cells from zero-valued estimates.
        dims=[sorted(f[k].unique()) for k in keys]
        grid=pd.MultiIndex.from_product(dims,names=keys).to_frame(index=False)
        grid=grid.merge(c,on=keys,how='left',validate='one_to_one')
        grid['supported']=grid.records.notna();grid.insert(0,'dataset',dataset);support.append(grid)
        print(dataset,'records',len(f),'maximum identity error',float((f.vif-f.joint_variance/f.independent_variance).abs().max()))
    s=pd.concat(summaries,ignore_index=True);s.to_csv(o/'cumulative_risk_summary.csv',index=False)
    pd.concat(support,ignore_index=True).to_csv(o/'support_grid.csv',index=False)
    pd.DataFrame(manifest).to_csv(o/'input_hashes.csv',index=False)
    z=s[(s.weighting=='raw')&(s.horizon==1)&(s.n.isin([2,5,10,20]))]
    fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,(dataset,g) in zip(axs,z.groupby('dataset')):
        if dataset=='BDG2':g=g[g.design=='within_site']
        else:g=g[(g.policy=='literal_clock')&(g.train_year==2018)&(g.test_year==2018)]
        for m,q in g.groupby('model'):
            ax.scatter(q.equal_variance_vif,q.vif,label=m.split('_')[0],s=24)
        lim=[min(0,ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])]
        ax.plot(lim,lim,'--',color='0.5',label='_nolegend_');ax.set(xlabel='Equal-variance approximation',ylabel='Empirical VIF',title=dataset);ax.legend()
    fig.savefig(o/'design_effect_approximation.png',dpi=300);fig.savefig(o/'design_effect_approximation.svg');plt.close(fig)
    print(s[(s.weighting=='raw')&(s.n==20)&(s.horizon==30)][['dataset','design','policy','train_year','test_year','model','vif','portfolio_sd_per_day','geographic_strata','subsets','min_windows']].to_string(index=False))
    print('Summary rows',len(s),'unsupported combinations explicitly recorded; descriptive strata medians, not independent replicates.')
if __name__=='__main__':main()
