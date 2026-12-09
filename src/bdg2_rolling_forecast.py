"""Compare baseline-only covariance forecasts with independent 2017 pseudo-report outcomes.
Conditional matched cohort; no 2017 fitting or outcome-based tuning.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS
MODELS=[m for m in MODELS if m!='M2_OpenDSM']
def blocks(x,h,stride):
    return np.array([x[i:i+h].sum(axis=0) for i in range(0,len(x)-h+1,stride) if np.isfinite(x[i:i+h]).all()])
def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    a=pd.read_csv(d/'cv/baseline_cv_daily.csv.gz')
    b=pd.read_csv(d/'bdg2/hourly_residuals.csv.gz',usecols=['timestamp','building_id','model','residual'])
    b['day']=pd.to_datetime(b.timestamp).dt.normalize()
    b.residual=b.residual.where(np.isfinite(b.residual))
    b=b.groupby(['day','building_id','model']).residual.agg(['sum','count']).reset_index()
    b['residual']=b['sum'].where(b['count'].eq(24))
    panels=[]
    for f,year in [(a,2016),(b,2017)]:
        f['day']=pd.to_datetime(f.day)
        panels.append(f.pivot(index='day',columns=['building_id','model'],values='residual').reindex(pd.date_range(f'{year}-01-01',f'{year}-12-31')))
    # Fixed subsets from baseline cohort metadata, independent of report outcomes.
    site=a[['building_id','site_id']].drop_duplicates().set_index('building_id').site_id
    assert site.index.is_unique
    groups=pd.read_csv(d/'weather/weather_groups.csv').set_index('site_id').weather_series_sha256
    ids=sorted(site.index);rng=np.random.default_rng(42);subsets=[]
    for n in [2,5,10,20]:
        for s in sorted(site.unique()):
            pool=site[site.eq(s)].index.to_numpy()
            if len(pool)>=n:
                for ix in sorted({tuple(sorted(rng.choice(pool,n,replace=False))) for _ in range(30)}):subsets.append(('within_site',ix))
        seen=set()
        for _ in range(1000):
            if len(seen)>=100:break
            ix=tuple(sorted(rng.choice(ids,n,replace=False)))
            if site.loc[list(ix)].nunique()<2 or ix in seen:continue
            seen.add(ix);subsets.append(('mixed_random',ix))
    scales=pd.read_csv(d/'bdg2/training_scales.csv').set_index('building_id').scale
    rows=[];coverage=[]
    for design,ix in subsets:
        n=len(ix);ss=site.loc[list(ix)];wgroups=groups.reindex(ss)
        for weighting,w,den in [('raw',np.ones(n),scales.loc[list(ix)].sum()),('normalized',1/scales.loc[list(ix)].to_numpy(),n)]:
            # Common day support across four models, separately for each year.
            xs=[np.stack([p.loc[:,[(i,m) for i in ix]].to_numpy(float) for m in MODELS]) for p in panels]
            valid=[np.isfinite(x).all(axis=(0,2)) for x in xs]
            if min(v.sum() for v in valid)<180:continue
            for stride in [30,14,7,1]:
                h=30
                for k,m in enumerate(MODELS):
                    z=[blocks(np.where(v[:,None],x[k]*w,np.nan),h,stride) for x,v in zip(xs,valid)]
                    coverage.append(dict(design=design,subset=';'.join(ix),n=n,model=m,weighting=weighting,horizon=h,stride=stride,baseline_windows=len(z[0]),report_windows=len(z[1])))
                    if min(len(t) for t in z)<5:continue
                    c,t=[np.cov(t,rowvar=False,ddof=1) for t in z]
                    iv=np.trace(c);tv=np.trace(t);joint=t.sum()
                    if min(iv,tv,joint,c.sum())<=0:continue
                    # Fixed shrinkage strengths, never selected on report outcomes.
                    for method,alpha in [('P0_independent',0.),('P1_full_covariance',1.),('P2_half_shrinkage',.5),('P3_quarter_shrinkage',.25)]:
                        pred=iv+alpha*(c.sum()-iv)
                        if pred<=0:continue
                        vf=pred/iv;actual=joint/tv
                        rows.append(dict(design=design,subset=';'.join(ix),site_set=';'.join(sorted(ss.unique())),n=n,model=m,weighting=weighting,horizon=h,stride=stride,method=method,baseline_windows=len(z[0]),report_windows=len(z[1]),predicted_vif=vf,actual_vif=actual,predicted_sd=np.sqrt(pred)/den,actual_sd=np.sqrt(joint)/den,abs_log_vif_error=abs(np.log(vf/actual)),abs_log_sd_error=abs(.5*np.log(pred/joint)),signed_log_sd_error=.5*np.log(pred/joint)))
    pd.DataFrame(coverage).to_csv(o/'window_coverage.csv',index=False)
    f=pd.DataFrame(rows)
    if f.empty:raise RuntimeError('No eligible evaluation portfolios')
    keys=['design','subset','n','model','weighting','horizon','stride']
    assert f.groupby(keys).method.nunique().eq(4).all()
    f.to_csv(o/'forecast_records.csv.gz',index=False)
    base=f[f.method.eq('P0_independent')][keys+['abs_log_vif_error','abs_log_sd_error']].rename(columns={'abs_log_vif_error':'p0_vif','abs_log_sd_error':'p0_sd'})
    f=f.merge(base,on=keys,validate='many_to_one')
    f['delta_vif_error']=f.abs_log_vif_error-f.p0_vif;f['delta_sd_error']=f.abs_log_sd_error-f.p0_sd
    f['beats_p0_sd']=f.delta_sd_error.lt(0)
    kk=['design','n','model','weighting','horizon','stride','method']
    vals=['predicted_vif','actual_vif','predicted_sd','actual_sd','abs_log_vif_error','abs_log_sd_error','signed_log_sd_error','delta_vif_error','delta_sd_error','beats_p0_sd']
    t=f.groupby(kk+['site_set'])[vals].median().reset_index()
    wins=f.groupby(kk+['site_set']).beats_p0_sd.mean().groupby(level=list(range(len(kk)))).mean().rename('equal_site_set_win_fraction').reset_index()
    s=t.groupby(kk).agg(site_sets=('site_set','nunique'),**{v:(v,'median') for v in vals}).reset_index()
    s=s.merge(f.groupby(kk).agg(subsets=('subset','nunique'),min_report_windows=('report_windows','min')).reset_index(),on=kk)
    s=s.merge(wins,on=kk,validate='one_to_one')
    s.to_csv(o/'forecast_summary.csv',index=False)
    print(s.query("weighting=='raw' and horizon==30 and n==5 and stride==7")[kk+['site_sets','subsets','delta_vif_error','delta_sd_error','beats_p0_sd']].to_string(index=False))
    print('Forecast rows',len(f),'unique portfolios',f.subset.nunique())
if __name__=='__main__':main()
