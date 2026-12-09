"""BPA 2024 section 5.5.2 inspired absolute uncertainty, RSS across buildings.
M0/M1 linear model only. Baseline fit residuals, no report residual tuning.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from src.baseline import predict,features
def halfwidth(cv,n,p,rho,m,energy,level):
    ne=n*(1-rho)/(1+rho)
    if not (n>p and ne>1 and m>0 and energy>0 and 0<=rho<1):raise ValueError('Invalid FSU support')
    return 1.26*t.ppf((1+level)/2,n-p)*cv*energy*np.sqrt(n/ne*(1+2/ne)/m)
def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    meters=pd.read_csv(d/'electricity.csv');w=pd.read_csv(d/'weather.csv')
    meters.timestamp=pd.to_datetime(meters.timestamp);w.timestamp=pd.to_datetime(w.timestamp)
    w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce')
    cohort=pd.read_csv(d/'frozen/opendsm_status.csv').query("status=='success'")
    frozen=pd.read_csv(d/'frozen/hourly_residuals.csv.gz')
    frozen.timestamp=pd.to_datetime(frozen.timestamp)
    models=['M0_weekly_profile','M1_TOWT_like']
    pars=[];status=[]
    for b in cohort.itertuples():
        try:
            y=meters[['timestamp',b.building_id]].rename(columns={b.building_id:'load'}).merge(w.loc[w.site_id.eq(b.site_id),['timestamp','airTemperature']],on='timestamp',validate='one_to_one')
            y.load=pd.to_numeric(y.load,errors='coerce')
            tr=y[y.timestamp.dt.year.eq(2016)&np.isfinite(y.load)&y.load.gt(0)&y.airTemperature.between(-90,60)].sort_values('timestamp')
            preds=predict(tr,tr);n=len(tr);mean=tr.load.mean()
            rank0=tr.timestamp.dt.dayofweek.mul(24).add(tr.timestamp.dt.hour).nunique()
            X=features(tr.timestamp,tr.airTemperature)
            sv=np.linalg.svd(X,compute_uv=False);rank1=int((sv>sv.max()*1e-10).sum())
            adjacent=tr.timestamp.diff().eq(pd.Timedelta(hours=1)).to_numpy()[1:]
            rr=[]
            for model,p in zip(models,[rank0,rank1]):
                e=preds[model]-tr.load.to_numpy()
                rho=abs(np.corrcoef(e[:-1][adjacent],e[1:][adjacent])[0,1])
                cv=np.sqrt(np.sum(e**2)/(n-p))/mean
                if not np.isfinite([rho,cv]).all():raise ValueError('Invalid baseline statistics')
                halfwidth(cv,n,p,rho,720,mean*720,.9)
                rr.append(dict(building_id=b.building_id,model=model,n=n,p=p,rho=rho,cv=cv,adjacent_pairs=int(adjacent.sum()),mean_load=mean,n_effective=n*(1-rho)/(1+rho)))
            pars.extend(rr);status.append(dict(building_id=b.building_id,success=True,error=''))
        except Exception as e:status.append(dict(building_id=b.building_id,success=False,error=str(e)))
    pd.DataFrame(status).to_csv(o/'fsu_status.csv',index=False)
    p=pd.DataFrame(pars);p.to_csv(o/'fsu_parameters.csv',index=False)
    if p.empty:raise RuntimeError('No valid fits')
    # Match original rolling evaluation exactly; U4 uses 2016 only.
    windows=pd.read_csv(d/'cal/rolling_windows.csv')
    windows=windows[windows.model.isin(models)].copy()
    scales=pd.read_csv(d/'frozen/training_scales.csv').set_index('building_id').scale
    f=frozen[frozen.model.isin(models)].copy();f['day']=f.timestamp.dt.normalize()
    q=f.groupby(['building_id','model','day']).agg(energy=('prediction','sum'),residual=('residual','sum'),count=('residual','count')).reset_index()
    q=q[q['count'].eq(24)]
    panels={(b,m):g.set_index('day') for (b,m),g in q.groupby(['building_id','model'])}
    pp=p.set_index(['building_id','model']);rows=[];excluded=[]
    keys=['site_id','subset','model','level','block','start','n']
    for key,g in windows.groupby(keys):
        site,sub,model,level,block,start,n=key
        dates=pd.date_range(pd.Timestamp('2017-01-01')+pd.Timedelta(days=int(start)),periods=30)
        try:
            hh=[];actual=[]
            for b in sub.split(';'):
                z=panels[b,model].reindex(dates)
                if not np.isfinite(z[['energy','residual']]).all().all():raise ValueError('Incomplete report')
                a=pp.loc[b,model]
                h=halfwidth(a.cv,a.n,a.p,a.rho,720,z.energy.sum(),level)
                hh.append(h/scales.loc[b]);actual.append(z.residual.sum()/scales.loc[b])
            error=sum(actual)/n;half=np.linalg.norm(hh)/n
            assert np.allclose(g.error,error,rtol=1e-7,atol=1e-8)
            row=dict(zip(keys,key));row.update(method='U4_BPA_RSS',covered=int(abs(error)<=half),width=2*half,interval_score=2*half+2/(1-level)*max(abs(error)-half,0),error=error,lo=-half,hi=half)
            rows.append(row)
        except (KeyError,ValueError) as e:excluded.append(dict(zip(keys,key),reason=str(e)))
    z=pd.DataFrame(rows);pd.DataFrame(excluded).to_csv(o/'fsu_exclusions.csv',index=False)
    if z.empty:raise RuntimeError('No matched FSU windows')
    z.to_csv(o/'fsu_windows.csv',index=False)
    f=pd.concat([windows.merge(z[keys],on=keys,validate='many_to_one'),z],ignore_index=True)
    k=['model','level','block','n','method'];v=['covered','width','interval_score']
    s=f.groupby(k+['site_id'])[v].mean().reset_index().groupby(k).agg(sites=('site_id','nunique'),**{m:(m,'mean') for m in v}).reset_index()
    s=s.merge(f.groupby(k).size().rename('records').reset_index(),on=k)
    s.to_csv(o/'fsu_comparison.csv',index=False)
    print(s.query("level==0.9 and block==7 and n==5").to_string(index=False))
    print('Valid buildings',p.building_id.nunique(),'matched windows',len(z),'excluded',len(excluded))
if __name__=='__main__':main()
