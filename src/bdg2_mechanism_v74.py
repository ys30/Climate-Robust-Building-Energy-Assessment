"""v7.4 out-of-sample residual adjustment on frozen BDG2 five-model cohort.
Calendar and weather proxies, not identified causal drivers or verified academic calendars.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS
from src.mechanism import design,residualize

def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    f=pd.read_csv(d/'frozen/hourly_residuals.csv.gz',usecols=['timestamp','building_id','site_id','model','residual'])
    f.timestamp=pd.to_datetime(f.timestamp);f['day']=f.timestamp.dt.normalize()
    assert not f.duplicated(['timestamp','building_id','model']).any()
    f.residual=f.residual.where(np.isfinite(f.residual))
    q=f.groupby(['building_id','site_id','model','day']).residual.agg(['sum','count']).reset_index()
    q['e']=q['sum'].where(q['count'].eq(24))
    scales=pd.read_csv(d/'frozen/training_scales.csv').set_index('building_id').scale
    w=pd.read_csv(d/'weather.csv',usecols=['timestamp','site_id','airTemperature'])
    w.timestamp=pd.to_datetime(w.timestamp);w['day']=w.timestamp.dt.normalize()
    w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce')
    w.airTemperature=w.airTemperature.where(w.airTemperature.between(-90,60))
    dates=pd.date_range('2017-01-01','2017-12-31')
    sites=q[['building_id','site_id']].drop_duplicates().set_index('building_id').site_id
    assert sites.index.is_unique
    bs=sorted(sites.index)
    p=q.pivot(index='day',columns=['building_id','model'],values='e').reindex(dates)
    x=np.stack([p.loc[:,[(b,m) for b in bs]].to_numpy(float) for m in MODELS])/scales.reindex(bs).to_numpy()
    wg=pd.read_csv(d/'groups/weather_groups.csv').set_index('site_id').weather_series_sha256
    features={}
    for s in sorted(sites.unique()):
        z=w[w.site_id.eq(s)].groupby('day').airTemperature.agg(['mean','count'])
        temp=z['mean'].where(z['count']>=20).reindex(dates)
        features[s]=design(dates,temp)
    rows=[];coverage=[]
    # Per-building adjustment learned on H1 only, tested on H2.
    # Matched original support across all five models and all adjustment types.
    for direction in ['H1_to_H2','H2_to_H1']:
        adjusted={a:np.full_like(x,np.nan) for a in ['intercept','calendar','weather','joint']}
        for i,b in enumerate(bs):
            ds=features[sites.loc[b]]
            valid=np.isfinite(x[:,:,i]).all(axis=0)&np.isfinite(ds['joint']).all(axis=1)
            first=dates.month<=6
            train=valid&(first if direction=='H1_to_H2' else ~first)
            test=valid&(~first if direction=='H1_to_H2' else first)
            coverage.append(dict(building_id=b,site_id=sites.loc[b],direction=direction,train_days=int(train.sum()),test_days=int(test.sum()),eligible=bool(min(train.sum(),test.sum())>=60)))
            if min(train.sum(),test.sum())<60:continue
            y=x[:,:,i].T
            for name,a in ds.items():adjusted[name][:,test,i]=residualize(y,a,train,test).T
        ss=sites.reindex(bs).to_numpy();gg=wg.reindex(ss).to_numpy()
        for i in range(len(bs)):
            for j in range(i+1,len(bs)):
                valid=np.isfinite(adjusted['joint'][:,:,[i,j]]).all(axis=(0,2))
                if valid.sum()<60:continue
                typ='within_site' if ss[i]==ss[j] else ('shared_weather' if gg[i]==gg[j] else 'distinct_weather')
                label=';'.join(sorted((ss[i],ss[j])))
                for k,m in enumerate(MODELS):
                    vals=[]
                    for name,y in adjusted.items():
                        z=y[k][:,[i,j]][valid]
                        c=np.cov(z,rowvar=False,ddof=1)
                        if not np.isfinite(c).all() or np.min(np.diag(c))<=0:break
                        vals.append(dict(direction=direction,model=m,kind=typ,site_pair=label,building1=bs[i],building2=bs[j],days=int(valid.sum()),adjustment=name,rho=c[0,1]/np.sqrt(c[0,0]*c[1,1]),cross_covariance=2*c[0,1],vif=c.sum()/np.trace(c),joint_variance=c.sum(),independent_variance=np.trace(c)))
                    if len(vals)==4:rows.extend(vals)
    pd.DataFrame(coverage).to_csv(o/'mechanism_coverage.csv',index=False)
    f=pd.DataFrame(rows)
    if f.empty:raise RuntimeError('No eligible pair comparisons')
    f.to_csv(o/'mechanism_pairs.csv.gz',index=False)
    keys=['direction','model','kind','site_pair','building1','building2']
    metrics=['rho','cross_covariance','vif','joint_variance','independent_variance']
    z=f.pivot(index=keys,columns='adjustment',values=metrics)
    out=[]
    for name in ['calendar','weather','joint']:
        t=z.xs(name,axis=1,level=1)-z.xs('intercept',axis=1,level=1)
        t=t.reset_index();t['adjustment']=name;out.append(t)
    c=pd.concat(out,ignore_index=True)
    k=['direction','model','kind','adjustment']
    s=c.groupby(k+['site_pair'])[metrics].median().reset_index()
    s.to_csv(o/'mechanism_strata.csv',index=False)
    t=s.groupby(k).agg(site_pairs=('site_pair','nunique'),**{v:(v,'median') for v in metrics}).reset_index()
    t=t.merge(c.groupby(k).size().rename('pairs').reset_index(),on=k)
    t.to_csv(o/'mechanism_contrasts.csv',index=False)
    print(t.query("direction=='H1_to_H2' and adjustment=='joint'")[k+['site_pairs','pairs','rho','cross_covariance','vif']].to_string(index=False))
    print('Records',len(f),'buildings',len(bs),'note: negative contrast denotes reduction; conditional descriptive site-pair medians; reverse split retrospective.')
if __name__=='__main__':main()
