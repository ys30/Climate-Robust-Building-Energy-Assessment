"""Aggregate matched half-year ComStock comparisons on common county support."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.comstock_sameyear_scaled import dependence,MODELS
def main():
    d=Path('shards');o=Path('results');o.mkdir(exist_ok=True)
    def read(name):return pd.concat([pd.read_csv(d/f'matched-{i}'/name) for i in range(8)],ignore_index=True)
    selected=read('selected.csv');status=read('status.csv');metrics=read('metrics.csv');f=read('daily.csv.gz');hashes=read('source_hashes.csv')
    assert selected.building_id.is_unique and status.building_id.is_unique
    assert set(selected.building_id)==set(status.building_id)
    assert set(metrics.building_id)==set(status.loc[status.success,'building_id'])==set(f.building_id)
    assert metrics.groupby('building_id').size().eq(32).all()
    assert hashes.groupby('key').sha256.nunique().eq(1).all()
    assert not f.duplicated(['building_id','policy','train_year','test_year','model','day']).any()
    for name,t in [('selected',selected),('status',status),('metrics',metrics),('source_hashes',hashes.drop_duplicates('key'))]:t.to_csv(o/f'{name}.csv',index=False)
    cells=[(p,tr,te,m) for p in ['literal_clock','noleap_positional'] for tr in [2012,2018] for te in [2012,2018] for m in MODELS]
    rows=[];coverage=[]
    days=pd.date_range('2018-07-01','2018-12-31').strftime('%m-%d')
    for county,g in f.groupby('county'):
        b=sorted(g.building_id.unique());p=g.pivot(index='day',columns=['policy','train_year','test_year','model','building_id'],values='residual').reindex(days)
        sc=g.groupby('building_id').scale.first().reindex(b).to_numpy()
        assert np.isfinite(sc).all() and (sc>0).all()
        x=np.stack([p.loc[:,[(*cell,i) for i in b]].to_numpy(float) for cell in cells])
        valid=np.isfinite(x).all(axis=(0,2))
        coverage.append(dict(county=county,buildings=len(b),common_days=int(valid.sum())))
        if len(b)<2 or valid.sum()<150:continue
        rng=np.random.default_rng(42)
        for n in [2,5,10,20]:
            if n>len(b):continue
            subs={tuple(sorted(rng.choice(len(b),n,replace=False))) for _ in range(30)}
            for ix in sorted(subs):
                for weighting,w,den in [('raw',np.ones(n),sc[list(ix)].sum()),('normalized',1/sc[list(ix)],n)]:
                    for h in [1,7,30]:
                        starts=[i for i in range(0,len(days)-h+1,h) if valid[i:i+h].all()]
                        if len(starts)<5:continue
                        z=x[:,:,list(ix)]*w
                        blocks=np.stack([z[:,i:i+h,:].sum(axis=1) for i in starts],axis=1)
                        stats=[dependence(a) for a in blocks]
                        if any(v is None for v in stats):continue
                        for (policy,tr,te,m),v in zip(cells,stats):
                            rows.append(dict(county=county,n=n,subset=';'.join(str(b[i]) for i in ix),weighting=weighting,horizon=h,windows=len(starts),policy=policy,train_year=tr,test_year=te,model=m,portfolio_sd=np.sqrt(max(v['joint_variance'],0))/den,**v))
    pd.DataFrame(coverage).to_csv(o/'county_coverage.csv',index=False)
    z=pd.DataFrame(rows)
    if z.empty:raise RuntimeError('No supported portfolios')
    z.to_csv(o/'portfolio.csv.gz',index=False)
    keys=['county','n','subset','weighting','horizon','policy','test_year','model']
    vals=['vif','rho_mean','portfolio_sd','sd_ratio']
    wide=z.pivot(index=keys,columns='train_year',values=vals)
    delta=[]
    for te in [2012,2018]:
        w=wide[wide.index.get_level_values('test_year')==te]
        delta.append((w.xs(2018 if te==2012 else 2012,axis=1,level=1)-w.xs(te,axis=1,level=1)).reset_index())
    c=pd.concat(delta,ignore_index=True)
    k=['n','weighting','horizon','policy','test_year','model']
    s=c.groupby(k+['county'])[vals].median().reset_index().groupby(k).agg(counties=('county','nunique'),**{v:(v,'median') for v in vals}).reset_index()
    s.to_csv(o/'paired_portfolio_contrasts.csv',index=False)
    mm=metrics.pivot(index=['building_id','county','policy','test_year','model'],columns='train_year',values='cvrmse')
    t=[]
    for te in [2012,2018]:
        v=mm[mm.index.get_level_values('test_year')==te]
        t.append((v[2018 if te==2012 else 2012]-v[te]).rename('delta_cvrmse').reset_index())
    m=pd.concat(t).groupby(['policy','test_year','model']).delta_cvrmse.agg(['count','median']).reset_index()
    m.to_csv(o/'paired_accuracy.csv',index=False)
    print(m.to_string(index=False))
    print(s.query("weighting=='raw' and n==20 and horizon==1").to_string(index=False))
    print('Buildings',metrics.building_id.nunique(),'portfolio records',len(z),'max identity error',z.variance_identity_error.max())
if __name__=='__main__':main()
