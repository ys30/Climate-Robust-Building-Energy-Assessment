"""v6.1 non-leap same-year pilot; no cross-year timestamp remapping."""
import argparse, hashlib, io
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.comstock_alignment import download,weather_key,COUNTY,LOAD
from src.baseline import predict
from src.multimodel import advanced
TEMP='Dry Bulb Temperature [°C]'
MODELS=['M0_weekly_profile','M1_TOWT_like','M3_GAM_like','M4_XGBoost']

def align2018(load,weather):
    t=pd.to_datetime(load.timestamp)
    expected=pd.date_range('2018-01-01 00:15','2019-01-01 00:00',freq='15min')
    if not pd.DatetimeIndex(t).as_unit('ns').equals(expected.as_unit('ns')):raise ValueError(f'Unexpected load clock: n={len(t)}, first={t.min()}, last={t.max()}, dtype={t.dtype}, duplicates={t.duplicated().sum()}')
    x=pd.to_numeric(load[LOAD],errors='coerce')
    good=np.isfinite(x)&x.ge(0)
    y=pd.DataFrame({'timestamp':(t-pd.Timedelta(minutes=15)).dt.floor('h'),'load':x.where(good)})
    y=y.groupby('timestamp').load.agg(['sum','count']).reset_index()
    y=y[y['count'].eq(4)].rename(columns={'sum':'load'}).drop(columns='count')
    w=pd.DataFrame({'timestamp':pd.to_datetime(weather.date_time)-pd.Timedelta(hours=1),'airTemperature':pd.to_numeric(weather[TEMP],errors='coerce')})
    if not pd.DatetimeIndex(w.timestamp).as_unit('ns').equals(pd.date_range('2018-01-01','2018-12-31 23:00',freq='h').as_unit('ns')):raise ValueError(f'Unexpected weather clock: n={len(w)}, first={w.timestamp.min()}, last={w.timestamp.max()}, dtype={w.timestamp.dtype}')
    z=y.merge(w,on='timestamp',validate='one_to_one')
    return z[z.airTemperature.between(-90,60)].copy(),int((~good).sum())

def dependence(x):
    c=np.cov(x,rowvar=False,ddof=1);v=np.diag(c);s=np.sqrt(v)
    if not np.isfinite(c).all() or (v<=0).any():return None
    n=len(v);ii,jj=np.triu_indices(n,1);rho=c[ii,jj]/(s[ii]*s[jj]);joint=float(c.sum());ind=float(v.sum())
    vif=joint/ind
    return dict(vif=vif,rho_mean=rho.mean(),rho_weighted=c[ii,jj].sum()/(s[ii]*s[jj]).sum(),rho_p10=np.quantile(rho,.1),rho_p90=np.quantile(rho,.9),joint_variance=joint,independent_variance=ind,sd_ratio=np.sqrt(max(vif,0)),n_eff=n/vif if vif>0 else np.nan,variance_identity_error=abs(vif-(1+2*c[ii,jj].sum()/ind)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');p.add_argument('--full',action='store_true');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    sample=pd.read_csv(d/('strict_candidates.csv' if a.full else 'weather_pilot_candidates.csv')).merge(pd.read_csv(d/'comstock_candidate_pairs.csv'),on=['state','building_id'],validate='one_to_one')
    geo=COUNTY+'_2012'
    conflicts=sample.groupby('building_id')[geo].nunique(dropna=False)
    sample=sample[~sample.building_id.isin(conflicts[conflicts.ne(1)].index)]
    sample=sample[sample[geo].eq(sample[COUNTY+'_2018']) & ~sample[geo].astype(str).str.startswith('G15')]
    sample=sample.sort_values(['building_id','state']).drop_duplicates('building_id')
    assert 0<=a.shard<a.shards
    sample=sample.iloc[a.shard::a.shards]
    sample.to_csv(o/'selected.csv',index=False)
    wa=pd.read_csv(d/'weather_schema.csv').set_index(['year','county']).sha256
    la=pd.read_csv(d/'load_clock_audit.csv').set_index(['year','state','building_id']).sha256
    cache={};status=[];metrics=[];daily=[];hashes=[]
    def checked(key,sha):
        raw=download(key);digest=hashlib.sha256(raw).hexdigest()
        if sha is not None and digest!=sha:raise ValueError('Frozen hash mismatch')
        hashes.append(dict(key=key,sha256=digest,pilot_hash_verified=sha is not None));return raw
    for m in sample.to_dict('records'):
        b=m['building_id'];state=m['state'];county=m[COUNTY+'_2018']
        try:
            if county not in cache:cache[county]=pd.read_csv(io.BytesIO(checked(weather_key(2018,county),wa.get((2018,county)))))
            load=pq.read_table(io.BytesIO(checked(m['key_2018'],la.get((2018,state,b)))),columns=['timestamp','bldg_id',LOAD]).to_pandas()
            if not load.bldg_id.eq(b).all():raise ValueError('ID mismatch')
            z,bad=align2018(load,cache[county]);rr=[];dd=[]
            for split in ['H1_to_H2','H2_to_H1']:
                first=z.timestamp.dt.month.le(6);tr=z[first if split=='H1_to_H2' else ~first];te=z[~first if split=='H1_to_H2' else first]
                if min(len(tr),len(te))<4000 or min(tr.load.mean(),te.load.mean())<=0:raise ValueError('Insufficient support')
                preds={**predict(tr,te),**advanced(tr,te)}
                if set(preds)!=set(MODELS) or not all(np.isfinite(v).all() for v in preds.values()):raise ValueError('Invalid predictions')
                for model,pr in preds.items():
                    e=np.asarray(pr)-te.load.to_numpy()
                    rr.append(dict(building_id=b,county=county,split=split,model=model,hours=len(e),cvrmse=np.sqrt(np.mean(e**2))/te.load.mean(),signed_error=e.sum()/te.load.sum()))
                    q=pd.DataFrame({'day':te.timestamp.dt.normalize(),'residual':e}).groupby('day').residual.agg(['sum','count']).reset_index()
                    dd.append(q[q['count'].eq(24)].rename(columns={'sum':'residual'}).drop(columns='count').assign(building_id=b,county=county,split=split,model=model,scale=24*tr.load.mean()))
            metrics.extend(rr);daily.extend(dd);status.append(dict(building_id=b,county=county,success=True,bad_quarters=bad,error=''))
        except Exception as exc:status.append(dict(building_id=b,county=county,success=False,error=str(exc)))
    pd.DataFrame(status).to_csv(o/'status.csv',index=False)
    pd.DataFrame(hashes).drop_duplicates().to_csv(o/'source_hashes.csv',index=False)
    print(pd.DataFrame(status).groupby(['success','error'],dropna=False).size().to_string())
    if not daily:raise RuntimeError('No completed buildings')
    f=pd.concat(daily,ignore_index=True);f.to_csv(o/'daily.csv.gz',index=False)
    pd.DataFrame(metrics).to_csv(o/'metrics.csv',index=False)
    if a.full:return
    summarize(f,o)

def summarize(f,o):
    f=f.copy()
    f['day']=pd.to_datetime(f['day'],errors='raise')
    rows=[]
    coverage=[]
    for (county,split),g in f.groupby(['county','split']):
        p=g.pivot(index='day',columns=['building_id','model'],values='residual').sort_index()
        b=sorted(g.building_id.unique());p=p.reindex(pd.date_range(p.index.min(),p.index.max()))
        sc=g.groupby('building_id').scale.first().reindex(b).to_numpy()
        x=np.stack([p.loc[:,[(i,m) for i in b]].to_numpy() for m in MODELS])
        valid=np.isfinite(x).all(axis=(0,2))
        coverage.append(dict(county=county,split=split,buildings=len(b),common_days=int(valid.sum())))
        if len(b)<2 or valid.sum()<150:continue
        rng=np.random.default_rng(42)
        for n in [2,5,10,20]:
            if n>len(b):continue
            subs={tuple(sorted(rng.choice(len(b),n,replace=False))) for _ in range(30)}
            for ix in sorted(subs):
                for k,m in enumerate(MODELS):
                    for weight,w in [('raw',np.ones(n)),('normalized',1/sc[list(ix)])]:
                        z=x[k][:,list(ix)]*w
                        for h in [1,7,30]:
                            blocks=np.array([z[i:i+h].sum(axis=0) for i in range(0,len(z)-h+1,h) if valid[i:i+h].all()])
                            if len(blocks)<5:continue
                            v=dependence(blocks)
                            if v is not None:rows.append(dict(county=county,split=split,model=m,n=n,subset=';'.join(str(b[i]) for i in ix),weighting=weight,horizon=h,windows=len(blocks),**v))
    pd.DataFrame(coverage).to_csv(o/'county_coverage.csv',index=False)
    out=pd.DataFrame(rows)
    if out.empty:raise RuntimeError('No supported portfolios')
    out.to_csv(o/'portfolio.csv.gz',index=False)
    keys=['split','model','n','weighting','horizon']
    vals=['vif','rho_mean','rho_weighted','sd_ratio','n_eff']
    s=out.groupby(keys+['county'])[vals].median().reset_index()
    q=s.groupby(keys).agg(counties=('county','nunique'),**{v:(v,'median') for v in vals}).reset_index()
    q.to_csv(o/'summary.csv',index=False)
    print(q.query("weighting=='raw' and horizon==1").to_string(index=False))
    print('Successful buildings',f.building_id.nunique(),'portfolio records',len(out),'max identity error',out.variance_identity_error.max())
if __name__=='__main__':main()
