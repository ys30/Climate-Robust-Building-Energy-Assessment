"""Matched half-year experiment under both unresolved 2012 calendar hypotheses."""
import argparse,hashlib,io
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from src.comstock_alignment import download,weather_key,COUNTY,LOAD
from src.comstock_sameyear_scaled import align2018,dependence,MODELS,TEMP
from src.baseline import predict
from src.multimodel import advanced

def align2012(load,weather,policy):
    t=pd.to_datetime(load.timestamp)
    expected=pd.date_range('2012-01-01 00:15',periods=35040,freq='15min')
    if not pd.DatetimeIndex(t).as_unit('ns').equals(expected.as_unit('ns')):raise ValueError('Unexpected 2012 quarter-hour clock')
    x=pd.to_numeric(load[LOAD],errors='coerce')
    good=np.isfinite(x)&x.ge(0)
    q=pd.DataFrame({'timestamp':(t-pd.Timedelta(minutes=15)).dt.floor('h'),'load':x.where(good)})
    q=q.groupby('timestamp').load.agg(['sum','count']).reset_index().rename(columns={'sum':'load'})
    w=pd.DataFrame({'timestamp':pd.to_datetime(weather.date_time)-pd.Timedelta(hours=1),'airTemperature':pd.to_numeric(weather[TEMP],errors='coerce')})
    if not pd.DatetimeIndex(w.timestamp).as_unit('ns').equals(pd.date_range('2012-01-01','2012-12-31 23:00',freq='h').as_unit('ns')):raise ValueError('Unexpected 2012 weather clock')
    w=w[~(w.timestamp.dt.month.eq(2)&w.timestamp.dt.day.eq(29))].reset_index(drop=True)
    if policy=='noleap_positional':
        if len(q)!=len(w):raise ValueError('Positional length mismatch')
        q['timestamp']=w.timestamp
    elif policy!='literal_clock':raise ValueError('Unknown policy')
    q=q[q['count'].eq(4)].drop(columns='count')
    z=q.merge(w,on='timestamp',validate='one_to_one')
    return z[z.airTemperature.between(-90,60)].copy(),int((~good).sum())

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=8);a=p.parse_args()
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    sample=pd.read_csv(d/'strict_candidates.csv').merge(pd.read_csv(d/'comstock_candidate_pairs.csv'),on=['state','building_id'],validate='one_to_one')
    geo=COUNTY+'_2012'
    conflicts=sample.groupby('building_id')[geo].nunique(dropna=False)
    sample=sample[~sample.building_id.isin(conflicts[conflicts.ne(1)].index)]
    sample=sample[sample[geo].eq(sample[COUNTY+'_2018'])&~sample[geo].astype(str).str.startswith('G15')]
    sample=sample.sort_values(['building_id','state']).drop_duplicates('building_id')
    assert 0<=a.shard<a.shards
    sample=sample.iloc[a.shard::a.shards];sample.to_csv(o/'selected.csv',index=False)
    wa=pd.read_csv(d/'weather_schema.csv').set_index(['year','county']).sha256
    la=pd.read_csv(d/'load_clock_audit.csv').set_index(['year','state','building_id']).sha256
    prior=pd.read_csv(d/'prior/source_hashes.csv').set_index('key').sha256
    cache={};status=[];rows=[];daily=[];hashes=[]
    def checked(key,sha):
        raw=download(key);digest=hashlib.sha256(raw).hexdigest()
        expected=prior.get(key,sha)
        if pd.notna(expected) and digest!=expected:raise ValueError('Frozen hash mismatch')
        hashes.append(dict(key=key,sha256=digest,verified=pd.notna(expected)));return raw
    for m in sample.to_dict('records'):
        b=m['building_id'];state=m['state'];county=m[geo]
        try:
            loads={};weathers={}
            for year in [2012,2018]:
                if (year,county) not in cache:cache[year,county]=pd.read_csv(io.BytesIO(checked(weather_key(year,county),wa.get((year,county)))))
                weathers[year]=cache[year,county]
                loads[year]=pq.read_table(io.BytesIO(checked(m[f'key_{year}'],la.get((year,state,b)))),columns=['timestamp','bldg_id',LOAD]).to_pandas()
                if not loads[year].bldg_id.eq(b).all():raise ValueError('ID mismatch')
            z18,bad18=align2018(loads[2018],weathers[2018])
            zl,bad12=align2012(loads[2012],weathers[2012],'literal_clock')
            zp,_=align2012(loads[2012],weathers[2012],'noleap_positional')
            # Intersection across both years AND both policies, before fitting.
            for z in [z18,zl,zp]:z['key']=z.timestamp.dt.strftime('%m-%d %H')
            common=set(z18.key)&set(zl.key)&set(zp.key)
            rr=[];dd=[]
            for policy,z12 in [('literal_clock',zl),('noleap_positional',zp)]:
                panel={y:z[z.key.isin(common)].sort_values('timestamp') for y,z in [(2012,z12),(2018,z18)]}
                scale=24*panel[2018].loc[panel[2018].timestamp.dt.month.le(6),'load'].mean()
                if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid fixed 2018 baseline scale')
                for tr_year in [2012,2018]:
                    tr=panel[tr_year];tr=tr[tr.timestamp.dt.month.le(6)]
                    for te_year in [2012,2018]:
                        te=panel[te_year];te=te[te.timestamp.dt.month.gt(6)]
                        if min(len(tr),len(te))<4000 or min(tr.load.mean(),te.load.mean())<=0:raise ValueError('Insufficient matched support')
                        preds={**predict(tr,te),**advanced(tr,te)}
                        if set(preds)!=set(MODELS) or not all(np.isfinite(v).all() for v in preds.values()):raise ValueError('Invalid predictions')
                        for model,pr in preds.items():
                            e=np.asarray(pr)-te.load.to_numpy()
                            rr.append(dict(building_id=b,county=county,policy=policy,train_year=tr_year,test_year=te_year,model=model,hours=len(e),train_hours=len(tr),cvrmse=np.sqrt(np.mean(e**2))/te.load.mean(),signed_error=e.sum()/te.load.sum()))
                            q=pd.DataFrame({'day':te.timestamp.dt.strftime('%m-%d'),'residual':e}).groupby('day').residual.agg(['sum','count']).reset_index()
                            dd.append(q[q['count'].eq(24)].rename(columns={'sum':'residual'}).drop(columns='count').assign(building_id=b,county=county,policy=policy,train_year=tr_year,test_year=te_year,model=model,scale=scale))
            rows.extend(rr);daily.extend(dd);status.append(dict(building_id=b,county=county,success=True,bad_quarters_2012=bad12,bad_quarters_2018=bad18,error=''))
        except Exception as e:status.append(dict(building_id=b,county=county,success=False,error=str(e)))
    s=pd.DataFrame(status);s.to_csv(o/'status.csv',index=False)
    pd.DataFrame(hashes).drop_duplicates().to_csv(o/'source_hashes.csv',index=False)
    print(s.groupby(['success','error']).size().to_string())
    if not rows:raise RuntimeError('No matched fits')
    pd.DataFrame(rows).to_csv(o/'metrics.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(o/'daily.csv.gz',index=False)
    print('Successful buildings',sum(s.success),'of',len(s))
if __name__=='__main__':main()
