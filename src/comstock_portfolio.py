"""Aggregate frozen shards and evaluate matched, nested county portfolios."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS,risk,cluster_ci
SIZES=[2,5,10,20,50,100]
def read_shards(root,name):
    frames=[]
    for i in range(8):
        p=root/f'comstock-scaled-{i}'/name
        if not p.exists():raise FileNotFoundError(p)
        frames.append(pd.read_csv(p))
    return pd.concat(frames,ignore_index=True)
def portfolios(g,year,repeats=30):
    p=g.pivot(index='day',columns=['building_id','model'],values='residual')
    p.index=pd.to_datetime(p.index)
    p=p.reindex(pd.date_range(f'{year}-01-01',f'{year}-12-31'))
    b=sorted(set(p.columns.get_level_values(0)))
    b=[i for i in b if all((i,m) in p.columns for m in MODELS)]
    sc=g.groupby('building_id').scale.agg(['min','max'])
    if not np.allclose(sc['min'],sc['max']):raise ValueError('Scale differs within building')
    b=[i for i in b if np.isfinite(sc.loc[i,'min']) and sc.loc[i,'min']>0]
    if len(b)<2:return []
    x=np.stack([p.loc[:,[(i,m) for i in b]].to_numpy(float) for m in MODELS])
    # Fixed complete dates for all eligible buildings within this county and cell.
    valid=np.isfinite(x).all(axis=(0,2))
    if valid.sum()<180:return []
    fixed_weeks=np.array([valid[i:i+7].all() for i in range(0,len(valid)-6,7)])
    rng=np.random.default_rng(42);rows=[]
    for rep in range(repeats):
        order=rng.permutation(len(b))
        for n in SIZES:
            if n>len(b) or (n==len(b) and rep>0):continue
            ix=order[:n];scale=sc.loc[[b[i] for i in ix],'min'].to_numpy()
            for weight,w,den in [('normalized',1/scale,n),('raw',np.ones(n),scale.sum())]:
                z=x[:,:,ix]*w
                week=np.stack([z[:,i:i+7,:].sum(axis=1) for i in range(0,z.shape[1]-6,7)],axis=1)
                good=fixed_weeks & np.isfinite(week).all(axis=(0,2))
                for i,m in enumerate(MODELS):
                    v,sd,ind=risk(z[i,valid])
                    vw=risk(week[i,good])[0] if good.sum()>=8 else np.nan
                    rows.append(dict(model=m,n=n,weighting=weight,rep=rep,subset=';'.join(map(str,sorted(b[j] for j in ix))),days=int(valid.sum()),weeks=int(good.sum()),vif_day=v,vif_week=vw,portfolio_sd=sd/den,independent_sd=ind/den))
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    selected=read_shards(d,'selected.csv')
    if selected.building_id.duplicated().any():raise ValueError('Duplicate selected simulation IDs')
    status=read_shards(d,'pilot_status.csv')
    if status.building_id.duplicated().any() or set(status.building_id)!=set(selected.building_id):raise ValueError('Shard status coverage mismatch')
    hashes=read_shards(d,'source_hashes.csv')
    if hashes.groupby('key').sha256.nunique().gt(1).any():raise ValueError('Source hash conflict')
    hashes.drop_duplicates('key').to_csv(o/'source_hashes.csv',index=False)
    # Exact pair of full weather-file hashes groups counties conservatively.
    h=hashes.drop_duplicates('key')
    weather=h[h.key.str.contains('/weather/amy',regex=False)].copy()
    weather['year']=weather.key.str.extract(r'/weather/amy(2012|2018)/')[0].astype(int)
    weather['county']=weather.key.str.extract(r'/(G[0-9]{7})(?:_2018)?\.csv$')[0]
    wh=weather.dropna(subset=['county']).pivot(index='county',columns='year',values='sha256').dropna()
    wg=(wh[2012]+':'+wh[2018]).to_dict()
    metrics=read_shards(d,'five_model_metrics.csv')
    four=read_shards(d,'pilot_metrics.csv')
    for name,f,n in [('four',four,16),('five',metrics,20)]:
        keys=['building_id','policy','train_year','test_year','model']
        if f.duplicated(keys).any() or not f.groupby('building_id').size().eq(n).all():raise ValueError(name+' incomplete or duplicate model cells')
        f.to_csv(o/f'{name}_metrics.csv',index=False)
        s=f.groupby(['policy','train_year','test_year','model'])[['cvrmse','abs_error','signed_error']].median().reset_index()
        s.to_csv(o/f'{name}_summary.csv',index=False);print(name,s.to_string(index=False))
    f=read_shards(d,'five_model_daily_residuals.csv.gz')
    keys=['building_id','policy','train_year','test_year','model','day']
    if f.duplicated(keys).any() or set(f.building_id)!=set(metrics.building_id):raise ValueError('Residual key or coverage mismatch')
    rows=[]
    for (policy,train,test,county),g in f.groupby(['policy','train_year','test_year','county']):
        if county not in wg:raise ValueError('Missing weather hash group '+county)
        for row in portfolios(g,test):rows.append(dict(policy=policy,train_year=train,test_year=test,county=county,weather_group=wg[county],**row))
    z=pd.DataFrame(rows)
    if z.empty:raise ValueError('No portfolios')
    z.to_csv(o/'portfolio_records.csv.gz',index=False,compression='gzip')
    k=['policy','train_year','test_year','county','weather_group','weighting','n']
    vals=['vif_day','vif_week','portfolio_sd','independent_sd']
    s=z.groupby(k+['model'])[vals].median().reset_index()
    s.to_csv(o/'portfolio_counties.csv',index=False)
    summary=s.groupby(['policy','train_year','test_year','weighting','n','model']).agg(counties=('county','nunique'),**{v:(v,'median') for v in vals}).reset_index()
    summary.to_csv(o/'portfolio_summary.csv',index=False)
    w=z.pivot(index=k+['rep','subset'],columns='model',values=vals)
    out=[]
    for metric in vals:
        for model in MODELS:
            for label,v in [('level',w[metric][model]),('minus_M0',w[metric][model]-w[metric][MODELS[0]])]:
                if label=='minus_M0' and model==MODELS[0]:continue
                t=v.rename('value').reset_index().groupby(k).value.median().reset_index()
                for kk,g in t.groupby(['policy','train_year','test_year','weighting','n']):
                    ng,est,lo,hi=cluster_ci(g.value,g.weather_group,draws=5000)
                    out.append(dict(zip(['policy','train_year','test_year','weighting','n'],kk),metric=metric,model=model,contrast=label,counties=g.county.nunique(),groups=ng,estimate=est,lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(o/'portfolio_cluster_ci.csv',index=False)
    print(summary[(summary.weighting=='normalized')&(summary.policy=='literal_clock')].to_string(index=False))
    print(json.dumps(dict(selected=len(selected),four_buildings=four.building_id.nunique(),five_buildings=metrics.building_id.nunique(),four_records=len(four),five_records=len(metrics),portfolio_records=len(z),counties=z.county.nunique(),weather_groups=z.weather_group.nunique(),note='Nested subsets and fixed county dates within each cell; county/weather groups not proven independent; descriptive intervals; no causal claim.')))
if __name__=='__main__':main()
