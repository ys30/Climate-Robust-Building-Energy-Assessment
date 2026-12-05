"""Development-only weather/calendar association analysis with forward validation."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.baseline import predict,weather_groups
from src.building_audit import audit

def design(d,weather):
    t=weather.reindex(d).to_numpy(float)
    day=d.dayofyear.to_numpy()
    cal=np.column_stack([np.ones(len(d)),np.eye(7)[d.dayofweek][:,1:],np.sin(2*np.pi*day/365.25),np.cos(2*np.pi*day/365.25),np.sin(4*np.pi*day/365.25),np.cos(4*np.pi*day/365.25)])
    w=np.column_stack([t-18,np.maximum(18-t,0),np.maximum(t-24,0)])
    return {'intercept':cal[:,:1],'calendar':cal,'weather':np.column_stack([cal[:,:1],w]),'joint':np.column_stack([cal,w])}

def residualize(y,x,train,test,alpha=1.):
    a=x[train];b=x[test]
    penalty=np.eye(x.shape[1])*alpha;penalty[0,0]=0
    coef=np.linalg.solve(a.T@a+penalty,a.T@y[train])
    return y[test]-b@coef

def decompose(panel,weather):
    # Complete matched dates across models/adjustments within a fixed subset.
    d=pd.DatetimeIndex(panel.index)
    features=design(d,weather)
    y=panel.to_numpy(float)
    valid=np.isfinite(y).all(axis=1)&np.isfinite(features['joint']).all(axis=1)
    train=valid&(d.month<=6);test=valid&(d.month>=7)
    if train.sum()<60 or test.sum()<60:return []
    out=[]
    for name,x in features.items():
        e=residualize(y,x,train,test)
        cv=np.cov(e,rowvar=False,ddof=1)
        independent=float(np.trace(cv));joint=float(cv.sum())
        out.append(dict(adjustment=name,train_days=int(train.sum()),test_days=int(test.sum()),n=panel.shape[1],joint_variance=joint,independent_variance=independent,cross_covariance=joint-independent,vif=joint/independent if independent>0 else np.nan,mean_error=float(e.mean()),rmse=float(np.sqrt(np.mean(e**2)))))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta,meters,w=[pd.read_csv(d/n) for n in ['metadata.csv','electricity.csv','weather.csv']]
    eligibility=audit(meta,meters,w);eligible=eligibility[eligibility.train_eligible & eligibility.report_available].sort_values('building_id')
    meters.timestamp=pd.to_datetime(meters.timestamp);w.timestamp=pd.to_datetime(w.timestamp);w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce')
    w.loc[~w.airTemperature.between(-90,60),'airTemperature']=np.nan
    groups=weather_groups(w)
    dates=pd.date_range('2017-01-01','2017-12-31',freq='D')
    rng=np.random.default_rng(42);rows=[]
    for site,g in eligible.groupby('site_id'):
        selected=g.iloc[np.sort(rng.choice(len(g),min(50,len(g)),replace=False))]
        sw=w[w.site_id.eq(site)][['timestamp','airTemperature']].copy()
        sw['day']=sw.timestamp.dt.normalize()
        daily=sw.groupby('day').airTemperature.agg(['mean','count'])
        temp=daily['mean'].where(daily['count']>=20).reindex(dates)
        panels={}
        for m in selected.itertuples():
            y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'}).merge(sw[['timestamp','airTemperature']],on='timestamp',validate='one_to_one')
            y.load=pd.to_numeric(y.load,errors='coerce')
            y=y[np.isfinite(y.load)&y.load.ge(0)&y.airTemperature.notna()].sort_values('timestamp')
            tr=y[y.timestamp.dt.year.eq(2016)];te=y[y.timestamp.dt.year.eq(2017)]
            scale=24*tr.load.mean()
            if not np.isfinite(scale) or scale<=0:continue
            for model,pred in predict(tr,te).items():
                f=pd.DataFrame({'day':te.timestamp.dt.normalize(),'e':(pred-te.load.to_numpy())/scale})
                z=f.groupby('day').e.agg(['sum','count'])
                panels.setdefault(model,{})[m.building_id]=z['sum'].where(z['count'].eq(24)).reindex(dates)
        for model,series in panels.items():
            panel=pd.DataFrame(series,index=dates)
            if panel.shape[1]<5:continue
            seen=set()
            for _ in range(30):
                cols=tuple(sorted(rng.choice(panel.shape[1],5,replace=False)))
                if cols in seen:continue
                seen.add(cols)
                for row in decompose(panel.iloc[:,list(cols)],temp):
                    rows.append(dict(site_id=site,weather_group=groups[site],model=model,subset=';'.join(panel.columns[list(cols)]),**row))
    f=pd.DataFrame(rows)
    if f.empty:raise ValueError('No valid subsets')
    f.to_csv(o/'mechanism_subsets.csv',index=False)
    metrics=['joint_variance','independent_variance','cross_covariance','vif','rmse']
    site=f.groupby(['model','site_id','weather_group','adjustment'])[metrics].median().reset_index()
    site.to_csv(o/'mechanism_sites.csv',index=False)
    # Pair adjustment differences on exact same subsets before site aggregation.
    wide=f.pivot(index=['model','site_id','weather_group','subset'],columns='adjustment',values='cross_covariance')
    paired=pd.DataFrame({'calendar_reduction':wide.intercept-wide.calendar,'weather_reduction':wide.intercept-wide.weather,'weather_given_calendar':wide.calendar-wide.joint,'calendar_given_weather':wide.weather-wide.joint}).reset_index()
    ps=paired.groupby(['model','site_id','weather_group']).median(numeric_only=True).reset_index()
    ps.to_csv(o/'mechanism_paired_sites.csv',index=False)
    print(site.groupby(['model','adjustment'])[metrics].median().to_string())
    print(ps.groupby('model').median(numeric_only=True).to_string())
    print(json.dumps({'sites':int(site.site_id.nunique()),'weather_groups':int(site.weather_group.nunique()),'records':len(f),'note':'Forward H1-to-H2 residual adjustment; seasonal extrapolation; calendar proxies only, no verified holiday or academic calendars; association not causal.'}))
if __name__=='__main__':main()
