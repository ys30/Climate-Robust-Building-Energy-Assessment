"""Fixed-hyperparameter development benchmark; no reporting load features."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer,OneHotEncoder
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from src.baseline import predict
from src.building_audit import audit
from src.scaling import scaling

def predictors(y):
    t=y.timestamp
    return np.column_stack([y.airTemperature,t.dt.hour,t.dt.dayofweek,t.dt.dayofweek*24+t.dt.hour])

def advanced(train,test):
    x=predictors(train);z=predictors(test)
    spline=SplineTransformer(n_knots=7,degree=3,knots='quantile',extrapolation='linear')
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    def design(v,s,h):
        occupied=((v[:,2]<5)&(v[:,1]>=8)&(v[:,1]<=17))[:,None]
        return np.column_stack([h,s,s*occupied])
    a=design(x,spline.fit_transform(x[:,:1]),enc.fit_transform(x[:,3:4]))
    b=design(z,spline.transform(z[:,:1]),enc.transform(z[:,3:4]))
    scale=float(train.load.mean())
    target=train.load.to_numpy()/scale
    gam=Ridge(alpha=1.).fit(a,target)
    tree=XGBRegressor(n_estimators=250,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=1.,reg_lambda=1.,random_state=42,n_jobs=1,tree_method='hist',objective='reg:squarederror').fit(x,target)
    return {'M3_GAM_like':gam.predict(b)*scale,'M4_XGBoost':tree.predict(z)*scale}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');p.add_argument('--per-site',type=int,default=20);a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    meta,meters,w=[pd.read_csv(d/n) for n in ['metadata.csv','electricity.csv','weather.csv']]
    e=audit(meta,meters,w)
    q=pd.read_csv(d/'sufficiency_buildings.csv')
    eligible=e[e.train_eligible&e.report_available&e.building_id.isin(q.loc[q.policy.eq('positive_only')&q.passed.eq(True),'building_id'])].sort_values('building_id')
    meters.timestamp=pd.to_datetime(meters.timestamp);w.timestamp=pd.to_datetime(w.timestamp);w.airTemperature=pd.to_numeric(w.airTemperature,errors='coerce')
    rng=np.random.default_rng(42);metrics=[];daily=[];status=[];scales=[]
    for site,g in eligible.groupby('site_id'):
        chosen=g.iloc[np.sort(rng.choice(len(g),min(a.per_site,len(g)),replace=False))]
        for m in chosen.itertuples():
            try:
                y=meters[['timestamp',m.building_id]].rename(columns={m.building_id:'load'}).merge(w.loc[w.site_id.eq(site),['timestamp','airTemperature']],on='timestamp',validate='one_to_one')
                y.load=pd.to_numeric(y.load,errors='coerce')
                y=y[np.isfinite(y.load)&y.load.gt(0)&y.airTemperature.between(-90,60)].sort_values('timestamp')
                tr=y[y.timestamp.dt.year.eq(2016)];te=y[y.timestamp.dt.year.eq(2017)]
                preds={**predict(tr,te),**advanced(tr,te)}
                if not all(np.isfinite(v).all() for v in preds.values()) or te.empty:raise ValueError('Invalid prediction')
                scales.append(dict(building_id=m.building_id,site_id=site,scale=24*tr.load.mean()))
                for model,v in preds.items():
                    err=v-te.load.to_numpy();den=te.load.sum()
                    metrics.append(dict(building_id=m.building_id,site_id=site,model=model,n=len(err),cvrmse=np.sqrt(np.mean(err**2))/te.load.mean(),absolute_energy_error=abs(err.sum())/den,signed_energy_error=err.sum()/den))
                    f=pd.DataFrame({'day':te.timestamp.dt.normalize(),'error':err})
                    z=f.groupby('day').error.agg(['sum','count']).reset_index()
                    z['residual']=z['sum'].where(z['count'].eq(24));z['building_id']=m.building_id;z['site_id']=site;z['model']=model;daily.append(z[['day','building_id','site_id','model','residual']])
                status.append(dict(building_id=m.building_id,site_id=site,status='success',error=''))
            except Exception as exc:status.append(dict(building_id=m.building_id,site_id=site,status='failed',error=str(exc)))
    s=pd.DataFrame(status);s.to_csv(o/'multimodel_status.csv',index=False)
    if not metrics:raise RuntimeError('No valid fits')
    f=pd.DataFrame(metrics);f.to_csv(o/'multimodel_metrics.csv',index=False)
    df=pd.concat(daily,ignore_index=True);df.to_csv(o/'daily_residuals.csv.gz',index=False,compression='gzip')
    sc=pd.DataFrame(scales);sc.to_csv(o/'training_scales.csv',index=False)
    rows=[]
    for (site,model),g in df.groupby(['site_id','model']):
        panel=g.pivot(index='day',columns='building_id',values='residual')
        panel.index=pd.to_datetime(panel.index);panel=panel.reindex(pd.date_range('2017-01-01','2017-12-31'))
        for row in scaling(panel,sc.set_index('building_id').scale,repeats=20):rows.append(dict(site_id=site,model=model,**row))
    result=pd.DataFrame(rows);result.to_csv(o/'multimodel_portfolios.csv',index=False)
    if not result.empty:
        sm=result.groupby(['site_id','model','weighting','n'])[['vif_day','vif_week','portfolio_sd','independent_sd']].median().reset_index()
        sm.to_csv(o/'multimodel_site.csv',index=False)
        print(sm.groupby(['model','weighting','n'])[['vif_day','vif_week','portfolio_sd','independent_sd']].median().to_string())
    print(json.dumps(dict(attempted=len(s),successful=int(s.status.eq('success').sum()),sites=int(f.site_id.nunique()),median_metrics=f.groupby('model')[['cvrmse','absolute_energy_error','signed_energy_error']].median().to_dict('index'),note='Fixed development models; GAM-like penalized spline not tuned; local clock; OpenDSM actual fits not included yet.')))
if __name__=='__main__':main()
