"""Balanced site and leave-one-weather-group diagnostics on frozen v4.1 portfolios."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS,SIZES,cluster_ci
METRICS=['vif_day','vif_week','portfolio_sd','independent_sd']
def summarize(f):
    keys=['site_id','weather_group','weighting','n','subset']
    w=f.pivot(index=keys,columns='model',values=METRICS)
    records=[];loo=[]
    for weight in sorted(f.weighting.unique()):
        a=w.xs(weight,level='weighting')
        for max_n in SIZES:
            sizes=[n for n in SIZES if n<=max_n]
            for metric in METRICS:
                # Complete five-model records, balanced sites for this metric.
                z=a[metric].dropna().reset_index()
                z=z[z.n.isin(sizes)]
                sites=[s for s,g in z.groupby('site_id') if set(sizes).issubset(g.n)]
                z=z[z.site_id.isin(sites)]
                for n,g in z.groupby('n'):
                    for model in MODELS:
                        contrasts={'level':g[model]}
                        if model!=MODELS[0]:contrasts['minus_M0']=g[model]-g[MODELS[0]]
                        if metric.startswith('vif'):contrasts['minus_one']=g[model]-1
                        for contrast,v in contrasts.items():
                            t=g[['site_id','weather_group']].assign(value=v).groupby(['site_id','weather_group']).value.median().reset_index()
                            ng,est,lo,hi=cluster_ci(t.value,t.weather_group,draws=5000)
                            group=t.groupby('weather_group').value.median()
                            base=dict(weighting=weight,max_n=max_n,n=n,metric=metric,model=model,contrast=contrast)
                            records.append(dict(**base,sites=len(t),groups=ng,estimate=est,lo=lo,hi=hi,positive_groups=int((group>0).sum())))
                            for drop in group.index:
                                remain=group.drop(drop)
                                loo.append(dict(**base,dropped_group=drop,estimate=remain.median() if len(remain) else np.nan))
    return pd.DataFrame(records),pd.DataFrame(loo)
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='data/paired_portfolios.csv');p.add_argument('--output',default='results');a=p.parse_args()
    f=pd.read_csv(a.input);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    s,l=summarize(f);s.to_csv(o/'balanced_ci.csv',index=False);l.to_csv(o/'leave_group_out.csv',index=False)
    keys=['weighting','max_n','n','metric','model','contrast']
    bounds=l.groupby(keys).estimate.agg(loo_min='min',loo_max='max').reset_index()
    z=s.merge(bounds,on=keys,how='left');z.to_csv(o/'robustness_summary.csv',index=False)
    print(z.query("weighting=='normalized' and max_n==20 and metric=='vif_day' and contrast=='level'").to_string(index=False))
    print(z.query("weighting=='normalized' and max_n==20 and n==20 and metric=='vif_day' and contrast=='minus_M0'").to_string(index=False))
    print(json.dumps(dict(rows=len(z),leaveout_rows=len(l),note='Balanced site membership only; subsets and complete dates may differ across sizes. Group bootstrap descriptive; no independent external validation or multiplicity correction.')))
if __name__=='__main__':main()
