"""Harmonized balanced geographic summaries of frozen BDG2 and ComStock portfolios."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.paired_risk import MODELS,cluster_ci
from scipy.stats import binomtest
def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out
def analyze(f,dataset,policy,train,test):
    rows=[]
    for weight,g in f.groupby('weighting'):
        for metric in ['vif_day','vif_week','portfolio_sd','independent_sd']:
            w=g.pivot(index=['site_id','weather_group','n','sample_id'],columns='model',values=metric).dropna(subset=MODELS).reset_index()
            for max_n in [5,10,20,50,100]:
                sizes=[n for n in [2,5,10,20,50,100] if n<=max_n]
                sites=[s for s,z in w.groupby('site_id') if set(sizes).issubset(z.n)]
                z=w[w.site_id.isin(sites)&w.n.isin(sizes)]
                for n,h in z.groupby('n'):
                    for m in MODELS:
                        contrasts={'level':h[m]}
                        if metric.startswith('vif'):contrasts['minus_one']=h[m]-1
                        if m!=MODELS[0]:contrasts['minus_M0']=h[m]-h[MODELS[0]]
                        for label,v in contrasts.items():
                            t=h[['site_id','weather_group']].assign(value=v).groupby(['site_id','weather_group']).value.median().reset_index()
                            gr=t.groupby('weather_group').value.median()
                            ng,est,lo,hi=cluster_ci(t.value,t.weather_group,draws=5000)
                            loo=[gr.drop(i).median() for i in gr.index] if ng>1 else [np.nan]
                            positive=int((gr>0).sum());negative=int((gr<0).sum())
                            p=binomtest(positive,positive+negative).pvalue if label!='level' and positive+negative>=3 else np.nan
                            rows.append(dict(dataset=dataset,policy=policy,train_year=train,test_year=test,weighting=weight,metric=metric,max_n=max_n,n=n,model=m,contrast=label,sites=len(t),groups=ng,estimate=est,lo=lo,hi=hi,loo_min=np.nanmin(loo) if ng>1 else np.nan,loo_max=np.nanmax(loo) if ng>1 else np.nan,positive_groups=positive,negative_groups=negative,p_sign=p))
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    b=pd.read_csv(d/'bdg2'/'paired_portfolios.csv')
    b['sample_id']=b.subset.astype(str)
    rows=analyze(b,'BDG2','observed',2016,2017)
    c=pd.read_csv(d/'comstock'/'portfolio_records.csv.gz').rename(columns={'county':'site_id'})
    c['sample_id']=c.rep.astype(str)+':'+c.subset.astype(str)
    for (policy,tr,te),g in c.groupby(['policy','train_year','test_year']):
        rows+=analyze(g,'ComStock',policy,tr,te)
    z=pd.DataFrame(rows)
    if z.empty:raise ValueError('No balanced comparisons')
    # A declared primary descriptive family; sign tests assume independent groups, not established.
    primary=z[(z.weighting=='normalized')&(z.metric=='vif_day')&(z.max_n==20)&(z.n==20)&(z.contrast=='minus_one')].copy()
    primary['p_holm']=np.nan
    ok=primary.p_sign.notna()
    primary.loc[ok,'p_holm']=holm(primary.loc[ok,'p_sign'])
    z.to_csv(o/'balanced_cross_dataset.csv',index=False)
    primary.to_csv(o/'primary_sign_sensitivity.csv',index=False)
    display=z[(z.weighting=='normalized')&(z.metric=='vif_day')&(z.max_n==20)&(z.contrast=='level')]
    display.to_csv(o/'balanced_daily_vif_n20.csv',index=False)
    print(display[['dataset','policy','train_year','test_year','n','model','sites','groups','estimate','lo','hi']].to_string(index=False))
    print(primary[['dataset','policy','train_year','test_year','model','groups','estimate','positive_groups','p_holm']].to_string(index=False))
    print(json.dumps(dict(rows=len(z),primary_rows=len(primary),note='Balanced geographic membership across sizes; BDG2 original subsets/dates not nested/fixed; ComStock nested/fixed within cell. Exact weather groups not known independent. Sign tests and Holm exploratory only; no pooled dataset inference.')))
if __name__=='__main__':main()
