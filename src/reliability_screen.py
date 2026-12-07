"""Exploratory prior-only selective risk screening on frozen rolling windows."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
def evaluate(f):
    # One predeclared configuration; width is determined before reporting outcomes.
    f=f[(f.level==.9)&(f.block==7)&(f.method=='U2_synchronous')].copy()
    keys=['site_id','subset','model','n','start']
    if f.duplicated(keys).any():raise ValueError('Duplicate reporting window')
    f['risk']=np.maximum(abs(f.lo),abs(f.hi))/30
    f['actual_abs']=abs(f.error)/30
    # Scale is training mean daily energy, not realized report consumption.
    rows=[]
    for (model,n),g in f.groupby(['model','n']):
        for threshold in [.02,.05,.10]:
            for multiplier in [.5,1.,2.,np.inf]:
                z=g.copy();z['accepted']=z.risk<=threshold*multiplier
                z['bad']=z.actual_abs>threshold
                z['false_accept']=z.accepted&z.bad
                z['accepted_bad']=z.bad.where(z.accepted)
                z['accepted_width']=z.width.where(z.accepted)/30
                site=z.groupby('site_id').agg(retention=('accepted','mean'),population_bad=('bad','mean'),false_accept_population=('false_accept','mean'),accepted_bad=('accepted_bad','mean'),accepted_width=('accepted_width','mean'),windows=('bad','size'),accepted_windows=('accepted','sum'))
                rows.append(dict(model=model,n=n,threshold=threshold,multiplier=multiplier,sites=len(site),accepted_sites=int(site.accepted_windows.gt(0).sum()),windows=int(site.windows.sum()),accepted_windows=int(site.accepted_windows.sum()),**site[['retention','population_bad','false_accept_population','accepted_bad','accepted_width']].mean().to_dict()))
    return pd.DataFrame(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(Path(a.data)/'rolling_windows.csv')
    s=evaluate(f)
    if s.empty:raise ValueError('No supported windows')
    s.to_csv(o/'reliability_screen.csv',index=False)
    print(s[(s.n==5)&(s.threshold==.05)].to_string(index=False))
    print(json.dumps(dict(rows=len(s),note='Exploratory risk-retention, prior-only interval endpoints; thresholds relative to training daily energy; pseudo-report not verified untreated. No threshold fitted on test outcomes, no certification claim. Equal site means; accepted risk conditional on sites with acceptance.')))
if __name__=='__main__':main()
