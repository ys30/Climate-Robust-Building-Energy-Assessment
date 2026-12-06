"""Matched target-year contrasts and county-cluster bootstrap; no alignment selection."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
def contrasts(f):
    keys=['state','building_id','county','policy','test_year','model']
    a=f[f.train_year.eq(f.test_year)].set_index(keys)
    b=f[~f.train_year.eq(f.test_year)].set_index(keys)
    if a.index.has_duplicates or b.index.has_duplicates:raise ValueError('Duplicate fit keys')
    cols=['cvrmse','abs_error','signed_error','wasserstein_c','hours']
    q=a[cols].join(b[cols],lsuffix='_within',rsuffix='_cross',how='inner').reset_index()
    if not q.hours_within.eq(q.hours_cross).all():raise ValueError('Unequal target support')
    for c in cols[:-1]:q['delta_'+c]=q[c+'_cross']-q[c+'_within']
    return q
def cluster_summary(f,col,draws=5000):
    x=f.groupby('county')[col].median().dropna().to_numpy()
    if len(x)<2:return dict(counties=len(x),estimate=np.nan,lo=np.nan,hi=np.nan)
    rng=np.random.default_rng(42)
    bs=np.median(rng.choice(x,(draws,len(x)),replace=True),axis=1)
    return dict(counties=len(x),estimate=float(np.median(x)),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    q=contrasts(pd.read_csv(d/'pilot_metrics.csv'));q.to_csv(o/'crossyear_paired.csv',index=False)
    rows=[]
    for k,g in q.groupby(['policy','test_year','model']):
        for col in ['delta_cvrmse','delta_abs_error','delta_signed_error','delta_wasserstein_c']:
            rows.append(dict(policy=k[0],test_year=k[1],model=k[2],metric=col,buildings=len(g),building_median=g[col].median(),**cluster_summary(g,col)))
    z=pd.DataFrame(rows);z.to_csv(o/'crossyear_paired_summary.csv',index=False);print(z.to_string(index=False))
    # Matched calendar sensitivity, not a criterion to choose the true clock.
    a=q[q.policy.eq('literal_clock')];b=q[q.policy.eq('noleap_positional')]
    k=['state','building_id','county','test_year','model']
    p=a.merge(b,on=k,suffixes=('_literal','_noleap'),validate='one_to_one')
    p.to_csv(o/'calendar_paired.csv',index=False)
    print(json.dumps(dict(records=len(q),calendar_pairs=len(p),note='County-level descriptive bootstrap; county weather may share stations; no multiplicity correction; seasonal and year effects remain confounded.')))
if __name__=='__main__':main()
