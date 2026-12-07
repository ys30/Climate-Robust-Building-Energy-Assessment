"""Extract reviewer-requested sensitivity tables from frozen harmonized summaries."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
def extract(f):
    z=f[(f.max_n==20)&(f.n==20)&(f.contrast=='level')].copy()
    keys=['dataset','policy','train_year','test_year','weighting','model']
    if z.duplicated(keys+['metric']).any():raise ValueError('Duplicate summary keys')
    metrics=['vif_day','vif_week','portfolio_sd','independent_sd']
    if set(z.metric)!=set(metrics):raise ValueError('Missing metric')
    w=z.pivot(index=keys,columns='metric',values='estimate').reset_index()
    # Do not calculate sqrt(median VIF) as ratio of separately aggregated SDs.
    if w[metrics].isna().any().any():raise ValueError('Incomplete metric cells')
    w['portfolio_sd_pct']=100*w.portfolio_sd
    w['independent_sd_pct']=100*w.independent_sd
    return z,w
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(Path(a.data)/'harmonized_summary.csv')
    z,w=extract(f)
    z.to_csv(o/'table_S2_risk_intervals_loo.csv',index=False)
    w.to_csv(o/'table_S3_absolute_sd_and_vif.csv',index=False)
    p=f[(f.max_n==20)&(f.n==20)&(f.contrast=='minus_M0')].copy()
    p.to_csv(o/'table_S4_paired_model_contrasts.csv',index=False)
    print(w[w.weighting.eq('normalized')].to_string(index=False))
    print(json.dumps(dict(level_rows=len(z),summary_rows=len(w),paired_rows=len(p),note='Frozen estimates; each metric has its own complete-case group support; SD is daily portfolio average relative to training energy, not cumulative savings CI. Separate medians need not satisfy exact ratio identity.')))
if __name__=='__main__':main()
