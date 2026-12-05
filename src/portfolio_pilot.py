"""Exploratory G2: matched complete daily residuals, within-site only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.portfolio import variance_decomposition,block_totals

def analyze_daily(frame,draws=1000,seed=42):
    f=frame.copy()
    f['timestamp']=pd.to_datetime(f.timestamp)
    f['day']=f.timestamp.dt.normalize()
    # Fixed normalization per building, using observed reporting load for retrospective description only.
    daily=f.groupby(['day','building_id']).agg(e=('residual','sum'),actual=('actual','sum'),hours=('timestamp','nunique'))
    daily=daily[daily.hours.eq(24)]
    scales=daily.groupby('building_id').actual.mean()
    good=scales[scales>0].index
    daily=daily.loc[daily.index.get_level_values('building_id').isin(good)].copy()
    daily['normalized']=daily.e/daily.index.get_level_values('building_id').map(scales)
    panels={'equal_energy_normalized':daily.normalized.unstack(),'raw_meter_units':daily.e.unstack()}
    rows=[]
    for weighting,panel in panels.items():
        n=panel.shape[1]
        if n<2: continue
        # Match the same dates across all portfolio sizes and do not compress missing-day gaps.
        panel=panel.reindex(pd.date_range(panel.index.min(),panel.index.max(),freq='D'))
        complete=panel.notna().all(axis=1)
        if complete.sum()<90: continue
        runs=(~complete).cumsum()
        lengths=complete[complete].groupby(runs[complete]).size()
        longest=lengths.idxmax()
        contiguous=panel[complete & runs.eq(longest)]
        if len(contiguous)<60: continue
        rng=np.random.default_rng(seed)
        for k in range(2,n+1):
            from itertools import combinations
            for cols in combinations(range(n),k):
                x=contiguous.iloc[:,list(cols)].to_numpy()
                dec=variance_decomposition(x)
                corr=np.corrcoef(x,rowvar=False)
                upper=corr[np.triu_indices(k,1)]
                finite=upper[np.isfinite(upper)]
                row=dict(weighting=weighting,n_buildings=k,building_ids=';'.join(contiguous.columns[list(cols)]),n_complete_days=int(complete.sum()),n_contiguous_days=len(x),start=str(contiguous.index.min().date()),end=str(contiguous.index.max().date()),mean_pair_correlation=float(finite.mean()) if len(finite) else np.nan,mean_daily_portfolio_error=float(x.sum(axis=1).mean()),**dec)
                centered=x-x.mean(axis=0)
                for block in [7,14,30]:
                    sync=block_totals(centered,block=block,draws=draws,horizon=30,seed=seed,synchronous=True)
                    ind=block_totals(centered,block=block,draws=draws,horizon=30,seed=seed,synchronous=False)
                    vi=np.var(ind,ddof=1); vs=np.var(sync,ddof=1)
                    row[f'ratio_block_{block}']=float(vs/vi) if vi>0 else np.nan
                rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='results/hourly_residuals.csv.gz');p.add_argument('--output',default='results');a=p.parse_args()
    f=pd.read_csv(a.input);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    rows=[]
    for (site,model),g in f.groupby(['site_id','model']):
        for row in analyze_daily(g): rows.append(dict(site_id=site,model=model,**row))
    if not rows: raise ValueError('No eligible portfolios')
    result=pd.DataFrame(rows);result.to_csv(o/'portfolio_pilot.csv',index=False)
    metrics=['mean_pair_correlation','variance_ratio','ratio_block_7','ratio_block_14','ratio_block_30']
    # Subsets overlap: summarize each site first, then sites with equal weight.
    site=result.groupby(['model','weighting','n_buildings','site_id'])[metrics].median().reset_index()
    site.to_csv(o/'portfolio_site_summary.csv',index=False)
    summary=site.groupby(['model','weighting','n_buildings']).agg(n_sites=('site_id','nunique'),**{m:(m,'median') for m in metrics}).reset_index()
    summary.to_csv(o/'portfolio_summary.csv',index=False)
    print(summary.to_string(index=False))
    print(json.dumps({'n_portfolios':len(result),'sites':result.site_id.nunique(),'note':'Exploratory retrospective variance ratios only; overlapping portfolios and sites are not independent; not calibrated coverage or causal attribution.'}))
if __name__=='__main__': main()
