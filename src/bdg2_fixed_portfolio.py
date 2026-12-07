"""Apply the ComStock fixed-date nested portfolio design to frozen BDG2 residuals."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.comstock_portfolio import portfolios
from src.cross_dataset import analyze,holm
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(d/'bdg2'/'hourly_residuals.csv.gz',usecols=['timestamp','building_id','site_id','model','residual'])
    f.timestamp=pd.to_datetime(f.timestamp);f['day']=f.timestamp.dt.normalize()
    if f.duplicated(['timestamp','building_id','model']).any():raise ValueError('Duplicate hourly observations')
    q=f.groupby(['site_id','building_id','model','day']).residual.agg(['sum','count']).reset_index()
    q=q[q['count'].eq(24)].rename(columns={'sum':'residual'}).drop(columns='count')
    scales=pd.read_csv(d/'bdg2'/'training_scales.csv')[['building_id','scale']]
    q=q.merge(scales,on='building_id',validate='many_to_one')
    groups=pd.read_csv(d/'weather'/'weather_groups.csv').set_index('site_id').weather_series_sha256
    rows=[];coverage=[]
    for site,g in q.groupby('site_id'):
        z=portfolios(g,2017,repeats=30)
        coverage.append(dict(site_id=site,buildings=g.building_id.nunique(),records=len(z),common_days=z[0]['days'] if z else 0))
        for row in z:rows.append(dict(site_id=site,weather_group=groups.loc[site],**row))
    pd.DataFrame(coverage).to_csv(o/'bdg2_fixed_coverage.csv',index=False)
    z=pd.DataFrame(rows)
    if z.empty:raise ValueError('No fixed-date portfolios')
    z.to_csv(o/'bdg2_fixed_portfolios.csv.gz',index=False,compression='gzip')
    z['sample_id']=z.rep.astype(str)+':'+z.subset.astype(str)
    results=analyze(z,'BDG2','observed_fixed',2016,2017)
    c=pd.read_csv(d/'comstock'/'portfolio_records.csv.gz').rename(columns={'county':'site_id'})
    c['sample_id']=c.rep.astype(str)+':'+c.subset.astype(str)
    for (policy,tr,te),g in c.groupby(['policy','train_year','test_year']):
        results+=analyze(g,'ComStock',policy,tr,te)
    result=pd.DataFrame(results);result.to_csv(o/'harmonized_summary.csv',index=False)
    primary=result[(result.weighting=='normalized')&(result.metric=='vif_day')&(result.max_n==20)&(result.n==20)&(result.contrast=='minus_one')].copy()
    primary['p_holm']=np.nan;ok=primary.p_sign.notna()
    if ok.any():primary.loc[ok,'p_holm']=holm(primary.loc[ok,'p_sign'])
    primary.to_csv(o/'harmonized_primary.csv',index=False)
    display=result[(result.weighting=='normalized')&(result.metric=='vif_day')&(result.max_n==20)&(result.contrast=='level')]
    print(display[['dataset','policy','train_year','test_year','n','model','sites','groups','estimate','lo','hi']].to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))
    print(primary[['dataset','policy','train_year','test_year','model','groups','estimate','positive_groups','p_holm']].to_string(index=False))
    print(json.dumps(dict(bdg2_buildings=f.building_id.nunique(),bdg2_portfolio_records=len(z),bdg2_sites=z.site_id.nunique(),summary_rows=len(result),note='Same fixed-day/nested algorithm; geography and data-generating processes differ. Exploratory inference only.')))
if __name__=='__main__':main()
