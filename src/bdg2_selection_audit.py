"""v7.5 characterize selection through eligibility, benchmark sampling and strict fit.
Descriptive selection diagnostics, not inverse-probability correction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    audit=pd.read_csv(d/'audit/building_audit.csv')
    meta=pd.read_csv(d/'metadata.csv')
    meters=pd.read_csv(d/'electricity.csv')
    cv=pd.read_csv(d/'multimodel_status.csv')
    frozen=pd.read_csv(d/'frozen/opendsm_status.csv')
    assert audit.building_id.is_unique and meta.building_id.is_unique
    assert cv.building_id.is_unique and frozen.building_id.is_unique
    f=audit.merge(cv[['building_id','status']].rename(columns={'status':'multimodel_status'}),on='building_id',how='left',validate='one_to_one').merge(frozen[['building_id','status','stage']].rename(columns={'status':'opendsm_status','stage':'opendsm_stage'}),on='building_id',how='left',validate='one_to_one')
    f['eligible_both']=f.train_eligible & f.report_available
    f['retained']=f.opendsm_status.eq('success')
    assert f.loc[f.retained,'eligible_both'].all()
    f['stage']=np.select([~f.meter_present,~f.train_eligible,~f.report_available,f.multimodel_status.isna(),f.multimodel_status.ne('success'),f.opendsm_status.isna(),~f.retained],['no_meter','train_ineligible','report_unavailable','not_sampled','multimodel_failed','not_attempted_opendsm','opendsm_failed'],default='retained')
    # Baseline-only energy characteristics, using positive hours as in final fits.
    ts=pd.to_datetime(meters.timestamp);tr=meters.loc[ts.dt.year.eq(2016)]
    records=[]
    for b in f.loc[f.meter_present,'building_id']:
        z=pd.to_numeric(tr[b],errors='coerce')
        valid=z[np.isfinite(z)&z.gt(0)]
        records.append(dict(building_id=b,positive_mean_load=valid.mean(),positive_load_cv=valid.std(ddof=1)/valid.mean() if len(valid)>1 else np.nan))
    f=f.merge(pd.DataFrame(records),on='building_id',how='left',validate='one_to_one')
    f.to_csv(o/'selection_buildings.csv',index=False)
    flow=f.groupby('stage').size().rename('buildings').reset_index();flow.to_csv(o/'selection_flow.csv',index=False)
    cats=['site_id','timezone']+[c for c in ['primaryspaceusage','primary_use'] if c in f]
    out=[]
    for field in cats:
        for value,g in f.groupby(field,dropna=False):
            out.append(dict(field=field,value=value,total=len(g),eligible=int(g.eligible_both.sum()),attempted=int(g.opendsm_status.notna().sum()),retained=int(g.retained.sum())))
    cat=pd.DataFrame(out);cat.to_csv(o/'selection_categories.csv',index=False)
    nums=[c for c in ['sqm','floor_area','joint_coverage_2016','joint_coverage_2017','zero_2016','zero_2017','positive_mean_load','positive_load_cv'] if c in f]
    rows=[]
    for comparison,g in [('eligible_population',f[f.eligible_both]),('opendsm_attempted',f[f.opendsm_status.notna()])]:
        for c in nums:
            a=pd.to_numeric(g.loc[g.retained,c],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            b=pd.to_numeric(g.loc[~g.retained,c],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            sd=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
            rows.append(dict(comparison=comparison,feature=c,retained_n=len(a),excluded_n=len(b),retained_median=a.median(),excluded_median=b.median(),retained_q25=a.quantile(.25),retained_q75=a.quantile(.75),excluded_q25=b.quantile(.25),excluded_q75=b.quantile(.75),smd=(a.mean()-b.mean())/sd if sd>0 else np.nan))
    s=pd.DataFrame(rows);s.to_csv(o/'selection_numeric.csv',index=False)
    print(flow.to_string(index=False));print(cat.query("field=='site_id'").to_string(index=False));print(s.to_string(index=False))
    print('Eligible',int(f.eligible_both.sum()),'retained',int(f.retained.sum()),'attempted',int(f.opendsm_status.notna().sum()))
if __name__=='__main__':main()
