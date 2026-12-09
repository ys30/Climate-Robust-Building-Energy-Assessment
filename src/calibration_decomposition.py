"""Decompose frozen rolling interval scores, with paired support and site weighting.
Midpoint error is a drift diagnostic, not an identified causal mechanism.
"""
from pathlib import Path
import numpy as np
import pandas as pd
def main():
    d=Path('data');o=Path('results');o.mkdir(exist_ok=True)
    f=pd.read_csv(d/'rolling_windows.csv')
    keys=['site_id','subset','model','level','block','start','n']
    assert not f.duplicated(keys+['method']).any()
    assert f.groupby(keys).method.nunique().eq(4).all()
    f['lower_penalty']=2/(1-f.level)*np.maximum(f.lo-f.error,0)
    f['upper_penalty']=2/(1-f.level)*np.maximum(f.error-f.hi,0)
    assert np.allclose(f.interval_score,f.width+f.lower_penalty+f.upper_penalty)
    f['below']=f.error.lt(f.lo).astype(float);f['above']=f.error.gt(f.hi).astype(float)
    assert np.allclose(f.covered+f.below+f.above,1)
    f['midpoint_error']=f.error-(f.lo+f.hi)/2
    f['abs_midpoint_error']=f.midpoint_error.abs()
    f['penalty']=f.lower_penalty+f.upper_penalty
    g=['model','method','level','block','n']
    vals=['covered','width','interval_score','lower_penalty','upper_penalty','penalty','below','above','midpoint_error','abs_midpoint_error']
    site=f.groupby(g+['site_id'])[vals].mean().reset_index()
    summary=site.groupby(g).agg(sites=('site_id','nunique'),**{v:(v,'mean') for v in vals}).reset_index()
    counts=f.groupby(g).agg(records=('start','size'),calendar_windows=('start','nunique'),min_start=('start','min'),max_start=('start','max')).reset_index()
    summary=summary.merge(counts,on=g,validate='one_to_one')
    summary.to_csv(o/'calibration_decomposition.csv',index=False)
    site.to_csv(o/'calibration_decomposition_sites.csv',index=False)
    # Compare U2 vs U1 at identical windows; aggregation is linear.
    z=f.pivot(index=keys,columns='method',values=vals)
    out=[]
    for method in ['U0_iid','U2_synchronous','U3_recent90']:
        v=z.xs(method,axis=1,level=1)-z.xs('U1_independent',axis=1,level=1)
        v=v.reset_index()
        kk=['model','level','block','n']
        s=v.groupby(kk+['site_id'])[vals].mean().reset_index().groupby(kk)[vals].mean().reset_index()
        s['contrast']=method+'_minus_U1';out.append(s)
    c=pd.concat(out,ignore_index=True);c.to_csv(o/'calibration_paired_contrasts.csv',index=False)
    print(summary.query("level==0.9 and block==7 and n==5")[['model','method','sites','records','calendar_windows','covered','width','penalty','below','above','midpoint_error','interval_score']].to_string(index=False))
    print(c.query("level==0.9 and block==7 and n==5 and contrast=='U2_synchronous_minus_U1'")[['model','width','penalty','interval_score']].to_string(index=False))
    print('Records',len(f),'max score identity error',abs(f.interval_score-f.width-f.penalty).max())
if __name__=='__main__':main()
