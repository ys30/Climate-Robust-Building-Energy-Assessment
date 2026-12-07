import pandas as pd
from src.comstock_reliability import composition_check
def test_same_site_comparison():
    f=pd.DataFrame([dict(site_id=s,model='M0',n=5,lo=-r*30,hi=r*30,error=e*30) for s,r,e in [('a',.01,.01),('a',.2,.1),('b',.2,.1)]])
    z=composition_check(f).query('threshold==0.05 and multiplier==1').iloc[0]
    assert z.accepted_sites==1 and z.baseline_same_sites==.5 and z.accepted_bad==0
