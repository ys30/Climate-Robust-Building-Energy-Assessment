import pandas as pd
from src.robustness import summarize,METRICS
from src.paired_risk import MODELS
def test_balance_and_pair():
    rows=[]
    for site,ns in [('a',[2,5]),('b',[2])]:
        for n in ns:
            for i,m in enumerate(MODELS):
                rows.append(dict(site_id=site,weather_group=site,weighting='normalized',n=n,subset='x',model=m,**{k:float(n+i) for k in METRICS}))
    s,l=summarize(pd.DataFrame(rows))
    r=s.query("max_n==5 and n==2 and metric=='vif_day' and model=='M2_OpenDSM' and contrast=='minus_M0'").iloc[0]
    assert r.sites==1 and r.estimate==2
