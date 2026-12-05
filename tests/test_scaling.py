import numpy as np
import pandas as pd
from src.scaling import scaling

def test_identical_and_missing():
    t=pd.date_range('2017-01-01',periods=112)
    v=np.arange(112.)%13
    p=pd.DataFrame({str(i):v for i in range(5)},index=t)
    p.iloc[3,0]=np.nan
    rows=scaling(p,pd.Series(10.,index=p.columns))
    row=next(r for r in rows if r['n']==5 and r['weighting']=='normalized')
    assert row['days']==111 and row['weeks']==15
    assert np.isclose(row['vif_day'],5) and np.isclose(row['vif_week'],5)
    assert np.isclose(row['portfolio_sd']/row['independent_sd'],np.sqrt(5))
