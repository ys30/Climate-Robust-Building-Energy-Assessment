import pandas as pd
import pytest
from src.comstock_metadata import normalize_id,compare

def test_aliases():
    a=pd.DataFrame({'Building ID':[1,2],'in.floor_area':[100,200]})
    b=pd.DataFrame({'bldg_id':[1,2],'in.floor_area':[100,201]})
    rows,d,fields=compare(a,b,[1,2])
    assert rows[0]['matched']==1 and rows[0]['different']==1
    assert d.n_different.tolist()==[0,1]

def test_empty_and_ambiguous():
    with pytest.raises(ValueError,match='empty'):
        normalize_id(pd.DataFrame())
    with pytest.raises(ValueError,match='one explicit'):
        normalize_id(pd.DataFrame({'building_id':[1],'bldg_id':[1]}))
    with pytest.raises(ValueError,match='Invalid'):
        normalize_id(pd.DataFrame({'Building':[1.5]}))
