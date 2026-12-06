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

def test_tar_gzip():
    import io,gzip,tarfile
    from src.comstock_metadata import read_archive
    raw=b'bldg_id,upgrade,in.floor_area\n11594,0,2000\n'
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        info=tarfile.TarInfo('test.csv');info.size=len(raw);t.addfile(info,io.BytesIO(raw))
    f=read_archive(gzip.compress(buf.getvalue()),'test.csv')
    assert list(f.columns)==['bldg_id','upgrade','in.floor_area']
    assert f.bldg_id.tolist()==[11594]
def test_allocation_duplicates():
    a=pd.DataFrame({'bldg_id':[1,1,2,2],'in.floor_area':[100,100,200,201],'in.nhgis_tract_gisjoin':['x','y','x','x']})
    b=pd.DataFrame({'bldg_id':[1,2],'in.floor_area':[100,200]})
    rows,d,fields=compare(a,b,[1,2])
    assert d.building_id.tolist()==[1]
    assert d.n_different.tolist()==[0]
