"""Audit frozen result artifacts and produce paper-ready source tables without refitting."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output',default='results');a=p.parse_args()
    d=Path(a.data);o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for path in sorted(d.rglob('*')):
        if path.is_file():
            h=hashlib.sha256()
            with path.open('rb') as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            manifest.append(dict(path=str(path.relative_to(d)),bytes=path.stat().st_size,sha256=h.hexdigest()))
    pd.DataFrame(manifest).to_csv(o/'frozen_source_manifest.csv',index=False)
    g2=pd.read_csv(d/'g2'/'harmonized_summary.csv')
    q=g2[(g2.weighting=='normalized')&(g2.metric=='vif_day')&(g2.max_n==20)&(g2.contrast=='level')]
    assert len(q)==100 and not q.duplicated(['dataset','policy','train_year','test_year','n','model']).any()
    q.to_csv(o/'table_g2_balanced_vif.csv',index=False)
    g3=pd.read_csv(d/'g3'/'rolling_summary.csv')
    q=g3[(g3.level==.9)&(g3.block==7)&(g3.n==5)]
    assert len(q)==20
    q.to_csv(o/'table_g3_calibration.csv',index=False)
    g4=pd.read_csv(d/'g4'/'composition_sensitivity.csv')
    q=g4[(g4.n==5)&(g4.threshold==.05)&(g4.multiplier==1)]
    assert len(q)==25
    q.to_csv(o/'table_g4_screening.csv',index=False)
    f=pd.read_csv(d/'models'/'five_metrics.csv')
    assert len(f)==16660 and f.building_id.nunique()==833
    q=f.groupby(['policy','train_year','test_year','model'])[['cvrmse','abs_error','signed_error']].median().reset_index()
    q.to_csv(o/'table_comstock_models.csv',index=False)
    print(json.dumps(dict(files=len(manifest),g2_rows=len(g2),g3_rows=len(g3),g4_rows=len(g4),model_rows=len(f),note='Artifact integrity and selected table consistency; not independent scientific verification.')))
if __name__=='__main__':main()
