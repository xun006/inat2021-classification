"""Synthetic-only end-to-end verification; never represents plant results."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .common import new_directory,output_path,write_json,sha256
from .taxonomy import Taxonomy
from .features import FeaturePipeline
from .workflow import fit,evaluate


def synthetic_cache(out,split,n,seed,locked_model=None):
    out=new_directory(out);rng=np.random.default_rng(seed)
    mapping={f'{i:05}_Plantae_P_C_O_F_G{i//2}_s{i}':i for i in range(6)}
    tax=Taxonomy.from_mapping(mapping)
    proto=np.eye(6)
    pipeline=FeaturePipeline(tax,prototypes=proto)
    z=rng.normal(size=(n,6))*rng.uniform(.4,3,size=(n,1))
    pred=z.argmax(axis=1);margin=np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2]
    errors=rng.random(n)<(.1+.65*np.exp(-margin))
    target=np.where(errors,(pred+1)%6,pred)
    h=proto[target]+rng.normal(scale=.5,size=(n,6))
    x=pipeline.transform(z,h)
    np.save(output_path(out/'features.npy'),x,allow_pickle=False)
    with output_path(out/'samples.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_key','target','prediction','error'])
        w.writerows((f'{split}/sample_{i}.jpg',int(y),int(yp),int(e)) for i,(y,yp,e) in enumerate(zip(target,pred,errors)))
    write_json(out/'manifest.json',{
        'kind':'tlfd_features','complete':True,'split':split,'samples':n,
        'provenance':{'group':'C','classifier_seed':42,'synthetic':True},
        'schema':pipeline.schema,'audit_sha256':'synthetic-audit',
        'prototype_manifest_sha256':'synthetic-prototypes',
        'locked_model_sha256':sha256(locked_model) if locked_model else None,
        'files':{name:sha256(out/name) for name in ('features.npy','samples.csv')}})
    return out


def run_smoke(out):
    out=new_directory(out)
    train=synthetic_cache(out/'train','detector_train',400,1)
    cal=synthetic_cache(out/'calibration','detector_calibration',180,2)
    fitted=fit(train,cal,out/'fit',settings={'c_grid':[.1,1.],'max_iter':1000})
    official=synthetic_cache(out/'test','official_val',180,3,fitted/'model.json')
    values=evaluate(official,fitted/'model.json',out/'evaluation',True)
    write_json(out/'SYNTHETIC_ONLY.json',{'synthetic_only':True,'four_metrics_x100':values,
        'purpose':'Implementation verification; not C classifier plant experiment results'})
    return values
