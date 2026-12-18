"""Prototype building, compact feature export, detector fitting and evaluation."""
from __future__ import annotations
import csv
import platform
from pathlib import Path
import numpy as np
from .common import new_directory, output_path, read_json, write_json, sha256, verify_files
from .teacher import teacher_group
from .taxonomy import Taxonomy
from .features import FeaturePipeline, select_columns
from .detectors import fit_detector, predict_detector
from .metrics import report


def build_prototypes(cfg,audit_path,out,device='cuda',batch_size=32,workers=8):
    from .teacher import Teacher
    from .data import checked_records,loader
    rows=checked_records(cfg,'classifier_train',audit_path)
    teacher=Teacher(cfg,device,need_teacher=False,need_embedding=True)
    taxonomy=Taxonomy.from_mapping(teacher.provenance['mapping'])
    out=new_directory(out)
    sums=None;counts=np.zeros(len(taxonomy.names),dtype=np.int64)
    for step,(images,indices) in enumerate(loader(rows,teacher.size,batch_size,workers,device)):
        features=teacher.embeddings(images)
        if not np.isfinite(features).all(): raise ValueError('Nonfinite prototype embedding')
        if sums is None: sums=np.zeros((len(counts),features.shape[1]),dtype=np.float64)
        labels=np.asarray([rows[i]['target'] for i in indices.tolist()])
        # Mean raw features, then normalize the species mean (document/Q2 convention).
        np.add.at(sums,labels,features); np.add.at(counts,labels,1)
        if step%100==0: print(f'prototype batches={step}, images={int(counts.sum())}',flush=True)
    if sums is None or np.any(counts==0): raise ValueError('Missing prototype species')
    from .features import unit
    prototypes=unit(sums/counts[:,None]).astype(np.float32)
    np.savez_compressed(output_path(out/'prototypes.npz'),prototypes=prototypes,counts=counts)
    write_json(out/'manifest.json',{
        'kind':'tlfd_prototypes','source_split':'classifier_train',
        'provenance':teacher.provenance,'encoder_spec':teacher.encoder_spec,
        'audit_sha256':sha256(audit_path),
        'samples':len(rows),'classes':len(counts),'dimension':prototypes.shape[1],
        'aggregation':'normalize(mean(raw_embedding))',
        'files':{'prototypes.npz':sha256(out/'prototypes.npz')}})
    return out


def shared_mae(manifest, provenance, encoder_spec, legacy_config):
    """Only raw, frozen MAE embeddings can cross classifier boundaries."""
    source = manifest['provenance']
    if source.get('group') not in ('C','D') or not encoder_spec:
        return False
    if any(p.get('prototype_encoder') != 'pretrained' for p in (source, provenance)):
        return False
    for key in ('pretrained_sha256','mapping','image_size','preprocessing'):
        if key not in source or source[key] != provenance.get(key):
            return False
    spec = manifest.get('encoder_spec')
    if spec is None:
        # Original C manifests bind the run config by digest, but omit pooling.
        if (source['group'] != 'C' or not legacy_config or not Path(legacy_config).is_file()
                or sha256(legacy_config) != source.get('classifier_config_sha256')):
            return False
        run = read_json(legacy_config)
        spec = {k:run.get(k) for k in ('model','global_pool')}
    return spec == encoder_spec


def load_prototypes(path,provenance,audit_path,encoder_spec=None,legacy_config=None):
    path=Path(path); manifest=read_json(path/'manifest.json')
    if encoder_spec is None and 'model' in provenance and 'global_pool' in provenance:
        encoder_spec={key:provenance[key] for key in ('model','global_pool')}
    verify_files(path,manifest)
    if manifest['kind']!='tlfd_prototypes' or manifest['source_split']!='classifier_train':
        raise ValueError('Prototypes must come from classifier_train')
    if ('prototypes.npz' not in manifest['files'] or manifest['audit_sha256']!=sha256(audit_path)
            or manifest.get('aggregation')!='normalize(mean(raw_embedding))'):
        raise ValueError('Prototype checksum, aggregation or data identity mismatch')
    if manifest['provenance']!=provenance and not shared_mae(
            manifest,provenance,encoder_spec,legacy_config):
        raise ValueError('Prototype encoder/classifier/map/data identity mismatch')
    if encoder_spec and manifest.get('encoder_spec',encoder_spec)!=encoder_spec:
        raise ValueError('Prototype model or pooling mismatch')
    with np.load(path/'prototypes.npz',allow_pickle=False) as data:
        prototypes=data['prototypes'].copy(); counts=data['counts']
    n=len(provenance['mapping'])
    if (prototypes.shape!=(n,manifest['dimension']) or manifest['classes']!=n
            or counts.shape!=(n,) or np.any(counts<=0) or counts.sum()!=manifest['samples']
            or not np.isfinite(prototypes).all()):
        raise ValueError('Invalid prototype matrix or counts')
    return prototypes,sha256(path/'manifest.json')


def load_cache(directory,expected_split=None):
    directory=Path(directory); m=read_json(directory/'manifest.json')
    if m.get('kind')!='tlfd_features' or m.get('complete') is not True:
        raise ValueError('Incomplete/unrecognized feature cache')
    if expected_split and m['split']!=expected_split: raise ValueError(f'Expected {expected_split} cache')
    verify_files(directory,m)
    x=np.load(directory/'features.npy',mmap_mode='r',allow_pickle=False)
    with (directory/'samples.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('target','prediction','error'): r[k]=int(r[k])
        if r['error']!=int(r['target']!=r['prediction']): raise ValueError('Cache errors differ from classifier decisions')
    if x.shape!=(len(rows),len(m['schema']['names'])) or len(rows)!=m['samples'] or not np.isfinite(x).all():
        raise ValueError('Cache shape or finiteness invalid')
    if len({r['sample_key'] for r in rows})!=len(rows): raise ValueError('Duplicate cache sample IDs')
    return m,x,np.asarray([r['error'] for r in rows],dtype=np.int64),rows


def cache_identity(m):
    return {k:m[k] for k in ('provenance','schema','audit_sha256','prototype_manifest_sha256')}


def validate_source(meta, cfg=None):
    source=meta.get('provenance',{})
    group=source.get('group')
    if group not in ('C','D') or meta.get('schema',{}).get('temperature')!=1:
        raise ValueError('Expected C or D features with T=1')
    teacher_group(source)
    if group=='D' and not source.get('synthetic'):
        if (source.get('loss'),source.get('native_confidence'),source.get('feature_probabilities')) != (
                'l2','max_sigmoid','softmax(logits)'):
            raise ValueError('Expected D BCE teacher with Softmax TLFD features')
    if cfg is not None:
        if group!=teacher_group(cfg) or ('classifier_seed' in cfg and
                                         source.get('classifier_seed')!=cfg['classifier_seed']):
            raise ValueError('Classifier group or seed differs from requested config')
        if (source.get('prototype_encoder','pretrained')!=cfg.get('prototype_encoder','pretrained')
                or meta['schema']['pnorm']!=cfg.get('pnorm',2.0)):
            raise ValueError('Feature config mismatch')
        # Cache-only fitting can run on a host without the image model files.
        for key in ('checkpoint','classifier_config','pretrained'):
            if cfg.get(key) and Path(cfg[key]).is_file() and sha256(cfg[key])!=source.get(key+'_sha256'):
                raise ValueError(f'Cache differs from configured {key}')
    return group


def require_model(path):
    m=read_json(path)
    if (m.get('kind')!='tlfd_locked_detector' or m.get('official_val_used') is not False
            or m.get('group') not in ('C','D') or m['group']!=validate_source(m.get('cache_identity',{}))):
        raise ValueError('Expected locked TLFD model with matching C/D identity')
    return m


def export_features(cfg,split,audit_path,out,prototype_dir=None,groups=('global','taxonomy','prototype'),
                    device='cuda',batch_size=32,workers=8,allow_official=False,model_path=None):
    if split not in ('detector_train','detector_calibration','official_val'):
        raise ValueError('Feature export only supports detector development/test splits')
    if split=='official_val' and (not allow_official or model_path is None):
        raise ValueError('Final export requires --allow-official-val and an already locked --model')
    from .teacher import Teacher
    from .data import checked_records,loader
    teacher=Teacher(cfg,device,need_embedding='prototype' in groups)
    tax=Taxonomy.from_mapping(teacher.provenance['mapping'])
    prototypes,proto_hash=None,None
    if 'prototype' in groups:
        if prototype_dir is None: raise ValueError('--prototypes required for prototype feature group')
        prototypes,proto_hash=load_prototypes(prototype_dir,teacher.provenance,audit_path,
                                              teacher.encoder_spec,cfg.get('legacy_prototype_config'))
    pipeline=FeaturePipeline(tax,groups,prototypes,cfg.get('pnorm',2.0))
    meta={'provenance':teacher.provenance,'schema':pipeline.schema,
          'audit_sha256':sha256(audit_path),'prototype_manifest_sha256':proto_hash}
    if split=='official_val':
        locked=require_model(model_path)
        if meta!=locked['cache_identity']: raise ValueError('Final export identity differs from locked development model')
        if 'suite' in locked and not locked.get('pair_members') and not teacher.provenance.get('synthetic'):
            raise ValueError('Freeze Q2 --pairs during suite fit before official export')
    rows=checked_records(cfg,split,audit_path)
    out=new_directory(out)
    features=np.lib.format.open_memmap(output_path(out/'features.npy'),mode='w+',dtype=np.float32,
                                       shape=(len(rows),len(pipeline.names)))
    with output_path(out/'samples.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['sample_key','target','prediction','error'])
        for step,(images,indices) in enumerate(loader(rows,teacher.size,batch_size,workers,device)):
            z,h=teacher.forward(images)
            # Raw classifier logits define errors. The shared feature pipeline
            # computes softmax(z) at T=1, including for the BCE-trained D teacher.
            idx=indices.numpy();pred=z.argmax(axis=1)
            features[idx]=pipeline.transform(z,h)
            for i,yp in zip(idx,pred):
                target=rows[i]['target']; writer.writerow([rows[i]['sample_key'],target,int(yp),int(yp!=target)])
            if step%100==0: print(f'{split}: exported batch={step}',flush=True)
    features.flush();del features
    write_json(out/'manifest.json',dict(meta,kind='tlfd_features',complete=True,split=split,samples=len(rows),
        locked_model_sha256=sha256(model_path) if split=='official_val' else None,
        files={name:sha256(out/name) for name in ('features.npy','samples.csv')}))
    return out


def fit(train_dir,calibration_dir,out,variant='full',detector='logistic',settings=None,seed=0,cfg=None):
    train,tx,ty,tr=load_cache(train_dir,'detector_train')
    cal,vx,vy,vr=load_cache(calibration_dir,'detector_calibration')
    if cache_identity(train)!=cache_identity(cal): raise ValueError('Train/calibration caches differ in source or feature definition')
    group=validate_source(train,cfg)
    if {r['sample_key'] for r in tr}&{r['sample_key'] for r in vr}: raise ValueError('Train/calibration sample overlap')
    columns,names=select_columns(train['schema']['names'],variant)
    out=new_directory(out)
    model=fit_detector(detector,np.asarray(tx[:,columns]),ty,np.asarray(vx[:,columns]),vy,settings or {},seed)
    model.update(kind='tlfd_locked_detector',detector=detector,group=group,variant=variant,columns=columns,feature_names=names,
        cache_identity=cache_identity(train),training_settings=settings or {},
        training_manifest_sha256=sha256(Path(train_dir)/'manifest.json'),
        calibration_manifest_sha256=sha256(Path(calibration_dir)/'manifest.json'),
        python=platform.python_version(),numpy_version=np.__version__,
        classifier_frozen=True,official_val_used=False)
    write_json(out/'model.json',model)
    write_json(out/'training_history.json',model['history'])
    scores=predict_detector(model,np.asarray(vx[:,columns]))
    report(out,vy,scores,f'TLFD-{variant}-{detector}',vr,
           {'group':group,'split':'detector_calibration','development_only':True,'model_sha256':sha256(out/'model.json')})
    return out


def evaluate(cache_dir,model_path,out,allow_official=False):
    model=require_model(model_path)
    cache,x,y,rows=load_cache(cache_dir)
    if cache['split'] not in ('official_val','detector_calibration'):
        raise ValueError('Evaluate only calibration or official_val')
    if cache['split']=='official_val':
        if not allow_official: raise ValueError('Final evaluation needs --allow-official-val')
        if cache.get('locked_model_sha256')!=sha256(model_path):
            raise ValueError('Official cache was not exported for this locked model')
    if cache_identity(cache)!=model['cache_identity']: raise ValueError('Cache/model identity mismatch')
    out=new_directory(out)
    scores=predict_detector(model,np.asarray(x[:,model['columns']]))
    values=report(out,y,scores,f"TLFD-{model['variant']}-{model['detector']}",rows,
        {'group':model['group'],'split':cache['split'],'model_sha256':sha256(model_path),'official_val_used':cache['split']=='official_val'})
    write_json(out/'evaluation_manifest.json',{'group':model['group'],'model_sha256':sha256(model_path),
        'cache_manifest_sha256':sha256(Path(cache_dir)/'manifest.json'),'split':cache['split'],
        'classifier_seed':cache['provenance']['classifier_seed'], 'detector_seed':model['seed']})
    return values
