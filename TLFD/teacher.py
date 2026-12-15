"""Read-only C teacher reconstruction; prototype encoder is explicitly identified."""
from __future__ import annotations
from pathlib import Path
import copy
from .common import read_json, sha256


def load_spec(cfg):
    import torch
    # Trusted, locally trained checkpoint; repository format contains Python RNG state.
    from Classifier.checkpoint import load
    ckpt=Path(cfg['checkpoint'])
    if ckpt.name!='best.pt': raise ValueError('Use classifier_val-selected best.pt')
    saved=load(ckpt)
    sc=saved['config']
    required={'group':'C','loss':'ce','tuning_mode':'lora_head','initialization':'plantclef',
              'native_confidence':'max_softmax'}
    for key,value in required.items():
        if sc.get(key)!=value: raise ValueError(f'Expected C checkpoint: {key}={value}')
    run=read_json(cfg['classifier_config'])
    for key in ('group','loss','tuning_mode','initialization','model','global_pool','image_size','num_classes','rank','alpha','lora_dropout','seed'):
        if key not in run or run[key]!=sc[key]: raise ValueError(f'Run config/checkpoint mismatch: {key}')
    mapping=read_json(cfg['class_map'])
    if mapping!=saved['mapping'] or len(mapping)!=sc['num_classes']:
        raise ValueError('Class map differs from checkpoint')
    backbone=sha256(cfg['pretrained'])
    expected=saved.get('pretrained_sha256') or saved.get('initialization_id','').split(':')[-1]
    if backbone!=expected: raise ValueError('MAE initialization checksum differs from checkpoint')
    sc=copy.deepcopy(sc); sc['pretrained']=cfg['pretrained']
    history=ckpt.parent/'history.jsonl'
    history_verified=False
    if history.exists():
        import json
        records=[json.loads(line) for line in history.read_text(encoding='utf-8').splitlines() if line.strip()]
        best=max(r['val']['top1'] for r in records)
        epoch=next(r['epoch'] for r in records if r['val']['top1']==best)
        if saved['epoch']!=epoch or abs(float(saved['best'])-best)>1e-7:
            raise ValueError('best.pt does not match best validation epoch')
        history_verified=True
    provenance={'group':'C','classifier_seed':sc['seed'],'checkpoint_sha256':sha256(ckpt),
                'pretrained_sha256':backbone,'mapping':mapping,
                'classifier_config_sha256':sha256(cfg['classifier_config']),
                'image_size':sc['image_size'],'classifier_val_selection_verified':history_verified,
                'prototype_encoder':cfg.get('prototype_encoder','pretrained'),
                'preprocessing':'resize(round(size*256/224))-centercrop-bicubic-imagenet-normalize'}
    return sc,saved,provenance


class Teacher:
    def __init__(self,cfg,device='cuda',need_teacher=True,need_embedding=True):
        import torch
        from Classifier.model import build_model
        from Classifier.checkpoint import restore_model
        self.torch=torch; self.device=torch.device(device)
        sc,saved,self.provenance=load_spec(cfg)
        self.size=sc['image_size']; self.model=None; self.encoder=None
        if need_teacher or cfg.get('prototype_encoder','pretrained')=='classifier_c':
            self.model,_=build_model(sc)
            restore_model(self.model,saved)
            self.model.requires_grad_(False).eval().to(self.device)
        if need_embedding:
            mode=cfg.get('prototype_encoder','pretrained')
            if mode=='pretrained':
                ec=copy.deepcopy(sc);ec.update(tuning_mode='head_only')
                self.encoder,_=build_model(ec)
                self.encoder.requires_grad_(False).eval().to(self.device)
            elif mode=='classifier_c': self.encoder=self.model
            else: raise ValueError('prototype_encoder must be pretrained or classifier_c')

    def _embedding(self,model,images):
        return model.forward_head(model.forward_features(images),pre_logits=True)

    def forward(self,images):
        with self.torch.inference_mode():
            images=images.to(self.device)
            h=self._embedding(self.model,images)
            logits=self.model.head(h)
            embedding=h if self.encoder is self.model else (
                self._embedding(self.encoder,images) if self.encoder is not None else None)
            return logits.float().cpu().numpy(),None if embedding is None else embedding.float().cpu().numpy()

    def embeddings(self,images):
        with self.torch.inference_mode():
            return self._embedding(self.encoder,images.to(self.device)).float().cpu().numpy()
