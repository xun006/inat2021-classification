"""Read-only C/D teacher reconstruction with a separate prototype encoder."""
from __future__ import annotations
from pathlib import Path
import copy
import json
import math
from .common import read_json, sha256


def teacher_group(cfg):
    group = cfg.get('group', 'C')  # original C configs have no group field
    if group not in ('C', 'D'):
        raise ValueError('TLFD supports classifier groups C and D')
    mode = cfg.get('prototype_encoder', 'pretrained')
    if mode not in ('pretrained', 'classifier_' + group.lower()):
        raise ValueError(f'Incompatible prototype_encoder={mode} for group={group}')
    return group


def verified_configs(saved, run, backbone_sha256):
    """Normalize legacy metadata in memory only, after verifying MAE identity."""
    sc = copy.deepcopy(saved['config'])
    run = copy.deepcopy(run)
    recorded = saved.get('pretrained_sha256')
    initialization_id = saved.get('initialization_id')
    hashes = []
    if recorded:
        hashes.append(recorded)
    if initialization_id:
        prefix, separator, digest = initialization_id.partition(':')
        if not separator or prefix != 'plantclef_sha256':
            raise ValueError('Checkpoint does not record a PlantCLEF-MAE initialization identity')
        hashes.append(digest)
    if not hashes or any(digest != backbone_sha256 for digest in hashes):
        raise ValueError('MAE initialization checksum missing or different from checkpoint')

    backfilled = []
    for label, config in (('checkpoint', sc), ('run_config', run)):
        if 'initialization' not in config:
            config['initialization'] = 'plantclef'
            backfilled.append(label + '.initialization')
        elif config['initialization'] != 'plantclef':
            raise ValueError(f'{label} initialization conflicts with PlantCLEF-MAE: '
                             f"{config['initialization']!r}")
    return sc, run, backfilled


def verify_best_selection(ckpt, saved):
    """Verify the first classifier_val Top-1 maximum without altering the checkpoint."""
    kind = saved.get('kind')
    version = saved.get('format_version')
    # Old Classifier/run.py stored optimizer in both best.pt and last.pt.
    # Classifier.checkpoint.load infers "last" for either of those v1 files.
    ambiguous = (version == 1 and kind == 'last' and
                 'adapter' in saved and 'optimizer' in saved)
    if kind != 'best' and not ambiguous:
        raise ValueError(f'Expected a best checkpoint: {ckpt} (format={version}, kind={kind!r})')
    history = ckpt.with_name('history.jsonl')
    if not history.is_file():
        if ambiguous:
            raise ValueError(f'Legacy best.pt includes optimizer state. Restore the matching '
                             f'{history} to verify classifier_val selection.')
        return False

    try:
        scores = {}
        for line in history.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            epoch, score = row['epoch'], float(row['val']['top1'])
            if type(epoch) is not int or epoch in scores or not math.isfinite(score):
                raise ValueError('Invalid or duplicate epoch, or nonfinite Top-1')
            scores[epoch] = score
        if not scores:
            raise ValueError('Empty training history')
        saved_epoch, saved_score = saved['epoch'], float(saved['best'])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Cannot verify best.pt against {history}: {exc}') from exc
    # The training loop saves only strict improvements, including in tied runs.
    best_epoch = max(scores, key=lambda e: (scores[e], -e))
    best = scores[best_epoch]
    if (type(saved_epoch) is not int or saved_epoch != best_epoch
            or not math.isclose(saved_score, best, rel_tol=0, abs_tol=1e-7)):
        raise ValueError(f'best.pt does not match {history}: expected epoch={best_epoch}, '
                         f'top1={best}; checkpoint epoch={saved_epoch}, best={saved_score}')
    if ambiguous:
        print(f'[compat] Verified legacy best.pt with optimizer against {history}: '
              f'epoch={best_epoch}, top1={best}', flush=True)
    return True


def load_spec(cfg):
    # Trusted, locally trained checkpoint; repository format contains Python RNG state.
    from Classifier.checkpoint import load
    from Classifier.protocol import GROUPS
    group = teacher_group(cfg)
    ckpt=Path(cfg['checkpoint'])
    if ckpt.name!='best.pt': raise ValueError('Use classifier_val-selected best.pt')
    saved=load(ckpt)
    history_verified=verify_best_selection(ckpt,saved)
    backbone=sha256(cfg['pretrained'])
    sc,run,backfilled=verified_configs(saved,read_json(cfg['classifier_config']),backbone)
    # In this repository loss="l2" selects sigmoid_bce_loss (Classifier.engine).
    # Legacy D metadata can omit the group and tuning mode. A BCE head alone
    # could also be group B, so require evidence of the QKV LoRA adapter.
    if group == 'D':
        state = saved.get('model_state', {})
        has_lora = ('head.weight' in state and
                    all(f'blocks.0.attn.qkv.{k}.weight' in state for k in ('a', 'b')))
        for label, record in (('checkpoint', sc), ('run_config', run)):
            if record.get('loss') == 'l2' and has_lora:
                for key in ('group', 'tuning_mode', 'native_confidence'):
                    if key not in record:
                        record[key] = group if key == 'group' else GROUPS[group][key]
                        backfilled.append(label + '.' + key)
            if record.get('native_confidence') == 'max_sigmoid_probability':
                record['native_confidence'] = 'max_sigmoid'
    if backfilled:
        print('[compat] Verified PlantCLEF-MAE SHA256; backfilled in memory: '
              + ', '.join(backfilled), flush=True)
    required={'group':group, **GROUPS[group]}
    for key,value in required.items():
        if key!='protocol' and sc.get(key)!=value:
            raise ValueError(f'Expected {group} checkpoint: {key}={value}')
        if any(key in record and record[key]!=value for record in (sc,run)):
            raise ValueError(f'Expected {group} classifier metadata: {key}={value}')
    for key in ('group','loss','tuning_mode','initialization','model','global_pool','image_size','num_classes','rank','alpha','lora_dropout','seed'):
        if key not in sc or key not in run or run[key]!=sc[key]: raise ValueError(f'Run config/checkpoint mismatch: {key}')
    if group == 'D' and sc.get('bce_reduction','mean') != run.get('bce_reduction','mean'):
        raise ValueError('Run config/checkpoint mismatch: bce_reduction')
    if cfg.get('classifier_seed',sc['seed']) != sc['seed']:
        raise ValueError('Unexpected classifier seed')
    mapping=read_json(cfg['class_map'])
    if mapping!=saved['mapping'] or len(mapping)!=sc['num_classes']:
        raise ValueError('Class map differs from checkpoint')
    sc['pretrained']=cfg['pretrained']
    provenance={'group':group,'classifier_seed':sc['seed'],'checkpoint_sha256':sha256(ckpt),
                'pretrained_sha256':backbone,'mapping':mapping,
                'metadata_backfilled':backfilled,
                'classifier_config_sha256':sha256(cfg['classifier_config']),
                'image_size':sc['image_size'],'classifier_val_selection_verified':history_verified,
                'prototype_encoder':cfg.get('prototype_encoder','pretrained'),
                'preprocessing':'resize(round(size*256/224))-centercrop-bicubic-imagenet-normalize'}
    # Keep the original C cache identity unchanged for already locked models.
    if group == 'D':
        provenance.update(loss=sc['loss'],native_confidence=sc['native_confidence'],
                          feature_probabilities='softmax(logits)',model=sc['model'],
                          global_pool=sc['global_pool'])
    return sc,saved,provenance


class Teacher:
    def __init__(self,cfg,device='cuda',need_teacher=True,need_embedding=True):
        import torch
        from Classifier.model import build_model
        from Classifier.checkpoint import restore_model
        self.torch=torch; self.device=torch.device(device)
        sc,saved,self.provenance=load_spec(cfg)
        self.encoder_spec={k:sc[k] for k in ('model','global_pool')}
        mode=self.provenance['prototype_encoder']
        self.size=sc['image_size']; self.model=None; self.encoder=None
        if need_teacher or mode!='pretrained':
            self.model,_=build_model(sc)
            restore_model(self.model,saved)
            self.model.requires_grad_(False).eval().to(self.device)
        if need_embedding:
            if mode=='pretrained':
                ec=copy.deepcopy(sc);ec.update(tuning_mode='head_only')
                self.encoder,_=build_model(ec)
                self.encoder.requires_grad_(False).eval().to(self.device)
            else: self.encoder=self.model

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
