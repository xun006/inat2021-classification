"""Nine document features; pluggable feature groups and ablation selection."""
from __future__ import annotations
import numpy as np

VARIANTS = {
    'global': ('global',),
    'global_taxonomy': ('global', 'taxonomy'),
    'global_prototype': ('global', 'prototype'),
    'full': ('global', 'taxonomy', 'prototype'),
}
REGISTRY = {}


def register(name):
    def decorate(cls):
        if name in REGISTRY:
            raise ValueError(f'Duplicate feature group: {name}')
        REGISTRY[name] = cls
        return cls
    return decorate


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(n <= 1e-12):
        raise ValueError('Non-finite or zero-norm feature/prototype')
    return x/n


@register('global')
class GlobalFeatures:
    names = ('logit_margin', 'entropy', 'doctor_collision', 'pnorm_max')

    def __init__(self, taxonomy, prototypes=None, pnorm=2.0):
        if not np.isfinite(pnorm) or pnorm < 1:
            raise ValueError('pnorm must be finite and >=1')
        self.pnorm = float(pnorm)

    def compute(self, c):
        z, p = c['logits'], c['probabilities']
        top = c['top2']
        centered = z-z.mean(axis=1, keepdims=True)
        # Scale before p-norm to avoid overflow; equivalent to centered/norm.
        scale = np.abs(centered).max(axis=1, keepdims=True)
        scaled = centered/np.maximum(scale, 1e-300)
        denom = np.power(np.power(np.abs(scaled), self.pnorm).sum(axis=1), 1/self.pnorm)
        normalized_max = scaled.max(axis=1)/np.maximum(denom, 1e-300)
        return np.column_stack((
            z[np.arange(len(z)), top[:, 0]]-z[np.arange(len(z)), top[:, 1]],
            -(p*c['log_probabilities']).sum(axis=1),
            np.square(p).sum(axis=1), normalized_max))


@register('taxonomy')
class TaxonomyFeatures:
    names = ('top2_same_genus', 'genus_competing_mass', 'family_competing_mass')

    def __init__(self, taxonomy, prototypes=None, pnorm=2.0):
        self.tax = taxonomy

    def compute(self, c):
        pred = c['top2'][:, 0]
        genus = self.tax.genus[None, :] == self.tax.genus[pred, None]
        family = self.tax.family[None, :] == self.tax.family[pred, None]
        genus[np.arange(len(pred)), pred] = False
        family[np.arange(len(pred)), pred] = False
        return np.column_stack((
            self.tax.genus[pred] == self.tax.genus[c['top2'][:, 1]],
            (c['probabilities']*genus).sum(axis=1),
            (c['probabilities']*family).sum(axis=1)))


@register('prototype')
class PrototypeFeatures:
    names = ('predicted_prototype_cosine', 'same_genus_prototype_margin')

    def __init__(self, taxonomy, prototypes=None, pnorm=2.0):
        if prototypes is None or len(prototypes) != len(taxonomy.names):
            raise ValueError('Prototype group needs one prototype per class')
        self.tax, self.prototypes = taxonomy, unit(prototypes)

    def compute(self, c):
        h = unit(c['embeddings'])
        if h.shape[1] != self.prototypes.shape[1]:
            raise ValueError('Query and prototype embedding dimensions differ')
        pred = c['top2'][:, 0]
        similarity = h@self.prototypes.T
        own = similarity[np.arange(len(pred)), pred]
        mask = self.tax.genus[None, :] == self.tax.genus[pred, None]
        mask[np.arange(len(pred)), pred] = False
        competitor = np.where(mask, similarity, -np.inf).max(axis=1)
        # Empty competitor set (singleton genus): neutral margin 0, fixed upfront.
        margin = np.where(mask.any(axis=1), own-competitor, 0.0)
        return np.column_stack((own, margin))


class FeaturePipeline:
    def __init__(self, taxonomy, groups=('global', 'taxonomy', 'prototype'), prototypes=None, pnorm=2.0):
        if not groups or len(set(groups)) != len(groups):
            raise ValueError('Feature groups must be nonempty and unique')
        self.groups = tuple(groups)
        self.classes = len(taxonomy.names)
        self.modules = [REGISTRY[g](taxonomy, prototypes, pnorm) for g in groups]
        self.names = [n for module in self.modules for n in module.names]
        self.schema = {'version': 1, 'groups': list(groups), 'names': self.names,
                       'pnorm': float(pnorm), 'temperature': 1.0,
                       'doctor': 'sum(p**2)', 'singleton_genus_margin': 0.0,
                       'taxonomy_sha256': taxonomy.fingerprint}

    def transform(self, logits, embeddings=None):
        z = np.asarray(logits, dtype=np.float64)
        if z.ndim != 2 or z.shape[1] < 2 or not np.isfinite(z).all():
            raise ValueError('Expected finite NxK logits, K>=2')
        if z.shape[1] != self.classes:
            raise ValueError('Logit class count mismatch')
        shifted = z-z.max(axis=1, keepdims=True)
        logp = shifted-np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        # Stable class-index tie break agrees with argmax for the first entry.
        top2 = np.argsort(-z, axis=1, kind='stable')[:, :2]
        context = dict(logits=z, probabilities=np.exp(logp), log_probabilities=logp,
                       top2=top2, embeddings=embeddings)
        result = np.column_stack([m.compute(context) for m in self.modules])
        if result.shape != (len(z), len(self.names)) or not np.isfinite(result).all():
            raise ValueError('Invalid extracted features')
        return result.astype(np.float32)


def select_columns(names, variant):
    wanted = [n for g in VARIANTS[variant] for n in REGISTRY[g].names]
    missing = set(wanted)-set(names)
    if missing:
        raise ValueError(f'Cache is missing feature columns: {sorted(missing)}')
    return [names.index(n) for n in wanted], wanted
