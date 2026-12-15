"""Validated hierarchical family/genus IDs from the canonical class map."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .common import identity


@dataclass
class Taxonomy:
    names: list[str]
    genus: np.ndarray
    family: np.ndarray
    fingerprint: str

    @classmethod
    def from_mapping(cls, mapping):
        if sorted(mapping.values()) != list(range(len(mapping))) or len(mapping) < 2:
            raise ValueError('Class indices must be contiguous, at least 2 classes')
        names = sorted(mapping, key=mapping.get)
        genus, family, gs, fs = [], [], {}, {}
        for name in names:
            parts = name.split('_')
            if len(parts) != 8 or any(not p for p in parts):
                raise ValueError(f'Expected taxonId_kingdom_phylum_class_order_family_genus_species: {name}')
            # Qualify by full lineage; homonymous genus strings cannot collide.
            g, f = tuple(parts[1:7]), tuple(parts[1:6])
            genus.append(gs.setdefault(g, len(gs)))
            family.append(fs.setdefault(f, len(fs)))
        return cls(names, np.asarray(genus), np.asarray(family), identity(mapping))
