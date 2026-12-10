"""Taxonomy parsing and validation for the Q2 fine-grained analysis."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Taxon:
    class_index: int
    class_name: str
    taxon_id: str
    kingdom: str
    phylum: str
    class_rank: str
    order: str
    family: str
    genus: str
    species: str
    parse_status: str = "ok"

    def as_row(self) -> dict:
        return asdict(self)


def parse_class_name(class_index: int, class_name: str) -> Taxon:
    """Parse the repository's ``id_kingdom_..._genus_species`` folder name."""
    parts = str(class_name).split("_", 7)
    if len(parts) != 8 or any(not value for value in parts[:7]):
        return Taxon(
            class_index=int(class_index), class_name=str(class_name), taxon_id="",
            kingdom="", phylum="", class_rank="", order="", family="",
            genus="", species="", parse_status="unparsed",
        )
    return Taxon(
        class_index=int(class_index), class_name=str(class_name), taxon_id=parts[0],
        kingdom=parts[1], phylum=parts[2], class_rank=parts[3], order=parts[4],
        family=parts[5], genus=parts[6], species=parts[7],
    )


def build_taxonomy(class_to_idx: dict[str, int]) -> dict[int, Taxon]:
    values = sorted(class_to_idx.values())
    if values != list(range(len(values))):
        raise ValueError("class_to_idx must contain contiguous indices starting at zero")
    taxonomy = {
        int(index): parse_class_name(index, name)
        for name, index in class_to_idx.items()
    }
    if len(taxonomy) != len(class_to_idx):
        raise ValueError("class_to_idx contains duplicate class indices")
    return taxonomy


def taxonomy_relation(true_taxon: Taxon, predicted_taxon: Taxon) -> str:
    if true_taxon.class_index == predicted_taxon.class_index:
        return "correct_species"
    if true_taxon.parse_status != "ok" or predicted_taxon.parse_status != "ok":
        return "unparsed"
    if true_taxon.genus == predicted_taxon.genus:
        return "same_genus"
    if true_taxon.family == predicted_taxon.family:
        return "same_family_different_genus"
    return "different_family"


def genus_sizes(taxonomy: dict[int, Taxon]) -> dict[str, int]:
    result: dict[str, int] = {}
    for taxon in taxonomy.values():
        if taxon.parse_status == "ok":
            result[taxon.genus] = result.get(taxon.genus, 0) + 1
    return result


def taxonomy_audit_rows(taxonomy: dict[int, Taxon]) -> list[dict]:
    sizes = genus_sizes(taxonomy)
    rows = []
    seen_taxon_ids: dict[str, int] = {}
    for index in sorted(taxonomy):
        taxon = taxonomy[index]
        if taxon.taxon_id:
            seen_taxon_ids[taxon.taxon_id] = seen_taxon_ids.get(taxon.taxon_id, 0) + 1
    for index in sorted(taxonomy):
        taxon = taxonomy[index]
        row = taxon.as_row()
        row.update(
            genus_species_count=sizes.get(taxon.genus, 0),
            multi_species_genus=int(sizes.get(taxon.genus, 0) >= 2),
            duplicate_taxon_id=int(bool(taxon.taxon_id) and seen_taxon_ids[taxon.taxon_id] > 1),
        )
        rows.append(row)
    return rows
