from dataclasses import dataclass

import numpy as np


def unique_names(values, label):
    names = np.asarray(values).astype(str)
    if names.ndim != 1 or not len(names) or any(not n or n == "nan" for n in names):
        raise ValueError(f"{label} must be a nonempty one-dimensional identifier array")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {label}; resolve identifiers before loading")
    return names


def count_matrix(values, label):
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 2 or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError(f"{label} must be a finite, nonnegative raw count matrix")
    return result


@dataclass
class Section:
    name: str
    counts: np.ndarray
    genes: np.ndarray
    spot_ids: np.ndarray
    spatial: np.ndarray
    image_features: np.ndarray
    image_valid: np.ndarray
    protein: np.ndarray | None = None
    proteins: np.ndarray | None = None

    def validate(self):
        self.genes = unique_names(self.genes, "genes")
        self.spot_ids = unique_names(self.spot_ids, "spots")
        self.counts = count_matrix(self.counts, "RNA")
        n = len(self.spot_ids)
        if self.counts.shape != (n, len(self.genes)):
            raise ValueError(
                f"{self.name}: RNA matrix and identifier dimensions differ"
            )
        self.spatial = np.asarray(self.spatial, dtype=np.float32)
        if self.spatial.shape != (n, 2) or not np.isfinite(self.spatial).all():
            raise ValueError(
                f"{self.name}: finite (spots, 2) spatial coordinates required"
            )
        self.image_features = np.asarray(self.image_features, dtype=np.float32)
        raw_mask = np.asarray(self.image_valid)
        if raw_mask.shape != (n,) or not np.isin(raw_mask, [0, 1]).all():
            raise ValueError(f"{self.name}: image validity must be a binary vector")
        self.image_valid = raw_mask.astype(bool)
        if (
            self.image_features.shape != (n, 65)
            or not np.isfinite(self.image_features[self.image_valid]).all()
        ):
            raise ValueError(
                f"{self.name}: valid image descriptors must be finite and 65-dimensional"
            )
        self.image_features[~self.image_valid] = 0
        if self.protein is not None:
            self.proteins = unique_names(self.proteins, "proteins")
            self.protein = count_matrix(self.protein, "protein")
            if self.protein.shape != (n, len(self.proteins)):
                raise ValueError(f"{self.name}: protein dimensions differ")
        return self


def load_section(path, paired=True):
    with np.load(path, allow_pickle=False) as values:
        section = Section(
            path.stem,
            values["counts"],
            values["genes"],
            values["spot_ids"],
            values["spatial"],
            values["image_features"],
            values["image_valid"],
            values["protein"] if paired else None,
            values["proteins"] if paired else None,
        )
    section.validate()
    if len(section.spot_ids) < 2 or (section.counts.sum(1) <= 0).any():
        raise ValueError("At least two spots with positive libraries are required")
    return section
