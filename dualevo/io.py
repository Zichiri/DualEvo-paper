"""External feature loading and fixed structural-prior calculation."""

import hashlib
import json
from pathlib import Path
import pickle
import re

import numpy as np
import torch


def read_ids(path):
    ids = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("The ID file must contain nonempty, unique IDs")
    for pid in ids:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", pid):
            raise ValueError(f"Unsupported protein ID: {pid}")
    return ids


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def load_labels(path):
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with path.open("rb") as handle:
        return pickle.load(handle)


def prepare_features(feature_root, pid, use_msa, device):
    root = Path(feature_root)
    esmc = np.load(root / "esmc_npy" / f"{pid}.npy")[1:-1].astype(np.float32)
    dssp = np.load(root / "DSSP" / f"{pid}_dssp.npy").astype(np.float32)
    length = len(esmc)
    if esmc.shape != (length, 1152) or dssp.shape != (length, 14):
        raise ValueError(f"ESMC/DSSP shape mismatch for {pid}: {esmc.shape}, {dssp.shape}")
    parts = [esmc, dssp]
    if use_msa:
        for pooling in ("Query", "Mean", "Weighted"):
            path = root / "MSA_Feature" / pooling / f"msa_{pid}.npz"
            with np.load(path, allow_pickle=True) as data:
                embedding = data["emb"][1:].astype(np.float32)
            if embedding.shape != (length, 768):
                raise ValueError(f"MSA shape mismatch for {pid}/{pooling}: {embedding.shape}")
            parts.append(embedding)
    distance = np.load(root / "map" / f"{pid}_dismap.npy").astype(np.float32)
    if distance.shape != (length, length):
        raise ValueError(f"Distance shape mismatch for {pid}: {distance.shape}")
    if not all(np.isfinite(value).all() for value in (*parts, distance)):
        raise ValueError(f"Nonfinite features for {pid}")
    if (distance < 0).any():
        raise ValueError(f"Negative distance for {pid}")
    return (
        torch.from_numpy(np.concatenate(parts, axis=1)).unsqueeze(0).to(device),
        torch.from_numpy(distance).unsqueeze(0).to(device),
        torch.ones((1, length), dtype=torch.long, device=device),
    )


class StructuralPrior:
    """Transfer labels from annotated reference enzymes using existing mappings."""

    def __init__(self, matrix_path, mappings_dir, reference_labels, tau):
        with np.load(matrix_path, allow_pickle=True) as data:
            self.matrix = data["tm_matrix"]
            self.test_ids = [str(pid) for pid in data["test_ids"]]
            self.train_ids = [str(pid) for pid in data["train_ids"]]
        if self.matrix.shape != (len(self.test_ids), len(self.train_ids)):
            raise ValueError("TM matrix dimensions do not match its ID arrays")
        if len(set(self.test_ids)) != len(self.test_ids) or len(set(self.train_ids)) != len(self.train_ids):
            raise ValueError("Duplicate IDs in TM matrix")
        self.index = {pid: index for index, pid in enumerate(self.test_ids)}
        self.mappings_dir = Path(mappings_dir)
        self.labels = load_labels(reference_labels)
        self.tau = tau

    def probability(self, pid, length):
        if pid not in self.index:
            raise ValueError(f"Query absent from TM matrix: {pid}")
        scores = self.matrix[self.index[pid]]
        numerator = np.zeros(length, dtype=np.float32)
        denominator = np.zeros(length, dtype=np.float32)
        for column in np.flatnonzero(scores >= self.tau):
            reference = self.train_ids[column]
            if reference == pid:
                raise ValueError(f"Query is also an annotated reference: {pid}")
            if reference not in self.labels:
                raise ValueError(f"Missing reference labels: {reference}")
            with np.load(self.mappings_dir / f"{pid}_{reference}.npz", allow_pickle=True) as data:
                query_positions = data["i_idx"] - 1
                reference_positions = data["j_idx"] - 1
                weight = float(data["tm_score"]) if "tm_score" in data else float(scores[column])
            if len(query_positions) != len(reference_positions):
                raise ValueError(f"Invalid residue mapping: {pid}/{reference}")
            labels = np.asarray(self.labels[reference])
            valid = ((query_positions >= 0) & (query_positions < length) &
                     (reference_positions >= 0) & (reference_positions < len(labels)))
            for query_pos, reference_pos in zip(query_positions[valid], reference_positions[valid]):
                numerator[query_pos] += weight * labels[reference_pos]
                denominator[query_pos] += weight
        np.divide(numerator, denominator, out=numerator, where=denominator != 0)
        return numerator
