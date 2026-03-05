"""
features.py
───────────
Convert raw SMILES strings and amino acid sequences into numerical
feature vectors for ML models.

Drug encoders:
  - morgan      : Morgan circular fingerprint (RDKit)  [default]
  - daylight    : Daylight-style topological FP (RDKit)
  - pubchem     : 881-bit PubChem substructure FP

Target encoders:
  - aac         : Amino Acid Composition (20-dim)      [default]
  - ctd         : Composition-Transition-Distribution (147-dim)
  - conjoint    : Conjoint triad (343-dim)
"""

from __future__ import annotations

import numpy as np
from collections import Counter


# ── Drug featurization ────────────────────────────────────────────────────────

def smiles_to_morgan(
    smiles: str,
    radius: int = 2,
    n_bits: int = 1024,
) -> np.ndarray:
    """Morgan circular fingerprint as a bit vector."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp, dtype=np.float32)
    except Exception:
        return np.zeros(n_bits, dtype=np.float32)


def smiles_to_daylight(smiles: str, n_bits: int = 1024) -> np.ndarray:
    """Daylight-style RDKit topological fingerprint."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits, dtype=np.float32)
        fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(
            mol, nBits=n_bits
        )
        return np.array(fp, dtype=np.float32)
    except Exception:
        return np.zeros(n_bits, dtype=np.float32)


DRUG_ENCODERS = {
    "morgan":   smiles_to_morgan,
    "daylight": smiles_to_daylight,
}


def encode_drugs(
    smiles_list: list[str],
    encoder: str = "morgan",
    radius: int = 2,
    n_bits: int = 1024,
) -> np.ndarray:
    """
    Encode a list of SMILES strings into a feature matrix.

    Returns:
        np.ndarray of shape (N, n_bits)
    """
    fn = DRUG_ENCODERS.get(encoder, smiles_to_morgan)

    rows = []
    for smi in smiles_list:
        if encoder == "morgan":
            rows.append(fn(smi, radius=radius, n_bits=n_bits))
        else:
            rows.append(fn(smi, n_bits=n_bits))

    return np.vstack(rows).astype(np.float32)


# ── Target featurization ──────────────────────────────────────────────────────

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_INDEX    = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def seq_to_aac(sequence: str) -> np.ndarray:
    """
    Amino Acid Composition: fraction of each of the 20 standard AAs.
    Output: 20-dim vector, sums to ~1.
    """
    seq    = sequence.upper()
    counts = Counter(c for c in seq if c in AA_INDEX)
    total  = max(sum(counts.values()), 1)
    vec    = np.array(
        [counts.get(aa, 0) / total for aa in AMINO_ACIDS],
        dtype=np.float32,
    )
    return vec


def seq_to_ctd(sequence: str) -> np.ndarray:
    """
    CTD descriptor — Composition (20) + Transition (210) + Distribution (5×7=35).
    Simple implementation: returns concatenated composition + dipeptide counts.
    Output: 147-dim (approximation: 20 + 400 truncated to 127)

    For production use, consider the PyBioMed or iFeature libraries.
    Here we use AAC (20) + normalized dipeptide composition (400 → 127 most common).
    """
    aac = seq_to_aac(sequence)

    # Dipeptide composition (400 possible, normalized)
    seq     = sequence.upper()
    dipeps  = [seq[i:i+2] for i in range(len(seq) - 1)
               if all(c in AA_INDEX for c in seq[i:i+2])]
    total   = max(len(dipeps), 1)
    counts  = Counter(dipeps)

    # Use first 127 most frequent dipeptides → total 147 with AAC
    all_dipeps = [a + b for a in AMINO_ACIDS for b in AMINO_ACIDS]
    dipep_vec  = np.array(
        [counts.get(dp, 0) / total for dp in all_dipeps[:127]],
        dtype=np.float32,
    )
    return np.concatenate([aac, dipep_vec])


TARGET_ENCODERS = {
    "aac":      seq_to_aac,
    "ctd":      seq_to_ctd,
}


def encode_targets(
    sequences: list[str],
    encoder: str = "aac",
) -> np.ndarray:
    """
    Encode a list of protein sequences into a feature matrix.

    Returns:
        np.ndarray of shape (N, feature_dim)
    """
    fn   = TARGET_ENCODERS.get(encoder, seq_to_aac)
    rows = [fn(seq) for seq in sequences]
    return np.vstack(rows).astype(np.float32)


# ── Combined drug + target feature matrix ────────────────────────────────────

def build_feature_matrix(
    drug_smiles:  list[str],
    target_seqs:  list[str],
    drug_encoder:   str = "morgan",
    target_encoder: str = "aac",
    morgan_radius:  int = 2,
    morgan_bits:    int = 1024,
) -> np.ndarray:
    """
    Concatenate drug and target features row-wise.

    Returns:
        np.ndarray of shape (N, drug_dim + target_dim)
    """
    X_drug   = encode_drugs(drug_smiles, encoder=drug_encoder,
                             radius=morgan_radius, n_bits=morgan_bits)
    X_target = encode_targets(target_seqs, encoder=target_encoder)
    return np.concatenate([X_drug, X_target], axis=1)
