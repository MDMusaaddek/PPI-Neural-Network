
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# Amino acids used during training
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYU"

# Protein sequence validation
def validate_sequence(sequence):
    if not isinstance(sequence, str):
        raise ValueError("Protein sequence must be text.")

    sequence = sequence.strip().upper()

    if not sequence:
        raise ValueError("Protein sequence cannot be empty.")

    invalid = set(sequence) - set(AMINO_ACIDS)

    if invalid:
        raise ValueError(
            f"Invalid amino acid characters: {invalid}"
        )

    return sequence


# Amino acid composition
def amino_fraction(sequence):
    sequence = validate_sequence(sequence)

    return {
        aa: round(sequence.count(aa) / len(sequence) * 100, 3)
        for aa in AMINO_ACIDS
    }


# Physicochemical properties
def extract_properties(sequence):
    sequence = validate_sequence(sequence)

    analysis = ProteinAnalysis(sequence)

    helix, turn, sheet = analysis.secondary_structure_fraction()

    return {
        "MolecularWeight": analysis.molecular_weight(),
        "Aromaticity": analysis.aromaticity(),
        "IsoelectricPoint": analysis.isoelectric_point(),
        "Helix": helix,
        "Turn": turn,
        "Sheet": sheet
    }


# Extract features for one protein pair
def extract_pair_features(sequence1, sequence2):

    sequence1 = validate_sequence(sequence1)
    sequence2 = validate_sequence(sequence2)

    features = {}

    features["length_seq1"] = len(sequence1)
    features["length_seq2"] = len(sequence2)

    for aa, value in amino_fraction(sequence1).items():
        features[f"seq1_{aa}"] = value

    for aa, value in amino_fraction(sequence2).items():
        features[f"seq2_{aa}"] = value

    for name, value in extract_properties(sequence1).items():
        features[f"seq1_{name}"] = value

    for name, value in extract_properties(sequence2).items():
        features[f"seq2_{name}"] = value

    return features


# Create model-ready feature dataframe
def create_feature_dataframe(sequence1, sequence2, feature_columns):

    features = extract_pair_features(sequence1, sequence2)

    dataframe = pd.DataFrame([features])

    # Preserve exact training feature order
    dataframe = dataframe.reindex(columns=feature_columns)

    if dataframe.isnull().any().any():
        raise ValueError("Some expected model features are missing.")

    return dataframe
