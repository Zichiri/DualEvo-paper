"""Evaluate saved predictions at the fixed cutoff recorded during inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, roc_auc_score

from .io import load_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-run", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.prediction_run / "run.json").read_text())
    threshold = metadata["configuration"]["classification_threshold"]
    labels = load_labels(args.labels)
    with (args.prediction_run / "sites.csv").open(newline="") as handle:
        ids = [row["Protein_ID"] for row in csv.DictReader(handle)]
    truth, probability = [], []
    for pid in ids:
        with np.load(args.prediction_run / "predictions" / f"{pid}.npz") as data:
            prediction = data["final"]
        target = np.asarray(labels[pid])
        if target.shape != prediction.shape or not np.isin(target, (0, 1)).all():
            raise ValueError(f"Invalid labels or length mismatch for {pid}")
        truth.append(target)
        probability.append(prediction)
    truth, probability = np.concatenate(truth), np.concatenate(probability)
    binary = probability >= threshold
    result = {"profile": metadata["profile"], "proteins": len(ids), "residues": len(truth),
              "classification_threshold": threshold,
              "AUPR": float(average_precision_score(truth, probability)),
              "AUC": float(roc_auc_score(truth, probability)),
              "Precision": float(precision_score(truth, binary, zero_division=0)),
              "Recall": float(recall_score(truth, binary, zero_division=0)),
              "F1": float(f1_score(truth, binary, zero_division=0))}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
