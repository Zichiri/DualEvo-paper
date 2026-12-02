"""Run inference using publication profiles."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .io import StructuralPrior, prepare_features, read_ids, sha256
from .model import GTM


RELEASE_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="main_table", choices=(
        "main_table", "plot_analysis", "without_tmalign", "homology30", "homology40"))
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--tm-results", type=Path)
    parser.add_argument("--mappings-dir", type=Path)
    parser.add_argument("--reference-labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--top-k", type=int, help="Also save the k highest-scoring sites per query")
    args = parser.parse_args()
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive")
    config = json.loads((RELEASE_ROOT / "configs" / f"{args.profile}.json").read_text())
    structural = None
    if config["structural_refinement"]:
        if not all((args.tm_results, args.mappings_dir, args.reference_labels)):
            parser.error("This profile requires --tm-results, --mappings-dir and --reference-labels")
        structural = StructuralPrior(args.tm_results, args.mappings_dir, args.reference_labels, config["tau"])
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu explicitly for CPU inference")
    checkpoint = RELEASE_ROOT / config["checkpoint"]
    if sha256(checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA256 does not match the selected profile")
    model = GTM(use_msa=config["use_msa"]).to(args.device)
    try:
        weights = torch.load(checkpoint, map_location=args.device, weights_only=True)
    except TypeError:
        weights = torch.load(checkpoint, map_location=args.device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    ids = read_ids(args.ids)
    args.output.mkdir(parents=True, exist_ok=False)
    prediction_dir = args.output / "predictions"
    prediction_dir.mkdir()
    with (args.output / "sites.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("Protein_ID", "Length", "Predicted_Sites", "Top_K_Sites"))
        writer.writeheader()
        with torch.inference_mode():
            for index, pid in enumerate(ids):
                inputs = prepare_features(args.feature_root, pid, config["use_msa"], args.device)
                p_model = model(*inputs).sigmoid().reshape(-1).cpu().numpy()
                p_struct = structural.probability(pid, len(p_model)) if structural else np.zeros_like(p_model)
                alpha = config["alpha_model"]
                final = alpha * p_model + (1-alpha) * p_struct if structural else p_model
                sites = (np.flatnonzero(final >= config["classification_threshold"]) + 1).tolist()
                topk = sorted((np.argsort(final)[-min(args.top_k, len(final)):] + 1).tolist()) if args.top_k else []
                np.savez(prediction_dir / f"{pid}.npz", model=p_model, struct=p_struct, final=final)
                writer.writerow({"Protein_ID": pid, "Length": len(final),
                                 "Predicted_Sites": json.dumps(sites), "Top_K_Sites": json.dumps(topk)})
                if (index+1) % 100 == 0:
                    print(f"Predicted {index+1}/{len(ids)}", flush=True)
    manifest = {"profile": args.profile, "configuration": config, "proteins": len(ids),
                "torch": torch.__version__, "numpy": np.__version__, "site_indexing": "1-based"}
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(ids)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
