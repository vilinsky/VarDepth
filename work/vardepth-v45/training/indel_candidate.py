"""Write a v44-compatible JSON model with the registered optional high-depth indel guard."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "filter"))
from indel45 import FIXED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-view", choices=("canonical", "original"), default="canonical")
    args = parser.parse_args()
    model = json.loads(args.base_model.read_text())
    if "indel_refinement" in model:
        raise ValueError("Expected the original v44 base model")
    refinement = dict(FIXED)
    if args.evidence_view == "original":
        refinement.update(version=2, name="v45-original-allelic-consensus", evidence_view="original")
    model["indel_refinement"] = refinement
    with args.output.open("x") as stream:
        json.dump(model, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
