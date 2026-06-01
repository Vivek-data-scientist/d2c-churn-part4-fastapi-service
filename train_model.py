"""Train and save the churn model used by the FastAPI service.

This repository already includes `model.pkl` so the API is runnable immediately.
For reproducibility, the recommended workflow is:

1. Run the Part 3 modeling notebook/script to regenerate `model.pkl`.
2. Copy the generated artifact into this repository root.

The included artifact is a plain pickle dictionary containing preprocessing
metadata, coefficients, and the selected threshold. It does not require a custom
class definition to load.
"""

from pathlib import Path


if __name__ == "__main__":
    model_path = Path("model.pkl")
    if model_path.exists():
        print(f"Model artifact already exists: {model_path.resolve()}")
    else:
        raise SystemExit("model.pkl is missing. Regenerate it from the Part 3 churn_model workflow.")
