"""Save the feature-space projection so the app can show it without the training files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import ARTIFACTS_DIR, EMBEDDINGS_CACHE, _build_embeddings_payload  # noqa: E402
from src.inference import PlantDiseaseInferenceEngine  # noqa: E402


def main() -> None:
    if not (ARTIFACTS_DIR / "extracted_features.npz").exists():
        print("No training features here; keeping the saved projection.")
        return
    payload = _build_embeddings_payload(PlantDiseaseInferenceEngine(ARTIFACTS_DIR))
    EMBEDDINGS_CACHE.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {EMBEDDINGS_CACHE.name} ({len(payload['points'])} points)")


if __name__ == "__main__":
    main()
