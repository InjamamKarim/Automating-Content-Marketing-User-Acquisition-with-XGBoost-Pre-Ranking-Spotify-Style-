"""Compile the Spotify-style XGBoost Pre-Ranking Kubeflow Pipeline to YAML."""

from pathlib import Path
from spotify_prerank.pipeline import compile_kubeflow_pipeline

if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "spotify_prerank_pipeline.yaml"
    compiled = compile_kubeflow_pipeline(out_path)
    print(f"Compiled Kubeflow pipeline YAML to: {compiled}")
