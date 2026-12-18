"""Group 5: Ali Osama (223105550), Jana Mohamed (223103134),
Farah Abdelaziz (223102501).
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "section3_clustering_cf/kmeans/clustering_quality.py",
    "section3_clustering_cf/neighbor_preservation/missing_neighbor_analysis.py",
    "section3_clustering_cf/complexity/complexity_analysis.py",
    "section3_clustering_cf/final_engineering_decision.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n===== Running {script} =====", flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
    print("\nSection 3 completed successfully. Outputs: results/section3/", flush=True)


if __name__ == "__main__":
    main()
