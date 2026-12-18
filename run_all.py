# AIE425 Assignment 1 | Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
"""Run the complete AIE425 Group 5 Assignment 1 pipeline in VS Code."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "utils/prepare_dataset.py",
    "section1_statistical_analysis/part1_rating_analysis.py",
    "section1_statistical_analysis/part2_corating_reliability.py",
    "section1_statistical_analysis/build_section1_diagnostic.py",
    "section2_neighborhood_cf/user_based/user_based_cf_analysis.py",
    "section2_neighborhood_cf/user_based/build_section2_part1_evidence.py",
    "section2_neighborhood_cf/user_based/build_detailed_case_evidence.py",
    "section2_neighborhood_cf/item_based/item_based_cf_analysis.py",
    "section2_neighborhood_cf/build_prediction_difference_evidence.py",
    "section2_neighborhood_cf/benchmark_section2_cost.py",
    "section3_clustering_cf/run_section3.py",
]


def main():
    for index, script in enumerate(SCRIPTS, start=1):
        print(f"\n[{index}/{len(SCRIPTS)}] Running {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
    print("\nComplete pipeline finished successfully.", flush=True)


if __name__ == "__main__":
    main()
