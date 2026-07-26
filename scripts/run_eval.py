"""
CLI script to run RAGAS evaluation and save results.

Usage:
    python scripts/run_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.ragas_eval import run_evaluation  # noqa: E402

if __name__ == "__main__":
    scores, df = run_evaluation()

    output_dir = Path(__file__).resolve().parent.parent / "eval_results"
    output_dir.mkdir(exist_ok=True)

    df.to_csv(output_dir / "ragas_detailed_results.csv", index=False)
    with open(output_dir / "ragas_summary.json", "w") as f:
        json.dump(scores, f, indent=2)

    print("\n=== RAGAS Evaluation Summary ===")
    for metric, score in scores.items():
        print(f"{metric:20s}: {score:.3f}")
    print(f"\nDetailed results saved to {output_dir}/")
