"""Command-line predictor.

    python -m nwp.predict "the government has announced"
    python -m nwp.predict "scientists have discovered" --generate 15 --seed 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .predictor import NextWordPredictor


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text")
    p.add_argument("--artifact-dir", type=Path, default=Config.artifact_dir)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--generate", type=int, default=0, metavar="N", help="also generate N words")
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()

    pred = NextWordPredictor.from_artifacts(a.artifact_dir)
    r = pred.predict_next(a.text, top_k=a.top_k)
    print(f"Input : {a.text}")
    for w in r.warnings:
        print(f"Note  : {w}")
    print(f"Next  : {r.next_word}  (p={r.probability:.4f})")
    for item in r.predictions:
        print(f"   {item['word']:<15} {item['probability']:.4f}")
    if a.generate:
        words = pred.generate(a.text, a.generate, temperature=a.temperature, seed=a.seed)
        print(f"\nGenerated: {a.text} {' '.join(words)}")


if __name__ == "__main__":
    main()
