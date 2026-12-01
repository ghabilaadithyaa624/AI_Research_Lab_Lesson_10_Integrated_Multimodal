"""Inspect a Lesson 9 saved prediction without rerunning Ollama.

Example from Lesson 9 folder:
  py path/to/diagnose_scene.py --prediction results/scene_03.qwen2_5vl_3b.json --truth ground_truth.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multimodal_agent import score_inventory


def diagnose(prediction_file: Path, ground_truth_file: Path) -> dict:
    report = json.loads(prediction_file.read_text(encoding="utf-8"))
    truth = json.loads(ground_truth_file.read_text(encoding="utf-8"))
    name = report.get("image")
    if name not in truth:
        raise ValueError(f"Image '{name}' not found in ground truth")
    expected = truth[name]
    parsed = report.get("parsed")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("objects"), list):
        raise ValueError("Prediction has no valid parsed objects; inspect raw_model_response")
    predicted = parsed["objects"]
    result = {"image": name, "expected": expected, "predicted": predicted,
              "metrics": score_inventory(predicted, expected),
              "raw_response": report.get("raw_model_response", "")}
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prediction", required=True, type=Path)
    p.add_argument("--truth", required=True, type=Path)
    args = p.parse_args()
    try:
        result = diagnose(args.prediction, args.truth)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, KeyError, ValueError) as exc:
        p.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
