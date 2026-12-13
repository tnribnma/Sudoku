import argparse
import json
import os

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from ml_hints import build_dataset, train_models

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "hint_models.joblib")
RESULTS_PATH = os.path.join(MODEL_DIR, "results.json")


def progress(done, total):
    if done == total or done % 10 == 0:
        print(f"  puzzles generated: {done}/{total}", end="\r", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puzzles", type=int, default=200,
                        help="number of puzzles used to build the dataset")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    print(f"Building dataset from {args.puzzles} puzzles ...")
    X, y = build_dataset(args.puzzles, seed=1, progress=progress)
    print(f"\nDataset: {len(X)} samples, {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=0, stratify=y)

    print("Training models ...")
    models = train_models(X_train, y_train)

    results = {}
    print(f"\n{'model':<16}{'accuracy':>10}{'top-3':>10}")
    for name, model in models.items():
        acc = float(model.score(X_test, y_test))
        probs = model.predict_proba(X_test)
        classes = model.classes_
        top3 = float(np.mean([
            any(classes[idx] == y_test[i] for idx in np.argsort(probs[i])[-3:])
            for i in range(len(y_test))
        ]))
        results[name] = {"accuracy": round(acc, 4), "top3_accuracy": round(top3, 4)}
        print(f"{name:<16}{acc:>10.3f}{top3:>10.3f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"models": models, "results": results}, MODEL_PATH)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved models to {MODEL_PATH}")


if __name__ == "__main__":
    main()
