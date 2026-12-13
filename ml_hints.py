import random

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from sudoku import SIZE, clone, generate_puzzle


def make_models():
    """Return the three untrained models."""
    return {
        "knn": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=7, weights="distance"),
        ),
        "decision_tree": DecisionTreeClassifier(max_depth=24, random_state=0),
        "random_forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=0
        ),
    }


def cell_features(board, r, c):
    """Features of one empty cell: digit counts, blanks and position."""
    br, bc = 3 * (r // 3), 3 * (c // 3)
    row_counts = [board[r].count(d) for d in range(1, 10)]
    col_counts = [sum(1 for i in range(SIZE) if board[i][c] == d) for d in range(1, 10)]
    box_counts = [
        sum(1 for i in range(br, br + 3) for j in range(bc, bc + 3)
            if board[i][j] == d)
        for d in range(1, 10)
    ]
    feats = row_counts + col_counts + box_counts

    feats += [
        sum(1 for j in range(SIZE) if board[r][j] == 0),
        sum(1 for i in range(SIZE) if board[i][c] == 0),
        sum(1 for i in range(br, br + 3) for j in range(bc, bc + 3)
            if board[i][j] == 0),
    ]

    legal = 0
    for d in range(1, 10):
        if all(board[r][j] != d for j in range(SIZE)) and all(
            board[i][c] != d for i in range(SIZE)
        ) and all(
            board[i][j] != d
            for i in range(br, br + 3)
            for j in range(bc, bc + 3)
        ):
            legal += 1
    feats.append(legal)
    feats.append((r // 3) * 3 + (c // 3))
    feats.append(r / 8)
    feats.append(c / 8)
    return feats


def _empty_cells(board):
    return [(r, c) for r in range(SIZE) for c in range(SIZE) if board[r][c] == 0]


def build_dataset(n_puzzles=150, seed=0, progress=None):
    """Make training rows (X, y) from generated puzzles at several fill levels."""
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n_puzzles):
        puzzle, solution = generate_puzzle(rng.randint(32, 55), rng)
        for _ in range(4):
            empties = _empty_cells(puzzle)
            rng.shuffle(empties)
            fill_count = rng.randint(0, max(0, len(empties) - 8))
            state = clone(puzzle)
            for r, c in empties[:fill_count]:
                state[r][c] = solution[r][c]
            for r, c in empties[fill_count:]:
                X.append(cell_features(state, r, c))
                y.append(solution[r][c])
        if progress:
            progress(i + 1, n_puzzles)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def train_models(X, y):
    """Fit all three models and return them in a dict."""
    models = {}
    for name, model in make_models().items():
        model.fit(X, y)
        models[name] = model
    return models


def predict_top(model, board, r, c, top=3):
    """Return up to 'top' (digit, probability) pairs, most likely first."""
    probs = model.predict_proba(np.asarray([cell_features(board, r, c)]))[0]
    order = np.argsort(probs)[::-1]
    result = []
    for idx in order[:top]:
        if probs[idx] <= 0:
            continue
        result.append((int(model.classes_[idx]), float(probs[idx])))
    return result
