"""Play a classic 9x9 Sudoku with machine-learning hints.

Usage: python game.py [--difficulty easy|medium|hard] [--model knn|decision_tree|random_forest]
"""

import argparse
import random
import time

import joblib

from ml_hints import build_dataset, predict_top, train_models
from sudoku import (
    SIZE,
    board_is_full,
    clone,
    find_conflicts,
    generate_puzzle,
)

MODEL_PATH = "models/hint_models.joblib"
DIFFICULTY_BLANKS = {"easy": 36, "medium": 46, "hard": 54}
MODEL_NAMES = ["knn", "decision_tree", "random_forest"]


def load_models():
    """Load saved models. Train quick models if no file exists."""
    try:
        bundle = joblib.load(MODEL_PATH)
        print(f"Loaded hint models from {MODEL_PATH}")
        for name, res in bundle.get("results", {}).items():
            print(f"  {name:<14} test accuracy {res['accuracy']:.3f}")
        return bundle["models"]
    except FileNotFoundError:
        print("No saved models found. Training small models (about a minute) ...")
        X, y = build_dataset(60, seed=1)
        models = train_models(X, y)
        print("Models trained for this session. Run 'python train.py' for better ones.")
        return models


def render(board, given):
    """Return the puzzle as a printable string."""
    lines = ["    1 2 3   4 5 6   7 8 9",
             "  +-------+-------+-------+"]

    def cell(r, c):
        d = board[r][c]
        if d == 0:
            return " ."
        return f" {d}" if given[r][c] else f"{d}*"

    for r in range(SIZE):
        cells = [cell(r, c) for c in range(SIZE)]
        groups = [" ".join(cells[i:i + 3]) for i in range(0, SIZE, 3)]
        lines.append(f"{r + 1} | " + " | ".join(groups) + " |")
        if r % 3 == 2:
            lines.append("  +-------+-------+-------+")
    return "\n".join(lines)


def parse_cell(text_args):
    """Parse 1-based row and column arguments."""
    try:
        r, c = int(text_args[0]) - 1, int(text_args[1]) - 1
    except ValueError:
        raise ValueError("Row and column must be numbers from 1 to 9.")
    if not (0 <= r < SIZE and 0 <= c < SIZE):
        raise ValueError("Row and column must be 1-9.")
    return r, c


def show_hint(models, model_name, board, given, solution):
    empties = [(r, c) for r in range(SIZE) for c in range(SIZE) if board[r][c] == 0]
    if not empties:
        print("The board is full.")
        return
    r, c = random.choice(empties)
    guesses = predict_top(models[model_name], board, r, c, top=3)
    if not guesses:
        print(f"Model '{model_name}' has no guess for row {r + 1}, column {c + 1}.")
        return
    print(f"Hint from '{model_name}' for row {r + 1}, column {c + 1}:")
    for digit, prob in guesses:
        mark = "correct" if digit == solution[r][c] else "not correct"
        print(f"  digit {digit}  ({prob * 100:.0f}% sure, {mark})")


def new_game(difficulty, rng):
    puzzle, solution = generate_puzzle(DIFFICULTY_BLANKS[difficulty], rng)
    given = [[d != 0 for d in row] for row in puzzle]
    print(f"New {difficulty} game: {DIFFICULTY_BLANKS[difficulty]} empty cells.")
    return puzzle, solution, given


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=list(DIFFICULTY_BLANKS),
                        default="easy")
    parser.add_argument("--model", choices=MODEL_NAMES, default="random_forest")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    models = load_models()
    model_name = args.model
    board, solution, given = new_game(args.difficulty, rng)
    start = time.time()
    moves = 0

    help_text = """\
Commands:
  a <row> <col> <digit>  put a digit (example: a 3 5 7)
  c <row> <col>          clear a digit you put
  h                      ask the ML model for a hint
  m <model>              switch model: knn, decision_tree, random_forest
  check                  count your wrong cells
  solution               show the full solution and end the game
  new [difficulty]       start a new game (easy, medium, hard)
  help                   show these commands
  q                      quit
* = digit you entered, . = empty cell"""
    print(help_text)

    while True:
        print()
        print(render(board, given))
        print(f"Hint model: {model_name}   moves: {moves}")

        if board_is_full(board):
            if board == solution:
                secs = int(time.time() - start)
                print(f"\nSolved! You used {moves} moves and {secs} seconds.")
            else:
                print("\nThe board is full but not correct. Try 'check' or 'c'.")
        elif find_conflicts(board):
            print("Warning: some digits break the Sudoku rules (see 'check').")

        try:
            command = input("> ").strip().split()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return
        if not command:
            continue

        action = command[0].lower()
        try:
            if action == "q":
                print("Bye.")
                return
            elif action == "help":
                print(help_text)
            elif action == "a" and len(command) == 4:
                r, c = parse_cell(command[1:3])
                try:
                    d = int(command[3])
                except ValueError:
                    raise ValueError("Digit must be a number from 1 to 9.")
                if not 1 <= d <= 9:
                    raise ValueError("Digit must be 1-9.")
                if given[r][c]:
                    print("That cell is part of the puzzle. You cannot change it.")
                else:
                    board[r][c] = d
                    moves += 1
            elif action == "c" and len(command) == 3:
                r, c = parse_cell(command[1:3])
                if given[r][c]:
                    print("That cell is part of the puzzle. You cannot change it.")
                else:
                    board[r][c] = 0
            elif action == "h":
                show_hint(models, model_name, board, given, solution)
            elif action == "m" and len(command) == 2:
                if command[1] not in MODEL_NAMES:
                    raise ValueError("Model must be one of: " + ", ".join(MODEL_NAMES))
                model_name = command[1]
                print(f"Hint model is now '{model_name}'.")
            elif action == "check":
                conflicts = find_conflicts(board)
                wrong = sum(
                    1 for r in range(SIZE) for c in range(SIZE)
                    if board[r][c] != 0 and board[r][c] != solution[r][c]
                )
                print(f"Rule conflicts: {len(conflicts)}   Wrong digits: {wrong}")
            elif action == "solution":
                print(render(solution, given))
                print("Game over.")
                return
            elif action == "new":
                difficulty = command[1] if len(command) > 1 else args.difficulty
                if difficulty not in DIFFICULTY_BLANKS:
                    raise ValueError("Difficulty must be easy, medium or hard.")
                board, solution, given = new_game(difficulty, rng)
                start, moves = time.time(), 0
            else:
                print("Unknown command. Type 'help'.")
        except (ValueError, IndexError) as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
