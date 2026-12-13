# Sudoku with Machine-Learning Hints

A classic 9x9 Sudoku game that runs in the terminal. A hint system uses three
machine-learning models: KNN, Decision Tree and Random Forest.

## What it does

- Generates random puzzles with one unique solution, in three difficulties.
- Lets you play with simple text commands.
- Predicts hints for empty cells with KNN, Decision Tree or Random Forest.
- Shows the top three guesses of a model with its confidence.
- Compares hints with the true solution, so you can see how good each model is.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9 or newer is needed.

## Train the models

```bash
python train.py --puzzles 200
```

This creates 200 puzzles, turns the empty cells into training rows, trains the
three models and saves them to `models/hint_models.joblib`.

Result on 20% of the rows as a test set (about 4,000 rows, seed 1, 200 puzzles):

| Model         | Accuracy | Top-3 accuracy |
|---------------|---------:|---------------:|
| KNN           | 0.685    | 0.922          |
| Decision Tree | 0.653    | 0.733          |
| Random Forest | 0.753    | 0.983          |

More puzzles usually give better models. The game trains small models by itself
when the model file is missing.

## Play (desktop UI)

```bash
python gui.py
```

This opens a window with the board, number pad, notes, undo/redo,
timer, mistakes counter, hint panel, check and solve buttons.

## Play (terminal)

```bash
python game.py                      # easy game
python game.py --difficulty hard
python game.py --model knn          # pick the hint model
```

Commands:

| Command               | Action                                  |
|-----------------------|-----------------------------------------|
| `a <row> <col> <digit>` | put a digit, example `a 3 5 7`        |
| `c <row> <col>`       | clear a digit you entered               |
| `h`                   | ask the hint model for an empty cell    |
| `m <model>`           | switch model: `knn`, `decision_tree`, `random_forest` |
| `check`               | count rule conflicts and wrong digits   |
| `solution`            | show the solution and end the game      |
| `new [difficulty]`    | start a new game                        |
| `help`                | show the commands                       |
| `q`                   | quit                                    |

Rows and columns are 1-9. A digit you entered has a `*` after it.

## How the ML hints work

Each empty cell becomes one feature vector:

- how often each digit 1-9 is already in its row (9 values),
- the same for its column (9 values),
- the same for its 3x3 box (9 values),
- how many empty cells its row, column and box have (3 values),
- how many digits are legal in the cell (1 value),
- the box index and the cell position (3 values).

The label is the true digit of that cell in the solution.

Training data comes from generated puzzles at four fill levels, so the models
also learn from partly filled boards. Each model gets the same rows.

The models are not an exact solver. They estimate, like a human player. The
`h` command shows the top three guesses and marks each guess as correct or not
correct against the stored solution.

## Files

| File              | Purpose                                      |
|-------------------|----------------------------------------------|
| `sudoku.py`       | Board rules, solver, puzzle generation       |
| `ml_hints.py`     | Features, dataset builder, the three models  |
| `train.py`        | Train, test and save the models              |
| `game.py`         | The terminal game                            |
| `models/`         | Saved models and `results.json` (created by `train.py`) |
| `requirements.txt`| Python libraries                             |
