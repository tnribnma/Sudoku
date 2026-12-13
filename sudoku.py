import random

SIZE = 9
DIGITS = range(1, 10)


def empty_board():
    return [[0] * SIZE for _ in range(SIZE)]


def clone(board):
    return [row[:] for row in board]


def is_valid(board, r, c, d):
    """Return True if digit d can go in cell (r, c) with the current board."""
    for i in range(SIZE):
        if board[r][i] == d or board[i][c] == d:
            return False
    br, bc = 3 * (r // 3), 3 * (c // 3)
    for i in range(br, br + 3):
        for j in range(bc, bc + 3):
            if board[i][j] == d:
                return False
    return True


def candidates(board, r, c):
    """Return the digits that are legal in cell (r, c)."""
    return [d for d in DIGITS if is_valid(board, r, c, d)]


def count_solutions(board, limit=2):
    """Count the solutions of a board, stopping at 'limit'."""
    board = clone(board)
    total = 0

    def search():
        nonlocal total
        best = None
        best_cands = None
        for r in range(SIZE):
            for c in range(SIZE):
                if board[r][c] == 0:
                    cands = [d for d in DIGITS if is_valid(board, r, c, d)]
                    if not cands:
                        return
                    if best_cands is None or len(cands) < len(best_cands):
                        best, best_cands = (r, c), cands
                        if len(cands) == 1:
                            break
            if best_cands is not None and len(best_cands) == 1:
                break
        if best is None:
            total += 1
            return
        r, c = best
        for d in best_cands:
            board[r][c] = d
            search()
            board[r][c] = 0
            if total >= limit:
                return

    search()
    return total


def solve(board):
    """Solve a board in place with backtracking. Return True on success."""
    for r in range(SIZE):
        for c in range(SIZE):
            if board[r][c] == 0:
                for d in DIGITS:
                    if is_valid(board, r, c, d):
                        board[r][c] = d
                        if solve(board):
                            return True
                        board[r][c] = 0
                return False
    return True


def generate_solution(rng=random):
    """Return a random, fully filled valid board."""
    board = empty_board()

    def fill(pos):
        if pos == SIZE * SIZE:
            return True
        r, c = divmod(pos, SIZE)
        for d in rng.sample(list(DIGITS), SIZE):
            if is_valid(board, r, c, d):
                board[r][c] = d
                if fill(pos + 1):
                    return True
                board[r][c] = 0
        return False

    fill(0)
    return board


def generate_puzzle(removed, rng=random):
    """Return (puzzle, solution) where the puzzle is unique and has 'removed' blanks."""
    solution = generate_solution(rng)
    puzzle = clone(solution)
    cells = [(r, c) for r in range(SIZE) for c in range(SIZE)]
    rng.shuffle(cells)
    blanks = 0
    for r, c in cells:
        if blanks >= removed:
            break
        saved = puzzle[r][c]
        puzzle[r][c] = 0
        if count_solutions(puzzle, 2) == 1:
            blanks += 1
        else:
            puzzle[r][c] = saved
    return puzzle, solution


def board_is_full(board):
    return all(d != 0 for row in board for d in row)


def find_conflicts(board):
    """Return a set of (r, c) cells that break the Sudoku rules."""
    bad = set()
    for r in range(SIZE):
        for c in range(SIZE):
            d = board[r][c]
            if d == 0:
                continue
            board[r][c] = 0
            ok = is_valid(board, r, c, d)
            board[r][c] = d
            if not ok:
                bad.add((r, c))
    return bad
