import random
import threading
import time
import copy

import joblib
import tkinter as tk
from tkinter import ttk, messagebox

from sudoku import (
    SIZE,
    empty_board,
    clone,
    generate_puzzle,
    board_is_full,
    find_conflicts,
)
from ml_hints import build_dataset, predict_top, train_models

MODEL_PATH = "models/hint_models.joblib"
DIFFICULTY_BLANKS = {"easy": 36, "medium": 46, "hard": 54}
MODEL_NAMES = ["knn", "decision_tree", "random_forest"]
CELL = 56
BOARD_PX = SIZE * CELL


def snapshot(board, given, notes, mistakes):
    return (
        clone(board),
        [row[:] for row in given],
        {k: set(v) for k, v in notes.items()},
        mistakes,
    )


class SudokuGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku with ML Hints")
        self.root.resizable(False, False)

        self.rng = random.Random()
        self.board = empty_board()
        self.given = [[False] * SIZE for _ in range(SIZE)]
        self.solution = empty_board()
        self.notes = {}
        self.selected = None
        self.history = []
        self.redo = []
        self.mistakes = 0
        self.max_mistakes = 3
        self.game_over = False
        self.notes_mode = False
        self.paused = False
        self.timer_running = False
        self.timer_start = None
        self.elapsed_paused = 0.0
        self.models = None
        self.model_name = "random_forest"
        self.difficulty = "easy"
        self.loading = True

        self._build_ui()
        self._bind_keys()
        self._load_models_async()
        self._timer_tick()

    def _build_ui(self):
        top = tk.Frame(self.root, padx=8, pady=6)
        top.pack(fill="x")

        tk.Label(top, text="Difficulty:").pack(side="left")
        self.diff_var = tk.StringVar(value=self.difficulty)
        diff_cb = ttk.Combobox(
            top, textvariable=self.diff_var, values=list(DIFFICULTY_BLANKS),
            state="readonly", width=9,
        )
        diff_cb.pack(side="left", padx=4)
        diff_cb.bind("<<ComboboxSelected>>", lambda e: setattr(self, "difficulty", self.diff_var.get()))

        tk.Button(top, text="New Game", command=self.new_game).pack(side="left", padx=4)

        tk.Label(top, text="Model:").pack(side="left", padx=(10, 0))
        self.model_var = tk.StringVar(value=self.model_name)
        model_cb = ttk.Combobox(
            top, textvariable=self.model_var, values=MODEL_NAMES, state="readonly", width=14,
        )
        model_cb.pack(side="left", padx=4)
        model_cb.bind("<<ComboboxSelected>>", lambda e: setattr(self, "model_name", self.model_var.get()))

        self.timer_label = tk.Label(top, text="00:00", font=("Helvetica", 12, "bold"))
        self.timer_label.pack(side="right", padx=6)
        self.mistakes_label = tk.Label(top, text="Mistakes: 0/3", fg="red")
        self.mistakes_label.pack(side="right", padx=6)
        tk.Button(top, text="Pause", command=self.toggle_pause).pack(side="right", padx=4)

        body = tk.Frame(self.root, padx=8, pady=4)
        body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(body, width=BOARD_PX, height=BOARD_PX,
                                bg="white", highlightthickness=1, highlightbackground="#333")
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>", self._on_click)

        side = tk.Frame(body, padx=8)
        side.pack(side="left", fill="y")

        kp = tk.LabelFrame(side, text="Numbers", padx=4, pady=4)
        kp.pack(fill="x", pady=4)
        for i in range(1, 10):
            r, c = divmod(i - 1, 3)
            btn = tk.Button(kp, text=str(i), width=4, height=2,
                            command=lambda d=i: self._key_digit(d))
            btn.grid(row=r, column=c, padx=2, pady=2)

        tools = tk.LabelFrame(side, text="Tools", padx=4, pady=4)
        tools.pack(fill="x", pady=4)
        tk.Button(tools, text="Erase", width=8, command=lambda: self._key_digit(0)).grid(row=0, column=0, padx=2, pady=2)
        self.notes_btn = tk.Button(tools, text="Notes: OFF", width=8, command=self.toggle_notes)
        self.notes_btn.grid(row=0, column=1, padx=2, pady=2)
        tk.Button(tools, text="Undo", width=8, command=self.undo).grid(row=1, column=0, padx=2, pady=2)
        tk.Button(tools, text="Redo", width=8, command=self.redo).grid(row=1, column=1, padx=2, pady=2)
        tk.Button(tools, text="Restart", width=8, command=self.restart).grid(row=4, column=0, padx=2, pady=2)
        tk.Button(tools, text="Clear Notes", width=8, command=self.clear_notes).grid(row=4, column=1, padx=2, pady=2)
        tk.Button(tools, text="Hint", width=8, command=self.hint).grid(row=2, column=0, padx=2, pady=2)
        tk.Button(tools, text="Check", width=8, command=self.check).grid(row=2, column=1, padx=2, pady=2)
        tk.Button(tools, text="Solve", width=8, command=self.solve_board).grid(row=3, column=0, padx=2, pady=2)
        tk.Button(tools, text="Auto Notes", width=8, command=self.auto_notes).grid(row=3, column=1, padx=2, pady=2)

        hint_frame = tk.LabelFrame(side, text="Hint", padx=4, pady=4)
        hint_frame.pack(fill="x", pady=4)
        self.hint_title = tk.Label(hint_frame, text="Select a cell, press Hint")
        self.hint_title.pack(anchor="w")
        self.hint_buttons = tk.Frame(hint_frame)
        self.hint_buttons.pack(fill="x")

        self.status = tk.StringVar(value="Loading models...")
        tk.Label(self.root, textvariable=self.status, anchor="w", relief="sunken").pack(fill="x")

    def _bind_keys(self):
        self.root.bind("<Key>", self._on_key)
        self.root.bind("<Up>", lambda e: self._move_sel(-1, 0))
        self.root.bind("<Down>", lambda e: self._move_sel(1, 0))
        self.root.bind("<Left>", lambda e: self._move_sel(0, -1))
        self.root.bind("<Right>", lambda e: self._move_sel(0, 1))

    def _on_key(self, event):
        if self.paused or self.game_over or self.loading:
            return
        ch = event.char
        if ch in "123456789":
            self._key_digit(int(ch))
        elif ch in ("0", "\x08", "\x7f"):
            self._key_digit(0)
        elif ch.lower() == "n":
            self.toggle_notes()
        elif ch.lower() == "h":
            self.hint()
        elif event.keysym == "z" and (event.state & 4):
            self.undo()
        elif event.keysym == "y" and (event.state & 4):
            self.redo()

    def _move_sel(self, dr, dc):
        if self.selected is None:
            self.selected = (0, 0)
        else:
            r, c = self.selected
            self.selected = ((r + dr) % SIZE, (c + dc) % SIZE)
        self._refresh()

    def _load_models_async(self):
        def worker():
            try:
                bundle = joblib.load(MODEL_PATH)
                models = bundle["models"]
            except Exception:
                X, y = build_dataset(60, seed=1)
                models = train_models(X, y)
            self.root.after(0, lambda: self._models_loaded(models))

        threading.Thread(target=worker, daemon=True).start()

    def _models_loaded(self, models):
        self.models = models
        self.loading = False
        self.status.set("Models loaded. Press New Game.")
        self.new_game()

    def new_game(self):
        if self.loading:
            return
        self.game_over = False
        self.mistakes = 0
        self.history.clear()
        self.redo.clear()
        self.notes.clear()
        self.selected = None
        self._stop_timer()
        self.elapsed_paused = 0.0
        self.paused = False
        self.status.set("Generating puzzle...")
        self._refresh_labels()
        threading.Thread(target=self._gen_worker, args=(self.difficulty,), daemon=True).start()

    def _gen_worker(self, difficulty):
        removed = DIFFICULTY_BLANKS[difficulty]
        rng = random.Random()
        puzzle, solution = generate_puzzle(removed, rng)
        given = [[d != 0 for d in row] for row in puzzle]

        def finish():
            self.board = clone(puzzle)
            self.solution = clone(solution)
            self.given = given
            self.status.set("Ready")
            self._start_timer()
            self._refresh()

        self.root.after(0, finish)

    def _start_timer(self):
        self.timer_start = time.time()
        self.timer_running = True

    def _stop_timer(self):
        if self.timer_running:
            self.elapsed_paused += time.time() - self.timer_start
            self.timer_running = False

    def toggle_pause(self):
        if self.loading or self.game_over:
            return
        if not self.paused:
            self.paused = True
            self._stop_timer()
            self.status.set("Paused")
        else:
            self.paused = False
            self.timer_start = time.time()
            self.timer_running = True
            self.status.set("Ready")
        self._refresh()

    def _timer_tick(self):
        if self.timer_running and not self.paused:
            elapsed = self.elapsed_paused + (time.time() - self.timer_start)
        else:
            elapsed = self.elapsed_paused
        mins, secs = divmod(int(elapsed), 60)
        self.timer_label.config(text=f"{mins:02d}:{secs:02d}")
        self.root.after(1000, self._timer_tick)

    def _push_history(self):
        self.history.append(snapshot(self.board, self.given, self.notes, self.mistakes))
        self.redo.clear()

    def _restore(self, snap):
        board, given, notes, mistakes = snap
        self.board = clone(board)
        self.given = [row[:] for row in given]
        self.notes = {k: set(v) for k, v in notes.items()}
        self.mistakes = mistakes
        self._refresh_labels()
        self._refresh()

    def undo(self):
        if self.loading or self.paused or self.game_over or not self.history:
            return
        self.redo.append(snapshot(self.board, self.given, self.notes, self.mistakes))
        self._restore(self.history.pop())

    def redo(self):
        if self.loading or self.paused or self.game_over or not self.redo:
            return
        self.history.append(snapshot(self.board, self.given, self.notes, self.mistakes))
        self._restore(self.redo.pop())

    def _key_digit(self, d):
        if self.selected is None:
            return
        r, c = self.selected
        self.place_value(r, c, d)

    def place_value(self, r, c, d):
        if self.given[r][c] or self.game_over or self.paused or self.loading:
            return
        if d == 0:
            if self.board[r][c] == 0 and not self.notes.get((r, c)):
                return
            self._push_history()
            self.board[r][c] = 0
            self.notes.pop((r, c), None)
            self._refresh()
            return
        if self.notes_mode:
            self._push_history()
            s = self.notes.setdefault((r, c), set())
            if d in s:
                s.discard(d)
            else:
                s.add(d)
            if not s:
                del self.notes[(r, c)]
            self._refresh()
            return
        if self.board[r][c] == d:
            return
        self._push_history()
        self.board[r][c] = d
        self.notes.pop((r, c), None)
        if d != self.solution[r][c]:
            self.mistakes += 1
            self._refresh_labels()
            if self.mistakes >= self.max_mistakes:
                self.game_over = True
                self._stop_timer()
                messagebox.showinfo("Game Over", "Too many mistakes.")
        self._check_completion()
        self._refresh()

    def toggle_notes(self):
        self.notes_mode = not self.notes_mode
        self.notes_btn.config(text="Notes: ON" if self.notes_mode else "Notes: OFF")
        self._refresh()

    def erase(self):
        if self.selected:
            r, c = self.selected
            self.place_value(r, c, 0)

    def hint(self):
        if self.loading or self.paused or self.game_over:
            return
        if self.selected is None:
            empties = [(r, c) for r in range(SIZE) for c in range(SIZE)
                       if self.board[r][c] == 0]
            if not empties:
                messagebox.showinfo("Hint", "The board is full.")
                return
            self.selected = random.choice(empties)
        r, c = self.selected
        if self.board[r][c] != 0:
            empties = [(rr, cc) for rr in range(SIZE) for cc in range(SIZE)
                       if self.board[rr][cc] == 0]
            if not empties:
                messagebox.showinfo("Hint", "The board is full.")
                return
            self.selected = random.choice(empties)
            r, c = self.selected

        guesses = predict_top(self.models[self.model_name], self.board, r, c, top=3)
        self.hint_title.config(text=f"Hint for row {r + 1}, col {c + 1}:")
        for w in self.hint_buttons.winfo_children():
            w.destroy()
        if not guesses:
            tk.Label(self.hint_buttons, text="No guess.").pack(anchor="w")
            return
        for digit, prob in guesses:
            correct = digit == self.solution[r][c]
            color = "green" if correct else "red"
            text = f"{digit}  ({prob * 100:.0f}%)  {'correct' if correct else 'not correct'}"
            btn = tk.Button(
                self.hint_buttons, text=text, fg=color,
                command=lambda d=digit, rr=r, cc=c: self._fill_hint(rr, cc, d),
            )
            btn.pack(fill="x", pady=1)

    def _fill_hint(self, r, c, d):
        self.place_value(r, c, d)

    def check(self):
        if self.loading:
            return
        conflicts = find_conflicts(self.board)
        wrong = sum(
            1 for r in range(SIZE) for c in range(SIZE)
            if self.board[r][c] != 0 and self.board[r][c] != self.solution[r][c]
        )
        messagebox.showinfo("Check", f"Rule conflicts: {len(conflicts)}\nWrong digits: {wrong}")
        self._refresh()

    def solve_board(self):
        if self.loading or self.paused:
            return
        if not messagebox.askyesno("Solve", "Show the full solution and end the game?"):
            return
        self.board = clone(self.solution)
        self.game_over = True
        self._stop_timer()
        self._refresh()

    def auto_notes(self):
        if self.loading or self.paused or self.game_over:
            return
        self._push_history()
        self.notes.clear()
        for r in range(SIZE):
            for c in range(SIZE):
                if self.board[r][c] == 0:
                    self.notes[(r, c)] = set()
                    for d in range(1, 10):
                        ok = True
                        for j in range(SIZE):
                            if self.board[r][j] == d:
                                ok = False
                        for i in range(SIZE):
                            if self.board[i][c] == d:
                                ok = False
                        br, bc = 3 * (r // 3), 3 * (c // 3)
                        for i in range(br, br + 3):
                            for j in range(bc, bc + 3):
                                if self.board[i][j] == d:
                                    ok = False
                        if ok:
                            self.notes[(r, c)].add(d)
                    if not self.notes[(r, c)]:
                        del self.notes[(r, c)]
        self._refresh()

    def restart(self):
        if self.loading or self.paused:
            return
        if not messagebox.askyesno("Restart", "Restart this puzzle?"):
            return
        self._push_history()
        for r in range(SIZE):
            for c in range(SIZE):
                if not self.given[r][c]:
                    self.board[r][c] = 0
        self.notes.clear()
        self.mistakes = 0
        self.game_over = False
        self._stop_timer()
        self.elapsed_paused = 0.0
        self.timer_start = time.time()
        self.timer_running = True
        self._refresh()

    def clear_notes(self):
        if self.loading or self.paused or self.game_over:
            return
        self._push_history()
        self.notes.clear()
        self._refresh()

    def _check_completion(self):
        if not board_is_full(self.board):
            return
        conflicts = find_conflicts(self.board)
        if not conflicts and self.board == self.solution:
            self.game_over = True
            self._stop_timer()
            mins, secs = divmod(int(self.elapsed_paused), 60)
            messagebox.showinfo("Solved!", f"You solved it in {mins:02d}:{secs:02d}.")

    def _highlight_sets(self):
        sel = self.selected
        peers = set()
        same = set()
        conflicts = find_conflicts(self.board)
        if sel:
            r0, c0 = sel
            for i in range(SIZE):
                peers.add((r0, i))
                peers.add((i, c0))
            br, bc = 3 * (r0 // 3), 3 * (c0 // 3)
            for i in range(br, br + 3):
                for j in range(bc, bc + 3):
                    peers.add((i, j))
            if self.board[r0][c0] != 0:
                d = self.board[r0][c0]
                for r in range(SIZE):
                    for c in range(SIZE):
                        if self.board[r][c] == d:
                            same.add((r, c))
        return peers, same, conflicts

    def _refresh_labels(self):
        self.mistakes_label.config(text=f"Mistakes: {self.mistakes}/{self.max_mistakes}")

    def _refresh(self):
        self._refresh_labels()
        self.canvas.delete("all")
        peers, same, conflicts = self._highlight_sets()
        for r in range(SIZE):
            for c in range(SIZE):
                x0, y0 = c * CELL, r * CELL
                x1, y1 = x0 + CELL, y0 + CELL
                fill = "white"
                if (r, c) in conflicts:
                    fill = "#ffcccc"
                elif self.selected == (r, c):
                    fill = "#bbdefb"
                elif (r, c) in same:
                    fill = "#fff59d"
                elif (r, c) in peers:
                    fill = "#eeeeee"
                if self.paused:
                    fill = "#f5f5f5"
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="")

                d = self.board[r][c]
                if d != 0:
                    color = "black" if self.given[r][c] else "#1565c0"
                    if (r, c) in conflicts:
                        color = "#c62828"
                    self.canvas.create_text(
                        x0 + CELL // 2, y0 + CELL // 2, text=str(d),
                        fill=color, font=("Helvetica", 20, "bold" if self.given[r][c] else "normal"),
                    )
                else:
                    notes = self.notes.get((r, c))
                    if notes and not self.paused:
                        for idx, digit in enumerate(sorted(notes)):
                            nr, nc = divmod(idx, 3)
                            nx = x0 + 6 + nc * 17
                            ny = y0 + 6 + nr * 17
                            self.canvas.create_text(nx, ny, text=str(digit),
                                                   fill="#555", font=("Helvetica", 9))

        for i in range(SIZE + 1):
            w = 3 if i % 3 == 0 else 1
            self.canvas.create_line(0, i * CELL, BOARD_PX, i * CELL, width=w, fill="#333")
            self.canvas.create_line(i * CELL, 0, i * CELL, BOARD_PX, width=w, fill="#333")

        if self.paused:
            self.canvas.create_text(
                BOARD_PX // 2, BOARD_PX // 2, text="PAUSED",
                fill="#999", font=("Helvetica", 32, "bold"),
            )

    def _on_click(self, event):
        if self.paused or self.game_over or self.loading:
            return
        c = event.x // CELL
        r = event.y // CELL
        if 0 <= r < SIZE and 0 <= c < SIZE:
            self.selected = (r, c)
            self._refresh()


def main():
    root = tk.Tk()
    app = SudokuGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
