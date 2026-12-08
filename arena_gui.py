#!/usr/bin/env python3
"""
arena_gui.py -- a window for testing your bot against the kit's bots, or playing it yourself.

Put this file in the starter kit folder (next to play_local.py) and run:

    python arena_gui.py

Two modes (buttons at the top right):
  * Bot vs bot      -- your bot against random / greedy / level1 / level2 / Stockfish / any .py
  * Play vs my bot  -- you play your bot on the board (drag pieces, or click a piece then a square)

The board header shows which Chess960 position each game started from, and every move plays a
short wooden "tock" (a heavier one for captures; the Sound tick box under the board turns it off).

Every session is saved automatically as one Markdown file (with all its games as PGN)
in the "Test Matches" folder inside the kit. Your last settings are remembered in
arena_settings.json, next to this file.

Nicer pieces need Pillow:  pip install pillow   (without it, simple symbol pieces are used)

This is only a testing tool. It is NOT part of your submission
(make_submission.py only packs bot.py and README.md).

Piece images: the "cburnett" set by Colin M.L. Burnett (GPLv2+), the same free set lichess uses.
"""

import base64
import ctypes
import importlib.util
import io
import json
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.font as tkfont

import chess
import chess.pgn

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))

from core import config, variants                 # noqa: E402
from core.positions import pick_positions          # noqa: E402
from core.referee import play_game                 # noqa: E402
from play_local import NAMED, make_player          # noqa: E402  (reuses the kit's list of bots)

try:
    from PIL import Image, ImageTk
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

# ---------- your paths ----------
STOCKFISH_DEFAULT = r"E:\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe"
SAVE_DIR = KIT / "Test Matches"
SETTINGS_FILE = KIT / "arena_settings.json"

# ---------- colours ----------
BG = "#161719"           # behind the board
PANEL = "#1e1f23"        # right-hand panel
CARD = "#26282d"         # text boxes, lists
HOVER = "#2f3238"
BORDER = "#363940"
TEXT = "#e8e8ea"
MUTED = "#9b9fa8"
FAINT = "#62666f"
ACCENT = "#7fae5a"
ACCENT_HOVER = "#8fbe69"
ACCENT_PRESSED = "#6c9a4a"
ON_ACCENT = "#0f1a0a"
WIN_C, LOSS_C, DRAW_C = "#8fcf74", "#ef7b6e", "#a9adb5"

LIGHT_SQ, DARK_SQ = "#e9edcf", "#779954"
HL_LIGHT, HL_DARK = "#f3f08b", "#bac94c"      # last move / selected piece
CHECK_C = "#e5544a"

GLYPHS = {"K": "\u265A", "Q": "\u265B", "R": "\u265C", "B": "\u265D", "N": "\u265E", "P": "\u265F"}
VERDICT_COLOR = {"WIN": WIN_C, "LOSS": LOSS_C, "DRAW": DRAW_C}


def darken(hex_color, factor):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (int(r * factor), int(g * factor), int(b * factor))


def safe_filename(text):
    return re.sub(r'[\\/:*?"<>|]+', "_", text).strip()


def load_bot_module(path):
    """Loads a fresh copy of a bot file (so its global variables start clean, like in a new game)."""
    p = Path(path)
    if p.is_dir():
        p = p / "bot.py"
    spec = importlib.util.spec_from_file_location(f"arena_bot_{time.time_ns()}", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "get_move"):
        raise ValueError(f"{p} has no get_move function")
    return module


class StopRequested(Exception):
    """Raised inside the referee's on_move callback when you press Stop."""


# ---------- move sounds (made on the fly, so there are no sound files to ship) ----------
def write_click(path, body_hz, body_decay, click_gain, body_gain, length, seed):
    """Synthesises a short wooden 'tock' (a burst of soft noise plus a quickly fading low tone)
    and saves it as a mono 16-bit WAV file."""
    rate = 44100
    rng = random.Random(seed)
    noise = 0.0
    frames = bytearray()
    for i in range(int(rate * length)):
        t = i / rate
        noise += 0.30 * (rng.uniform(-1.0, 1.0) - noise)       # low-passed noise = the 'click'
        s = (click_gain * noise * math.exp(-t / 0.004)
             + body_gain * math.sin(2 * math.pi * body_hz * t) * math.exp(-t / body_decay)
             + 0.18 * math.sin(2 * math.pi * body_hz * 4.7 * t) * math.exp(-t / 0.005))
        frames += struct.pack("<h", int(max(-1.0, min(1.0, s)) * 30000))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


class MoveSounds:
    """A normal 'tock' for a move and a heavier, louder one for a capture."""

    SPECS = {
        "move": (230, 0.022, 1.2, 0.55, 0.09, 1),
        "capture": (170, 0.035, 1.8, 0.70, 0.13, 2),
    }

    def __init__(self):
        self.files = {}
        try:
            folder = Path(tempfile.gettempdir()) / "chessbot_arena_sounds"
            folder.mkdir(parents=True, exist_ok=True)
            for name, spec in self.SPECS.items():
                path = folder / f"{name}.wav"
                write_click(path, *spec)
                self.files[name] = path
        except Exception:
            self.files = {}          # no sound is better than a crash

    def play(self, name):
        path = self.files.get(name)
        if not path:
            return
        try:
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif sys.platform == "darwin":
                subprocess.Popen(["afplay", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                for cmd in ("paplay", "aplay"):
                    if shutil.which(cmd):
                        subprocess.Popen([cmd, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        break
        except Exception:
            pass


class Game:
    """Everything we remember about one game, so it can be replayed and saved."""

    def __init__(self, number, white, black, pid, bottom_white, kind):
        self.number = number
        self.white, self.black = white, black
        self.pid = pid
        self.bottom_white = bottom_white   # which colour belongs at the bottom (your bot, or you)
        self.kind = kind                   # "bots" or "human"
        self.boards = []                   # boards[0] = start, boards[i] = after ply i
        self.sans, self.moves, self.times = [], [], []
        self.live = True
        self.result = None                 # "1-0", "0-1", "1/2-1/2"
        self.reason = ""
        self.verdict = ""                  # WIN / LOSS / DRAW for your bot (or for you, when you play)
        self.summary = ""                  # result line + thinking times
        self.error = ""
        self.pgn = ""

    def title(self):
        return f"Game {self.number}: {self.white} (White) vs {self.black} (Black), position #{self.pid}"


class ArenaApp:
    def __init__(self, root):
        self.root = root
        root.title("Chessbot League arena")
        root.configure(bg=BG)
        self.scale = root.winfo_fpixels("1i") / 96.0

        self.events = queue.Queue()        # the background thread puts messages here
        self.stop_flag = threading.Event()
        self.worker = None
        self.games = []
        self.view_game = None
        self.view_ply = 0
        self.session = None                # the Markdown file this session is saved in
        self.hg = None                     # state of a game you are playing yourself
        self.selected = None
        self.drag = None
        self.manual_flip = False
        self.sq, self.x0, self.y0, self.cw, self.ch = 64, 0, 0, 600, 600
        self.bar_h = self.P(38)
        self._resize_job = None
        self.preview = chess.Board()

        saved = self.load_settings()
        self.sounds = MoveSounds()
        self.delay_seconds = float(saved.get("delay", 0.3))
        self.base_pieces = self.load_pieces()
        self.piece_cache = {}

        self.setup_fonts()
        self.setup_style()
        self.build_ui(saved)
        self.apply_mode()

        for key, fn in (("<Left>", self.prev_move), ("<Right>", self.next_move),
                        ("<Home>", self.first_move), ("<End>", self.last_move)):
            root.bind(key, lambda e, fn=fn: None if self.typing(e) else fn())
        root.bind("<Escape>", lambda e: self.deselect())
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = int(sw * 0.86), int(sh * 0.86)
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        root.minsize(self.P(900), self.P(600))
        root.after(50, self.poll_events)

    # ================================================================ setup
    def P(self, x):
        """Logical pixels -> real pixels (so sizes look right on high-DPI screens)."""
        return int(round(x * self.scale))

    def F(self, size, weight="normal"):
        return (self.ui_family, size, weight)

    def setup_fonts(self):
        have = set(tkfont.families())
        pick = lambda names, fb: next((n for n in names if n in have), fb)
        self.ui_family = pick(["Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter", "Ubuntu",
                               "Cantarell", "DejaVu Sans"], "Helvetica")
        self.mono_family = pick(["Cascadia Mono", "Consolas", "Menlo", "JetBrains Mono",
                                 "DejaVu Sans Mono"], "Courier")
        self.symbol_family = pick(["Segoe UI Symbol", "Arial Unicode MS", "Apple Symbols",
                                   "DejaVu Sans"], self.ui_family)
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=self.ui_family, size=10)

    def setup_style(self):
        r, P = self.root, self.P
        st = ttk.Style(r)
        st.theme_use("clam")
        st.configure(".", background=PANEL, foreground=TEXT, fieldbackground=CARD, bordercolor=BORDER,
                     lightcolor=PANEL, darkcolor=PANEL, troughcolor=CARD, focuscolor=PANEL,
                     selectbackground=ACCENT, selectforeground=ON_ACCENT, insertcolor=TEXT,
                     arrowcolor=MUTED, font=self.F(10))
        st.configure("Side.TFrame", background=PANEL)
        st.configure("Board.TFrame", background=BG)
        st.configure("TLabel", background=PANEL, foreground=TEXT)
        st.configure("Field.TLabel", foreground=MUTED)
        st.configure("Hint.TLabel", foreground=FAINT, font=self.F(9))
        st.configure("Head.TLabel", foreground=TEXT, font=self.F(10, "bold"))
        st.configure("Score.TLabel", foreground=TEXT, font=self.F(13, "bold"))
        st.configure("Status.TLabel", foreground=MUTED, font=self.F(9))

        st.configure("TButton", background=CARD, foreground=TEXT, bordercolor=BORDER,
                     lightcolor=CARD, darkcolor=CARD, padding=(P(12), P(6)), relief="flat")
        st.map("TButton",
               background=[("disabled", PANEL), ("pressed", BORDER), ("active", HOVER)],
               lightcolor=[("disabled", PANEL), ("pressed", BORDER), ("active", HOVER)],
               darkcolor=[("disabled", PANEL), ("pressed", BORDER), ("active", HOVER)],
               foreground=[("disabled", FAINT)])
        st.configure("Accent.TButton", background=ACCENT, foreground=ON_ACCENT, bordercolor=ACCENT,
                     lightcolor=ACCENT, darkcolor=ACCENT, font=self.F(10, "bold"))
        st.map("Accent.TButton",
               background=[("disabled", "#34402b"), ("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)],
               lightcolor=[("disabled", "#34402b"), ("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)],
               darkcolor=[("disabled", "#34402b"), ("pressed", ACCENT_PRESSED), ("active", ACCENT_HOVER)],
               bordercolor=[("disabled", "#34402b")],
               foreground=[("disabled", "#7d8a70")])
        st.configure("Nav.TButton", padding=(P(10), P(4)), font=self.F(11))
        st.configure("Small.TButton", padding=(P(8), P(3)))

        for widget in ("TEntry", "TCombobox", "TSpinbox"):
            st.configure(widget, fieldbackground=CARD, foreground=TEXT, background=CARD,
                         bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD, padding=P(5),
                         arrowcolor=MUTED, insertcolor=TEXT)
            st.map(widget, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", CARD)],
                   fieldbackground=[("readonly", CARD), ("disabled", PANEL)],
                   foreground=[("disabled", FAINT)],
                   selectbackground=[("readonly", CARD)], selectforeground=[("readonly", TEXT)],
                   background=[("active", HOVER), ("pressed", HOVER)])
        r.option_add("*TCombobox*Listbox.background", CARD)
        r.option_add("*TCombobox*Listbox.foreground", TEXT)
        r.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        r.option_add("*TCombobox*Listbox.selectForeground", ON_ACCENT)
        r.option_add("*TCombobox*Listbox.font", self.F(10))
        r.option_add("*TCombobox*Listbox.borderWidth", 0)

        for name, bg in (("TCheckbutton", PANEL), ("Board.TCheckbutton", BG)):
            st.configure(name, background=bg, foreground=MUTED, indicatorbackground=CARD,
                         indicatorforeground=ON_ACCENT, upperbordercolor=BORDER,
                         lowerbordercolor=BORDER, indicatorsize=P(14), indicatormargin=(0, 0, P(6), 0))
            st.map(name, background=[("active", bg)], foreground=[("active", TEXT)],
                   indicatorbackground=[("selected", ACCENT), ("active", HOVER)])

        st.configure("Seg.Toolbutton", background=CARD, foreground=MUTED, padding=(P(14), P(7)),
                     anchor="center", font=self.F(10, "bold"), bordercolor=CARD,
                     lightcolor=CARD, darkcolor=CARD)
        st.map("Seg.Toolbutton",
               background=[("selected", ACCENT), ("active", HOVER)],
               lightcolor=[("selected", ACCENT), ("active", HOVER)],
               darkcolor=[("selected", ACCENT), ("active", HOVER)],
               foreground=[("selected", ON_ACCENT), ("disabled", FAINT)])

        st.configure("Horizontal.TScale", background=ACCENT, troughcolor=CARD, bordercolor=PANEL,
                     lightcolor=ACCENT, darkcolor=ACCENT, sliderlength=P(16))
        st.configure("Vertical.TScrollbar", background=CARD, troughcolor=CARD, bordercolor=CARD,
                     lightcolor=CARD, darkcolor=CARD, arrowcolor=MUTED, gripcount=0)
        st.map("Vertical.TScrollbar", background=[("active", HOVER)])

    def load_pieces(self):
        if not HAVE_PIL:
            return {}
        try:
            return {k: Image.open(io.BytesIO(base64.b64decode(v))).convert("RGBA")
                    for k, v in PIECE_DATA.items()}
        except Exception:
            return {}

    def piece_image(self, key, size=None):
        size = size or self.sq
        if not self.base_pieces:
            return None
        if (key, size) not in self.piece_cache:
            img = self.base_pieces[key].resize((size, size), Image.LANCZOS)
            self.piece_cache[(key, size)] = ImageTk.PhotoImage(img)
        return self.piece_cache[(key, size)]

    # ================================================================ layout
    def build_ui(self, saved):
        P = self.P
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # ----- left: the board
        left = ttk.Frame(self.root, style="Board.TFrame", padding=(P(16), P(12), P(16), P(12)))
        left.grid(row=0, column=0, sticky="nsew")
        self.canvas = tk.Canvas(left, bg=BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<ButtonPress-3>", lambda e: self.deselect())

        nav = ttk.Frame(left, style="Board.TFrame")
        nav.pack(pady=(P(10), 0))
        for text, fn in (("⏮", self.first_move), ("◀", self.prev_move),
                         ("▶", self.next_move), ("⏭", self.last_move)):
            ttk.Button(nav, text=text, style="Nav.TButton", command=fn, width=3).pack(side="left", padx=P(2))
        ttk.Button(nav, text="Flip board", command=self.flip_board).pack(side="left", padx=(P(14), P(4)))
        self.takeback_btn = ttk.Button(nav, text="Take back", command=self.take_back, state="disabled")
        self.takeback_btn.pack(side="left", padx=P(4))
        self.autoflip_var = tk.BooleanVar(value=saved.get("autoflip", True))
        ttk.Checkbutton(nav, text="My side at the bottom", variable=self.autoflip_var,
                        style="Board.TCheckbutton", command=self.redraw).pack(side="left", padx=(P(14), 0))
        self.follow_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(nav, text="Follow live game", variable=self.follow_var,
                        style="Board.TCheckbutton", command=self.on_follow_toggle).pack(side="left", padx=(P(14), 0))
        self.sound_var = tk.BooleanVar(value=saved.get("sound", True))
        ttk.Checkbutton(nav, text="Sound", variable=self.sound_var,
                        style="Board.TCheckbutton").pack(side="left", padx=(P(14), 0))

        # ----- right: settings, games, moves
        side = ttk.Frame(self.root, style="Side.TFrame", padding=P(16))
        side.grid(row=0, column=1, sticky="ns")

        seg = ttk.Frame(side, style="Side.TFrame")
        seg.pack(fill="x")
        self.mode_var = tk.StringVar(value=saved.get("mode", "bots"))
        self.mode_buttons = []
        for text, value in (("Bot vs bot", "bots"), ("Play vs my bot", "human")):
            b = ttk.Radiobutton(seg, text=text, value=value, variable=self.mode_var,
                                style="Seg.Toolbutton", command=self.apply_mode)
            b.pack(side="left", fill="x", expand=True)
            self.mode_buttons.append(b)

        grid = ttk.Frame(side, style="Side.TFrame")
        grid.pack(fill="x", pady=(P(14), 0))
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        def label(text, row, col):
            w = ttk.Label(grid, text=text, style="Field.TLabel")
            w.grid(row=row, column=col, sticky="w", padx=(0 if col == 0 else P(10), P(8)), pady=P(4))
            return w

        def place(w, row, col, span=1, sticky="ew"):
            w.grid(row=row, column=col, columnspan=span, sticky=sticky, pady=P(4))
            return w

        self.me_var = tk.StringVar(value=saved.get("me", str(KIT / "my_bot")))
        self.opp_var = tk.StringVar(value=saved.get("opp", "level1"))
        self.playas_var = tk.StringVar(value=saved.get("play_as", "White"))
        self.games_var = tk.StringVar(value=str(saved.get("games", 4)))
        self.time_var = tk.StringVar(value=str(saved.get("time", config.DEFAULT_TIME_PER_MOVE)))
        self.variant_var = tk.StringVar(value=saved.get("variant", "standard"))
        self.position_var = tk.StringVar(value=saved.get("position", ""))
        self.seed_var = tk.StringVar(value=saved.get("seed", ""))
        self.sf_var = tk.StringVar(value=saved.get("stockfish") or STOCKFISH_DEFAULT)
        self.delay_var = tk.DoubleVar(value=self.delay_seconds)

        label("My bot", 0, 0)
        place(ttk.Entry(grid, textvariable=self.me_var, width=26), 0, 1, 3)
        place(ttk.Button(grid, text="Browse", style="Small.TButton",
                         command=lambda: self.browse(self.me_var)), 0, 4, sticky="e")

        self.bots_only, self.human_only = [], []
        self.bots_only += [label("Opponent", 1, 0),
                           place(ttk.Combobox(grid, textvariable=self.opp_var, values=list(NAMED.keys()),
                                              width=24), 1, 1, 3),
                           place(ttk.Button(grid, text="Browse", style="Small.TButton",
                                            command=lambda: self.browse(self.opp_var)), 1, 4, sticky="e")]
        self.human_only += [label("Play as", 1, 0),
                            place(ttk.Combobox(grid, textvariable=self.playas_var, state="readonly",
                                               values=["White", "Black", "Random"], width=10), 1, 1, sticky="w")]

        self.bots_only += [label("Games", 2, 0),
                           place(ttk.Spinbox(grid, from_=1, to=200, textvariable=self.games_var, width=6),
                                 2, 1, sticky="w")]
        self.time_label = label("Time / move", 2, 2)
        self.time_box = place(ttk.Combobox(grid, textvariable=self.time_var, values=["0.25", "0.5", "1.0"],
                                           width=6), 2, 3, 2, "w")

        self.bots_only += [label("Rules", 3, 0),
                           place(ttk.Combobox(grid, textvariable=self.variant_var, state="readonly",
                                              values=list(variants.available()), width=11), 3, 1, sticky="w")]
        self.pos_label = label("Position", 3, 2)
        self.pos_entry = place(ttk.Entry(grid, textvariable=self.position_var, width=7), 3, 3, 2, "w")

        self.bots_only += [label("Seed", 4, 0),
                           place(ttk.Entry(grid, textvariable=self.seed_var, width=12), 4, 1, sticky="w")]

        self.bots_only += [label("Stockfish", 5, 0),
                           place(ttk.Entry(grid, textvariable=self.sf_var, width=26), 5, 1, 3),
                           place(ttk.Button(grid, text="Browse", style="Small.TButton",
                                            command=lambda: self.browse(self.sf_var, exe=True)), 5, 4, sticky="e")]

        self.delay_label = ttk.Label(grid, text=f"{self.delay_seconds:.1f} s", style="Field.TLabel")
        self.bots_only += [label("Pause", 6, 0),
                           place(ttk.Scale(grid, from_=0.0, to=2.0, variable=self.delay_var,
                                           command=self.on_delay), 6, 1, 3),
                           place(self.delay_label, 6, 4, sticky="e")]

        ttk.Label(side, text="Position: blank = random, 518 = normal chess.  Seed: blank = random.",
                  style="Hint.TLabel").pack(anchor="w", pady=(P(2), 0))

        buttons = ttk.Frame(side, style="Side.TFrame")
        buttons.pack(fill="x", pady=(P(14), 0))
        self.start_btn = ttk.Button(buttons, text="Start match", style="Accent.TButton", command=self.on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self.on_stop, state="disabled")
        self.stop_btn.pack(side="left", padx=P(8))
        ttk.Button(buttons, text="Open saved games", command=self.open_save_dir).pack(side="right")

        self.score_label = ttk.Label(side, text="", style="Score.TLabel")
        self.score_label.pack(anchor="w", pady=(P(12), 0))
        self.status_var = tk.StringVar(value="")
        ttk.Label(side, textvariable=self.status_var, style="Status.TLabel",
                  wraplength=P(380)).pack(anchor="w")

        ttk.Label(side, text="Games", style="Head.TLabel").pack(anchor="w", pady=(P(12), P(4)))
        self.game_list = tk.Listbox(side, height=6, exportselection=False, activestyle="none",
                                    bg=CARD, fg=TEXT, selectbackground=HOVER, selectforeground=TEXT,
                                    highlightthickness=0, bd=0, font=(self.mono_family, 9))
        self.game_list.pack(fill="x")
        self.game_list.bind("<<ListboxSelect>>", self.on_pick_game)

        self.details = tk.Text(side, height=5, width=40, bg=CARD, fg=MUTED, bd=0, highlightthickness=0,
                               padx=P(10), pady=P(8), font=(self.mono_family, 9), wrap="word")
        self.details.pack(side="bottom", fill="x")
        ttk.Label(side, text="Details", style="Head.TLabel").pack(side="bottom", anchor="w", pady=(P(12), P(4)))

        ttk.Label(side, text="Moves", style="Head.TLabel").pack(anchor="w", pady=(P(12), P(4)))
        moves = ttk.Frame(side, style="Side.TFrame")
        moves.pack(fill="both", expand=True)
        self.move_text = tk.Text(moves, width=40, bg=CARD, fg=TEXT, bd=0, highlightthickness=0,
                                 padx=P(10), pady=P(8), font=(self.mono_family, 10), cursor="arrow",
                                 wrap="none", spacing1=P(2), spacing3=P(2))
        sb = ttk.Scrollbar(moves, command=self.move_text.yview)
        self.move_text.config(yscrollcommand=sb.set, state="disabled")
        self.move_text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.move_text.tag_configure("num", foreground=FAINT)
        self.move_text.tag_configure("time", foreground=FAINT, font=(self.mono_family, 8))
        self.move_text.tag_configure("cur", background=ACCENT, foreground=ON_ACCENT)
        self.move_text.tag_bind("move", "<Button-1>", self.on_move_click)
        self.move_text.tag_bind("move", "<Enter>", lambda e: self.move_text.config(cursor="hand2"))
        self.move_text.tag_bind("move", "<Leave>", lambda e: self.move_text.config(cursor="arrow"))


    def apply_mode(self):
        bots = self.mode_var.get() == "bots"
        for w in self.bots_only:
            w.grid() if bots else w.grid_remove()
        for w in self.human_only:
            w.grid_remove() if bots else w.grid()
        # in "play" mode the left column is free, so move Time and Position there
        col = 2 if bots else 0
        for lab, box, row in ((self.time_label, self.time_box, 2), (self.pos_label, self.pos_entry, 3)):
            lab.grid(row=row, column=col, padx=(self.P(10) if bots else 0, self.P(8)))
            box.grid(row=row, column=col + 1)
        self.start_btn.config(text="Start match" if bots else "Start game")
        self.stop_btn.config(text="Stop" if bots else "Resign")

    def on_delay(self, value):
        self.delay_seconds = float(value)
        self.delay_label.config(text=f"{self.delay_seconds:.1f} s")

    # ================================================================ board drawing
    def on_canvas_resize(self, event):
        self.cw, self.ch = event.width, event.height
        if self._resize_job:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(30, self.relayout)

    def relayout(self):
        self._resize_job = None
        bh = self.bar_h
        sq = max(24, min((self.cw - 4) // 8, (self.ch - 2 * bh - 4) // 8))
        if sq != self.sq:
            self.sq = sq
            self.piece_cache.clear()
        self.x0 = (self.cw - 8 * sq) // 2
        self.y0 = (self.ch - (8 * sq + 2 * bh)) // 2 + bh
        self.redraw()

    def current(self):
        """(game, board, last move) for whatever the board should show right now."""
        if self.view_game is not None and self.view_game < len(self.games):
            g = self.games[self.view_game]
            if g.boards:
                self.view_ply = max(0, min(self.view_ply, len(g.boards) - 1))
                last = g.moves[self.view_ply - 1] if self.view_ply > 0 else None
                return g, g.boards[self.view_ply], last
            return g, self.preview, None
        return None, self.preview, None

    def is_flipped(self, g):
        auto = self.autoflip_var.get() and g is not None and not g.bottom_white
        return auto != self.manual_flip

    def square_xy(self, square, flipped):
        f, r = chess.square_file(square), chess.square_rank(square)
        col, row = (7 - f, r) if flipped else (f, 7 - r)
        return self.x0 + col * self.sq, self.y0 + row * self.sq

    def xy_square(self, x, y, flipped):
        col, row = (x - self.x0) // self.sq, (y - self.y0) // self.sq
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        return chess.square(7 - col, row) if flipped else chess.square(col, 7 - row)

    def draw_piece(self, piece, cx, cy, tag=()):
        key = ("w" if piece.color == chess.WHITE else "b") + piece.symbol().upper()
        img = self.piece_image(key)
        if img:
            self.canvas.create_image(cx, cy, image=img, tags=tag)
        else:   # no Pillow: simple symbol pieces
            font = (self.symbol_family, -int(self.sq * 0.78))
            fill, outline = ("#ffffff", "#000000") if piece.color == chess.WHITE else ("#000000", "#000000")
            self.canvas.create_text(cx, cy + 2, text=GLYPHS[piece.symbol().upper()], font=font, fill=fill, tags=tag)
            if piece.color == chess.WHITE:
                self.canvas.create_text(cx, cy + 2, text=chr(ord(GLYPHS[piece.symbol().upper()]) - 6),
                                        font=font, fill=outline, tags=tag)

    def redraw(self):
        c, sq = self.canvas, self.sq
        c.delete("all")
        g, board, last = self.current()
        flipped = self.is_flipped(g)
        live_play = self.on_live_human_board()
        targets = self.targets_from(self.selected) if (live_play and self.selected is not None) else set()
        check_sq = board.king(board.turn) if board.is_check() else None
        coord_font = (self.ui_family, -max(9, int(sq * 0.16)), "bold")
        dragging_from = self.drag["from"] if (self.drag and self.drag["moved"]) else None

        for s in chess.SQUARES:
            x, y = self.square_xy(s, flipped)
            f, r = chess.square_file(s), chess.square_rank(s)
            light = (f + r) % 2 == 1
            color = LIGHT_SQ if light else DARK_SQ
            if (last and s in (last.from_square, last.to_square)) or (live_play and s == self.selected):
                color = HL_LIGHT if light else HL_DARK
            c.create_rectangle(x, y, x + sq, y + sq, fill=color, width=0)
            if s == check_sq:
                pad = sq * 0.06
                c.create_oval(x + pad, y + pad, x + sq - pad, y + sq - pad, fill=CHECK_C, width=0)
            coord_color = DARK_SQ if light else LIGHT_SQ
            if x == self.x0:
                c.create_text(x + sq * 0.06, y + sq * 0.04, text=str(r + 1), anchor="nw",
                              fill=coord_color, font=coord_font)
            if y == self.y0 + 7 * sq:
                c.create_text(x + sq * 0.94, y + sq * 0.97, text="abcdefgh"[f], anchor="se",
                              fill=coord_color, font=coord_font)
            piece = board.piece_at(s)
            if piece and s != dragging_from:
                self.draw_piece(piece, x + sq / 2, y + sq / 2)
            if s in targets:
                mark = darken(color, 0.82)
                if piece:
                    w = sq * 0.08
                    c.create_oval(x + w / 2, y + w / 2, x + sq - w / 2, y + sq - w / 2, outline=mark, width=w)
                else:
                    rad = sq * 0.15
                    c.create_oval(x + sq / 2 - rad, y + sq / 2 - rad, x + sq / 2 + rad, y + sq / 2 + rad,
                                  fill=mark, width=0)

        self.draw_bars(g, flipped)
        if dragging_from is not None:
            piece = board.piece_at(dragging_from)
            if piece:
                self.draw_piece(piece, self.drag["x"], self.drag["y"], tag=("dragpiece",))

    def draw_bars(self, g, flipped):
        c, bh, sq = self.canvas, self.bar_h, self.sq
        for white_side, top in ((flipped, self.y0 - bh), (not flipped, self.y0 + 8 * sq)):
            yc = top + bh / 2
            name = (g.white if white_side else g.black) if g else ("White" if white_side else "Black")
            rad = bh * 0.2
            c.create_oval(self.x0 + 1, yc - rad, self.x0 + 1 + 2 * rad, yc + rad,
                          fill="#f2f2f2" if white_side else "#111111", outline=FAINT)
            c.create_text(self.x0 + 2 * rad + self.P(10), yc, text=name, anchor="w", fill=TEXT,
                          font=self.F(11, "bold"))
            text, color = self.bar_status(g, white_side)
            c.create_text(self.x0 + 8 * sq, yc, text=text, anchor="e", fill=color, font=self.F(10))
        if g is not None and sq >= 48:       # which Chess960 start position this game is from
            label = f"Game {g.number}  ·  Position #{g.pid}" + ("  (normal chess)" if g.pid == 518 else "")
            c.create_text(self.x0 + 4 * sq, self.y0 - bh / 2, text=label, fill=MUTED, font=self.F(10))

    def bar_status(self, g, white_side):
        if g is None or not g.boards:
            return "", MUTED
        color = chess.WHITE if white_side else chess.BLACK
        at_end = self.view_ply == len(g.boards) - 1
        if at_end and g.result:
            pts = {"1-0": 1.0, "0-1": 0.0}.get(g.result, 0.5)
            mine = pts if white_side else 1 - pts
            return {1.0: ("Won", WIN_C), 0.0: ("Lost", LOSS_C), 0.5: ("Draw", DRAW_C)}[mine]
        if at_end and g.live and g.boards[-1].turn == color:
            if g.kind == "human" and color == (chess.WHITE if g.bottom_white else chess.BLACK):
                return "Your move", ACCENT
            return "Thinking…", ACCENT
        for i in range(self.view_ply, 0, -1):
            if g.boards[i - 1].turn == color:
                return f"{g.times[i - 1]:.2f} s", MUTED
        return "", MUTED

    # ================================================================ move list / game list
    def fill_move_list(self, g):
        t = self.move_text
        t.config(state="normal")
        t.delete("1.0", "end")
        for i, san in enumerate(g.sans):
            b = g.boards[i]
            if b.turn == chess.WHITE or i == 0:
                if i > 0:
                    t.insert("end", "\n")
                t.insert("end", f"{b.fullmove_number:>3}.  ", ("num",))
                if b.turn == chess.BLACK:
                    t.insert("end", " " * 16)
            t.insert("end", f"{san:<8}", ("move", f"p{i + 1}"))
            t.insert("end", f"{g.times[i]:4.2f}s   ", ("time",))
        t.config(state="disabled")
        self.highlight_ply()

    def highlight_ply(self):
        t = self.move_text
        t.tag_remove("cur", "1.0", "end")
        ranges = t.tag_ranges(f"p{self.view_ply}") if self.view_ply > 0 else ()
        if ranges:
            t.tag_add("cur", *ranges)
            t.see(ranges[0])
        else:
            t.see("1.0")

    def on_move_click(self, event):
        for tag in self.move_text.tag_names(f"@{event.x},{event.y}"):
            if tag.startswith("p") and tag[1:].isdigit():
                self.follow_var.set(False)
                self.view_ply = int(tag[1:])
                self.refresh_view()
                return

    def game_line(self, g):
        if g.result:
            who = "you " if g.kind == "human" else ""
            verdict = {"WIN": "won", "LOSS": "lost", "DRAW": "draw"}[g.verdict] if who else g.verdict
            return f"{g.number:>2}  {g.white} – {g.black}   {g.result}  {who}{verdict}  ({g.reason})"
        if not g.live:
            return f"{g.number:>2}  {g.white} – {g.black}   (stopped)"
        return f"{g.number:>2}  {g.white} – {g.black}   playing…"

    def update_game_line(self, index):
        g = self.games[index]
        selected = self.game_list.curselection()
        self.game_list.delete(index)
        self.game_list.insert(index, self.game_line(g))
        if g.result:
            self.game_list.itemconfig(index, foreground=VERDICT_COLOR[g.verdict])
        if index in selected:
            self.game_list.selection_set(index)

    def fill_details(self, g):
        self.details.delete("1.0", "end")
        text = g.summary + (("\n" + g.error) if g.error else "")
        if g.number:                                    # (the blank placeholder game has number 0)
            text = f"Position #{g.pid}\n" + text
        self.details.insert("end", text.strip())

    def refresh_view(self):
        self.redraw()
        self.highlight_ply()

    def show_game(self, index, to_end=False):
        self.view_game = index
        g = self.games[index]
        if to_end:
            self.view_ply = len(g.boards) - 1
        self.selected = None
        self.fill_move_list(g)
        self.fill_details(g)
        self.game_list.selection_clear(0, "end")
        self.game_list.selection_set(index)
        self.game_list.see(index)
        self.refresh_view()

    # ================================================================ navigation
    def on_pick_game(self, _event):
        sel = self.game_list.curselection()
        if not sel or sel[0] == self.view_game:
            return
        index = sel[0]
        if self.games[index].live:
            self.follow_var.set(True)
            self.show_game(index, to_end=True)
        else:
            self.follow_var.set(False)
            self.view_ply = 0
            self.show_game(index)

    def on_follow_toggle(self):
        if self.follow_var.get() and self.games:
            self.show_game(len(self.games) - 1, to_end=True)

    def first_move(self):
        self.follow_var.set(False)
        self.view_ply = 0
        self.refresh_view()

    def prev_move(self):
        self.follow_var.set(False)
        self.view_ply -= 1
        self.refresh_view()

    def next_move(self):
        old = self.view_ply
        self.view_ply += 1
        self.refresh_view()
        g, _, _ = self.current()                       # current() also keeps view_ply in range
        if g is not None and self.view_ply == old + 1:   # stepped forward one move: play its sound
            self.play_move_sound(g.boards[self.view_ply - 1], g.moves[self.view_ply - 1])

    def last_move(self):
        self.view_ply = 10 ** 9
        self.refresh_view()

    def flip_board(self):
        self.manual_flip = not self.manual_flip
        self.redraw()

    def deselect(self):
        self.selected = None
        self.drag = None
        self.redraw()

    @staticmethod
    def typing(event):
        return isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, ttk.Spinbox, tk.Text))

    def browse(self, var, exe=False):
        types = [("Programs", "*.exe"), ("All files", "*.*")] if exe else [("Python files", "*.py"), ("All files", "*.*")]
        path = filedialog.askopenfilename(initialdir=str(KIT), filetypes=types)
        if path:
            var.set(path)

    def open_save_dir(self):
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(SAVE_DIR)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(SAVE_DIR)])

    # ================================================================ shared bits
    def add_move(self, gi, before, after, move, san, secs):
        g = self.games[gi]
        if not g.boards:
            g.boards.append(before)
        g.boards.append(after)
        g.moves.append(move)
        g.sans.append(san)
        g.times.append(secs)
        if self.view_game == gi:
            if self.follow_var.get():
                self.view_ply = len(g.boards) - 1
            self.fill_move_list(g)
            self.redraw()
            if self.view_ply == len(g.boards) - 1:       # the board on screen shows this new move
                self.play_move_sound(before, move)

    def play_move_sound(self, before, move):
        """The 'tock' for a move; a heavier one for a capture."""
        if self.sound_var.get():
            self.sounds.play("capture" if before.is_capture(move) else "move")

    def new_game(self, white, black, pid, bottom_white, kind):
        g = Game(len(self.games) + 1, white, black, pid, bottom_white, kind)
        self.games.append(g)
        self.game_list.insert("end", self.game_line(g))
        if self.follow_var.get() or len(self.games) == 1:
            self.show_game(len(self.games) - 1, to_end=True)
        return g

    def set_running(self, running):
        self.start_btn.config(state="disabled" if running else "normal")
        self.stop_btn.config(state="normal" if running else "disabled")
        for b in self.mode_buttons:
            b.config(state="disabled" if running else "normal")
        self.update_takeback()

    def reset_games(self):
        self.games.clear()
        self.game_list.delete(0, "end")
        self.view_game = None
        self.view_ply = 0
        self.selected = None
        self.fill_move_list(Game(0, "", "", 0, True, "bots"))
        self.details.delete("1.0", "end")
        self.follow_var.set(True)
        self.manual_flip = False
        self.score_label.config(text="")

    def on_start(self):
        self.save_settings()
        if self.mode_var.get() == "bots":
            self.start_match()
        else:
            self.start_human_game()

    def on_stop(self):
        if self.hg and not self.hg["over"]:
            self.finish_human("0-1" if self.hg["human_color"] == chess.WHITE else "1-0", "you resigned")
        else:
            self.stop_flag.set()
            self.stop_btn.config(state="disabled")

    def parse_common(self):
        me = self.me_var.get().strip()
        if not Path(me).exists():
            raise ValueError(f"Your bot was not found:\n{me}")
        t = float(self.time_var.get())
        pos = self.position_var.get().strip()
        pos = int(pos) if pos else None
        if pos is not None and not 0 <= pos <= 959:
            raise ValueError("Position must be a number from 0 to 959.")
        return me, t, pos

    @staticmethod
    def bot_name(path):
        p = Path(path)
        return p.stem if p.is_file() else p.name

    # ================================================================ bot vs bot
    def start_match(self):
        try:
            me, t, pos = self.parse_common()
            opp = self.opp_var.get().strip()
            games = int(self.games_var.get())
            seed_text = self.seed_var.get().strip()
            seed = int(seed_text) if seed_text else random.randrange(10 ** 9)
            variant = self.variant_var.get()
            if games < 1:
                raise ValueError("Games must be at least 1.")
            if opp not in NAMED and not Path(opp).exists():
                raise ValueError(f"Opponent not found:\n{opp}")
            if opp.startswith("stockfish"):
                if variant != "standard":
                    raise ValueError("Stockfish only plays normal Chess960 rules. Use level1/level2 for variants.")
                sf = self.sf_var.get().strip().strip('"')
                if sf:
                    os.environ["STOCKFISH_PATH"] = str(Path(sf).expanduser().resolve())
                sys.path.insert(0, str(KIT / "practice"))
                from _stockfish import find_stockfish
                find_stockfish()             # raises RuntimeError with a helpful message if missing
        except Exception as e:
            messagebox.showerror("Can't start", str(e))
            return

        me_name = self.bot_name(me)
        opp_name = opp if opp in NAMED else self.bot_name(opp)
        if opp_name == me_name:
            opp_name += " (2)"
        self.reset_games()
        self.hg = None
        positions_text = f"#{pos} in every game" if pos is not None else f"random, seed {seed}"
        self.new_session("bots", f"{me_name} vs {opp_name}", games, me_name, opp_name, [
            ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("My bot", f"{me_name} (`{me}`)"),
            ("Opponent", opp_name),
            ("Time per move", f"{t} s"),
            ("Rules", variant),
            ("Positions", positions_text),
        ])
        self.stop_flag.clear()
        self.set_running(True)
        settings = dict(me=me, opp=opp, games=games, time=t, variant=variant, position=pos, seed=seed,
                        me_name=me_name, opp_name=opp_name)
        self.worker = threading.Thread(target=self.run_match, args=(settings,), daemon=True)
        self.worker.start()

    def run_match(self, s):
        """Background thread: plays the games. It never touches the window directly,
        it only puts messages in self.events (handled by poll_events)."""
        try:
            n_positions = (s["games"] + 1) // 2
            if s["position"] is not None:
                positions = [s["position"]] * n_positions
            else:
                positions = pick_positions(n_positions, s["seed"])
            score_me = 0.0
            for gi in range(s["games"]):
                if self.stop_flag.is_set():
                    break
                pid = positions[gi // 2]
                me = make_player(s["me"], s["me_name"])
                opp = make_player(s["opp"], s["opp_name"])
                me_white = gi % 2 == 0
                white, black = (me, opp) if me_white else (opp, me)
                self.events.put(("start", white.name, black.name, pid, me_white))

                def on_move(board, move, secs, gi=gi):
                    # called by the referee for every move, BEFORE the move is played on its board
                    before = board.copy(stack=False)
                    san = board.san(move)
                    after = before.copy(stack=False)
                    after.push(move)
                    self.events.put(("move", gi, before, after, move, san, secs))
                    end = time.time() + self.delay_seconds   # pause so you can follow; bot clocks aren't running
                    while time.time() < end and not self.stop_flag.is_set():
                        time.sleep(0.02)
                    if self.stop_flag.is_set():
                        raise StopRequested

                try:
                    r = play_game(white, black, pid, s["time"], variant=s["variant"], on_move=on_move)
                except StopRequested:
                    self.events.put(("stopped", gi))
                    break

                mine = r.score_for(me_white)
                score_me += mine
                verdict = {1.0: "WIN", 0.0: "LOSS", 0.5: "DRAW"}[mine]
                summary = f"{r.result}  {r.reason}, {r.plies} plies\n"
                for player in (me, opp):
                    ts = r.think_times.get(player.name, [])
                    if ts:
                        summary += (f"{player.name} thinking: avg {sum(ts) / len(ts):.3f}s, "
                                    f"max {max(ts):.3f}s (limit {s['time']}s)\n")
                error = ("DETAILS:\n" + r.error.strip()) if r.error else ""
                self.events.put(("end", gi, r.result, r.reason, verdict, summary, error, r.pgn,
                                 s["me_name"], score_me, s["opp_name"], gi + 1 - score_me))
        except Exception:
            self.events.put(("crash", traceback.format_exc()))
        finally:
            self.events.put(("done",))

    def poll_events(self):
        try:
            while True:
                self.handle(self.events.get_nowait())
        except queue.Empty:
            pass
        self.root.after(30, self.poll_events)

    def handle(self, ev):
        kind = ev[0]
        if kind == "start":
            _, wname, bname, pid, me_white = ev
            self.new_game(wname, bname, pid, me_white, "bots")
        elif kind == "move":
            self.add_move(*ev[1:])
        elif kind == "end":
            _, gi, result, reason, verdict, summary, error, pgn, me_name, s_me, opp_name, s_opp = ev
            g = self.games[gi]
            g.live = False
            g.result, g.reason, g.verdict, g.summary, g.error, g.pgn = result, reason, verdict, summary, error, pgn
            self.update_game_line(gi)
            if self.view_game == gi:
                self.fill_details(g)
                self.redraw()
            self.score_label.config(text=f"{me_name} {s_me:g} – {s_opp:g} {opp_name}")
            self.write_session("in progress")
        elif kind == "stopped":
            g = self.games[ev[1]]
            g.live = False
            g.summary = "Stopped by you before the game finished (not saved)."
            self.update_game_line(ev[1])
            if self.view_game == ev[1]:
                self.fill_details(g)
                self.redraw()
        elif kind == "crash":
            messagebox.showerror("Something went wrong", ev[1])
        elif kind == "done":
            self.worker = None
            self.write_session("stopped by you" if self.stop_flag.is_set() else "finished")
            self.set_running(False)
        elif kind == "bot":
            self.on_bot_move(*ev[1:])

    # ================================================================ you vs your bot
    def start_human_game(self):
        try:
            me, t, pos = self.parse_common()
            bot = load_bot_module(me)
        except Exception as e:
            messagebox.showerror("Can't start", f"{e}\n\n{traceback.format_exc(limit=3)}")
            return
        choice = self.playas_var.get()
        human_white = random.random() < 0.5 if choice == "Random" else choice == "White"
        pid = pos if pos is not None else pick_positions(1, random.randrange(10 ** 9))[0]
        board = chess.Board.from_chess960_pos(pid)
        board.chess960 = True
        me_name = self.bot_name(me)

        self.reset_games()
        white, black = ("You", me_name) if human_white else (me_name, "You")
        self.new_session("human", f"You vs {me_name}", 1, "You", me_name, [
            ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("My bot", f"{me_name} (`{me}`)"),
            ("You played", "White" if human_white else "Black"),
            ("Bot time per move", f"{t} s"),
            ("Position", f"#{pid}"),
        ])
        g = self.new_game(white, black, pid, human_white, "human")
        g.boards.append(board.copy(stack=False))
        self.hg = dict(board=board, bot=bot, bot_name=me_name, time=t, gi=g.number - 1,
                       human_color=chess.WHITE if human_white else chess.BLACK,
                       thinking=False, token=0, over=False, notes=[], turn_started=time.perf_counter())
        self.show_game(g.number - 1, to_end=True)
        self.set_running(True)
        if not human_white:
            self.start_bot_turn()

    def on_live_human_board(self):
        hg = self.hg
        if not hg or hg["over"] or self.view_game != hg["gi"]:
            return False
        return self.view_ply == len(self.games[hg["gi"]].boards) - 1

    def can_move(self):
        hg = self.hg
        return (self.on_live_human_board() and not hg["thinking"]
                and hg["board"].turn == hg["human_color"])

    def targets_from(self, frm):
        board = self.hg["board"]
        out = set()
        for m in board.legal_moves:
            if m.from_square != frm:
                continue
            if board.is_castling(m):
                dest = chess.square(6 if board.is_kingside_castling(m) else 2, chess.square_rank(frm))
                out.add(dest if dest != frm else m.to_square)
            else:
                out.add(m.to_square)
        return out

    def find_move(self, frm, to):
        board = self.hg["board"]
        legal = [m for m in board.legal_moves if m.from_square == frm]
        matches = [m for m in legal if m.to_square == to]       # includes "king onto own rook" castling
        if not matches:
            for m in legal:   # also allow castling by moving the king to its final square (g- or c-file)
                if board.is_castling(m):
                    dest = chess.square(6 if board.is_kingside_castling(m) else 2, chess.square_rank(frm))
                    if dest == to:
                        matches = [m]
        if not matches:
            return None
        if len(matches) > 1:              # several moves to one square = a promotion
            choice = self.ask_promotion(board.turn)
            return next(m for m in matches if m.promotion == choice)
        return matches[0]

    def ask_promotion(self, color):
        win = tk.Toplevel(self.root, bg=CARD)
        win.title("Promote to")
        win.transient(self.root)
        win.resizable(False, False)
        chosen = {"piece": chess.QUEEN}

        def pick(piece_type):
            chosen["piece"] = piece_type
            win.destroy()

        prefix = "w" if color == chess.WHITE else "b"
        for pt, letter in ((chess.QUEEN, "Q"), (chess.ROOK, "R"), (chess.BISHOP, "B"), (chess.KNIGHT, "N")):
            img = self.piece_image(prefix + letter, self.sq)
            b = tk.Label(win, bg=CARD, cursor="hand2", image=img) if img else \
                tk.Label(win, bg=CARD, fg=TEXT, text=GLYPHS[letter], cursor="hand2",
                         font=(self.symbol_family, -int(self.sq * 0.7)))
            b.pack(side="left", padx=self.P(4), pady=self.P(4))
            b.bind("<Button-1>", lambda e, pt=pt: pick(pt))
            b.bind("<Enter>", lambda e, b=b: b.config(bg=HOVER))
            b.bind("<Leave>", lambda e, b=b: b.config(bg=CARD))
        win.geometry(f"+{self.root.winfo_pointerx() - self.sq * 2}+{self.root.winfo_pointery() - self.sq // 2}")
        win.grab_set()
        self.root.wait_window(win)
        return chosen["piece"]

    def on_press(self, e):
        hg = self.hg
        if not hg or hg["over"]:
            return
        if not self.on_live_human_board():        # you were looking at an older move: jump back to now
            self.follow_var.set(True)
            self.show_game(hg["gi"], to_end=True)
            return
        if not self.can_move():
            return
        g = self.games[hg["gi"]]
        s = self.xy_square(e.x, e.y, self.is_flipped(g))
        if s is None:
            self.deselect()
            return
        if self.selected is not None and s != self.selected and self.try_move(self.selected, s):
            return
        piece = hg["board"].piece_at(s)
        if piece and piece.color == hg["board"].turn:
            self.drag = {"from": s, "x": e.x, "y": e.y, "sx": e.x, "sy": e.y, "moved": False,
                         "was_selected": self.selected == s}
            self.selected = s
        else:
            self.selected = None
        self.redraw()

    def on_motion(self, e):
        d = self.drag
        if not d:
            return
        if not d["moved"]:
            if abs(e.x - d["sx"]) + abs(e.y - d["sy"]) < self.P(4):
                return                             # tiny wobble during a click: not a drag
            d["moved"] = True
            d["x"], d["y"] = e.x, e.y
            self.redraw()
        else:
            d["x"], d["y"] = e.x, e.y
            self.canvas.coords("dragpiece", e.x, e.y)

    def on_release(self, e):
        d = self.drag
        self.drag = None
        if not d or not self.hg:
            return
        g = self.games[self.hg["gi"]]
        s = self.xy_square(e.x, e.y, self.is_flipped(g))
        if d["moved"]:
            if s is not None and s != d["from"] and self.try_move(d["from"], s):
                return
        elif d["was_selected"]:
            self.selected = None                  # clicking a selected piece again un-selects it
        self.redraw()

    def try_move(self, frm, to):
        move = self.find_move(frm, to)
        if move is None:
            return False
        hg = self.hg
        board = hg["board"]
        before = board.copy(stack=False)
        san = board.san(move)
        board.push(move)
        self.selected = None
        self.drag = None
        self.add_move(hg["gi"], before, board.copy(stack=False), move, san,
                      time.perf_counter() - hg["turn_started"])
        if not self.check_human_end():
            self.start_bot_turn()
        self.update_takeback()
        return True

    def start_bot_turn(self):
        hg = self.hg
        hg["thinking"] = True
        hg["token"] += 1
        token, board, bot, t = hg["token"], hg["board"].copy(), hg["bot"], hg["time"]

        def work():
            try:
                start = time.perf_counter()
                move = bot.get_move(board, t)
                self.events.put(("bot", token, move, time.perf_counter() - start, ""))
            except Exception:
                self.events.put(("bot", token, None, 0.0, traceback.format_exc()))

        threading.Thread(target=work, daemon=True).start()
        self.redraw()
        self.update_takeback()

    def on_bot_move(self, token, move, secs, error):
        hg = self.hg
        if not hg or hg["over"] or token != hg["token"]:
            return                                 # an answer we no longer need (take back / resign)
        hg["thinking"] = False
        board = hg["board"]
        human_wins = "1-0" if hg["human_color"] == chess.WHITE else "0-1"
        if error:
            self.finish_human(human_wins, "your bot crashed", "DETAILS:\n" + error.strip())
            return
        if not isinstance(move, chess.Move) or move not in board.legal_moves:
            self.finish_human(human_wins, f"your bot returned an illegal move ({move})")
            return
        if secs > hg["time"] + 0.05:
            hg["notes"].append(f"Move {board.fullmove_number}: bot took {secs:.2f}s "
                               f"(limit {hg['time']}s, the arena would count this as a loss)")
        before = board.copy(stack=False)
        san = board.san(move)
        board.push(move)
        self.add_move(hg["gi"], before, board.copy(stack=False), move, san, secs)
        if not self.check_human_end():
            hg["turn_started"] = time.perf_counter()
            self.redraw()
        self.update_takeback()

    def check_human_end(self):
        board = self.hg["board"]
        outcome = board.outcome(claim_draw=True)
        if outcome:
            self.finish_human(outcome.result(), outcome.termination.name.replace("_", " ").lower())
            return True
        if board.ply() >= 200:
            self.finish_human("1/2-1/2", "200-ply limit")
            return True
        return False

    def finish_human(self, result, reason, error=""):
        hg = self.hg
        hg["over"] = True
        hg["token"] += 1
        hg["thinking"] = False
        g = self.games[hg["gi"]]
        g.live = False
        pts = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
        you = pts if hg["human_color"] == chess.WHITE else 1 - pts
        g.result, g.reason, g.error = result, reason, error
        g.verdict = {1.0: "WIN", 0.0: "LOSS", 0.5: "DRAW"}[you]
        bot_times = [g.times[i] for i in range(len(g.times)) if g.boards[i].turn != hg["human_color"]]
        g.summary = f"{result}  {reason}, {len(g.sans)} plies\n"
        if bot_times:
            g.summary += (f"{hg['bot_name']} thinking: avg {sum(bot_times) / len(bot_times):.3f}s, "
                          f"max {max(bot_times):.3f}s (limit {hg['time']}s)\n")
        g.summary += "".join(n + "\n" for n in hg["notes"])

        pgn = chess.pgn.Game.from_board(hg["board"])
        pgn.headers["Event"] = "Arena: you vs your bot"
        pgn.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
        pgn.headers["White"], pgn.headers["Black"] = g.white, g.black
        pgn.headers["Result"] = result
        pgn.headers["Termination"] = reason
        pgn.headers["Chess960Position"] = str(g.pid)       # same tag the bot-vs-bot games have
        g.pgn = str(pgn)

        self.update_game_line(hg["gi"])
        self.fill_details(g)
        self.score_label.config(text={"WIN": "You won", "LOSS": f"{hg['bot_name']} won", "DRAW": "Draw"}[g.verdict]
                                + f"  ({result}, {reason})")
        self.write_session("finished")
        self.set_running(False)
        self.redraw()

    def update_takeback(self):
        hg = self.hg
        ok = False
        if hg and not hg["over"]:
            stack = len(hg["board"].move_stack)
            human_to_move = hg["board"].turn == hg["human_color"]
            ok = (not human_to_move and stack >= 1) or (human_to_move and stack >= 2)
        self.takeback_btn.config(state="normal" if ok else "disabled")

    def take_back(self):
        """Undo your last move (and the bot's reply, if it already answered)."""
        hg = self.hg
        if not hg or hg["over"]:
            return
        board = hg["board"]
        n = 1 if board.turn != hg["human_color"] else 2
        if len(board.move_stack) < n:
            return
        hg["token"] += 1                           # ignore the bot if it is still thinking
        hg["thinking"] = False
        for _ in range(n):
            board.pop()
        g = self.games[hg["gi"]]
        del g.boards[-n:], g.moves[-n:], g.sans[-n:], g.times[-n:]
        hg["turn_started"] = time.perf_counter()
        self.selected = None
        self.follow_var.set(True)
        self.show_game(hg["gi"], to_end=True)
        self.update_takeback()

    # ================================================================ saving
    def new_session(self, kind, title, planned, me_label, opp_label, info):
        stamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
        path = SAVE_DIR / (safe_filename(f"{stamp} {title}") + ".md")
        self.session = dict(kind=kind, title=title, planned=planned, me=me_label, opp=opp_label,
                            info=info, path=path)
        self.status_var.set(f"Games will be saved to Test Matches\\{path.name}")

    def write_session(self, status):
        s = self.session
        done = [g for g in self.games if g.result]
        if not s or not done:
            return
        wins = sum(g.verdict == "WIN" for g in done)
        draws = sum(g.verdict == "DRAW" for g in done)
        losses = len(done) - wins - draws
        lines = [f"# {s['title']}", ""]
        lines += [f"- **{k}:** {v}" for k, v in s["info"]]
        lines.append(f"- **Status:** {status}, {len(done)} of {s['planned']} game(s) played")
        lines.append("")
        mine = wins + 0.5 * draws
        lines.append(f"**Score: {s['me']} {mine:g} – {len(done) - mine:g} {s['opp']}**  "
                     f"({wins} won, {draws} drawn, {losses} lost)")
        lines += ["", f"| # | White | Black | Result | {'My bot' if s['kind'] == 'bots' else 'You'} "
                      f"| How it ended | Moves |", "|---|---|---|---|---|---|---|"]
        for g in done:
            lines.append(f"| {g.number} | {g.white} | {g.black} | {g.result} | {g.verdict} | "
                         f"{g.reason} | {(len(g.sans) + 1) // 2} |")
        for g in done:
            lines += ["", f"## {g.title()}", ""]
            lines += [line + "  " for line in g.summary.strip().splitlines()]
            if g.error:
                lines += ["", "```text", g.error.strip(), "```"]
            lines += ["", "```pgn", g.pgn.strip(), "```"]
        try:
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            s["path"].write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.status_var.set(f"Saved to Test Matches\\{s['path'].name}")
        except Exception as e:
            self.status_var.set(f"Couldn't save the games: {e}")

    def load_settings(self):
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_settings(self):
        data = dict(me=self.me_var.get(), opp=self.opp_var.get(), play_as=self.playas_var.get(),
                    games=self.games_var.get(), time=self.time_var.get(), variant=self.variant_var.get(),
                    position=self.position_var.get(), seed=self.seed_var.get(),
                    stockfish=self.sf_var.get().strip().strip('"'), delay=round(self.delay_seconds, 2),
                    mode=self.mode_var.get(), autoflip=self.autoflip_var.get(),
                    sound=self.sound_var.get())
        try:
            SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def on_close(self):
        self.save_settings()
        if self.worker is not None:
            self.write_session("stopped (window closed)")
        self.stop_flag.set()
        self.root.after(300, self.root.destroy)   # give the game thread a moment to stop the bots


# ---------------------------------------------------------------- Windows: sharp text + dark title bar
def make_windows_sharp():
    """Without this, Windows blows the window up like a picture, which makes it blurry."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def dark_title_bar(root):
    if sys.platform != "win32":
        return
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        on = ctypes.c_int(1)
        for attribute in (20, 19):   # DWMWA_USE_IMMERSIVE_DARK_MODE (newer / older Windows 10)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(on),
                                                          ctypes.sizeof(on)) == 0:
                break
    except Exception:
        pass


# Piece images (cburnett set, GPLv2+), stored as text so this stays one file.
PIECE_DATA = {
    "bB": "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",
    "bK": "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",
    "bN": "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",
    "bP": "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",
    "bQ": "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",
    "bR": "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",
    "wB": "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",
    "wK": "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KTc3l2yBwsJCGjZsmKEyqwA8LvV+f6qYEDZv3ky2glqtpl27dlHfvn1NMoAVK1aYrSzLli0z+rk+Pj60bds2vSdP9CRNTU300EMPGSp/IzT+SJJkvtjLv/HGG2SLXLt2jebMmdNlA4iMjDRbGcLCwox65rhx40gul5OtolQq6emnnzbGT6uP1JRfhv+4Jt+SHnvsMVKr1WTL7Nu3j/z8/LpkBOfPn+/2c7/99luj+vqrV682eSrT2i3rwoULDb3TTqkZwEqhlx04cCDV19eTPVBWVtalscF7773XreddvHiRfH19RZ/Ru3dv2r9/P9kTSqWSHn/8cUPye1gqyu8LoFboRVNSUuyq8tra2oxpxgkA3XvvvSY/59dff6WoqCjR+/fr149OnjxJ9khTU5OhadLLkMjR8C8LveQjjzxC9srmzZvJxcXFoBGY4hinUCjogQceEL1vWFgYXbhwgeyZkpISQy3ccntXfjcAFfpeztnZmfLz8+26Avft20eenp6iihoREdHlvvny5csNKn95eTlJgeTkZLF3LYedb9udJfRyM2bMkEQF/vDDDySTyUQV9plnnjH6fnv37hVd9LrjjjuMOmPUnpg+fbqY/B6zZwNIEXqxEydOSKYCMzIyqHfv3qJG8P777xu8T2VlpehMk4+Pj923mvrIzc0Vk91n9qr8ftD4zN/yUuPHj5dcJR47dkx0yd/NzY2OHTsmOj04efJkUe/No0ePklQRmV1rgA3tHzBL9+fjjz+WZCXu379fdGAcFBREVVVVen+7detW0RZk06ZNJGW2bNnSnT3PNskH+l7Gw8ODrl+/LtmK3LZtm6giT548+RY3hatXr4p2fRITE21+obC7XL58mZydnYVksNoeDaBA38vcf//9JHVeeOEFUSN46623brpebGU0ODjYIr77toiIy/fX9qb8LkL9/7Vr10q+IhUKBU2YMEFQqT08PKioqIiIiHJycgRnfZycnOjf//43OQoLFiwQktkZSymqpTbFh0DgxLboaOmHvHV1dcWePXvQv39/vfltbW146qmnoFar8eqrr4JI/+mNs2fPxvTp0x1mo8idd94plHWHvb3LOKGvX15ensN80VJTU8X6tTR37lzRKU+hAbNUMbAo5mFPLYDgcRwBAQEO80WbPHkyli5dKpi/e/duwbw1a9YItiBSxdPT0+q6aikDEDxQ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",
    "wN": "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",
    "wP": "iVBORw0KGgoAAAANSUhEUgAAAMAAAADACAYAAABS3GwHAAAN00lEQVR42u3dbXBU1RkH8P++5I1kYZOABJJBCiWYkJeBJHQwIEmKccCByQwhFiiKKVBGYkE+VDp1MuN0tBlEZYC244CWtIA6TjujVSwDKBmKEymgKAQICKUJrROz4UWCSTa7px82GW285+zdsPfu3uT/m9kv93zYvfd5nnPu3nvuPQARERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERFR2Nl4CEyTBOABANMBTAUwrm8bANwG8B8AFwCcAvCPvm1ElhYHYDmAAwC8AITOTw+A/QCWAojlYSSriQWwAcC1EJJe9mkB8CSAGB5WsoLZAJrCkPgDP58DmMXDS9H8f+rXAHoNSP7+jxfAL/nfjaKNA8AuAxN/4KcegJOHPTy9Ft0dO4DXAVTpqhSHA1OnTsWUKVOQkpICAPB4PLh48SIuXLgAv9+v93tfB/BTAH6GgCJpu55ee968eWLv3r3i+vXrQsbj8Yg9e/aIsrIyvSPBizz8FElLgyXpzJkzRWNjowjVsWPHREFBgZ4iqGQYKBLGAbghS0ybzSZqa2tFb2+vGCyv1ys2bdokbDabqgA6ANzDcJDZ9sqS0m63i927d4tw2bVrl7Db7aoi2M1wkJly+v58aibk9u3bRbi99NJLqgLwAbiPYSGz1MuScdmyZcIoS5YsURXBqwwLmWEkgE6tJExJSRFfffWVYQXw5ZdfCrfbLSuA2/h2ch3pZOchCFkFgBFaDRs3bsTo0aMN++KxY8di/fr1suZEAAsZHjLan7R64NjYWEN7/++OAk6nk6dBFDGXtZJv/vz5wizz5s2TFUAzw8NTICMlALhXq6G0tNS0H1FWViZrmoTAMwjEAjDERNkxy8nJMe1HKL7LAWACw8QCMMooWUN6erppPyIjI0PV7GaYWABGkZ5exMfHm3celpCgao5nmFgARrkubbh+3bQf4fF4VM0dDBMLwCjtsoa2tjbTfkSQ72pnmFgARhaA5gMoJ0+eNO1HnDhxQtbkA+BhmFgARukBcEar4ciRI6b9iIaGBlnTZwg8k0xkmG3QuAnlcDjE5cuXDb8JduXKFeFwOGQ3wl5ieDgCGE2zq/f5fHjllVcM//IdO3bA5/NJBweGh4w2AoEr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",
    "wQ": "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",
    "wR": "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",
}


def main():
    make_windows_sharp()
    root = tk.Tk()
    ArenaApp(root)
    dark_title_bar(root)
    if not HAVE_PIL:
        print("Tip: run  pip install pillow  for nicer chess pieces.")
    root.mainloop()


if __name__ == "__main__":
    main()