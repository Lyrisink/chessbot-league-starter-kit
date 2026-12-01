"""
Competition settings. These match the official arena exactly.
"""

# Seconds a bot may think per move, by round.
TIME_PER_MOVE = {"round1": 0.5, "round2": 1.0, "round3": 2.0}
DEFAULT_TIME_PER_MOVE = TIME_PER_MOVE["round1"]

# Extra allowance for process overhead before a move counts as a timeout.
TIME_TOLERANCE = 0.05

# Seconds allowed to import bot.py (including any set-up code at the top level).
IMPORT_TIMEOUT = 5.0

# A game that reaches this many plies (half-moves) is a draw.
MAX_PLIES = 300

# Submission limits.
MAX_SUBMISSION_BYTES = 2 * 1024 * 1024
MEMORY_LIMIT_MB = 256

# Third-party packages available in the arena. Everything else must be the standard library.
ALLOWED_PACKAGES = {"chess", "numpy"}

# Standard-library modules that are not allowed (no extra processes, threads, network or code loading).
BANNED_MODULES = {
    "subprocess", "multiprocessing", "threading", "_thread", "concurrent", "asyncio",
    "socket", "ssl", "http", "urllib", "ftplib", "smtplib", "telnetlib", "xmlrpc",
    "ctypes", "importlib", "pty", "signal", "webbrowser",
}

# Banned parts of allowed packages: chess.engine runs outside engines such as Stockfish.
BANNED_SUBMODULES = {"chess.engine"}

# Banned calls: os.system(...), exec(...), etc.
BANNED_CALLS = {
    "os": {"system", "popen", "fork", "forkpty", "kill", "killpg", "execv", "execve",
           "execl", "execle", "execlp", "execlpe", "execvp", "execvpe",
           "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve",
           "spawnvp", "spawnvpe", "posix_spawn", "posix_spawnp"},
    "builtins": {"exec", "eval", "compile", "__import__"},
}
