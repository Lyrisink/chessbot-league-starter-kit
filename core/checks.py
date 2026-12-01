"""
Static checks on a submission's source code (no code is run).

Reads every .py file with Python's own parser (ast) and reports:
  * imports that aren't allowed (banned modules, or packages the arena doesn't have)
  * banned calls such as os.system(...) or exec(...)
  * files that aren't Python source (binaries are not allowed)
"""

import ast
import sys
from pathlib import Path

from . import config

TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".npy", ".npz"}
STDLIB = set(sys.stdlib_module_names)


def local_modules(root):
    """Module names the submission provides itself (helper .py files and packages)."""
    names = {p.stem for p in root.rglob("*.py")}
    names |= {p.name for p in root.rglob("*") if p.is_dir()}
    return names


def scan(root):
    """Returns (errors, warnings): lists of strings."""
    root = Path(root)
    errors, warnings = [], []
    own = local_modules(root)

    for path in sorted(root.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root)
        if path.suffix not in TEXT_SUFFIXES:
            errors.append(f"{rel}: file type '{path.suffix or 'none'}' is not allowed "
                          f"(allowed: {', '.join(sorted(TEXT_SUFFIXES))})")
            continue
        if path.suffix != ".py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        except SyntaxError as e:
            errors.append(f"{rel}:{e.lineno}: syntax error: {e.msg}")
            continue

        aliases = {}   # local name -> module, e.g. {"o": "os"} for `import os as o`
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    _check_module(a.name, rel, node.lineno, own, errors)
                    aliases[(a.asname or a.name).split(".")[0]] = a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    _check_module(node.module, rel, node.lineno, own, errors)
                    top = node.module.split(".")[0]
                    for a in node.names:            # from chess import engine
                        if f"{node.module}.{a.name}" in config.BANNED_SUBMODULES:
                            errors.append(f"{rel}:{node.lineno}: '{node.module}.{a.name}' is not allowed "
                                          f"(no outside engines)")
                    for a in node.names:
                        if a.name in config.BANNED_CALLS.get(top, ()):
                            errors.append(f"{rel}:{node.lineno}: '{top}.{a.name}' is not allowed")
            elif isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Name) and f.id in config.BANNED_CALLS["builtins"]:
                    errors.append(f"{rel}:{node.lineno}: '{f.id}()' is not allowed")
                elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                    mod = aliases.get(f.value.id, f.value.id)
                    if f.attr in config.BANNED_CALLS.get(mod, ()):
                        errors.append(f"{rel}:{node.lineno}: '{mod}.{f.attr}()' is not allowed")
    return errors, warnings


def _check_module(name, rel, line, own, errors):
    top = name.split(".")[0]
    if top in own:
        return
    if any(name == b or name.startswith(b + ".") for b in config.BANNED_SUBMODULES) and top not in own:
        errors.append(f"{rel}:{line}: 'import {name}' is not allowed (no outside engines)")
        return
    if top in config.BANNED_MODULES:
        errors.append(f"{rel}:{line}: 'import {name}' is not allowed")
    elif top not in STDLIB and top not in config.ALLOWED_PACKAGES:
        errors.append(f"{rel}:{line}: 'import {name}': only the standard library, "
                      f"{', '.join(sorted(config.ALLOWED_PACKAGES))} are available in the arena")
