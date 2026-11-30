"""
Rule variants: where a rule change plugs in.

The referee and every bot process build their board with `find(name)`, so
a variant defined here changes the rules everywhere at once, while bots
keep using the same python-chess API (board.legal_moves, push, pop,
is_game_over, outcome).

A variant is one of:
  * "standard": normal Chess960 rules
  * a python-chess variant: threecheck, kingofthehill, atomic, antichess, crazyhouse
    (horde and racingkings have fixed starting setups, so they cannot be
    played from Chess960 positions)
  * a CUSTOM variant registered below: a chess.Board subclass that overrides
    the python-chess hooks it needs:
        generate_pseudo_legal_moves / generate_castling_moves / is_pseudo_legal
                                              -> which moves exist
        is_variant_end / is_variant_win / is_variant_loss / is_variant_draw
                                              -> new ways to win, lose or draw
                                                 (win/loss are from the point of
                                                  view of the side to move)
        is_insufficient_material / is_fifty_moves / is_repetition
                                              -> draw rules (the referee calls these)

Adding the finals rule change
-----------------------------
1. Write the Board subclass below and decorate it with @register("name").
   Never call is_stalemate()/is_checkmate()/outcome()/is_game_over() inside
   is_variant_*(): python-chess calls is_variant_end() from those, so it
   would recurse forever. Use self.is_check() and any(self.generate_legal_moves()).
2. Run the arena tests:  python -m unittest discover tests
3. Copy this file to the starter kit's core/ (core/ must stay byte-for-byte
   identical in both) and send it to the finalists with the rule description.
4. python run_round.py round3 --variant name

This file must only import chess (it is loaded inside the bot sandbox).
"""

import chess
import chess.variant

STANDARD = {"", "standard", "chess", "chess960"}
UNPLAYABLE = {"horde", "racingkings"}      # fixed starting setups: not Chess960-compatible

CUSTOM = {}                                 # name -> chess.Board subclass


def register(name):
    """Class decorator: make a custom variant available as `name`."""
    def deco(cls):
        if not (isinstance(cls, type) and issubclass(cls, chess.Board)):
            raise TypeError(f"variant {name!r} must be a chess.Board subclass")
        # Its own names, so it is never mistaken for standard chess (e.g. in PGN headers).
        if "aliases" not in cls.__dict__:
            cls.aliases = [name]
        if name not in cls.aliases:
            cls.aliases = list(cls.aliases) + [name]
        for attr in ("uci_variant", "xboard_variant"):
            if attr not in cls.__dict__:
                setattr(cls, attr, name)
        CUSTOM[name.lower()] = cls
        # python-chess looks variants up by name when it writes/reads PGN.
        if cls not in chess.variant.VARIANTS:
            chess.variant.VARIANTS.append(cls)
        return cls
    return deco


def find(name="standard"):
    """The board class for a variant name (case-insensitive)."""
    key = (name or "standard").strip().lower()
    if key in STANDARD:
        return chess.Board
    if key in CUSTOM:
        return CUSTOM[key]
    if key in UNPLAYABLE:
        raise ValueError(f"variant {name!r} has a fixed starting setup and cannot be played from Chess960 positions")
    try:
        return chess.variant.find_variant(key)
    except ValueError:
        raise ValueError(f"unknown variant {name!r}. Known: {', '.join(available())}") from None


def available():
    """Every variant name that can be played from Chess960 positions."""
    custom = set(CUSTOM.values())
    builtin = sorted(v.uci_variant for v in chess.variant.VARIANTS
                     if v not in custom and v.uci_variant != "chess" and v.uci_variant not in UNPLAYABLE)
    return ["standard"] + builtin + sorted(CUSTOM)


# ---------------------------------------------------------------------------
# Custom variants
# ---------------------------------------------------------------------------
# An EXAMPLE of a custom rule (it also keeps the plug-in path tested). It is
# not the finals rule. Use it as a template, and delete it if you prefer
# finalists not to see examples.

@register("example-nocastling")
class NoCastlingBoard(chess.Board):
    """Chess960 without castling."""

    def generate_castling_moves(self, from_mask=chess.BB_ALL, to_mask=chess.BB_ALL):
        return iter(())
