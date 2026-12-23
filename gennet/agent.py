"""Stateful inference for one player. No engine, training data or server required."""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import jax
import jax.numpy as j
import numpy as np
from . import network
from .features import blank, observe


class Observation(NamedTuple):
    armies: np.ndarray
    owned_cells: np.ndarray
    opponent_cells: np.ndarray
    neutral_cells: np.ndarray
    fog_cells: np.ndarray
    structures_in_fog: np.ndarray
    generals: np.ndarray
    castles: np.ndarray
    mountains: np.ndarray
    owned_army_count: int
    owned_land_count: int
    opponent_army_count: int
    opponent_land_count: int
    timestep: int


def parse(view):
    h, w, side = view["height"], view["width"], view["player"]
    if not (1 <= h <= 24 and 1 <= w <= 24 and side in (0, 1)):
        raise ValueError("Expected 1v1 board up to 24x24 and seat 0 or 1")
    if len(view["tiles"]) != h * w:
        raise ValueError("Wrong tile count")
    army = np.zeros((24, 24), np.int32)
    own, enemy, neutral, fog, obstacle, general, city, mountain = np.zeros((8, 24, 24), bool)
    for index, tile in enumerate(view["tiles"]):
        pos = divmod(index, w)
        kind = tile["type"]
        if not tile["visible"]:
            obstacle[pos] = kind == "obstacle"
            fog[pos] = not obstacle[pos]
            continue
        player = tile.get("owner")
        army[pos] = tile.get("army") or 0
        mountain[pos] = kind == "mountain"
        city[pos] = kind == "city"
        general[pos] = kind == "general"
        own[pos] = player == side
        enemy[pos] = player == 1 - side
        neutral[pos] = player in (-1, None) and not mountain[pos]
    scores = {s["player"]: s for s in view["scores"]}
    me, other = scores[side], scores[1 - side]
    return Observation(
        army,
        own,
        enemy,
        neutral,
        fog,
        obstacle,
        general,
        city,
        mountain,
        me["army"],
        me["land"],
        other["army"],
        other["land"],
        view["tick"],
    )


@lru_cache(maxsize=4)
def _load_weights(resolved_path: str | None):
    return jax.tree.map(j.asarray, network.load(resolved_path))


forward = jax.jit(network.forward)


def decode(index, width):
    if index == 4608:
        return {"kind": "wait"}
    plane, cell = divmod(index, 576)
    row, col = divmod(cell, 24)
    source = row * width + col
    delta = (-width, width, -1, 1)[plane % 4]
    return {"kind": "move", "from": source, "to": source + delta, "half": plane >= 4}


class Agent:
    def __init__(self, seed=42, greedy=False, weights_path=None):
        self.seed = seed
        self.greedy = greedy
        self._weights_key = str(Path(weights_path).expanduser().resolve()) if weights_path else None
        self.reset()

    def weights(self):
        return _load_weights(self._weights_key)

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.memory = blank()
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.board = None

    def warmup(self):
        """Trigger JAX JIT compilation once before entering a live match."""
        tiles = [{"visible": False, "type": "fog"} for _ in range(19 * 19)]
        for idx in (160, 161, 162, 179, 181, 198, 199, 200):
            tiles[idx] = {"visible": True, "type": "land", "owner": -1, "army": 0}
        tiles[180] = {"visible": True, "type": "general", "owner": 0, "army": 1}
        dummy_view = {
            "width": 19,
            "height": 19,
            "player": 0,
            "tick": 0,
            "tiles": tiles,
            "scores": [{"player": 0, "land": 1, "army": 1}, {"player": 1, "land": 1, "army": 1}],
        }
        self.reset()
        result = self.decide(dummy_view)
        self.reset()
        return result

    def decide(self, view):
        board = view["height"], view["width"], view["player"]
        if view["tick"] != self.tick or self.board not in (None, board):
            raise ValueError(f"Expected tick {self.tick} on the same board and seat. Reset for a new game.")
        inputs, memory = observe(parse(view), self.memory, *board)
        logits, _ = forward(self.weights(), *(x[None] for x in inputs))
        z = np.asarray(logits)[0].astype(np.float64)
        if not np.isfinite(z).all():
            raise FloatingPointError("Invalid policy logits")
        if self.greedy:
            index = int(z.argmax())
        else:
            probs = np.exp(z - z.max())
            index = int(self.rng.choice(z.size, p=probs / probs.sum()))
        if not bool(inputs[-1][index]):
            raise RuntimeError("Illegal move")
        self.memory, self.board = memory, board
        self.tick += 1
        return decode(index, board[1])
