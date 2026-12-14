"""Read local examples and build the supervised training mixture."""

import json
import random
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


def read_jsonl(manifest: Path, convert: Callable[[dict, Path], T]) -> Iterator[T]:
    """Convert each row with its original directory, before mixing data sources."""
    manifest = Path(manifest).resolve()
    with manifest.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("expected a JSON object")
                yield convert(row, manifest.parent)
            except (KeyError, ValueError, TypeError, OSError) as exc:
                raise ValueError(f"{manifest.name}, line {number}: {exc}") from exc


def mix_records(
    robot: Sequence[T],
    replay: Sequence[T] = (),
    *,
    replay_fraction: float = 0.0,
    seed: int = 1,
) -> list[T]:
    """Keep all robot records. Set replay_fraction to 0.30 for the paper recipe.

    The fraction is measured in records after mixing. A small replay pool is
    repeated in full passes plus a sample drawn without replacement.
    """
    if len(robot) == 0:
        raise ValueError("at least one robot record is required")
    if not 0 <= replay_fraction < 1:
        raise ValueError("replay_fraction must be in [0, 1)")
    if replay_fraction == 0:
        return list(robot)
    if len(replay) == 0:
        raise ValueError("a positive replay_fraction requires replay records")

    rng = random.Random(seed)
    n = round(replay_fraction / (1 - replay_fraction) * len(robot))
    # Sampling the entire pool once also permutes it in the reference recipe.
    if n <= len(replay):
        selected = rng.sample(replay, n)
    else:
        copies, remainder = divmod(n, len(replay))
        selected = list(replay) * copies + rng.sample(replay, remainder)
    records = list(robot) + selected
    rng.shuffle(records)
    return records
