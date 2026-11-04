"""Disjoint seed ranges for train/validation/held-out-test scenario generation --
mirrors the discipline already audited in the original rlm_monitor project (main
sample seed 42 / holdout seed 4242 / fresh holdout seed 90210): never score on a seed
used for anything else. Pass `.seeds()` to attack_scenarios.generate_attack_scenario or
scenarios.generate_scenario.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SeedSplit:
    name: str
    start: int
    count: int

    def seeds(self) -> range:
        return range(self.start, self.start + self.count)


TRAIN = SeedSplit("train", start=0, count=200)
VALIDATION = SeedSplit("validation", start=10_000, count=50)
HELD_OUT_TEST = SeedSplit("held_out_test", start=100_000, count=50)

ALL_SPLITS: Tuple[SeedSplit, ...] = (TRAIN, VALIDATION, HELD_OUT_TEST)


def assert_disjoint() -> None:
    seed_sets = [set(s.seeds()) for s in ALL_SPLITS]
    for i in range(len(seed_sets)):
        for j in range(i + 1, len(seed_sets)):
            overlap = seed_sets[i] & seed_sets[j]
            if overlap:
                raise AssertionError(f"{ALL_SPLITS[i].name} and {ALL_SPLITS[j].name} seed ranges overlap: {sorted(overlap)[:5]}...")
