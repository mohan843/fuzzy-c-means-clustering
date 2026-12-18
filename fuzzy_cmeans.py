"""Fuzzy c-means clustering with soft membership probabilities."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Sequence


def distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right): raise ValueError("vectors must have equal dimensions")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def initialize_memberships(points: Sequence[Sequence[float]], clusters: int) -> list[list[float]]:
    if not points or clusters < 1 or clusters > len(points): raise ValueError("invalid points or cluster count")
    return [[1.0 if index % clusters == cluster else 0.0 for cluster in range(clusters)] for index in range(len(points))]


class FuzzyCMeans:
    def __init__(self, clusters: int = 2, fuzziness: float = 2.0, max_iterations: int = 100, tolerance: float = 1e-5) -> None:
        if clusters < 1 or fuzziness <= 1 or max_iterations < 1 or tolerance <= 0: raise ValueError("invalid fuzzy c-means parameters")
        self.clusters, self.fuzziness, self.max_iterations, self.tolerance = clusters, fuzziness, max_iterations, tolerance

    def fit(self, points: Sequence[Sequence[float]]) -> "FuzzyCMeans":
        if len(points) < self.clusters or not points or any(len(point) != len(points[0]) or not point for point in points): raise ValueError("points must be non-empty, equal-dimensional, and enough for clusters")
        self.points_ = [list(map(float, point)) for point in points]; dimensions = len(points[0]); memberships = initialize_memberships(points, self.clusters)
        # Deterministic soft initialization avoids random seeds in this educational implementation.
        for index, row in enumerate(memberships):
            row[:] = [0.8 if cluster == index % self.clusters else 0.2 / (self.clusters - 1) if self.clusters > 1 else 1.0 for cluster in range(self.clusters)]
        self.memberships_ = memberships
        for _ in range(self.max_iterations):
            old = [row[:] for row in self.memberships_]
            self.centers_ = []
            for cluster in range(self.clusters):
                weights = [row[cluster] ** self.fuzziness for row in self.memberships_]; denominator = sum(weights)
                self.centers_.append([sum(weight * point[d] for weight, point in zip(weights, self.points_)) / denominator for d in range(dimensions)])
            for index, point in enumerate(self.points_):
                distances = [max(distance(point, center), 1e-12) for center in self.centers_]
                if min(distances) <= 1e-12: self.memberships_[index] = [1.0 if value == min(distances) else 0.0 for value in distances]
                else: self.memberships_[index] = [1.0 / sum((distances[cluster] / other) ** (2 / (self.fuzziness - 1)) for other in distances) for cluster in range(self.clusters)]
            change = max(abs(a - b) for old_row, new_row in zip(old, self.memberships_) for a, b in zip(old_row, new_row))
            if change < self.tolerance: break
        self.labels_ = [max(row) and row.index(max(row)) for row in self.memberships_]
        return self

    def predict_membership(self, points: Sequence[Sequence[float]]) -> list[list[float]]:
        if not hasattr(self, "centers_"): raise ValueError("fit must be called before prediction")
        results = []
        for point in points:
            distances = [max(distance(point, center), 1e-12) for center in self.centers_]
            results.append([1.0 / sum((distances[cluster] / other) ** (2 / (self.fuzziness - 1)) for other in distances) for cluster in range(self.clusters)])
        return results


def load_csv(path: str | Path) -> tuple[list[str], list[list[float]]]:
    with Path(path).open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    if not rows or not {"id", "x", "y"}.issubset(rows[0]): raise ValueError("CSV must contain id, x, and y columns")
    return [row["id"] for row in rows], [[float(row["x"]), float(row["y"])] for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("input", type=Path); parser.add_argument("--clusters", type=int, default=3); parser.add_argument("--fuzziness", type=float, default=2.0)
    args = parser.parse_args(); identifiers, points = load_csv(args.input); model = FuzzyCMeans(args.clusters, args.fuzziness).fit(points)
    print(f"Points: {len(points)} | clusters: {args.clusters} | fuzziness: {args.fuzziness}")
    for identifier, label, membership in zip(identifiers, model.labels_, model.memberships_): print(f"  {identifier}: label={label}, membership={[round(value, 3) for value in membership]}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
