"""Measure a pretraining corpus on the patch grid: spans, event rates and the load scaler.

uv run scripts/build_patch_stats.py
"""

import hashlib
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import torch
import typer
from urc_converter import parse

from vsrgrating.config import compose_config
from vsrgrating.encoder.inputs import (
	PATCH_CELLS,
	PATCH_MS,
	EventKind,
	layouts,
	patch_chart,
	speed_points,
	tokenize,
)
from vsrgrating.encoder.pretrain import (
	ChartLoad,
	LayoutLoad,
	LoadScaler,
	chart_load,
	event_cells,
	layout_load,
	patch_ends,
)


@dataclass(frozen=True)
class ChartFacts:
	"""One chart on the grid; the loads are None outside the train part."""

	span_ms: int
	lanes: int
	cells: int
	events: np.ndarray
	collisions: int
	stops_or_reverses: bool
	loads: tuple[list[LayoutLoad], ChartLoad] | None


@dataclass
class Totals:
	"""What the pass over the corpus adds up besides the loads."""

	spans: list[int] = field(default_factory=list)
	cells: dict[str, int] = field(default_factory=dict)
	events: dict[str, np.ndarray] = field(default_factory=dict)
	collisions: int = 0
	charts_with_collisions: int = 0
	stops_or_reverses: int = 0


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	cfg = compose_config("build_patch_stats", overrides or [])
	corpus = Path(cfg.corpus)
	target = Path(cfg.out_root) / cfg.name / corpus.name
	if target.exists():
		raise FileExistsError(target)

	start = time.monotonic()
	charts = pl.read_parquet(corpus / "charts.parquet")
	jobs = [
		(str(Path(cfg.charts_root) / path), shift_of(cfg.salt, chart_id), part == "train")
		for chart_id, path, part in charts.select("chart_id", "urc_path", "part").iter_rows()
	]
	totals = Totals()
	load_scaler = LoadScaler.fit(train_loads(jobs, cfg.workers, totals))

	staging = target.with_name(f".staging-{target.name}-{os.getpid()}")
	staging.mkdir(parents=True)
	spans = charts.select("chart_id", span_ms=pl.Series(totals.spans, dtype=pl.Int64))
	spans.write_parquet(staging / "spans.parquet")
	torch.save(load_scaler.to_dict(), staging / "load_scaler.pt")

	manifest = {
		"corpus": corpus.name,
		"salt": cfg.salt,
		"event_kinds": [kind.name for kind in EventKind],
		"event_rates": {
			key: (totals.events[key] / totals.cells[key]).tolist() for key in sorted(totals.cells)
		},
		"same_kind_collisions": totals.collisions,
		"charts_with_collisions": totals.charts_with_collisions,
		"charts_with_speed_at_most_0": totals.stops_or_reverses,
		"seconds": round(time.monotonic() - start, 1),
		"built_at": datetime.now(UTC).isoformat(timespec="seconds"),
	}
	(staging / "manifest.json").write_text(json.dumps(manifest, indent=2))
	staging.rename(target)
	print(target)


def shift_of(salt: str, chart_id: str) -> int:
	"""How many ms before the chart's first event its grid starts."""
	digest = hashlib.blake2b(f"{salt}:{chart_id}".encode(), digest_size=8).digest()
	return int.from_bytes(digest, "big") % PATCH_MS


def train_loads(
	jobs: list[tuple[str, int, bool]], workers: int, totals: Totals
) -> Iterator[tuple[list[LayoutLoad], ChartLoad]]:
	"""Every train chart's loads at its patch ends, adding every chart to `totals` on the way."""
	start = time.monotonic()

	with Pool(workers) as pool:
		for i, facts in enumerate(pool.imap(_facts, jobs, chunksize=8), 1):
			totals.spans.append(facts.span_ms)
			totals.collisions += facts.collisions
			totals.charts_with_collisions += facts.collisions > 0
			totals.stops_or_reverses += facts.stops_or_reverses

			if facts.loads is not None:
				for key in (str(facts.lanes), "all"):
					totals.cells[key] = totals.cells.get(key, 0) + facts.cells
					totals.events[key] = totals.events.get(key, 0) + facts.events

				yield facts.loads

			if i % 1000 == 0 or i == len(jobs):
				elapsed = time.monotonic() - start
				left = elapsed / i * (len(jobs) - i)
				print(f"charts {i}/{len(jobs)}, {elapsed:.0f} s, {left:.0f} s left", flush=True)


def _facts(job: tuple[str, int, bool]) -> ChartFacts:
	path, shift, train = job
	chart = parse(Path(path).read_text(encoding="utf-8"))
	tokens = tokenize(chart)
	patched = patch_chart(chart, tokens)
	events = event_cells(patched, shift).sum(axis=(0, 1, 3), dtype=np.int64)
	loads = None

	if train:
		ends = patch_ends(patched, shift)
		loads = (
			[layout_load(tokens, m, at=ends) for m in layouts(tokens.lanes)],
			chart_load(chart, tokens, at=ends),
		)

	return ChartFacts(
		span_ms=patched.last - patched.first,
		lanes=tokens.lanes,
		cells=patched.n_patches(shift) * tokens.lanes * PATCH_CELLS,
		events=events,
		collisions=len(patched.events) - int(events.sum()),
		stops_or_reverses=bool((speed_points(chart)[1] <= 0).any()),
		loads=loads,
	)


if __name__ == "__main__":
	typer.run(main)
