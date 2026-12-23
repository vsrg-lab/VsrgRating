"""Compare predicted item parameters with the IRT estimate: KL(IRT || prediction), items and MAE.

uv run scripts/compare_items.py +experiment=pretraining_full
uv run scripts/compare_items.py name=compare part=valid '+rows.a=[runs/x,runs/y]' \
	'+rows.b=[runs/z,runs/w]' 'comparisons=[[a,b]]'
"""

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from omegaconf import DictConfig
from scipy import stats

from vsrgrating.config import compose_config
from vsrgrating.data import mapset_folds
from vsrgrating.encoder.network import Posterior, load_posterior
from vsrgrating.irt.cnrm.divergence import censored_normal_kl
from vsrgrating.irt.cnrm.pspline import PSpline
from vsrgrating.tracking import run_output, write_metrics

COLUMNS: dict[str, tuple[int, ...]] = {
	"all": (4, 5, 6, 7, 8),
	"4K": (4,),
	"5K": (5,),
	"6K": (6,),
	"7K": (7,),
	"8K": (8,),
	"5K+6K": (5, 6),
}
AXES = ("alpha_1", "alpha_2", "alpha_3")
TARGETS = ("d", "beta", "log_sigma", "alpha_norm", *AXES)
DIFFICULTY_Y = 0.95
THICK = 100
COLLAPSED_SIGMA = 0.002
CONFIDENCE = 0.95
BLOCKS = 30
MAPSET_SALT = "vsrgrating-jackknife-2026-11-25"
PERSON_SALT = "vsrgrating-supplementary-persons-2026-12-12"

type Metrics = dict[str, float]


@dataclass(frozen=True)
class Cells:
	"""The part's responses; `row` indexes the part's items in `item_idx` order."""

	person: np.ndarray
	row: np.ndarray
	x: np.ndarray
	keys: np.ndarray
	mapset: np.ndarray


@dataclass(frozen=True)
class Params:
	"""One set of item parameters, in the part's item order."""

	alpha: np.ndarray
	beta: np.ndarray
	sigma: np.ndarray


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("compare_items", overrides)
	part = str(cfg.part)
	start = time.perf_counter()

	posterior = load_posterior(Path(cfg.posterior_run))
	transform = PSpline.from_run(Path(cfg.posterior_run))
	items = part_items(posterior, part)
	cells = part_cells(posterior, items)
	subsets = item_subsets(cfg.item_subsets, items)
	masks = column_masks(subsets, cells)
	thick = items["thick"].to_numpy()
	item_sets = {"thick": thick, **{name: thick & keep for name, keep in subsets.items()}}

	if empty := [name for name, dirs in cfg.rows.items() if not dirs]:
		raise ValueError(f"rows {empty} list no run")

	reference = read_params(Path(cfg.reference) / f"items_{part}.parquet", items)
	rows = {
		name: [read_params(Path(d) / f"items_{part}.parquet", items) for d in dirs]
		for name, dirs in cfg.rows.items()
	}
	scores = {
		name: [response_scores(p, reference, posterior, cells, transform) for p in seeds]
		for name, seeds in rows.items()
	}
	targets = {name: [item_targets(p, transform) for p in seeds] for name, seeds in rows.items()}
	truth = item_targets(reference, transform)

	with run_output(cfg, overrides, part) as out:
		response_table(scores, masks).write_parquet(out / "responses.parquet")
		everything = {"all": np.ones(items.height, dtype=bool)}
		item_table(targets, truth, item_sets | everything).write_parquet(out / "items.parquet")
		item_kl_table(scores, cells, items).write_parquet(out / "item_kl.parquet")
		noise_ceiling(cfg.split_halves, items).write_parquet(out / "noise_ceiling.parquet")
		if cfg.comparisons:
			differences(cfg, scores, targets, truth, cells, items, masks, item_sets).write_parquet(
				out / "differences.parquet"
			)

		tags = {"part": part, "dataset_hash": posterior.tags["dataset_hash"]}
		metrics = {
			"items": float(items.height),
			"thick_items": float(items["thick"].sum()),
			"cells": float(cells.x.size),
			"runtime_s": time.perf_counter() - start,
		}
		write_metrics(out, tags, metrics, {})


# --- inputs ----------------------------------------------------------------------------------


def part_items(posterior: Posterior, part: str) -> pl.DataFrame:
	"""The part's items in `item_idx` order; dev leaves out the posterior's dropped key modes."""
	cells = posterior.cells.filter(pl.col("part") == part)
	if part == "dev":
		cells = cells.filter(~pl.col("keys").is_in(list(posterior.drop_keys)))

	return (
		cells.group_by("item_idx", "keys", "beatmapset_id")
		.agg(pl.len().alias("n_cells"))
		.sort("item_idx")
		.with_columns((pl.col("n_cells") >= THICK).alias("thick"))
	)


def part_cells(posterior: Posterior, items: pl.DataFrame) -> Cells:
	held = posterior.cells.filter(pl.col("item_idx").is_in(items["item_idx"].implode()))
	if held["in_t"].any():
		raise ValueError("some evaluated items have responses the person posterior was fitted on")

	return Cells(
		person=held["person_idx"].to_numpy(),
		row=np.searchsorted(items["item_idx"].to_numpy(), held["item_idx"].to_numpy()),
		x=held["x"].to_numpy(),
		keys=held["keys"].to_numpy(),
		mapset=held["beatmapset_id"].to_numpy(),
	)


def item_subsets(paths: Mapping[str, str], items: pl.DataFrame) -> dict[str, np.ndarray]:
	"""Which items each parquet's `item_idx` column lists."""
	subsets = {}
	for name, path in paths.items():
		if name in {*COLUMNS, "thick"}:
			raise ValueError(f"item subset {name} repeats a built-in name")
		listed = pl.read_parquet(path)["item_idx"].implode()
		subsets[name] = items["item_idx"].is_in(listed).to_numpy()
		if not subsets[name].any():
			raise ValueError(f"item subset {name} ({path}) matches no items")

	return subsets


def column_masks(subsets: Mapping[str, np.ndarray], cells: Cells) -> dict[str, np.ndarray]:
	"""The responses of each key-mode column the part has, then of each item subset."""
	masks = {column: np.isin(cells.keys, keys) for column, keys in COLUMNS.items()}
	masks = {column: mask for column, mask in masks.items() if mask.any()}
	return masks | {name: keep[cells.row] for name, keep in subsets.items()}


def read_params(path: Path, items: pl.DataFrame) -> Params:
	"""One item-parameter file, checked to cover exactly `items`."""
	table = pl.read_parquet(path).sort("item_idx")
	if table["item_idx"].to_list() != items["item_idx"].to_list():
		raise ValueError(f"{path} does not cover exactly the part's items")

	params = _params(table)
	if not all(np.isfinite(v).all() for v in (params.alpha, params.beta, params.sigma)):
		raise ValueError(f"{path} has non-finite item parameters")
	if (params.sigma <= 0.0).any():
		raise ValueError(f"{path} has a sigma that is not positive")

	return params


def _params(table: pl.DataFrame) -> Params:
	return Params(
		table.select(AXES).to_numpy(), table["beta"].to_numpy(), table["sigma"].to_numpy()
	)


# --- responses -------------------------------------------------------------------------------


def response_scores(
	params: Params, reference: Params, posterior: Posterior, cells: Cells, transform: PSpline
) -> dict[str, np.ndarray]:
	"""Per response: KL from the reference and the absolute error of the median, in points."""
	mean, sigma = _at_mean(params, posterior, cells)
	kl = censored_normal_kl(*_at_mean(reference, posterior, cells), mean, sigma)
	median = transform.g_inv(np.clip(mean, 0.0, 1.0))
	return {"kl": kl, "mae": 100.0 * np.abs(median - cells.x)}


def _at_mean(params: Params, posterior: Posterior, cells: Cells) -> tuple[np.ndarray, np.ndarray]:
	"""Each response's mean and SD with the ability at its posterior mean, not integrated."""
	theta = posterior.mu[cells.person]
	mean = np.einsum("nd,nd->n", params.alpha[cells.row], theta) + params.beta[cells.row]
	return mean, params.sigma[cells.row]


def response_table(
	scores: Mapping[str, list[dict[str, np.ndarray]]], masks: Mapping[str, np.ndarray]
) -> pl.DataFrame:
	return pl.DataFrame(
		[
			{"row": name, "seed": s, "column": column, "metric": metric, "value": value}
			for name, seeds in scores.items()
			for s, score in enumerate(seeds)
			for column, mask in masks.items()
			for metric, value in _means(score, mask).items()
		]
	)


def _means(score: Mapping[str, np.ndarray], keep: np.ndarray) -> Metrics:
	return {metric: float(values[keep].mean()) for metric, values in score.items()}


def item_kl_table(
	scores: Mapping[str, list[dict[str, np.ndarray]]], cells: Cells, items: pl.DataFrame
) -> pl.DataFrame:
	"""Each item's mean KL over its responses, per row and seed."""
	base = items.select("item_idx", "keys", "n_cells")
	return pl.concat(
		[
			base.with_columns(
				pl.lit(name).alias("row"),
				pl.lit(s).alias("seed"),
				(
					pl.Series(np.bincount(cells.row, score["kl"], items.height)) / pl.col("n_cells")
				).alias("kl"),
			)
			for name, seeds in scores.items()
			for s, score in enumerate(seeds)
		]
	)


# --- items -----------------------------------------------------------------------------------


def item_targets(params: Params, transform: PSpline) -> dict[str, np.ndarray]:
	norm = np.linalg.norm(params.alpha, axis=1)
	return {
		"d": (transform.g(np.array(DIFFICULTY_Y)) - params.beta) / norm,
		"beta": params.beta,
		"log_sigma": np.log(params.sigma),
		"alpha_norm": norm,
		**{axis: params.alpha[:, k] for k, axis in enumerate(AXES)},
	}


def item_table(
	targets: Mapping[str, list[dict[str, np.ndarray]]],
	truth: Mapping[str, np.ndarray],
	sets: Mapping[str, np.ndarray],
) -> pl.DataFrame:
	"""Agreement of every target with the reference and the median angle of alpha."""
	records = []

	for name, seeds in targets.items():
		for s, target in enumerate(seeds):
			for set_name, keep in sets.items():
				values = {
					(t, metric): value
					for t in TARGETS
					for metric, value in agreement(target[t][keep], truth[t][keep]).items()
				}
				values["alpha_angle", "median"] = float(np.median(alpha_angle(target, truth)[keep]))
				records += [
					{
						"row": name,
						"seed": s,
						"items": set_name,
						"target": t,
						"metric": metric,
						"value": value,
					}
					for (t, metric), value in values.items()
				]

	return pl.DataFrame(records)


def agreement(a: np.ndarray, b: np.ndarray) -> Metrics:
	return {
		"rmse": float(np.sqrt(((a - b) ** 2).mean())),
		"pearson": float(stats.pearsonr(a, b).statistic),
		"spearman": float(stats.spearmanr(a, b).statistic),
	}


def alpha_angle(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> np.ndarray:
	"""Degrees between two alphas; only fits on the same fixed abilities share their axes."""
	dot = np.sum([a[axis] * b[axis] for axis in AXES], axis=0)
	return np.degrees(np.arccos(np.clip(dot / (a["alpha_norm"] * b["alpha_norm"]), -1.0, 1.0)))


def noise_ceiling(halves: Sequence[Sequence[str]], items: pl.DataFrame) -> pl.DataFrame:
	"""Agreement of d between fits on two halves of the persons, on the thick items."""
	thick = items.filter(pl.col("thick")).select("item_idx")
	records = []

	for pair in halves:
		a, b = (_fit_difficulty(Path(run), thick) for run in pair)
		ok = np.isfinite(a) & np.isfinite(b)
		name = Path(pair[0]).name.removesuffix("-a")
		records.append({"pair": name, "items": int(ok.sum()), **agreement(a[ok], b[ok])})

	return pl.DataFrame(records)


def _fit_difficulty(run: Path, items: pl.DataFrame) -> np.ndarray:
	"""d of `items` in an IRT fit, NaN where its sigma collapsed."""
	table = items.join(
		pl.read_parquet(run / "items.parquet"), on="item_idx", how="left", maintain_order="left"
	)
	if table["beta"].null_count():
		raise ValueError(f"{run} lacks {table['beta'].null_count()} of the items")

	params = _params(table)
	d = item_targets(params, PSpline.from_run(run))["d"]
	return np.where(params.sigma < COLLAPSED_SIGMA, np.nan, d)


# --- differences -----------------------------------------------------------------------------


def differences(
	cfg: DictConfig,
	scores: Mapping[str, list[dict[str, np.ndarray]]],
	targets: Mapping[str, list[dict[str, np.ndarray]]],
	truth: Mapping[str, np.ndarray],
	cells: Cells,
	items: pl.DataFrame,
	masks: Mapping[str, np.ndarray],
	item_sets: Mapping[str, np.ndarray],
) -> pl.DataFrame:
	"""b - a per configured pair, with the SE of block jackknives plus the seed variance."""
	paired = bool(cfg.paired_seeds)
	by_mapset = _mapset_blocks(cells.mapset, cells.keys)
	by_person = person_blocks(cells.person)
	by_item = _mapset_blocks(items["beatmapset_id"].to_numpy(), items["keys"].to_numpy())
	records = []

	for a, b in cfg.comparisons:
		for column, mask in masks.items():

			def response(name: str, keep: np.ndarray) -> list[Metrics]:
				return [_means(score, keep) for score in scores[name]]

			found = difference(response, (a, b), mask, [by_mapset, by_person], paired)
			records += [
				{"kind": "response", "items": None, "column": column, **row} for row in found
			]

		for target in TARGETS:

			def item(name: str, keep: np.ndarray, target: str = target) -> list[Metrics]:
				return [agreement(t[target][keep], truth[target][keep]) for t in targets[name]]

			for name, keep in item_sets.items():
				found = difference(item, (a, b), keep, [by_item], paired)
				records += [
					{"kind": "item", "items": name, "column": target, **row} for row in found
				]

	return pl.DataFrame(records)


def difference(
	measure: Callable[[str, np.ndarray], list[Metrics]],
	pair: tuple[str, str],
	mask: np.ndarray,
	blocks: Sequence[np.ndarray],
	paired: bool,
) -> list[dict[str, float | str]]:
	"""Every metric's seed-mean difference over `mask` with its Welch-Satterthwaite interval."""
	a, b = pair
	full = {name: measure(name, mask) for name in pair}
	if paired and 1 != len(full[a]) != len(full[b]) != 1:
		raise ValueError(f"{a} and {b} have different numbers of seeds, so they cannot be paired")

	left_out = [
		[
			{name: measure(name, mask & (block != g)) for name in pair}
			for g in np.unique(block[mask])
		]
		for block in blocks
	]
	records = []

	for metric in full[a][0]:
		va, vb = (np.array([seed[metric] for seed in full[name]]) for name in pair)
		terms = [
			jackknife_term(
				np.array([_mean(r[b], metric) - _mean(r[a], metric) for r in replicates])
			)
			for replicates in left_out
		]
		terms += [_seed_term(vb - va)] if paired else [_seed_term(va), _seed_term(vb)]

		diff, var = float(vb.mean() - va.mean()), sum(v for v, _ in terms)
		welch = sum(v**2 / df for v, df in terms if df > 0)
		df = var**2 / welch if welch > 0 else float("inf")
		half = float(stats.t.ppf(0.5 + CONFIDENCE / 2, df) * np.sqrt(var))
		records.append(
			{
				"comparison": f"{b} - {a}",
				"metric": metric,
				"diff": diff,
				"low": diff - half,
				"high": diff + half,
				"se": float(np.sqrt(var)),
				"df": float(df),
			}
		)

	return records


def jackknife_term(replicates: np.ndarray) -> tuple[float, int]:
	"""The leave-one-block-out variance and its degrees of freedom."""
	g = replicates.size
	return float((g - 1) / g * ((replicates - replicates.mean()) ** 2).sum()), g - 1


def _seed_term(values: np.ndarray) -> tuple[float, int]:
	n = values.size
	return (float(values.var(ddof=1)) / n if n > 1 else 0.0), n - 1


def _mean(seeds: Sequence[Metrics], metric: str) -> float:
	return float(np.mean([seed[metric] for seed in seeds]))


def _mapset_blocks(mapset: np.ndarray, keys: np.ndarray) -> np.ndarray:
	return mapset_folds(mapset, keys, min(BLOCKS, np.unique(mapset).size), MAPSET_SALT)


def person_blocks(person: np.ndarray) -> np.ndarray:
	"""Each response's person block, by a salted hash of the person."""
	ids, index = np.unique(person, return_inverse=True)
	digests = (hashlib.blake2b(f"{PERSON_SALT}:{p}".encode(), digest_size=8) for p in ids.tolist())
	return np.array([int.from_bytes(d.digest()) % BLOCKS for d in digests])[index]


if __name__ == "__main__":
	typer.run(main)
