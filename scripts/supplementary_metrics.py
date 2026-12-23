"""Compare predicted item parameters with the IRT estimate, for rows of `evaluate_gain.py` runs
(one run per seed) on one part: KL(IRT || prediction) of the response distributions, item-parameter
errors, per-response point errors and CRPS, the uncertainty of configuration differences, example
items and chart lengths.

The KL sets each person's ability to the posterior mean m_p and leaves out its uncertainty C_p,
which the held-out log predictive density of `evaluate_gain.py` integrates over. It averages over
the persons who played the item. Point errors and CRPS put N(m_p, C_p) through the CNRM, so
Y* ~ N(alpha . m_p + beta, sigma^2 + alpha' C_p alpha) and the response is G^{-1}(Y*) censored
to [0, 1].

uv run --env-file .env scripts/supplementary_metrics.py +experiment=supplementary_full part=valid
uv run --env-file .env scripts/supplementary_metrics.py +experiment=supplementary_full part=dev \
	examples_row=null 'length_parts=[]'
"""

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from omegaconf import DictConfig
from scipy import special, stats
from scipy.integrate import cumulative_trapezoid

from vsrgrating.config import compose_config
from vsrgrating.data import connect, mapset_folds
from vsrgrating.encoder.inputs import tokenize
from vsrgrating.encoder.network import Posterior, load_chart, load_items, load_posterior
from vsrgrating.irt.cnrm.divergence import censored_normal_kl
from vsrgrating.irt.cnrm.pspline import PSpline
from vsrgrating.tracking import run_output, write_metrics

NULL = "null_baseline"
FEATURE = "feature_baseline"
ORACLE = "oracle"
COLUMNS: dict[str, tuple[int, ...]] = {
	"all": (4, 5, 6, 7, 8),
	"4K": (4,),
	"5K": (5,),
	"6K": (6,),
	"7K": (7,),
	"8K": (8,),
	"5K+6K": (5, 6),
}
ERRORS = (
	"mean_mae",
	"mean_rmse",
	"mean_medae",
	"median_mae",
	"median_rmse",
	"median_medae",
	"crps",
	"kl",
)
THICK = 100
BLOCKS = 30
BLOCK_SALT = "vsrgrating-jackknife-2026-11-25"
PERSON_SALT = "vsrgrating-supplementary-persons-2026-12-12"
DIFFICULTY_Y = 0.95
COLLAPSED_SIGMA = 0.002
SEGMENT_NOTES = 4095
CONFIDENCE = 0.95
CHUNK = 4096
# Uniform on [0, 0.9], then even in log(1 - u) up to 1 - 1e-7: G' grows many-fold at the ceiling.
GRID_BODY = 901
GRID_TAIL = 600
EXAMPLE_KEYS = (4, 7)
EXAMPLES_PER_KIND = 3
PERSON_BINS = 5
AXES = ("alpha_1", "alpha_2", "alpha_3")
TARGETS = ("d", "beta", "log_sigma", "alpha_norm", *AXES)


@dataclass(frozen=True)
class Cells:
	"""The part's responses; `row` indexes the part's items in `item_idx` order."""

	person: np.ndarray
	row: np.ndarray
	x: np.ndarray
	g: np.ndarray
	keys: np.ndarray
	mapset: np.ndarray


@dataclass(frozen=True)
class Seed:
	"""One evaluate_gain.py run: item parameters in part item order and what it measured."""

	path: Path
	alpha: np.ndarray
	beta: np.ndarray
	sigma: np.ndarray
	table: pl.DataFrame
	items: pl.DataFrame


@dataclass(frozen=True)
class Predicted:
	"""Per response: predictive mean and median and CRPS on the response scale, and the KL
	divergence from the Oracle's response distribution."""

	mean: np.ndarray
	median: np.ndarray
	crps: np.ndarray
	kl: np.ndarray


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("supplementary_metrics", overrides)
	part = str(cfg.part)
	start = time.perf_counter()

	posterior = load_posterior(Path(cfg.posterior_run))
	transform = PSpline.from_run(Path(cfg.posterior_run))
	items = part_items(cfg, posterior, part)
	cells = part_cells(posterior, items, transform)
	rows = read_rows(cfg.rows, part, items, transform)
	grid = response_grid(transform)
	predicted = {
		name: [predict(seed, rows[ORACLE][0], posterior, cells, transform, grid) for seed in seeds]
		for name, seeds in rows.items()
	}
	print(f"predicted {len(predicted)} rows, {time.perf_counter() - start:.0f} s", flush=True)

	difficulty = {name: [item_targets(s, transform) for s in seeds] for name, seeds in rows.items()}
	full_fit = full_fit_difficulty(Path(cfg.full_fit_run), items)
	mapset_block = mapset_folds(cells.mapset, cells.keys, _blocks(cells.mapset), BLOCK_SALT)
	person_block = person_blocks(cells.person)
	masks = column_masks(cfg.item_subsets, cells, items)

	responses = response_table(rows, predicted, cells, masks)
	summary = summary_table(responses)
	item_errors = item_table(difficulty, items, full_fit)
	noise = noise_table(cfg.split_halves, items)
	uncertainty = uncertainty_table(
		cfg, predicted, difficulty, cells, items, masks, mapset_block, person_block
	)
	buckets = bucket_table(rows, predicted, difficulty, cells, items)
	lengths = length_table(cfg, posterior, items, part)

	examples = example_bins = None
	if cfg.examples_row is not None:
		examples, example_bins = example_tables(
			cfg, posterior, rows, predicted, difficulty, cells, items
		)

	tags = {
		"part": part,
		"rows": json.dumps({name: [str(s.path) for s in seeds] for name, seeds in rows.items()}),
		"grid_points": str(grid[0].size),
	}
	with run_output(cfg, overrides, part) as out:
		responses.write_parquet(out / "responses.parquet")
		summary.write_parquet(out / "summary.parquet")
		item_errors.write_parquet(out / "items.parquet")
		item_kl_table(predicted, cells, items).write_parquet(out / "item_kl.parquet")
		noise.write_parquet(out / "noise.parquet")
		uncertainty.write_parquet(out / "uncertainty.parquet")
		buckets.write_parquet(out / "buckets.parquet")
		lengths.write_parquet(out / "lengths.parquet")
		if examples is not None and example_bins is not None:
			examples.write_parquet(out / "examples.parquet")
			example_bins.write_parquet(out / "example_bins.parquet")

		metrics = {
			"items": float(items.height),
			"thick_items": float(items["thick"].sum()),
			"cells": float(cells.x.size),
			"runtime_s": time.perf_counter() - start,
		}
		write_metrics(out, tags, metrics, {})


# --- inputs ----------------------------------------------------------------------------------


def part_items(cfg: DictConfig, posterior: Posterior, part: str) -> pl.DataFrame:
	"""The part's items in item_idx order with their charts, response counts and token counts."""
	split_dir = Path(cfg.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
	table = load_items(posterior, split_dir, Path(cfg.charts_root), (part,)).table.sort("item_idx")
	counts = (
		posterior.cells.filter(pl.col("part") == part)
		.group_by("item_idx")
		.agg(pl.len().alias("n_cells"))
	)
	table = table.join(counts, on="item_idx", how="left", maintain_order="left")
	if table["n_cells"].null_count():
		raise ValueError(f"{table['n_cells'].null_count()} {part} items have no responses")

	return table.with_columns(
		(pl.col("n_cells") >= THICK).alias("thick"),
		pl.Series("n_tokens", token_counts(Path(cfg.charts_root), table)),
	)


def token_counts(charts_root: Path, table: pl.DataFrame) -> np.ndarray:
	"""Each item's token count, its chart played at its rate."""
	return np.array(
		[
			tokenize(load_chart(charts_root, row)[0]).state.shape[0]
			for row in table.iter_rows(named=True)
		]
	)


def part_cells(posterior: Posterior, items: pl.DataFrame, transform: PSpline) -> Cells:
	held = posterior.cells.filter(pl.col("item_idx").is_in(items["item_idx"].implode()))
	if held["in_t"].any():
		raise ValueError("some evaluated items have cells in T")

	row = np.searchsorted(items["item_idx"].to_numpy(), held["item_idx"].to_numpy())
	x = held["x"].to_numpy()

	return Cells(
		person=held["person_idx"].to_numpy(),
		row=row,
		x=x,
		g=transform.g(x),
		keys=held["keys"].to_numpy(),
		mapset=held["beatmapset_id"].to_numpy(),
	)


def column_masks(
	item_subsets: Mapping[str, str], cells: Cells, items: pl.DataFrame
) -> dict[str, np.ndarray]:
	"""The responses of each key-mode column the part has, then of each parquet's `item_idx`
	column."""
	masks = {column: np.isin(cells.keys, keys) for column, keys in COLUMNS.items()}
	masks = {column: mask for column, mask in masks.items() if mask.any()}

	for name, path in item_subsets.items():
		if name in COLUMNS:
			raise ValueError(f"item subset {name} repeats a key-mode column")
		listed = pl.read_parquet(path)["item_idx"].implode()
		masks[name] = items["item_idx"].is_in(listed).to_numpy()[cells.row]
		if not masks[name].any():
			raise ValueError(f"item subset {name} ({path}) matches no responses")

	return masks


def read_rows(
	rows: Mapping[str, Sequence[str]], part: str, items: pl.DataFrame, transform: PSpline
) -> dict[str, list[Seed]]:
	"""Every row's seeds, checked to cover exactly the part's items."""
	if missing := {NULL, ORACLE} - set(rows):
		raise ValueError(f"rows must include {sorted(missing)}")

	return {
		name: [read_seed(Path(d) / part, items, transform) for d in dirs]
		for name, dirs in rows.items()
	}


def read_seed(path: Path, items: pl.DataFrame, transform: PSpline) -> Seed:
	record = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
	params = pl.read_parquet(record["tags"]["item_params"]).sort("item_idx")
	if params["item_idx"].to_list() != items["item_idx"].to_list():
		raise ValueError(f"{path}'s item parameters do not cover exactly the part's items")

	alpha = params.select("alpha_1", "alpha_2", "alpha_3").to_numpy()
	beta, sigma = params["beta"].to_numpy(), params["sigma"].to_numpy()
	if not (np.isfinite(alpha).all() and np.isfinite(beta).all() and np.isfinite(sigma).all()):
		raise ValueError(f"{path} has non-finite item parameters")

	scored = pl.read_parquet(path / "items.parquet").sort("item_idx")
	d = (transform.g(np.array(DIFFICULTY_Y)) - beta) / np.linalg.norm(alpha, axis=1)
	if np.max(np.abs(d - scored["d"].to_numpy())) > 1e-10:
		raise ValueError(f"{path}: the NumPy d differs from the evaluated d")

	return Seed(path, alpha, beta, sigma, pl.read_parquet(path / "table.parquet"), scored)


def full_fit_difficulty(run: Path, items: pl.DataFrame) -> np.ndarray:
	"""d(0.95) of the part's items under the full CNRM fit, NaN where sigma collapsed."""
	alpha, beta, sigma = _params(run, items)
	d = (PSpline.from_run(run).g(np.array(DIFFICULTY_Y)) - beta) / np.linalg.norm(alpha, axis=1)
	return np.where(sigma < COLLAPSED_SIGMA, np.nan, d)


def _params(run: Path, items: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	params = items.select("item_idx").join(
		pl.read_parquet(run / "items.parquet"), on="item_idx", how="left", maintain_order="left"
	)
	if params["beta"].null_count():
		raise ValueError(f"{run} lacks {params['beta'].null_count()} of the items")

	return (
		params.select("alpha_1", "alpha_2", "alpha_3").to_numpy(),
		params["beta"].to_numpy(),
		params["sigma"].to_numpy(),
	)


# --- predictive distribution ------------------------------------------------------------------


def response_grid(transform: PSpline) -> tuple[np.ndarray, np.ndarray]:
	"""Response grid u and G(u), ending at 1 where G(1) = 1 gives F(1-)."""
	body = np.linspace(0.0, 0.9, GRID_BODY)
	tail = 1.0 - np.geomspace(0.1, 1e-7, GRID_TAIL)[1:]
	u = np.concatenate([body, tail, [1.0]])
	return u, transform.g(u)


def predict(
	seed: Seed,
	oracle: Seed,
	posterior: Posterior,
	cells: Cells,
	transform: PSpline,
	grid: tuple[np.ndarray, np.ndarray],
) -> Predicted:
	"""Mean, median and CRPS of every response's predictive distribution, and its KL from `oracle`.

	F(u) = Phi((G(u) - mu) / s) on [0, 1), so the point masses Phi(-mu / s) at 0 and
	1 - Phi((1 - mu) / s) at 1 enter as jumps. CRPS = int (1 - F)^2 - y + 2 int_0^y F."""
	u, gu = grid
	alpha = seed.alpha[cells.row]
	mu = np.einsum("nd,nd->n", alpha, posterior.mu[cells.person]) + seed.beta[cells.row]
	spread = np.einsum("nd,nde,ne->n", alpha, posterior.cov[cells.person], alpha)
	s = np.sqrt(seed.sigma[cells.row] ** 2 + np.maximum(spread, 0.0))

	median = np.where(mu <= 0.0, 0.0, np.where(mu >= 1.0, 1.0, transform.g_inv(np.clip(mu, 0, 1))))
	mean, crps = np.empty(mu.size), np.empty(mu.size)
	k = np.clip(np.searchsorted(u, cells.x, side="right") - 1, 0, u.size - 2)

	for lo in range(0, mu.size, CHUNK):
		sl = slice(lo, lo + CHUNK)
		f = special.ndtr((gu[None, :] - mu[sl, None]) / s[sl, None])
		mean[sl] = np.trapezoid(1.0 - f, u, axis=1)
		cum = cumulative_trapezoid(f, u, axis=1, initial=0)
		f_y = special.ndtr((cells.g[sl] - mu[sl]) / s[sl])
		ks = k[sl]
		rows = np.arange(ks.size)
		below_y = cum[rows, ks] + (f[rows, ks] + f_y) / 2.0 * (cells.x[sl] - u[ks])
		crps[sl] = np.trapezoid((1.0 - f) ** 2, u, axis=1) - cells.x[sl] + 2.0 * below_y

	kl = censored_normal_kl(*_at_mean(oracle, posterior, cells), *_at_mean(seed, posterior, cells))

	return Predicted(mean, median, crps, kl)


def _at_mean(seed: Seed, posterior: Posterior, cells: Cells) -> tuple[np.ndarray, np.ndarray]:
	"""Each response's CNRM mean and SD with the person's ability at its posterior mean."""
	theta = posterior.mu[cells.person]
	mean = np.einsum("nd,nd->n", seed.alpha[cells.row], theta) + seed.beta[cells.row]
	return mean, seed.sigma[cells.row]


# --- response metrics -------------------------------------------------------------------------


def response_metrics(pred: Predicted, x: np.ndarray) -> dict[str, float]:
	"""Point errors of the predictive mean and median and the mean CRPS, in percentage points;
	`within_*` are percentages of responses. `kl` is the mean over responses."""
	out = {}
	for name, point in (("mean", pred.mean), ("median", pred.median)):
		error = 100.0 * (point - x)
		size = np.abs(error)
		out[f"{name}_mae"] = float(size.mean())
		out[f"{name}_rmse"] = float(np.sqrt((error**2).mean()))
		out[f"{name}_medae"] = float(np.median(size))
		out[f"{name}_within1"] = float(100.0 * (size <= 1.0).mean())
		out[f"{name}_within2"] = float(100.0 * (size <= 2.0).mean())
	out["crps"] = float(100.0 * pred.crps.mean())
	out["kl"] = float(pred.kl.mean())

	return out


def _subset(pred: Predicted, mask: np.ndarray) -> Predicted:
	return Predicted(pred.mean[mask], pred.median[mask], pred.crps[mask], pred.kl[mask])


def response_table(
	rows: Mapping[str, list[Seed]],
	predicted: Mapping[str, list[Predicted]],
	cells: Cells,
	masks: Mapping[str, np.ndarray],
) -> pl.DataFrame:
	"""Per row, seed and column: every response metric, and on the key-mode columns the elpd and
	the mean log predictive density per response (copied from evaluate_gain.py's table)."""
	records = []
	for name, seeds in rows.items():
		for s, (seed, pred) in enumerate(zip(seeds, predicted[name], strict=True)):
			for column, mask in masks.items():
				values = response_metrics(_subset(pred, mask), cells.x[mask])
				if column in COLUMNS:
					scored = seed.table.filter(pl.col("subset") == column).row(0, named=True)
					values["elpd"] = float(scored["total"])
					values["lpd_per_response"] = float(scored["per_cell"])
				records += [
					{"row": name, "seed": s, "column": column, "metric": k, "value": v}
					for k, v in values.items()
				]

	return pl.DataFrame(records)


def summary_table(responses: pl.DataFrame) -> pl.DataFrame:
	"""Seed mean [min, max], the reduction relative to the Null Baseline (error metrics) and the
	share of the Null -> Oracle gap closed (every metric)."""
	summary = responses.group_by("row", "column", "metric", maintain_order=True).agg(
		pl.col("value").mean().alias("mean"),
		pl.col("value").min().alias("min"),
		pl.col("value").max().alias("max"),
	)
	anchors = summary.filter(pl.col("row").is_in([NULL, ORACLE])).pivot(
		on="row", index=["column", "metric"], values="mean"
	)
	summary = summary.join(anchors, on=["column", "metric"], how="left", maintain_order="left")

	return summary.with_columns(
		pl.when(pl.col("metric").is_in(ERRORS))
		.then((pl.col(NULL) - pl.col("mean")) / pl.col(NULL))
		.otherwise(None)
		.alias("reduction_vs_null"),
		((pl.col(NULL) - pl.col("mean")) / (pl.col(NULL) - pl.col(ORACLE))).alias("gap_closed"),
	).drop(NULL, ORACLE)


# --- item metrics -----------------------------------------------------------------------------


def item_targets(seed: Seed, transform: PSpline) -> dict[str, np.ndarray]:
	norm = np.linalg.norm(seed.alpha, axis=1)
	return {
		"d": (transform.g(np.array(DIFFICULTY_Y)) - seed.beta) / norm,
		"beta": seed.beta,
		"log_sigma": np.log(seed.sigma),
		"alpha_norm": norm,
		**{axis: seed.alpha[:, k] for k, axis in enumerate(AXES)},
	}


def alpha_angle(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> np.ndarray:
	"""Degrees between two rows' alpha; meaningful only when both were fitted to the same fixed
	abilities, which fix the axes."""
	dot = np.sum([a[axis] * b[axis] for axis in AXES], axis=0)
	cosine = dot / (a["alpha_norm"] * b["alpha_norm"])
	return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def item_kl_table(
	predicted: Mapping[str, list[Predicted]], cells: Cells, items: pl.DataFrame
) -> pl.DataFrame:
	"""Each item's mean KL over its responses, per row and seed."""
	counts = np.bincount(cells.row, minlength=items.height)
	base = items.select("item_idx", "keys", "n_cells")

	return pl.concat(
		[
			base.with_columns(
				pl.lit(name).alias("row"),
				pl.lit(s).alias("seed"),
				pl.Series("kl", np.bincount(cells.row, pred.kl, items.height) / counts),
			)
			for name, preds in predicted.items()
			for s, pred in enumerate(preds)
		]
	)


def agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
	"""RMSE, Pearson and Spearman of `a` against `b`, over the pairs where both are finite."""
	ok = np.isfinite(a) & np.isfinite(b)
	a, b = a[ok], b[ok]
	return {
		"rmse": float(np.sqrt(((a - b) ** 2).mean())),
		"pearson": float(stats.pearsonr(a, b).statistic),
		"spearman": float(stats.spearmanr(a, b).statistic),
	}


def item_table(
	difficulty: Mapping[str, list[dict[str, np.ndarray]]],
	items: pl.DataFrame,
	full_fit: np.ndarray,
) -> pl.DataFrame:
	"""Item-parameter agreement per row and seed: every target and the median angle of alpha
	against the Oracle, and d against the full CNRM fit, on the thick items and on all items."""
	oracle = difficulty[ORACLE][0]
	sets = {"thick": items["thick"].to_numpy(), "all": np.ones(items.height, dtype=bool)}
	records = []

	for name, seeds in difficulty.items():
		for s, targets in enumerate(seeds):
			angle = alpha_angle(targets, oracle)
			for set_name, mask in sets.items():
				pairs = [("oracle", t, targets[t], oracle[t]) for t in TARGETS]
				pairs.append(("full_fit", "d", targets["d"], full_fit))
				values = [
					(reference, target, metric, value)
					for reference, target, a, b in pairs
					for metric, value in agreement(a[mask], b[mask]).items()
				]
				values.append(("oracle", "alpha_angle", "median", float(np.median(angle[mask]))))
				records += [
					{
						"row": name,
						"seed": s,
						"reference": reference,
						"items": set_name,
						"target": target,
						"metric": metric,
						"value": value,
					}
					for reference, target, metric, value in values
				]

	return pl.DataFrame(records)


def noise_table(halves: Sequence[Sequence[str]], items: pl.DataFrame) -> pl.DataFrame:
	"""Agreement of d between person-split halves of the full fit on the thick items. One half
	holds half the persons, so RMS(d_a - d_b) / sqrt(2) is a half fit's error and / 2 a full
	fit's, under error variance proportional to 1 / persons."""
	thick = items.filter(pl.col("thick"))
	records = []

	for a_run, b_run in halves:
		d = []
		for run in (Path(a_run), Path(b_run)):
			alpha, beta, sigma = _params(run, thick)
			g95 = PSpline.from_run(run).g(np.array(DIFFICULTY_Y))
			d.append(
				np.where(
					sigma < COLLAPSED_SIGMA, np.nan, (g95 - beta) / np.linalg.norm(alpha, axis=1)
				)
			)
		ok = np.isfinite(d[0]) & np.isfinite(d[1])
		rms = float(np.sqrt(((d[0][ok] - d[1][ok]) ** 2).mean()))
		records.append(
			{
				"pair": Path(a_run).name.removesuffix("-a"),
				"items": int(ok.sum()),
				"collapsed": int((~ok).sum()),
				"spearman": float(stats.spearmanr(d[0][ok], d[1][ok]).statistic),
				"pearson": float(stats.pearsonr(d[0][ok], d[1][ok]).statistic),
				"rms_difference": rms,
				"error_half_fit": rms / np.sqrt(2.0),
				"error_full_fit": rms / 2.0,
			}
		)

	return pl.DataFrame(records)


# --- uncertainty ------------------------------------------------------------------------------


def person_blocks(person: np.ndarray) -> np.ndarray:
	"""Each response's person block, by a salted hash of the person."""
	ids = np.unique(person)
	block = np.array(
		[
			int.from_bytes(hashlib.blake2b(f"{PERSON_SALT}:{p}".encode(), digest_size=8).digest())
			% BLOCKS
			for p in ids.tolist()
		]
	)
	return block[np.searchsorted(ids, person)]


def _blocks(mapset: np.ndarray) -> int:
	return min(BLOCKS, np.unique(mapset).size)


def uncertainty_table(
	cfg: DictConfig,
	predicted: Mapping[str, list[Predicted]],
	difficulty: Mapping[str, list[dict[str, np.ndarray]]],
	cells: Cells,
	items: pl.DataFrame,
	masks: Mapping[str, np.ndarray],
	mapset_block: np.ndarray,
	person_block: np.ndarray,
) -> pl.DataFrame:
	"""b - a for each configured pair: seed-mean difference and an SE from leave-one-block-out
	jackknives over mapsets and persons ((G - 1) / G scaling) plus the seed variance. Response
	metrics use both jackknives, item metrics the mapset one."""
	paired = bool(cfg.paired_seeds)
	oracle = difficulty[ORACLE][0]
	thick = items["thick"].to_numpy()
	item_block = mapset_folds(
		items["beatmapset_id"].to_numpy(),
		items["keys"].to_numpy(),
		_blocks(items["beatmapset_id"].to_numpy()),
		BLOCK_SALT,
	)
	records = []

	for a, b in cfg.comparisons:
		for column, mask in masks.items():
			full = {n: _responses(predicted[n], cells, mask) for n in (a, b)}
			jack = [
				{n: _responses(predicted[n], cells, mask & (blocks != g)) for n in (a, b)}
				for blocks in (mapset_block, person_block)
				for g in np.unique(blocks[mask])
			]
			n_mapset = np.unique(mapset_block[mask]).size
			for metric in full[a][0]:
				diff = _difference(a, b, metric, full, jack, n_mapset, paired)
				records.append({"kind": "response", "column": column, **diff})

		for target in TARGETS:
			full = {n: _agreements(difficulty[n], oracle, target, thick) for n in (a, b)}
			jack = [
				{
					n: _agreements(difficulty[n], oracle, target, thick & (item_block != g))
					for n in (a, b)
				}
				for g in np.unique(item_block[thick])
			]
			for metric in full[a][0]:
				diff = _difference(a, b, metric, full, jack, len(jack), paired)
				records.append({"kind": "item", "column": target, **diff})

	return pl.DataFrame(records)


def _responses(
	preds: Sequence[Predicted], cells: Cells, keep: np.ndarray
) -> list[dict[str, float]]:
	return [response_metrics(_subset(p, keep), cells.x[keep]) for p in preds]


def _agreements(
	seeds: Sequence[Mapping[str, np.ndarray]],
	oracle: Mapping[str, np.ndarray],
	target: str,
	keep: np.ndarray,
) -> list[dict[str, float]]:
	return [agreement(t[target][keep], oracle[target][keep]) for t in seeds]


def _difference(
	a: str,
	b: str,
	metric: str,
	full: Mapping[str, list[dict[str, float]]],
	jack: Sequence[Mapping[str, list[dict[str, float]]]],
	n_first: int,
	paired: bool,
) -> dict[str, float | str]:
	"""`jack` holds the first jackknife's `n_first` replicates, then the second's."""
	va = np.array([v[metric] for v in full[a]])
	vb = np.array([v[metric] for v in full[b]])
	diff = float(vb.mean() - va.mean())

	reps = np.array(
		[np.mean([v[metric] for v in r[b]]) - np.mean([v[metric] for v in r[a]]) for r in jack]
	)
	jack_terms = [
		(_jackknife(part), part.size) for part in (reps[:n_first], reps[n_first:]) if part.size
	]
	seed_terms = [_seed_term(vb - va)] if paired else [_seed_term(va), _seed_term(vb)]
	terms = jack_terms + seed_terms
	var = sum(t for t, _ in terms)
	welch = sum(t**2 / (n - 1) for t, n in terms if n > 1 and t > 0)
	df = var**2 / welch if welch > 0 else float("inf")
	se = float(np.sqrt(var))

	return {
		"comparison": f"{b} - {a}",
		"metric": metric,
		"diff": diff,
		"se_mapset": float(np.sqrt(jack_terms[0][0])),
		"se_person": float(np.sqrt(jack_terms[1][0])) if len(jack_terms) > 1 else float("nan"),
		"se_seed": float(np.sqrt(sum(t for t, _ in seed_terms))),
		"se": se,
		"df": float(df),
		"t_crit": float(stats.t.ppf(0.5 + CONFIDENCE / 2, df)),
		"ratio": diff / se if se > 0 else float("nan"),
	}


def _jackknife(replicates: np.ndarray) -> float:
	g = replicates.size
	return float((g - 1) / g * ((replicates - replicates.mean()) ** 2).sum())


def _seed_term(values: np.ndarray) -> tuple[float, int]:
	n = values.size
	return (float(values.var(ddof=1)) / n if n > 1 else 0.0), n


# --- length buckets and statistics -----------------------------------------------------------


def bucket_table(
	rows: Mapping[str, list[Seed]],
	predicted: Mapping[str, list[Predicted]],
	difficulty: Mapping[str, list[dict[str, np.ndarray]]],
	cells: Cells,
	items: pl.DataFrame,
) -> pl.DataFrame:
	"""Per token-count bucket (quartiles of the part's items, and the items longer than one
	segment, which overlap Q4): response metrics, d against the Oracle, and the marginal log
	predictive density per response, sum of per-item log E_q[k] over responses (not the
	person-level metric)."""
	n_tokens = items["n_tokens"].to_numpy()
	edges = np.quantile(n_tokens, [0.25, 0.5, 0.75])
	quartile = np.digitize(n_tokens, edges, right=True)
	buckets = {f"Q{q + 1}": quartile == q for q in range(4)}
	buckets[f">{SEGMENT_NOTES}"] = n_tokens > SEGMENT_NOTES
	oracle_d = difficulty[ORACLE][0]["d"]
	records = []

	for bucket, item_mask in buckets.items():
		if not item_mask.any():
			continue
		cell_mask = item_mask[cells.row]
		span = f"{n_tokens[item_mask].min()}-{n_tokens[item_mask].max()}"
		for name, seeds in rows.items():
			for s, (seed, pred) in enumerate(zip(seeds, predicted[name], strict=True)):
				values = response_metrics(_subset(pred, cell_mask), cells.x[cell_mask])
				scored = seed.items.filter(pl.Series(item_mask))
				values["lpd_per_response_marginal"] = float(
					scored["loglik"].to_numpy().sum() / scored["n_cells"].to_numpy().sum()
				)
				if item_mask.sum() > 2:
					d_agree = agreement(difficulty[name][s]["d"][item_mask], oracle_d[item_mask])
					values |= {f"d_{k}": v for k, v in d_agree.items()}
				records += [
					{
						"bucket": bucket,
						"tokens": span,
						"items": int(item_mask.sum()),
						"responses": int(cell_mask.sum()),
						"row": name,
						"seed": s,
						"metric": k,
						"value": v,
					}
					for k, v in values.items()
				]

	return pl.DataFrame(records)


def length_table(
	cfg: DictConfig, posterior: Posterior, items: pl.DataFrame, part: str
) -> pl.DataFrame:
	"""Token counts of the IRT items per part and key mode, each chart at its item's rate."""
	frames = [items.select("part", "keys", "n_tokens")]
	others = [p for p in cfg.length_parts if p != part]
	if others:
		split_dir = Path(cfg.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
		table = load_items(posterior, split_dir, Path(cfg.charts_root), tuple(others)).table
		frames.append(
			table.select("part", "keys").with_columns(
				pl.Series("n_tokens", token_counts(Path(cfg.charts_root), table))
			)
		)
	tokens = pl.concat(frames)
	stats_of = [
		pl.len().alias("items"),
		pl.col("n_tokens").mean().alias("mean"),
		pl.col("n_tokens").median().alias("median"),
		pl.col("n_tokens").quantile(0.25).alias("q25"),
		pl.col("n_tokens").quantile(0.75).alias("q75"),
		pl.col("n_tokens").max().alias("max"),
		(pl.col("n_tokens") > SEGMENT_NOTES).mean().alias("over_segment"),
	]

	return pl.concat(
		[
			tokens.group_by("part", "keys")
			.agg(stats_of)
			.with_columns(pl.col("keys").cast(pl.String)),
			tokens.group_by("part").agg(stats_of).with_columns(pl.lit("all").alias("keys")),
		],
		how="diagonal",
	).sort("part", "keys")


# --- examples ---------------------------------------------------------------------------------


def example_tables(
	cfg: DictConfig,
	posterior: Posterior,
	rows: Mapping[str, list[Seed]],
	predicted: Mapping[str, list[Predicted]],
	difficulty: Mapping[str, list[dict[str, np.ndarray]]],
	cells: Cells,
	items: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
	"""Example thick items chosen by the rule in `select_examples`, and observed against predicted
	mean accuracy over person bins along each item's Oracle alpha direction."""
	name = str(cfg.examples_row)
	model_d = np.mean([t["d"] for t in difficulty[name]], axis=0)
	oracle_d = difficulty[ORACLE][0]["d"]
	feature_d = np.mean([t["d"] for t in difficulty[FEATURE]], axis=0)
	candidates = items.with_columns(
		pl.Series("pos", np.arange(items.height)),
		pl.Series("residual", model_d - oracle_d),
	).filter(pl.col("thick"))
	chosen = select_examples(candidates)

	labels = chart_labels(cfg, chosen)
	examples = chosen.join(labels, on="beatmap_id", how="left", maintain_order="left").with_columns(
		pl.Series("d_oracle", oracle_d[chosen["pos"].to_numpy()]),
		pl.Series("d_model", model_d[chosen["pos"].to_numpy()]),
		pl.Series("d_feature", feature_d[chosen["pos"].to_numpy()]),
	)

	in_t = np.unique(posterior.cells.filter(pl.col("in_t"))["person_idx"].to_numpy())
	oracle_alpha = rows[ORACLE][0].alpha
	model_mean = np.mean([p.mean for p in predicted[name]], axis=0)
	oracle_mean = predicted[ORACLE][0].mean
	records = []

	for kind, pos in zip(chosen["kind"].to_list(), chosen["pos"].to_list(), strict=True):
		on_item = cells.row == pos
		known = on_item & np.isin(cells.person, in_t)
		direction = oracle_alpha[pos] / np.linalg.norm(oracle_alpha[pos])
		person = cells.person[known]
		projection = posterior.mu[person] @ direction
		order = np.lexsort((person, projection))
		where = np.flatnonzero(known)[order]
		for b, members in enumerate(np.array_split(where, PERSON_BINS)):
			records.append(
				{
					"item_idx": int(items["item_idx"][pos]),
					"kind": kind,
					"bin": b + 1,
					"responses": int(members.size),
					"theta_along_alpha": float(
						(posterior.mu[cells.person[members]] @ direction).mean()
					),
					"observed": float(cells.x[members].mean()),
					"predicted_model": float(model_mean[members].mean()),
					"predicted_oracle": float(oracle_mean[members].mean()),
					"outside_t": int((on_item & ~known).sum()),
				}
			)

	return examples.drop("pos", "urc_path"), pl.DataFrame(records)


def select_examples(candidates: pl.DataFrame) -> pl.DataFrame:
	"""Three items per kind, fixed before looking: closest (|r| ascending), over (r > 0,
	descending) and under (r < 0, ascending), r the model's d minus the Oracle's, ties by
	item_idx. Per kind: the top 4K item, the top 7K item, then the top remaining item; a missing
	key mode is filled by the next remaining item. An item is used once."""
	r = pl.col("residual")
	orders = {
		"closest": candidates.sort(r.abs(), "item_idx"),
		"over": candidates.filter(r > 0).sort(r, "item_idx", descending=[True, False]),
		"under": candidates.filter(r < 0).sort(r, "item_idx"),
	}
	used: set[int] = set()
	picks = []

	for kind, ordered in orders.items():
		ranked = [row for row in ordered.iter_rows(named=True) if row["item_idx"] not in used]
		mine: list[dict] = []
		for keys in EXAMPLE_KEYS:
			first = next((row for row in ranked if row["keys"] == keys), None)
			if first is not None:
				mine.append(first)
		for row in ranked:
			if len(mine) >= EXAMPLES_PER_KIND:
				break
			if row not in mine:
				mine.append(row)
		mine = mine[:EXAMPLES_PER_KIND]
		used |= {row["item_idx"] for row in mine}
		picks += [{"kind": kind, **row} for row in mine]

	return pl.DataFrame(picks)


def chart_labels(cfg: DictConfig, chosen: pl.DataFrame) -> pl.DataFrame:
	"""Title, artist and difficulty name from the chart file, and the star rating the database
	holds (for display only)."""
	charts_root = Path(cfg.charts_root)
	meta = [load_chart(charts_root, row)[0].metadata for row in chosen.iter_rows(named=True)]
	labels = pl.DataFrame(
		{
			"beatmap_id": chosen["beatmap_id"],
			"title": [m.title for m in meta],
			"artist": [m.artist for m in meta],
			"version": [m.version for m in meta],
		}
	).unique("beatmap_id", maintain_order=True)

	with connect(str(cfg.dsn)) as conn, conn.cursor() as cur:
		cur.execute(
			"SELECT beatmap_id, star_rating FROM beatmaps WHERE beatmap_id = ANY(%s)",
			(labels["beatmap_id"].to_list(),),
		)
		rated = pl.DataFrame(
			cur.fetchall(), schema={"beatmap_id": pl.Int64, "star_rating": pl.Float64}, orient="row"
		)

	return labels.join(rated, on="beatmap_id", how="left")


if __name__ == "__main__":
	typer.run(main)
