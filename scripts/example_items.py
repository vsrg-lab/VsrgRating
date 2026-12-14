"""Example items and difficulty-error breakdowns for reading the chart model's item difficulty
d(0.95) against the calibrated parameters (fitted on the item's own responses), the
summary-statistics baseline and the star rating (SR, read from the database for display and
comparison only; the model never sees it). Selection rules are descriptive, not used for any
judgment. SR is the NM value, so every table that conditions on SR keeps NM items only.

Tables: the calibrated d's error by response count (from person split halves), per-key examples
in a fixed band of model d, residual correlations with chart statistics in that band, long-note
(LN) bias of SR against the model, the hardest charts and the calibrated d's compression there,
and the residual against the share of near-perfect plays.

uv run --env-file .env scripts/example_items.py
"""

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from omegaconf import DictConfig
from scipy import special
from scipy.optimize import isotonic_regression

from vsrgrating.config import compose_config
from vsrgrating.data import connect
from vsrgrating.encoder.inputs import STATS_FEATURES, chart_stats, tokenize
from vsrgrating.encoder.network import Posterior, load_chart, load_items, load_posterior
from vsrgrating.irt.cnrm.pspline import PSpline
from vsrgrating.tracking import run_output, write_metrics

DIFFICULTY_Y = 0.95
COLLAPSED_SIGMA = 0.002
KEYS = (4, 5, 6, 7, 8)
COUNT_EDGES = (20, 30, 50, 100, 200)
COUNT_LABELS = ("<20", "20-29", "30-49", "50-99", "100-199", "200+")
# |residual| below this multiple of the calibrated d's error cannot be told apart from it.
DISTINGUISHABLE = 2.0
BAND = (1.2, 2.2)
BAND_MIN_SR = 3.0
EXAMPLE_MIN_RESPONSES = 50
CORRELATION_STATS = (
	"hits_per_second",
	"peak_1s",
	"p90_5s",
	"hold_ratio",
	"chord_size",
	"gap_q10",
	"gap_q50",
	"log_duration",
)
LN_EDGES = (0.3, 0.5)
LN_LABELS = ("<30%", "30-50%", ">=50%")
LN_FIT_MAX = 0.3
LN_EXAMPLE = (0.5, 3.0, 20)
TRAIN_LN = (0.5, 0.7)
TRAIN_LN_SR = 4.0
HARD_SR = 7.0
SR_BINS = (2.0, 3.0, 4.0, 5.0, 6.0)
SR_LABELS = ("<2", "2-3", "3-4", "4-5", "5-6", "6+")
PERFECT_EDGES = (0.5, 0.8, 0.95)
PERFECT_LABELS = ("<50%", "50-80%", "80-95%", ">=95%")
PERSON_BINS = 5
# Uniform on [0, 0.9], then even in log(1 - u) up to 1 - 1e-7: G' grows many-fold at the ceiling.
GRID_BODY = 901
GRID_TAIL = 600


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("example_items", overrides)
	part = str(cfg.part)
	start = time.perf_counter()

	posterior = load_posterior(Path(cfg.posterior_run))
	transform = PSpline.from_run(Path(cfg.posterior_run))
	items = part_items(cfg, posterior, part)
	params = {
		"model": [read_params(Path(d) / part, items) for d in cfg.model_runs],
		"calibrated": [read_params(Path(cfg.calibrated_run) / part, items)],
	}
	items = items.join(
		difficulties(cfg, part, items, params, transform), on="item_idx", maintain_order="left"
	)
	items = items.join(split_half_errors(cfg.split_halves, items), on="item_idx")
	print(f"{items.height} items read, {time.perf_counter() - start:.0f} s", flush=True)

	errors = count_errors(items)
	items = items.join(
		errors.select("count_bin", "calibrated_error"), on="count_bin", how="left"
	).with_columns(
		(pl.col("residual").abs() >= DISTINGUISHABLE * pl.col("calibrated_error")).alias(
			"distinguishable"
		)
	)
	cells = posterior.cells.filter(pl.col("part") == part)
	grid = response_grid(transform)

	nm = items.filter(pl.col("rate_group") == "NM")
	examples = key_examples(nm)
	band_correlation = band_correlations(nm)
	nm_sr = sr_scale(nm)
	ln_bias = ln_table(nm_sr)
	ln_sensitivity = ln_sensitivity_table(nm)
	ln_examples = nm_sr.filter(
		(pl.col("hold_ratio") >= LN_EXAMPLE[0])
		& (pl.col("star_rating") >= LN_EXAMPLE[1])
		& (pl.col("n_cells") >= LN_EXAMPLE[2])
	).sort("hold_ratio", descending=True)
	train_ln = train_ln_share(cfg, posterior)
	hard, hard_counts = hard_tables(items)
	compression = compression_table(nm, cells, posterior, items, params)
	perfect = perfect_table(nm, cells)

	binned = pl.concat(
		[examples, ln_examples.filter(pl.col("n_cells") >= EXAMPLE_MIN_RESPONSES), hard],
		how="diagonal_relaxed",
	)["item_idx"].unique()
	bins = person_bins(binned.to_list(), items, cells, posterior, params, grid)

	tags = {"part": part, "model_runs": ",".join(cfg.model_runs)}
	with run_output(cfg, overrides, part) as out:
		items.write_parquet(out / "items.parquet")
		errors.write_parquet(out / "count_errors.parquet")
		examples.write_parquet(out / "key_examples.parquet")
		band_correlation.write_parquet(out / "band_correlations.parquet")
		ln_bias.write_parquet(out / "ln_bias.parquet")
		ln_sensitivity.write_parquet(out / "ln_sensitivity.parquet")
		ln_examples.write_parquet(out / "ln_examples.parquet")
		train_ln.write_parquet(out / "train_ln.parquet")
		hard.write_parquet(out / "hard_items.parquet")
		hard_counts.write_parquet(out / "hard_counts.parquet")
		compression.write_parquet(out / "compression.parquet")
		perfect.write_parquet(out / "perfect.parquet")
		bins.write_parquet(out / "person_bins.parquet")
		metrics = {"items": float(items.height), "runtime_s": time.perf_counter() - start}
		write_metrics(out, tags, metrics, {})


# --- inputs ----------------------------------------------------------------------------------


def part_items(cfg: DictConfig, posterior: Posterior, part: str) -> pl.DataFrame:
	"""The part's items with response counts, chart statistics, labels and SR."""
	split_dir = Path(cfg.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
	table = load_items(posterior, split_dir, Path(cfg.charts_root), (part,)).table.sort("item_idx")
	counts = (
		posterior.cells.filter(pl.col("part") == part)
		.group_by("item_idx")
		.agg(pl.len().alias("n_cells"))
	)
	table = table.join(counts, on="item_idx", maintain_order="left")
	table = table.join(chart_table(Path(cfg.charts_root), table), on="item_idx")
	table = table.join(star_ratings(cfg, table["beatmap_id"]), on="beatmap_id", how="left")

	return table.with_columns(_binned("n_cells", COUNT_EDGES, COUNT_LABELS).alias("count_bin"))


def _binned(column: str, edges: Sequence[float], labels: Sequence[str]) -> pl.Expr:
	"""Left-closed bins: labels[k] for edges[k - 1] <= value < edges[k]; null stays null."""
	expr = pl.lit(labels[-1])
	for edge, label in reversed(list(zip(edges, labels, strict=False))):
		expr = pl.when(pl.col(column) < edge).then(pl.lit(label)).otherwise(expr)
	return pl.when(pl.col(column).is_null()).then(None).otherwise(expr)


def chart_table(charts_root: Path, table: pl.DataFrame, labels: bool = True) -> pl.DataFrame:
	records = []
	for row in table.iter_rows(named=True):
		chart = load_chart(charts_root, row)[0]
		tokens = tokenize(chart)
		record = dict(zip(STATS_FEATURES, chart_stats(tokens).tolist(), strict=True))
		record |= {"item_idx": row["item_idx"], "n_tokens": tokens.state.shape[0]}
		if labels:
			meta = chart.metadata
			record |= {"artist": meta.artist, "title": meta.title, "version": meta.version}
		records.append(record)

	return pl.DataFrame(records).with_columns(
		(pl.col("gap_q10").exp() - 1).alias("gap_q10_ms"),
		(pl.col("gap_q50").exp() - 1).alias("gap_q50_ms"),
		(pl.col("log_duration").exp() - 1).alias("duration_s"),
	)


def star_ratings(cfg: DictConfig, beatmap_ids: pl.Series) -> pl.DataFrame:
	with connect(str(cfg.dsn)) as conn, conn.cursor() as cur:
		cur.execute(
			"SELECT beatmap_id, star_rating FROM beatmaps WHERE beatmap_id = ANY(%s)",
			(beatmap_ids.unique().to_list(),),
		)
		rows = cur.fetchall()

	return pl.DataFrame(
		rows, schema={"beatmap_id": pl.Int64, "star_rating": pl.Float64}, orient="row"
	)


def read_params(path: Path, items: pl.DataFrame) -> dict[str, np.ndarray]:
	"""One evaluate_gain.py run's item parameters in item order."""
	record = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
	params = items.select("item_idx").join(
		pl.read_parquet(record["tags"]["item_params"]),
		on="item_idx",
		how="left",
		maintain_order="left",
	)
	if params["beta"].null_count():
		raise ValueError(f"{path} lacks {params['beta'].null_count()} of the items")

	return {
		"alpha": params.select("alpha_1", "alpha_2", "alpha_3").to_numpy(),
		"beta": params["beta"].to_numpy(),
		"sigma": params["sigma"].to_numpy(),
	}


def _difficulty(p: dict[str, np.ndarray], transform: PSpline) -> np.ndarray:
	return (transform.g(np.array(DIFFICULTY_Y)) - p["beta"]) / np.linalg.norm(p["alpha"], axis=1)


def difficulties(
	cfg: DictConfig,
	part: str,
	items: pl.DataFrame,
	params: dict[str, list[dict[str, np.ndarray]]],
	transform: PSpline,
) -> pl.DataFrame:
	"""d of the model (seed mean and sd), the calibrated parameters and the summary-statistics
	baseline, checked against what evaluate_gain.py recorded."""
	model = np.array([_difficulty(p, transform) for p in params["model"]])
	calibrated = _difficulty(params["calibrated"][0], transform)
	runs = [*cfg.model_runs, cfg.calibrated_run]
	for path, d in zip(runs, [*model, calibrated], strict=True):
		scored = items.select("item_idx").join(
			pl.read_parquet(Path(path) / part / "items.parquet"),
			on="item_idx",
			maintain_order="left",
		)
		if np.max(np.abs(scored["d"].to_numpy() - d)) > 1e-10:
			raise ValueError(f"{path}: the NumPy d differs from the evaluated d")
	summary = items.select("item_idx").join(
		pl.read_parquet(Path(cfg.summary_stats_run) / part / "items.parquet"),
		on="item_idx",
		maintain_order="left",
	)

	return pl.DataFrame(
		{
			"item_idx": items["item_idx"],
			"d_model": model.mean(axis=0),
			"d_model_sd": model.std(axis=0, ddof=1),
			"d_calibrated": calibrated,
			"d_summary_stats": summary["d"].to_numpy(),
			"residual": model.mean(axis=0) - calibrated,
		}
	)


def split_half_errors(halves: Sequence[Sequence[str]], items: pl.DataFrame) -> pl.DataFrame:
	"""Per item: mean squared d difference over the split-half pairs (collapsed sigma excluded)
	and how many pairs collapsed."""
	diffs = []
	for pair in halves:
		d = []
		for run in map(Path, pair):
			fit = items.select("item_idx").join(
				pl.read_parquet(run / "items.parquet"),
				on="item_idx",
				how="left",
				maintain_order="left",
			)
			alpha = fit.select("alpha_1", "alpha_2", "alpha_3").to_numpy()
			g95 = PSpline.from_run(run).g(np.array(DIFFICULTY_Y))
			value = (g95 - fit["beta"].to_numpy()) / np.linalg.norm(alpha, axis=1)
			d.append(np.where(fit["sigma"].to_numpy() < COLLAPSED_SIGMA, np.nan, value))
		diffs.append(d[0] - d[1])
	diffs = np.array(diffs)
	collapsed = np.isnan(diffs).sum(axis=0)
	kept = len(halves) - collapsed
	squared = np.nansum(diffs**2, axis=0) / np.maximum(kept, 1)

	return pl.DataFrame(
		{
			"item_idx": items["item_idx"],
			"split_half_sq": pl.Series(np.where(kept > 0, squared, np.nan)).fill_nan(None),
			"split_half_collapsed": collapsed,
		}
	)


def count_errors(items: pl.DataFrame) -> pl.DataFrame:
	"""The calibrated d's error by response count: RMS of the split-half difference, halved for
	the full fit (error variance proportional to 1 / persons)."""
	return (
		items.group_by("count_bin")
		.agg(
			pl.len().alias("items"),
			pl.col("n_cells").median().alias("median_responses"),
			(pl.col("split_half_collapsed") > 0).sum().alias("items_collapsed"),
			pl.col("split_half_sq").mean().sqrt().alias("rms_split_half"),
		)
		.with_columns((pl.col("rms_split_half") / 2).alias("calibrated_error"))
		.with_columns(pl.col("count_bin").replace_strict(COUNT_LABELS, range(6)).alias("order"))
		.sort("order")
		.drop("order")
	)


# --- examples --------------------------------------------------------------------------------


def key_examples(nm: pl.DataFrame) -> pl.DataFrame:
	"""Per key, within the model-d band among NM items with >= 50 responses and SR >= 3: the
	closest (|r| smallest), over (r largest) and under (r smallest) item, ties by item_idx."""
	band = _band(nm)
	picks = []
	for keys in KEYS:
		pool = band.filter(pl.col("keys") == keys)
		if pool.is_empty():
			continue
		size = pl.lit(pool.height).alias("band_items")
		r = pl.col("residual")
		picks += [
			pool.sort(r.abs(), "item_idx")
			.head(1)
			.with_columns(pl.lit("closest").alias("kind"), size),
			pool.sort(r, "item_idx", descending=[True, False])
			.head(1)
			.with_columns(pl.lit("over").alias("kind"), size),
			pool.sort(r, "item_idx").head(1).with_columns(pl.lit("under").alias("kind"), size),
		]

	return pl.concat(picks)


def _band(nm: pl.DataFrame, min_responses: int = EXAMPLE_MIN_RESPONSES) -> pl.DataFrame:
	return nm.filter(
		(pl.col("n_cells") >= min_responses)
		& (pl.col("star_rating") >= BAND_MIN_SR)
		& pl.col("d_model").is_between(*BAND)
	)


def band_correlations(nm: pl.DataFrame) -> pl.DataFrame:
	"""Correlation of the residual with chart statistics standardized within key, over the band
	at >= 50 and >= 100 responses."""
	records = []
	for min_responses in (EXAMPLE_MIN_RESPONSES, 100):
		band = _band(nm, min_responses).with_columns(
			((pl.col(s) - pl.col(s).mean().over("keys")) / pl.col(s).std().over("keys")).alias(s)
			for s in CORRELATION_STATS
		)
		for stat in CORRELATION_STATS:
			ok = band.filter(pl.col(stat).is_finite())
			records.append(
				{
					"min_responses": min_responses,
					"items": ok.height,
					"stat": stat,
					"correlation": float(np.corrcoef(ok["residual"], ok[stat])[0, 1]),
				}
			)

	return pl.DataFrame(records)


# --- long notes and SR ------------------------------------------------------------------------


def sr_scale(
	nm: pl.DataFrame, min_responses: int = EXAMPLE_MIN_RESPONSES, form: str = "quadratic"
) -> pl.DataFrame:
	"""SR moved onto the d scale per key, fitted on NM non-LN items with enough responses. The fit
	uses the same valid responses, which favors SR."""
	frames = []
	for keys in KEYS:
		group = nm.filter(pl.col("keys") == keys)
		fit = group.filter(
			(pl.col("n_cells") >= min_responses) & (pl.col("hold_ratio") < LN_FIT_MAX)
		)
		if fit.height < 10:
			continue
		sr, d = fit["star_rating"].to_numpy(), fit["d_calibrated"].to_numpy()
		x = group["star_rating"].to_numpy()
		if form == "isotonic":
			order = np.argsort(sr, kind="stable")
			fitted = isotonic_regression(d[order]).x
			mapped = np.interp(x, sr[order], fitted)
		else:
			degree = 2 if form == "quadratic" else 1
			mapped = np.polyval(np.polyfit(sr, d, degree), x)
		frames.append(group.with_columns(pl.Series("d_sr", mapped)))

	return pl.concat(frames).with_columns(
		(pl.col("d_sr") - pl.col("d_calibrated")).alias("residual_sr"),
		(pl.col("d_summary_stats") - pl.col("d_calibrated")).alias("residual_summary_stats"),
		_binned("hold_ratio", LN_EDGES, LN_LABELS).alias("ln_bin"),
	)


def ln_table(scaled: pl.DataFrame) -> pl.DataFrame:
	"""Bias (mean residual) and RMS of SR, the model and the summary-statistics baseline per LN
	bin, per key and over 4-7K, at >= 20 and >= 50 responses, with a mapset jackknife SE of each
	bias."""
	records = []
	for min_responses in (20, EXAMPLE_MIN_RESPONSES):
		thick = scaled.filter(pl.col("n_cells") >= min_responses)
		groups = [(str(k), thick.filter(pl.col("keys") == k)) for k in KEYS]
		groups.append(("4-7K", thick.filter(pl.col("keys") <= 7)))
		for keys, group in groups:
			for ln_bin in LN_LABELS:
				cell = group.filter(pl.col("ln_bin") == ln_bin)
				if cell.is_empty():
					continue
				record = {
					"min_responses": min_responses,
					"keys": keys,
					"ln_bin": ln_bin,
					"items": cell.height,
				}
				for name, col in (
					("sr", "residual_sr"),
					("model", "residual"),
					("summary_stats", "residual_summary_stats"),
				):
					r = cell[col].to_numpy()
					record[f"bias_{name}"] = float(r.mean())
					record[f"se_{name}"] = _jackknife_mean(r, cell["beatmapset_id"].to_numpy())
					record[f"rms_{name}"] = float(np.sqrt((r**2).mean()))
				records.append(record)

	return pl.DataFrame(records)


def _jackknife_mean(values: np.ndarray, groups: np.ndarray) -> float:
	ids = np.unique(groups)
	if ids.size < 2:
		return float("nan")
	reps = np.array([values[groups != g].mean() for g in ids])
	return float(np.sqrt((ids.size - 1) / ids.size * ((reps - reps.mean()) ** 2).sum()))


def ln_sensitivity_table(nm: pl.DataFrame) -> pl.DataFrame:
	"""SR bias per LN bin over 4-7K at >= 20 responses under other SR maps: fit on >= 100
	responses, linear, and isotonic."""
	records = []
	for label, min_responses, form in (
		("quadratic, fit >= 50", EXAMPLE_MIN_RESPONSES, "quadratic"),
		("quadratic, fit >= 100", 100, "quadratic"),
		("linear, fit >= 50", EXAMPLE_MIN_RESPONSES, "linear"),
		("isotonic, fit >= 50", EXAMPLE_MIN_RESPONSES, "isotonic"),
	):
		scaled = sr_scale(nm, min_responses, form).filter(
			(pl.col("n_cells") >= 20) & (pl.col("keys") <= 7)
		)
		for ln_bin in LN_LABELS:
			cell = scaled.filter(pl.col("ln_bin") == ln_bin)
			r = cell["residual_sr"].to_numpy()
			records.append(
				{
					"map": label,
					"ln_bin": ln_bin,
					"items": cell.height,
					"bias_sr": float(r.mean()),
					"se_sr": _jackknife_mean(r, cell["beatmapset_id"].to_numpy()),
					"rms_sr": float(np.sqrt((r**2).mean())),
				}
			)

	return pl.DataFrame(records)


def train_ln_share(cfg: DictConfig, posterior: Posterior) -> pl.DataFrame:
	"""Share of train items and responses with LN ratio >= 50% and >= 70%, with and without
	SR >= 4."""
	split_dir = Path(cfg.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
	table = load_items(posterior, split_dir, Path(cfg.charts_root), ("train",)).table
	counts = (
		posterior.cells.filter(pl.col("part") == "train")
		.group_by("item_idx")
		.agg(pl.len().alias("n_cells"))
	)
	table = (
		table.join(counts, on="item_idx", how="left")
		.with_columns(pl.col("n_cells").fill_null(0))
		.join(
			chart_table(Path(cfg.charts_root), table, labels=False).select(
				"item_idx", "hold_ratio"
			),
			on="item_idx",
		)
		.join(star_ratings(cfg, table["beatmap_id"]), on="beatmap_id", how="left")
	)
	total_items, total_responses = table.height, int(table["n_cells"].sum())
	records = []
	for threshold in TRAIN_LN:
		for min_sr in (None, TRAIN_LN_SR):
			sel = table.filter(pl.col("hold_ratio") >= threshold)
			if min_sr is not None:
				sel = sel.filter(pl.col("star_rating") >= min_sr)
			records.append(
				{
					"ln_at_least": threshold,
					"sr_at_least": min_sr,
					"items": sel.height,
					"item_share": sel.height / total_items,
					"responses": int(sel["n_cells"].sum()),
					"response_share": int(sel["n_cells"].sum()) / total_responses,
				}
			)

	return pl.DataFrame(records)


# --- hardest charts and easy charts ----------------------------------------------------------


def hard_tables(items: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
	"""Items with SR >= 7 (SR is the NM value, so HT/DT rows are marked by rate_group): those with
	>= 50 responses, and the counts by response bin."""
	hard = items.filter(pl.col("star_rating") >= HARD_SR)
	counts = (
		hard.group_by("count_bin", "rate_group")
		.agg(pl.len().alias("items"))
		.sort("count_bin", "rate_group")
	)
	return hard.filter(pl.col("n_cells") >= EXAMPLE_MIN_RESPONSES).sort(
		"star_rating", descending=True
	), counts


def compression_table(
	nm: pl.DataFrame,
	cells: pl.DataFrame,
	posterior: Posterior,
	items: pl.DataFrame,
	params: dict[str, list[dict[str, np.ndarray]]],
) -> pl.DataFrame:
	"""Per key and SR bin (NM, >= 20 responses): the calibrated d's spread, and the responders'
	ability along each item's calibrated alpha direction (persons with train responses), as the
	mean over items of the responders' mean and 75th percentile."""
	alpha = params["calibrated"][0]["alpha"]
	unit = alpha / np.linalg.norm(alpha, axis=1, keepdims=True)
	position = {item: k for k, item in enumerate(items["item_idx"].to_list())}
	in_t = posterior.cells.filter(pl.col("in_t"))["person_idx"].unique()
	held = cells.filter(pl.col("person_idx").is_in(in_t.implode()))
	persons = dict(held.group_by("item_idx").agg(pl.col("person_idx")).iter_rows())

	scored = nm.filter(pl.col("n_cells") >= 20)
	mean_ability, q75_ability = [], []
	for item in scored["item_idx"].to_list():
		projection = posterior.mu[np.array(persons.get(item, []), dtype=int)] @ unit[position[item]]
		mean_ability.append(float(projection.mean()) if projection.size else float("nan"))
		q75_ability.append(
			float(np.quantile(projection, 0.75)) if projection.size else float("nan")
		)

	return (
		scored.with_columns(
			pl.Series("responder_mean", mean_ability),
			pl.Series("responder_q75", q75_ability),
			_binned("star_rating", SR_BINS, SR_LABELS).alias("sr_bin"),
		)
		.group_by("keys", "sr_bin")
		.agg(
			pl.len().alias("items"),
			pl.col("d_calibrated").mean().alias("d_mean"),
			pl.col("d_calibrated").quantile(0.25).alias("d_q25"),
			pl.col("d_calibrated").quantile(0.75).alias("d_q75"),
			pl.col("d_model").mean().alias("d_model_mean"),
			pl.col("responder_mean").mean().alias("responder_mean"),
			pl.col("responder_q75").mean().alias("responder_q75"),
		)
		.with_columns(pl.col("sr_bin").replace_strict(SR_LABELS, range(6)).alias("order"))
		.sort("keys", "order")
		.drop("order")
	)


def perfect_table(nm: pl.DataFrame, cells: pl.DataFrame) -> pl.DataFrame:
	"""NM items with >= 50 responses grouped by their share of responses >= 0.95: |residual| and the
	split-half d difference."""
	share = cells.group_by("item_idx").agg(
		(pl.col("x") >= DIFFICULTY_Y).mean().alias("share_095"),
		(pl.col("x") == 1.0).mean().alias("share_1"),
	)
	thick = nm.filter(pl.col("n_cells") >= EXAMPLE_MIN_RESPONSES).join(share, on="item_idx")
	return (
		thick.with_columns(_binned("share_095", PERFECT_EDGES, PERFECT_LABELS).alias("share_bin"))
		.group_by("share_bin")
		.agg(
			pl.len().alias("items"),
			pl.col("d_calibrated").mean().alias("mean_d_calibrated"),
			pl.col("residual").abs().mean().alias("mean_abs_residual"),
			(pl.col("residual") ** 2).mean().sqrt().alias("rms_residual"),
			pl.col("split_half_sq").mean().sqrt().alias("rms_split_half"),
		)
		.with_columns(pl.col("share_bin").replace_strict(PERFECT_LABELS, range(4)).alias("order"))
		.sort("order")
		.drop("order")
	)


# --- person bins ------------------------------------------------------------------------------


def response_grid(transform: PSpline) -> tuple[np.ndarray, np.ndarray]:
	body = np.linspace(0.0, 0.9, GRID_BODY)
	tail = 1.0 - np.geomspace(0.1, 1e-7, GRID_TAIL)[1:]
	u = np.concatenate([body, tail, [1.0]])
	return u, transform.g(u)


def predicted_mean(
	p: dict[str, np.ndarray],
	pos: int,
	mu: np.ndarray,
	cov: np.ndarray,
	grid: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
	"""Predictive mean accuracy of each person (rows of mu, cov) on item `pos`: E[Y] = int (1 - F),
	F(u) = Phi((G(u) - m) / s) with the censored point masses at 0 and 1."""
	u, gu = grid
	alpha = p["alpha"][pos]
	m = mu @ alpha + p["beta"][pos]
	s = np.sqrt(p["sigma"][pos] ** 2 + np.maximum(np.einsum("d,nde,e->n", alpha, cov, alpha), 0.0))
	f = special.ndtr((gu[None, :] - m[:, None]) / s[:, None])
	return np.trapezoid(1.0 - f, u, axis=1)


def person_bins(
	chosen: Sequence[int],
	items: pl.DataFrame,
	cells: pl.DataFrame,
	posterior: Posterior,
	params: dict[str, list[dict[str, np.ndarray]]],
	grid: tuple[np.ndarray, np.ndarray],
) -> pl.DataFrame:
	"""Observed and predicted mean accuracy over five person bins along each chosen item's
	calibrated alpha direction (persons with train responses; ties by person_idx)."""
	in_t = posterior.cells.filter(pl.col("in_t"))["person_idx"].unique()
	order = items["item_idx"].to_list()
	records = []
	for item in sorted(chosen):
		pos = order.index(item)
		on_item = cells.filter(pl.col("item_idx") == item)
		known = on_item.filter(pl.col("person_idx").is_in(in_t.implode()))
		person = known["person_idx"].to_numpy()
		mu, cov = posterior.mu[person], posterior.cov[person]
		direction = params["calibrated"][0]["alpha"][pos]
		projection = mu @ (direction / np.linalg.norm(direction))
		model = np.mean([predicted_mean(p, pos, mu, cov, grid) for p in params["model"]], axis=0)
		calibrated = predicted_mean(params["calibrated"][0], pos, mu, cov, grid)
		x = known["x"].to_numpy()
		ranks = np.lexsort((person, projection))
		for b, members in enumerate(np.array_split(ranks, PERSON_BINS)):
			records.append(
				{
					"item_idx": item,
					"bin": b + 1,
					"responses": int(members.size),
					"ability_along_alpha": float(projection[members].mean()),
					"observed": float(x[members].mean()),
					"predicted_model": float(model[members].mean()),
					"predicted_calibrated": float(calibrated[members].mean()),
					"outside_t": on_item.height - known.height,
				}
			)

	return pl.DataFrame(records)


if __name__ == "__main__":
	typer.run(main)
