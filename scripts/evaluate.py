"""Compare finished fits on held-out persons: KL reduction, MAE and item difficulty.

uv run scripts/evaluate.py +experiment=core300_family
"""

from pathlib import Path
from typing import Annotated

import jax
import numpy as np
import polars as pl
import typer
from omegaconf import DictConfig

from vsrgrating.config import compose_config
from vsrgrating.criteria import readouts
from vsrgrating.criteria.personal_order import halves
from vsrgrating.data import Split, load_split, locate_dataset, subset
from vsrgrating.evaluation import (
	Fitted,
	cell_predictive,
	load_run,
	locate_run,
	median_response,
	per_response,
	person_posterior,
	shape,
)
from vsrgrating.irt.cnrm import model as cnrm
from vsrgrating.tracking import run_output, write_metrics

THRESHOLDS = {
	"acc": (0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999),
	"score": (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999),
}
DIFFICULTY_Y = {"acc": 0.95, "score": 0.85}
COLLAPSED_SIGMA = 0.002
HALVES_SEED = 20261223


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("evaluate", overrides)
	jax.config.update("jax_enable_x64", True)

	if cfg.reference not in cfg.runs:
		raise ValueError(f"reference {cfg.reference!r} is not one of {list(cfg.runs)}")

	dataset = locate_dataset(Path(cfg.dataset_root), cfg.dataset.name)
	fits = {response: load_fits(cfg, response, dataset.name) for response in cfg.responses}

	if cfg.predictive and any(r.model.dims > 1 for runs in fits.values() for r in runs):
		raise ValueError("the predictive checks are one-dimensional: pass predictive=false")

	keys = pl.read_parquet(dataset / "items.parquet").sort("item_idx")["keys"].to_numpy()

	for response, runs in fits.items():
		train = load_split(dataset, response, "train")
		test = load_split(dataset, response, "test")
		judged = judged_cells(test, train, cfg.min_train_responses)

		with run_output(cfg, overrides, response) as out:
			table = heldout(runs, cfg.reference, judged)
			table = table.join(
				accuracy(runs, cfg.reference, judged), on="run", maintain_order="left"
			)
			readable = np.bincount(train.item, minlength=train.n_items) >= (
				cfg.min_train_responses or 1
			)
			order = difficulty_order(runs, cfg.reference, readable, DIFFICULTY_Y[response])
			table = table.join(order, on="run", maintain_order="left")
			tables = {"heldout": table}
			tables["heldout_breakdown"] = breakdown(runs, cfg.reference, judged, keys)

			if judged is not test:
				tables["heldout_all"] = heldout(runs, cfg.reference, test)

			if cfg.predictive:
				tables |= predictive(runs, cfg.reference, train, THRESHOLDS[response])

			for name, table in tables.items():
				table.write_csv(out / f"{name}.csv")

			tags = {
				"response": response,
				"dataset_hash": test.dataset_hash,
				"reference": cfg.reference,
			}
			write_metrics(out, tags, heldout_metrics(tables["heldout"]), {})


def load_fits(cfg: DictConfig, response: str, dataset_hash: str) -> list[Fitted]:
	"""Every fit named in `runs`; a missing fit or one on another dataset fails here."""
	root = Path(cfg.runs_root)
	return [
		load_run(label, locate_run(root, experiment, response, dataset_hash))
		for label, experiment in cfg.runs.items()
	]


def judged_cells(test: Split, train: Split, min_train_responses: int | None) -> Split:
	if min_train_responses is None:
		return test

	counts = np.bincount(train.item, minlength=test.n_items)
	return subset(test, counts[test.item] >= min_train_responses)


def heldout(runs: list[Fitted], reference: str, test: Split) -> pl.DataFrame:
	"""Per response, how much closer each fit is to the true response distribution in KL."""
	# The true distribution's entropy cancels in a difference of held-out log likelihoods, so its
	# expectation is KL(truth || other) - KL(truth || run); neither KL alone is known.
	ll = {r.name: person_posterior(r, test).log_marginal for r in runs}
	counts = np.bincount(test.person, minlength=test.n_persons)
	rows = []

	for previous, r in zip([runs[0], *runs], runs, strict=False):
		reduction, se = per_response(ll[reference], ll[r.name], counts)
		step, step_se = per_response(ll[previous.name], ll[r.name], counts)

		rows.append(
			{
				"run": r.name,
				"estimator": r.kind,
				"kl_reduction": reduction,
				"se": se,
				"kl_reduction_step": step,
				"step_se": step_se,
			}
		)

	return pl.DataFrame(rows)


def accuracy(runs: list[Fitted], reference: str, test: Split) -> pl.DataFrame:
	"""MAE of the median on each half of a person's responses, ability from the other half."""
	first, second = (subset(test, h) for h in halves(np.random.default_rng(HALVES_SEED), test))
	assert np.array_equal(first.person_idx, second.person_idx)

	counts = np.zeros(first.n_persons, dtype=np.int64)
	error = {r.name: np.zeros(first.n_persons) for r in runs}
	for known, cells in ((first, second), (second, first)):
		counts += np.bincount(cells.person, minlength=cells.n_persons)
		for r in runs:
			median = median_response(r, cells, person_posterior(r, known))
			miss = 100.0 * np.abs(median - cells.x)
			error[r.name] += np.bincount(cells.person, miss, cells.n_persons)

	rows = []
	for previous, r in zip([runs[0], *runs], runs, strict=False):
		diff, se = per_response(error[reference], error[r.name], counts)
		step, step_se = per_response(error[previous.name], error[r.name], counts)
		rows.append(
			{
				"run": r.name,
				"mae": float(error[r.name].sum() / counts.sum()),
				"mae_diff": diff,
				"mae_se": se,
				"mae_step": step,
				"mae_step_se": step_se,
				"mae_cells": int(counts.sum()),
				"mae_persons": first.n_persons,
			}
		)

	return pl.DataFrame(rows)


def difficulty_order(
	runs: list[Fitted], reference: str, readable: np.ndarray, y: float
) -> pl.DataFrame:
	"""Spearman of item difficulty with the reference and with the run listed before."""
	found = {r.name: readouts.of(r, (y,)) for r in runs}
	keep = readable & np.all([ok for _, ok in found.values()], axis=0)
	for r in runs:
		if isinstance(r.item, cnrm.ItemParams):
			keep &= np.asarray(r.item.sigma) >= COLLAPSED_SIGMA

	order = {}
	for name, (values, _) in found.items():
		key = next(k for k in values if k.startswith(("d(", "b50(")))
		order[name] = {"d": values[key]}

	names = list(order)
	return pl.DataFrame(
		[
			{
				"run": name,
				"d_spearman": readouts.agreement(order[reference], order[name], keep)["d"],
				"d_spearman_step": readouts.agreement(order[previous], order[name], keep)["d"],
				"d_items": int(keep.sum()),
			}
			for previous, name in zip([names[0], *names], names, strict=False)
		]
	)


def heldout_metrics(table: pl.DataFrame) -> dict[str, float]:
	return {
		f"{key}.{row['run']}": row[key]
		for row in table.iter_rows(named=True)
		for key in ("kl_reduction", "se", "mae", "d_spearman")
	}


def breakdown(runs: list[Fitted], reference: str, test: Split, keys: np.ndarray) -> pl.DataFrame:
	"""The KL reduction by key mode."""
	subsets = {"all": np.ones(test.x.size, dtype=bool)}
	subsets |= {f"{k}K": keys[test.item] == k for k in np.unique(keys[test.item])}

	ref = next(r for r in runs if r.name == reference)
	rows = []

	for label, mask in subsets.items():
		sub = subset(test, mask)
		base = person_posterior(ref, sub).log_marginal
		counts = np.bincount(sub.person, minlength=sub.n_persons)

		for r in runs:
			if r.name == reference:
				continue

			reduction, se = per_response(base, person_posterior(r, sub).log_marginal, counts)
			rows.append(
				{
					"cells": label,
					"n_cells": int(mask.sum()),
					"run": r.name,
					"kl_reduction": reduction,
					"se": se,
				}
			)

	return pl.DataFrame(rows)


def predictive(
	runs: list[Fitted], reference: str, train: Split, thresholds: tuple[float, ...]
) -> dict[str, pl.DataFrame]:
	"""Endpoint and threshold rates, PIT deciles, and the spread of u = 1 - x, on train cells."""
	preds, posts = {}, {}

	for r in runs:
		posts[r.name] = person_posterior(r, train)
		preds[r.name] = cell_predictive(r, train, posts[r.name], thresholds)

	x = train.x
	observed = {"run": "observed", "x=1": float((x == 1.0).mean())}
	observed |= {f"x<={t}": float((x <= t).mean()) for t in thresholds}
	rows = [observed]

	for name, p in preds.items():
		row = {"run": name, "x=1": float(p["p_one"].mean())}
		row |= {f"x<={t}": float(p[f"cdf_{t}"].mean()) for t in thresholds}
		rows.append(row)

	pit_rows = []
	for name, p in preds.items():
		pit = p["pit"].drop_nans().to_numpy()
		hist = np.histogram(pit, bins=10, range=(0.0, 1.0))[0] / pit.size
		pit_rows.append({"run": name, **{f"d{i + 1}": float(h) for i, h in enumerate(hist)}})

	tagged = shape.groups(preds[reference].select("item", "person", "x"), posts[reference].mean)
	grouped = shape.compare(tagged, preds)
	law, by_distance = shape.summary(grouped, list(preds))

	return {
		"ppc": pl.DataFrame(rows),
		"pit": pl.DataFrame(pit_rows),
		"cv_law": law,
		"cv_by_distance": by_distance.with_columns(pl.col("distance").cast(pl.String)),
	}


if __name__ == "__main__":
	typer.run(main)
