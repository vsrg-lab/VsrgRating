"""Train a chart model on the train items under a fixed person posterior.

uv run --env-file .env scripts/train_chart_model.py +experiment=keys4to8_scratch fit.lr=3e-4
uv run --env-file .env scripts/train_chart_model.py +experiment=keys4to8_scratch fit.lr=1e-4 \
	model.pretrained=runs/pretrain_all/mlm_load-L6-seed20261127/branch_1.pt
uv run --env-file .env scripts/train_chart_model.py +experiment=keys4to8_stats
"""

import hashlib
import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import torch
import typer
from omegaconf import DictConfig
from urc_converter import Chart, scale_rate

from vsrgrating.config import compose_config
from vsrgrating.data import RATE_GROUP_RATES
from vsrgrating.encoder.inputs import (
	STATS_FEATURES,
	ChartTokens,
	PatchChart,
	chart_inputs,
	chart_stats,
	mirror,
	tokenize,
)
from vsrgrating.encoder.network import (
	CellTensors,
	ChartEncoder,
	ChartInputs,
	ChartItemModel,
	EncoderConfig,
	FitConfig,
	ItemHead,
	ItemInit,
	ItemOutput,
	Posterior,
	Scaler,
	StatsModel,
	TrainData,
	VectorScaler,
	cell_tensors,
	fit,
	fit_stats,
	load_chart,
	load_items,
	load_posterior,
	predict,
	write_item_params,
)
from vsrgrating.tracking import check_new, run_output, write_metrics

PARTS = ("train", "dev")
# osu!mania narrows every window but the first by 3 ms per OD point.
OD_STEP_MS = 3.0
SUBSET_SALT = "vsrgrating-label-scarcity-2026-12-11"

type Record = tuple[dict[str, str], dict[str, float], dict[str, list[float]]]


@dataclass(frozen=True)
class Part:
	"""One part: its row positions in the item table, those rows, and their cells."""

	rows: np.ndarray
	table: pl.DataFrame
	cells: CellTensors

	@property
	def keys(self) -> pl.DataFrame:
		"""The column naming its items in the tables written for it."""
		return self.table.select("item_idx")


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("train_chart_model", overrides)
	if not 0.0 < cfg.subset.fraction <= 1.0:
		raise ValueError(f"subset.fraction must be in (0, 1], got {cfg.subset.fraction}")
	label = run_label(cfg)
	check_new(cfg, label)

	device = torch.device("cuda")

	posterior = load_posterior(Path(cfg.posterior_run))
	split_dir = Path(cfg.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
	items = load_items(posterior, split_dir, Path(cfg.charts_root), PARTS)
	table = exclude_items(
		train_subset(items.table, cfg.subset.fraction, cfg.subset.draw), cfg.subset.exclude_items
	)
	charts, split_chords = read_charts(Path(cfg.charts_root), table)
	tokens = [tokenize(chart) for chart in charts]

	train = part_of(posterior, table, "train", device)
	dev = part_of(posterior, table, "dev", device)

	tags = {
		**posterior.tags,
		"chart_index": items.chart_index,
		"model_kind": str(cfg.model.kind),
		"device": torch.cuda.get_device_name(device),
		"subset_fraction": str(cfg.subset.fraction),
		"subset_draw": str(cfg.subset.draw),
		"subset_exclude": str(cfg.subset.exclude_items),
		"subset_mapsets": str(train.table["beatmapset_id"].n_unique()),
		"subset_items": str(train.table.height),
		"subset_cells": str(train.cells.n_cells),
	}

	with run_output(cfg, overrides, label) as out:
		start = time.perf_counter()

		if cfg.model.kind == "encoder":
			start_tags, metrics, series = train_encoder(
				cfg, out, posterior, train, dev, charts, tokens
			)
		else:
			start_tags, metrics, series = train_stats(cfg, out, posterior, train, dev, tokens)

		metrics |= {
			"collisions": float(sum(t.collisions for t in tokens)),
			"split_chords": float(split_chords),
			"runtime_s": time.perf_counter() - start,
		}
		write_metrics(out, tags | start_tags, metrics, series)


def run_label(cfg: DictConfig) -> str:
	if cfg.subset.fraction == 1.0:
		return model_label(cfg)

	return f"{model_label(cfg)}-f{cfg.subset.fraction:g}-d{cfg.subset.draw}"


def model_label(cfg: DictConfig) -> str:
	match cfg.model.kind:
		case "encoder":
			label = f"lr{cfg.fit.lr:g}-seed{cfg.fit.seed}"
			if cfg.model.pretrained is None:
				return label

			checkpoint = Path(cfg.model.pretrained)
			frac = checkpoint.stem.removeprefix("branch_")

			return f"pre-{checkpoint.parent.name}-{frac}-{label}"

		case "stats":
			if cfg.model.pretrained is not None or cfg.scaler is not None:
				raise ValueError("model.pretrained and scaler apply to the encoder only")

			return "lbfgs"

	raise ValueError(f"model.kind must be encoder or stats, got {cfg.model.kind!r}")


def read_charts(charts_root: Path, table: pl.DataFrame) -> tuple[list[Chart], int]:
	"""Every item's chart as played, and the chords the rate changes split."""
	charts, split = [], 0

	for row in table.iter_rows(named=True):
		chart, chords = load_chart(charts_root, row)
		charts.append(chart)

		split += chords

	return charts, split


def part_of(posterior: Posterior, table: pl.DataFrame, part: str, device: torch.device) -> Part:
	rows = np.flatnonzero(table["part"].to_numpy() == part)
	return Part(
		rows, table[rows], cell_tensors(posterior, table["item_idx"].to_numpy()[rows], device)
	)


def train_subset(table: pl.DataFrame, fraction: float, draw: int) -> pl.DataFrame:
	"""`table` keeping a `fraction` of each stratum's train mapsets, drawn by `draw`."""
	if not 0.0 < fraction <= 1.0:
		raise ValueError(f"fraction must be in (0, 1], got {fraction}")
	if fraction == 1.0:
		return table

	set_keys: dict[int, set[int]] = {}
	for set_id, keys in (
		table.filter(pl.col("part") == "train").select("beatmapset_id", "keys").iter_rows()
	):
		set_keys.setdefault(set_id, set()).add(keys)

	# A mapset with several key modes counts in its rarest one, as in the mapset split.
	sets_with_key = Counter(key for found in set_keys.values() for key in found)
	strata: dict[int, list[int]] = {}
	for set_id, found in set_keys.items():
		stratum = min(found, key=lambda key: (sets_with_key[key], key))
		strata.setdefault(stratum, []).append(set_id)

	chosen: list[int] = []
	for members in strata.values():
		members.sort(key=lambda set_id: _subset_order(set_id, draw))
		chosen += members[: math.ceil(fraction * len(members))]

	return table.filter((pl.col("part") != "train") | pl.col("beatmapset_id").is_in(chosen))


def exclude_items(table: pl.DataFrame, path: str | None) -> pl.DataFrame:
	"""`table` without the items listed in the `item_idx` column of the parquet at `path`."""
	if path is None:
		return table

	excluded = pl.read_parquet(path)["item_idx"]
	return table.filter(~pl.col("item_idx").is_in(excluded.implode()))


def _subset_order(set_id: int, draw: int) -> str:
	return hashlib.blake2b(f"{SUBSET_SALT}:{draw}:{set_id}".encode(), digest_size=8).hexdigest()


def train_encoder(
	cfg: DictConfig,
	out: Path,
	posterior: Posterior,
	train: Part,
	dev: Part,
	charts: list[Chart],
	tokens: list[ChartTokens],
) -> Record:
	torch.manual_seed(cfg.fit.seed)
	device = train.cells.x.device

	patched = EncoderConfig(**cfg.model.encoder).patched
	inputs = chart_inputs(charts, tokens, patched)
	flipped = [mirror(chart) for chart in charts]
	mirrored = chart_inputs(flipped, [tokenize(chart) for chart in flipped], patched)
	scaler, config, weights = encoder_start(cfg, [inputs[i] for i in train.rows])

	encoder = ChartEncoder(config)
	if weights is not None:
		encoder.load_state_dict(weights)

	init = item_init(posterior)
	model = ChartItemModel(encoder, ItemHead(encoder.width, init)).to(device)

	fit_config = FitConfig(**{k: v for k, v in cfg.fit.items() if k != "keep_epochs"})
	mu = torch.as_tensor(posterior.mu, device=device)
	cov = torch.as_tensor(posterior.cov, device=device)

	train_data = TrainData(
		[inputs[i] for i in train.rows], [mirrored[i] for i in train.rows], train.cells, mu, cov
	)
	dev_data = TrainData([inputs[i] for i in dev.rows], None, dev.cells, mu, cov)

	def on_epoch(epoch: int, record: dict[str, float], dev_out: ItemOutput) -> None:
		print(
			f"epoch {epoch}: train {record['train_loss']:.5f},"
			f" dev {record['dev_loss']:.5f}, clipped {record['clipped']:.2f}",
			flush=True,
		)

		if cfg.fit.keep_epochs:
			(out / "epochs").mkdir(exist_ok=True)
			write_item_params(out / "epochs" / f"items_dev_{epoch}.parquet", dev.keys, dev_out)

	result = fit(model, train_data, dev_data, scaler, fit_config, on_epoch)

	budget = fit_config.token_budget
	predicted = predict(model, dev_data.inputs, scaler, budget)

	write_item_params(
		out / "items_train.parquet", train.keys, predict(model, train_data.inputs, scaler, budget)
	)
	write_item_params(out / "items_dev.parquet", dev.keys, predicted)

	dev_charts, dev_tokens = [charts[i] for i in dev.rows], [tokens[i] for i in dev.rows]
	variants = {
		"unknown_judgment": predict(model, dev_data.inputs, scaler, budget, judgment_unknown=True),
		"mirrored": predict(model, [mirrored[i] for i in dev.rows], scaler, budget),
		"od_minus": predict(model, shifted_od(dev_charts, dev_tokens, -1, patched), scaler, budget),
		"od_plus": predict(model, shifted_od(dev_charts, dev_tokens, 1, patched), scaler, budget),
	}
	checks: dict[str, float] = {}

	for name, variant in variants.items():
		write_item_params(out / f"items_dev_{name}.parquet", dev.keys, variant)
		checks |= differences(name, variant, predicted)

	checks |= dev_rates(out, model, scaler, budget, dev, dev_charts)
	torch.save(
		{
			"model": model.state_dict(),
			"encoder": asdict(config),
			"init": asdict(init),
			"scaler": asdict(scaler),
		},
		out / "model.pt",
	)

	best = next(h for h in result.history if h["epoch"] == result.best_epoch)
	metrics = {
		"parameters": float(sum(p.numel() for p in model.parameters())),
		"best_epoch": float(result.best_epoch),
		"epochs": float(int(result.history[-1]["epoch"]) + 1),
		"dev_loss": best["dev_loss"],
		**checks,
	}
	series = {name: [h[name] for h in result.history] for name in result.history[0]}
	tags = {
		"pretrained": str(cfg.model.pretrained),
		"scaler": str(cfg.scaler),
		"scaler_digest": scaler.digest(),
		"updates": str(result.updates),
	}

	return tags, metrics, series


def encoder_start(
	cfg: DictConfig, train_inputs: Sequence[ChartInputs]
) -> tuple[Scaler, EncoderConfig, dict[str, torch.Tensor] | None]:
	"""The input scaler, the encoder's config and its pretrained weights, if any."""
	config = EncoderConfig(**cfg.model.encoder)
	given = None
	if cfg.scaler is not None:
		given = Scaler.from_dict(torch.load(cfg.scaler, weights_only=True))

	if cfg.model.pretrained is None:
		if given is not None:
			return given, config, None
		if config.patched:
			raise ValueError(f"{config.input_format} needs scaler=<scaler.pt of a corpus>")

		events = [chart for chart in train_inputs if not isinstance(chart, PatchChart)]
		return Scaler.fit(x for chart in events for x in chart), config, None

	checkpoint = torch.load(cfg.model.pretrained, weights_only=True)
	pretrained = EncoderConfig(**checkpoint["config"])
	scaler = Scaler.from_dict(checkpoint["scaler"])

	if pretrained.input_format != config.input_format:
		raise ValueError(
			f"{cfg.model.pretrained} reads {pretrained.input_format}, not {config.input_format}"
		)

	if given is not None and given.digest() != scaler.digest():
		raise ValueError(
			f"{cfg.scaler} is not the scaler {cfg.model.pretrained} was pretrained with"
		)

	return scaler, pretrained, checkpoint["encoder"]


def train_stats(
	cfg: DictConfig,
	out: Path,
	posterior: Posterior,
	train: Part,
	dev: Part,
	tokens: list[ChartTokens],
) -> Record:
	device = train.cells.x.device

	rows = np.stack([chart_stats(t) for t in tokens])
	scaler = VectorScaler.fit(rows[train.rows])
	x = torch.as_tensor(scaler.apply(rows), dtype=torch.float64, device=device)

	init = item_init(posterior)
	model = StatsModel(len(STATS_FEATURES), init).double().to(device)
	result = fit_stats(
		model,
		x[train.rows],
		train.cells,
		x[dev.rows],
		torch.as_tensor(posterior.mu, device=device),
		torch.as_tensor(posterior.cov, device=device),
		max_iter=cfg.stats.max_iter,
		rtol=cfg.stats.rtol,
	)

	write_item_params(out / "items_train.parquet", train.keys, result.train)
	write_item_params(out / "items_dev.parquet", dev.keys, result.dev)
	torch.save(
		{"model": model.state_dict(), "init": asdict(init), "scaler": asdict(scaler)},
		out / "model.pt",
	)

	metrics = {
		"converged": float(result.converged),
		"evaluations": float(len(result.losses)),
		"train_loss": result.losses[-1],
	}

	return {}, metrics, {"loss": result.losses}


def item_init(posterior: Posterior) -> ItemInit:
	"""The componentwise median of the T items' fitted parameters (sigma on the log scale)."""
	psi = posterior.psi_t
	a1, a2, a3, beta = (
		float(np.median(psi[name].to_numpy())) for name in ("alpha_1", "alpha_2", "alpha_3", "beta")
	)

	return ItemInit((a1, a2, a3), beta, float(np.median(np.log(psi["sigma"].to_numpy()))))


def shifted_od(
	charts: list[Chart], tokens: list[ChartTokens], points: int, patched: bool
) -> Sequence[ChartInputs]:
	"""Inputs of `charts` with an osu!mania judgment `points` OD higher (narrower windows)."""
	shifted = []

	for t in tokens:
		if t.judgment is not None:
			windows = t.judgment[:, 0].copy()
			windows[1:] -= OD_STEP_MS * points

			judgment = np.column_stack([np.maximum.accumulate(windows), t.judgment[:, 1]])
			t = replace(t, judgment=judgment)

		shifted.append(t)

	return chart_inputs(charts, shifted, patched)


def dev_rates(
	out: Path, model: ChartItemModel, scaler: Scaler, budget: int, dev: Part, charts: list[Chart]
) -> dict[str, float]:
	"""Every dev NM beatmap at every rate group, written to dev_rates.parquet."""
	beatmaps = dev.table["beatmap_id"].to_numpy()
	keys, played = [], []

	for k in np.flatnonzero(dev.table["rate_group"].to_numpy() == "NM"):
		chart = charts[k]

		for group, rate in RATE_GROUP_RATES.items():
			keys.append((int(beatmaps[k]), group))
			played.append(chart if rate == 1.0 else scale_rate(chart, rate).chart)

	inputs = chart_inputs(played, [tokenize(c) for c in played], model.encoder.config.patched)
	predicted = predict(model, inputs, scaler, budget)
	table = pl.DataFrame(keys, schema=["beatmap_id", "rate_group"], orient="row")
	write_item_params(out / "dev_rates.parquet", table, predicted)

	return {"dev_rates_finite": float(predicted.finite())}


def differences(name: str, variant: ItemOutput, base: ItemOutput) -> dict[str, float]:
	"""Whether `variant` is finite, and its largest and mean absolute gap to `base` per output."""
	record = {f"{name}_finite": float(variant.finite())}
	gaps = {
		"alpha": variant.alpha - base.alpha,
		"beta": variant.beta - base.beta,
		"log_sigma": variant.sigma.log() - base.sigma.log(),
	}

	for part, gap in gaps.items():
		record[f"{name}_{part}_max_gap"] = float(gap.abs().max())
		record[f"{name}_{part}_mean_gap"] = float(gap.abs().mean())

	return record


if __name__ == "__main__":
	typer.run(main)
