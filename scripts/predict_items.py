"""Predict the item parameters of one part with a trained chart model.

uv run --env-file .env scripts/predict_items.py name=keys4to8_items part=valid \
	model_run=runs/keys4to8_pretrained_full/pre-mlm_load-L6-seed20261127-1-lr0.0001-seed20261125
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import torch
import typer
from omegaconf import OmegaConf

from vsrgrating.config import compose_config
from vsrgrating.encoder.inputs import (
	STATS_FEATURES,
	ChartTokens,
	chart_stats,
	layout_input,
	layouts,
	tokenize,
)
from vsrgrating.encoder.network import (
	ChartEncoder,
	ChartItemModel,
	EncoderConfig,
	ItemHead,
	ItemInit,
	ItemOutput,
	Scaler,
	StatsModel,
	VectorScaler,
	load_chart,
	load_items,
	load_posterior,
	predict,
	write_item_params,
)
from vsrgrating.tracking import check_new, run_output, write_metrics


def main(overrides: Annotated[list[str] | None, typer.Argument()] = None) -> None:
	overrides = overrides or []
	cfg = compose_config("predict_items", overrides)
	model_run = Path(cfg.model_run)
	source = OmegaConf.load(model_run / "config.yaml")
	label = f"{model_run.parent.name}-{model_run.name}-{cfg.part}"
	check_new(cfg, label)

	device = torch.device("cuda")

	posterior = load_posterior(Path(source.posterior_run))
	split_dir = Path(source.split_root) / posterior.dataset_name / posterior.tags["dataset_hash"]
	items = load_items(posterior, split_dir, Path(source.charts_root), (str(cfg.part),))
	tokens = read_tokens(Path(source.charts_root), items.table)

	tags = {
		"model_run": str(model_run),
		"part": str(cfg.part),
		"chart_index": items.chart_index,
		"device": torch.cuda.get_device_name(device),
	}

	start = time.perf_counter()
	if source.model.kind == "stats":
		predicted = predict_stats(model_run, tokens, device)
	else:
		model, scaler = load_model(model_run, device)
		tags["scaler_digest"] = scaler.digest()
		charts = [[layout_input(t, m) for m in layouts(t.lanes)] for t in tokens]
		predicted = predict(model, charts, scaler, source.fit.token_budget)

	with run_output(cfg, overrides, label) as out:
		write_item_params(
			out / f"items_{cfg.part}.parquet", items.table.select("item_idx"), predicted
		)

		metrics = {
			"items": float(items.table.height),
			"finite": float(predicted.finite()),
			"sigma_min": float(predicted.sigma.min()),
			"runtime_s": time.perf_counter() - start,
		}
		write_metrics(out, tags, metrics, {})


def read_tokens(charts_root: Path, table: pl.DataFrame) -> list[ChartTokens]:
	"""Every item's chart as played."""
	return [tokenize(load_chart(charts_root, row)[0]) for row in table.iter_rows(named=True)]


def load_model(model_run: Path, device: torch.device) -> tuple[ChartItemModel, Scaler]:
	"""The chart model `train_chart_model.py` saved, with its input scaler."""
	# The scaler statistics are stored as numpy arrays, which weights_only loading refuses.
	saved = torch.load(model_run / "model.pt", weights_only=False)
	if "encoder" not in saved:
		raise ValueError(f"{model_run} holds no chart encoder")

	encoder = ChartEncoder(EncoderConfig(**saved["encoder"]))
	model = ChartItemModel(encoder, ItemHead(encoder.width, ItemInit(**saved["init"])))
	model.load_state_dict(saved["model"])

	return model.to(device), Scaler(**saved["scaler"])


def predict_stats(
	model_run: Path, tokens: Sequence[ChartTokens], device: torch.device
) -> ItemOutput:
	"""Item parameters from the summary-statistics baseline `train_chart_model.py` saved."""
	# The scaler statistics are stored as numpy arrays, which weights_only loading refuses.
	saved = torch.load(model_run / "model.pt", weights_only=False)
	model = StatsModel(len(STATS_FEATURES), ItemInit(**saved["init"])).double()
	model.load_state_dict(saved["model"])
	rows = VectorScaler(**saved["scaler"]).apply(np.stack([chart_stats(t) for t in tokens]))

	with torch.no_grad():
		return model.to(device).eval()(torch.as_tensor(rows, dtype=torch.float64, device=device))


if __name__ == "__main__":
	typer.run(main)
