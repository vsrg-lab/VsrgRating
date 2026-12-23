"""Pretraining on charts cut into patches."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional
from urc_converter import Chart, parse, scale_rate

from ..inputs import (
	META_FEATURES,
	PATCH_CELLS,
	PATCH_MS,
	SCROLL_FEATURES,
	Channel,
	ChartTokens,
	EventKind,
	Known,
	PatchChart,
	PatchInput,
	cut_patches,
	mirror,
	patch_chart,
	tokenize,
)
from ..network import PatchBatch, Scaler, collate_patches
from .data import (
	AUGMENTATION,
	MLM_MASK,
	NO_AUGMENT,
	PREFIX_END,
	Augment,
	LoadBatch,
	PatchStats,
	PretrainCorpus,
	charts_of,
	drop_judgment,
	epoch_batches,
	past_loads,
	step_rng,
	with_loads,
)
from .heads import chart_mean
from .masking import mlm_spans, prefix_ends
from .scaling import LoadScaler

# As long as the masked spans of note tokens: 4 to 16 tokens at the median gap of 106 ms.
PATCH_MLM_SPAN = (2, 7)


@dataclass(frozen=True)
class PatchMLMBatch:
	"""The masked pass: `labels` (C, K, L, kinds, cells) and the `masked` patches (C, K)."""

	batch: PatchBatch
	labels: Tensor
	masked: Tensor

	def to(self, device: torch.device | str) -> PatchMLMBatch:
		"""The same batch on `device`."""
		return PatchMLMBatch(self.batch.to(device), self.labels.to(device), self.masked.to(device))


@dataclass(frozen=True)
class _Shifted:
	"""A chart as one step reads it."""

	chart: Chart
	tokens: ChartTokens
	patches: PatchChart
	shift: int
	view: PatchInput


class PatchMLMHead(nn.Module):
	"""The events in every cell of a lane's patch from its token and lane representations."""

	def __init__(self, d_model: int, d_lane: int, event_rates: Mapping[str, np.ndarray]) -> None:
		super().__init__()

		self.token = nn.Linear(d_model, d_lane)
		self.lane = nn.Linear(d_lane, d_lane)
		self.out = nn.Linear(d_lane, len(EventKind) * PATCH_CELLS)

		# From a zero bias the first updates would only learn that events are rare.
		rates = torch.as_tensor(event_rates["all"], dtype=torch.float32)
		with torch.no_grad():
			self.out.bias.copy_(torch.logit(rates).repeat_interleave(PATCH_CELLS))

	def forward(self, token_repr: Tensor, lane_repr: Tensor) -> Tensor:
		"""(B, K, L, kinds, cells) logits."""
		hidden = functional.gelu(self.token(token_repr)[:, :, None] + self.lane(lane_repr))
		return self.out(hidden).unflatten(-1, (len(EventKind), PATCH_CELLS))


def patch_ends(chart: PatchChart, shift: int) -> np.ndarray:
	"""(K,) int64: the ms at which each patch ends, which belongs to the next patch."""
	return chart.first - shift + PATCH_MS * np.arange(1, chart.n_patches(shift) + 1)


def event_cells(chart: PatchChart, shift: int) -> np.ndarray:
	"""(K, L, 3, cells of a patch) uint8: whether a cell holds an event of each kind."""
	patches = chart.n_patches(shift)
	ms, lane, kind = chart.events.T
	grid = np.zeros((chart.lanes, len(EventKind), patches * PATCH_CELLS), dtype=np.uint8)
	grid[lane, kind, chart.cells_at(ms, shift)] = 1

	return grid.reshape(chart.lanes, len(EventKind), patches, PATCH_CELLS).transpose(2, 0, 1, 3)


def mask_patches(x: PatchInput, masked: np.ndarray) -> PatchInput:
	"""`x` with the notes of the masked patches hidden."""
	cells = x.cells.copy()
	cells[masked] = 0
	cells[masked, :, Channel.MASKED] = 1

	return replace(x, cells=cells)


def patch_view(x: PatchInput) -> PatchInput:
	"""`x` without the song position and length, which tell how much of the song is left."""
	scroll, scroll_known = x.scroll.copy(), x.scroll_known.copy()
	meta, meta_known = x.meta.copy(), x.meta_known.copy()
	position, duration = SCROLL_FEATURES.index("position"), META_FEATURES.index("duration")

	scroll[:, position], scroll_known[:, position] = 0.0, Known.MASKED
	meta[:, duration], meta_known[:, duration] = 0.0, Known.MASKED

	return replace(x, scroll=scroll, scroll_known=scroll_known, meta=meta, meta_known=meta_known)


def patch_cross_entropy(logits: Tensor, batch: PatchMLMBatch) -> Tensor:
	"""(B, K, L): binary cross entropy of each lane's patch, summed over kinds and cells."""
	labels = batch.labels[batch.batch.chart_of_layout].to(logits.dtype)
	cells = functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")

	return cells.sum(dim=(-2, -1))


def patch_mlm_loss(logits: Tensor, batch: PatchMLMBatch) -> Tensor:
	"""Cross entropy of the masked patches, weighted as `mlm_loss` weights masked tokens."""
	layouts = batch.batch
	lanes = layouts.lane_mask[:, None]
	per_patch = (patch_cross_entropy(logits, batch) * lanes).sum(dim=2) / lanes.sum(dim=2)
	per_layout = (per_patch * batch.masked[layouts.chart_of_layout]).sum(dim=1)
	charts = chart_mean(per_layout, layouts.chart_of_layout, layouts.n_charts)

	return charts.sum() / batch.masked.sum()


def prepare_patches(
	paths: Sequence[str],
	rates: np.ndarray,
	step: int,
	seed: int,
	augment: Augment,
	segment: int,
	scaler: Scaler,
	load_scaler: LoadScaler,
	mlm: bool,
	load: bool,
	random_shift: bool,
) -> tuple[PatchMLMBatch | None, LoadBatch | None]:
	"""`prepare` for patches, at the rates drawn when the step was batched."""
	rng = step_rng(seed, AUGMENTATION, step)
	charts = []

	for path, rate in zip(paths, rates.tolist(), strict=True):
		chart = parse(Path(path).read_text(encoding="utf-8"))
		flip = rng.random() < augment.mirror
		drop = rng.random() < augment.judgment_drop
		shift = int(rng.integers(PATCH_MS)) if random_shift else 0

		if flip:
			chart = mirror(chart)

		if rate != 1.0:
			chart = scale_rate(chart, rate).chart

		charts.append(_shifted(chart, shift, drop))

	mlm_batch = _mlm(charts, step, seed, scaler) if mlm else None
	load_batch = _load(charts, step, seed, segment, scaler, load_scaler) if load else None

	return mlm_batch, load_batch


def patch_watch_samples(
	corpus: PretrainCorpus, seed: int, segment: int, budget: int
) -> list[tuple[PatchMLMBatch, LoadBatch, dict]]:
	"""Fixed batches of the watch charts as they are, on unshifted grids."""
	if corpus.patches is None:
		raise ValueError("the corpus was loaded without patch statistics")

	out = []

	for i, step in enumerate(epoch_batches(corpus, budget, segment, seed, 0, NO_AUGMENT)):
		charts = [
			_shifted(parse(Path(path).read_text(encoding="utf-8")), 0, drop=False)
			for path in charts_of(corpus, step.rows)
		]
		masked = _mlm(charts, i, seed, corpus.scaler)
		loads = _load(charts, i, seed, segment, corpus.scaler, corpus.load_scaler)
		extra = {
			"event_rates": _visible_rates(charts, masked, corpus.patches),
			"past": [
				past
				for c in charts
				for past in past_loads(
					c.chart, c.tokens, corpus.load_scaler, patch_ends(c.patches, c.shift)
				)
			],
		}
		out.append((masked, loads, extra))

	return out


def _shifted(chart: Chart, shift: int, drop: bool) -> _Shifted:
	tokens = tokenize(chart)
	patches = patch_chart(chart, tokens)
	view = patch_view(drop_judgment(cut_patches(patches, shift), drop))

	return _Shifted(chart, tokens, patches, shift, view)


def _mlm(charts: list[_Shifted], step: int, seed: int, scaler: Scaler) -> PatchMLMBatch:
	rng = step_rng(seed, MLM_MASK, step)
	masks = [mlm_spans(len(c.view.cells), rng, PATCH_MLM_SPAN) for c in charts]
	inputs = [mask_patches(c.view, masked) for c, masked in zip(charts, masks, strict=True)]
	batch = collate_patches(inputs, scaler, 0.0, None)

	c, k, lanes = batch.cells.shape[:3]
	labels = np.zeros((c, k, lanes, len(EventKind), PATCH_CELLS), np.uint8)
	hidden = np.zeros((c, k), bool)

	for i, (chart, masked) in enumerate(zip(charts, masks, strict=True)):
		labels[i, : masked.size, : chart.tokens.lanes] = event_cells(chart.patches, chart.shift)
		hidden[i, : masked.size] = masked

	return PatchMLMBatch(batch, torch.from_numpy(labels), torch.from_numpy(hidden))


def _load(
	charts: list[_Shifted],
	step: int,
	seed: int,
	segment: int,
	scaler: Scaler,
	load_scaler: LoadScaler,
) -> LoadBatch:
	rng = step_rng(seed, PREFIX_END, step)
	moments = [(c.chart, c.tokens, patch_ends(c.patches, c.shift)) for c in charts]
	prefixes = [prefix_ends(ends.size, segment, rng) for _, _, ends in moments]
	batch = collate_patches([c.view for c in charts], scaler, 0.0, None)

	return with_loads(batch, moments, prefixes, segment, load_scaler)


def _visible_rates(charts: list[_Shifted], batch: PatchMLMBatch, stats: PatchStats) -> Tensor:
	"""(C, L, 3): smoothed share of each lane's unmasked cells that hold each kind of event."""
	labels, masked = batch.labels.numpy(), batch.masked.numpy()
	rates = np.zeros((len(charts), labels.shape[2], len(EventKind)), np.float32)

	for i, chart in enumerate(charts):
		patches, lanes = chart.view.cells.shape[:2]
		visible = labels[i, :patches, :lanes][~masked[i, :patches]]
		prior = stats.event_rates.get(str(lanes), stats.event_rates["all"])
		rates[i, :lanes] = (visible.sum(axis=(0, 3)) + prior) / (len(visible) * PATCH_CELLS + 1.0)

	return torch.from_numpy(rates)
