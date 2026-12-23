"""A chart on a 5 ms grid, cut into 250 ms patches."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from urc_converter import Chart, NoteType

from .features import clipped_log, judgment_values, lane_position, layout_input, meta_values
from .layouts import layouts
from .schema import Known, LayoutInput
from .tokens import ChartTokens, speed_points

CELL_MS = 5
PATCH_CELLS = 50
PATCH_MS = CELL_MS * PATCH_CELLS


class Channel(IntEnum):
	"""What a cell shows of a lane. MASKED is for pretraining only."""

	PRESS = 0
	HOLD = 1
	RELEASE = 2
	MASKED = 3


class EventKind(IntEnum):
	"""The kinds of event a lane can have."""

	TAP = 0
	HOLD_START = 1
	HOLD_END = 2


@dataclass(frozen=True)
class PatchChart:
	"""N events (ms, lane, kind), H holds (lane, start, end) and speeds, under A layouts."""

	events: np.ndarray
	holds: np.ndarray
	starts: np.ndarray
	speeds: np.ndarray
	first: int
	last: int
	lanes: int
	lane_hand: np.ndarray
	lane_finger: np.ndarray
	lane_position: np.ndarray
	meta: np.ndarray
	judgment: np.ndarray | None

	@property
	def n_layouts(self) -> int:
		"""Hand and finger assignments of the chart."""
		return self.lane_hand.shape[0]

	def n_patches(self, shift: int = 0) -> int:
		"""Patches when the grid starts `shift` ms before the first event."""
		return (self.last - self.first + shift) // PATCH_MS + 1

	def cells_at(self, ms: np.ndarray, shift: int) -> np.ndarray:
		"""The grid cell of each time."""
		return (ms - self.first + shift) // CELL_MS


@dataclass(frozen=True)
class PatchInput:
	"""K patches, L lanes, A layouts; `cells` is (K, L, channels, cells of a patch)."""

	cells: np.ndarray
	scroll: np.ndarray
	scroll_known: np.ndarray
	lane_hand: np.ndarray
	lane_finger: np.ndarray
	lane_position: np.ndarray
	meta: np.ndarray
	meta_known: np.ndarray
	judgment: np.ndarray | None


def patch_chart(chart: Chart, tokens: ChartTokens) -> PatchChart:
	"""`chart` ready to be cut at any shift."""
	if any(note.type is NoteType.M for note in chart.notes):
		raise ValueError("patches have no channel for mines")

	taps = [(n.timestamp_ms, n.lane, EventKind.TAP) for n in chart.notes if n.type is NoteType.N]
	lane, start, end = tokens.holds.T
	hold_starts = np.column_stack([start, lane, np.full(lane.size, EventKind.HOLD_START)])
	hold_ends = np.column_stack([end, lane, np.full(lane.size, EventKind.HOLD_END)])
	maps = layouts(tokens.lanes)
	times = tokens.times.astype(float)
	starts, speeds = speed_points(chart)

	return PatchChart(
		events=np.concatenate(
			[np.array(taps, dtype=np.int64).reshape(-1, 3), hold_starts, hold_ends]
		),
		holds=tokens.holds,
		starts=starts,
		speeds=speeds,
		first=int(tokens.times[0]),
		last=int(tokens.times[-1]),
		lanes=tokens.lanes,
		lane_hand=np.array([m.hand for m in maps], dtype=np.int8),
		lane_finger=np.array([m.finger for m in maps], dtype=np.int8),
		lane_position=lane_position(tokens.lanes, tokens.special_lanes),
		meta=np.stack([meta_values(tokens, times, m) for m in maps]),
		judgment=judgment_values(tokens.judgment),
	)


def cut_patches(chart: PatchChart, shift: int) -> PatchInput:
	"""The model input of `chart` with the grid starting `shift` ms before its first event."""
	scroll = _scroll(chart, shift)

	return PatchInput(
		cells=_cells(chart, shift),
		scroll=scroll,
		scroll_known=np.full(scroll.shape, Known.KNOWN, dtype=np.int8),
		lane_hand=chart.lane_hand,
		lane_finger=chart.lane_finger,
		lane_position=chart.lane_position,
		meta=chart.meta,
		meta_known=np.full(chart.meta.shape, Known.KNOWN, dtype=np.int8),
		judgment=chart.judgment,
	)


def chart_inputs(
	charts: Sequence[Chart], tokens: Sequence[ChartTokens], patched: bool
) -> list[list[LayoutInput]] | list[PatchChart]:
	"""Every chart as patches, or as the layout inputs of its tokens."""
	if patched:
		return [patch_chart(chart, t) for chart, t in zip(charts, tokens, strict=True)]

	return [[layout_input(t, m) for m in layouts(t.lanes)] for t in tokens]


def _cells(chart: PatchChart, shift: int) -> np.ndarray:
	patches = chart.n_patches(shift)
	grid = np.zeros((chart.lanes, len(Channel), patches * PATCH_CELLS), dtype=np.uint8)

	ms, lane, kind = chart.events.T
	channel = np.where(kind == EventKind.HOLD_END, Channel.RELEASE, Channel.PRESS)
	grid[lane, channel, chart.cells_at(ms, shift)] = 1

	lane, start, end = chart.holds.T
	change = np.zeros((chart.lanes, patches * PATCH_CELLS), dtype=np.int32)
	np.add.at(change, (lane, chart.cells_at(start, shift)), 1)
	np.add.at(change, (lane, chart.cells_at(end, shift)), -1)
	grid[:, Channel.HOLD] = np.cumsum(change, axis=1) > 0

	return grid.reshape(chart.lanes, len(Channel), patches, PATCH_CELLS).transpose(2, 0, 1, 3)


def _scroll(chart: PatchChart, shift: int) -> np.ndarray:
	"""(K, 5): SCROLL_FEATURES."""
	patches = chart.n_patches(shift)
	edges = chart.first - shift + PATCH_MS * np.arange(patches + 1)
	inside = chart.starts[(chart.starts > edges[0]) & (chart.starts < edges[-1])]
	points = np.unique(np.concatenate([edges, inside]))

	active = np.maximum(np.searchsorted(chart.starts, points[:-1], "right") - 1, 0)
	speed = np.abs(chart.speeds[active])
	owner = (points[:-1] - edges[0]) // PATCH_MS
	rows = np.searchsorted(points, edges[:-1])
	mean = np.bincount(owner, speed * np.diff(points), patches) / PATCH_MS

	changed = chart.starts[1:][chart.speeds[1:] != chart.speeds[:-1]]
	changed = changed[(changed >= edges[0]) & (changed < edges[-1])]
	changes = np.bincount((changed - edges[0]) // PATCH_MS, minlength=patches)

	columns = [
		clipped_log(mean),
		clipped_log(np.minimum.reduceat(speed, rows)),
		clipped_log(np.maximum.reduceat(speed, rows)),
		np.log1p(changes),
		np.arange(patches) / max(patches - 1, 1),
	]

	return np.stack(columns, axis=1).astype(np.float32)
