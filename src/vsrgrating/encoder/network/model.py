"""The encoder."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from ..inputs import (
	FINGER_FEATURES,
	LANE_FEATURES,
	META_FEATURES,
	PAIR_FEATURES,
	SCROLL_FEATURES,
	TOKEN_FEATURES,
	Finger,
	Flag,
	Hand,
	LaneState,
)
from .batching import LayoutBatch, PatchBatch
from .blocks import Block, Valued, masked_mean, mlp, rotary
from .patches import PatchCNN, PatchLinear

INPUT_FORMATS = ("event", "event_time", "patch_linear", "patch_cnn")
TIME_UNIT_MS = 100.0


@dataclass(frozen=True)
class EncoderConfig:
	"""Input format, widths and depths of the encoder."""

	d_lane: int = 128
	lane_layers: int = 2
	lane_heads: int = 4
	d_model: int = 256
	layers: int = 6
	heads: int = 8
	ffn: int = 1024
	dropout: float = 0.1
	segment: int = 4096
	queries: int = 4
	input_format: str = "event"

	def __post_init__(self) -> None:
		if self.input_format not in INPUT_FORMATS:
			raise ValueError(f"input_format must be in {INPUT_FORMATS}, got {self.input_format!r}")

	@property
	def patched(self) -> bool:
		"""Whether the tokens are patches of the grid."""
		return self.input_format in ("patch_linear", "patch_cnn")


@dataclass(frozen=True)
class EncodedLayout:
	"""One layout pass encoded."""

	token_repr: Tensor
	meta_repr: Tensor
	first_meta: Tensor
	lane_repr: Tensor
	mask: Tensor


class ChartEncoder(nn.Module):
	"""Lanes to tokens by self-attention over the lanes."""

	def __init__(self, config: EncoderConfig) -> None:
		super().__init__()

		self.config = config
		d, dl = config.d_model, config.d_lane

		if config.patched:
			linear = config.input_format == "patch_linear"
			self.patch = PatchLinear(dl) if linear else PatchCNN(dl)
			self.scroll_values = Valued(len(SCROLL_FEATURES), d)
		else:
			self.state = nn.Embedding(len(LaneState), dl)

		self.position = mlp(3, dl)
		self.finger = nn.Embedding(len(Finger), dl)
		self.hand = nn.Embedding(len(Hand), dl)
		if not config.patched:
			self.lane_values = Valued(len(LANE_FEATURES) + len(FINGER_FEATURES), dl)

		lane_layer = nn.TransformerEncoderLayer(
			dl, config.lane_heads, 4 * dl, config.dropout, batch_first=True, norm_first=True
		)
		self.lanes = nn.TransformerEncoder(
			lane_layer, config.lane_layers, enable_nested_tensor=False
		)
		self.lane_out = nn.Linear(dl, d)

		if not config.patched:
			self.token_values = Valued(len(TOKEN_FEATURES), d)
			self.pair_values = Valued(len(PAIR_FEATURES), d)

			self.pair_first = nn.Embedding(len(Finger), d)
			self.pair_second = nn.Embedding(len(Finger), d)
			self.mirror = nn.Embedding(len(Flag), d)
			self.same_fingers = nn.Embedding(len(Flag), d)

		self.meta = Valued(len(META_FEATURES), d)
		self.judgment = mlp(2, d)
		self.judgment_unknown = nn.Parameter(torch.randn(d) * 0.02)

		self.blocks = nn.ModuleList(
			Block(d, config.heads, config.ffn, config.dropout) for _ in range(config.layers)
		)
		self.norm = nn.LayerNorm(d)
		self.queries = nn.Parameter(torch.randn(config.queries, d) * 0.02)

		self.pool_key = nn.Linear(d, d)
		self.pool_value = nn.Linear(d, d)

	@property
	def width(self) -> int:
		"""Length of the chart vector."""
		return self.config.queries * self.config.d_model

	def encode_layout(
		self, batch: LayoutBatch | PatchBatch, prefix_end: Tensor | None = None
	) -> EncodedLayout:
		"""Every layout pass of the batch, before pooling."""
		times = None
		if isinstance(batch, PatchBatch):
			tokens, lane_repr = self._patch_tokens(batch)
		else:
			tokens, lane_repr = self._event_tokens(batch)
			if self.config.input_format == "event_time":
				times = batch.times

		judgment = masked_mean(self.judgment(batch.judgment), batch.judgment_mask[..., None], dim=1)
		unknown = batch.judgment_unknown[:, None]
		meta = self.meta(batch.meta, batch.meta_known) + torch.where(
			unknown, self.judgment_unknown, judgment
		)

		token_repr, meta_repr, first_meta = self._sequence(
			tokens, meta, batch.token_mask, prefix_end, times
		)

		return EncodedLayout(token_repr, meta_repr, first_meta, lane_repr, batch.token_mask)

	def pool(self, encoded: EncodedLayout) -> Tensor:
		"""(B, queries * d_model): attention pooling over the note tokens and the meta vector."""
		return self._pool(encoded.token_repr, encoded.meta_repr, encoded.mask)

	def pool_prefix(self, encoded: EncodedLayout, prefix_end0: Tensor) -> Tensor:
		"""(B, queries * d_model): the pooling of the first segment's notes 0..prefix_end0 only."""
		t = encoded.token_repr.shape[1]
		index = torch.arange(t, device=prefix_end0.device)
		mask = encoded.mask & (index[None] <= prefix_end0[:, None])

		return self._pool(encoded.token_repr, encoded.first_meta, mask)

	def forward(self, batch: LayoutBatch | PatchBatch) -> Tensor:
		"""(C, width): each chart's vector, the mean over its layout passes."""
		vectors = self.pool(self.encode_layout(batch))
		sums = vectors.new_zeros(batch.n_charts, vectors.shape[1])
		sums.index_add_(0, batch.chart_of_layout, vectors)
		counts = torch.bincount(batch.chart_of_layout, minlength=batch.n_charts)

		return sums / counts[:, None]

	def _event_tokens(self, batch: LayoutBatch) -> tuple[Tensor, Tensor]:
		"""(B, T, d) tokens and (B, T, L, d_lane) lanes of the moments with an event."""
		lane = (
			self.state(batch.state)
			+ self._lane_identity(batch)
			+ self.lane_values(
				torch.cat([batch.lane, batch.finger], dim=-1),
				torch.cat([batch.lane_known, batch.finger_known], dim=-1),
			)
		)
		lane_repr, lane_mean = self._over_lanes(lane, batch.lane_mask)

		pair = (
			self.pair_values(batch.pair, batch.pair_known)
			+ (
				self.pair_first(batch.pair_index[..., 1])
				+ self.pair_second(batch.pair_index[..., 2])
			)[:, None]
		)
		tokens = (
			self.lane_out(lane_mean)
			+ self.token_values(batch.token, batch.token_known)
			+ masked_mean(pair, batch.pair_mask[:, None, :, None], dim=2)
			+ self.mirror(batch.hands[..., 0])
			+ self.same_fingers(batch.hands[..., 1])
		)

		return tokens, lane_repr

	def _patch_tokens(self, batch: PatchBatch) -> tuple[Tensor, Tensor]:
		"""(B, K, d) tokens and (B, K, L, d_lane) lanes of the patches."""
		chart = batch.chart_of_layout
		lane = self.patch(batch.cells)[chart] + self._lane_identity(batch)
		lane_repr, lane_mean = self._over_lanes(lane, batch.lane_mask)
		scroll = self.scroll_values(batch.scroll, batch.scroll_known)[chart]

		return self.lane_out(lane_mean) + scroll, lane_repr

	def _lane_identity(self, batch: LayoutBatch | PatchBatch) -> Tensor:
		"""(B, 1, L, d_lane): where each lane is and which finger plays it."""
		return (
			self.position(batch.lane_position)
			+ self.finger(batch.lane_finger)
			+ self.hand(batch.lane_hand)
		)[:, None]

	def _over_lanes(self, lane: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
		"""Each token's lanes after attending to one another, and their mean."""
		b, t, lanes, dl = lane.shape
		padded = (~mask)[:, None].expand(b, t, lanes).reshape(b * t, lanes)
		lane_repr = self.lanes(lane.reshape(b * t, lanes, dl), src_key_padding_mask=padded)
		lane_repr = lane_repr.reshape(b, t, lanes, dl)

		return lane_repr, masked_mean(lane_repr, mask[:, None, :, None], dim=2)

	def _pool(self, tokens: Tensor, meta: Tensor, mask: Tensor) -> Tensor:
		keys = torch.cat([tokens, meta[:, None]], dim=1)
		mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=1)
		scores = self.queries @ self.pool_key(keys).transpose(1, 2) / math.sqrt(keys.shape[-1])
		weights = scores.masked_fill(~mask[:, None], float("-inf")).softmax(dim=-1)

		return (weights @ self.pool_value(keys)).flatten(1)

	def _sequence(
		self,
		tokens: Tensor,
		meta: Tensor,
		mask: Tensor,
		prefix_end: Tensor | None,
		times: Tensor | None,
	) -> tuple[Tensor, Tensor, Tensor]:
		"""The Transformer over segments of note tokens, each led by the meta token."""
		b, t, d = tokens.shape
		chunk = min(self.config.segment - 1, t)
		segments = math.ceil(t / chunk)
		pad = segments * chunk - t

		notes = functional.pad(tokens, (0, 0, 0, pad)).reshape(b, segments, chunk, d)
		note_mask = functional.pad(mask, (0, pad)).reshape(b, segments, chunk)

		x = torch.cat([meta[:, None, None].expand(b, segments, 1, d), notes], dim=2)
		x = x.reshape(b * segments, chunk + 1, d)

		keep = torch.cat([note_mask.new_ones(b, segments, 1), note_mask], dim=2)
		keep = keep.reshape(b * segments, 1, 1, chunk + 1)

		if prefix_end is not None:
			# Index 0 is the meta token, so notes 0..c sit at 1..c + 1.
			index = torch.arange(chunk + 1, device=tokens.device)
			bound = (prefix_end.reshape(b * segments) + 1)[:, None, None, None]
			causal = (index[None, None, None] <= index[None, None, :, None]) | (
				index[None, None, None] <= bound
			)
			keep = keep & causal

		positions = torch.arange(chunk + 1, device=x.device, dtype=torch.float32)
		if times is not None:
			at = functional.pad(times, (0, pad)).reshape(b, segments, chunk)
			since = (at - at[:, :, :1]).to(torch.float32) / TIME_UNIT_MS

			positions = functional.pad((1.0 + since).masked_fill(~note_mask, 0.0), (1, 0))
			positions = positions.reshape(b * segments, 1, chunk + 1)

		cos, sin = rotary(positions, d // self.config.heads)

		for block in self.blocks:
			x = block(x, keep, cos, sin)
		x = self.norm(x).reshape(b, segments, chunk + 1, d)

		token_repr = x[:, :, 1:].reshape(b, segments * chunk, d)[:, :t]
		used = note_mask.any(dim=2)
		meta_repr = masked_mean(x[:, :, 0], used[..., None], dim=1)

		return token_repr, meta_repr, x[:, 0, 0]
