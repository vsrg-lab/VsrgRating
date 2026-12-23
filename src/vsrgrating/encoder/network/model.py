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
	TOKEN_FEATURES,
	Finger,
	Flag,
	Hand,
	LaneState,
)
from .batching import LayoutBatch
from .blocks import Block, Valued, masked_mean, mlp, rotary

INPUT_FORMATS = ("event", "event_time")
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

		self.state = nn.Embedding(len(LaneState), dl)
		self.position = mlp(3, dl)
		self.finger = nn.Embedding(len(Finger), dl)
		self.hand = nn.Embedding(len(Hand), dl)
		self.lane_values = Valued(len(LANE_FEATURES) + len(FINGER_FEATURES), dl)

		lane_layer = nn.TransformerEncoderLayer(
			dl, config.lane_heads, 4 * dl, config.dropout, batch_first=True, norm_first=True
		)
		self.lanes = nn.TransformerEncoder(
			lane_layer, config.lane_layers, enable_nested_tensor=False
		)
		self.lane_out = nn.Linear(dl, d)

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

	def encode_layout(self, batch: LayoutBatch, prefix_end: Tensor | None = None) -> EncodedLayout:
		"""Every layout pass of the batch, before pooling."""
		b, t, lanes = batch.state.shape
		dl = self.config.d_lane

		lane = (
			self.state(batch.state)
			+ (
				self.position(batch.lane_position)
				+ self.finger(batch.lane_finger)
				+ self.hand(batch.lane_hand)
			)[:, None]
			+ self.lane_values(
				torch.cat([batch.lane, batch.finger], dim=-1),
				torch.cat([batch.lane_known, batch.finger_known], dim=-1),
			)
		)

		padded = (~batch.lane_mask)[:, None].expand(b, t, lanes).reshape(b * t, lanes)
		lane_repr = self.lanes(lane.reshape(b * t, lanes, dl), src_key_padding_mask=padded)
		lane_repr = lane_repr.reshape(b, t, lanes, dl)
		lane_mean = masked_mean(lane_repr, batch.lane_mask[:, None, :, None], dim=2)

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

		judgment = masked_mean(self.judgment(batch.judgment), batch.judgment_mask[..., None], dim=1)
		unknown = batch.judgment_unknown[:, None]
		meta = self.meta(batch.meta, batch.meta_known) + torch.where(
			unknown, self.judgment_unknown, judgment
		)

		times = batch.times if self.config.input_format == "event_time" else None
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

	def forward(self, batch: LayoutBatch) -> Tensor:
		"""(C, width): each chart's vector, the mean over its layout passes."""
		vectors = self.pool(self.encode_layout(batch))
		sums = vectors.new_zeros(batch.n_charts, vectors.shape[1])
		sums.index_add_(0, batch.chart_of_layout, vectors)
		counts = torch.bincount(batch.chart_of_layout, minlength=batch.n_charts)

		return sums / counts[:, None]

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
