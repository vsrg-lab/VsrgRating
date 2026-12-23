"""Each lane's cells of a patch to one vector."""

from itertools import pairwise

from torch import Tensor, nn
from torch.nn import functional

from ..inputs import PATCH_CELLS, Channel

_HIDDEN = (32, 64, 128)
_KERNELS = (9, 10, 10, 4)
_STRIDES = (1, 5, 5, 2)


class PatchLinear(nn.Module):
	"""One linear map of a lane's cells."""

	def __init__(self, d_lane: int) -> None:
		super().__init__()
		self.out = nn.Linear(len(Channel) * PATCH_CELLS, d_lane)

	def forward(self, cells: Tensor) -> Tensor:
		"""(C, K, L, d_lane) from (C, K, L, channels, cells)."""
		return self.out(cells.flatten(3).float())


class PatchCNN(nn.Module):
	"""Causal convolutions along a lane's whole grid, one output per patch."""

	def __init__(self, d_lane: int) -> None:
		super().__init__()
		widths = (len(Channel), *_HIDDEN, d_lane)

		self.convs = nn.ModuleList(
			nn.Conv1d(before, after, kernel, stride)
			for (before, after), kernel, stride in zip(
				pairwise(widths), _KERNELS, _STRIDES, strict=True
			)
		)
		self.norms = nn.ModuleList(nn.LayerNorm(width) for width in widths[1:])

	def forward(self, cells: Tensor) -> Tensor:
		"""(C, K, L, d_lane) from (C, K, L, channels, cells)."""
		c, k, lanes, channels, size = cells.shape
		x = cells.permute(0, 2, 3, 1, 4).reshape(c * lanes, channels, k * size).float()

		for conv, norm, kernel, stride in zip(
			self.convs, self.norms, _KERNELS, _STRIDES, strict=True
		):
			x = conv(functional.pad(x, (kernel - stride, 0)))
			x = functional.gelu(norm(x.transpose(1, 2)).transpose(1, 2))

		return x.reshape(c, lanes, -1, k).permute(0, 3, 1, 2)
