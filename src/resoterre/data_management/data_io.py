"""Module for data input/output operations."""

import math

import numpy as np
import torch


class SampleReservoir:
    """
    Uniformly sample grids along dimension 0 using fixed-size storage.

    Only ``samples`` is valid before the reservoir is full. Batches may have
    any length, but must match the storage's trailing shape, dtype and device.
    A seed reproduces updates made with the same batch sequence.

    Parameters
    ----------
    shape : tuple[int, ...] | list[int] | torch.Size
        The shape of the reservoir, where the first dimension is the capacity.
    seed : int | None, optional
        Random seed for reproducibility, by default None.
    dtype : np.dtype | torch.dtype, optional
        Data type of the reservoir, by default np.float32.
    device : torch.device | str | None, optional
        Device for the reservoir if using torch, by default None.
    """

    def __init__(
        self,
        shape: tuple[int, ...] | list[int] | torch.Size,
        seed: int | None = None,
        dtype: np.dtype | torch.dtype = np.float32,
        device: torch.device | str | None = None,
    ):
        if not shape or shape[0] <= 0:
            raise ValueError("shape must have a positive reservoir capacity")
        self.capacity = shape[0]
        if isinstance(dtype, np.dtype) or (isinstance(dtype, type) and issubclass(dtype, np.generic)):
            self.reservoir = np.empty(shape, dtype=dtype)
        elif isinstance(dtype, torch.dtype):
            self.reservoir = torch.empty(shape, dtype=dtype, device=device)
        else:
            raise TypeError("dtype must be a numpy.dtype or torch.dtype")
        self._priorities = np.empty(self.capacity, dtype=np.float64)
        self._generator = np.random.default_rng(seed)
        self.size = 0
        self.n_seen = 0
        self.full = False

    @property
    def samples(self) -> np.ndarray | torch.Tensor:
        """
        A view of the populated storage.

        Returns
        -------
        np.ndarray | torch.Tensor
            A view of the populated storage up to the current size.

        Raises
        ------
        AttributeError
            If the reservoir is empty.
        """
        if self.size == 0:
            raise AttributeError("No samples available; the reservoir is empty.")
        return self.reservoir[: self.size]

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def update(self, batch: np.ndarray | torch.Tensor) -> None:
        """
        Update the reservoir with a new batch of samples.

        Parameters
        ----------
        batch : np.ndarray | torch.Tensor
            The batch of samples to add to the reservoir.

        Raises
        ------
        TypeError
            If the batch is not a numpy.ndarray or torch.Tensor.
        ValueError
            If the batch does not match the reservoir's trailing shape.
        """
        if not isinstance(batch, (np.ndarray, torch.Tensor)):
            raise TypeError("batch must be a numpy.ndarray or torch.Tensor")
        if batch.ndim != self.reservoir.ndim or batch.shape[1:] != self.reservoir.shape[1:]:
            raise ValueError("batch must match the reservoir's trailing shape")
        batch_size = batch.shape[0]
        if batch_size == 0:
            return

        new_size = min(self.capacity, self.size + batch_size)
        priorities = self._generator.random(batch_size)
        candidates = np.concatenate((self._priorities[: self.size], priorities))
        keep = np.argpartition(candidates, -new_size)[-new_size:]
        incoming = keep[keep >= self.size] - self.size

        # Retained grids stay in place; only newly selected grids are copied.
        available = np.ones(new_size, dtype=bool)
        available[keep[keep < self.size]] = False
        slots = np.nonzero(available)[0]
        if incoming.size > 0:
            if isinstance(batch, torch.Tensor) and batch.device.type == "cuda" and self.reservoir.device.type == "cpu":
                indices = torch.as_tensor(incoming, dtype=torch.long, device=batch.device)
                selected = batch.detach().index_select(0, indices).cpu()
                self.reservoir[slots] = selected
            else:
                self.reservoir[slots] = batch[incoming]
            self._priorities[slots] = priorities[incoming]

        self.size = new_size
        self.n_seen += batch_size
        self.full = self.size == self.capacity


def sample_chunk_size(
    extra_dimensions_product: int,
    bytes_per_value: int = 4,
    target_chunk_mib: int = 8,
    min_chunk: int = 1,
    max_chunk: int = 1024,
) -> int:
    """
    Calculate a suitable chunk size for sampling data based on the target chunk size in MiB.

    Parameters
    ----------
    extra_dimensions_product : int
        The product of the sizes of the extra dimensions.
    bytes_per_value : int
        The number of bytes per data value (e.g. 4 for float32).
    target_chunk_mib : int
        The target chunk size in MiB (choose 4 to 16 MiB typically).
    min_chunk : int
        The minimum chunk size.
    max_chunk : int
        The maximum chunk size.

    Returns
    -------
    int
        The calculated chunk size for sampling.
    """
    chunk_size_target = target_chunk_mib * 1024 * 1024  # bytes
    s = chunk_size_target / (extra_dimensions_product * bytes_per_value)
    s_rounded = max(min_chunk, min(max_chunk, int(math.floor(s + 0.5))))
    return max(1, s_rounded)
