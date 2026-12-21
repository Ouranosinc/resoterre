import numpy as np
import pytest
import torch

from resoterre.data_management import data_io


ACCELERATOR = None
if torch.cuda.is_available():
    ACCELERATOR = "cuda"
elif torch.backends.mps.is_available():
    ACCELERATOR = "mps"


class TestSampleReservoir:
    def test_numpy_initialization(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=np.float32)
        assert isinstance(reservoir.reservoir, np.ndarray)
        assert reservoir.size == 0
        assert reservoir.n_seen == 0
        assert reservoir.full is False

    def test_torch_initialization(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=torch.float32)
        assert isinstance(reservoir.reservoir, torch.Tensor)
        assert reservoir.reservoir.device == torch.device("cpu")
        assert reservoir.size == 0
        assert reservoir.n_seen == 0
        assert reservoir.full is False

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_torch_gpu_initialization(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=torch.float32, device="cuda")
        assert isinstance(reservoir.reservoir, torch.Tensor)
        assert reservoir.reservoir.device.type == "cuda"
        assert reservoir.size == 0
        assert reservoir.n_seen == 0
        assert reservoir.full is False

    def test_access_empty_sample(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=np.float32)
        with pytest.raises(AttributeError):
            _ = reservoir.samples

    def test_update_one_numpy_batch_smaller_than_capacity(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=np.float32)
        batch = np.random.rand(10).astype(np.float32)
        reservoir.update(batch)
        assert reservoir.size == 10
        assert reservoir.n_seen == 10
        assert reservoir.full is False
        np.testing.assert_allclose(batch.mean(), reservoir.samples.mean(), rtol=1e-2, atol=1e-2)

    def test_update_one_torch_batch_smaller_than_capacity(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=torch.float32)
        batch = torch.rand(10, dtype=torch.float32)
        reservoir.update(batch)
        assert reservoir.size == 10
        assert reservoir.n_seen == 10
        assert reservoir.full is False
        torch.testing.assert_close(batch.mean(), reservoir.samples.mean())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_update_one_gpu_torch_batch_smaller_than_capacity(self):
        reservoir = data_io.SampleReservoir(shape=(100,), seed=42, dtype=torch.float32, device="cuda")
        batch = torch.rand(10, dtype=torch.float32, device="cuda")
        reservoir.update(batch)
        assert reservoir.size == 10
        assert reservoir.n_seen == 10
        assert reservoir.full is False
        torch.testing.assert_close(batch.mean(), reservoir.samples.mean())

    def test_update_one_numpy_batch_larger_than_capacity(self):
        reservoir = data_io.SampleReservoir(shape=(1000,), seed=42, dtype=np.float32)
        batch = np.random.rand(1010).astype(np.float32)
        reservoir.update(batch)
        assert reservoir.size == 1000
        assert reservoir.n_seen == 1010
        assert reservoir.full is True
        np.testing.assert_allclose(batch.mean(), reservoir.samples.mean(), rtol=1e-2, atol=1e-2)

    def test_update_one_torch_batch_larger_than_capacity(self):
        reservoir = data_io.SampleReservoir(shape=(1000,), seed=42, dtype=torch.float32)
        batch = torch.rand(1010, dtype=torch.float32)
        reservoir.update(batch)
        assert reservoir.size == 1000
        assert reservoir.n_seen == 1010
        assert reservoir.full is True
        torch.testing.assert_close(batch.mean(), reservoir.samples.mean(), rtol=1e-2, atol=1e-2)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("seed", [42, 124, 457, 513, 679, 790, 824, 1024, 1241, 1366, 1477, 1577, 1643, 1744, 1813])
    def test_update_one_gpu_torch_batch_larger_than_capacity_reservoir_on_cpu(self, seed):
        reservoir = data_io.SampleReservoir(shape=(1000,), seed=seed, dtype=torch.float32)
        torch.manual_seed(seed + 1)
        batch = torch.rand(10000, dtype=torch.float32, device="cuda")
        reservoir.update(batch)
        assert reservoir.size == 1000
        assert reservoir.n_seen == 10000
        assert reservoir.full is True
        torch.testing.assert_close(batch.cpu().mean(), reservoir.samples.mean(), rtol=0.08, atol=0.04)

    def test_update_multiple_batches(self):
        reservoir = data_io.SampleReservoir(shape=(9997,), seed=42, dtype=np.float32)
        for i in range(1, 1001):
            batch = np.ones(100).astype(np.float32) * i
            reservoir.update(batch)
        assert reservoir.size == 9997
        assert reservoir.n_seen == 100 * 1000
        assert reservoir.full is True
        np.testing.assert_allclose(reservoir.samples.mean(), 500.5, rtol=1e-2, atol=5.0)
        np.testing.assert_allclose(np.quantile(reservoir.samples, 0.95), 950, rtol=1e-2, atol=5.0)

    @pytest.mark.skipif(ACCELERATOR is None, reason="No accelerator available")
    def test_update_accelerator_batch_reservoir_on_cpu(self):
        reservoir = data_io.SampleReservoir(shape=(10, 1, 4, 4), seed=42, dtype=torch.float32, device="cpu")
        for _ in range(3):
            reservoir.update(torch.rand(8, 1, 4, 4, device=ACCELERATOR))
        assert reservoir.size == 10
        assert reservoir.n_seen == 24
        assert reservoir.samples.device.type == "cpu"

    def test_same_seed_reservoirs_keep_the_same_samples(self):
        target_reservoir = data_io.SampleReservoir(shape=(20, 1), seed=42, dtype=torch.float32)
        output_reservoir = data_io.SampleReservoir(shape=(20, 1), seed=42, dtype=torch.float32)
        first_value = 0
        for batch_size in (7, 64, 1, 33):
            values = torch.arange(first_value, first_value + batch_size, dtype=torch.float32).reshape(-1, 1)
            target_reservoir.update(values)
            output_reservoir.update(values + 0.5)
            first_value += batch_size
        difference = output_reservoir.samples - target_reservoir.samples
        torch.testing.assert_close(difference, torch.full((20, 1), 0.5))


def test_sample_chunk_size_01():
    # Suppose you have a (100, 1000, 1000) array to chunk in the first dimension
    chunk_size = data_io.sample_chunk_size(
        extra_dimensions_product=1000 * 1000,
        bytes_per_value=4,  # float32, each block has 1000 * 1000 * 4 bytes = 4,000,000 bytes
        target_chunk_mib=8,  # 8 MiB = 8 * 1024 * 1024 bytes = 8,388,608 bytes
        min_chunk=1,
        max_chunk=1024,
    )
    assert chunk_size == 2  # optimal strategy if to chunk the first dimension in blocks of 2


def test_sample_chunk_size_02():
    chunk_size = data_io.sample_chunk_size(
        extra_dimensions_product=10000 * 10000, bytes_per_value=4, target_chunk_mib=8, min_chunk=1, max_chunk=1024
    )
    assert chunk_size == 1


def test_sample_chunk_size_03():
    chunk_size = data_io.sample_chunk_size(
        extra_dimensions_product=100 * 100, bytes_per_value=4, target_chunk_mib=8, min_chunk=1, max_chunk=4
    )
    assert chunk_size == 4
