import struct

import jax
import numpy as np
import pytest

from src.utils import make_dataset_mnist


@pytest.fixture
def mnist_cache(tmp_path, monkeypatch):
    """Small IDX cache with recognizable pixels and all ten labels."""
    images = np.broadcast_to(np.arange(30, dtype=np.uint8)[:, None, None], (30, 28, 28)).copy()
    images[:, 0, 1] = 255
    images[:, 1, 0] = 127
    labels = np.tile(np.arange(10, dtype=np.uint8), 3)
    raw = tmp_path / 'MNIST' / 'raw'
    raw.mkdir(parents=True)
    for split, indices in [('train', slice(0, 20)), ('t10k', slice(20, 30))]:
        x, y = images[indices], labels[indices]
        (raw / f'{split}-images-idx3-ubyte').write_bytes(
            struct.pack('>IIII', 2051, len(x), 28, 28) + x.tobytes()
        )
        (raw / f'{split}-labels-idx1-ubyte').write_bytes(
            struct.pack('>II', 2049, len(y)) + y.tobytes()
        )

    def unexpected_download(*args, **kwargs):
        pytest.fail('A populated MNIST cache must work without a download')

    monkeypatch.setattr('torchvision.datasets.mnist.download_and_extract_archive', unexpected_download)
    return tmp_path, images, labels


@pytest.mark.parametrize('digits,N,train_ids,test_ids', [
    (None, None,
     [28, 24, 12, 0, 4, 16, 5, 13, 11, 22, 1, 2, 25, 3, 21, 26, 18, 29, 20, 7, 10, 14, 19, 6],
     [27, 15, 23, 17, 8, 9]),
    ([7, 4], None, [27, 14, 24, 17], [4, 7]),
    ([7, 4], 5, [7, 27, 17, 24], [14]),
])
def test_mnist_cached_data_preserves_preparation(mnist_cache, digits, N, train_ids, test_ids):
    root, images, labels = mnist_cache
    x_train, y_train, x_test, y_test = make_dataset_mnist(N=N, seed=42, digits=digits, root=root)

    # Fixed row IDs from the original OpenML preparation, including its seeded split.
    classes = list(range(10)) if digits is None else digits
    for x, y, ids in [(x_train, y_train, train_ids), (x_test, y_test, test_ids)]:
        assert isinstance(x, jax.Array) and isinstance(y, jax.Array)
        assert x.dtype == np.float32
        assert x.shape == (len(ids), 784)
        expected_x = images[ids].reshape(len(ids), 784).astype(np.float32) / 255.0
        expected_labels = [classes.index(int(labels[i])) for i in ids]
        expected_y = np.eye(len(classes))[expected_labels]
        np.testing.assert_array_equal(x, expected_x)
        np.testing.assert_array_equal(y, expected_y)
