import hashlib
import pickle
import struct

import jax
import numpy as np
import pytest

from torchvision import datasets as tv_datasets

from src.utils import make_dataset_cifar10, make_dataset_cifar100, make_dataset_mnist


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


@pytest.fixture(params=[10, 100], ids=['cifar10', 'cifar100'])
def cifar_cache(request, tmp_path, monkeypatch):
    """Tiny real-format CIFAR caches, with different train/test pixel statistics."""
    n_classes = request.param
    dataset_class = getattr(tv_datasets, f'CIFAR{n_classes}')
    root = tmp_path / 'datasets' / f'cifar{n_classes}'
    raw = root / dataset_class.base_folder
    raw.mkdir(parents=True)
    train_pixels = np.array([[0, 10, 20], [40, 50, 60], [80, 90, 100], [120, 130, 140]], dtype=np.uint8)
    test_pixels = np.array([[160, 170, 180], [200, 210, 220]], dtype=np.uint8)
    train_labels = [n_classes - 1, 2, n_classes - 1, 0]
    test_labels = [2, n_classes - 1]

    def write_cache(filename, contents):
        data = pickle.dumps(contents)
        (raw / filename).write_bytes(data)
        return hashlib.md5(data).hexdigest()

    for split, pixels, labels in [('train', train_pixels, train_labels), ('test', test_pixels, test_labels)]:
        images = np.broadcast_to(pixels[:, :, None], (len(pixels), 3, 1024)).copy()
        label_key = 'labels' if n_classes == 10 else 'fine_labels'
        contents = {'data': images.reshape(len(pixels), -1), label_key: labels}
        if n_classes == 100:
            contents['coarse_labels'] = [0] * len(labels)
        checksum = write_cache(split, contents)
        monkeypatch.setattr(dataset_class, f'{split}_list', [[split, checksum]])
    meta = dataset_class.meta.copy()
    meta['md5'] = write_cache(meta['filename'], {meta['key']: [str(i) for i in range(n_classes)]})
    monkeypatch.setattr(dataset_class, 'meta', meta)

    def unexpected_download(*args, **kwargs):
        pytest.fail('A populated CIFAR cache must work without a download')

    monkeypatch.setattr('torchvision.datasets.cifar.download_and_extract_archive', unexpected_download)
    loader = make_dataset_cifar10 if n_classes == 10 else make_dataset_cifar100
    return loader, root, n_classes


@pytest.mark.parametrize('subset,N,train_ids,test_ids', [
    (False, None, [0, 1, 2, 3], [0, 1]),
    (True, None, [0, 2, 3], [1]),
    (True, 2, [3, 2], [1]),
])
def test_cifar_cache_preserves_split_normalization_and_labels(cifar_cache, subset, N, train_ids, test_ids):
    loader, root, n_classes = cifar_cache
    classes = [n_classes - 1, 0] if subset else None
    x_train, y_train, x_test, y_test = loader(root=root, classes=classes, N=N, seed=42)

    # Each training channel has offsets [0, 40, 80, 120]; its std is sqrt(2000).
    # Test values lie outside that range and must use the same training moments.
    train_values = (np.array([0, 40, 80, 120]) - 60) / np.sqrt(2000)
    test_values = (np.array([160, 200]) - 60) / np.sqrt(2000)
    train_labels = np.array([n_classes - 1, 2, n_classes - 1, 0])[train_ids]
    test_labels = np.array([2, n_classes - 1])[test_ids]
    for x, y, expected_values, labels in [
        (x_train, y_train, train_values[train_ids], train_labels),
        (x_test, y_test, test_values[test_ids], test_labels),
    ]:
        assert isinstance(x, jax.Array) and isinstance(y, jax.Array)
        assert x.dtype == np.float32 and y.dtype == np.float32
        assert x.shape == (len(labels), 3072)
        expected_x = np.broadcast_to(expected_values[:, None], x.shape)
        np.testing.assert_allclose(x, expected_x, atol=1e-4)
        if subset:
            labels = [classes.index(label) for label in labels]
        expected_y = np.eye(len(classes) if subset else n_classes)[labels]
        np.testing.assert_array_equal(y, expected_y)
