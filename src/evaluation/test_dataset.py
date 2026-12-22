"""Official test-only pipeline; no training data or GPU allocation on import."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader


def validate_test_data(data):
    images = np.asarray(data['data'])
    fine = np.asarray(data['fine_labels'])
    coarse = np.asarray(data['coarse_labels'])
    if images.shape != (10000, 3072) or images.dtype != np.uint8:
        raise ValueError('Invalid CIFAR-100 test image array')
    for labels, classes, count in ((fine, 100, 100), (coarse, 20, 500)):
        if labels.shape != (10000,) or labels.dtype.kind not in 'iu':
            raise ValueError('Invalid test labels')
        if np.any(labels < 0) or np.any(labels >= classes):
            raise ValueError('Label out of range')
        if not np.all(np.bincount(labels.astype(np.int64), minlength=classes) == count):
            raise ValueError('Unexpected test class distribution')
    mapping = []
    for index in range(100):
        groups = np.unique(coarse[fine == index])
        if len(groups) != 1:
            raise ValueError('Inconsistent fine/coarse mapping')
        mapping.append(int(groups[0]))
    return mapping


def build_test_loader(config):
    """Return (loader, manifest). Reads trusted local CIFAR pickle files only."""
    root = Path(__file__).resolve().parents[1] / 'datasets'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from cifar100_dataset import CIFAR100Dataset
    from cifar100_inspector import load_pickle_file
    from cifar100_transforms import load_normalization_statistics, build_eval_transform
    data = load_pickle_file('test')
    mapping = validate_test_data(data)
    meta = load_pickle_file('meta')
    fine_names = list(meta['fine_label_names'])
    coarse_names = list(meta['coarse_label_names'])
    for names, count in ((fine_names, 100), (coarse_names, 20)):
        if len(names) != count or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != count:
            raise ValueError('Invalid class metadata')
    mean, std = load_normalization_statistics()
    dataset = CIFAR100Dataset(data, transform=build_eval_transform(mean, std, image_size=config.image_size))
    loader = DataLoader(dataset, batch_size=config.batch_size, num_workers=config.num_workers,
                        shuffle=False, drop_last=False, pin_memory=config.pin_memory,
                        persistent_workers=False, generator=torch.Generator().manual_seed(config.seed))
    manifest = dict(dataset='cifar100', split='test', samples=len(dataset), batches=len(loader),
                    fine_names=fine_names, coarse_names=coarse_names, fine_to_coarse=mapping,
                    mean=list(mean), std=list(std), image_size=config.image_size,
                    shuffle=False, drop_last=False, augmentation=False)
    return loader, manifest


def validate_test_batch(batch, expected_start=0):
    images, labels, coarse, indices = (batch[k] for k in ('image','label','coarse_label','index'))
    n = len(images)
    if not n or images.shape != (n,3,32,32) or images.dtype != torch.float32 or not torch.isfinite(images).all():
        raise ValueError('Invalid test images')
    for values, limit in ((labels,100),(coarse,20),(indices,10000)):
        if values.shape != (n,) or values.dtype != torch.long or torch.any(values < 0) or torch.any(values >= limit):
            raise ValueError('Invalid test batch labels or indices')
    if not torch.equal(indices, torch.arange(expected_start, expected_start+n, device=indices.device)):
        raise ValueError('Unexpected sample order')
    return n
