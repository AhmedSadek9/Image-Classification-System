"""Shared DataLoader factory for the frozen flower dataset."""
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import FlowerDataset
from transforms import build_transform, IMAGE_SIZE


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(project_root, split, *, batch_size=16, augment=False,
                normalization='imagenet', image_size=IMAGE_SIZE, seed=42,
                num_workers=0, pin_memory=False, return_image_id=True):
    """Create a loader for one saved split, never re-splitting the dataset.

    Windows notebooks default to zero workers. Evaluation uses manifest order.
    Set the global seed before training for reproducible single-worker transforms.
    """
    if batch_size < 1 or num_workers < 0:
        raise ValueError('Invalid batch_size or num_workers')
    transform = build_transform(split, augment=augment,
                                normalization=normalization, image_size=image_size)
    dataset = FlowerDataset(project_root, split, transform=transform,
                            return_image_id=return_image_id)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'),
                      drop_last=False, num_workers=num_workers, pin_memory=pin_memory,
                      worker_init_fn=seed_worker, generator=generator)
