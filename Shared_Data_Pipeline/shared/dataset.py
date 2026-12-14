"""Manifest-based image dataset for the Petals to the Metal project."""
from pathlib import Path, PurePosixPath
import csv
import hashlib
import json
from PIL import Image, ImageOps
from torch.utils.data import Dataset


def verify_contract(shared_dir):
    """Validate all frozen artifact fingerprints recorded in config.json."""
    shared_dir = Path(shared_dir)
    config = json.loads((shared_dir / 'config.json').read_text(encoding='utf-8'))
    required = {'train.csv', 'val.csv', 'test.csv', 'class_to_idx.json',
                'idx_to_class.json', 'train_indices.npy', 'val_indices.npy'}
    hashes = config['split_sha256']
    if not required.issubset(hashes):
        raise ValueError('Missing required artifact fingerprints')
    for name in sorted(required):
        actual = hashlib.sha256((shared_dir / name).read_bytes()).hexdigest()
        if actual != hashes[name]:
            raise ValueError(f'Artifact fingerprint mismatch: {name}')
    return config


class FlowerDataset(Dataset):
    """Load exactly one frozen split, keeping the original 0–103 labels.

    Returns (image, class_id), or (image, class_id, image_id) if requested.
    Without a transform, image is an oriented RGB PIL image.
    """

    def __init__(self, project_root, split, transform=None,
                 return_image_id=False, verify_hashes=True):
        if split not in {'train', 'val', 'test'}:
            raise ValueError(f'Unknown split: {split}')
        self.root = Path(project_root).resolve()
        self.raw_dir = self.root / 'data' / 'raw'
        shared = self.root / 'shared'
        self.split = split
        self.transform = transform
        self.return_image_id = return_image_id
        config = (verify_contract(shared) if verify_hashes else
                  json.loads((shared / 'config.json').read_text(encoding='utf-8')))
        self.num_classes = int(config['num_classes'])
        mapping = json.loads((shared / 'idx_to_class.json').read_text(encoding='utf-8'))
        self.idx_to_class = {int(k): v for k, v in mapping.items()}
        self.class_to_idx = json.loads((shared / 'class_to_idx.json').read_text(encoding='utf-8'))
        if (self.num_classes != 104 or set(self.idx_to_class) != set(range(104)) or
                len(self.class_to_idx) != 104 or
                self.class_to_idx != {v: k for k, v in self.idx_to_class.items()}):
            raise ValueError('Class mappings are inconsistent')
        self.classes = [self.idx_to_class[i] for i in range(self.num_classes)]
        with (shared / f'{split}.csv').open(encoding='utf-8-sig', newline='') as f:
            self.records = list(csv.DictReader(f))
        if len(self.records) != config[f'{split}_count']:
            raise ValueError(f'Unexpected number of {split} records')
        seen = set()
        self.targets = []
        for row in self.records:
            label = int(row['class_id'])
            path = PurePosixPath(row['relative_path'])
            source = 'test' if split == 'test' else 'train'
            if (path.is_absolute() or '..' in path.parts or '\\' in str(path) or ':' in str(path)
                    or len(path.parts) < 3 or path.parts[0] != source
                    or path.parts[1] != str(label)):
                raise ValueError(f'Invalid image path: {path}')
            if (label not in self.idx_to_class or row['class_name'] != self.idx_to_class[label]
                    or row['split'] != split or row['image_id'] != row['relative_path']
                    or row['image_id'] in seen):
                raise ValueError(f'Invalid manifest record: {row}')
            seen.add(row['image_id'])
            self.targets.append(label)
        if set(self.targets) != set(range(self.num_classes)):
            raise ValueError(f'Missing classes in {split} manifest')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        path = self.raw_dir / row['relative_path']
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        label = self.targets[index]
        if self.return_image_id:
            return image, label, row['image_id']
        return image, label
