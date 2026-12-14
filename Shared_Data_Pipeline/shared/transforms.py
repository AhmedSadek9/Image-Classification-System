"""Shared CNN preprocessing. Qwen-VL uses its own processor."""
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(split, *, augment=False, normalization='imagenet', image_size=IMAGE_SIZE):
    """Build a transform; reject augmentation for evaluation splits."""
    if split not in {'train', 'val', 'test'}:
        raise ValueError(f'Unknown split: {split}')
    if augment and split != 'train':
        raise ValueError('Random augmentation is allowed only for training')
    if normalization not in {'imagenet', 'none'}:
        raise ValueError(f'Unknown normalization: {normalization}')
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError('image_size must be a positive integer')
    ops = [T.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR, antialias=True)]
    if augment:
        ops.extend([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(15, interpolation=InterpolationMode.BILINEAR, fill=0),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0),
        ])
    ops.append(T.ToTensor())
    if normalization == 'imagenet':
        ops.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(ops)
