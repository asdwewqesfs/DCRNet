"""Dataset loaders and data augmentation for DCRNet.

Boundary supervision is generated online from ground-truth masks via a 3x3
morphological gradient during training (see utils/losses.py), so no external
edge annotation files are required.
"""

import os
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode

Image.MAX_IMAGE_PIXELS = None

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def random_horizontal_flip(image, mask):
    if random.random() > 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
    return image, mask


def random_border_crop(image, mask, border_ratio=0.1):
    """Randomly crop up to border_ratio along image boundaries."""
    w, h = image.size
    border = max(1, int(min(w, h) * border_ratio))
    if w <= border + 2 or h <= border + 2:
        return image, mask
    crop_w = np.random.randint(w - border, w)
    crop_h = np.random.randint(h - border, h)
    region = (
        (w - crop_w) >> 1,
        (h - crop_h) >> 1,
        (w + crop_w) >> 1,
        (h + crop_h) >> 1,
    )
    return image.crop(region), mask.crop(region)


def random_rotation(image, mask, max_angle=15, prob=0.3):
    """Random rotation within [-max_angle, max_angle] degrees."""
    if random.random() < prob:
        angle = np.random.randint(-max_angle, max_angle)
        image = image.rotate(angle, resample=Image.BICUBIC)
        mask = mask.rotate(angle, resample=Image.NEAREST)
    return image, mask


def color_jitter_enhance(image):
    """Random brightness, contrast, saturation, and sharpness perturbation."""
    image = ImageEnhance.Brightness(image).enhance(random.randint(5, 15) / 10.0)
    image = ImageEnhance.Contrast(image).enhance(random.randint(5, 15) / 10.0)
    image = ImageEnhance.Color(image).enhance(random.randint(0, 20) / 10.0)
    image = ImageEnhance.Sharpness(image).enhance(random.randint(0, 30) / 10.0)
    return image


class CODTrainDataset(data.Dataset):
    """Training dataset for Camouflaged Object Detection (RGB image + binary GT mask)."""

    def __init__(self, image_root, gt_root, train_size=416):
        self.train_size = train_size

        raw_images = sorted(
            os.path.join(image_root, f)
            for f in os.listdir(image_root)
            if f.lower().endswith(VALID_EXTS)
        )
        raw_gts = sorted(
            os.path.join(gt_root, f)
            for f in os.listdir(gt_root)
            if f.lower().endswith(VALID_EXTS)
        )
        assert len(raw_images) == len(raw_gts), (
            f"Image/GT count mismatch: {len(raw_images)} images vs. {len(raw_gts)} masks."
        )

        self.images, self.gts = [], []
        for img_path, gt_path in zip(raw_images, raw_gts):
            with Image.open(img_path) as img, Image.open(gt_path) as gt:
                if img.size == gt.size:
                    self.images.append(img_path)
                    self.gts.append(gt_path)

        self.img_transform = transforms.Compose(
            [
                transforms.Resize((train_size, train_size), interpolation=InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.gt_transform = transforms.Compose(
            [
                transforms.Resize((train_size, train_size), interpolation=InterpolationMode.BILINEAR),
                transforms.ToTensor(),
            ]
        )

    @staticmethod
    def _load_rgb(path):
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")

    @staticmethod
    def _load_gray(path):
        with open(path, "rb") as f:
            return Image.open(f).convert("L")

    def __getitem__(self, index):
        image = self._load_rgb(self.images[index])
        gt = self._load_gray(self.gts[index])

        image, gt = random_horizontal_flip(image, gt)
        image, gt = random_border_crop(image, gt, border_ratio=0.1)
        image, gt = random_rotation(image, gt, max_angle=15, prob=0.3)
        image = color_jitter_enhance(image)

        return self.img_transform(image), self.gt_transform(gt)

    def __len__(self):
        return len(self.images)


def get_train_loader(
    image_root,
    gt_root,
    batch_size=16,
    train_size=416,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
):
    dataset = CODTrainDataset(image_root=image_root, gt_root=gt_root, train_size=train_size)
    return data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        worker_init_fn=_worker_init_fn,
        persistent_workers=(num_workers > 0),
    )


class CODTestDataset:
    """Platform-independent test dataset iterator.

    Supports both benchmark evaluation (image_root + gt_root) and standalone
    inference on custom RGB images (gt_root=None).
    """

    def __init__(self, image_root, gt_root=None, test_size=416):
        self.test_size = test_size
        self.images = sorted(
            os.path.join(image_root, f)
            for f in os.listdir(image_root)
            if f.lower().endswith(VALID_EXTS)
        )
        if gt_root is not None and os.path.isdir(gt_root):
            self.gts = sorted(
                os.path.join(gt_root, f)
                for f in os.listdir(gt_root)
                if f.lower().endswith(VALID_EXTS)
            )
            assert len(self.images) == len(self.gts), (
                f"Test image/GT count mismatch in {image_root}: "
                f"{len(self.images)} vs. {len(self.gts)}."
            )
        else:
            self.gts = None

        self.transform = transforms.Compose(
            [
                transforms.Resize((test_size, test_size), interpolation=InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.size = len(self.images)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        img_path = self.images[index]
        with open(img_path, "rb") as f:
            img_pil = Image.open(f).convert("RGB")

        orig_w, orig_h = img_pil.size
        image = self.transform(img_pil).unsqueeze(0)

        gt = None
        if self.gts is not None:
            with open(self.gts[index], "rb") as f:
                gt = np.asarray(Image.open(f).convert("L"), dtype=np.float32)

        stem = os.path.splitext(os.path.basename(img_path))[0]
        save_name = f"{stem}.png"
        return image, gt, (orig_h, orig_w), save_name
