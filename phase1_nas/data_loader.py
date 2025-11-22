"""
Data loading utilities for CIFAR-10 and other datasets
Includes augmentation, preprocessing, and dataset splitting
"""

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
import torchvision
import torchvision.transforms as transforms
import numpy as np
from typing import Tuple, Optional
import os


class CIFAR10DataLoader:
    """
    CIFAR-10 data loader with configurable augmentation
    """
    
    def __init__(self, data_root: str = './data/cifar10', 
                 batch_size: int = 128, 
                 num_workers: int = 4,
                 download: bool = True):
        """
        Initialize CIFAR-10 data loader
        
        Args:
            data_root: Root directory for data
            batch_size: Batch size
            num_workers: Number of data loading workers
            download: Whether to download dataset if not present
        """
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.download = download
        
        # CIFAR-10 statistics
        self.mean = (0.4914, 0.4822, 0.4465)
        self.std = (0.2023, 0.1994, 0.2010)
        
        # Class names
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
    
    def get_transforms(self, train: bool = True, augment: bool = True):
        """
        Get data transforms
        
        Args:
            train: Whether for training
            augment: Whether to apply augmentation
        
        Returns:
            Transform composition
        """
        if train and augment:
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2
                ),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std)
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std)
            ])
        
        return transform
    
    def get_train_loader(self, augment: bool = True, shuffle: bool = True) -> DataLoader:
        """
        Get training data loader
        
        Args:
            augment: Whether to apply augmentation
            shuffle: Whether to shuffle data
        
        Returns:
            Training DataLoader
        """
        transform = self.get_transforms(train=True, augment=augment)
        
        trainset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=True,
            download=self.download,
            transform=transform
        )
        
        train_loader = DataLoader(
            trainset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=False
        )
        
        return train_loader
    
    def get_val_loader(self, batch_size: Optional[int] = None) -> DataLoader:
        """
        Get validation/test data loader
        
        Args:
            batch_size: Batch size (uses class default if None)
        
        Returns:
            Validation DataLoader
        """
        transform = self.get_transforms(train=False, augment=False)
        
        testset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=False,
            download=self.download,
            transform=transform
        )
        
        val_loader = DataLoader(
            testset,
            batch_size=batch_size or self.batch_size * 2,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False
        )
        
        return val_loader
    
    def get_train_val_split(self, val_ratio: float = 0.1) -> Tuple[DataLoader, DataLoader]:
        """
        Split training data into train and validation
        
        Args:
            val_ratio: Ratio of validation data
        
        Returns:
            Tuple of (train_loader, val_loader)
        """
        transform_train = self.get_transforms(train=True, augment=True)
        transform_val = self.get_transforms(train=False, augment=False)
        
        # Load full training set
        full_trainset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=True,
            download=self.download,
            transform=transform_train
        )
        
        # Split indices
        num_train = len(full_trainset)
        num_val = int(num_train * val_ratio)
        num_train = num_train - num_val
        
        train_subset, val_subset = random_split(
            full_trainset,
            [num_train, num_val],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Change validation transform
        val_dataset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=True,
            download=False,
            transform=transform_val
        )
        val_subset.dataset = val_dataset
        
        train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=self.num_workers
        )
        
        return train_loader, val_loader
    
    def get_subset_loader(self, num_samples: int, train: bool = True) -> DataLoader:
        """
        Get a subset of data for quick testing
        
        Args:
            num_samples: Number of samples
            train: Whether to use training set
        
        Returns:
            Subset DataLoader
        """
        transform = self.get_transforms(train=train, augment=train)
        
        dataset = torchvision.datasets.CIFAR10(
            root=self.data_root,
            train=train,
            download=self.download,
            transform=transform
        )
        
        # Random subset
        indices = torch.randperm(len(dataset))[:num_samples]
        subset = Subset(dataset, indices)
        
        loader = DataLoader(
            subset,
            batch_size=min(self.batch_size, num_samples),
            shuffle=train,
            num_workers=self.num_workers
        )
        
        return loader


class CustomAugmentation:
    """
    Custom augmentation strategies
    """
    
    @staticmethod
    def get_cutout_transform(n_holes: int = 1, length: int = 16):
        """
        Get Cutout augmentation
        
        Args:
            n_holes: Number of holes to cut
            length: Length of each hole
        
        Returns:
            Cutout transform
        """
        class Cutout:
            def __init__(self, n_holes, length):
                self.n_holes = n_holes
                self.length = length
            
            def __call__(self, img):
                h, w = img.size(1), img.size(2)
                mask = np.ones((h, w), np.float32)
                
                for _ in range(self.n_holes):
                    y = np.random.randint(h)
                    x = np.random.randint(w)
                    
                    y1 = np.clip(y - self.length // 2, 0, h)
                    y2 = np.clip(y + self.length // 2, 0, h)
                    x1 = np.clip(x - self.length // 2, 0, w)
                    x2 = np.clip(x + self.length // 2, 0, w)
                    
                    mask[y1:y2, x1:x2] = 0.
                
                mask = torch.from_numpy(mask)
                mask = mask.expand_as(img)
                img = img * mask
                
                return img
        
        return Cutout(n_holes, length)
    
    @staticmethod
    def get_autoaugment_transform():
        """
        Get AutoAugment for CIFAR-10
        
        Returns:
            AutoAugment transform
        """
        return transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10)
    
    @staticmethod
    def get_randaugment_transform(num_ops: int = 2, magnitude: int = 9):
        """
        Get RandAugment
        
        Args:
            num_ops: Number of operations to apply
            magnitude: Magnitude of operations
        
        Returns:
            RandAugment transform
        """
        return transforms.RandAugment(num_ops=num_ops, magnitude=magnitude)


def visualize_batch(loader: DataLoader, num_images: int = 16, save_path: str = None):
    """
    Visualize a batch of images
    
    Args:
        loader: DataLoader
        num_images: Number of images to show
        save_path: Optional path to save figure
    """
    import matplotlib.pyplot as plt
    
    # Get a batch
    images, labels = next(iter(loader))
    
    # Denormalize
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)
    
    # Plot
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    for idx in range(min(num_images, len(images))):
        img = images[idx].permute(1, 2, 0).numpy()
        axes[idx].imshow(img)
        axes[idx].set_title(classes[labels[idx]])
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.show()


def get_class_distribution(loader: DataLoader) -> dict:
    """
    Get class distribution in dataset
    
    Args:
        loader: DataLoader
    
    Returns:
        Dictionary with class counts
    """
    class_counts = {}
    
    for _, labels in loader:
        for label in labels:
            label_item = label.item()
            class_counts[label_item] = class_counts.get(label_item, 0) + 1
    
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
    
    distribution = {classes[k]: v for k, v in sorted(class_counts.items())}
    
    return distribution


def create_imbalanced_dataset(loader: DataLoader, imbalance_ratio: float = 0.1):
    """
    Create imbalanced version of dataset
    
    Args:
        loader: Original DataLoader
        imbalance_ratio: Ratio for minority classes
    
    Returns:
        New DataLoader with imbalanced data
    """
    # This is a placeholder for creating imbalanced datasets
    # Useful for testing robustness
    pass


if __name__ == '__main__':
    # Test data loader
    print("Testing CIFAR-10 DataLoader...")
    
    data_loader = CIFAR10DataLoader(
        data_root='./data/cifar10',
        batch_size=64,
        num_workers=2
    )
    
    # Get loaders
    train_loader = data_loader.get_train_loader()
    val_loader = data_loader.get_val_loader()
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Get class distribution
    print("\nClass distribution:")
    dist = get_class_distribution(train_loader)
    for class_name, count in dist.items():
        print(f"  {class_name}: {count}")
    
    # Visualize
    print("\nVisualizing batch...")
    visualize_batch(train_loader, num_images=16, save_path='data_visualization.png')