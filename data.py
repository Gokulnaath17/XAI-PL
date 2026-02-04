"""
Data Pipeline for Chest X-ray Images
Handles data loading, preprocessing, and augmentation
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, default_collate
from torchvision import transforms
from typing import Tuple, Optional, Dict, List
import json


class ChestXrayDataset(Dataset):
    """
    Dataset class for chest X-ray images with optional bounding box annotations
    """
    
    def __init__(
        self,
        data_dir: str,
        image_list: List[str],
        labels: np.ndarray,
        bbox_annotations: Optional[Dict] = None,
        transform: Optional[transforms.Compose] = None,
        image_size: Tuple[int, int] = (224, 224)
    ):
        """
        Args:
            data_dir: Root directory containing images
            image_list: List of image filenames
            labels: Multi-label array (N x num_classes)
            bbox_annotations: Dictionary mapping image_id -> list of bboxes
            transform: Torchvision transforms
            image_size: Target image size
        """
        self.data_dir = data_dir
        self.image_list = image_list
        self.labels = labels
        self.bbox_annotations = bbox_annotations or {}
        self.transform = transform
        self.image_size = image_size
        
    def __len__(self) -> int:
        return len(self.image_list)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Load image
        img_name = self.image_list[idx]
        img_path = os.path.join(self.data_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return black image as fallback
            image = Image.new('RGB', self.image_size, color='black')
        
        # Get label
        label = torch.FloatTensor(self.labels[idx])
        
        # Get bounding boxes if available
        bboxes = self.bbox_annotations.get(img_name, [])
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': label,
            'image_name': img_name,
            'bboxes': bboxes,
            'idx': idx
        }


def get_transforms(
    image_size: Tuple[int, int] = (224, 224),
    normalize_mean: List[float] = [0.485, 0.456, 0.406],
    normalize_std: List[float] = [0.229, 0.224, 0.225],
    augment: bool = False
) -> transforms.Compose:
    """
    Get image preprocessing transforms
    
    Args:
        image_size: Target image size
        normalize_mean: Mean for normalization
        normalize_std: Std for normalization
        augment: Whether to apply data augmentation
        
    Returns:
        Composed transforms
    """
    transform_list = [
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=normalize_mean, std=normalize_std)
    ]
    
    if augment:
        # Add augmentation for training (not used in XAI evaluation)
        transform_list.insert(1, transforms.RandomHorizontalFlip(p=0.5))
        transform_list.insert(2, transforms.RandomRotation(10))
    
    return transforms.Compose(transform_list)


def create_synthetic_dataset(
    num_samples: int = 100,
    num_classes: int = 14,
    image_size: Tuple[int, int] = (224, 224),
    with_bbox: bool = True
) -> Tuple[List[np.ndarray], np.ndarray, Optional[Dict]]:
    """
    Create synthetic dataset for testing
    
    Args:
        num_samples: Number of samples to generate
        num_classes: Number of disease classes
        image_size: Image dimensions
        with_bbox: Whether to generate bounding boxes
        
    Returns:
        Tuple of (images, labels, bbox_annotations)
    """
    print(f"Creating synthetic dataset with {num_samples} samples...")
    
    # Generate random images
    images = []
    for i in range(num_samples):
        # Create grayscale-like RGB image with some structure
        img = np.random.randint(0, 255, size=(*image_size, 3), dtype=np.uint8)
        # Add some structured features (simulating lung fields)
        center_y, center_x = image_size[0] // 2, image_size[1] // 2
        y, x = np.ogrid[:image_size[0], :image_size[1]]
        mask = ((x - center_x)**2 + (y - center_y)**2) < (image_size[0] // 3)**2
        img[mask] = img[mask] * 0.7 + 50
        images.append(img)
    
    # Generate random multi-label annotations
    labels = (np.random.rand(num_samples, num_classes) > 0.85).astype(np.float32)
    # Ensure at least one positive label per sample
    for i in range(num_samples):
        if labels[i].sum() == 0:
            labels[i, np.random.randint(0, num_classes)] = 1.0
    
    # Generate bounding boxes
    bbox_annotations = {}
    if with_bbox:
        for i in range(num_samples):
            # Find positive classes
            positive_classes = np.where(labels[i] == 1)[0]
            bboxes = []
            for cls_idx in positive_classes:
                # Random bbox
                x1 = np.random.randint(0, image_size[1] // 2)
                y1 = np.random.randint(0, image_size[0] // 2)
                w = np.random.randint(image_size[1] // 4, image_size[1] // 2)
                h = np.random.randint(image_size[0] // 4, image_size[0] // 2)
                bboxes.append({
                    'class': int(cls_idx),
                    'bbox': [x1, y1, x1 + w, y1 + h]  # [x1, y1, x2, y2]
                })
            bbox_annotations[f"image_{i:04d}.png"] = bboxes
    
    return images, labels, bbox_annotations if with_bbox else None


class SyntheticChestXrayDataset(Dataset):
    """
    Synthetic dataset for testing the pipeline
    """
    
    def __init__(
        self,
        num_samples: int = 100,
        num_classes: int = 14,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[transforms.Compose] = None,
        with_bbox: bool = True
    ):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        self.transform = transform
        
        # Generate synthetic data
        self.images, self.labels, self.bbox_annotations = create_synthetic_dataset(
            num_samples, num_classes, image_size, with_bbox
        )
        
        self.image_list = [f"image_{i:04d}.png" for i in range(num_samples)]
        
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Get image
        img_array = self.images[idx]
        image = Image.fromarray(img_array, mode='RGB')
        
        # Get label
        label = torch.FloatTensor(self.labels[idx])
        
        # Get bounding boxes
        img_name = self.image_list[idx]
        bboxes = self.bbox_annotations.get(img_name, []) if self.bbox_annotations else []
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': label,
            'image_name': img_name,
            'bboxes': bboxes,
            'idx': idx
        }


def custom_collate(batch):
    """
    Custom collate function to handle variable-length bounding boxes
    """
    batch = list(filter(lambda x: x is not None, batch))
    return {
        'image': default_collate([item['image'] for item in batch]),
        'label': default_collate([item['label'] for item in batch]),
        'image_name': [item['image_name'] for item in batch],
        'bboxes': [item['bboxes'] for item in batch],
        'idx': default_collate([item['idx'] for item in batch])
    }

def get_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 4
) -> DataLoader:
    """
    Create DataLoader from dataset
    
    Args:
        dataset: PyTorch Dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of workers for data loading
        
    Returns:
        DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate
    )


def load_chestxray14_metadata(data_dir: str) -> Tuple[pd.DataFrame, Dict]:
    """
    Load ChestX-ray14 metadata and bounding boxes
    
    Args:
        data_dir: Directory containing metadata files
        
    Returns:
        Tuple of (metadata_df, bbox_annotations)
    """
    # This is a placeholder - actual implementation depends on dataset structure
    # Expected files:
    # - Data_Entry_2017.csv: Image labels
    # - BBox_List_2017.csv: Bounding box annotations
    
    metadata_path = os.path.join(data_dir, 'Data_Entry_2017.csv')
    bbox_path = os.path.join(data_dir, 'BBox_List_2017.csv')
    
    bbox_annotations = {}
    
    # Load metadata if exists
    if os.path.exists(metadata_path):
        metadata_df = pd.read_csv(metadata_path)
    else:
        print(f"Metadata file not found at {metadata_path}")
        print("Using synthetic data instead")
        return None, None
    
    # Load bounding boxes if exist
    if os.path.exists(bbox_path):
        bbox_df = pd.read_csv(bbox_path)
        # Process bounding boxes
        for _, row in bbox_df.iterrows():
            img_name = row['Image Index']
            if img_name not in bbox_annotations:
                bbox_annotations[img_name] = []
            bbox_annotations[img_name].append({
                'class': row['Finding Label'],
                'bbox': [row['Bbox [x'], row['y'], row['w'], row['h]']]
            })
    
    return metadata_df, bbox_annotations


if __name__ == "__main__":
    # Test synthetic dataset
    print("Testing Synthetic Dataset...")
    
    transform = get_transforms(image_size=(224, 224))
    dataset = SyntheticChestXrayDataset(
        num_samples=10,
        num_classes=14,
        transform=transform,
        with_bbox=True
    )
    
    dataloader = get_dataloader(dataset, batch_size=4, shuffle=False)
    
    for batch in dataloader:
        print(f"Batch shapes:")
        print(f"  Images: {batch['image'].shape}")
        print(f"  Labels: {batch['label'].shape}")
        print(f"  Number of samples: {len(batch['image_name'])}")
        print(f"  Sample has {len(batch['bboxes'][0])} bounding boxes")
        break
    
    print("\nData pipeline test successful!")
