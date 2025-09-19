"""
Data Loading and Preprocessing Module for Underwater Domain Awareness
Handles both underwater image data and acoustic/sonar data preprocessing.
"""

import os
import cv2
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from typing import List, Tuple, Dict, Optional, Union
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
import json


class UnderwaterImageDataset(Dataset):
    """
    Dataset class for underwater object detection images
    Supports YOLO and COCO annotation formats
    """
    
    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        transform: Optional[A.Compose] = None,
        annotation_format: str = "coco",  # "coco" or "yolo"
        image_size: Tuple[int, int] = (640, 640)
    ):
        """
        Initialize underwater image dataset
        
        Args:
            image_dir: Directory containing images
            annotation_file: Path to annotation file (COCO JSON or YOLO txt)
            transform: Albumentations transform pipeline
            annotation_format: Either "coco" or "yolo"
            image_size: Target image size (height, width)
        """
        self.image_dir = image_dir
        self.annotation_file = annotation_file
        self.transform = transform
        self.annotation_format = annotation_format
        self.image_size = image_size
        
        # Class mapping for underwater objects
        self.classes = [
            'fish', 'shark', 'submarine', 'diver', 'coral', 'debris',
            'ship', 'anchor', 'seaweed', 'rock', 'unknown_object'
        ]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.image_paths, self.annotations = self._load_annotations()
    
    def _load_annotations(self) -> Tuple[List[str], List[Dict]]:
        """Load annotations based on format"""
        if self.annotation_format == "coco":
            return self._load_coco_annotations()
        elif self.annotation_format == "yolo":
            return self._load_yolo_annotations()
        else:
            raise ValueError(f"Unsupported annotation format: {self.annotation_format}")
    
    def _load_coco_annotations(self) -> Tuple[List[str], List[Dict]]:
        """Load COCO format annotations"""
        with open(self.annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        image_paths = []
        annotations = []
        
        # Create image ID to filename mapping
        id_to_filename = {img['id']: img['file_name'] for img in coco_data['images']}
        
        # Group annotations by image
        image_annotations = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in image_annotations:
                image_annotations[img_id] = []
            image_annotations[img_id].append(ann)
        
        for img_id, filename in id_to_filename.items():
            image_path = os.path.join(self.image_dir, filename)
            if os.path.exists(image_path):
                image_paths.append(image_path)
                annotations.append(image_annotations.get(img_id, []))
        
        return image_paths, annotations
    
    def _load_yolo_annotations(self) -> Tuple[List[str], List[Dict]]:
        """Load YOLO format annotations"""
        image_paths = []
        annotations = []
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        for filename in os.listdir(self.image_dir):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(self.image_dir, filename)
                annotation_path = os.path.join(
                    self.annotation_file, 
                    filename.rsplit('.', 1)[0] + '.txt'
                )
                
                if os.path.exists(annotation_path):
                    image_paths.append(image_path)
                    with open(annotation_path, 'r') as f:
                        yolo_annotations = []
                        for line in f.readlines():
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                yolo_annotations.append({
                                    'class_id': int(parts[0]),
                                    'x_center': float(parts[1]),
                                    'y_center': float(parts[2]),
                                    'width': float(parts[3]),
                                    'height': float(parts[4])
                                })
                        annotations.append(yolo_annotations)
        
        return image_paths, annotations
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get image and annotations"""
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        annotations = self.annotations[idx]
        
        # Convert annotations to proper format
        boxes, labels = self._process_annotations(annotations, image.shape)
        
        if self.transform:
            # Apply albumentations transforms
            transformed = self.transform(
                image=image,
                bboxes=boxes,
                class_labels=labels
            )
            image = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['class_labels']
        
        # Convert to tensor format
        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        
        return {
            'image': image,
            'boxes': boxes,
            'labels': labels,
            'image_path': image_path
        }
    
    def _process_annotations(self, annotations: List[Dict], image_shape: Tuple) -> Tuple[List, List]:
        """Process annotations to common format"""
        boxes = []
        labels = []
        
        h, w = image_shape[:2]
        
        for ann in annotations:
            if self.annotation_format == "coco":
                # COCO format: [x, y, width, height]
                x, y, width, height = ann['bbox']
                boxes.append([x, y, x + width, y + height])
                labels.append(ann['category_id'])
            elif self.annotation_format == "yolo":
                # YOLO format: normalized center coordinates
                x_center = ann['x_center'] * w
                y_center = ann['y_center'] * h
                width = ann['width'] * w
                height = ann['height'] * h
                
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2
                
                boxes.append([x1, y1, x2, y2])
                labels.append(ann['class_id'])
        
        return boxes, labels


class AcousticDataset(Dataset):
    """
    Dataset class for acoustic/sonar intrusion detection
    Processes audio files to spectrograms for CNN/Transformer models
    """
    
    def __init__(
        self,
        audio_dir: str,
        labels_file: str,
        sample_rate: int = 22050,
        duration: float = 5.0,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        augment: bool = True
    ):
        """
        Initialize acoustic dataset
        
        Args:
            audio_dir: Directory containing audio files
            labels_file: CSV file with audio file names and labels
            sample_rate: Target sample rate for audio
            duration: Duration of audio clips in seconds
            n_mels: Number of mel frequency bins
            n_fft: FFT window size
            hop_length: Hop length for STFT
            augment: Whether to apply audio augmentation
        """
        self.audio_dir = audio_dir
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_samples = int(sample_rate * duration)
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.augment = augment
        
        # Load labels
        self.labels_df = pd.read_csv(labels_file)
        self.class_names = ['normal', 'intrusion', 'marine_life', 'mechanical', 'unknown']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}
    
    def __len__(self) -> int:
        return len(self.labels_df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get audio spectrogram and label"""
        row = self.labels_df.iloc[idx]
        audio_file = row['filename']
        label = row['label']
        
        audio_path = os.path.join(self.audio_dir, audio_file)
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        # Pad or trim to fixed length
        audio = self._pad_or_trim_audio(audio)
        
        # Apply augmentation
        if self.augment:
            audio = self._augment_audio(audio)
        
        # Convert to spectrogram
        spectrogram = self._audio_to_spectrogram(audio)
        
        # Convert label to index
        label_idx = self.class_to_idx.get(label, self.class_to_idx['unknown'])
        
        return {
            'spectrogram': torch.tensor(spectrogram, dtype=torch.float32),
            'label': torch.tensor(label_idx, dtype=torch.int64),
            'audio_path': audio_path
        }
    
    def _pad_or_trim_audio(self, audio: np.ndarray) -> np.ndarray:
        """Pad or trim audio to fixed length"""
        if len(audio) > self.n_samples:
            # Trim
            start = np.random.randint(0, len(audio) - self.n_samples)
            audio = audio[start:start + self.n_samples]
        elif len(audio) < self.n_samples:
            # Pad
            padding = self.n_samples - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        
        return audio
    
    def _augment_audio(self, audio: np.ndarray) -> np.ndarray:
        """Apply audio augmentation"""
        # Random gain
        if np.random.random() < 0.5:
            gain = np.random.uniform(0.7, 1.3)
            audio = audio * gain
        
        # Add noise
        if np.random.random() < 0.3:
            noise = np.random.normal(0, 0.005, len(audio))
            audio = audio + noise
        
        # Time shifting
        if np.random.random() < 0.5:
            shift = np.random.randint(-self.sample_rate // 4, self.sample_rate // 4)
            audio = np.roll(audio, shift)
        
        return audio
    
    def _audio_to_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Convert audio to mel spectrogram"""
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Convert to log scale
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to [0, 1]
        log_mel_spec = (log_mel_spec - log_mel_spec.min()) / (log_mel_spec.max() - log_mel_spec.min())
        
        return log_mel_spec


def get_underwater_transforms(image_size: Tuple[int, int], is_training: bool = True) -> A.Compose:
    """
    Get albumentations transforms for underwater images
    
    Args:
        image_size: Target image size (height, width)
        is_training: Whether to apply training augmentations
    
    Returns:
        Albumentations compose transform
    """
    if is_training:
        transforms_list = [
            A.Resize(height=image_size[0], width=image_size[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.5),
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.3),
                A.MedianBlur(blur_limit=3, p=0.3),
            ], p=0.3),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.3),
            ], p=0.3),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]
    else:
        transforms_list = [
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]
    
    return A.Compose(
        transforms_list,
        bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels'])
    )


def create_sample_data():
    """
    Create sample dataset structure and files for testing
    This function helps teams get started quickly
    """
    # Create sample image annotations (COCO format)
    sample_coco = {
        "images": [
            {"id": 1, "file_name": "underwater_001.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "underwater_002.jpg", "width": 640, "height": 480}
        ],
        "annotations": [
            {
                "id": 1, "image_id": 1, "category_id": 0, 
                "bbox": [100, 100, 200, 150], "area": 30000
            },
            {
                "id": 2, "image_id": 2, "category_id": 1, 
                "bbox": [150, 120, 180, 200], "area": 36000
            }
        ],
        "categories": [
            {"id": 0, "name": "fish"},
            {"id": 1, "name": "shark"}
        ]
    }
    
    # Create sample audio labels
    sample_audio_labels = pd.DataFrame({
        'filename': ['hydrophone_001.wav', 'hydrophone_002.wav', 'sonar_001.wav'],
        'label': ['normal', 'intrusion', 'marine_life'],
        'duration': [5.0, 5.0, 5.0]
    })
    
    return sample_coco, sample_audio_labels


if __name__ == "__main__":
    # Example usage and testing
    print("Testing Underwater Domain Awareness Data Loader...")
    
    # Create sample data
    sample_coco, sample_audio_labels = create_sample_data()
    
    # Save sample files
    os.makedirs("data/annotations", exist_ok=True)
    with open("data/annotations/sample_coco.json", "w") as f:
        json.dump(sample_coco, f, indent=2)
    
    sample_audio_labels.to_csv("data/annotations/sample_audio_labels.csv", index=False)
    
    print("Sample data files created successfully!")
    print("- Image annotations: data/annotations/sample_coco.json")
    print("- Audio labels: data/annotations/sample_audio_labels.csv")