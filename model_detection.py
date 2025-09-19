"""
Object Detection Models for Underwater Domain Awareness
Implements YOLO and Faster R-CNN models for underwater object detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import cv2
from ultralytics import YOLO
import os
import yaml
from pathlib import Path


class UnderwaterYOLO:
    """
    YOLO model wrapper for underwater object detection
    Uses Ultralytics YOLOv8 with custom training for underwater scenarios
    """
    
    def __init__(
        self,
        model_size: str = "yolov8n",  # yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
        num_classes: int = 11,
        pretrained: bool = True,
        device: str = "auto"
    ):
        """
        Initialize YOLO model for underwater detection
        
        Args:
            model_size: YOLO model variant
            num_classes: Number of underwater object classes
            pretrained: Whether to use pretrained weights
            device: Device to run model on
        """
        self.model_size = model_size
        self.num_classes = num_classes
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize YOLO model
        if pretrained:
            self.model = YOLO(f"{model_size}.pt")
        else:
            self.model = YOLO(f"{model_size}.yaml")
        
        # Underwater object classes
        self.class_names = [
            'fish', 'shark', 'submarine', 'diver', 'coral', 'debris',
            'ship', 'anchor', 'seaweed', 'rock', 'unknown_object'
        ]
        
        # Configuration for underwater domain
        self.underwater_config = {
            'imgsz': 640,
            'conf': 0.25,
            'iou': 0.45,
            'max_det': 1000,
            'augment': True,
            'agnostic_nms': False,
        }
    
    def create_config_file(self, data_path: str, save_path: str = "underwater_config.yaml"):
        """
        Create YOLO configuration file for underwater dataset
        
        Args:
            data_path: Path to dataset
            save_path: Path to save config file
        """
        config = {
            'path': data_path,
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': self.num_classes,
            'names': self.class_names
        }
        
        with open(save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        return save_path
    
    def train(
        self,
        data_config: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        patience: int = 50,
        save_dir: str = "runs/detect/train",
        **kwargs
    ) -> Dict:
        """
        Train YOLO model on underwater dataset
        
        Args:
            data_config: Path to dataset configuration YAML
            epochs: Number of training epochs
            batch_size: Batch size for training
            img_size: Input image size
            patience: Early stopping patience
            save_dir: Directory to save results
            **kwargs: Additional training arguments
        
        Returns:
            Training results dictionary
        """
        results = self.model.train(
            data=data_config,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            patience=patience,
            project=save_dir,
            device=self.device,
            verbose=True,
            **kwargs
        )
        
        return results
    
    def validate(self, data_config: str, **kwargs) -> Dict:
        """Validate model performance"""
        results = self.model.val(data=data_config, device=self.device, **kwargs)
        return results
    
    def predict(
        self,
        source: Union[str, np.ndarray, List],
        conf: float = 0.25,
        iou: float = 0.45,
        **kwargs
    ) -> List[Dict]:
        """
        Run inference on images
        
        Args:
            source: Image source (path, array, or list)
            conf: Confidence threshold
            iou: IoU threshold for NMS
            **kwargs: Additional prediction arguments
        
        Returns:
            List of detection results
        """
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            device=self.device,
            **kwargs
        )
        
        return self._process_results(results)
    
    def _process_results(self, results) -> List[Dict]:
        """Process YOLO results to standard format"""
        processed_results = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                scores = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                
                detections = []
                for box, score, cls in zip(boxes, scores, classes):
                    detections.append({
                        'bbox': box.tolist(),
                        'score': float(score),
                        'class_id': int(cls),
                        'class_name': self.class_names[cls] if cls < len(self.class_names) else 'unknown'
                    })
                
                processed_results.append({
                    'detections': detections,
                    'image_shape': result.orig_shape
                })
            else:
                processed_results.append({'detections': [], 'image_shape': result.orig_shape})
        
        return processed_results
    
    def export(self, format: str = "onnx", **kwargs):
        """Export model to different formats"""
        return self.model.export(format=format, **kwargs)
    
    def load_weights(self, weights_path: str):
        """Load custom weights"""
        self.model = YOLO(weights_path)


class UnderwaterFasterRCNN(nn.Module):
    """
    Faster R-CNN model for underwater object detection
    Based on torchvision implementation with underwater-specific modifications
    """
    
    def __init__(
        self,
        num_classes: int = 11,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        trainable_backbone_layers: int = 3,
        anchor_sizes: Tuple = ((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios: Tuple = ((0.5, 1.0, 2.0),) * 5
    ):
        """
        Initialize Faster R-CNN for underwater detection
        
        Args:
            num_classes: Number of classes (including background)
            backbone_name: Backbone architecture
            pretrained: Use pretrained backbone
            trainable_backbone_layers: Number of trainable backbone layers
            anchor_sizes: Anchor sizes for RPN
            aspect_ratios: Aspect ratios for anchors
        """
        super(UnderwaterFasterRCNN, self).__init__()
        
        self.num_classes = num_classes + 1  # +1 for background
        self.class_names = [
            'background', 'fish', 'shark', 'submarine', 'diver', 'coral', 
            'debris', 'ship', 'anchor', 'seaweed', 'rock', 'unknown_object'
        ]
        
        # Create model with custom anchor configuration for underwater scenes
        self.model = fasterrcnn_resnet50_fpn(
            pretrained=pretrained,
            trainable_backbone_layers=trainable_backbone_layers,
            rpn_anchor_generator=self._create_anchor_generator(anchor_sizes, aspect_ratios)
        )
        
        # Replace classifier head for underwater classes
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
        
        # Underwater-specific model modifications
        self._apply_underwater_modifications()
    
    def _create_anchor_generator(self, anchor_sizes, aspect_ratios):
        """Create anchor generator optimized for underwater objects"""
        from torchvision.models.detection.rpn import AnchorGenerator
        
        return AnchorGenerator(
            sizes=anchor_sizes,
            aspect_ratios=aspect_ratios
        )
    
    def _apply_underwater_modifications(self):
        """Apply underwater-specific modifications to the model"""
        # Modify RPN parameters for underwater scenarios
        self.model.rpn.head.conv = nn.Conv2d(
            self.model.rpn.head.conv.in_channels,
            self.model.rpn.head.conv.out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        # Add underwater-specific data augmentation in training mode
        self.underwater_transform = UnderwaterTransform()
    
    def forward(self, images, targets=None):
        """Forward pass"""
        if self.training and targets is not None:
            # Apply underwater-specific augmentation during training
            images = [self.underwater_transform(img) for img in images]
        
        return self.model(images, targets)
    
    def predict(
        self,
        images: Union[torch.Tensor, List[torch.Tensor]],
        score_threshold: float = 0.5,
        nms_threshold: float = 0.5
    ) -> List[Dict]:
        """
        Run inference on images
        
        Args:
            images: Input images
            score_threshold: Score threshold for detections
            nms_threshold: NMS threshold
        
        Returns:
            List of detection results
        """
        self.eval()
        
        with torch.no_grad():
            predictions = self.model(images)
        
        # Post-process predictions
        processed_results = []
        for pred in predictions:
            # Filter by score threshold
            valid_indices = pred['scores'] > score_threshold
            
            boxes = pred['boxes'][valid_indices].cpu().numpy()
            scores = pred['scores'][valid_indices].cpu().numpy()
            labels = pred['labels'][valid_indices].cpu().numpy()
            
            # Apply NMS
            keep_indices = self._apply_nms(boxes, scores, nms_threshold)
            
            detections = []
            for idx in keep_indices:
                detections.append({
                    'bbox': boxes[idx].tolist(),
                    'score': float(scores[idx]),
                    'class_id': int(labels[idx]),
                    'class_name': self.class_names[labels[idx]] if labels[idx] < len(self.class_names) else 'unknown'
                })
            
            processed_results.append({'detections': detections})
        
        return processed_results
    
    def _apply_nms(self, boxes: np.ndarray, scores: np.ndarray, threshold: float) -> List[int]:
        """Apply Non-Maximum Suppression"""
        from torchvision.ops import nms
        
        boxes_tensor = torch.from_numpy(boxes)
        scores_tensor = torch.from_numpy(scores)
        
        keep_indices = nms(boxes_tensor, scores_tensor, threshold)
        return keep_indices.cpu().numpy().tolist()


class UnderwaterTransform:
    """Underwater-specific image transformations"""
    
    def __init__(self):
        self.color_transforms = [
            self._blue_green_enhancement,
            self._contrast_enhancement,
            self._histogram_equalization
        ]
    
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Apply random underwater transformation"""
        if torch.rand(1) < 0.3:  # Apply with 30% probability
            transform_fn = np.random.choice(self.color_transforms)
            image = transform_fn(image)
        return image
    
    def _blue_green_enhancement(self, image: torch.Tensor) -> torch.Tensor:
        """Enhance blue-green channels typical in underwater images"""
        enhanced = image.clone()
        enhanced[1] *= 1.1  # Green channel
        enhanced[2] *= 1.2  # Blue channel
        return torch.clamp(enhanced, 0, 1)
    
    def _contrast_enhancement(self, image: torch.Tensor) -> torch.Tensor:
        """Enhance contrast for underwater visibility"""
        mean = image.mean()
        return torch.clamp((image - mean) * 1.2 + mean, 0, 1)
    
    def _histogram_equalization(self, image: torch.Tensor) -> torch.Tensor:
        """Apply histogram equalization"""
        # Convert to numpy for OpenCV processing
        img_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        # Apply CLAHE to each channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        for i in range(3):
            img_np[:, :, i] = clahe.apply(img_np[:, :, i])
        
        # Convert back to tensor
        return torch.from_numpy(img_np.astype(np.float32) / 255.0).permute(2, 0, 1)


class ModelEnsemble:
    """
    Ensemble of multiple detection models for improved performance
    Combines YOLO and Faster R-CNN predictions
    """
    
    def __init__(self, models: List[Union[UnderwaterYOLO, UnderwaterFasterRCNN]]):
        """
        Initialize model ensemble
        
        Args:
            models: List of detection models
        """
        self.models = models
        self.weights = [1.0 / len(models)] * len(models)  # Equal weights by default
    
    def set_weights(self, weights: List[float]):
        """Set ensemble weights"""
        assert len(weights) == len(self.models), "Number of weights must match number of models"
        assert abs(sum(weights) - 1.0) < 1e-6, "Weights must sum to 1.0"
        self.weights = weights
    
    def predict(self, images: Union[str, np.ndarray, List], **kwargs) -> List[Dict]:
        """
        Run ensemble prediction
        
        Args:
            images: Input images
            **kwargs: Additional arguments
        
        Returns:
            Ensemble prediction results
        """
        all_predictions = []
        
        # Get predictions from all models
        for model in self.models:
            predictions = model.predict(images, **kwargs)
            all_predictions.append(predictions)
        
        # Combine predictions using weighted voting
        ensemble_results = self._combine_predictions(all_predictions)
        
        return ensemble_results
    
    def _combine_predictions(self, all_predictions: List[List[Dict]]) -> List[Dict]:
        """Combine predictions from multiple models"""
        num_images = len(all_predictions[0])
        ensemble_results = []
        
        for img_idx in range(num_images):
            combined_detections = []
            
            # Collect all detections for this image
            for model_idx, predictions in enumerate(all_predictions):
                detections = predictions[img_idx]['detections']
                weight = self.weights[model_idx]
                
                for det in detections:
                    det_copy = det.copy()
                    det_copy['score'] *= weight
                    det_copy['model_id'] = model_idx
                    combined_detections.append(det_copy)
            
            # Apply weighted NMS
            final_detections = self._weighted_nms(combined_detections)
            ensemble_results.append({'detections': final_detections})
        
        return ensemble_results
    
    def _weighted_nms(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """Apply weighted Non-Maximum Suppression"""
        if not detections:
            return []
        
        # Sort by score
        detections.sort(key=lambda x: x['score'], reverse=True)
        
        final_detections = []
        while detections:
            # Take highest scoring detection
            best_det = detections.pop(0)
            final_detections.append(best_det)
            
            # Remove overlapping detections
            remaining = []
            for det in detections:
                iou = self._calculate_iou(best_det['bbox'], det['bbox'])
                if iou < iou_threshold or best_det['class_id'] != det['class_id']:
                    remaining.append(det)
            
            detections = remaining
        
        return final_detections
    
    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """Calculate Intersection over Union"""
        x1_max = max(box1[0], box2[0])
        y1_max = max(box1[1], box2[1])
        x2_min = min(box1[2], box2[2])
        y2_min = min(box1[3], box2[3])
        
        if x2_min <= x1_max or y2_min <= y1_max:
            return 0.0
        
        intersection = (x2_min - x1_max) * (y2_min - y1_max)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


def create_detection_model(
    model_type: str = "yolo",
    model_size: str = "medium",
    num_classes: int = 11,
    pretrained: bool = True,
    device: str = "auto"
) -> Union[UnderwaterYOLO, UnderwaterFasterRCNN]:
    """
    Factory function to create detection models
    
    Args:
        model_type: "yolo" or "faster_rcnn"
        model_size: Model size variant
        num_classes: Number of object classes
        pretrained: Use pretrained weights
        device: Device to run on
    
    Returns:
        Detection model instance
    """
    device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    
    if model_type.lower() == "yolo":
        size_mapping = {
            "nano": "yolov8n",
            "small": "yolov8s", 
            "medium": "yolov8m",
            "large": "yolov8l",
            "xlarge": "yolov8x"
        }
        yolo_size = size_mapping.get(model_size, "yolov8m")
        
        return UnderwaterYOLO(
            model_size=yolo_size,
            num_classes=num_classes,
            pretrained=pretrained,
            device=device
        )
    
    elif model_type.lower() == "faster_rcnn":
        return UnderwaterFasterRCNN(
            num_classes=num_classes,
            pretrained=pretrained
        ).to(device)
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


if __name__ == "__main__":
    # Example usage and testing
    print("Testing Underwater Object Detection Models...")
    
    # Test YOLO model
    print("\n1. Testing YOLO Model:")
    yolo_model = create_detection_model("yolo", "small", num_classes=11)
    print(f"YOLO Model created with {len(yolo_model.class_names)} classes")
    
    # Test Faster R-CNN model
    print("\n2. Testing Faster R-CNN Model:")
    faster_rcnn_model = create_detection_model("faster_rcnn", num_classes=11)
    print(f"Faster R-CNN Model created with {faster_rcnn_model.num_classes} classes")
    
    # Test ensemble
    print("\n3. Testing Model Ensemble:")
    ensemble = ModelEnsemble([yolo_model, faster_rcnn_model])
    print(f"Ensemble created with {len(ensemble.models)} models")
    
    print("\nModel initialization completed successfully!")