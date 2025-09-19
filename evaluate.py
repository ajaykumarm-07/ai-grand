"""
Evaluation Script for Underwater Domain Awareness System
Comprehensive evaluation with mAP, ROC-AUC, F1-score metrics
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, f1_score
)
import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Import custom modules
from data_loader import UnderwaterImageDataset, AcousticDataset, get_underwater_transforms
from model_detection import create_detection_model, UnderwaterYOLO, UnderwaterFasterRCNN
from model_acoustic import create_acoustic_model, AcousticEvaluator


class DetectionEvaluator:
    """Evaluator for object detection models with mAP calculation"""
    
    def __init__(self, class_names: List[str], iou_thresholds: List[float] = None):
        self.class_names = class_names
        self.iou_thresholds = iou_thresholds or [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        
    def evaluate_model(
        self,
        model,
        data_loader: DataLoader,
        device: torch.device,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate detection model with comprehensive metrics
        
        Args:
            model: Detection model
            data_loader: Validation data loader
            device: Device to run evaluation on
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for matching
        
        Returns:
            Dictionary of evaluation metrics
        """
        model.eval()
        all_predictions = []
        all_ground_truths = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                if isinstance(model, UnderwaterYOLO):
                    # Handle YOLO predictions
                    images = [item['image_path'] for item in batch]
                    predictions = model.predict(images, conf=conf_threshold, iou=iou_threshold)
                    
                    for i, pred in enumerate(predictions):
                        image_id = batch_idx * len(images) + i
                        
                        # Ground truth
                        gt_boxes = batch[i]['boxes'].numpy()
                        gt_labels = batch[i]['labels'].numpy()
                        
                        # Predictions
                        pred_boxes = np.array([det['bbox'] for det in pred['detections']])
                        pred_scores = np.array([det['score'] for det in pred['detections']])
                        pred_labels = np.array([det['class_id'] for det in pred['detections']])
                        
                        all_ground_truths.append({
                            'image_id': image_id,
                            'boxes': gt_boxes,
                            'labels': gt_labels
                        })
                        
                        all_predictions.append({
                            'image_id': image_id,
                            'boxes': pred_boxes,
                            'scores': pred_scores,
                            'labels': pred_labels
                        })
                
                elif isinstance(model, UnderwaterFasterRCNN):
                    # Handle Faster R-CNN predictions
                    images = [item['image'].to(device) for item in batch]
                    predictions = model.predict(images, score_threshold=conf_threshold)
                    
                    for i, pred in enumerate(predictions):
                        image_id = batch_idx * len(images) + i
                        
                        # Ground truth
                        gt_boxes = batch[i]['boxes'].numpy()
                        gt_labels = batch[i]['labels'].numpy()
                        
                        # Predictions
                        pred_detections = pred['detections']
                        pred_boxes = np.array([det['bbox'] for det in pred_detections])
                        pred_scores = np.array([det['score'] for det in pred_detections])
                        pred_labels = np.array([det['class_id'] for det in pred_detections])
                        
                        all_ground_truths.append({
                            'image_id': image_id,
                            'boxes': gt_boxes,
                            'labels': gt_labels
                        })
                        
                        all_predictions.append({
                            'image_id': image_id,
                            'boxes': pred_boxes,
                            'scores': pred_scores,
                            'labels': pred_labels
                        })
        
        # Calculate mAP metrics
        metrics = self._calculate_map(all_predictions, all_ground_truths)
        
        return metrics
    
    def _calculate_map(self, predictions: List[Dict], ground_truths: List[Dict]) -> Dict[str, float]:
        """Calculate mean Average Precision (mAP) metrics"""
        metrics = {}
        
        # Calculate AP for each class and IoU threshold
        all_aps = []
        class_aps = {cls: [] for cls in self.class_names}
        
        for iou_thresh in self.iou_thresholds:
            for class_id, class_name in enumerate(self.class_names):
                ap = self._calculate_class_ap(predictions, ground_truths, class_id, iou_thresh)
                all_aps.append(ap)
                class_aps[class_name].append(ap)
        
        # Overall mAP metrics
        metrics['mAP_50_95'] = np.mean(all_aps) if all_aps else 0.0
        metrics['mAP_50'] = self._calculate_map_at_iou(predictions, ground_truths, 0.5)
        metrics['mAP_75'] = self._calculate_map_at_iou(predictions, ground_truths, 0.75)
        
        # Per-class AP at IoU=0.5
        for class_name in self.class_names:
            class_id = self.class_names.index(class_name)
            ap_50 = self._calculate_class_ap(predictions, ground_truths, class_id, 0.5)
            metrics[f'AP_50_{class_name}'] = ap_50
        
        return metrics
    
    def _calculate_map_at_iou(self, predictions: List[Dict], ground_truths: List[Dict], iou_threshold: float) -> float:
        """Calculate mAP at specific IoU threshold"""
        aps = []
        for class_id in range(len(self.class_names)):
            ap = self._calculate_class_ap(predictions, ground_truths, class_id, iou_threshold)
            aps.append(ap)
        return np.mean(aps) if aps else 0.0
    
    def _calculate_class_ap(self, predictions: List[Dict], ground_truths: List[Dict], class_id: int, iou_threshold: float) -> float:
        """Calculate Average Precision for a specific class"""
        # Collect all predictions and ground truths for this class
        class_predictions = []
        class_ground_truths = []
        
        for pred, gt in zip(predictions, ground_truths):
            # Filter predictions for this class
            class_mask = pred['labels'] == class_id
            if np.any(class_mask):
                class_predictions.extend([{
                    'image_id': pred['image_id'],
                    'bbox': pred['boxes'][i],
                    'score': pred['scores'][i]
                } for i in range(len(pred['boxes'])) if class_mask[i]])
            
            # Filter ground truths for this class
            gt_class_mask = gt['labels'] == class_id
            if np.any(gt_class_mask):
                class_ground_truths.extend([{
                    'image_id': gt['image_id'],
                    'bbox': gt['boxes'][i],
                    'difficult': False  # Assume no difficult samples
                } for i in range(len(gt['boxes'])) if gt_class_mask[i]])
        
        if not class_predictions or not class_ground_truths:
            return 0.0
        
        # Sort predictions by confidence score
        class_predictions.sort(key=lambda x: x['score'], reverse=True)
        
        # Calculate precision and recall
        tp = np.zeros(len(class_predictions))
        fp = np.zeros(len(class_predictions))
        
        # Group ground truths by image
        gt_by_image = {}
        for gt in class_ground_truths:
            img_id = gt['image_id']
            if img_id not in gt_by_image:
                gt_by_image[img_id] = []
            gt_by_image[img_id].append(gt)
        
        for i, pred in enumerate(class_predictions):
            img_id = pred['image_id']
            pred_box = pred['bbox']
            
            if img_id not in gt_by_image:
                fp[i] = 1
                continue
            
            # Find best matching ground truth
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt in enumerate(gt_by_image[img_id]):
                iou = self._calculate_iou(pred_box, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_iou >= iou_threshold:
                tp[i] = 1
                # Remove matched ground truth to prevent double matching
                gt_by_image[img_id].pop(best_gt_idx)
            else:
                fp[i] = 1
        
        # Calculate cumulative precision and recall
        cumsum_tp = np.cumsum(tp)
        cumsum_fp = np.cumsum(fp)
        
        recall = cumsum_tp / len(class_ground_truths)
        precision = cumsum_tp / (cumsum_tp + cumsum_fp)
        
        # Calculate AP using the 11-point interpolation method
        ap = self._calculate_ap_11_point(precision, recall)
        
        return ap
    
    def _calculate_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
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
    
    def _calculate_ap_11_point(self, precision: np.ndarray, recall: np.ndarray) -> float:
        """Calculate AP using 11-point interpolation"""
        recall_thresholds = np.linspace(0, 1, 11)
        interpolated_precision = np.zeros(11)
        
        for i, r_thresh in enumerate(recall_thresholds):
            valid_indices = recall >= r_thresh
            if np.any(valid_indices):
                interpolated_precision[i] = np.max(precision[valid_indices])
        
        return np.mean(interpolated_precision)
    
    def visualize_detection_results(
        self,
        model,
        sample_images: List[str],
        output_dir: str,
        conf_threshold: float = 0.5
    ):
        """Visualize detection results on sample images"""
        os.makedirs(output_dir, exist_ok=True)
        
        for i, image_path in enumerate(sample_images):
            # Load and predict
            image = cv2.imread(image_path)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if isinstance(model, UnderwaterYOLO):
                predictions = model.predict([image_path], conf=conf_threshold)
                detections = predictions[0]['detections'] if predictions else []
            else:
                # Handle other model types
                detections = []
            
            # Draw detections
            for det in detections:
                bbox = det['bbox']
                score = det['score']
                class_name = det['class_name']
                
                # Draw bounding box
                cv2.rectangle(
                    image_rgb,
                    (int(bbox[0]), int(bbox[1])),
                    (int(bbox[2]), int(bbox[3])),
                    (255, 0, 0), 2
                )
                
                # Draw label
                label = f"{class_name}: {score:.2f}"
                cv2.putText(
                    image_rgb, label,
                    (int(bbox[0]), int(bbox[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2
                )
            
            # Save result
            output_path = os.path.join(output_dir, f"detection_result_{i+1}.jpg")
            cv2.imwrite(output_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


class ComprehensiveEvaluator:
    """Comprehensive evaluator for the entire underwater domain awareness system"""
    
    def __init__(self, class_names_detection: List[str], class_names_acoustic: List[str]):
        self.detection_evaluator = DetectionEvaluator(class_names_detection)
        self.acoustic_evaluator = AcousticEvaluator(class_names_acoustic)
    
    def evaluate_full_system(
        self,
        detection_model,
        acoustic_model,
        detection_loader: DataLoader,
        acoustic_loader: DataLoader,
        device: torch.device,
        output_dir: str = "evaluation_results"
    ) -> Dict[str, Dict]:
        """
        Evaluate the complete underwater domain awareness system
        
        Args:
            detection_model: Object detection model
            acoustic_model: Acoustic classification model
            detection_loader: Detection validation data loader
            acoustic_loader: Acoustic validation data loader
            device: Device to run evaluation on
            output_dir: Directory to save evaluation results
        
        Returns:
            Comprehensive evaluation results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        results = {}
        
        # Evaluate detection model
        print("Evaluating object detection model...")
        detection_metrics = self.detection_evaluator.evaluate_model(
            detection_model, detection_loader, device
        )
        results['detection'] = detection_metrics
        
        # Evaluate acoustic model
        print("Evaluating acoustic classification model...")
        acoustic_metrics = self._evaluate_acoustic_model(acoustic_model, acoustic_loader, device)
        results['acoustic'] = acoustic_metrics
        
        # Generate comprehensive report
        self._generate_evaluation_report(results, output_dir)
        
        # Create visualizations
        self._create_evaluation_visualizations(results, output_dir)
        
        return results
    
    def _evaluate_acoustic_model(
        self,
        model,
        data_loader: DataLoader,
        device: torch.device
    ) -> Dict[str, float]:
        """Evaluate acoustic classification model"""
        model.eval()
        all_predictions = []
        all_labels = []
        all_scores = []
        
        with torch.no_grad():
            for batch in data_loader:
                spectrograms = batch['spectrogram'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(spectrograms)
                scores = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_scores.extend(scores.cpu().numpy())
        
        # Calculate comprehensive metrics
        metrics = self.acoustic_evaluator.evaluate_classification(
            np.array(all_labels),
            np.array(all_predictions),
            np.array(all_scores)
        )
        
        return metrics
    
    def _generate_evaluation_report(self, results: Dict, output_dir: str):
        """Generate comprehensive evaluation report"""
        report_path = os.path.join(output_dir, "evaluation_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("UNDERWATER DOMAIN AWARENESS SYSTEM - EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            # Detection results
            f.write("OBJECT DETECTION RESULTS:\n")
            f.write("-" * 30 + "\n")
            detection_results = results['detection']
            f.write(f"mAP@0.5-0.95: {detection_results.get('mAP_50_95', 0):.4f}\n")
            f.write(f"mAP@0.5: {detection_results.get('mAP_50', 0):.4f}\n")
            f.write(f"mAP@0.75: {detection_results.get('mAP_75', 0):.4f}\n\n")
            
            # Per-class AP
            f.write("Per-class Average Precision (AP@0.5):\n")
            for class_name in self.detection_evaluator.class_names:
                ap_key = f'AP_50_{class_name}'
                ap_value = detection_results.get(ap_key, 0)
                f.write(f"  {class_name}: {ap_value:.4f}\n")
            f.write("\n")
            
            # Acoustic results
            f.write("ACOUSTIC CLASSIFICATION RESULTS:\n")
            f.write("-" * 35 + "\n")
            acoustic_results = results['acoustic']
            f.write(f"F1-Score (Macro): {acoustic_results.get('f1_macro', 0):.4f}\n")
            f.write(f"F1-Score (Weighted): {acoustic_results.get('f1_weighted', 0):.4f}\n")
            f.write(f"Accuracy: {acoustic_results.get('accuracy', 0):.4f}\n")
            if 'auc' in acoustic_results:
                f.write(f"AUC-ROC: {acoustic_results['auc']:.4f}\n")
            f.write("\n")
            
            # Classification report
            if 'classification_report' in acoustic_results:
                f.write("Detailed Classification Report:\n")
                f.write("-" * 35 + "\n")
                report = acoustic_results['classification_report']
                for class_name, metrics in report.items():
                    if isinstance(metrics, dict) and 'precision' in metrics:
                        f.write(f"{class_name}:\n")
                        f.write(f"  Precision: {metrics['precision']:.4f}\n")
                        f.write(f"  Recall: {metrics['recall']:.4f}\n")
                        f.write(f"  F1-Score: {metrics['f1-score']:.4f}\n\n")
        
        print(f"Evaluation report saved to: {report_path}")
    
    def _create_evaluation_visualizations(self, results: Dict, output_dir: str):
        """Create evaluation visualizations"""
        # Detection metrics visualization
        detection_results = results['detection']
        
        plt.figure(figsize=(12, 8))
        
        # mAP metrics bar chart
        plt.subplot(2, 2, 1)
        map_metrics = ['mAP_50_95', 'mAP_50', 'mAP_75']
        map_values = [detection_results.get(metric, 0) for metric in map_metrics]
        plt.bar(map_metrics, map_values, color=['blue', 'green', 'red'])
        plt.title('Object Detection mAP Metrics')
        plt.ylabel('mAP Score')
        plt.ylim(0, 1)
        
        # Per-class AP
        plt.subplot(2, 2, 2)
        class_names = self.detection_evaluator.class_names
        ap_values = [detection_results.get(f'AP_50_{cls}', 0) for cls in class_names]
        plt.barh(class_names, ap_values, color='skyblue')
        plt.title('Per-Class Average Precision (AP@0.5)')
        plt.xlabel('AP Score')
        plt.xlim(0, 1)
        
        # Acoustic metrics
        acoustic_results = results['acoustic']
        
        plt.subplot(2, 2, 3)
        acoustic_metrics = ['f1_macro', 'f1_weighted', 'accuracy']
        acoustic_values = [acoustic_results.get(metric, 0) for metric in acoustic_metrics]
        plt.bar(acoustic_metrics, acoustic_values, color=['orange', 'purple', 'cyan'])
        plt.title('Acoustic Classification Metrics')
        plt.ylabel('Score')
        plt.ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'evaluation_metrics.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Evaluation visualizations saved to: {output_dir}")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Underwater Domain Awareness Models')
    parser.add_argument('--detection_model', type=str, required=True, help='Path to detection model')
    parser.add_argument('--acoustic_model', type=str, required=True, help='Path to acoustic model')
    parser.add_argument('--detection_data', type=str, required=True, help='Path to detection test data')
    parser.add_argument('--acoustic_data', type=str, required=True, help='Path to acoustic test data')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='auto', help='Device to use')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load models
    print("Loading models...")
    
    # Detection model (example - adjust based on your saved model format)
    detection_model = create_detection_model('yolo', 'medium', num_classes=11, device=device)
    detection_model.load_weights(args.detection_model)
    
    # Acoustic model
    acoustic_model = create_acoustic_model('hybrid', input_shape=(128, 216), num_classes=5)
    checkpoint = torch.load(args.acoustic_model, map_location=device)
    acoustic_model.load_state_dict(checkpoint['model_state_dict'])
    acoustic_model.to(device)
    
    # Prepare data loaders (example - adjust based on your data format)
    print("Preparing data loaders...")
    
    # This is a simplified example - you'll need to adapt based on your actual data setup
    detection_loader = None  # Implement based on your detection test data
    acoustic_loader = None   # Implement based on your acoustic test data
    
    # Class names
    detection_classes = ['fish', 'shark', 'submarine', 'diver', 'coral', 'debris', 'ship', 'anchor', 'seaweed', 'rock', 'unknown_object']
    acoustic_classes = ['normal', 'intrusion', 'marine_life', 'mechanical', 'unknown']
    
    # Run evaluation
    evaluator = ComprehensiveEvaluator(detection_classes, acoustic_classes)
    results = evaluator.evaluate_full_system(
        detection_model, acoustic_model,
        detection_loader, acoustic_loader,
        device, args.output_dir
    )
    
    print("\nEvaluation completed successfully!")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()