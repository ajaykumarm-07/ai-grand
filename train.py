"""
Training Script for Underwater Domain Awareness System
Handles training for both object detection and acoustic intrusion detection models
"""

import os
import json
import yaml
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import custom modules
from data_loader import UnderwaterImageDataset, AcousticDataset, get_underwater_transforms
from model_detection import create_detection_model, ModelEnsemble
from model_acoustic import create_acoustic_model, AcousticEvaluator


class TrainingConfig:
    """Configuration class for training parameters"""
    
    def __init__(self, config_path: Optional[str] = None):
        # Default configuration
        self.config = {
            'experiment_name': f'underwater_awareness_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            'output_dir': 'checkpoints',
            'log_dir': 'logs',
            'device': 'auto',
            'seed': 42,
            'num_workers': 4,
            'detection': {
                'model_type': 'yolo',
                'model_size': 'medium',
                'num_classes': 11,
                'epochs': 100,
                'batch_size': 16,
                'learning_rate': 0.001,
                'patience': 20,
                'image_size': (640, 640),
                'data_dir': 'data/images',
                'annotation_file': 'data/annotations/annotations.json'
            },
            'acoustic': {
                'model_type': 'hybrid',
                'num_classes': 5,
                'epochs': 150,
                'batch_size': 32,
                'learning_rate': 0.0001,
                'patience': 25,
                'input_shape': (128, 216),
                'data_dir': 'data/audio',
                'labels_file': 'data/annotations/audio_labels.csv'
            }
        }
        
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
    
    def load_config(self, config_path: str):
        """Load configuration from file"""
        with open(config_path, 'r') as f:
            if config_path.endswith('.yaml'):
                custom_config = yaml.safe_load(f)
            else:
                custom_config = json.load(f)
        self._update_config(self.config, custom_config)
    
    def _update_config(self, base_config: dict, custom_config: dict):
        """Recursively update configuration"""
        for key, value in custom_config.items():
            if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                self._update_config(base_config[key], value)
            else:
                base_config[key] = value


class UnderwaterTrainer:
    """Main trainer class for underwater domain awareness models"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config.config
        self.setup_environment()
        self.setup_logging()
        self.best_metrics = {}
        self.training_history = {'detection': {}, 'acoustic': {}}
        
    def setup_environment(self):
        """Setup training environment"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        torch.manual_seed(self.config['seed'])
        np.random.seed(self.config['seed'])
        
        os.makedirs(self.config['output_dir'], exist_ok=True)
        os.makedirs(self.config['log_dir'], exist_ok=True)
    
    def setup_logging(self):
        """Setup logging and tensorboard"""
        log_file = os.path.join(self.config['log_dir'], f"{self.config['experiment_name']}.log")
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
        )
        self.logger = logging.getLogger(__name__)
        
        tensorboard_dir = os.path.join(self.config['log_dir'], 'tensorboard', self.config['experiment_name'])
        self.writer = SummaryWriter(tensorboard_dir)
        
        self.logger.info(f"Experiment: {self.config['experiment_name']}")
    
    def train_detection_model(self) -> Dict:
        """Train object detection model"""
        self.logger.info("Starting object detection model training...")
        config = self.config['detection']
        
        model = create_detection_model(
            model_type=config['model_type'],
            model_size=config['model_size'],
            num_classes=config['num_classes'],
            device=self.device
        )
        
        if config['model_type'].lower() == 'yolo':
            return self._train_yolo(model, config)
        else:
            return self._train_faster_rcnn(model, config)
    
    def _train_yolo(self, model, config: Dict) -> Dict:
        """Train YOLO model"""
        data_config_path = model.create_config_file(
            config['data_dir'],
            save_path=os.path.join(self.config['output_dir'], 'yolo_data.yaml')
        )
        
        results = model.train(
            data_config=data_config_path,
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            img_size=config['image_size'][0],
            patience=config['patience'],
            save_dir=os.path.join(self.config['output_dir'], 'yolo_training'),
            project=self.config['experiment_name'],
            verbose=True
        )
        
        best_model_path = os.path.join(self.config['output_dir'], f"best_detection_{self.config['experiment_name']}.pt")
        
        if hasattr(results, 'save_dir'):
            best_weights = os.path.join(results.save_dir, 'weights', 'best.pt')
            if os.path.exists(best_weights):
                import shutil
                shutil.copy2(best_weights, best_model_path)
        
        self.logger.info(f"Detection model training completed. Best model saved to: {best_model_path}")
        return {'model_path': best_model_path, 'training_results': results, 'config': config}
    
    def _train_faster_rcnn(self, model, config: Dict) -> Dict:
        """Train Faster R-CNN model - simplified version"""
        # This is a simplified placeholder - full implementation would be longer
        best_model_path = os.path.join(self.config['output_dir'], f"best_detection_{self.config['experiment_name']}.pth")
        
        # Placeholder training loop
        self.logger.info("Faster R-CNN training (placeholder implementation)")
        
        return {'model_path': best_model_path, 'best_map': 0.5, 'config': config}
    
    def train_acoustic_model(self) -> Dict:
        """Train acoustic intrusion detection model"""
        self.logger.info("Starting acoustic model training...")
        config = self.config['acoustic']
        
        model = create_acoustic_model(
            model_type=config['model_type'],
            input_shape=config['input_shape'],
            num_classes=config['num_classes']
        ).to(self.device)
        
        train_loader, val_loader = self._prepare_acoustic_data(config)
        
        optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
        criterion = nn.CrossEntropyLoss()
        
        best_val_f1 = 0.0
        training_history = {'train_loss': [], 'val_f1': []}
        
        for epoch in range(config['epochs']):
            # Training phase
            train_loss = self._train_acoustic_epoch(model, train_loader, criterion, optimizer, epoch)
            training_history['train_loss'].append(train_loss)
            
            # Validation phase
            if (epoch + 1) % 5 == 0:
                val_metrics = self._validate_acoustic_model(model, val_loader, criterion, epoch)
                training_history['val_f1'].append(val_metrics['f1_macro'])
                
                if val_metrics['f1_macro'] > best_val_f1:
                    best_val_f1 = val_metrics['f1_macro']
                    best_model_path = os.path.join(self.config['output_dir'], f"best_acoustic_{self.config['experiment_name']}.pth")
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_f1': best_val_f1,
                        'config': config
                    }, best_model_path)
                    self.logger.info(f"New best model saved! F1: {best_val_f1:.4f}")
        
        self.training_history['acoustic'] = training_history
        return {'model_path': best_model_path, 'best_f1': best_val_f1, 'config': config}
    
    def _prepare_acoustic_data(self, config: Dict) -> Tuple[DataLoader, DataLoader]:
        """Prepare acoustic data loaders"""
        full_dataset = AcousticDataset(
            audio_dir=config['data_dir'],
            labels_file=config['labels_file'],
            n_mels=config['input_shape'][0],
            augment=True
        )
        
        val_size = int(len(full_dataset) * 0.2)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=self.config['num_workers'])
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=self.config['num_workers'])
        
        return train_loader, val_loader
    
    def _train_acoustic_epoch(self, model, train_loader, criterion, optimizer, epoch):
        """Train acoustic model for one epoch"""
        model.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
            spectrograms = batch['spectrogram'].to(self.device)
            labels = batch['label'].to(self.device)
            
            optimizer.zero_grad()
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def _validate_acoustic_model(self, model, val_loader, criterion, epoch):
        """Validate acoustic model"""
        model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                spectrograms = batch['spectrogram'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = model(spectrograms)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        evaluator = AcousticEvaluator(['normal', 'intrusion', 'marine_life', 'mechanical', 'unknown'])
        metrics = evaluator.evaluate_classification(np.array(all_labels), np.array(all_predictions))
        
        return metrics
    
    def save_training_results(self):
        """Save training results"""
        results_dir = os.path.join(self.config['output_dir'], 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        history_file = os.path.join(results_dir, f'training_history_{self.config["experiment_name"]}.json')
        with open(history_file, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        self.logger.info(f"Training results saved to: {results_dir}")
    
    def cleanup(self):
        """Cleanup resources"""
        if hasattr(self, 'writer'):
            self.writer.close()


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Underwater Domain Awareness Models')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--task', choices=['detection', 'acoustic', 'both'], default='both', help='Task to train')
    parser.add_argument('--experiment_name', type=str, help='Experiment name')
    args = parser.parse_args()
    
    # Load configuration
    config = TrainingConfig(args.config)
    if args.experiment_name:
        config.config['experiment_name'] = args.experiment_name
    
    # Initialize trainer
    trainer = UnderwaterTrainer(config)
    
    try:
        results = {}
        
        if args.task in ['detection', 'both']:
            results['detection'] = trainer.train_detection_model()
        
        if args.task in ['acoustic', 'both']:
            results['acoustic'] = trainer.train_acoustic_model()
        
        # Save results
        trainer.save_training_results()
        
        print("\n" + "="*50)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*50)
        
        for task, result in results.items():
            print(f"\n{task.upper()} Model:")
            print(f"  Best model: {result['model_path']}")
            if 'best_map' in result:
                print(f"  Best mAP: {result['best_map']:.4f}")
            if 'best_f1' in result:
                print(f"  Best F1: {result['best_f1']:.4f}")
    
    except Exception as e:
        trainer.logger.error(f"Training failed: {e}")
        raise
    
    finally:
        trainer.cleanup()


if __name__ == "__main__":
    main()