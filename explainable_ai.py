"""
Explainable AI Module for Underwater Acoustic Anomaly Detection

This module provides Grad-CAM and SHAP-based explainability for acoustic
spectrograms to help understand model decisions in maritime security contexts.
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from typing import Dict, List, Any, Optional, Tuple
import logging
from datetime import datetime
import base64
import io

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")


class GradCAMExplainer:
    """Grad-CAM explainability for CNN models"""
    
    def __init__(self, model, layer_name: Optional[str] = None):
        self.model = model
        self.layer_name = layer_name or self._find_last_conv_layer()
        
        if self.layer_name:
            self.grad_model = self._create_grad_model()
            logging.info(f"GradCAM initialized with layer: {self.layer_name}")
        else:
            logging.warning("No convolutional layer found for Grad-CAM")
    
    def _find_last_conv_layer(self) -> Optional[str]:
        """Find the last convolutional layer in the model"""
        for layer in reversed(self.model.layers):
            if 'conv' in layer.name.lower():
                return layer.name
        return None
    
    def _create_grad_model(self):
        """Create gradient model for Grad-CAM"""
        try:
            return tf.keras.models.Model(
                inputs=self.model.inputs,
                outputs=[
                    self.model.get_layer(self.layer_name).output,
                    self.model.output
                ]
            )
        except Exception as e:
            logging.error(f"Error creating gradient model: {e}")
            return None
    
    def generate_heatmap(self, input_data: np.ndarray, class_idx: int = None) -> Optional[np.ndarray]:
        """Generate Grad-CAM heatmap for input data"""
        if self.grad_model is None:
            return None
        
        try:
            # Ensure input has batch dimension
            if len(input_data.shape) == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            with tf.GradientTape() as tape:
                conv_outputs, predictions = self.grad_model(input_data)
                
                # Use predicted class if not specified
                if class_idx is None:
                    class_idx = np.argmax(predictions[0])
                
                loss = predictions[:, class_idx]
            
            # Compute gradients
            grads = tape.gradient(loss, conv_outputs)
            
            # Global average pooling of gradients
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            
            # Weight the feature maps
            conv_outputs = conv_outputs[0]
            heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
            
            # Normalize heatmap
            heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
            
            return heatmap.numpy()
            
        except Exception as e:
            logging.error(f"Error generating Grad-CAM heatmap: {e}")
            return None
    
    def overlay_heatmap(self, input_spectrogram: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.6) -> np.ndarray:
        """Overlay heatmap on input spectrogram"""
        try:
            # Normalize spectrogram for visualization
            spec_norm = (input_spectrogram - np.min(input_spectrogram))
            spec_norm = spec_norm / (np.max(spec_norm) + 1e-8)
            
            # Resize heatmap to match spectrogram
            if heatmap.shape != spec_norm.shape[:2]:
                heatmap = cv2.resize(heatmap, (spec_norm.shape[1], spec_norm.shape[0]))
            
            # Convert to RGB
            if len(spec_norm.shape) == 3 and spec_norm.shape[2] == 1:
                spec_norm = np.squeeze(spec_norm, axis=2)
            
            spec_rgb = plt.cm.viridis(spec_norm)[:, :, :3]
            heatmap_rgb = plt.cm.jet(heatmap)[:, :, :3]
            
            # Overlay
            overlay = alpha * heatmap_rgb + (1 - alpha) * spec_rgb
            
            return np.clip(overlay, 0, 1)
            
        except Exception as e:
            logging.error(f"Error overlaying heatmap: {e}")
            return input_spectrogram


class SHAPExplainer:
    """SHAP explainability for model predictions"""
    
    def __init__(self, model, background_data: np.ndarray = None):
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required. Install with: pip install shap")
        
        self.model = model
        self.background_data = background_data
        self.explainer = None
        
        # Initialize appropriate explainer
        self._initialize_explainer()
        
        logging.info("SHAP explainer initialized")
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer based on model type"""
        try:
            if hasattr(self.model, 'predict'):
                # For TensorFlow/Keras models
                if self.background_data is not None:
                    # Use a subset of background data
                    background_sample = self.background_data[:100] if len(self.background_data) > 100 else self.background_data
                    self.explainer = shap.DeepExplainer(self.model, background_sample)
                else:
                    # Use synthetic background data
                    input_shape = self.model.input_shape[1:]  # Exclude batch dimension
                    background_sample = np.random.randn(50, *input_shape) * 0.1
                    self.explainer = shap.DeepExplainer(self.model, background_sample)
            else:
                logging.error("Unsupported model type for SHAP")
                
        except Exception as e:
            logging.error(f"Error initializing SHAP explainer: {e}")
    
    def explain_prediction(self, input_data: np.ndarray) -> Optional[np.ndarray]:
        """Generate SHAP values for input data"""
        if self.explainer is None:
            return None
        
        try:
            # Ensure input has batch dimension
            if len(input_data.shape) == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            # Calculate SHAP values
            shap_values = self.explainer.shap_values(input_data)
            
            # Handle different output formats
            if isinstance(shap_values, list):
                # Multi-class output
                return shap_values
            else:
                # Single output
                return shap_values
                
        except Exception as e:
            logging.error(f"Error generating SHAP values: {e}")
            return None
    
    def create_shap_plot(self, shap_values: np.ndarray, input_data: np.ndarray) -> Optional[str]:
        """Create SHAP visualization plot"""
        try:
            plt.figure(figsize=(12, 6))
            
            # For binary classification, use the positive class SHAP values
            if isinstance(shap_values, list) and len(shap_values) == 2:
                shap_to_plot = shap_values[1][0]  # Anomaly class
            else:
                shap_to_plot = shap_values[0]
            
            # Remove batch and channel dimensions if present
            if len(shap_to_plot.shape) > 2:
                shap_to_plot = np.squeeze(shap_to_plot)
            
            if len(input_data.shape) > 2:
                input_to_plot = np.squeeze(input_data)
            else:
                input_to_plot = input_data
            
            # Create subplots
            plt.subplot(1, 3, 1)
            plt.imshow(input_to_plot, aspect='auto', origin='lower')
            plt.title('Input Spectrogram')
            plt.xlabel('Time')
            plt.ylabel('Frequency')
            
            plt.subplot(1, 3, 2)
            plt.imshow(shap_to_plot, aspect='auto', origin='lower', cmap='RdBu_r')
            plt.title('SHAP Values')
            plt.xlabel('Time')
            plt.ylabel('Frequency')
            plt.colorbar()
            
            plt.subplot(1, 3, 3)
            # Overlay SHAP values on input
            overlay = input_to_plot + 0.3 * shap_to_plot
            plt.imshow(overlay, aspect='auto', origin='lower', cmap='viridis')
            plt.title('Input + SHAP Overlay')
            plt.xlabel('Time')
            plt.ylabel('Frequency')
            
            plt.tight_layout()
            
            # Convert to base64 string
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            plot_data = buffer.getvalue()
            buffer.close()
            plt.close()
            
            return base64.b64encode(plot_data).decode()
            
        except Exception as e:
            logging.error(f"Error creating SHAP plot: {e}")
            return None


class ExplainabilityManager:
    """Manager for explainable AI methods"""
    
    def __init__(self, model, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.methods = config.get('methods', ['gradcam', 'shap'])
        
        # Initialize explainers
        self.grad_cam = None
        self.shap_explainer = None
        
        if 'gradcam' in self.methods:
            self.grad_cam = GradCAMExplainer(model, config.get('gradcam_layer'))
        
        if 'shap' in self.methods and SHAP_AVAILABLE:
            background_data = config.get('background_data')
            self.shap_explainer = SHAPExplainer(model, background_data)
        
        logging.info(f"ExplainabilityManager initialized with methods: {self.methods}")
    
    def explain_prediction(self, input_data: np.ndarray, prediction_result: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive explanation for a prediction"""
        explanations = {
            'timestamp': datetime.now().isoformat(),
            'prediction': prediction_result,
            'input_shape': input_data.shape,
            'explanations': {}
        }
        
        # Grad-CAM explanation
        if self.grad_cam and 'gradcam' in self.methods:
            try:
                class_idx = prediction_result.get('class_id', 1)  # Default to anomaly class
                heatmap = self.grad_cam.generate_heatmap(input_data, class_idx)
                
                if heatmap is not None:
                    # Create overlay visualization
                    overlay = self.grad_cam.overlay_heatmap(input_data, heatmap)
                    
                    explanations['explanations']['gradcam'] = {
                        'method': 'Grad-CAM',
                        'layer_name': self.grad_cam.layer_name,
                        'heatmap_shape': heatmap.shape,
                        'overlay_available': True,
                        'interpretation': self._interpret_gradcam(heatmap, input_data.shape)
                    }
                    
                    # Store heatmap and overlay (in practice, you'd save these as images)
                    explanations['explanations']['gradcam']['heatmap'] = heatmap.tolist()
                    explanations['explanations']['gradcam']['overlay'] = overlay.tolist()
                
            except Exception as e:
                logging.error(f"Error in Grad-CAM explanation: {e}")
                explanations['explanations']['gradcam'] = {'error': str(e)}
        
        # SHAP explanation
        if self.shap_explainer and 'shap' in self.methods:
            try:
                shap_values = self.shap_explainer.explain_prediction(input_data)
                
                if shap_values is not None:
                    # Create SHAP plot
                    plot_b64 = self.shap_explainer.create_shap_plot(shap_values, input_data)
                    
                    explanations['explanations']['shap'] = {
                        'method': 'SHAP',
                        'values_available': True,
                        'plot_available': plot_b64 is not None,
                        'interpretation': self._interpret_shap(shap_values, input_data.shape)
                    }
                    
                    if plot_b64:
                        explanations['explanations']['shap']['plot_b64'] = plot_b64
                
            except Exception as e:
                logging.error(f"Error in SHAP explanation: {e}")
                explanations['explanations']['shap'] = {'error': str(e)}
        
        return explanations
    
    def _interpret_gradcam(self, heatmap: np.ndarray, input_shape: tuple) -> Dict[str, Any]:
        """Interpret Grad-CAM heatmap results"""
        try:
            # Find regions of high attention
            threshold = np.percentile(heatmap, 90)  # Top 10% of activations
            high_attention_mask = heatmap > threshold
            
            # Calculate attention statistics
            total_pixels = heatmap.size
            high_attention_pixels = np.sum(high_attention_mask)
            attention_ratio = high_attention_pixels / total_pixels
            
            # Find center of attention
            if high_attention_pixels > 0:
                y_coords, x_coords = np.where(high_attention_mask)
                center_y = np.mean(y_coords) / heatmap.shape[0]  # Normalized
                center_x = np.mean(x_coords) / heatmap.shape[1]  # Normalized
            else:
                center_y = center_x = 0.5
            
            # Frequency analysis (assuming input is spectrogram)
            freq_attention = np.mean(heatmap, axis=1)  # Average across time
            max_freq_idx = np.argmax(freq_attention)
            max_freq_ratio = max_freq_idx / len(freq_attention)
            
            # Time analysis
            time_attention = np.mean(heatmap, axis=0)  # Average across frequency
            max_time_idx = np.argmax(time_attention)
            max_time_ratio = max_time_idx / len(time_attention)
            
            return {
                'attention_focus': {
                    'high_attention_ratio': float(attention_ratio),
                    'center_frequency': float(center_y),
                    'center_time': float(center_x),
                    'peak_frequency_location': float(max_freq_ratio),
                    'peak_time_location': float(max_time_ratio)
                },
                'interpretation': self._generate_gradcam_interpretation(
                    attention_ratio, center_y, center_x, max_freq_ratio, max_time_ratio
                )
            }
            
        except Exception as e:
            logging.error(f"Error interpreting Grad-CAM: {e}")
            return {'error': str(e)}
    
    def _interpret_shap(self, shap_values, input_shape: tuple) -> Dict[str, Any]:
        """Interpret SHAP values"""
        try:
            # Handle different SHAP value formats
            if isinstance(shap_values, list):
                # Binary classification - use anomaly class (index 1)
                values = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
            else:
                values = shap_values[0]
            
            # Remove extra dimensions
            if len(values.shape) > 2:
                values = np.squeeze(values)
            
            # Calculate importance statistics
            positive_contrib = np.sum(values[values > 0])
            negative_contrib = np.sum(values[values < 0])
            total_contrib = positive_contrib + abs(negative_contrib)
            
            # Find most important features
            flat_values = values.flatten()
            top_positive_idx = np.argsort(flat_values)[-10:]  # Top 10 positive
            top_negative_idx = np.argsort(flat_values)[:10]   # Top 10 negative
            
            return {
                'contribution_analysis': {
                    'positive_contribution': float(positive_contrib),
                    'negative_contribution': float(negative_contrib),
                    'total_contribution': float(total_contrib),
                    'positive_ratio': float(positive_contrib / total_contrib) if total_contrib > 0 else 0
                },
                'feature_importance': {
                    'top_positive_features': len(top_positive_idx),
                    'top_negative_features': len(top_negative_idx),
                    'importance_spread': float(np.std(flat_values))
                },
                'interpretation': self._generate_shap_interpretation(
                    positive_contrib, negative_contrib, total_contrib
                )
            }
            
        except Exception as e:
            logging.error(f"Error interpreting SHAP: {e}")
            return {'error': str(e)}
    
    def _generate_gradcam_interpretation(self, attention_ratio: float, center_y: float, 
                                       center_x: float, max_freq_ratio: float, 
                                       max_time_ratio: float) -> str:
        """Generate human-readable interpretation of Grad-CAM results"""
        interpretations = []
        
        # Attention focus
        if attention_ratio > 0.2:
            interpretations.append("Model shows diffuse attention across the spectrogram")
        elif attention_ratio > 0.05:
            interpretations.append("Model focuses on specific regions of the spectrogram")
        else:
            interpretations.append("Model attention is highly localized")
        
        # Frequency focus
        if max_freq_ratio > 0.8:
            interpretations.append("Primary focus on high-frequency components")
        elif max_freq_ratio > 0.6:
            interpretations.append("Focus on mid-to-high frequency range")
        elif max_freq_ratio > 0.4:
            interpretations.append("Focus on mid-frequency range")
        elif max_freq_ratio > 0.2:
            interpretations.append("Focus on low-to-mid frequency range")
        else:
            interpretations.append("Primary focus on low-frequency components")
        
        # Temporal focus
        if max_time_ratio > 0.8:
            interpretations.append("Model focuses on later time periods")
        elif max_time_ratio > 0.6:
            interpretations.append("Model focuses on mid-to-late time periods")
        elif max_time_ratio > 0.4:
            interpretations.append("Model focuses on central time period")
        elif max_time_ratio > 0.2:
            interpretations.append("Model focuses on early-to-mid time periods")
        else:
            interpretations.append("Model focuses on early time periods")
        
        return ". ".join(interpretations) + "."
    
    def _generate_shap_interpretation(self, positive_contrib: float, 
                                    negative_contrib: float, total_contrib: float) -> str:
        """Generate human-readable interpretation of SHAP results"""
        if total_contrib == 0:
            return "No significant feature contributions detected."
        
        positive_ratio = positive_contrib / total_contrib
        
        interpretations = []
        
        if positive_ratio > 0.8:
            interpretations.append("Model decision is primarily driven by features supporting anomaly detection")
        elif positive_ratio > 0.6:
            interpretations.append("Model decision leans towards anomaly detection with some contradictory features")
        elif positive_ratio > 0.4:
            interpretations.append("Model shows mixed evidence for and against anomaly detection")
        elif positive_ratio > 0.2:
            interpretations.append("Model decision leans towards normal classification with some anomaly indicators")
        else:
            interpretations.append("Model decision is primarily driven by features supporting normal classification")
        
        # Add confidence indicator
        if abs(positive_contrib - abs(negative_contrib)) / total_contrib > 0.5:
            interpretations.append("The model shows high confidence in its decision")
        else:
            interpretations.append("The model shows moderate confidence in its decision")
        
        return ". ".join(interpretations) + "."


def create_explainability_manager(model, config: Dict[str, Any]) -> ExplainabilityManager:
    """Create explainability manager with configuration"""
    return ExplainabilityManager(model, config)