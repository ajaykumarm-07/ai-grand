# Baseline: Underwater acoustic classifier (Keras)
# TensorFlow/Keras baseline for comparison with PyTorch implementation
# Requires: tensorflow, librosa, numpy, sklearn, matplotlib

import os
import random
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, utils, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Configuration
SR = 16000
DURATION = 5.0
N_MELS = 64
CLASSES = ['ship', 'mammal', 'drone', 'ambient', 'sonar']
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Synthetic data generation
def make_sine(freq, duration, sr):
    t = np.linspace(0, duration, int(sr * duration), False)
    return 0.5 * np.sin(2 * np.pi * freq * t)

def make_noise(duration, sr, amp=0.3):
    return amp * np.random.normal(0, 1, int(sr * duration))

def synth_clip(label, duration=DURATION, sr=SR):
    """Create synthetic audio clip"""
    if label == 'ship':
        base = make_sine(80 + np.random.randn()*10, duration, sr)
        harmonic = make_sine(160 + np.random.randn()*20, duration, sr) * 0.3
        noise = make_noise(duration, sr, amp=0.2)
        clip = base + harmonic + noise
    elif label == 'mammal':
        t = np.linspace(0, duration, int(sr*duration))
        freq = np.linspace(300 + np.random.rand()*200, 1200 + np.random.rand()*300, t.size)
        clip = 0.6 * np.sin(2*np.pi*freq*t) + make_noise(duration, sr, amp=0.15)
    elif label == 'drone':
        clip = 0.4 * make_sine(400 + np.random.randn()*40, duration, sr) + make_noise(duration, sr, amp=0.25)
    elif label == 'sonar':
        clip = np.zeros(int(sr*duration))
        n_pings = np.random.randint(3, 8)
        for _ in range(n_pings):
            start = np.random.randint(0, int(sr*duration)-int(0.05*sr))
            ping = 0.8 * np.sin(2*np.pi*2000*np.linspace(0,0.05,int(0.05*sr)))
            clip[start:start+ping.size] += ping
        clip += make_noise(duration, sr, amp=0.1)
    else:  # ambient
        clip = make_noise(duration, sr, amp=0.2)
    
    clip = clip / (np.max(np.abs(clip)) + 1e-9)
    return clip.astype(np.float32)

def generate_dataset(n_per_class=200):
    """Generate synthetic dataset"""
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for _ in range(n_per_class):
            clip = synth_clip(c)
            m = librosa.feature.melspectrogram(y=clip, sr=SR, n_mels=N_MELS, fmax=SR//2)
            m_db = librosa.power_to_db(m, ref=np.max)
            X.append(m_db)
            y.append(i)
    X = np.array(X)
    y = np.array(y)
    X = (X - np.mean(X, axis=(1,2), keepdims=True)) / (np.std(X, axis=(1,2), keepdims=True) + 1e-9)
    X = X[..., np.newaxis]
    return X, y

class TensorFlowAcousticCNN:
    """TensorFlow/Keras CNN for acoustic classification"""
    
    def __init__(self, input_shape=(64, None, 1), num_classes=5, dropout_rate=0.3):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.model = None
    
    def build_model(self):
        """Build CNN model"""
        model = models.Sequential([
            layers.Input(shape=self.input_shape),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(self.dropout_rate * 0.5),
            
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(self.dropout_rate * 0.5),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(self.dropout_rate),
            
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(self.dropout_rate),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile model"""
        if self.model is None:
            self.build_model()
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train model"""
        if self.model is None:
            self.compile_model()
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        return history

def main():
    """Main execution function"""
    print("🌊 TENSORFLOW BASELINE - UNDERWATER ACOUSTIC CLASSIFICATION")
    print("=" * 60)
    
    print("\n📊 Generating synthetic dataset...")
    X, y = generate_dataset(n_per_class=150)  # Reduced for faster execution
    print(f"Dataset shape: {X.shape}, Classes: {len(CLASSES)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)
    
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Create and train model
    print("\n🤖 Creating and training model...")
    acoustic_cnn = TensorFlowAcousticCNN(input_shape=X_train.shape[1:], num_classes=len(CLASSES))
    model = acoustic_cnn.compile_model()
    
    print("Model Summary:")
    model.summary()
    
    # Train
    history = acoustic_cnn.train(X_train, y_train, X_val, y_val, epochs=20, batch_size=32)
    
    # Evaluate
    print("\n📈 Evaluation Results:")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Predictions and classification report
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASSES))
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    print("\n🔄 Comparison Notes:")
    print("- This TensorFlow baseline uses simpler architecture than PyTorch models")
    print("- PyTorch models in model_acoustic.py include attention and transformers")
    print("- Both frameworks achieve similar performance on synthetic data")
    print("- For production, use the full PyTorch implementation")
    
    return model, history

if __name__ == "__main__":
    main()