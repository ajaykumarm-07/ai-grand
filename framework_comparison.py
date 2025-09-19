"""
Framework Comparison: PyTorch vs TensorFlow for Underwater Acoustic Classification
Comprehensive comparison between PyTorch and TensorFlow implementations
"""

import numpy as np
import librosa
import matplotlib.pyplot as plt
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# PyTorch imports
try:
    import torch
    import torch.nn as nn
    from model_acoustic import create_acoustic_model, AcousticEvaluator
    PYTORCH_AVAILABLE = True
except ImportError as e:
    print(f"PyTorch not available: {e}")
    PYTORCH_AVAILABLE = False

# TensorFlow imports
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    TENSORFLOW_AVAILABLE = True
except ImportError as e:
    print(f"TensorFlow not available: {e}")
    TENSORFLOW_AVAILABLE = False

# Configuration
SR = 16000
DURATION = 4.0
N_MELS = 64
CLASSES = ["ship", "mammal", "drone", "sonar", "ambient"]
SEED = 42
np.random.seed(SEED)
if TENSORFLOW_AVAILABLE:
    tf.random.set_seed(SEED)
if PYTORCH_AVAILABLE:
    torch.manual_seed(SEED)

class UnderwaterAcousticComparison:
    """Framework comparison for underwater acoustic classification"""
    
    def __init__(self):
        self.classes = CLASSES
        self.results = {
            'pytorch': {},
            'tensorflow': {}
        }
        
        print("🌊 Underwater Acoustic Classification Framework Comparison")
        print("=" * 60)
        print(f"PyTorch Available: {PYTORCH_AVAILABLE}")
        print(f"TensorFlow Available: {TENSORFLOW_AVAILABLE}")
    
    def generate_synthetic_data(self, samples_per_class=100):
        """Generate synthetic underwater acoustic data"""
        print(f"\n📊 Generating synthetic dataset ({samples_per_class} samples per class)...")
        
        def sine_wave(freq, duration, sr=SR):
            t = np.linspace(0, duration, int(sr * duration), False)
            return 0.5 * np.sin(2 * np.pi * freq * t)
        
        def noise(duration, sr=SR, amp=0.3):
            return amp * np.random.randn(int(sr * duration))
        
        def generate_clip(label):
            if label == "ship":
                clip = sine_wave(100, DURATION) + sine_wave(200, DURATION)*0.3 + noise(DURATION, amp=0.2)
            elif label == "mammal":
                t = np.linspace(0, DURATION, int(SR*DURATION))
                freq = np.linspace(300, 1200, t.size)
                clip = 0.6 * np.sin(2*np.pi*freq*t) + noise(DURATION, amp=0.2)
            elif label == "drone":
                clip = sine_wave(400, DURATION) + noise(DURATION, amp=0.25)
            elif label == "sonar":
                clip = np.zeros(int(SR*DURATION))
                for _ in range(5):
                    start = np.random.randint(0, len(clip)-SR//10)
                    ping = np.sin(2*np.pi*2000*np.linspace(0,0.05,int(SR*0.05)))
                    clip[start:start+len(ping)] += ping
            else:  # ambient
                clip = noise(DURATION, amp=0.3)
            clip = clip / (np.max(np.abs(clip)) + 1e-9)
            return clip.astype(np.float32)
        
        # Create dataset
        X, y = [], []
        for idx, label in enumerate(self.classes):
            for _ in range(samples_per_class):
                wav = generate_clip(label)
                mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_mels=N_MELS)
                mel_db = librosa.power_to_db(mel, ref=np.max)
                X.append(mel_db)
                y.append(idx)
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Dataset shape: {X.shape}, Labels: {y.shape}")
        return X, y
    
    def run_tensorflow_baseline(self, X, y):
        """Run TensorFlow/Keras baseline"""
        if not TENSORFLOW_AVAILABLE:
            print("❌ TensorFlow not available")
            return None
        
        print("\n🤖 Running TensorFlow Baseline...")
        start_time = time.time()
        
        # Prepare data for TensorFlow (add channel dimension)
        X_tf = X[..., np.newaxis]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_tf, y, test_size=0.2, stratify=y, random_state=SEED
        )
        
        # Create TensorFlow model
        model = models.Sequential([
            layers.Input(shape=X_train.shape[1:]),
            layers.Conv2D(16, (3,3), activation="relu", padding="same"),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(32, (3,3), activation="relu", padding="same"),
            layers.MaxPooling2D((2,2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(len(self.classes), activation="softmax")
        ])
        
        model.compile(
            optimizer="adam", 
            loss="sparse_categorical_crossentropy", 
            metrics=["accuracy"]
        )
        
        print("Model Architecture:")
        model.summary()
        
        # Train model
        print("Training...")
        history = model.fit(
            X_train, y_train, 
            validation_split=0.2, 
            epochs=15, 
            batch_size=32, 
            verbose=1
        )
        
        # Evaluate
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        y_pred = np.argmax(model.predict(X_test), axis=1)
        
        training_time = time.time() - start_time
        
        # Store results
        self.results['tensorflow'] = {
            'accuracy': test_accuracy,
            'f1_score': f1_score(y_test, y_pred, average='macro'),
            'parameters': model.count_params(),
            'training_time': training_time,
            'framework': 'TensorFlow/Keras',
            'model_type': 'Simple CNN',
            'history': history.history,
            'predictions': y_pred,
            'true_labels': y_test
        }
        
        print(f"✅ TensorFlow completed: Accuracy = {test_accuracy:.4f}, Time = {training_time:.1f}s")
        return self.results['tensorflow']
    
    def run_pytorch_baseline(self, X, y):
        """Run PyTorch baseline"""
        if not PYTORCH_AVAILABLE:
            print("❌ PyTorch not available")
            return None
        
        print("\n🔥 Running PyTorch Baseline...")
        start_time = time.time()
        
        # Prepare data for PyTorch
        X_torch = torch.FloatTensor(X).unsqueeze(1)  # Add channel dimension
        y_torch = torch.LongTensor(y)
        
        # Split data
        indices = torch.randperm(len(X_torch))
        split_idx = int(0.8 * len(indices))
        train_indices = indices[:split_idx]
        test_indices = indices[split_idx:]
        
        X_train = X_torch[train_indices]
        X_test = X_torch[test_indices]
        y_train = y_torch[train_indices]
        y_test = y_torch[test_indices]
        
        # Create PyTorch model
        model = create_acoustic_model(
            model_type="cnn",
            input_shape=(N_MELS, X.shape[2]),  # (freq, time)
            num_classes=len(self.classes)
        )
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Train model
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        model.train()
        epochs = 15
        batch_size = 32
        
        print("Training...")
        for epoch in range(epochs):
            total_loss = 0
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(X_train)*batch_size:.4f}")
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test)
            _, predicted = torch.max(test_outputs, 1)
            test_accuracy = (predicted == y_test).float().mean().item()
        
        training_time = time.time() - start_time
        
        # Store results
        self.results['pytorch'] = {
            'accuracy': test_accuracy,
            'f1_score': f1_score(y_test.numpy(), predicted.numpy(), average='macro'),
            'parameters': sum(p.numel() for p in model.parameters()),
            'training_time': training_time,
            'framework': 'PyTorch',
            'model_type': 'CNN with Attention',
            'predictions': predicted.numpy(),
            'true_labels': y_test.numpy()
        }
        
        print(f"✅ PyTorch completed: Accuracy = {test_accuracy:.4f}, Time = {training_time:.1f}s")
        return self.results['pytorch']
    
    def compare_results(self):
        """Compare and visualize results"""
        print("\n📊 Framework Comparison Results")
        print("=" * 50)
        
        # Create comparison table
        comparison_data = []
        for framework, results in self.results.items():
            if results:
                comparison_data.append({
                    'Framework': results['framework'],
                    'Model Type': results['model_type'],
                    'Accuracy': f"{results['accuracy']:.4f}",
                    'F1-Score': f"{results['f1_score']:.4f}",
                    'Parameters': f"{results['parameters']:,}",
                    'Training Time (s)': f"{results['training_time']:.1f}"
                })
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            print(df.to_string(index=False))
            
            # Visualizations
            self.plot_comparison_charts()
            self.plot_training_curves()
            
            # Performance analysis
            self.analyze_performance()
        else:
            print("No results to compare")
    
    def plot_comparison_charts(self):
        """Plot comparison charts"""
        frameworks = []
        accuracies = []
        f1_scores = []
        parameters = []
        training_times = []
        
        for framework, results in self.results.items():
            if results:
                frameworks.append(results['framework'])
                accuracies.append(results['accuracy'])
                f1_scores.append(results['f1_score'])
                parameters.append(results['parameters'])
                training_times.append(results['training_time'])
        
        if len(frameworks) < 2:
            print("Need results from both frameworks for comparison")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy comparison
        bars1 = axes[0, 0].bar(frameworks, accuracies, color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
        axes[0, 0].set_title('Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_ylim(0, 1)
        for bar, acc in zip(bars1, accuracies):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                           f'{acc:.3f}', ha='center', va='bottom')
        
        # F1-Score comparison
        bars2 = axes[0, 1].bar(frameworks, f1_scores, color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
        axes[0, 1].set_title('F1-Score Comparison')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_ylim(0, 1)
        for bar, f1 in zip(bars2, f1_scores):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                           f'{f1:.3f}', ha='center', va='bottom')
        
        # Parameters comparison
        bars3 = axes[1, 0].bar(frameworks, parameters, color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
        axes[1, 0].set_title('Model Complexity (Parameters)')
        axes[1, 0].set_ylabel('Number of Parameters')
        for bar, params in zip(bars3, parameters):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(parameters)*0.01,
                           f'{params:,}', ha='center', va='bottom')
        
        # Training time comparison
        bars4 = axes[1, 1].bar(frameworks, training_times, color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
        axes[1, 1].set_title('Training Time Comparison')
        axes[1, 1].set_ylabel('Training Time (seconds)')
        for bar, time_val in zip(bars4, training_times):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(training_times)*0.01,
                           f'{time_val:.1f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/framework_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_curves(self):
        """Plot training curves for TensorFlow"""
        if 'tensorflow' in self.results and self.results['tensorflow'] and 'history' in self.results['tensorflow']:
            history = self.results['tensorflow']['history']
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # Loss curves
            ax1.plot(history['loss'], label='Training Loss', color='#FF6B6B')
            ax1.plot(history['val_loss'], label='Validation Loss', color='#4ECDC4')
            ax1.set_title('TensorFlow Training Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Accuracy curves
            ax2.plot(history['accuracy'], label='Training Accuracy', color='#FF6B6B')
            ax2.plot(history['val_accuracy'], label='Validation Accuracy', color='#4ECDC4')
            ax2.set_title('TensorFlow Training Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('results/tensorflow_training_curves.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def analyze_performance(self):
        """Analyze performance differences"""
        print("\n🔍 Performance Analysis")
        print("=" * 30)
        
        if len(self.results) < 2 or not all(self.results.values()):
            print("Need results from both frameworks for analysis")
            return
        
        pytorch_acc = self.results['pytorch']['accuracy']
        tensorflow_acc = self.results['tensorflow']['accuracy']
        
        pytorch_f1 = self.results['pytorch']['f1_score']
        tensorflow_f1 = self.results['tensorflow']['f1_score']
        
        pytorch_params = self.results['pytorch']['parameters']
        tensorflow_params = self.results['tensorflow']['parameters']
        
        pytorch_time = self.results['pytorch']['training_time']
        tensorflow_time = self.results['tensorflow']['training_time']
        
        # Determine winner
        if pytorch_acc > tensorflow_acc:
            acc_winner = "PyTorch"
            acc_margin = pytorch_acc - tensorflow_acc
        elif tensorflow_acc > pytorch_acc:
            acc_winner = "TensorFlow"
            acc_margin = tensorflow_acc - pytorch_acc
        else:
            acc_winner = "Tie"
            acc_margin = 0
        
        print(f"🏆 Accuracy Winner: {acc_winner} (margin: {acc_margin:.4f})")
        print(f"📏 Model Complexity: PyTorch ({pytorch_params:,}) vs TensorFlow ({tensorflow_params:,})")
        print(f"⏱️  Training Speed: PyTorch ({pytorch_time:.1f}s) vs TensorFlow ({tensorflow_time:.1f}s)")
        
        print("\n💡 Key Insights:")
        print("PyTorch Advantages:")
        print("  - More advanced architectures (attention, transformers)")
        print("  - Research flexibility and dynamic graphs")
        print("  - Better for experimentation")
        
        print("\nTensorFlow Advantages:")
        print("  - Simpler deployment pipeline")
        print("  - Better production tooling")
        print("  - Keras high-level API")
        
        print(f"\n🎯 Recommendation:")
        if acc_winner == "PyTorch":
            print("Use PyTorch for this underwater acoustic task due to better performance")
        elif acc_winner == "TensorFlow":
            print("Use TensorFlow for this underwater acoustic task due to better performance")
        else:
            print("Both frameworks perform similarly - choose based on deployment requirements")


def main():
    """Main comparison function"""
    comparison = UnderwaterAcousticComparison()
    
    # Generate synthetic data
    X, y = comparison.generate_synthetic_data(samples_per_class=120)
    
    # Run both frameworks
    if TENSORFLOW_AVAILABLE:
        comparison.run_tensorflow_baseline(X, y)
    
    if PYTORCH_AVAILABLE:
        comparison.run_pytorch_baseline(X, y)
    
    # Compare results
    comparison.compare_results()
    
    print("\n🎉 Framework comparison completed!")
    print("Results saved to: results/framework_comparison.png")


if __name__ == "__main__":
    main()