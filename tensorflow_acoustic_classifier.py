# TensorFlow Acoustic Classification for Underwater Domain Awareness
# Based on simplified audio simulation approach
# Requirements: tensorflow, librosa, numpy, scikit-learn, matplotlib

import numpy as np
import librosa
import librosa.display
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, roc_auc_score
import matplotlib.pyplot as plt

# -----------------------------
# Configuration
# -----------------------------
SR = 16000   # Sampling rate
DURATION = 4 # seconds
N_SAMPLES = SR * DURATION
t = np.linspace(0, DURATION, N_SAMPLES, False)

# Sound classes based on project memory
NORMAL_CLASSES = ["ambient_noise", "ship_engine", "ocean_current"]
ANOMALY_CLASSES = ["sonar_ping", "underwater_explosion", "unknown_intruder", "mammal_distress", "drone"]
ALL_CLASSES = NORMAL_CLASSES + ANOMALY_CLASSES

np.random.seed(42)
tf.random.set_seed(42)

print("🌊 TensorFlow Underwater Acoustic Classification")
print("=" * 60)
print(f"Normal sounds: {NORMAL_CLASSES}")
print(f"Anomaly sounds: {ANOMALY_CLASSES}")

# -----------------------------
# Simplified Audio Generators
# -----------------------------

def ambient_noise():
    """Low power white noise background"""
    return 0.05 * np.random.randn(N_SAMPLES)

def ship_engine():
    """Low frequency engine harmonics"""
    base = 60  # Hz fundamental
    signal = 0.3*np.sin(2*np.pi*base*t)            # base tone
    signal += 0.15*np.sin(2*np.pi*2*base*t)        # 2nd harmonic
    signal += 0.07*np.sin(2*np.pi*3*base*t)        # 3rd harmonic
    signal += ambient_noise()                      # add slight noise
    return signal

def ocean_current():
    """Smooth modulated noise"""
    noise = 0.1*np.random.randn(N_SAMPLES)         # background noise
    mod = 1 + 0.3*np.sin(2*np.pi*0.2*t)            # slow oscillation (~0.2 Hz)
    return noise * mod

def sonar_ping():
    """Sharp high-frequency pulses"""
    signal = ambient_noise()
    n_pings = np.random.randint(3, 6)
    
    for _ in range(n_pings):
        ping_start = np.random.uniform(0.5, DURATION-0.5)
        ping_duration = 0.1  # seconds
        ping_samples = int(ping_duration * SR)
        start_idx = int(ping_start * SR)
        
        # 2kHz ping with exponential decay
        ping_t = np.linspace(0, ping_duration, ping_samples)
        ping = 0.8 * np.sin(2*np.pi*2000*ping_t) * np.exp(-ping_t*20)
        
        end_idx = min(start_idx + ping_samples, len(signal))
        signal[start_idx:end_idx] += ping[:end_idx-start_idx]
    
    return signal

def underwater_explosion():
    """Broadband noise burst"""
    pulse = np.zeros(N_SAMPLES)
    start = np.random.randint(2000, 4000)            # random start position
    length = int(0.1 * SR)                           # 100 ms burst
    burst = np.random.randn(length) * np.hanning(length) * 2.0
    pulse[start:start+length] = burst
    return pulse + 0.05*np.random.randn(N_SAMPLES)   # add background noise

def unknown_intruder():
    """Irregular mechanical noise"""
    signal = ambient_noise()
    
    for _ in range(np.random.randint(2, 5)):
        start_time = np.random.uniform(0, DURATION-1)
        duration = np.random.uniform(0.3, 0.8)
        start_idx = int(start_time * SR)
        duration_samples = int(duration * SR)
        
        # Multiple frequency mechanical noise
        mech_t = np.linspace(0, duration, duration_samples)
        freq1 = np.random.uniform(150, 300)
        freq2 = np.random.uniform(400, 800)
        
        mechanical = 0.4 * np.sin(2*np.pi*freq1*mech_t)
        mechanical += 0.2 * np.sin(2*np.pi*freq2*mech_t)
        mechanical += 0.1 * np.random.randn(duration_samples)
        
        end_idx = min(start_idx + duration_samples, len(signal))
        signal[start_idx:end_idx] += mechanical[:end_idx-start_idx]
    
    return signal

def drone():
    """Underwater drone with variable frequency buzz"""
    freq = np.random.choice([1200, 1500, 1800])      # pick a buzz frequency
    buzz = 0.4*np.sin(2*np.pi*freq*t)
    mod = 1 + 0.2*np.sin(2*np.pi*5*t)                # amplitude modulation (~5 Hz)
    return buzz * mod + 0.05*np.random.randn(N_SAMPLES)

def mammal_distress():
    """Frequency sweep distress call"""
    signal = ambient_noise()
    call_start = np.random.uniform(0.5, DURATION-2.0)
    call_duration = np.random.uniform(1.0, 2.0)
    start_idx = int(call_start * SR)
    call_samples = int(call_duration * SR)
    
    call_t = np.linspace(0, call_duration, call_samples)
    # Frequency sweep from high to low
    freq_sweep = np.linspace(800, 200, len(call_t))
    call = 0.6 * np.sin(2*np.pi*freq_sweep*call_t)
    
    # Amplitude modulation
    mod_freq = 5
    amplitude_mod = 0.5 + 0.5 * np.sin(2*np.pi*mod_freq*call_t)
    call *= amplitude_mod
    
    end_idx = min(start_idx + call_samples, len(signal))
    signal[start_idx:end_idx] += call[:end_idx-start_idx]
    
    return signal

# -----------------------------
# Sound Generation Functions
# -----------------------------
SOUND_GENERATORS = {
    "ambient_noise": ambient_noise,
    "ship_engine": ship_engine,
    "ocean_current": ocean_current,
    "sonar_ping": sonar_ping,
    "underwater_explosion": underwater_explosion,
    "unknown_intruder": unknown_intruder,
    "mammal_distress": mammal_distress,
    "drone": drone
}

def generate_sound(class_name):
    """Generate sound for given class"""
    if class_name not in SOUND_GENERATORS:
        raise ValueError(f"Unknown class: {class_name}")
    
    signal = SOUND_GENERATORS[class_name]()
    # Normalize
    signal = signal / (np.max(np.abs(signal)) + 1e-9)
    return signal.astype(np.float32)

# -----------------------------
# Visualization Functions
# -----------------------------
def to_mel(y):
    """Convert audio to mel spectrogram"""
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64)
    return librosa.power_to_db(mel, ref=np.max)

def visualize_sounds():
    """Visualize mel spectrograms of different sound types"""
    sounds = {
        "Ambient": ambient_noise(),
        "Ship Engine": ship_engine(),
        "Ocean Current": ocean_current()
    }
    
    print("\n📊 Generating sound visualizations...")
    
    for name, wav in sounds.items():
        mel = to_mel(wav)
        plt.figure(figsize=(8,3))
        librosa.display.specshow(mel, sr=SR, x_axis="time", y_axis="mel")
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"{name} Spectrogram")
        plt.tight_layout()
        plt.savefig(f'results/{name.lower().replace(" ", "_")}_spectrogram.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    print("✅ Sound visualizations complete!")

# -----------------------------
# Dataset Creation
# -----------------------------
def create_acoustic_dataset(samples_per_class=100):
    """Create dataset with mel spectrograms - Multi-class approach"""
    X, y = [], []
    
    print(f"Generating {samples_per_class} samples per class...")
    
    for class_idx, class_name in enumerate(ALL_CLASSES):
        print(f"  Generating {class_name}...")
        
        for _ in range(samples_per_class):
            # Generate audio
            audio = generate_sound(class_name)
            
            # Convert to mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio, sr=SR, n_mels=64, hop_length=512
            )
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            X.append(mel_db)
            y.append(class_idx)
    
    X = np.array(X)[..., np.newaxis]  # Add channel dimension
    y = np.array(y)
    
    print(f"Dataset created: {X.shape}, Labels: {y.shape}")
    return X, y

def create_binary_dataset(n_normal=200, n_anomaly=100):
    """Create binary dataset (normal vs anomaly) - Simplified approach"""
    X, y = [], []
    
    print(f"Creating binary dataset: {n_normal} normal, {n_anomaly} anomaly samples")
    
    # Normal sounds - equal distribution
    for _ in range(n_normal // 3):
        for gen in [ambient_noise, ship_engine, ocean_current]:
            wav = gen()
            mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_mels=64)
            X.append(librosa.power_to_db(mel, ref=np.max))
            y.append(0)  # normal
    
    # Anomaly sounds - focused on key threats
    for _ in range(n_anomaly // 2):
        for gen in [underwater_explosion, drone]:
            wav = gen()
            mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_mels=64)
            X.append(librosa.power_to_db(mel, ref=np.max))
            y.append(1)  # anomaly
    
    X = np.array(X)[..., np.newaxis]  # shape: (samples, mel_bins, time, 1)
    y = np.array(y)
    
    print(f"Binary dataset created: {X.shape}, Labels: {y.shape}")
    print(f"Normal samples: {np.sum(y == 0)}, Anomaly samples: {np.sum(y == 1)}")
    return X, y

# -----------------------------
# TensorFlow Model
# -----------------------------
def create_acoustic_model(input_shape, num_classes):
    """Create CNN model for acoustic classification"""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # First conv block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second conv block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third conv block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

# -----------------------------
# Training and Evaluation
# -----------------------------
def train_acoustic_classifier(binary_mode=False):
    """Train the acoustic classification model"""
    # Create dataset - choose binary or multi-class
    if binary_mode:
        X, y = create_binary_dataset(n_normal=200, n_anomaly=100)
        num_classes = 2
        class_names = ["Normal", "Anomaly"]
        print("\n🎯 Training in BINARY mode (Normal vs Anomaly)")
    else:
        X, y = create_acoustic_dataset(samples_per_class=120)
        num_classes = len(ALL_CLASSES)
        class_names = ALL_CLASSES
        print(f"\n🎯 Training in MULTI-CLASS mode ({num_classes} classes)")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f\"Training set: {X_train.shape}\")
    print(f\"Test set: {X_test.shape}\")
    
    # Create model
    model = create_acoustic_model(X_train.shape[1:], num_classes)
    
    # Compile
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(\"\n🤖 Model Architecture:\")
    model.summary()
    
    # Train
    print(\"\n🚀 Training model...\")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=15,
        batch_size=32,
        verbose=1
    )
    
    # Evaluate
    print(\"\n📊 Evaluating model...\")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    # Predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Metrics
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f\"\n🎯 Results:\")
    print(f\"Test Accuracy: {test_accuracy:.4f}\")
    print(f\"Test Loss: {test_loss:.4f}\")
    print(f\"F1-Score: {f1:.4f}\")
    
    print(\"\n📋 Classification Report:\")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Anomaly detection metrics
    normal_indices = [i for i, cls in enumerate(ALL_CLASSES) if cls in NORMAL_CLASSES]
    anomaly_indices = [i for i, cls in enumerate(ALL_CLASSES) if cls in ANOMALY_CLASSES]
    
    # Binary classification: normal vs anomaly
    y_binary_true = [0 if label in normal_indices else 1 for label in y_test]
    y_binary_pred_probs = [sum(y_pred_probs[i][j] for j in anomaly_indices) for i in range(len(y_test))]
    
    try:
        auc_score = roc_auc_score(y_binary_true, y_binary_pred_probs)
        print(f\"\n🔍 Anomaly Detection AUC: {auc_score:.4f}\")
    except ValueError:
        print(\"\n⚠️ Cannot compute AUC (insufficient class diversity)\")
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/tensorflow_acoustic_training.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Save model
    model.save('checkpoints/tensorflow_acoustic_classifier.h5')
    print(\"\n💾 Model saved to checkpoints/tensorflow_acoustic_classifier.h5\")
    
    return model, history, (test_accuracy, f1)

# -----------------------------
# Inference Demo
# -----------------------------
def demo_inference(model=None):
    \"\"\"Demonstrate real-time inference\"\"\"
    if model is None:
        try:
            model = tf.keras.models.load_model('checkpoints/tensorflow_acoustic_classifier.h5')
        except:
            print(\"❌ No saved model found. Train first.\")
            return
    
    print(\"\n🔍 Inference Demo - Testing each sound type:\")
    print(\"-\" * 50)
    
    for class_name in ALL_CLASSES:
        # Generate test audio
        audio = generate_sound(class_name)
        
        # Convert to mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=64)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_input = mel_db[np.newaxis, ..., np.newaxis]
        
        # Predict
        probs = model.predict(mel_input, verbose=0)[0]
        predicted_idx = np.argmax(probs)
        predicted_class = ALL_CLASSES[predicted_idx]
        confidence = probs[predicted_idx]
        
        # Determine if anomaly
        is_anomaly = class_name in ANOMALY_CLASSES
        anomaly_prob = sum(probs[i] for i, cls in enumerate(ALL_CLASSES) if cls in ANOMALY_CLASSES)
        
        status = \"🚨 ANOMALY\" if is_anomaly else \"✅ NORMAL\"
        
        print(f\"{status} | True: {class_name:15} | Pred: {predicted_class:15} | Conf: {confidence:.3f} | Anomaly Prob: {anomaly_prob:.3f}\")

if __name__ == \"__main__\":
    print(\"🌊 Starting TensorFlow Acoustic Classification Training...\")
    
    # Visualize sounds first
    visualize_sounds()
    
    # Train model
    model, history, metrics = train_acoustic_classifier()
    
    # Demo inference
    demo_inference(model)
    
    print(\"\n✅ Training and evaluation complete!\")
    print(\"=\"*60)
    print(\"📝 Summary:\")
    print(f\"   • Test Accuracy: {metrics[0]:.4f}\")
    print(f\"   • F1-Score: {metrics[1]:.4f}\")
    print(f\"   • Classes: {len(ALL_CLASSES)} ({len(NORMAL_CLASSES)} normal, {len(ANOMALY_CLASSES)} anomaly)\")
    print(f\"   • Model saved for deployment\")
    print(\"\n🔄 Integration ready for dashboard.py and framework comparison\")