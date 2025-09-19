# Underwater Domain Awareness - Event Detection (Audio)
# Requires: tensorflow, librosa, numpy, sklearn
# Install: pip install tensorflow librosa scikit-learn

import numpy as np
import librosa, librosa.display
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# -----------------------------
# Configurations
# -----------------------------
SR = 16000
DURATION = 6.0      # seconds per clip
WIN_SIZE = 0.5      # detection window size (seconds)
N_MELS = 64
EVENTS = ["none", "ship", "mammal", "sonar"]

np.random.seed(42)
tf.random.set_seed(42)

# -----------------------------
# Synthetic event generators
# -----------------------------
def sine_wave(freq, duration, sr=SR):
    t = np.linspace(0, duration, int(sr*duration), False)
    return 0.5 * np.sin(2*np.pi*freq*t)

def noise(duration, sr=SR, amp=0.3):
    return amp * np.random.randn(int(sr*duration))

def make_event(label, duration):
    if label == "ship":
        return sine_wave(120, duration) + noise(duration, amp=0.2)
    elif label == "mammal":
        t = np.linspace(0, duration, int(SR*duration))
        freq = np.linspace(400, 900, t.size)
        return 0.6*np.sin(2*np.pi*freq*t)
    elif label == "sonar":
        return np.sin(2*np.pi*2000*np.linspace(0, duration, int(SR*duration)))
    else:
        return noise(duration, amp=0.1)

# -----------------------------
# Generate labeled audio clips
# -----------------------------
def generate_clip():
    total_samples = int(SR*DURATION)
    clip = noise(DURATION, amp=0.1)
    labels = np.zeros(int(DURATION/WIN_SIZE))  # per window label
    
    # randomly add 1–2 events
    n_events = np.random.randint(1, 3)
    for _ in range(n_events):
        label = np.random.choice(EVENTS[1:])  # not "none"
        start_time = np.random.uniform(0, DURATION-1)
        start = int(start_time*SR)
        ev = make_event(label, 1.0)  # 1s event
        clip[start:start+len(ev)] += ev
        # mark label in detection window
        win_idx = int(start_time / WIN_SIZE)
        if win_idx < len(labels):
            labels[win_idx] = EVENTS.index(label)
    
    clip = clip / (np.max(np.abs(clip)) + 1e-9)
    return clip, labels

# -----------------------------
# Dataset creation
# -----------------------------
def create_dataset(n_samples=200):
    X, Y = [], []
    for _ in range(n_samples):
        wav, labels = generate_clip()
        mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Split into windows for event detection
        n_windows = int(DURATION / WIN_SIZE)
        win_samples = int(SR * WIN_SIZE)
        mel_win_samples = mel_db.shape[1] // n_windows
        
        for i in range(n_windows):
            start_mel = i * mel_win_samples
            end_mel = min((i+1) * mel_win_samples, mel_db.shape[1])
            mel_window = mel_db[:, start_mel:end_mel]
            
            # Pad if necessary to ensure consistent shape
            if mel_window.shape[1] < mel_win_samples:
                pad_width = mel_win_samples - mel_window.shape[1]
                mel_window = np.pad(mel_window, ((0,0), (0,pad_width)), mode='constant')
            
            X.append(mel_window)
            Y.append(int(labels[i]))
    
    X = np.array(X)[..., np.newaxis]  # Add channel dimension
    Y = np.array(Y)
    return X, Y

print("Generating event detection dataset...")
X, Y = create_dataset(300)
print(f"Dataset shape: {X.shape}, Labels: {Y.shape}")
print(f"Event classes: {EVENTS}")
print(f"Class distribution: {np.bincount(Y)}")

# -----------------------------
# Train/Test Split
# -----------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=42
)

# -----------------------------
# Event Detection Model
# -----------------------------
model = models.Sequential([
    layers.Input(shape=X_train.shape[1:]),
    layers.Conv2D(32, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation="relu", padding="same"),
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(len(EVENTS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy", 
    metrics=["accuracy"]
)

print("\nEvent Detection Model Architecture:")
model.summary()

# -----------------------------
# Training
# -----------------------------
print("\nTraining event detection model...")
history = model.fit(
    X_train, Y_train,
    validation_split=0.2,
    epochs=15,
    batch_size=32,
    verbose=2
)

# -----------------------------
# Evaluation
# -----------------------------
print("\nEvaluating model...")
test_loss, test_accuracy = model.evaluate(X_test, Y_test, verbose=0)
Y_pred = np.argmax(model.predict(X_test), axis=1)

print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

print("\nClassification Report:")
print(classification_report(Y_test, Y_pred, target_names=EVENTS))

# -----------------------------
# Real-time Event Detection Demo
# -----------------------------
print("\n" + "="*50)
print("REAL-TIME EVENT DETECTION DEMO")
print("="*50)

def detect_events_in_clip(clip_duration=6.0):
    """Simulate real-time event detection on a test clip"""
    wav, true_labels = generate_clip()
    mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    n_windows = int(DURATION / WIN_SIZE)
    mel_win_samples = mel_db.shape[1] // n_windows
    
    print(f"\nAnalyzing {clip_duration}s audio clip...")
    print(f"Detection window size: {WIN_SIZE}s")
    print(f"Number of windows: {n_windows}")
    
    detected_events = []
    for i in range(n_windows):
        start_mel = i * mel_win_samples
        end_mel = min((i+1) * mel_win_samples, mel_db.shape[1])
        mel_window = mel_db[:, start_mel:end_mel]
        
        # Pad if necessary
        if mel_window.shape[1] < mel_win_samples:
            pad_width = mel_win_samples - mel_window.shape[1]
            mel_window = np.pad(mel_window, ((0,0), (0,pad_width)), mode='constant')
        
        # Predict
        mel_input = mel_window[np.newaxis, ..., np.newaxis]
        probs = model.predict(mel_input, verbose=0)[0]
        predicted_class = np.argmax(probs)
        confidence = np.max(probs)
        
        time_start = i * WIN_SIZE
        time_end = (i + 1) * WIN_SIZE
        
        detected_events.append({
            'window': i,
            'time_range': f"{time_start:.1f}-{time_end:.1f}s",
            'predicted': EVENTS[predicted_class],
            'confidence': confidence,
            'true_label': EVENTS[int(true_labels[i])]
        })
        
        if predicted_class > 0:  # Not "none"
            print(f"🔊 Time {time_start:.1f}-{time_end:.1f}s: "
                  f"Detected '{EVENTS[predicted_class]}' "
                  f"(confidence: {confidence:.3f}) "
                  f"[True: '{EVENTS[int(true_labels[i])]}']")
    
    return detected_events

# Run detection demo
events = detect_events_in_clip()

# Summary statistics
correct_detections = sum(1 for e in events if e['predicted'] == e['true_label'])
total_windows = len(events)
detection_accuracy = correct_detections / total_windows

print(f"\nDetection Summary:")
print(f"Total windows analyzed: {total_windows}")
print(f"Correct detections: {correct_detections}")
print(f"Window-level accuracy: {detection_accuracy:.3f}")

# Event-level statistics
predicted_events = [e for e in events if e['predicted'] != 'none']
true_events = [e for e in events if e['true_label'] != 'none']

print(f"Events detected: {len(predicted_events)}")
print(f"True events: {len(true_events)}")

print("\n✅ Event Detection Baseline Complete!")
print("="*50)
print("🔄 Key Features:")
print("- Sliding window event detection in continuous audio")
print("- Multi-class event classification (ship, mammal, sonar)")
print("- Real-time detection simulation")
print("- Window-level and event-level evaluation metrics")