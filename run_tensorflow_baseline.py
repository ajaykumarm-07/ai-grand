# Underwater Domain Awareness (UDA) – Acoustic Classification Baseline
# Requirements: pip install tensorflow librosa scikit-learn numpy

import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# -----------------------------
# Configurations
# -----------------------------
SR = 16000       # Sample rate (Hz)
DURATION = 3.0   # Length of each audio clip (seconds)
N_MELS = 64      # Mel filterbanks
CLASSES = ["ship", "mammal", "drone", "sonar", "ambient"]

np.random.seed(42)
tf.random.set_seed(42)

# -----------------------------
# Synthetic audio generators
# -----------------------------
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
        for _ in range(3):
            start = np.random.randint(0, len(clip)-SR//10)
            ping = np.sin(2*np.pi*2000*np.linspace(0,0.05,int(SR*0.05)))
            clip[start:start+len(ping)] += ping
    else:  # ambient
        clip = noise(DURATION, amp=0.3)
    clip = clip / (np.max(np.abs(clip)) + 1e-9)
    return clip.astype(np.float32)

# ------------------------------
# Dataset creation
# ------------------------------
def create_dataset(samples_per_class=80):
    X, y = [], []
    for idx, label in enumerate(CLASSES):
        for _ in range(samples_per_class):
            wav = generate_clip(label)
            mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_mels=N_MELS)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            X.append(mel_db)
            y.append(idx)
    X = np.array(X)[..., np.newaxis]  # add channel dimension
    y = np.array(y)
    return X, y

print("Generating dataset...")
X, y = create_dataset(100)
print("Dataset:", X.shape, y.shape)

# ------------------------------
# Train / Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------
# CNN Model
# -----------------------------
model = models.Sequential([
    layers.Input(shape=X_train.shape[1:]),
    layers.Conv2D(16, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(32, (3,3), activation="relu", padding="same"),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(CLASSES), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# -----------------------------
# Training
# -----------------------------
model.fit(X_train, y_train, validation_split=0.2, epochs=12, batch_size=32, verbose=2)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = np.argmax(model.predict(X_test), axis=1)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=CLASSES))

# -----------------------------
# Inference Example
# -----------------------------
demo_clip = generate_clip("mammal")
mel = librosa.feature.melspectrogram(y=demo_clip, sr=SR, n_mels=N_MELS)
mel_db = librosa.power_to_db(mel, ref=np.max)
mel_db = mel_db[np.newaxis, ..., np.newaxis]
probs = model.predict(mel_db)[0]

print("\nDemo Inference (Mammal synthetic):")
for i, c in enumerate(CLASSES):
    print(f"{c}: {probs[i]:.3f}")