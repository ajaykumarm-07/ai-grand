import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

SR = 16000   # Sampling rate
DURATION = 4 # seconds
N_SAMPLES = SR * DURATION
t = np.linspace(0, DURATION, N_SAMPLES, False)

np.random.seed(42)
tf.random.set_seed(42)

# --------------------------
# NORMAL SOUNDS
# --------------------------

# 1. Ambient noise (low amplitude random noise)
def ambient_noise():
    return 0.05 * np.random.randn(N_SAMPLES)   # low power white noise

# 2. Ship engine (low-frequency hum + harmonics)
def ship_engine():
    base = 50   # Hz fundamental
    signal = 0.3*np.sin(2*np.pi*base*t)
    signal += 0.15*np.sin(2*np.pi*2*base*t)  # 2nd harmonic
    signal += 0.05*np.sin(2*np.pi*3*base*t)  # 3rd harmonic
    signal += ambient_noise()
    return signal

# 3. Ocean currents (smooth noise with low freq modulation)
def ocean_current():
    noise = 0.1*np.random.randn(N_SAMPLES)
    mod = np.sin(2*np.pi*0.2*t)  # slow oscillation
    return noise * mod

# --------------------------
# ANOMALY SOUNDS
# --------------------------

# 4. Submarine sonar ping (sharp, high-frequency pulse)
def sonar_ping():
    signal = ambient_noise()
    # Add 3-5 sonar pings at random times
    n_pings = np.random.randint(3, 6)
    for _ in range(n_pings):
        ping_start = np.random.uniform(0.5, DURATION-0.5)
        ping_samples = int(0.1 * SR)  # 0.1s ping duration
        start_idx = int(ping_start * SR)
        
        # Generate ping (2kHz tone with exponential decay)
        ping_t = np.linspace(0, 0.1, ping_samples)
        ping = 0.8 * np.sin(2*np.pi*2000*ping_t) * np.exp(-ping_t*20)
        
        # Add to signal
        end_idx = min(start_idx + ping_samples, len(signal))
        signal[start_idx:end_idx] += ping[:end_idx-start_idx]
    
    return signal

# 5. Underwater explosion (sudden broadband noise burst)
def underwater_explosion():
    signal = ambient_noise()
    # Explosion at random time
    explosion_start = np.random.uniform(1.0, DURATION-1.0)
    explosion_samples = int(0.5 * SR)  # 0.5s explosion
    start_idx = int(explosion_start * SR)
    
    # Generate explosion (broadband noise with exponential decay)
    explosion_t = np.linspace(0, 0.5, explosion_samples)
    explosion = 2.0 * np.random.randn(explosion_samples) * np.exp(-explosion_t*8)
    
    # Add low-frequency rumble
    rumble = 0.5 * np.sin(2*np.pi*30*explosion_t) * np.exp(-explosion_t*5)
    explosion += rumble
    
    # Add to signal
    end_idx = min(start_idx + explosion_samples, len(signal))
    signal[start_idx:end_idx] += explosion[:end_idx-start_idx]
    
    return signal

# 6. Unknown intruder (irregular mechanical noise)
def unknown_intruder():
    signal = ambient_noise()
    # Irregular mechanical sounds
    for _ in range(np.random.randint(2, 5)):
        start_time = np.random.uniform(0, DURATION-1)
        duration = np.random.uniform(0.3, 0.8)
        start_idx = int(start_time * SR)
        duration_samples = int(duration * SR)
        
        # Generate mechanical noise (multiple frequencies)
        mech_t = np.linspace(0, duration, duration_samples)
        freq1 = np.random.uniform(150, 300)
        freq2 = np.random.uniform(400, 800)
        
        mechanical = 0.4 * np.sin(2*np.pi*freq1*mech_t)
        mechanical += 0.2 * np.sin(2*np.pi*freq2*mech_t)
        mechanical += 0.1 * np.random.randn(duration_samples)  # add noise
        
        # Add to signal
        end_idx = min(start_idx + duration_samples, len(signal))
        signal[start_idx:end_idx] += mechanical[:end_idx-start_idx]
    
    return signal

# 7. Marine mammal distress call (unusual frequency pattern)
def mammal_distress():
    signal = ambient_noise()
    # Distress call with varying frequency
    call_start = np.random.uniform(0.5, DURATION-2.0)
    call_duration = np.random.uniform(1.0, 2.0)
    start_idx = int(call_start * SR)
    call_samples = int(call_duration * SR)
    
    call_t = np.linspace(0, call_duration, call_samples)
    # Frequency sweep from high to low (distress pattern)
    freq_sweep = np.linspace(800, 200, len(call_t))
    call = 0.6 * np.sin(2*np.pi*freq_sweep*call_t)
    
    # Add amplitude modulation (pulsing effect)
    mod_freq = 5  # Hz
    amplitude_mod = 0.5 + 0.5 * np.sin(2*np.pi*mod_freq*call_t)
    call *= amplitude_mod
    
    # Add to signal
    end_idx = min(start_idx + call_samples, len(signal))
    signal[start_idx:end_idx] += call[:end_idx-start_idx]
    
    return signal

# --------------------------
# COMBINED SCENARIOS
# --------------------------

def normal_underwater_scene():
    """Generate a normal underwater acoustic scene"""
    base = ocean_current()
    
    # Randomly add normal sounds
    if np.random.random() > 0.5:
        base += 0.7 * ship_engine()
    
    # Always have some ambient noise
    base += ambient_noise()
    
    return base

def anomalous_underwater_scene():
    """Generate an anomalous underwater acoustic scene"""
    base = ocean_current() + ambient_noise()
    
    # Randomly select one type of anomaly
    anomaly_type = np.random.choice([
        sonar_ping, underwater_explosion, 
        unknown_intruder, mammal_distress
    ])
    
    base += anomaly_type()
    
    # Sometimes add normal background sounds
    if np.random.random() > 0.7:
        base += 0.3 * ship_engine()
    
    return base

# --------------------------
# VISUALIZATION & ANALYSIS
# --------------------------

def analyze_audio(signal, title="Audio Signal"):
    """Visualize audio signal and its spectrogram"""
    # Normalize signal
    signal = signal / (np.max(np.abs(signal)) + 1e-9)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Time domain plot
    axes[0, 0].plot(t, signal)
    axes[0, 0].set_title(f'{title} - Time Domain')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Frequency domain (FFT)
    fft = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(signal), 1/SR)
    axes[0, 1].plot(freqs[:len(freqs)//2], np.abs(fft)[:len(fft)//2])
    axes[0, 1].set_title(f'{title} - Frequency Domain')
    axes[0, 1].set_xlabel('Frequency (Hz)')
    axes[0, 1].set_ylabel('Magnitude')
    axes[0, 1].set_xlim(0, 2000)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Spectrogram
    D = librosa.stft(signal)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    img = librosa.display.specshow(
        S_db, sr=SR, x_axis='time', y_axis='hz',
        ax=axes[1, 0], cmap='viridis'
    )
    axes[1, 0].set_title(f'{title} - Spectrogram')
    axes[1, 0].set_ylim(0, 2000)
    plt.colorbar(img, ax=axes[1, 0], format='%+2.0f dB')
    
    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=signal, sr=SR, n_mels=64)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    img2 = librosa.display.specshow(
        mel_db, sr=SR, x_axis='time', y_axis='mel',
        ax=axes[1, 1], cmap='viridis'
    )
    axes[1, 1].set_title(f'{title} - Mel Spectrogram')
    plt.colorbar(img2, ax=axes[1, 1], format='%+2.0f dB')
    
    plt.tight_layout()
    return fig

# --------------------------
# DEMO & TESTING
# --------------------------

if __name__ == "__main__":
    print("🌊 Underwater Audio Simulation System")
    print("=" * 50)
    
    # Generate examples of each sound type
    sounds = {
        "Ambient Noise": ambient_noise(),
        "Ship Engine": ship_engine(),
        "Ocean Current": ocean_current(),
        "Sonar Ping": sonar_ping(),
        "Underwater Explosion": underwater_explosion(),
        "Unknown Intruder": unknown_intruder(),
        "Mammal Distress": mammal_distress(),
        "Normal Scene": normal_underwater_scene(),
        "Anomalous Scene": anomalous_underwater_scene()
    }
    
    # Analyze and visualize each sound
    for name, signal in sounds.items():
        print(f"\n📊 Analyzing: {name}")
        fig = analyze_audio(signal, name)
        plt.savefig(f'results/audio_analysis_{name.lower().replace(" ", "_")}.png', 
                   dpi=150, bbox_inches='tight')
        plt.show()
        
        # Basic statistics
        rms = np.sqrt(np.mean(signal**2))
        peak = np.max(np.abs(signal))
        print(f"   RMS: {rms:.4f}, Peak: {peak:.4f}")
    
    print("\n✅ Audio simulation complete!")
    print("🔄 Key Features:")
    print("- Normal vs. Anomalous sound classification")
    print("- Realistic underwater acoustic scenarios") 
    print("- Comprehensive visualization and analysis")
    print("- Ready for anomaly detection model training")