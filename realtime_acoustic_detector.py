# Real-time Acoustic Detector for Underwater Domain Awareness
# Command-line interface for hydrophone stream processing
# Usage: python src/realtime_acoustic_detector.py --binary_mode True --stream hydrophone_input.wav

import argparse
import numpy as np
import librosa
import tensorflow as tf
import soundfile as sf
import time
import logging
from datetime import datetime
from pathlib import Path
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/realtime_detector.log'),
        logging.StreamHandler()
    ]
)

class RealTimeAcousticDetector:
    def __init__(self, model_path, binary_mode=True, threshold=0.7):
        """Initialize real-time acoustic detector"""
        self.binary_mode = binary_mode
        self.threshold = threshold
        self.sr = 16000
        self.duration = 4.0
        self.n_mels = 64
        
        # Load model
        try:
            self.model = tf.keras.models.load_model(model_path)
            logging.info(f"✅ Model loaded: {model_path}")
        except Exception as e:
            logging.error(f"❌ Failed to load model: {e}")
            raise
        
        # Initialize detection statistics
        self.stats = {
            'total_processed': 0,
            'anomalies_detected': 0,
            'alerts_triggered': 0,
            'start_time': datetime.now()
        }
    
    def process_audio_stream(self, audio_file_path, chunk_duration=1.0):
        """Process audio stream in real-time chunks"""
        logging.info(f"🎧 Starting real-time processing: {audio_file_path}")
        
        try:
            # Load audio file
            audio_data, sr = sf.read(audio_file_path)
            
            # Resample if necessary
            if sr != self.sr:
                audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=self.sr)
                logging.info(f"🔄 Resampled from {sr} Hz to {self.sr} Hz")
            
            # Calculate chunk parameters
            chunk_samples = int(chunk_duration * self.sr)
            window_samples = int(self.duration * self.sr)
            
            # Process audio in overlapping windows
            for start_idx in range(0, len(audio_data) - window_samples, chunk_samples):
                window_audio = audio_data[start_idx:start_idx + window_samples]
                
                # Process window
                result = self._process_audio_window(window_audio)
                
                # Log results
                timestamp = start_idx / self.sr
                self._log_detection_result(timestamp, result)
                
                # Update statistics
                self.stats['total_processed'] += 1
                if result['is_anomaly']:
                    self.stats['anomalies_detected'] += 1
                if result['alert_triggered']:
                    self.stats['alerts_triggered'] += 1
                
                # Simulate real-time delay
                time.sleep(chunk_duration)
            
            # Final statistics
            self._print_final_stats()
            
        except Exception as e:
            logging.error(f"❌ Error processing audio stream: {e}")
    
    def _process_audio_window(self, audio_window):
        """Process single audio window"""
        try:
            # Convert to mel spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio_window, 
                sr=self.sr, 
                n_mels=self.n_mels,
                hop_length=512
            )
            mel_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_input = mel_db[np.newaxis, ..., np.newaxis]
            
            # Model prediction
            prediction = self.model.predict(mel_input, verbose=0)[0]
            
            # Interpret results based on mode
            if self.binary_mode:
                # Binary classification: [normal, anomaly]
                anomaly_prob = prediction[1] if len(prediction) == 2 else prediction[0]
                confidence = max(prediction)
                is_anomaly = anomaly_prob > self.threshold
                event_type = "ANOMALY" if is_anomaly else "NORMAL"
            else:
                # Multi-class classification
                predicted_idx = np.argmax(prediction)
                confidence = prediction[predicted_idx]
                # Assume classes > 0 are anomalies (simplified)
                is_anomaly = predicted_idx > 0
                event_type = f"CLASS_{predicted_idx}"
                anomaly_prob = 1.0 - prediction[0] if predicted_idx > 0 else 0.0
            
            # Trigger alert if high-confidence anomaly
            alert_triggered = is_anomaly and confidence > 0.8
            
            return {
                'event_type': event_type,
                'confidence': float(confidence),
                'anomaly_probability': float(anomaly_prob),
                'is_anomaly': is_anomaly,
                'alert_triggered': alert_triggered,
                'raw_prediction': prediction.tolist()
            }
            
        except Exception as e:
            logging.error(f"Error processing window: {e}")
            return {
                'event_type': 'ERROR',
                'confidence': 0.0,
                'anomaly_probability': 0.0,
                'is_anomaly': False,
                'alert_triggered': False,
                'error': str(e)
            }
    
    def _log_detection_result(self, timestamp, result):
        """Log detection result with formatting"""
        status_emoji = "🚨" if result['alert_triggered'] else ("⚠️" if result['is_anomaly'] else "✅")
        
        log_msg = (
            f"{status_emoji} T={timestamp:.1f}s | "
            f"Type: {result['event_type']} | "
            f"Conf: {result['confidence']:.3f} | "
            f"Anomaly: {result['anomaly_probability']:.3f}"
        )
        
        if result['alert_triggered']:
            logging.warning(log_msg)
        else:
            logging.info(log_msg)
    
    def _print_final_stats(self):
        """Print final processing statistics"""
        runtime = (datetime.now() - self.stats['start_time']).total_seconds()
        
        print("\n" + "="*60)
        print("🔍 REAL-TIME DETECTION SUMMARY")
        print("="*60)
        print(f"⏱️  Total Runtime: {runtime:.1f} seconds")
        print(f"📊 Windows Processed: {self.stats['total_processed']}")
        print(f"🚨 Anomalies Detected: {self.stats['anomalies_detected']}")
        print(f"⚠️  Alerts Triggered: {self.stats['alerts_triggered']}")
        
        if self.stats['total_processed'] > 0:
            anomaly_rate = self.stats['anomalies_detected'] / self.stats['total_processed'] * 100
            alert_rate = self.stats['alerts_triggered'] / self.stats['total_processed'] * 100
            processing_fps = self.stats['total_processed'] / runtime
            
            print(f"📈 Anomaly Rate: {anomaly_rate:.1f}%")
            print(f"🔔 Alert Rate: {alert_rate:.1f}%")
            print(f"⚡ Processing Speed: {processing_fps:.1f} FPS")
        
        print("="*60)

def simulate_hydrophone_stream(output_path="hydrophone_input.wav", duration=60):
    """Generate simulated hydrophone data for testing"""
    from tensorflow_acoustic_classifier import generate_sound
    
    print(f"🎵 Generating simulated hydrophone stream: {duration}s")
    
    # Generate mixed underwater audio
    sr = 16000
    total_samples = int(duration * sr)
    stream_audio = np.zeros(total_samples)
    
    # Add background ocean noise
    stream_audio += 0.02 * np.random.randn(total_samples)
    
    # Add random events every 5-10 seconds
    event_types = ["ambient_noise", "ship_engine", "drone", "underwater_explosion"]
    
    for start_time in range(0, duration-4, np.random.randint(5, 11)):
        start_idx = start_time * sr
        event_type = np.random.choice(event_types)
        
        try:
            event_audio = generate_sound(event_type)
            end_idx = min(start_idx + len(event_audio), total_samples)
            stream_audio[start_idx:end_idx] += event_audio[:end_idx-start_idx] * 0.5
            print(f"  Added {event_type} at {start_time}s")
        except:
            # Fallback if classifier not available
            if event_type == "drone":
                t = np.linspace(0, 4, 4*sr)
                freq = np.random.choice([1200, 1500, 1800])
                buzz = 0.4 * np.sin(2*np.pi*freq*t)
                mod = 1 + 0.2 * np.sin(2*np.pi*5*t)
                event_audio = buzz * mod
            else:
                event_audio = 0.1 * np.random.randn(4*sr)
            
            end_idx = min(start_idx + len(event_audio), total_samples)
            stream_audio[start_idx:end_idx] += event_audio[:end_idx-start_idx]
    
    # Normalize and save
    stream_audio = stream_audio / (np.max(np.abs(stream_audio)) + 1e-9)
    sf.write(output_path, stream_audio, sr)
    print(f"✅ Simulated stream saved: {output_path}")

def main():
    """Main command-line interface"""
    parser = argparse.ArgumentParser(
        description="Real-time Underwater Acoustic Anomaly Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process hydrophone stream in binary mode
  python src/realtime_acoustic_detector.py --binary_mode True --stream hydrophone_input.wav
  
  # Process with custom threshold
  python src/realtime_acoustic_detector.py --stream input.wav --threshold 0.8
  
  # Generate test stream and process
  python src/realtime_acoustic_detector.py --generate_test_stream --duration 30
        """
    )
    
    parser.add_argument(
        '--stream', 
        type=str, 
        default='hydrophone_input.wav',
        help='Path to audio stream file (default: hydrophone_input.wav)'
    )
    
    parser.add_argument(
        '--model', 
        type=str, 
        default='checkpoints/tensorflow_acoustic_classifier.h5',
        help='Path to trained model (default: checkpoints/tensorflow_acoustic_classifier.h5)'
    )
    
    parser.add_argument(
        '--binary_mode', 
        type=bool, 
        default=True,
        help='Use binary classification mode (default: True)'
    )
    
    parser.add_argument(
        '--threshold', 
        type=float, 
        default=0.7,
        help='Anomaly detection threshold (default: 0.7)'
    )
    
    parser.add_argument(
        '--chunk_duration', 
        type=float, 
        default=1.0,
        help='Processing chunk duration in seconds (default: 1.0)'
    )
    
    parser.add_argument(
        '--generate_test_stream', 
        action='store_true',
        help='Generate simulated hydrophone stream for testing'
    )
    
    parser.add_argument(
        '--duration', 
        type=int, 
        default=60,
        help='Duration of test stream in seconds (default: 60)'
    )
    
    args = parser.parse_args()
    
    # Create necessary directories
    Path('logs').mkdir(exist_ok=True)
    
    print("🌊 Real-time Underwater Acoustic Detector")
    print("="*50)
    
    # Generate test stream if requested
    if args.generate_test_stream:
        simulate_hydrophone_stream(args.stream, args.duration)
        print(f"Generated test stream: {args.stream}")
        return
    
    # Check if audio file exists
    if not Path(args.stream).exists():
        print(f"❌ Audio file not found: {args.stream}")
        print("💡 Use --generate_test_stream to create a test file")
        return
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"❌ Model not found: {args.model}")
        print("💡 Train model first using: python src/tensorflow_acoustic_classifier.py")
        return
    
    try:
        # Initialize detector
        detector = RealTimeAcousticDetector(
            model_path=args.model,
            binary_mode=args.binary_mode,
            threshold=args.threshold
        )
        
        print(f"🎧 Stream: {args.stream}")
        print(f"🤖 Model: {args.model}")
        print(f"🎯 Mode: {'Binary' if args.binary_mode else 'Multi-class'}")
        print(f"⚠️  Threshold: {args.threshold}")
        print(f"⏱️  Chunk: {args.chunk_duration}s")
        print("-"*50)
        
        # Process stream
        detector.process_audio_stream(args.stream, args.chunk_duration)
        
    except KeyboardInterrupt:
        print("\n⏹️  Detection stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

if __name__ == "__main__":
    exit(main())