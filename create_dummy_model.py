#!/usr/bin/env python3
"""
Create an optimized TensorFlow Lite model for maritime acoustic anomaly detection

This script creates a lightweight binary classification model specifically designed
for edge deployment on buoy hardware with sub-100ms inference requirements.
"""
import tensorflow as tf
import numpy as np
import argparse
import time
from pathlib import Path

def create_optimized_binary_model(input_shape=(128, 128, 1), optimize_for_size=True):
    """Create an optimized binary classification model for acoustic anomaly detection"""
    
    print(f"🎯 Creating optimized model for input shape: {input_shape}")
    
    if optimize_for_size:
        # Smaller model for edge deployment
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=input_shape),
            
            # Efficient feature extraction
            tf.keras.layers.Conv2D(16, (5, 5), strides=2, activation='relu', 
                                 kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu',
                                 kernel_regularizer=tf.keras.regularizers.l2(0.001)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.GlobalAveragePooling2D(),
            
            # Compact classification head
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation='sigmoid')  # Binary classification
        ])
    else:
        # Larger model for better accuracy
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
    
    # Compile with optimization-friendly settings
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_with_synthetic_data(model, samples=1000, epochs=3):
    """Train model with synthetic maritime acoustic data"""
    print(f"🎵 Generating {samples} synthetic training samples...")
    
    # Generate more realistic training data
    X_train = []
    y_train = []
    
    for i in range(samples):
        # Create spectrogram-like data
        spectrogram = np.random.random((128, 128, 1))
        
        # Add some structure to make it more realistic
        if i % 2 == 0:  # Normal underwater noise
            # Low-frequency dominant pattern
            spectrogram[:20, :, 0] *= 2.0  # Boost low frequencies
            spectrogram[60:, :, 0] *= 0.3  # Reduce high frequencies
            label = 0
        else:  # Anomaly (explosion, drone, submarine)
            # High-energy, broad-spectrum pattern
            spectrogram[40:80, :, 0] *= 3.0  # Boost mid frequencies
            # Add impulse-like patterns
            impulse_start = np.random.randint(0, 100)
            spectrogram[:, impulse_start:impulse_start+20, 0] *= 4.0
            label = 1
        
        # Normalize
        spectrogram = (spectrogram - np.mean(spectrogram)) / (np.std(spectrogram) + 1e-8)
        
        X_train.append(spectrogram)
        y_train.append(label)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    print(f"🔥 Training model for {epochs} epochs...")
    
    # Train with validation split
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    # Print final accuracy
    final_accuracy = history.history['val_accuracy'][-1]
    print(f"🎯 Final validation accuracy: {final_accuracy:.3f}")
    
    return model
    def convert_to_tflite(model, output_path="binary_model.tflite", quantize=True, optimize_size=True):
    """Convert Keras model to optimized TensorFlow Lite format"""
    
    print(f"🔄 Converting model to TensorFlow Lite...")
    
    # Create TensorFlow Lite converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Apply optimizations based on parameters
    if optimize_size:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        print("   ⚙️  Applied default optimizations")
    
    if quantize:
        # Enable quantization for smaller model size
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        print("   📏 Float16 quantization enabled")
    
    # Set optimization for edge deployment
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,  # Enable TF Lite ops
        tf.lite.OpsSet.SELECT_TF_OPS     # Enable some TF ops if needed
    ]
    
    try:
        # Convert the model
        tflite_model = converter.convert()
        
        # Save to file
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        # Analyze model
        model_size = len(tflite_model) / 1024  # KB
        size_mb = model_size / 1024  # MB
        
        print(f"✅ TensorFlow Lite model saved: {output_path}")
        print(f"   Size: {size_mb:.2f} MB ({model_size:.1f} KB)")
        
        # Check size requirement
        if size_mb < 10.0:
            print(f"   ✅ Size requirement met (< 10 MB)")
        else:
            print(f"   ⚠️  Size exceeds 10 MB target")
        
        return tflite_model
        
    except Exception as e:
        print(f"   ❌ Conversion failed: {e}")
        # Fallback without quantization
        print("   🔄 Retrying without quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = []
        
        tflite_model = converter.convert()
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = len(tflite_model) / 1024 / 1024
        print(f"   ✅ Fallback conversion successful: {size_mb:.2f} MB")
        
        return tflite_model

def benchmark_inference_speed(tflite_model, iterations=100):
    """Benchmark TensorFlow Lite model inference speed"""
    print(f"⏱️  Benchmarking inference speed ({iterations} iterations)...")
    
    # Load interpreter
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"   Input shape: {input_details[0]['shape']}")
    print(f"   Input type: {input_details[0]['dtype']}")
    print(f"   Output shape: {output_details[0]['shape']}")
    
    # Generate test input
    input_shape = input_details[0]['shape']
    test_input = np.random.random(input_shape).astype(np.float32)
    
    # Warm-up runs
    for _ in range(5):
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
    
    # Benchmark inference
    latencies = []
    for i in range(iterations):
        start_time = time.perf_counter()
        
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        latencies.append(latency_ms)
    
    # Calculate statistics
    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)
    
    print(f"   Average latency: {avg_latency:.2f} ms")
    print(f"   P95 latency: {p95_latency:.2f} ms")
    print(f"   P99 latency: {p99_latency:.2f} ms")
    
    # Check requirement
    if avg_latency < 100.0:
        print(f"   ✅ Latency requirement met (< 100 ms)")
    else:
        print(f"   ⚠️  Latency exceeds 100 ms target")
    
    # Test a sample inference
    sample_output = output[0][0]
    print(f"   Sample inference result: {sample_output:.4f}")
    
    return {
        'avg_latency_ms': avg_latency,
        'p95_latency_ms': p95_latency, 
        'p99_latency_ms': p99_latency,
        'sample_output': sample_output
    }
    def main():
    """Main execution with argument parsing"""
    parser = argparse.ArgumentParser(
        description="Create optimized TensorFlow Lite model for maritime security"
    )
    parser.add_argument('--output', type=str, default='binary_model.tflite',
                       help='Output TFLite model path')
    parser.add_argument('--optimize-size', action='store_true', default=True,
                       help='Optimize for smaller model size')
    parser.add_argument('--quantize', action='store_true', default=True,
                       help='Enable quantization')
    parser.add_argument('--no-train', action='store_true',
                       help='Skip training (faster for testing)')
    parser.add_argument('--benchmark', action='store_true', default=True,
                       help='Run inference speed benchmark')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Number of training samples')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of training epochs')
    
    args = parser.parse_args()
    
    print("🌊 Maritime Security Platform - Model Generation")
    print("=" * 60)
    print(f"Target: Binary acoustic anomaly detection (< 10MB, < 100ms)")
    print("=" * 60)
    
    # Create the model
    print(f"🧪 Creating optimized binary classification model...")
    model = create_optimized_binary_model(optimize_for_size=args.optimize_size)
    
    # Display model summary
    print(f"\n📊 Model Architecture:")
    model.summary()
    
    # Train the model (unless skipped)
    if not args.no_train:
        model = train_with_synthetic_data(model, args.samples, args.epochs)
    else:
        print(f"⏭️  Skipping training (--no-train specified)")
    
    # Convert to TensorFlow Lite
    print(f"\n🔄 Converting to TensorFlow Lite...")
    tflite_model = convert_to_tflite(
        model, 
        args.output, 
        quantize=args.quantize,
        optimize_size=args.optimize_size
    )
    
    # Benchmark performance
    if args.benchmark:
        print(f"\n📏 Performance Benchmarking:")
        benchmark_results = benchmark_inference_speed(tflite_model)
        
        # Save benchmark results
        import json
        benchmark_file = args.output.replace('.tflite', '_benchmark.json')
        with open(benchmark_file, 'w') as f:
            json.dump(benchmark_results, f, indent=2)
        print(f"   📊 Benchmark results saved: {benchmark_file}")
    
    print(f"\n✅ Model generation complete!")
    print(f"   Model file: {args.output}")
    print(f"   Ready for edge deployment on buoy hardware")
    print(f"   Usage: python edge_node.py --model {args.output} --stream hydrophone1.wav")

if __name__ == "__main__":
    main()