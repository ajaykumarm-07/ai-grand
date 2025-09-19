# TensorFlow Lite Model Export Tool for Edge Deployment
# Command-line interface for model optimization and conversion
# Usage: python export_tflite.py --model checkpoints/binary_model.h5 --output binary_model.tflite

import argparse
import tensorflow as tf
import numpy as np
import time
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TFLiteExporter:
    def __init__(self):
        """Initialize TensorFlow Lite exporter"""
        self.representative_dataset = None
    
    def generate_representative_dataset(self, input_shape, n_samples=100):
        """Generate representative dataset for quantization"""
        print(f"📊 Generating representative dataset ({n_samples} samples)...")
        
        def representative_data_gen():
            for _ in range(n_samples):
                # Generate random mel spectrogram data
                sample = np.random.normal(0, 1, input_shape).astype(np.float32)
                yield [sample]
        
        return representative_data_gen
    
    def convert_model(self, model_path, output_path, quantization_type="dynamic", 
                     optimize_for_size=True, benchmark=True):
        """Convert Keras model to TensorFlow Lite"""
        
        print(f"🔄 Converting model: {model_path}")
        print(f"📱 Output: {output_path}")
        print(f"⚙️  Quantization: {quantization_type}")
        
        try:
            # Load the Keras model
            model = tf.keras.models.load_model(model_path)
            print(f"✅ Model loaded successfully")
            print(f"📐 Input shape: {model.input_shape}")
            print(f"🔢 Parameters: {model.count_params():,}")
            
            # Create TFLite converter
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            
            # Configure optimization based on quantization type
            if quantization_type == "dynamic":
                # Dynamic range quantization (recommended for most cases)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                print("🎯 Using dynamic range quantization")
                
            elif quantization_type == "int8":
                # Full integer quantization
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                
                # Generate representative dataset
                input_shape = model.input_shape[1:]  # Remove batch dimension
                self.representative_dataset = self.generate_representative_dataset(
                    (1,) + input_shape, n_samples=100
                )
                converter.representative_dataset = self.representative_dataset
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
                print("🎯 Using full integer (INT8) quantization")
                
            elif quantization_type == "float16":
                # Float16 quantization
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_types = [tf.float16]
                print("🎯 Using Float16 quantization")
                
            elif quantization_type == "none":
                print("🎯 No quantization (keeping original precision)")
            
            else:
                raise ValueError(f"Unsupported quantization type: {quantization_type}")
            
            # Additional optimizations
            if optimize_for_size:
                # Enable additional size optimizations
                converter.optimizations = converter.optimizations or []
                if tf.lite.Optimize.DEFAULT not in converter.optimizations:
                    converter.optimizations.append(tf.lite.Optimize.DEFAULT)
            
            # Convert the model
            print("⚙️  Converting model...")
            start_time = time.time()
            tflite_model = converter.convert()
            conversion_time = time.time() - start_time
            
            # Save the model
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            # Calculate size metrics
            original_size = Path(model_path).stat().st_size / 1024  # KB
            tflite_size = len(tflite_model) / 1024  # KB
            compression_ratio = original_size / tflite_size
            
            print("\n" + "="*60)
            print("✅ CONVERSION SUCCESSFUL")
            print("="*60)
            print(f"📁 Original Model: {original_size:.1f} KB")
            print(f"📱 TFLite Model: {tflite_size:.1f} KB")
            print(f"📉 Compression: {compression_ratio:.1f}x smaller")
            print(f"⏱️  Conversion Time: {conversion_time:.2f} seconds")
            print(f"💾 Saved to: {output_path}")
            
            # Benchmark performance if requested
            if benchmark:
                self.benchmark_model(model, tflite_model, model.input_shape[1:])
            
            return tflite_model, {
                'original_size_kb': original_size,
                'tflite_size_kb': tflite_size,
                'compression_ratio': compression_ratio,
                'conversion_time': conversion_time
            }
            
        except Exception as e:
            print(f"❌ Conversion failed: {e}")
            raise
    
    def benchmark_model(self, keras_model, tflite_model, input_shape, n_iterations=100):
        """Benchmark original vs TFLite model performance"""
        print("\n🏃 Benchmarking Performance...")
        
        # Prepare test data
        test_input = np.random.normal(0, 1, (1,) + input_shape).astype(np.float32)
        
        # Benchmark Keras model
        print("Testing original Keras model...")
        # Warm up
        for _ in range(10):
            _ = keras_model.predict(test_input, verbose=0)
        
        start_time = time.time()
        for _ in range(n_iterations):
            keras_output = keras_model.predict(test_input, verbose=0)
        keras_time = (time.time() - start_time) / n_iterations
        
        # Benchmark TFLite model
        print("Testing TFLite model...")
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Warm up
        for _ in range(10):
            interpreter.set_tensor(input_details[0]['index'], test_input)
            interpreter.invoke()
        
        start_time = time.time()
        for _ in range(n_iterations):
            interpreter.set_tensor(input_details[0]['index'], test_input)
            interpreter.invoke()
            tflite_output = interpreter.get_tensor(output_details[0]['index'])
        tflite_time = (time.time() - start_time) / n_iterations
        
        # Calculate accuracy difference
        max_diff = np.max(np.abs(keras_output - tflite_output))
        mean_diff = np.mean(np.abs(keras_output - tflite_output))
        
        # Print benchmark results
        print("\n📊 PERFORMANCE BENCHMARK")
        print("-"*40)
        print(f"🖥️  Keras Model:  {keras_time*1000:.1f} ms/inference")
        print(f"📱 TFLite Model: {tflite_time*1000:.1f} ms/inference")
        print(f"⚡ Speedup:      {keras_time/tflite_time:.1f}x faster")
        print(f"📏 Max Diff:     {max_diff:.6f}")
        print(f"📐 Mean Diff:    {mean_diff:.6f}")
        
        # Real-time capability assessment
        audio_duration = 4.0  # Assuming 4-second audio clips
        keras_realtime = keras_time < (audio_duration / 4)  # 4x real-time
        tflite_realtime = tflite_time < (audio_duration / 8)  # 8x real-time for edge
        
        print(f"🎯 Keras Real-time:  {'✅' if keras_realtime else '❌'}")
        print(f"📱 TFLite Real-time: {'✅' if tflite_realtime else '❌'}")
    
    def validate_conversion(self, tflite_model_path, test_samples=10):
        """Validate the converted TFLite model"""
        print(f"\n🔍 Validating TFLite model: {tflite_model_path}")
        
        try:
            # Load TFLite model
            interpreter = tf.lite.Interpreter(model_path=str(tflite_model_path))
            interpreter.allocate_tensors()
            
            # Get input/output details
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            print(f"✅ Model loaded successfully")
            print(f"📐 Input shape: {input_details[0]['shape']}")
            print(f"📊 Output shape: {output_details[0]['shape']}")
            print(f"🔢 Input dtype: {input_details[0]['dtype']}")
            print(f"🔢 Output dtype: {output_details[0]['dtype']}")
            
            # Test with random inputs
            input_shape = input_details[0]['shape'][1:]  # Remove batch dimension
            
            for i in range(test_samples):
                test_input = np.random.normal(0, 1, input_details[0]['shape']).astype(input_details[0]['dtype'])
                
                interpreter.set_tensor(input_details[0]['index'], test_input)
                interpreter.invoke()
                output = interpreter.get_tensor(output_details[0]['index'])
                
                print(f"Test {i+1}: Input {test_input.shape} -> Output {output.shape} ✅")
            
            print("✅ Validation successful!")
            return True
            
        except Exception as e:
            print(f"❌ Validation failed: {e}")
            return False

def main():
    """Main command-line interface"""
    parser = argparse.ArgumentParser(
        description="TensorFlow Lite Model Exporter for Underwater Domain Awareness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic conversion with dynamic quantization
  python export_tflite.py --model checkpoints/binary_model.h5 --output binary_model.tflite
  
  # Full integer quantization for maximum compression
  python export_tflite.py --model checkpoints/binary_model.h5 --output binary_model_int8.tflite --quantization int8
  
  # Float16 quantization for balanced performance
  python export_tflite.py --model checkpoints/model.h5 --output model_fp16.tflite --quantization float16 --benchmark
        """
    )
    
    parser.add_argument(
        '--model', 
        type=str, 
        required=True,
        help='Path to trained Keras model (.h5 file)'
    )
    
    parser.add_argument(
        '--output', 
        type=str, 
        required=True,
        help='Output path for TFLite model (.tflite file)'
    )
    
    parser.add_argument(
        '--quantization', 
        type=str, 
        choices=['dynamic', 'int8', 'float16', 'none'],
        default='dynamic',
        help='Quantization type (default: dynamic)'
    )
    
    parser.add_argument(
        '--optimize_for_size', 
        action='store_true',
        default=True,
        help='Enable additional size optimizations'
    )
    
    parser.add_argument(
        '--benchmark', 
        action='store_true',
        help='Run performance benchmark comparison'
    )
    
    parser.add_argument(
        '--validate', 
        action='store_true',
        help='Validate the converted model'
    )
    
    args = parser.parse_args()
    
    print("📱 TensorFlow Lite Model Exporter")
    print("="*50)
    
    # Check if input model exists
    if not Path(args.model).exists():
        print(f"❌ Model file not found: {args.model}")
        return 1
    
    try:
        # Initialize exporter
        exporter = TFLiteExporter()
        
        # Convert model
        tflite_model, metrics = exporter.convert_model(
            model_path=args.model,
            output_path=args.output,
            quantization_type=args.quantization,
            optimize_for_size=args.optimize_for_size,
            benchmark=args.benchmark
        )
        
        # Validate if requested
        if args.validate:
            exporter.validate_conversion(args.output)
        
        print(f"\n🎉 Export completed successfully!")
        print(f"📱 Ready for edge deployment: {args.output}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())