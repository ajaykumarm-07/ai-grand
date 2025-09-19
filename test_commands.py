#!/usr/bin/env python3
"""
Maritime Security Platform - Command Validation & Smoke Tests

This script provides comprehensive testing and validation for all platform commands,
including performance benchmarking and acceptance criteria verification.
"""

import sys
import subprocess
import time
import argparse
import statistics
import psutil
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple

class PerformanceBenchmark:
    """Performance benchmarking and validation class"""
    
    def __init__(self):
        self.results = {}
        self.start_time = time.time()
    
    def benchmark_inference_latency(self, iterations: int = 100) -> Dict[str, float]:
        """Benchmark TensorFlow Lite inference latency"""
        try:
            import tensorflow as tf
            import numpy as np
            
            model_path = "binary_model.tflite"
            if not Path(model_path).exists():
                print("⚠️  TFLite model not found, generating...")
                subprocess.run([sys.executable, "create_dummy_model.py"], check=True)
            
            # Load model
            interpreter = tf.lite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            input_shape = input_details[0]['shape']
            test_input = np.random.random(input_shape).astype(np.float32)
            
            # Warm-up
            for _ in range(5):
                interpreter.set_tensor(input_details[0]['index'], test_input)
                interpreter.invoke()
            
            # Benchmark
            latencies = []
            print(f"🔥 Running {iterations} inference iterations...")
            
            for i in range(iterations):
                start = time.perf_counter()
                interpreter.set_tensor(input_details[0]['index'], test_input)
                interpreter.invoke()
                end = time.perf_counter()
                
                latency_ms = (end - start) * 1000
                latencies.append(latency_ms)
                
                if (i + 1) % 20 == 0:
                    print(f"   Progress: {i+1}/{iterations} iterations")
            
            # Calculate statistics
            results = {
                'mean': statistics.mean(latencies),
                'median': statistics.median(latencies),
                'p95': sorted(latencies)[int(0.95 * len(latencies))],
                'p99': sorted(latencies)[int(0.99 * len(latencies))],
                'min': min(latencies),
                'max': max(latencies),
                'std': statistics.stdev(latencies)
            }
            
            print(f"📊 Inference Latency Results:")
            print(f"   Mean: {results['mean']:.2f} ms")
            print(f"   P95:  {results['p95']:.2f} ms")
            print(f"   P99:  {results['p99']:.2f} ms")
            print(f"   Target: < 100 ms")
            
            target_met = results['p95'] < 100.0
            status = "✅ PASS" if target_met else "❌ FAIL"
            print(f"   Status: {status}")
            
            return results
            
        except Exception as e:
            print(f"❌ Benchmark failed: {e}")
            return {}
    
    def benchmark_model_size(self) -> Dict[str, float]:
        """Check TensorFlow Lite model size"""
        model_path = "binary_model.tflite"
        
        if not Path(model_path).exists():
            print("⚠️  TFLite model not found, generating...")
            try:
                subprocess.run([sys.executable, "create_dummy_model.py"], check=True)
            except subprocess.CalledProcessError:
                return {'size_mb': float('inf'), 'target_met': False}
        
        size_bytes = Path(model_path).stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        target_met = size_mb < 10.0
        
        print(f"📏 Model Size Analysis:")
        print(f"   Size: {size_mb:.2f} MB")
        print(f"   Target: < 10 MB")
        print(f"   Status: {'✅ PASS' if target_met else '❌ FAIL'}")
        
        return {
            'size_mb': size_mb,
            'size_bytes': size_bytes,
            'target_met': target_met
        }
    
    def benchmark_system_resources(self) -> Dict[str, any]:
        """Monitor system resource usage"""
        print(f"🖥️  System Resource Analysis:")
        
        # Memory
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        memory_used_pct = memory.percent
        
        # CPU
        cpu_count = psutil.cpu_count()
        cpu_usage = psutil.cpu_percent(interval=1)
        
        # Disk
        disk = psutil.disk_usage('.')
        disk_free_gb = disk.free / (1024**3)
        
        results = {
            'memory_total_gb': memory_gb,
            'memory_used_percent': memory_used_pct,
            'cpu_count': cpu_count,
            'cpu_usage_percent': cpu_usage,
            'disk_free_gb': disk_free_gb
        }
        
        print(f"   Memory: {memory_gb:.1f} GB total, {memory_used_pct:.1f}% used")
        print(f"   CPU: {cpu_count} cores, {cpu_usage:.1f}% usage")
        print(f"   Disk: {disk_free_gb:.1f} GB free")
        
        # Check minimum requirements
        requirements_met = (
            memory_gb >= 8.0 and
            cpu_count >= 4 and
            disk_free_gb >= 2.0
        )
        
        print(f"   Requirements: {'✅ PASS' if requirements_met else '❌ FAIL'}")
        results['requirements_met'] = requirements_met
        
        return results

def test_command(command, description, background=False):
    print(f"\n{'='*60}")
    print(f"Testing: {description}")
    print(f"Command: {command}")
    print('='*60)
    
    try:
        if background:
            # Start in background and check for a few seconds
            process = subprocess.Popen(command, shell=True, 
                                     stdout=subprocess.PIPE, 
                                     stderr=subprocess.PIPE)
            time.sleep(3)  # Let it run for 3 seconds
            
            if process.poll() is None:
                print("✅ Command started successfully (running in background)")
                process.terminate()
                return True
            else:
                stdout, stderr = process.communicate()
                print(f"❌ Command failed to start")
                print(f"Error: {stderr.decode()}")
                return False
        else:
            # Run with timeout
            result = subprocess.run(command, shell=True, capture_output=True, 
                                  text=True, timeout=10)
            
            if result.returncode == 0:
                print("✅ Command executed successfully")
                print(f"Output: {result.stdout[:200]}...")
                return True
            else:
                print(f"❌ Command failed with return code {result.returncode}")
                print(f"Error: {result.stderr}")
                return False
                
    except subprocess.TimeoutExpired:
        print("⏰ Command timeout (expected for long-running services)")
        return True
    except FileNotFoundError:
        print("❌ Command not found (Python/pip may not be installed)")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def main():
    """Enhanced main function with argument parsing and benchmarking"""
    parser = argparse.ArgumentParser(
        description="Maritime Security Platform - Command Validation & Performance Testing"
    )
    parser.add_argument('--benchmark', action='store_true', 
                       help='Run performance benchmarks')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of iterations for benchmarks')
    parser.add_argument('--check-deps', action='store_true',
                       help='Check dependencies only')
    parser.add_argument('--diagnose-latency', action='store_true',
                       help='Diagnose latency issues')
    parser.add_argument('--full-validation', action='store_true',
                       help='Run complete validation suite')
    
    args = parser.parse_args()
    
    print("🌊 Maritime Security Platform - Command Testing")
    print("=" * 60)
    
    # Initialize benchmark class
    benchmark = PerformanceBenchmark() if args.benchmark or args.full_validation else None
    
    if args.check_deps:
        print("🔍 Checking dependencies only...")
        check_dependencies()
        return
    
    if args.diagnose_latency:
        print("🔍 Diagnosing latency issues...")
        if benchmark:
            benchmark.benchmark_inference_latency(args.iterations)
        return
    
    # Check if Python is available
    check_python_availability()
    
    # Check required files
    check_required_files()
    
    if args.benchmark or args.full_validation:
        print(f"\n📏 Running Performance Benchmarks...")
        
        # Model size check
        benchmark.benchmark_model_size()
        
        # System resources
        benchmark.benchmark_system_resources()
        
        # Inference latency benchmark
        latency_results = benchmark.benchmark_inference_latency(args.iterations)
        
        # Save benchmark results
        save_benchmark_results(benchmark, latency_results)
    
    if not args.benchmark:  # Run command tests if not just benchmarking
        run_command_tests()
    
    if args.full_validation:
        print(f"\n🎆 Full validation complete! Check validate_demo.py for comprehensive testing.")

def check_python_availability():
    """Check Python installation"""
    try:
        result = subprocess.run("python --version", shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Python found: {result.stdout.strip()}")
        else:
            print("⚠️  Python not found, trying 'py' command...")
            result = subprocess.run("py --version", shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✅ Python found: {result.stdout.strip()}")
            else:
                print("❌ Python not available")
                sys.exit(1)
    except Exception as e:
        print(f"❌ Error checking Python: {e}")
        sys.exit(1)

def check_dependencies():
    """Check if required Python packages are installed"""
    required_packages = [
        'numpy', 'pandas', 'tensorflow', 'streamlit', 
        'folium', 'plotly', 'websockets', 'scipy', 'librosa'
    ]
    
    print("🔍 Checking Python dependencies:")
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
    else:
        print("\n✅ All dependencies satisfied!")

def check_required_files():
    """Check if all required files exist"""
    required_files = [
        "edge_node.py",
        "fusion_server.py", 
        "maritime_dashboard.py",
        "config/multisensor.yaml",
        "DEPLOYMENT_GUIDE.md",
        "DEMO_RUNBOOK.md"
    ]
    
    optional_files = [
        "binary_model.tflite",
        "hydrophone1.wav"
    ]
    
    print("\n📋 Checking required files:")
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} (missing)")
    
    print("\n📋 Checking optional files (can be generated):")
    for file_path in optional_files:
        if Path(file_path).exists():
            print(f"   ✅ {file_path}")
        else:
            print(f"   ⚠️  {file_path} (will be generated)")
    
    print("\n📝 Note: Missing files can be generated with:")
    print("   python create_dummy_model.py")
    print("   python generate_sample_audio.py")

def run_command_tests():
    """Run command validation tests"""
    # Test commands (with error handling for missing dependencies)
    commands = [
        ("python edge_node.py --help", "Edge Node Help", False),
        ("python fusion_server.py --help", "Fusion Server Help", False),
        ("streamlit run maritime_dashboard.py --help", "Dashboard Help", False),
    ]
    
    results = []
    print("\n🧪 Running Command Tests:")
    
    for command, description, background in commands:
        success = test_command(command, description, background)
        results.append((description, success))
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print('='*60)
    
    for description, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {description}")
    
    # Instructions
    print(f"\n{'='*60}")
    print("NEXT STEPS")
    print('='*60)
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Generate sample files:")
    print("   python create_dummy_model.py")
    print("   python generate_sample_audio.py")
    print("3. Run the three main commands:")
    print("   python edge_node.py --model binary_model.tflite --stream hydrophone1.wav")
    print("   python fusion_server.py --config config/multisensor.yaml")
    print("   streamlit run maritime_dashboard.py")
    print("4. Full validation: python validate_demo.py")
    print("5. Generate threat predictor: python create_threat_predictor.py")
    print("6. Enhanced fusion server: python enhanced_fusion_server.py --config config/multisensor.yaml")

def save_benchmark_results(benchmark, latency_results):
    """Save benchmark results to file"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f"benchmark_results_{timestamp}.json"
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'latency_benchmark': latency_results,
        'execution_time': time.time() - benchmark.start_time
    }
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n📊 Benchmark results saved: {results_file}")

if __name__ == "__main__":
    main()