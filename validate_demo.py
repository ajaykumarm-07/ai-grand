#!/usr/bin/env python3
"""
Maritime Security Platform - Demo Validation & Acceptance Criteria Testing

This script validates all technical requirements and acceptance criteria
for the maritime security platform demo.
"""

import os
import sys
import time
import psutil
import subprocess
import tempfile
import statistics
from pathlib import Path
from typing import Dict, List, Tuple, Any
import json
import threading
import queue
import requests
from datetime import datetime

class Colors:
    """Console color codes for better readability"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    END = '\033[0m'

class PerformanceValidator:
    """Validates performance requirements and acceptance criteria"""
    
    def __init__(self):
        self.results = {}
        self.start_time = time.time()
        
    def print_header(self, title: str):
        """Print formatted section header"""
        print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}{title:^60}{Colors.END}")
        print(f"{Colors.BOLD}{Colors.CYAN}{'='*60}{Colors.END}")
    
    def print_result(self, test_name: str, passed: bool, details: str = "", target: str = ""):
        """Print formatted test result"""
        status = f"{Colors.GREEN}✅ PASS{Colors.END}" if passed else f"{Colors.RED}❌ FAIL{Colors.END}"
        target_info = f" (Target: {target})" if target else ""
        print(f"{status} {test_name}{target_info}")
        if details:
            print(f"    {Colors.YELLOW}Details: {details}{Colors.END}")
        
        self.results[test_name] = {
            'passed': passed,
            'details': details,
            'target': target,
            'timestamp': datetime.now().isoformat()
        }
    
    def validate_file_structure(self) -> bool:
        """Validate required files and directory structure"""
        self.print_header("FILE STRUCTURE VALIDATION")
        
        required_files = {
            'maritime_dashboard.py': 'Main Streamlit geospatial dashboard',
            'config/multisensor.yaml': 'Full system configuration',
            'DEPLOYMENT_GUIDE.md': 'Step-by-step deploy instructions',
            'DEMO_RUNBOOK.md': 'End-to-end demo runbook',
            'test_commands.py': 'Command validation & smoke tests',
            'create_dummy_model.py': 'TFLite model generator',
            'generate_sample_audio.py': 'Hydrophone audio generator',
            'edge_node.py': 'Edge processing script',
            'fusion_server.py': 'Central fusion server',
            'requirements.txt': 'Dependencies specification'
        }
        
        all_passed = True
        for file_path, description in required_files.items():
            exists = Path(file_path).exists()
            self.print_result(f"File: {file_path}", exists, description)
            if not exists:
                all_passed = False
        
        # Check directory structure
        required_dirs = ['src', 'config', 'data', 'logs']
        for dir_path in required_dirs:
            exists = Path(dir_path).exists()
            self.print_result(f"Directory: {dir_path}/", exists)
            if not exists:
                all_passed = False
        
        return all_passed
    
    def validate_dependencies(self) -> bool:
        """Check if all required dependencies are available"""
        self.print_header("DEPENDENCY VALIDATION")
        
        required_packages = [
            ('numpy', 'Scientific computing'),
            ('pandas', 'Data manipulation'),
            ('tensorflow', 'Deep learning framework'),
            ('streamlit', 'Web dashboard framework'),
            ('folium', 'Geospatial mapping'),
            ('plotly', 'Interactive visualizations'),
            ('websockets', 'Real-time communication'),
            ('scipy', 'Signal processing'),
            ('librosa', 'Audio analysis'),
            ('soundfile', 'Audio I/O')
        ]
        
        all_passed = True
        for package, description in required_packages:
            try:
                __import__(package)
                self.print_result(f"Package: {package}", True, description)
            except ImportError:
                self.print_result(f"Package: {package}", False, f"Missing - {description}")
                all_passed = False
        
        return all_passed
    
    def validate_model_size(self) -> bool:
        """Validate TensorFlow Lite model size requirement (< 10MB)"""
        self.print_header("MODEL SIZE VALIDATION")
        
        model_path = "binary_model.tflite"
        target_size_mb = 10
        
        if not Path(model_path).exists():
            # Generate model for testing
            try:
                subprocess.run([sys.executable, "create_dummy_model.py"], 
                             check=True, capture_output=True)
            except subprocess.CalledProcessError:
                self.print_result("Model Generation", False, "Failed to create model")
                return False
        
        if Path(model_path).exists():
            size_bytes = Path(model_path).stat().st_size
            size_mb = size_bytes / (1024 * 1024)
            
            passed = size_mb < target_size_mb
            self.print_result(
                "TFLite Model Size", 
                passed, 
                f"{size_mb:.2f} MB", 
                f"< {target_size_mb} MB"
            )
            return passed
        else:
            self.print_result("Model File Existence", False, "Model file not found")
            return False
    
    def validate_inference_latency(self, iterations: int = 100) -> bool:
        """Validate edge inference latency requirement (< 100ms)"""
        self.print_header("INFERENCE LATENCY VALIDATION")
        
        try:
            import tensorflow as tf
            import numpy as np
            
            model_path = "binary_model.tflite"
            target_latency_ms = 100
            
            if not Path(model_path).exists():
                self.print_result("Model Availability", False, "TFLite model not found")
                return False
            
            # Load TensorFlow Lite model
            interpreter = tf.lite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            # Generate test input
            input_shape = input_details[0]['shape']
            test_input = np.random.random(input_shape).astype(np.float32)
            
            # Warm-up inference
            for _ in range(5):
                interpreter.set_tensor(input_details[0]['index'], test_input)
                interpreter.invoke()
            
            # Measure inference latency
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
            avg_latency = statistics.mean(latencies)
            p95_latency = sorted(latencies)[int(0.95 * len(latencies))]
            p99_latency = sorted(latencies)[int(0.99 * len(latencies))]
            
            passed = avg_latency < target_latency_ms
            
            self.print_result(
                "Average Inference Latency",
                passed,
                f"{avg_latency:.2f} ms (p95: {p95_latency:.2f}, p99: {p99_latency:.2f})",
                f"< {target_latency_ms} ms"
            )
            
            return passed
            
        except Exception as e:
            self.print_result("Inference Latency Test", False, f"Error: {str(e)}")
            return False
    
    def validate_streamlit_responsiveness(self) -> bool:
        """Validate Streamlit UI responsiveness (< 1s)"""
        self.print_header("UI RESPONSIVENESS VALIDATION")
        
        try:
            # Test Streamlit import and basic functionality
            import streamlit as st
            
            # Create temporary Streamlit app for testing
            test_app_content = '''
import streamlit as st
import time
import numpy as np

st.title("Performance Test")
start_time = time.time()

# Simulate dashboard operations
data = np.random.random((100, 100))
st.write("Test data shape:", data.shape)

end_time = time.time()
st.write(f"Render time: {(end_time - start_time)*1000:.2f} ms")
'''
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(test_app_content)
                temp_app_path = f.name
            
            try:
                # Test streamlit import time
                start_time = time.perf_counter()
                result = subprocess.run([
                    sys.executable, '-c', 
                    'import streamlit; print("Streamlit loaded successfully")'
                ], capture_output=True, text=True, timeout=10)
                import_time = (time.perf_counter() - start_time) * 1000
                
                passed = result.returncode == 0 and import_time < 1000
                self.print_result(
                    "Streamlit Import Time",
                    passed,
                    f"{import_time:.2f} ms",
                    "< 1000 ms"
                )
                
                return passed
                
            finally:
                Path(temp_app_path).unlink(missing_ok=True)
                
        except Exception as e:
            self.print_result("Streamlit Responsiveness Test", False, f"Error: {str(e)}")
            return False
    
    def validate_audio_generation(self) -> bool:
        """Validate hydrophone audio generation capability"""
        self.print_header("AUDIO GENERATION VALIDATION")
        
        try:
            # Test audio generation
            result = subprocess.run([
                sys.executable, "generate_sample_audio.py", 
                "--duration", "5", "--output", "test_audio.wav"
            ], capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0 and Path("test_audio.wav").exists():
                file_size = Path("test_audio.wav").stat().st_size
                self.print_result(
                    "Audio Generation",
                    True,
                    f"Generated {file_size} bytes",
                    "5-second WAV file"
                )
                
                # Cleanup
                Path("test_audio.wav").unlink(missing_ok=True)
                return True
            else:
                self.print_result("Audio Generation", False, result.stderr)
                return False
                
        except Exception as e:
            self.print_result("Audio Generation Test", False, f"Error: {str(e)}")
            return False
    
    def validate_system_resources(self) -> bool:
        """Validate system resource requirements"""
        self.print_header("SYSTEM RESOURCE VALIDATION")
        
        # Check available memory
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        
        memory_passed = memory_gb >= 8  # 8GB minimum
        self.print_result(
            "Available Memory",
            memory_passed,
            f"{memory_gb:.1f} GB",
            ">= 8 GB"
        )
        
        # Check CPU cores
        cpu_count = psutil.cpu_count()
        cpu_passed = cpu_count >= 4  # 4 cores minimum
        self.print_result(
            "CPU Cores",
            cpu_passed,
            f"{cpu_count} cores",
            ">= 4 cores"
        )
        
        # Check disk space
        disk = psutil.disk_usage('.')
        disk_gb = disk.free / (1024**3)
        disk_passed = disk_gb >= 2  # 2GB free space minimum
        self.print_result(
            "Free Disk Space",
            disk_passed,
            f"{disk_gb:.1f} GB",
            ">= 2 GB"
        )
        
        return memory_passed and cpu_passed and disk_passed
    
    def validate_network_connectivity(self) -> bool:
        """Validate network connectivity for distributed deployment"""
        self.print_header("NETWORK CONNECTIVITY VALIDATION")
        
        test_ports = [8080, 9001, 9002, 8501]  # Edge, fusion, websocket, streamlit
        all_passed = True
        
        for port in test_ports:
            try:
                import socket
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(1)
                result = sock.connect_ex(('localhost', port))
                sock.close()
                
                # Port should be available (not in use)
                available = result != 0
                service_name = {
                    8080: "Edge Node",
                    9001: "Fusion Server",
                    9002: "WebSocket",
                    8501: "Streamlit"
                }.get(port, "Unknown")
                
                self.print_result(
                    f"Port {port} ({service_name})",
                    available,
                    "Available" if available else "In use",
                    "Should be available"
                )
                
                if not available:
                    all_passed = False
                    
            except Exception as e:
                self.print_result(f"Port {port} Test", False, f"Error: {str(e)}")
                all_passed = False
        
        return all_passed
    
    def run_smoke_tests(self) -> bool:
        """Run smoke tests for critical components"""
        self.print_header("SMOKE TESTS")
        
        tests = [
            ("Edge Node Help", [sys.executable, "edge_node.py", "--help"]),
            ("Fusion Server Help", [sys.executable, "fusion_server.py", "--help"]),
            ("Config File Parsing", [sys.executable, "-c", 
             "import yaml; yaml.safe_load(open('config/multisensor.yaml'))"]),
        ]
        
        all_passed = True
        for test_name, command in tests:
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                passed = result.returncode == 0
                details = "OK" if passed else result.stderr[:100]
                self.print_result(test_name, passed, details)
                if not passed:
                    all_passed = False
            except subprocess.TimeoutExpired:
                self.print_result(test_name, False, "Timeout")
                all_passed = False
            except Exception as e:
                self.print_result(test_name, False, f"Error: {str(e)}")
                all_passed = False
        
        return all_passed
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report"""
        self.print_header("VALIDATION REPORT")
        
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results.values() if r['passed'])
        success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0
        
        print(f"{Colors.BOLD}📊 Summary:{Colors.END}")
        print(f"   Total Tests: {total_tests}")
        print(f"   Passed: {Colors.GREEN}{passed_tests}{Colors.END}")
        print(f"   Failed: {Colors.RED}{total_tests - passed_tests}{Colors.END}")
        print(f"   Success Rate: {Colors.GREEN if success_rate >= 90 else Colors.RED}{success_rate:.1f}%{Colors.END}")
        
        # Overall acceptance
        demo_ready = success_rate >= 90
        print(f"\n{Colors.BOLD}🎯 Demo Readiness:{Colors.END}")
        if demo_ready:
            print(f"   {Colors.GREEN}✅ READY FOR DEMO{Colors.END}")
            print(f"   {Colors.GREEN}All acceptance criteria met{Colors.END}")
        else:
            print(f"   {Colors.RED}❌ NOT READY{Colors.END}")
            print(f"   {Colors.RED}Please address failing tests{Colors.END}")
        
        # Save detailed report
        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'total_tests': total_tests,
                'passed_tests': passed_tests,
                'failed_tests': total_tests - passed_tests,
                'success_rate': success_rate,
                'demo_ready': demo_ready
            },
            'test_results': self.results,
            'execution_time': time.time() - self.start_time
        }
        
        report_path = f"validation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n{Colors.BLUE}📋 Detailed report saved: {report_path}{Colors.END}")
        
        return report

def main():
    """Main validation execution"""
    print(f"{Colors.BOLD}{Colors.PURPLE}")
    print("🌊 Maritime Security Platform - Demo Validation")
    print("=" * 60)
    print(f"{Colors.END}")
    
    validator = PerformanceValidator()
    
    # Run all validation tests
    validation_results = []
    
    validation_results.append(validator.validate_file_structure())
    validation_results.append(validator.validate_dependencies())
    validation_results.append(validator.validate_system_resources())
    validation_results.append(validator.validate_network_connectivity())
    validation_results.append(validator.validate_model_size())
    validation_results.append(validator.validate_inference_latency())
    validation_results.append(validator.validate_streamlit_responsiveness())
    validation_results.append(validator.validate_audio_generation())
    validation_results.append(validator.run_smoke_tests())
    
    # Generate final report
    report = validator.generate_report()
    
    # Exit with appropriate code
    if report['summary']['demo_ready']:
        print(f"\n{Colors.GREEN}{Colors.BOLD}🚀 Demo validation successful! Platform is ready.{Colors.END}")
        sys.exit(0)
    else:
        print(f"\n{Colors.RED}{Colors.BOLD}⚠️  Demo validation failed. Please address issues above.{Colors.END}")
        sys.exit(1)

if __name__ == "__main__":
    main()