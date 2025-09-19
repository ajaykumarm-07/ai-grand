"""
Main Entry Point for Real-time Underwater Acoustic Anomaly Detection System

This script provides the main entry point for launching the complete system
with the streamlined architecture.

Usage:
    python src/main.py                          # Launch GUI application
    python src/main.py --mode cli               # Run in CLI mode
    python src/main.py --config config.yaml    # Use custom configuration
"""

import argparse
import asyncio
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

# Import our modules
from gui_app import main as gui_main
from inference import create_inference_controller
from utils import ConfigManager
from monitor import setup_monitoring_system


def setup_logging(log_level: str = 'INFO'):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/main.log')
        ]
    )
    
    # Create logs directory
    Path('logs').mkdir(exist_ok=True)


async def run_cli_mode(config_path: str):
    """Run system in CLI mode (headless)"""
    try:
        # Load configuration
        if Path(config_path).exists():
            config = ConfigManager.load_config(config_path)
            logging.info(f"Loaded configuration from {config_path}")
        else:
            config = ConfigManager.create_default_config()
            ConfigManager.save_config(config, config_path)
            logging.info(f"Created default configuration at {config_path}")
        
        # Setup monitoring
        monitoring_system = setup_monitoring_system(config)
        
        # Create inference controller
        controller = create_inference_controller(config)
        
        # Setup components
        pipeline_config = config.get('data_pipeline', {})
        use_simulation = pipeline_config.get('use_simulation', True)
        controller.setup_data_pipeline(pipeline_config, use_simulation)
        
        model_config = config.get('model', {})
        controller.setup_model(model_config)
        
        # Add alert callback
        def alert_callback(result):
            logging.warning(f"🚨 ALERT: {result.class_name} detected from {result.sensor_id} "
                          f"with {result.confidence:.2%} confidence")
        
        controller.add_alert_callback(alert_callback)
        
        # Start system
        logging.info("Starting underwater acoustic detection system...")
        await controller.start()
        
        logging.info("System running. Press Ctrl+C to stop.")
        
        # Keep running until interrupted
        try:
            while True:
                await asyncio.sleep(1)
                
                # Print periodic status
                status = controller.get_system_status()
                if status.get('inference_engine', {}).get('performance_stats'):
                    perf = status['inference_engine']['performance_stats']
                    if perf.get('total_inferences', 0) > 0:
                        logging.info(f"Status: {perf.get('total_inferences', 0)} inferences, "
                                   f"avg latency {perf.get('avg_inference_time_ms', 0):.1f}ms, "
                                   f"compliance {perf.get('latency_compliance_rate', 0):.1%}")
                
                await asyncio.sleep(30)  # Status update every 30 seconds
                
        except KeyboardInterrupt:
            logging.info("Stopping system...")
            await controller.stop()
            logging.info("System stopped successfully")
            
    except Exception as e:
        logging.error(f"Error in CLI mode: {e}")
        raise


def run_gui_mode():
    """Run system in GUI mode with Streamlit"""
    try:
        logging.info("Starting GUI application...")
        gui_main()
    except Exception as e:
        logging.error(f"Error in GUI mode: {e}")
        raise


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Real-time Underwater Acoustic Anomaly Detection System"
    )
    
    parser.add_argument(
        '--mode',
        choices=['gui', 'cli'],
        default='gui',
        help='Operation mode (default: gui)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Configuration file path (default: config.yaml)'
    )
    
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level (default: INFO)'
    )
    
    parser.add_argument(
        '--create-config',
        action='store_true',
        help='Create default configuration file and exit'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Create default configuration if requested
    if args.create_config:
        config = ConfigManager.create_default_config()
        ConfigManager.save_config(config, args.config)
        print(f"Default configuration created at {args.config}")
        return
    
    # Run in specified mode
    if args.mode == 'gui':
        run_gui_mode()
    elif args.mode == 'cli':
        asyncio.run(run_cli_mode(args.config))


if __name__ == "__main__":
    main()