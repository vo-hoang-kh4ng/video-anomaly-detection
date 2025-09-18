"""
Configuration Management
Handles loading and managing configuration settings
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
import logging


class Config:
    """Configuration manager for the anomaly detection system"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration
        
        Args:
            config_path: Path to configuration file
        """
        if config_path is None:
            # Default config path
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            logging.warning(f"Config file not found: {self.config_path}. Using defaults.")
            return self._get_default_config()
        except yaml.YAMLError as e:
            logging.error(f"Error parsing config file: {e}. Using defaults.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'model': {
                'yolo_model': 'yolov8n.pt',
                'confidence_threshold': 0.5,
                'device': 'auto'
            },
            'tracking': {
                'high_thresh': 0.6,
                'low_thresh': 0.1,
                'new_track_thresh': 0.7,
                'track_buffer': 30,
                'match_thresh': 0.8
            },
            'scene_analysis': {
                'near_threshold': 100.0,
                'collision_threshold': 50.0,
                'loitering_threshold': 60,
                'sudden_stop_threshold': 5.0
            },
            'anomaly_detection': {
                'trajectory_window': 30,
                'anomaly_threshold': 0.5,
                'temporal_window': 60,
                'weights': {
                    'collision_risk': 0.9,
                    'high_speed': 0.7,
                    'trajectory_anomaly': 0.6,
                    'loitering': 0.4,
                    'gathering': 0.3
                }
            },
            'video': {
                'output_fps': 30,
                'visualization': True,
                'save_annotated': True,
                'max_resolution': [1920, 1080]
            },
            'api': {
                'host': '0.0.0.0',
                'port': 8000,
                'cors_origins': ['*'],
                'max_file_size': 100
            },
            'output': {
                'base_dir': 'output',
                'save_results': True,
                'save_videos': True,
                'save_frames': False
            },
            'logging': {
                'level': 'INFO',
                'file': 'logs/anomaly_detection.log',
                'max_size': '10MB',
                'backup_count': 5
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key: Configuration key (e.g., 'model.yolo_model')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """
        Set configuration value using dot notation
        
        Args:
            key: Configuration key
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        # Navigate to parent dictionary
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None):
        """
        Save configuration to file
        
        Args:
            path: Path to save configuration (optional)
        """
        save_path = Path(path) if path else self.config_path
        
        # Create directory if it doesn't exist
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
    
    def update(self, updates: Dict[str, Any]):
        """
        Update configuration with new values
        
        Args:
            updates: Dictionary of updates
        """
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self.config, updates)
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration"""
        return self.get('model', {})
    
    def get_tracking_config(self) -> Dict[str, Any]:
        """Get tracking configuration"""
        return self.get('tracking', {})
    
    def get_scene_analysis_config(self) -> Dict[str, Any]:
        """Get scene analysis configuration"""
        return self.get('scene_analysis', {})
    
    def get_anomaly_detection_config(self) -> Dict[str, Any]:
        """Get anomaly detection configuration"""
        return self.get('anomaly_detection', {})
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration"""
        return self.get('api', {})
    
    def get_output_config(self) -> Dict[str, Any]:
        """Get output configuration"""
        return self.get('output', {})


# Global configuration instance
_config = None


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Get global configuration instance
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration instance
    """
    global _config
    if _config is None or config_path is not None:
        _config = Config(config_path)
    return _config


def setup_logging(config: Config):
    """
    Setup logging based on configuration
    
    Args:
        config: Configuration instance
    """
    log_config = config.get('logging', {})
    level = getattr(logging, log_config.get('level', 'INFO').upper())
    
    # Create logs directory
    log_file = log_config.get('file', 'logs/anomaly_detection.log')
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


if __name__ == "__main__":
    # Test configuration
    config = Config()
    
    print("Model config:", config.get_model_config())
    print("YOLO model:", config.get('model.yolo_model'))
    
    # Test setting values
    config.set('model.confidence_threshold', 0.7)
    print("Updated confidence:", config.get('model.confidence_threshold'))
    
    # Test saving
    config.save('test_config.yaml')
    print("Configuration saved to test_config.yaml")
