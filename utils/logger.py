"""
Logging utilities for the project
"""

import logging
import os
from datetime import datetime


def setup_logger(name, log_dir='logs', level=logging.INFO):
    """
    Setup logger with file and console handlers
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        level: Logging level
    
    Returns:
        Logger instance
    """
    # Create log directory
    os.makedirs(log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_formatter = logging.Formatter(
        '%(levelname)s: %(message)s'
    )
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(file_formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(console_formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logger.info(f"Logger initialized. Log file: {log_file}")
    
    return logger


class MetricsLogger:
    """
    Logger for tracking training metrics
    """
    
    def __init__(self, log_file):
        self.log_file = log_file
        self.metrics = []
        
        # Create directory
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def log(self, epoch, metrics_dict):
        """
        Log metrics for an epoch
        
        Args:
            epoch: Epoch number
            metrics_dict: Dictionary of metrics to log
        """
        entry = {'epoch': epoch, **metrics_dict}
        self.metrics.append(entry)
        
        # Write to file
        with open(self.log_file, 'a') as f:
            f.write(str(entry) + '\n')
    
    def get_best(self, metric_name, mode='max'):
        """
        Get best value for a metric
        
        Args:
            metric_name: Name of the metric
            mode: 'max' or 'min'
        
        Returns:
            Tuple of (best_value, epoch)
        """
        if not self.metrics:
            return None, None
        
        values = [(m[metric_name], m['epoch']) for m in self.metrics if metric_name in m]
        
        if not values:
            return None, None
        
        if mode == 'max':
            best_value, best_epoch = max(values, key=lambda x: x[0])
        else:
            best_value, best_epoch = min(values, key=lambda x: x[0])
        
        return best_value, best_epoch