"""
ProxylessNAS Architecture Search Implementation
Implements gradient-based NAS with hardware awareness
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import yaml
import json
from tqdm import tqdm
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobile_blocks import ProxylessNASNetwork
from utils.logger import setup_logger


class ProxylessNASSearcher:
    """
    ProxylessNAS Architecture Search
    
    Key features:
    1. Gradient-based architecture search
    2. Hardware-aware latency constraint
    3. Gumbel Softmax for differentiable sampling
    """
    
    def __init__(self, config_path='config/nas_config.yaml', resume_from=None):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup logger
        self.logger = setup_logger('ProxylessNAS_Search', self.config['logging']['log_dir'])
        self.logger.info("Initializing ProxylessNAS Searcher")
        
        # Set device
        self.device = torch.device('cpu')
        torch.set_num_threads(self.config['hardware']['num_threads'])
        
        # Set random seed
        self.set_seed(self.config['hardware']['seed'])
        
        # Initialize data loaders
        self.train_loader, self.val_loader = self.get_data_loaders()
        
        # Initialize supernet
        self.supernet = ProxylessNASNetwork(
            num_classes=self.config['dataset']['num_classes'],
            input_size=self.config['dataset']['input_size']
        ).to(self.device)
        
        # Initialize optimizers
        self.setup_optimizers()
        
        # Temperature schedule
        self.temperature = self.config['search']['temperature']['init']
        self.temp_decay = self.config['search']['temperature']['decay']
        self.temp_min = self.config['search']['temperature']['min']
        
        # Latency constraint
        self.lambda_latency = self.config['search']['hardware_constraint']['lambda_latency']
        self.target_latency = self.config['search']['hardware_constraint']['target']
        
        # Training state (for resumption)
        self.start_epoch = 1
        self.best_val_acc = 0
        self.search_history = []
        
        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)
        
        self.logger.info(f"Supernet initialized with {sum(p.numel() for p in self.supernet.parameters())} parameters")
    
    def set_seed(self, seed):
        """Set random seeds for reproducibility"""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def get_data_loaders(self):
        """Create data loaders for CIFAR-10"""
        # Data augmentation
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        # Load datasets
        trainset = torchvision.datasets.CIFAR10(
            root=self.config['dataset']['root'],
            train=True,
            download=self.config['dataset']['download'],
            transform=transform_train
        )
        
        testset = torchvision.datasets.CIFAR10(
            root=self.config['dataset']['root'],
            train=False,
            download=self.config['dataset']['download'],
            transform=transform_test
        )
        
        # Create data loaders
        train_loader = DataLoader(
            trainset,
            batch_size=128,  # Smaller batch for search
            shuffle=True,
            num_workers=self.config['training']['num_workers'],
            pin_memory=False
        )
        
        val_loader = DataLoader(
            testset,
            batch_size=self.config['validation']['batch_size'],
            shuffle=False,
            num_workers=self.config['training']['num_workers'],
            pin_memory=False
        )
        
        return train_loader, val_loader
    
    def setup_optimizers(self):
        """Setup optimizers for weights and architecture parameters"""
        # Weight optimizer
        self.weight_optimizer = optim.SGD(
            self.supernet.parameters(),
            lr=self.config['training']['optimizer']['lr'],
            momentum=self.config['training']['optimizer']['momentum'],
            weight_decay=self.config['training']['optimizer']['weight_decay'],
            nesterov=self.config['training']['optimizer']['nesterov']
        )
        
        # Architecture parameter optimizer
        arch_params = self.supernet.get_arch_params()
        self.arch_optimizer = optim.Adam(
            arch_params,
            lr=self.config['search']['arch_learning_rate'],
            weight_decay=self.config['search']['arch_weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.weight_optimizer,
            T_max=self.config['search']['epochs'],
            eta_min=self.config['training']['scheduler']['eta_min']
        )
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.supernet.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Search Epoch {epoch}')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Update architecture parameters
            if batch_idx % self.config['search']['arch_update_frequency'] == 0:
                self.arch_optimizer.zero_grad()
                
                # Forward pass with current temperature
                outputs = self.supernet(inputs, temperature=self.temperature)
                
                # Classification loss
                criterion = nn.CrossEntropyLoss()
                cls_loss = criterion(outputs, targets)
                
                # Hardware constraint (latency)
                expected_latency = self.supernet.get_expected_latency()
                latency_loss = self.lambda_latency * max(0, expected_latency - self.target_latency)
                
                # Total loss
                arch_loss = cls_loss + latency_loss
                arch_loss.backward()
                self.arch_optimizer.step()
            
            # Update weights
            self.weight_optimizer.zero_grad()
            outputs = self.supernet(inputs, temperature=self.temperature)
            criterion = nn.CrossEntropyLoss()
            loss = criterion(outputs, targets)
            loss.backward()
            self.weight_optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': 100. * correct / total,
                'temp': self.temperature
            })
        
        return total_loss / len(self.train_loader), 100. * correct / total
    
    def validate(self):
        """Validate the supernet"""
        self.supernet.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.val_loader, desc='Validation'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Use low temperature for validation (more deterministic)
                outputs = self.supernet(inputs, temperature=0.5)
                
                criterion = nn.CrossEntropyLoss()
                loss = criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return total_loss / len(self.val_loader), 100. * correct / total
    
    def search(self):
        """Run the architecture search"""
        self.logger.info("Starting architecture search...")
        
        if self.start_epoch > 1:
            self.logger.info(f"Resuming from epoch {self.start_epoch}")
            self.logger.info(f"Best validation accuracy so far: {self.best_val_acc:.2f}%")
        
        for epoch in range(self.start_epoch, self.config['search']['epochs'] + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update temperature
            if epoch > self.config['search']['warmup_epochs']:
                self.temperature = max(
                    self.temp_min,
                    self.temperature * self.temp_decay
                )
            
            # Learning rate step
            self.scheduler.step()
            
            # Log results
            self.logger.info(
                f'Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Temp: {self.temperature:.3f}'
            )
            
            # Save search history
            history_entry = {
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'temperature': self.temperature
            }
            self.search_history.append(history_entry)
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_checkpoint(epoch, val_acc, 'best_supernet.pth', is_best=True)
            
            # Periodic checkpoint (for resumption)
            if epoch % self.config['checkpoint']['save_frequency'] == 0:
                self.save_checkpoint(epoch, val_acc, f'supernet_epoch_{epoch}.pth')
            
            # Always save latest checkpoint (for easy resumption)
            self.save_checkpoint(epoch, val_acc, 'latest_checkpoint.pth')
        
        # Save final search history
        history_path = os.path.join(self.config['checkpoint']['save_dir'], 'search_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.search_history, f, indent=4)
        
        self.logger.info(f"Architecture search completed. Best validation accuracy: {self.best_val_acc:.2f}%")
        
        return self.best_val_acc
    
    def extract_architecture(self):
        """Extract the final architecture from supernet"""
        self.logger.info("Extracting final architecture...")
        
        architecture = {
            'stages': []
        }
        
        for stage_idx, stage in enumerate(self.supernet.stages):
            stage_arch = []
            for block_idx, block in enumerate(stage):
                if hasattr(block, 'arch_params'):
                    # Get selected operation
                    weights = torch.softmax(block.arch_params, dim=0)
                    selected_idx = weights.argmax().item()
                    selected_op = block.ops[selected_idx]
                    
                    # Get operation details
                    op_info = {
                        'block_idx': block_idx,
                        'selected_idx': selected_idx,
                        'weights': weights.tolist(),
                        'op_type': type(selected_op).__name__
                    }
                    
                    if hasattr(selected_op, 'kernel_size'):
                        op_info['kernel_size'] = selected_op.kernel_size
                    if hasattr(selected_op, 'expansion'):
                        op_info['expansion'] = selected_op.expansion
                    
                    stage_arch.append(op_info)
            
            architecture['stages'].append(stage_arch)
        
        # Save architecture
        arch_path = os.path.join('results/architectures', 'discovered_architecture.json')
        os.makedirs(os.path.dirname(arch_path), exist_ok=True)
        with open(arch_path, 'w') as f:
            json.dump(architecture, f, indent=4)
        
        self.logger.info(f"Architecture saved to {arch_path}")
        
        return architecture
    
    def save_checkpoint(self, epoch, val_acc, filename, is_best=False):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'supernet_state_dict': self.supernet.state_dict(),
            'weight_optimizer': self.weight_optimizer.state_dict(),
            'arch_optimizer': self.arch_optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'val_acc': val_acc,
            'best_val_acc': self.best_val_acc,
            'temperature': self.temperature,
            'search_history': self.search_history,
            'config': self.config
        }
        
        save_path = os.path.join(self.config['checkpoint']['save_dir'], filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(checkpoint, save_path)
        
        if is_best:
            self.logger.info(f"✓ New best checkpoint saved to {save_path} (Val Acc: {val_acc:.2f}%)")
        else:
            self.logger.info(f"Checkpoint saved to {save_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load checkpoint to resume training
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        if not os.path.exists(checkpoint_path):
            self.logger.warning(f"Checkpoint not found at {checkpoint_path}")
            return False
        
        self.logger.info(f"Loading checkpoint from {checkpoint_path}")
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # Restore model state
            self.supernet.load_state_dict(checkpoint['supernet_state_dict'])
            
            # Restore optimizers
            self.weight_optimizer.load_state_dict(checkpoint['weight_optimizer'])
            self.arch_optimizer.load_state_dict(checkpoint['arch_optimizer'])
            self.scheduler.load_state_dict(checkpoint['scheduler'])
            
            # Restore training state
            self.start_epoch = checkpoint['epoch'] + 1  # Start from next epoch
            self.best_val_acc = checkpoint.get('best_val_acc', checkpoint['val_acc'])
            self.temperature = checkpoint['temperature']
            self.search_history = checkpoint.get('search_history', [])
            
            self.logger.info(f"✓ Checkpoint loaded successfully!")
            self.logger.info(f"  Resuming from epoch {self.start_epoch}")
            self.logger.info(f"  Best validation accuracy: {self.best_val_acc:.2f}%")
            self.logger.info(f"  Temperature: {self.temperature:.3f}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {str(e)}")
            return False


def main():
    """Main function to run architecture search"""
    import argparse
    
    parser = argparse.ArgumentParser(description='ProxylessNAS Architecture Search')
    parser.add_argument('--config', type=str, default='config/nas_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from (e.g., checkpoints/nas/latest_checkpoint.pth)')
    parser.add_argument('--auto-resume', action='store_true',
                       help='Automatically resume from latest checkpoint if available')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("ProxylessNAS Architecture Search")
    print("=" * 60)
    
    # Determine checkpoint to resume from
    resume_from = None
    
    if args.auto_resume:
        # Try to find latest checkpoint
        latest_checkpoint = 'checkpoints/nas/latest_checkpoint.pth'
        if os.path.exists(latest_checkpoint):
            resume_from = latest_checkpoint
            print(f"Auto-resume enabled: Found checkpoint at {latest_checkpoint}")
        else:
            print("Auto-resume enabled: No checkpoint found, starting from scratch")
    elif args.resume:
        if os.path.exists(args.resume):
            resume_from = args.resume
            print(f"Resuming from checkpoint: {args.resume}")
        else:
            print(f"Warning: Checkpoint not found at {args.resume}")
            print("Starting from scratch")
    
    # Initialize searcher
    searcher = ProxylessNASSearcher(args.config, resume_from=resume_from)
    
    # Run search
    best_acc = searcher.search()
    
    # Extract architecture
    architecture = searcher.extract_architecture()
    
    print("\n" + "=" * 60)
    print(f"Search completed! Best validation accuracy: {best_acc:.2f}%")
    print("Architecture saved to results/architectures/discovered_architecture.json")
    print("=" * 60)
    print("\nTo resume from this checkpoint later, use:")
    print("  python3 phase1_nas/proxylessnas_search.py --resume checkpoints/nas/latest_checkpoint.pth")
    print("Or use auto-resume:")
    print("  python3 phase1_nas/proxylessnas_search.py --auto-resume")
    print("=" * 60)


if __name__ == '__main__':
    main()