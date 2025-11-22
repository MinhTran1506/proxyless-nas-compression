"""
Train the discovered architecture from scratch
This creates Model_NAS baseline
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
from pathlib import Path

# Explicitly add project root to path for module imports
project_root = '/content/drive/MyDrive/Cloud-Computing-and-Edge-Computing/proxyless-nas-project'
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.mobile_blocks import MBConvBlock, IdentityBlock
from utils.logger import setup_logger


class DiscoveredModel(nn.Module):
    """
    Build the final discovered model from architecture JSON
    """
    def __init__(self, architecture, num_classes=10):
        super().__init__()
        
        self.num_classes = num_classes
        
        # First conv layer
        self.first_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        
        # Build stages from architecture
        self.stages = nn.ModuleList()
        
        # Stage configurations
        stage_configs = [
            (16, 1, 1),   # (out_channels, num_blocks, stride)
            (24, 2, 2),
            (40, 3, 2),
            (80, 4, 2),
            (112, 1, 1),
        ]
        
        in_channels = 32
        
        for stage_idx, (out_channels, num_blocks, stride) in enumerate(stage_configs):
            stage = []
            
            for block_idx in range(num_blocks):
                s = stride if block_idx == 0 else 1
                
                # Get block configuration from architecture
                if stage_idx < len(architecture['stages']):
                    stage_arch = architecture['stages'][stage_idx]
                    if block_idx < len(stage_arch):
                        block_info = stage_arch[block_idx]
                        
                        # Build block based on architecture
                        if 'MBConv' in block_info['op_type']:
                            kernel = block_info.get('kernel_size', 3)
                            expansion = block_info.get('expansion', 6)
                            block = MBConvBlock(
                                in_channels, out_channels, 
                                kernel_size=kernel,
                                stride=s,
                                expansion=expansion
                            )
                        else:
                            # Identity block
                            block = IdentityBlock(in_channels, out_channels, s)
                    else:
                        # Default to MBConv6 with kernel 3
                        block = MBConvBlock(in_channels, out_channels, 3, s, 6)
                else:
                    # Default to MBConv6 with kernel 3
                    block = MBConvBlock(in_channels, out_channels, 3, s, 6)
                
                stage.append(block)
                in_channels = out_channels
            
            self.stages.append(nn.Sequential(*stage))
        
        # Last conv layer
        self.last_conv = nn.Sequential(
            nn.Conv2d(in_channels, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
            nn.ReLU6(inplace=True)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
        )
        
        self._initialize_weights()
    
    def forward(self, x):
        x = self.first_conv(x)
        
        for stage in self.stages:
            x = stage(x)
        
        x = self.last_conv(x)
        x = self.classifier(x)
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class ModelTrainer:
    """Train the discovered model from scratch"""
    
    def __init__(self, architecture_path, config_path='config/nas_config.yaml', resume_from=None):
        # Load configuration
        absolute_config_path = os.path.join(project_root, config_path)
        with open(absolute_config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        absolute_architecture_path = os.path.join(project_root, architecture_path)
        # Load architecture
        with open(absolute_architecture_path, 'r') as f:
            self.architecture = json.load(f)
        
        # Setup logger
        self.logger = setup_logger('Model_Training', self.config['logging']['log_dir'])
        self.logger.info("Initializing Model Trainer")
        
        # Set device
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.backends.cudnn.benchmark = True  # Optimize kernels for your GPU
            self.logger.info("Using GPU for training")
        else:
            self.device = torch.device('cpu')
            torch.set_num_threads(self.config['hardware']['num_threads'])
            self.logger.info("Using CPU for training")

        torch.set_num_threads(self.config['hardware']['num_threads'])
        
        # Set seed
        torch.manual_seed(self.config['hardware']['seed'])
        
        # Initialize data loaders
        self.train_loader, self.val_loader = self.get_data_loaders()
        
        # Initialize model
        self.model = DiscoveredModel(
            self.architecture,
            num_classes=self.config['dataset']['num_classes']
        ).to(self.device)
        
        # Setup optimizer and scheduler
        self.setup_training()
        
        # Training state
        self.best_acc = 0
        self.start_epoch = 1
        self.training_history = []
        
        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)
        
        self.logger.info(f"Model initialized with {sum(p.numel() for p in self.model.parameters())} parameters")
    
    def get_data_loaders(self):
        """Create data loaders"""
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
        
        train_loader = DataLoader(
            trainset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['training']['num_workers']
        )
        
        val_loader = DataLoader(
            testset,
            batch_size=self.config['validation']['batch_size'],
            shuffle=False,
            num_workers=self.config['training']['num_workers']
        )
        
        return train_loader, val_loader
    
    def setup_training(self):
        """Setup optimizer, scheduler, and loss"""
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config['training']['optimizer']['lr'],
            momentum=self.config['training']['optimizer']['momentum'],
            weight_decay=self.config['training']['optimizer']['weight_decay'],
            nesterov=self.config['training']['optimizer']['nesterov']
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config['training']['epochs'],
            eta_min=self.config['training']['scheduler']['eta_min']
        )
        
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=self.config['training']['label_smoothing']
        )
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Train Epoch {epoch}')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if batch_idx % self.config['logging']['print_frequency'] == 0:
                pbar.set_postfix({
                    'loss': total_loss / (batch_idx + 1),
                    'acc': 100. * correct / total,
                    'lr': self.optimizer.param_groups[0]['lr']
                })
        
        return total_loss / len(self.train_loader), 100. * correct / total
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.val_loader, desc='Validation'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return total_loss / len(self.val_loader), 100. * correct / total
    
    def train(self):
        """Full training loop"""
        self.logger.info(f"Starting training for {self.config['training']['epochs']} epochs")
        
        training_history = []
        
        for epoch in range(self.start_epoch, self.config['training']['epochs'] + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Log results
            self.logger.info(
                f'Epoch {epoch}/{self.config["training"]["epochs"]}: '
                f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%'
            )
            
            # Save history
            training_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc
            })
            
            # Save best model
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.save_model('Model_NAS_best.pth', epoch, val_acc)
                self.logger.info(f'New best model saved with accuracy: {val_acc:.2f}%')
            
            # Periodic save
            if epoch % self.config['checkpoint']['save_frequency'] == 0:
                self.save_model(f'Model_NAS_epoch_{epoch}.pth', epoch, val_acc)
        
        # Save final model
        self.save_model('Model_NAS_final.pth', epoch, val_acc)
        
        # Save training history
        history_path = 'results/models/training_history.json'
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, 'w') as f:
            json.dump(training_history, f, indent=4)
        
        self.logger.info(f'Training completed! Best accuracy: {self.best_acc:.2f}%')
        
        return self.best_acc
    
    def save_model(self, filename, epoch, val_acc):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_acc': val_acc,
            'best_acc': self.best_acc,
            'architecture': self.architecture,
            'config': self.config
        }
        
        save_path = os.path.join('checkpoints/nas', filename)
        absolute_save_path = os.path.join(project_root, save_path)
        os.makedirs(os.path.dirname(absolute_save_path), exist_ok=True)
        torch.save(checkpoint, absolute_save_path)


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train discovered NAS architecture')
    parser.add_argument('--arch', type=str, 
                       default='results/architectures/discovered_architecture.json',
                       help='Path to architecture JSON file')
    parser.add_argument('--config', type=str, default='config/nas_config.yaml',
                       help='Path to config file')
    
    simulated_cli_args = ['--arch', 'results/architectures/discovered_architecture.json', '--config', 'config/nas_config.yaml']
    args = parser.parse_args(simulated_cli_args)
    
    print("=" * 60)
    print("Training Discovered Architecture (Model_NAS)")
    print("=" * 60)
    
    # Initialize trainer
    trainer = ModelTrainer(args.arch, args.config)
    
    # Train
    best_acc = trainer.train()
    
    print("\n" + "=" * 60)
    print(f"Training completed! Best validation accuracy: {best_acc:.2f}%")
    print("Model saved to checkpoints.conf/nas/Model_NAS_best.pth")
    print("=" * 60)


if __name__ == '__main__':
    main()