"""
Multi-Stage Compression Pipeline
Combines: Profiling → Pruning → Knowledge Distillation → Quantization
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import json
import yaml
from tqdm import tqdm
from pathlib import Path
import copy


# Explicitly add project root to path for module imports
sys.path.append(str(Path(__file__).parent.parent))

from phase1_nas.train_searched_model import DiscoveredModel
from utils.logger import setup_logger

project_root = os.getcwd()
config_path='config/nas_config.yaml'
absolute_config_path = os.path.join(project_root, config_path)
with open(absolute_config_path, 'r') as f:
    config = yaml.safe_load(f)
logger = setup_logger('Compression_Pipeline', config['logging']['log_dir'])

class LayerImportanceProfiler:
    """
    Step 1: Profile layer importance using Fisher Information
    """
    
    def __init__(self, model, data_loader, device='cpu'):
        self.model = model
        self.data_loader = data_loader
        self.logger = logger
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.backends.cudnn.benchmark = True  # Optimize kernels for your GPU
            self.logger.info("Using GPU for training")
        else:
            self.device = torch.device('cpu')
            torch.set_num_threads(self.config['hardware']['num_threads'])
            self.logger.info("Using CPU for training")
        self.importance_scores = {}
    
    def compute_fisher_information(self, num_samples=1000):
        """
        Compute Fisher Information for each parameter
        """
        print("Computing Fisher Information...")
        self.model.eval()
        
        # Initialize Fisher information dictionary
        fisher_info = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                fisher_info[name] = torch.zeros_like(param.data)
        
        # Accumulate gradients
        samples_processed = 0
        for inputs, targets in tqdm(self.data_loader):
            if samples_processed >= num_samples:
                break
            
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.model.zero_grad()
            outputs = self.model(inputs)
            
            # Use log probability for Fisher information
            log_probs = torch.log_softmax(outputs, dim=1)
            sampled_targets = torch.multinomial(torch.exp(log_probs), 1).squeeze()
            
            loss = nn.functional.nll_loss(log_probs, sampled_targets)
            loss.backward()
            
            # Accumulate squared gradients
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_info[name] += param.grad.data.pow(2)
            
            samples_processed += inputs.size(0)
        
        # Average Fisher information
        for name in fisher_info:
            fisher_info[name] /= samples_processed
        
        return fisher_info
    
    def compute_channel_importance(self, fisher_info):
        """
        Compute importance score for each channel based on Fisher information
        """
        channel_importance = {}
        
        for name, param in self.model.named_parameters():
            if 'weight' in name and len(param.shape) == 4:  # Conv layers
                # Sum Fisher information across spatial dimensions
                importance = fisher_info[name].sum(dim=[2, 3])
                
                # Channel-wise importance
                if 'depthwise' in name or 'groups' in name:
                    # Depthwise conv
                    channel_scores = importance.sum(dim=1)
                else:
                    # Regular conv - sum over output channels
                    channel_scores = importance.sum(dim=0)
                
                channel_importance[name] = channel_scores
        
        return channel_importance
    
    def profile(self, num_samples=1000):
        """
        Run full profiling pipeline
        """
        fisher_info = self.compute_fisher_information(num_samples)
        channel_importance = self.compute_channel_importance(fisher_info)
        
        self.importance_scores = channel_importance
        
        return channel_importance


class StructuredPruner:
    """
    Step 2: Structured Channel Pruning
    """
    
    def __init__(self, model, importance_scores):
        self.model = model
        self.importance_scores = importance_scores
    
    def prune_model(self, pruning_ratio=0.3):
        """
        Prune channels based on importance scores
        
        Args:
            pruning_ratio: Fraction of channels to prune (0.0 to 1.0)
        """
        print(f"Pruning model with ratio {pruning_ratio}...")
        
        pruned_model = copy.deepcopy(self.model)
        pruning_masks = {}
        
        for name, importance in self.importance_scores.items():
            # Determine number of channels to keep
            num_channels = len(importance)
            num_keep = int(num_channels * (1 - pruning_ratio))
            
            # Get indices of most important channels
            _, indices = torch.topk(importance, num_keep)
            
            # Create pruning mask
            mask = torch.zeros(num_channels, dtype=torch.bool)
            mask[indices] = True
            
            pruning_masks[name] = mask
            
            print(f"Layer {name}: Keeping {num_keep}/{num_channels} channels")
        
        # Apply masks to model
        self._apply_masks(pruned_model, pruning_masks)
        
        return pruned_model, pruning_masks
    
    def _apply_masks(self, model, masks):
        """
        Apply pruning masks to model
        Note: This is simplified - full implementation would restructure layers
        """
        for name, mask in masks.items():
            # Find corresponding parameter
            for pname, param in model.named_parameters():
                if pname == name:
                    with torch.no_grad():
                        # Zero out pruned channels
                        if len(param.shape) == 4:  # Conv weights
                            param.data[:, ~mask, :, :] = 0
                    break


class KnowledgeDistiller:
    """
    Step 3: Knowledge Distillation
    Use original model as teacher, pruned model as student
    """
    
    def __init__(self, teacher_model, student_model, train_loader, 
                 val_loader, device='cpu'):
        self.teacher = teacher_model
        self.student = student_model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.logger = logger
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.backends.cudnn.benchmark = True  # Optimize kernels for your GPU
            self.logger.info("Using GPU for training")
        else:
            self.device = torch.device('cpu')
            torch.set_num_threads(self.config['hardware']['num_threads'])
            self.logger.info("Using CPU for training")
        
        # Freeze teacher
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
    
    def distillation_loss(self, student_logits, teacher_logits, 
                         targets, temperature=4.0, alpha=0.7):
        """
        Compute knowledge distillation loss
        
        Args:
            student_logits: Logits from student model
            teacher_logits: Logits from teacher model
            targets: Ground truth labels
            temperature: Temperature for softening probabilities
            alpha: Weight for distillation loss vs. hard target loss
        """
        # Soft targets from teacher
        soft_targets = nn.functional.softmax(teacher_logits / temperature, dim=1)
        soft_student = nn.functional.log_softmax(student_logits / temperature, dim=1)
        
        distillation_loss = nn.functional.kl_div(
            soft_student, soft_targets, reduction='batchmean'
        ) * (temperature ** 2)
        
        # Hard targets loss
        hard_loss = nn.functional.cross_entropy(student_logits, targets)
        
        # Combined loss
        loss = alpha * distillation_loss + (1 - alpha) * hard_loss
        
        return loss
    
    def train_epoch(self, optimizer, epoch, temperature=4.0, alpha=0.7):
        """Train student for one epoch with distillation"""
        self.student.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Distillation Epoch {epoch}')
        
        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Teacher predictions
            with torch.no_grad():
                teacher_logits = self.teacher(inputs)
            
            # Student predictions
            optimizer.zero_grad()
            student_logits = self.student(inputs)
            
            # Compute loss
            loss = self.distillation_loss(
                student_logits, teacher_logits, targets,
                temperature, alpha
            )
            
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = student_logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            pbar.set_postfix({
                'loss': total_loss / (total / targets.size(0)),
                'acc': 100. * correct / total
            })
        
        return total_loss / len(self.train_loader), 100. * correct / total
    
    def validate(self):
        """Validate student model"""
        self.student.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.student(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return 100. * correct / total
    
    def distill(self, epochs=50, lr=0.01):
        """
        Run knowledge distillation
        """
        print(f"Starting knowledge distillation for {epochs} epochs...")
        
        optimizer = optim.SGD(
            self.student.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=1e-4
        )
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        
        best_acc = 0
        
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_epoch(optimizer, epoch)
            val_acc = self.validate()
            scheduler.step()
            
            print(f'Epoch {epoch}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_acc:
                best_acc = val_acc
        
        print(f"Distillation completed! Best accuracy: {best_acc:.2f}%")
        
        return best_acc


"""
Fixed ModelQuantizer with per_tensor_affine quantization scheme
"""

class ModelQuantizer:
    """
    Step 4: Quantization to INT8
    """
    
    def __init__(self, model, train_loader, val_loader, device='cpu'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.model.to(device)
    
    def prepare_qat_model(self):
        """
        Prepare model for Quantization-Aware Training
        """
        print("Preparing model for QAT...")
        
        # Ensure model is in training mode (required for QAT)
        self.model.train()
        
        # Use custom qconfig with per_tensor_affine
        self.model.qconfig = torch.quantization.QConfig(
            activation=torch.quantization.FakeQuantize.with_args(
                observer=torch.quantization.MovingAverageMinMaxObserver,
                quant_min=0,
                quant_max=255,
                dtype=torch.quint8,
                qscheme=torch.per_tensor_affine, 
                reduce_range=False
            ),
            weight=torch.quantization.FakeQuantize.with_args(
                observer=torch.quantization.MovingAverageMinMaxObserver,
                quant_min=-128,
                quant_max=127,
                dtype=torch.qint8,
                qscheme=torch.per_tensor_affine,
                reduce_range=False
            )
        )
        
        # Prepare model for QAT
        try:
            torch.quantization.prepare_qat(self.model, inplace=True)
            print("✓ Model prepared for QAT with per_tensor_affine quantization")
        except Exception as e:
            print(f"Warning: QAT preparation issue: {e}")
            print("Falling back to Post-Training Quantization (PTQ)")
            return self.prepare_ptq_model()
        
        return self.model

    def prepare_ptq_model(self):
        """
        Fallback: Prepare model for Post-Training Quantization
        """
        print("Preparing model for PTQ...")
        
        self.model.eval()
        
        self.model.qconfig = torch.quantization.QConfig(
            activation=torch.quantization.MinMaxObserver.with_args(
                dtype=torch.quint8,
                qscheme=torch.per_tensor_affine
            ),
            weight=torch.quantization.MinMaxObserver.with_args(
                dtype=torch.qint8,
                qscheme=torch.per_tensor_affine
            )
        )
        
        torch.quantization.prepare(self.model, inplace=True)
        
        return self.model

    def calibrate(self, num_batches=100):
        """
        Calibrate quantization parameters
        """
        print(f"Calibrating quantization parameters ({num_batches} batches)...")
        self.model.eval()
        
        batch_count = 0
        with torch.no_grad():
            for inputs, _ in tqdm(self.train_loader, desc="Calibration"):
                if batch_count >= num_batches:
                    break
                inputs = inputs.to(self.device)
                self.model(inputs)
                batch_count += 1
        
        print("✓ Calibration complete")
    
    def quantize_aware_training(self, epochs=10, lr=0.0001):
        """
        Fine-tune with quantization-aware training
        """
        print(f"Starting QAT for {epochs} epochs...")
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        best_acc = 0
        
        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0
            correct = 0
            total = 0
            
            for inputs, targets in tqdm(self.train_loader, desc=f'QAT Epoch {epoch}'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
            
            train_acc = 100. * correct / total
            val_acc = self.validate()
            
            print(f'Epoch {epoch}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
            
            if val_acc > best_acc:
                best_acc = val_acc
        
        print(f"✓ QAT completed! Best accuracy: {best_acc:.2f}%")
        return best_acc
    
    def convert_to_quantized(self):
        """
        Convert model to fully quantized INT8 model
        """
        print("Converting to quantized INT8 model...")
        
        self.model.eval()
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(self.model, inplace=False)
        
        print("✓ Conversion to INT8 complete")
        return quantized_model
    
    def validate(self):
        """Validate model"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        return 100. * correct / total


class CompressionPipeline:
    """
    Full multi-stage compression pipeline
    """
    
    def __init__(self, model_path, arch_path, config_path='config/nas_config.yaml'):
        # Load config
        absolute_config_path = os.path.join(project_root, config_path)
        with open(absolute_config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load architecture
        absolute_architecture_path = os.path.join(project_root, arch_path)
        with open(absolute_architecture_path, 'r') as f:
            self.architecture = json.load(f)
        
        # Setup logger
        self.logger = setup_logger('Compression_Pipeline', 
                                   self.config['logging']['log_dir'])
        
        # Set device
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.backends.cudnn.benchmark = True  # Optimize kernels for your GPU
            self.logger.info("Using GPU for training")
        else:
            self.device = torch.device('cpu')
            torch.set_num_threads(self.config['hardware']['num_threads'])
            self.logger.info("Using CPU for training")
        torch.set_num_threads(1)
        
        # Load original model
        absolute_model_path = os.path.join(project_root, model_path)
        self.original_model = self.load_model(absolute_model_path)
        
        # Setup data loaders
        self.train_loader, self.val_loader = self.get_data_loaders()
        
        self.logger.info("Compression pipeline initialized")
    
    def load_model(self, model_path):
        """Load trained model"""
        model = DiscoveredModel(self.architecture, num_classes=10)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        return model
    
    def get_data_loaders(self):
        """Create data loaders"""
        transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        trainset = torchvision.datasets.CIFAR10(
            root=self.config['dataset']['root'],
            train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.CIFAR10(
            root=self.config['dataset']['root'],
            train=False, download=True, transform=transform
        )
        
        train_loader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)
        val_loader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=4)
        
        return train_loader, val_loader
    
    def run(self, pruning_ratio=0.3):
        """
        Run full compression pipeline with skip mechanism for completed steps
        """
        self.logger.info("="*60)
        self.logger.info("Starting Multi-Stage Compression Pipeline")
        self.logger.info("="*60)
        
        results = {}
        
        # Original model baseline
        original_acc = self.evaluate_model(self.original_model, "Original Model")
        results['original'] = {'accuracy': original_acc}
        
        # Step 1: Layer Importance Profiling
        importance_scores_path = os.path.join(project_root, 'results/models/importance_scores.pth')
        if os.path.exists(importance_scores_path):
            self.logger.info("\n[Step 1/4] Layer Importance Profiling - SKIPPING (found existing scores)")
            importance_scores = torch.load(importance_scores_path, map_location='cpu')
        else:
            self.logger.info("\n[Step 1/4] Layer Importance Profiling")
            profiler = LayerImportanceProfiler(self.original_model, self.train_loader, self.device)
            importance_scores = profiler.profile(num_samples=1000)
            torch.save(importance_scores, importance_scores_path)
            self.logger.info(f"Saved importance scores to {importance_scores_path}")
        
        # Step 2: Structured Pruning
        model_pruned_path = os.path.join(project_root, 'checkpoints/pruned/model_pruned.pth')
        if os.path.exists(model_pruned_path):
            self.logger.info("\n[Step 2/4] Structured Channel Pruning - SKIPPING (found pruned model)")
            pruned_model = DiscoveredModel(self.architecture, num_classes=10).to(self.device)
            pruned_model.load_state_dict(torch.load(model_pruned_path, map_location=self.device))
            pruned_acc = self.evaluate_model(pruned_model, "Pruned Model")
            results['pruned'] = {'accuracy': pruned_acc}
        else:
            self.logger.info("\n[Step 2/4] Structured Channel Pruning")
            pruner = StructuredPruner(self.original_model, importance_scores)
            pruned_model, masks = pruner.prune_model(pruning_ratio)
            pruned_acc = self.evaluate_model(pruned_model, "Pruned Model")
            results['pruned'] = {'accuracy': pruned_acc}
            torch.save(pruned_model.state_dict(), model_pruned_path)
            self.logger.info(f"Saved pruned model to {model_pruned_path}")
        
        # Step 3: Knowledge Distillation
        model_distilled_path = os.path.join(project_root, 'checkpoints/distilled/model_distilled.pth')
        if os.path.exists(model_distilled_path):
            self.logger.info("\n[Step 3/4] Knowledge Distillation - SKIPPING (found distilled model)")
            distilled_model = DiscoveredModel(self.architecture, num_classes=10).to(self.device)
            distilled_model.load_state_dict(torch.load(model_distilled_path, map_location=self.device))
            distilled_acc = self.evaluate_model(distilled_model, "Distilled Model")
            results['distilled'] = {'accuracy': distilled_acc}
        else:
            self.logger.info("\n[Step 3/4] Knowledge Distillation")
            distiller = KnowledgeDistiller(
                self.original_model, pruned_model,
                self.train_loader, self.val_loader, self.device
            )
            distilled_acc = distiller.distill(epochs=50)
            results['distilled'] = {'accuracy': distilled_acc}
            torch.save(pruned_model.state_dict(), model_distilled_path)
            self.logger.info(f"Saved distilled model to {model_distilled_path}")
        
        # Step 4: Quantization
        model_quantized_path = os.path.join(project_root, 'checkpoints/quantized/Model_NAS_Final_INT8.pth')
        if os.path.exists(model_quantized_path):
            self.logger.info("\n[Step 4/4] INT8 Quantization - SKIPPING (found quantized model)")
            quantized_model = DiscoveredModel(self.architecture, num_classes=10).to('cpu')
            quantized_model.load_state_dict(torch.load(model_quantized_path, map_location='cpu'))
            final_acc = self.evaluate_model(quantized_model, "Final INT8 Model")
            results['quantized'] = {'accuracy': final_acc}
        else:
            # Step 4: Quantization
            self.logger.info("\n[Step 4/4] INT8 Quantization")

            # Load the DISTILLED model 
            model_distilled_path = 'checkpoints/distilled/model_distilled.pth'
            absolute_model_distilled_path = os.path.join(project_root, model_distilled_path)

            # Load distilled model for quantization
            distilled_model = DiscoveredModel(self.architecture, num_classes=10)
            distilled_model.load_state_dict(torch.load(absolute_model_distilled_path))
            distilled_model = distilled_model.cpu()
            distilled_model.eval()

            print("Applying dynamic INT8 quantization to distilled model...")

            # Apply dynamic quantization
            quantized_model = torch.quantization.quantize_dynamic(
                distilled_model,
                {nn.Linear, nn.Conv2d},
                dtype=torch.qint8
            )

            print("✓ Dynamic quantization complete")

            # Evaluate
            final_acc = self.evaluate_model(quantized_model, "Final INT8 Model")
            results['quantized'] = {'accuracy': final_acc}

            # Save final model
            model_quantized_path = 'checkpoints/quantized/Model_NAS_Final_INT8.pth'
            absolute_model_quantized_path = os.path.join(project_root, model_quantized_path)
            torch.save(quantized_model, absolute_model_quantized_path)
            print(f"✓ Saved quantized model to {absolute_model_quantized_path}")
        # Save results
        compression_results_path = os.path.join(project_root, 'results/models/compression_results.json')
        with open(compression_results_path, 'w') as f:
            json.dump(results, f, indent=4)
        self.logger.info(f"Saved compression results to {compression_results_path}")
        
        self.logger.info("\n" + "="*60)
        self.logger.info("Compression Pipeline Completed!")
        self.logger.info(f"Original Accuracy: {original_acc:.2f}%")
        self.logger.info(f"Final INT8 Accuracy: {final_acc:.2f}%")
        self.logger.info(f"Accuracy Drop: {original_acc - final_acc:.2f}%")
        self.logger.info("="*60)
        
        return results
    
    def evaluate_model(self, model, name="Model"):
        """Evaluate model accuracy"""
        model.eval()
        
        # Detect if model is quantized (check for quantized operations)
        is_quantized = any('quantized' in str(type(m)) for m in model.modules())
        
        # Use CPU for quantized models, otherwise use self.device
        eval_device = torch.device('cpu') if is_quantized else self.device
        model = model.to(eval_device)
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.val_loader, desc=f'Evaluating {name}'):
                inputs, targets = inputs.to(eval_device), targets.to(eval_device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        accuracy = 100. * correct / total
        self.logger.info(f"{name} Accuracy: {accuracy:.2f}%")
        return accuracy


def main():
    """Main function"""
    print("="*60)
    print("Multi-Stage Compression Pipeline")
    print("="*60)
    
    pipeline = CompressionPipeline(
        model_path='checkpoints/nas/Model_NAS_best.pth',
        arch_path='results/architectures/discovered_architecture.json'
    )
    
    results = pipeline.run(pruning_ratio=0.3)
    
    print("\nCompression completed! Check results/models/compression_results.json")


if __name__ == '__main__':
    main()