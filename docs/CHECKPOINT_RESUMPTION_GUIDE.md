# Checkpoint Resumption Guide

## 🔄 Overview

Both Phase 1 scripts now support **checkpoint resumption**, allowing you to:
- Resume training if interrupted (power loss, manual stop, etc.)
- Continue from the last saved state without losing progress
- Experiment with different hyperparameters by starting from a checkpoint

---

## 📁 Checkpoint Files

### Automatic Checkpoints Saved

#### **Architecture Search** (`proxylessnas_search.py`)
- `checkpoints/nas/latest_checkpoint.pth` - Always contains the most recent state
- `checkpoints/nas/best_supernet.pth` - Best validation accuracy model
- `checkpoints/nas/supernet_epoch_10.pth` - Periodic checkpoints (every 10 epochs)

#### **Model Training** (`train_searched_model.py`)
- `checkpoints/nas/Model_NAS_latest.pth` - Always contains the most recent state
- `checkpoints/nas/Model_NAS_best.pth` - Best validation accuracy model
- `checkpoints/nas/Model_NAS_epoch_10.pth` - Periodic checkpoints (every 10 epochs)

### What's Saved in Checkpoints

Each checkpoint contains:
- ✅ Model/Supernet weights
- ✅ Optimizer state (momentum, learning rates, etc.)
- ✅ Scheduler state (learning rate schedule)
- ✅ Current epoch number
- ✅ Best accuracy achieved so far
- ✅ Training history
- ✅ Temperature (for NAS search)
- ✅ Configuration

---

## 🚀 How to Resume Training

### Method 1: Auto-Resume (Recommended)

The **easiest way** - automatically finds and uses the latest checkpoint:

```bash
# For architecture search
python3 phase1_nas/proxylessnas_search.py --auto-resume

# For model training
python3 phase1_nas/train_searched_model.py --auto-resume
```

**What happens:**
1. Searches for `latest_checkpoint.pth` or `Model_NAS_latest.pth`
2. If found: Loads checkpoint and resumes from next epoch
3. If not found: Starts training from scratch

### Method 2: Manual Resume

Specify exactly which checkpoint to use:

```bash
# Resume architecture search from specific checkpoint
python3 phase1_nas/proxylessnas_search.py \
    --resume checkpoints/nas/supernet_epoch_30.pth

# Resume model training from specific checkpoint
python3 phase1_nas/train_searched_model.py \
    --resume checkpoints/nas/Model_NAS_epoch_50.pth
```

### Method 3: Resume via Scripts

The shell scripts also support auto-resume:

```bash
# Edit scripts/run_phase1.sh and add --auto-resume flag
python3 phase1_nas/proxylessnas_search.py --auto-resume
python3 phase1_nas/train_searched_model.py --auto-resume
```

---

## 📊 Usage Examples

### Example 1: Interrupted Search

```bash
# Start architecture search
python3 phase1_nas/proxylessnas_search.py

# Training runs for 20 epochs, then crashes or you press Ctrl+C

# Resume from where it stopped
python3 phase1_nas/proxylessnas_search.py --auto-resume

# Output:
# Auto-resume enabled: Found checkpoint at checkpoints/nas/latest_checkpoint.pth
# Loading checkpoint from checkpoints/nas/latest_checkpoint.pth
# ✓ Checkpoint loaded successfully!
#   Resuming from epoch 21
#   Best validation accuracy: 85.32%
#   Temperature: 2.345
```

### Example 2: Continue Training with Different Epochs

```bash
# Trained for 100 epochs
python3 phase1_nas/train_searched_model.py

# Want to train for 50 more epochs
# Edit config/nas_config.yaml: epochs: 150

# Resume
python3 phase1_nas/train_searched_model.py --auto-resume

# Will continue from epoch 101 to 150
```

### Example 3: Experiment from Checkpoint

```bash
# Search completed, saved at epoch 50
# Want to try different temperature decay

# 1. Copy checkpoint
cp checkpoints/nas/supernet_epoch_40.pth checkpoints/nas/my_experiment.pth

# 2. Resume from epoch 40 with new settings
python3 phase1_nas/proxylessnas_search.py \
    --resume checkpoints/nas/my_experiment.pth
```

---

## 🛡️ Safety Features

### Automatic Checkpoint Saving

Checkpoints are saved:
1. **Every epoch**: Latest checkpoint (for easy resumption)
2. **Periodic**: Every 10 epochs (configurable)
3. **Best model**: Whenever validation accuracy improves
4. **End of training**: Final checkpoint

### Checkpoint Validation

When loading:
- ✅ Checks if file exists
- ✅ Validates checkpoint format
- ✅ Reports what was loaded
- ✅ Falls back gracefully if checkpoint is corrupted

---

## 🔍 Checking Checkpoint Status

### View Checkpoint Information

```python
import torch

# Load checkpoint
checkpoint = torch.load('checkpoints/nas/latest_checkpoint.pth')

# Print information
print(f"Epoch: {checkpoint['epoch']}")
print(f"Validation Accuracy: {checkpoint['val_acc']:.2f}%")
print(f"Best Accuracy: {checkpoint['best_val_acc']:.2f}%")
print(f"Temperature: {checkpoint.get('temperature', 'N/A')}")
print(f"Training History Length: {len(checkpoint.get('search_history', []))}")
```

### List All Checkpoints

```bash
# See all NAS checkpoints
ls -lh checkpoints/nas/

# Output:
# -rw-r--r-- 1 user 15M latest_checkpoint.pth
# -rw-r--r-- 1 user 15M best_supernet.pth
# -rw-r--r-- 1 user 15M supernet_epoch_10.pth
# -rw-r--r-- 1 user 15M supernet_epoch_20.pth
```

---

## ⚙️ Configuration

### Change Checkpoint Save Frequency

Edit `config/nas_config.yaml`:

```yaml
checkpoint:
  save_dir: ./checkpoints/nas
  save_frequency: 5  # Save every 5 epochs instead of 10
  keep_best: 3
  monitor: val_accuracy
  mode: max
```

### Disable Auto-Save

If you want to save manually:

```python
# In the search() or train() method, comment out:
# self.save_checkpoint(epoch, val_acc, 'latest_checkpoint.pth')
```

---

## 🐛 Troubleshooting

### Problem: "Checkpoint not found"

```bash
# Check if file exists
ls checkpoints/nas/latest_checkpoint.pth

# If missing, start from scratch or use different checkpoint
python3 phase1_nas/proxylessnas_search.py  # No resume flag
```

### Problem: "Failed to load checkpoint"

This usually means:
1. Checkpoint file is corrupted
2. Model architecture changed
3. PyTorch version mismatch

**Solution:**
```bash
# Try a different checkpoint
python3 phase1_nas/proxylessnas_search.py \
    --resume checkpoints/nas/supernet_epoch_10.pth

# Or start fresh
python3 phase1_nas/proxylessnas_search.py
```

### Problem: Training starts from epoch 1 after resume

Check logs - if it says "Resuming from epoch X", it's working correctly. The progress bar might show "Epoch 1/50" but it's actually continuing.

### Problem: Checkpoint files too large

Checkpoints include full training state (~15-20 MB each). To save space:

```bash
# Keep only best and latest
rm checkpoints/nas/supernet_epoch_*.pth

# Or use --keep-best flag (not implemented yet)
```

---

## 📝 Best Practices

### 1. Always Use Auto-Resume for Long Training

```bash
# Add to cron job or loop
while true; do
    python3 phase1_nas/proxylessnas_search.py --auto-resume
    if [ $? -eq 0 ]; then
        break  # Success
    fi
    echo "Training interrupted, restarting in 10 seconds..."
    sleep 10
done
```

### 2. Backup Important Checkpoints

```bash
# Before experimenting
cp checkpoints/nas/best_supernet.pth backups/best_supernet_backup.pth
```

### 3. Monitor Checkpoint Creation

```bash
# Watch checkpoints being created
watch -n 60 'ls -lht checkpoints/nas/ | head -5'
```

### 4. Clean Old Checkpoints

```bash
# Keep only last 5 periodic checkpoints
cd checkpoints/nas/
ls -t supernet_epoch_*.pth | tail -n +6 | xargs rm -f
```

---

## 🔄 Advanced: Resume with Modified Configuration

You can resume training but with different hyperparameters:

```python
# Load checkpoint manually
checkpoint = torch.load('checkpoints/nas/latest_checkpoint.pth')

# Modify configuration
checkpoint['config']['search']['temperature']['decay'] = 0.95  # Different decay

# Save modified checkpoint
torch.save(checkpoint, 'checkpoints/nas/modified_checkpoint.pth')

# Resume with modifications
python3 phase1_nas/proxylessnas_search.py \
    --resume checkpoints/nas/modified_checkpoint.pth
```

---

## 📈 Example Complete Workflow

```bash
# Day 1: Start training
python3 phase1_nas/proxylessnas_search.py
# ... runs for 20 epochs, then you need to stop

# Day 2: Resume training
python3 phase1_nas/proxylessnas_search.py --auto-resume
# ... runs for another 30 epochs, reaches epoch 50, completes

# Extract architecture
# (automatically done at end of search)

# Start model training
python3 phase1_nas/train_searched_model.py
# ... runs for 100 epochs, you stop it

# Day 3: Continue model training
python3 phase1_nas/train_searched_model.py --auto-resume
# ... continues from epoch 101 to 200, completes

# Proceed to Phase 2
bash scripts/run_phase2.sh
```

---

## 🎯 Summary

| Feature | Command |
|---------|---------|
| Auto-resume search | `python3 phase1_nas/proxylessnas_search.py --auto-resume` |
| Auto-resume training | `python3 phase1_nas/train_searched_model.py --auto-resume` |
| Manual resume | Add `--resume checkpoints/nas/your_checkpoint.pth` |
| Check checkpoint | `ls -lh checkpoints/nas/` |
| View checkpoint info | `torch.load('checkpoint.pth')` in Python |

---

**Pro Tip**: Always use `--auto-resume` for long training runs. It's safe and will automatically start fresh if no checkpoint exists! 🚀