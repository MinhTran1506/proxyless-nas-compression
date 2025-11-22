╔══════════════════════════════════════════════════════════════════════════╗
║               CHECKPOINT RESUMPTION - QUICK REFERENCE                    ║
╚══════════════════════════════════════════════════════════════════════════╝

┌─ BASIC USAGE ────────────────────────────────────────────────────────────┐
│                                                                          │
│  **Auto-Resume (Recommended)**                                           │
│  ─────────────────────────────                                           │
│  python3 phase1_nas/proxylessnas_search.py --auto-resume                 │
│  python3 phase1_nas/train_searched_model.py --auto-resume                │
│  bash scripts/run_phase1.sh --resume                                     │
│                                                                          │
│  **Manual Resume**                                                       │
│  ──────────────────                                                      │
│  python3 phase1_nas/proxylessnas_search.py \                             │
│      --resume checkpoints/nas/supernet_epoch_30.pth                      │
│                                                                          │
│  python3 phase1_nas/train_searched_model.py \                            │
│      --resume checkpoints/nas/Model_NAS_latest.pth                       │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘

┌─ CHECKPOINT LOCATIONS ─────────────────────────────────────────────────┐
│                                                                        │
│  **Architecture Search Checkpoints**                                   │
│  ────────────────────────────────────                                  │
│  checkpoints/nas/latest_checkpoint.pth    ← Auto-resume uses this      │
│  checkpoints/nas/best_supernet.pth        ← Best accuracy              │
│  checkpoints/nas/supernet_epoch_10.pth    ← Periodic saves             │
│                                                                        │
│  **Model Training Checkpoints**                                        │
│  ───────────────────────────────                                       │
│  checkpoints/nas/Model_NAS_latest.pth     ← Auto-resume uses this      │
│  checkpoints/nas/Model_NAS_best.pth       ← Best accuracy              │
│  checkpoints/nas/Model_NAS_epoch_50.pth   ← Periodic saves             │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌─ COMMON SCENARIOS ─────────────────────────────────────────────────────┐
│                                                                        │
│  **Training Interrupted**                                              │
│  ─────────────────────                                                 │
│  # Just run with --auto-resume                                         │
│  python3 phase1_nas/proxylessnas_search.py --auto-resume               │
│  → Automatically resumes from last epoch                               │
│                                                                        │
│  **Want More Epochs**                                                  │
│  ──────────────────                                                    │
│  # 1. Edit config/nas_config.yaml: epochs: 100 → 150                   │
│  # 2. Resume training                                                  │
│  python3 phase1_nas/train_searched_model.py --auto-resume              │
│  → Continues from epoch 101 to 150                                     │
│                                                                        │
│  **Check Progress**                                                    │
│  ────────────────                                                      │
│  ls -lh checkpoints/nas/                                               │
│  python3 -c "import torch; \                                           │
│    print(torch.load('checkpoints/nas/latest_checkpoint.pth')['epoch'])"│
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌─ WHAT'S SAVED ─────────────────────────────────────────────────────────┐
│                                                                        │
│  Each checkpoint contains:                                             │
│  ✓ Model/Supernet weights                                              │
│  ✓ Optimizer state (momentum, lr, etc.)                                │
│  ✓ Learning rate scheduler state                                       │
│  ✓ Current epoch number                                                │
│  ✓ Best accuracy achieved                                              │
│  ✓ Complete training history                                           │
│  ✓ Temperature (for NAS)                                               │
│  ✓ Configuration                                                       │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌─ TROUBLESHOOTING ──────────────────────────────────────────────────────┐
│                                                                        │
│  ❌ "Checkpoint not found"                                             │
│  ────────────────────────                                              │
│  → Check: ls checkpoints/nas/latest_checkpoint.pth                     │
│  → Solution: Start without --resume flag (trains from scratch)         │
│                                                                        │
│  ❌ "Failed to load checkpoint"                                        │
│  ─────────────────────────────                                         │
│  → Checkpoint might be corrupted                                       │
│  → Solution: Try older checkpoint or start fresh                       │
│                                                                        │
│  ❌ Training seems to restart from epoch 1                             │
│  ──────────────────────────────────────────                            │
│  → Check logs - should say "Resuming from epoch X"                     │
│  → It IS resuming, just the display might show "Epoch 1/50"            │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌─ BEST PRACTICES ───────────────────────────────────────────────────────┐
│                                                                        │
│  1. ✅ Always use --auto-resume for long training                      │
│  2. 💾 Backup best_supernet.pth before experiments                     │
│  3. 🔄 Clean old periodic checkpoints to save disk space               │
│  4. 📊 Monitor: watch -n 60 'ls -lht checkpoints/nas/ | head'          │
│  5. 🛡️ Use version control for config changes                          │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌─ ADVANCED USAGE ───────────────────────────────────────────────────────┐
│                                                                        │
│  🔬 Load checkpoint in Python                                          │
│  ──────────────────────────────                                        │
│  import torch                                                          │
│  ckpt = torch.load('checkpoints/nas/latest_checkpoint.pth')            │
│  print(f"Epoch: {ckpt['epoch']}")                                      │
│  print(f"Accuracy: {ckpt['val_acc']:.2f}%")                            │
│                                                                        │
│  🧹 Clean old checkpoints                                              │
│  ────────────────────────                                              │
│  cd checkpoints/nas/                                                   │
│  ls -t supernet_epoch_*.pth | tail -n +6 | xargs rm -f                 │
│                                                                        │
│  🔁 Resume in loop (for robustness)                                    │
│  ────────────────────────────────────                                  │
│  while true; do                                                        │
│      python3 phase1_nas/proxylessnas_search.py --auto-resume           │
│      [ $? -eq 0 ] && break                                             │
│      echo "Restarting in 10s..."; sleep 10                             │
│  done                                                                  │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌─ HELP & DOCUMENTATION ─────────────────────────────────────────────────┐
│                                                                        │
│  📖 Full Guide:      CHECKPOINT_RESUMPTION_GUIDE.md                    │
│  📋 Summary:         RESUME_FEATURE_SUMMARY.md                         │
│  🔧 Implementation:  See phase1_nas/*.py files                         │
│                                                                        │
│  💡 Quick Help:                                                        │
│     python3 phase1_nas/proxylessnas_search.py --help                   │
│     python3 phase1_nas/train_searched_model.py --help                  │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

╔══════════════════════════════════════════════════════════════════════════╗
║  💡 TIP: For long training runs, always use --auto-resume!               ║
║       It's safe and will start fresh if no checkpoint exists.            ║
╚══════════════════════════════════════════════════════════════════════════╝