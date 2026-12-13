# UIT-VSFC figure4

Run from the repository root in PowerShell.

```powershell
python .\experiments\shared\uit_vsfc\prepare.py --experiment figure4 --username PhamThinhZoro
kaggle kernels push -p .\experiments\figure4\uit-vsfc\jobs\uit-vsfc-figure4 --accelerator NvidiaTeslaT4
```

Loads PhoBERT-base-v2 from the private Kaggle dataset phamthinhzoro/uit-vsfc-phobert-base-v2. Official sentiment splits. PhoBERT-base-v2, seed 2024, LR 2e-5, four epochs,
batch 16 and fixed padding to 128 tokens. Metrics are dev/test Accuracy and
Macro-F1, both on a 0–100 scale. All benchmark results are printed to the log.
Temporary training checkpoints stay under /tmp. Figure 4 uses the same dense
baseline for both post-pruning methods. KCM at 0.2 is the seeded random-head
extension. Pruning time for Ours includes the shared calibration cost per point.
Add --smoke to prepare a one-epoch, 128-sample job with a separate slug.
