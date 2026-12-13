"""Persist Trainer logs and plot loss/QA metrics for each FLOPs budget."""
import csv
import json
from pathlib import Path


def save_history(folder, records, plot=False):
    folder = Path(folder)
    (folder/'train_history.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    fields = ['step', 'epoch', 'loss', 'eval_loss', 'eval_EM', 'eval_F1', 'learning_rate', 'grad_norm']
    with (folder/'learning_curves.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    if not plot:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for key, label in [('loss', 'Train loss (logged interval)'), ('eval_loss', 'Dev loss')]:
        rows = [r for r in records if key in r]
        axes[0].plot([r.get('epoch', 0) for r in rows], [r[key] for r in rows], label=label)
    for key in ['eval_EM', 'eval_F1']:
        rows = [r for r in records if key in r]
        axes[1].plot([r.get('epoch', 0) for r in rows], [r[key] for r in rows], marker='o', label=key)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].set_ylabel('Span cross-entropy loss')
    axes[1].set_ylabel('Dev score (%)')
    fig.suptitle(folder.name)
    fig.tight_layout()
    fig.savefig(folder/'learning_curves.png', dpi=160)
    plt.close(fig)
