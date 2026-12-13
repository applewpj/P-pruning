import os

# Local VlogQA span extraction. Internet is needed only for public pretrained BERT.
import json, string, time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import re
import torch
import settings
from features import SpanWindows
from huggingface_hub import HfApi
from local_data import read_split as read_local_split, manifest
from history import save_history
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, Trainer, TrainerCallback, TrainingArguments, set_seed



def train(smoke=True, run_id='', *, init_model=None, init_revision=None,
          output_dir=None, transform=None, epochs=4, learning_rate=5e-5, seed=2024):
    SMOKE = smoke
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run_id):
        raise ValueError('Training requires a valid run ID.')
    OUT = Path(output_dir) if output_dir is not None else Path('/results') / ('vlogqa-' + settings.FAMILY) / run_id
    OUT.mkdir(parents=True, exist_ok=False)
    print('Run directory:', OUT, flush=True)
    api = HfApi()
    data_dir = Path(os.environ.get('VLOGQA_DATA_DIR', str(Path(__file__).resolve().parent.parent)))
    data_hashes = manifest(data_dir)
    revision = 'local-json-sha256'

    def read_split(name):
        rows = read_local_split(data_dir, name)
        print(name, len(rows), flush=True)
        return rows

    splits = {s: read_split(s) for s in ('train', 'dev', 'test')}
    print('Dataset revision:', revision, flush=True)
    if not SMOKE and not torch.cuda.is_available():
        raise RuntimeError('Select a GPU and restart the session for full training.')
    set_seed(seed)
    config_path = OUT / 'run_config.json'
    model_source = init_model or settings.MODEL
    model_revision = init_revision or api.model_info(model_source).sha
    tok = AutoTokenizer.from_pretrained(model_source, revision=model_revision, use_fast=settings.FAMILY != 'phobert')

    def Windows(rows, training, keep_offsets=False):
        return SpanWindows(rows, training, tok, settings, keep_offsets=keep_offsets)

    def norm(s):
        return ' '.join(s.lower().translate(str.maketrans('', '', string.punctuation)).split())

    def compare(p, g):
        p, g = norm(p), norm(g)
        pt, gt = p.split(), g.split()
        overlap = sum((Counter(pt) & Counter(gt)).values())
        return float(p == g), 2 * overlap / (len(pt)+len(gt)) if overlap else 0.0

    def decode(rows, features, starts, ends, use_max_context=False, window_ids=None,
               window_bonus=None):
        owners = {}
        if use_max_context:
            for window, (row, offsets) in enumerate(features.offsets):
                context_offsets = [offset for offset in offsets if offset is not None]
                for position, offset in enumerate(context_offsets):
                    score = min(position, len(context_offsets) - 1 - position) + 0.01 * len(context_offsets)
                    key = (row, offset)
                    if key not in owners or score > owners[key][0]:
                        owners[key] = (score, window)

        best = {}
        for window, ((j, offsets), s, e) in enumerate(zip(features.offsets, starts, ends)):
            if window_ids is not None and window not in window_ids:
                continue
            valid = [i for i, pair in enumerate(offsets) if pair is not None]
            start_candidates = sorted(valid, key=lambda i: s[i], reverse=True)[:settings.N_BEST]
            end_candidates = sorted(valid, key=lambda i: e[i], reverse=True)[:settings.N_BEST]
            bonus = 0 if window_bonus is None else window_bonus[window]
            for a in start_candidates:
                if use_max_context and owners[j, offsets[a]][1] != window:
                    continue
                for b in end_candidates:
                    span_score = s[a] + e[b] + bonus
                    if a <= b < a+settings.MAX_ANSWER_TOKENS and (j not in best or span_score > best[j][0]):
                        best[j] = (span_score, rows[j][2][offsets[a][0]:offsets[b][1]])
        return {row[0]: best.get(j, (0,''))[1] for j, row in enumerate(rows)}

    def score_predictions(rows, predictions):
        scores = [[compare(predictions[row[0]], a['text']) for a in row[3]] for row in rows]
        return {name: 100*sum(max((pair[i] for pair in group), default=0) for group in scores)/len(rows)
                for i,name in enumerate(('EM','F1'))}

    train = Windows(splits['train'][:16] if SMOKE else splits['train'], True)
    dev_rows = splits['dev'][:8] if SMOKE else splits['dev']
    dev_features = Windows(dev_rows, True, keep_offsets=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_source, revision=model_revision)
    if transform is not None:
        model = transform(model, train, tok, OUT)
    args = TrainingArguments(output_dir=str(OUT), per_device_train_batch_size=16, gradient_accumulation_steps=1,
        per_device_eval_batch_size=8, num_train_epochs=epochs, max_steps=3 if SMOKE else -1,
        learning_rate=learning_rate, fp16=torch.cuda.is_available(), report_to=[],
        logging_steps=1 if SMOKE else 50, logging_first_step=True,
        save_total_limit=1, seed=seed, data_seed=seed, eval_accumulation_steps=16,
        eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end=True,
        metric_for_best_model='F1', greater_is_better=True)
    run_config = {
        'data_sha256': data_hashes,
        'dataset_revision': revision,
        'model_revision': model_revision,
        'packages': {name: version(name) for name in ('torch', 'transformers', 'accelerate', 'tokenizers')},
        'training_arguments': json.loads(json.dumps(args.to_dict())),
        'max_length': settings.MAX_LENGTH,
        'overlap': settings.STRIDE,
        'max_question_tokens': settings.MAX_QUESTION_TOKENS,
        'max_answer_tokens': settings.MAX_ANSWER_TOKENS,
        'n_best': settings.N_BEST,
        'word_segmentation': 'pyvi' if settings.FAMILY == 'phobert' else None,
        'label_stats': train.label_stats,
        'dev_label_stats': dev_features.label_stats,
    }
    if init_model is not None:
        run_config['init_model'] = str(model_source)
    config_path.write_text(json.dumps(run_config, indent=2), encoding='utf-8')

    class SpanTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix='eval'):
            # Dev has span labels for loss; decode one answer per original QA row.
            features = self.eval_dataset if eval_dataset is None else eval_dataset
            output = self.predict(features, ignore_keys=ignore_keys,
                                  metric_key_prefix=metric_key_prefix)
            starts, ends = output.predictions[:2]
            scores = score_predictions(dev_rows, decode(dev_rows, features, starts, ends))
            metrics = dict(output.metrics)
            metrics.update({f'{metric_key_prefix}_{key}': value for key, value in scores.items()})
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(
                self.args, self.state, self.control, metrics
            )
            return metrics

    class PersistCheckpoint(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            # Keep plots after every dev evaluation, even if the job stops later.
            save_history(OUT, state.log_history, plot=bool(logs and 'eval_F1' in logs))
            if logs:
                fields = {k: v for k, v in logs.items() if k in (
                    'loss', 'grad_norm', 'eval_loss', 'eval_EM', 'eval_F1', 'learning_rate'
                )}
                if fields:
                    print('PROGRESS', OUT.name, 'step', state.global_step, 'epoch', state.epoch,
                          json.dumps(fields), flush=True)

    trainer = SpanTrainer(
        model=model, args=args, train_dataset=train, eval_dataset=dev_features,
        callbacks=[PersistCheckpoint()],
    )
    t0 = time.monotonic()
    training_result = trainer.train()
    print('TRAIN_SUMMARY', OUT.name, json.dumps(training_result.metrics), flush=True)
    trainer.save_model(str(OUT/'model'))
    torch.save({k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}, OUT/'best_state_dict.pt')
    tok.save_pretrained(str(OUT/'model'))
    trainer.state.save_to_json(str(OUT/'trainer_state.json'))
    summary = dict(dataset_revision=revision, data_sha256=data_hashes, model_revision=model_revision,
                   train_windows=len(train), train_seconds=time.monotonic()-t0, smoke=SMOKE,
                   best_checkpoint=trainer.state.best_model_checkpoint,
                   best_dev_f1=trainer.state.best_metric, training=training_result.metrics)
    if init_model is not None:
        summary.update(init_model=str(model_source), train_questions=train.label_stats['questions'],
                       dev_questions=len(dev_rows),
                       test_questions=len(splits['test'][:8] if SMOKE else splits['test']))
    (OUT/'train_history.json').write_text(json.dumps(trainer.state.log_history, indent=2), encoding='utf-8')
    save_history(OUT, trainer.state.log_history, plot=True)
    for split in ('dev','test'):
        rows = splits[split][:8] if SMOKE else splits[split]
        features = Windows(rows, False)
        starts, ends = trainer.predict(features).predictions[:2]
        predictions = decode(rows, features, starts, ends)
        summary[split] = score_predictions(rows, predictions)
        (OUT/f'{split}_predictions.json').write_text(json.dumps(predictions, ensure_ascii=False), encoding='utf-8')
        print(split, summary[split], flush=True)
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Saved:', OUT, flush=True)
    return summary
