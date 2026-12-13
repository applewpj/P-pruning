"""Architecture adapters shared by BERT, multilingual BERT and PhoBERT."""
from src.utils.extract import extract_config, extract_key
from src.utils.submodule import Architecture


def architecture(model):
    if model.config.model_type not in ('bert', 'roberta'):
        raise ValueError('Expected BERT or RoBERTa QA model')
    key = dict(extract_key('bert_classifier'))
    if model.config.model_type == 'roberta':
        key['prefix'] = 'roberta.encoder'
    config = extract_config('bert', model)
    return Architecture(model, key, config), config
