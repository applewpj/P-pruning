"""Sliding QA windows with offsets into the original, unmodified transcript."""
import re
from functools import lru_cache
import torch


def segment(text):
    from pyvi import ViTokenizer
    return ViTokenizer.tokenize(text)


def segmented_offsets(raw, segmented):
    """Map segmented characters to raw text, rejecting changes beyond whitespace/joiners."""
    mapping = []
    raw_index = 0
    for character in segmented:
        if character.isspace():
            mapping.append(None)
            continue
        while raw_index < len(raw) and raw[raw_index].isspace():
            raw_index += 1
        if raw_index < len(raw) and character == raw[raw_index]:
            mapping.append(raw_index)
            raw_index += 1
        elif character == '_':
            mapping.append(None)
        else:
            raise ValueError('Word segmentation changed transcript characters; cannot safely map gold offsets')
    if raw[raw_index:].strip():
        raise ValueError('Word segmentation removed transcript characters')
    return mapping


def encode_context(tokenizer, context, phobert):
    if not phobert:
        encoded = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return encoded['input_ids'], encoded['offset_mapping']
    segmented = segment(context)
    mapping = segmented_offsets(context, segmented)
    ids, offsets = [], []
    for word in re.finditer(r'\S+', segmented):
        cursor = word.start()
        # Native PhoBERT BPE preserves vocab IDs, including @@ continuation markers.
        for piece in tokenizer.bpe(word.group()).split(' '):
            surface = piece[:-2] if piece.endswith('@@') else piece
            if segmented[cursor:cursor+len(surface)] != surface:
                raise ValueError('Native PhoBERT BPE surface did not align')
            positions = [p for p in mapping[cursor:cursor+len(surface)] if p is not None]
            ids.append(tokenizer.convert_tokens_to_ids(piece))
            offsets.append((positions[0], positions[-1]+1) if positions else None)
            cursor += len(surface)
        if cursor != word.end():
            raise ValueError('PhoBERT BPE did not consume the segmented word')
    if ids != tokenizer.encode(segmented, add_special_tokens=False, verbose=False):
        raise ValueError('PhoBERT token IDs differ from its native tokenizer')
    return ids, offsets


class SpanWindows(torch.utils.data.Dataset):
    def __init__(self, rows, training, tokenizer, settings, keep_offsets=False):
        self.items, self.offsets = [], []
        covered = set()
        positive = exact = truncated_questions = 0
        phobert = settings.FAMILY == 'phobert'

        @lru_cache(maxsize=8)
        def cached_context(context):
            return encode_context(tokenizer, context, phobert)
        for row_index, (_, question, context, answers) in enumerate(rows):
            question_text = segment(question) if phobert else question
            question_ids = tokenizer.encode(question_text, add_special_tokens=False)
            truncated_questions += len(question_ids) > settings.MAX_QUESTION_TOKENS
            question_ids = question_ids[:settings.MAX_QUESTION_TOKENS]
            context_ids, context_offsets = cached_context(context)
            capacity = settings.MAX_LENGTH - len(question_ids) - tokenizer.num_special_tokens_to_add(pair=True)
            if not 0 <= settings.STRIDE < capacity:
                raise ValueError('Overlap must be smaller than context capacity')
            # BERT pair: CLS Q SEP C SEP; PhoBERT: BOS Q EOS EOS C EOS.
            context_start = len(question_ids) + (3 if phobert else 2)
            for left in range(0, max(1, len(context_ids)), capacity-settings.STRIDE):
                right = min(left+capacity, len(context_ids))
                encoded = tokenizer.prepare_for_model(
                    question_ids, context_ids[left:right], add_special_tokens=True,
                    padding='max_length', max_length=settings.MAX_LENGTH,
                    return_attention_mask=True,
                    return_token_type_ids='token_type_ids' in tokenizer.model_input_names,
                )
                offsets = [None] * settings.MAX_LENGTH
                offsets[context_start:context_start+right-left] = context_offsets[left:right]
                item = {key: torch.tensor(encoded[key], dtype=torch.long)
                        for key in tokenizer.model_input_names if key in encoded}
                if training:
                    valid = [i for i, offset in enumerate(offsets) if offset is not None and offset[0] < offset[1]]
                    start = end = encoded['input_ids'].index(tokenizer.cls_token_id)
                    for answer in answers:
                        a = answer['answer_start']
                        b = a+len(answer['text'])
                        if (answer['text'] and context[a:b] == answer['text'] and valid
                                and offsets[valid[0]][0] <= a < b <= offsets[valid[-1]][1]):
                            start = next(i for i in valid if offsets[i][1] > a)
                            end = next(i for i in reversed(valid) if offsets[i][0] < b)
                            covered.add(row_index)
                            positive += 1
                            exact += context[offsets[start][0]:offsets[end][1]] == answer['text']
                            break
                    item.update(start_positions=start, end_positions=end)
                if not training or keep_offsets:
                    self.offsets.append((row_index, offsets))
                self.items.append(item)
                if right == len(context_ids):
                    break
        self.label_stats = dict(questions=len(rows), covered_questions=len(covered),
                               gold_windows=positive, cls_windows=len(self.items)-positive,
                               exact_gold_windows=exact, truncated_questions=truncated_questions)
        print('Windows:', len(self.items), 'Label audit:', self.label_stats if training else 'inference', flush=True)
        if training and rows and not covered:
            raise ValueError('No training questions have a covered gold span')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]
