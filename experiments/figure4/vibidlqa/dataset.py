"""Convert the extractive column of the public ViBidLQA release."""
import csv
import json
import random
import re
import unicodedata

from huggingface_hub import HfApi, hf_hub_download

REPO = "preview/ViBidLQA"


def normalized_span(context, answer):
    def indexed(text):
        chars, offsets = [], []
        for match in re.finditer(r"\s+|\S[\u0300-\u036f]*", text):
            piece = match.group()
            for ch in (" " if piece.isspace() else unicodedata.normalize("NFC", piece)):
                chars.append(ch)
                offsets.append(match.span())
        return "".join(chars), offsets

    normalized, offsets = indexed(context)
    needle, _ = indexed(answer)
    index = normalized.find(needle) if needle else -1
    if index >= 0:
        start = offsets[index][0]
        end = offsets[index + len(needle) - 1][1]
        return start, context[start:end]
    return -1, answer


def prepare_dataset(output, seed):
    revision = HfApi().dataset_info(REPO).sha
    output.mkdir(parents=True, exist_ok=True)
    splits = {}
    audit = {"repo": REPO, "revision": revision, "seed": seed}
    for split in ("train", "test"):
        path = hf_hub_download(REPO, f"ViBiDLQA_{split}.csv", repo_type="dataset", revision=revision)
        paragraphs, rejected = [], []
        with open(path, encoding="utf-8-sig", newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                context, question, answer = (row[key] for key in ("context", "question", "extractive_answer"))
                answer = answer.strip()
                offset = context.find(answer) if answer else -1
                if offset < 0 and answer:
                    offset, answer = normalized_span(context, answer)
                if offset < 0:
                    rejected.append(index)
                    continue
                paragraphs.append({"context": context, "qas": [{"id": f"{split}-{index}",
                    "question": question, "answers": [{"text": answer, "answer_start": offset}]}]})
        if split == "test" and rejected:
            print(f"Test EM/F1 will use {len(paragraphs)} valid-span rows. Excluded {len(rejected)} rows; see dataset_audit.json.", flush=True)
        splits[split] = paragraphs
        audit[f"{split}_rejected_row_indices"] = rejected
    random.Random(seed).shuffle(splits["train"])
    splits["dev"] = splits["train"][:500]
    splits["train"] = splits["train"][500:]
    for split, paragraphs in splits.items():
        (output / f"{split}.json").write_text(json.dumps({"data": [{"paragraphs": paragraphs}]},
            ensure_ascii=False), encoding="utf-8")
        audit[split] = len(paragraphs)
    (output / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("ViBidLQA splits:", {s:len(rows) for s, rows in splits.items()}, flush=True)
