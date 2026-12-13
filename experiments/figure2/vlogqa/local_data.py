"""Validate local SQuAD files without contacting Hugging Face."""
import hashlib
import json
from pathlib import Path


def read_split(folder, name):
    path = Path(folder) / f"{name}.json"
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    data = raw["data"] if isinstance(raw, dict) else raw
    rows = []
    for article in data:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                answers = qa["answers"]
                if not answers:
                    raise ValueError(f"{name}: missing answer for {qa['id']}")
                for answer in answers:
                    start, text = answer["answer_start"], answer["text"]
                    if not isinstance(start, int) or start < 0 or not text or context[start:start+len(text)] != text:
                        raise ValueError(f"{name}: invalid gold offset for {qa['id']}")
                rows.append((f"{name}:{len(rows)}:{qa['id']}", qa["question"].strip(), context, answers))
    if not rows:
        raise ValueError(f"Empty split: {name}")
    return rows


def manifest(folder):
    return {name: hashlib.sha256((Path(folder)/f"{name}.json").read_bytes()).hexdigest()
            for name in ("train", "dev", "test")}
