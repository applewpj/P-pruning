"""Produce a single uploadable Kaggle script, keeping each GPU job separate."""
import argparse
import base64
import hashlib
import io
import json
import re
import shutil
import settings
from pathlib import Path
import zipfile
from local_data import read_split, manifest

p = argparse.ArgumentParser()
p.add_argument("--username", default="tiennguyenhuu992006")
p.add_argument("--ratios", "--relative-flops", nargs="+", type=float, default=[1.])
p.add_argument("--seed", type=int, default=2024)
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--name", default="vlogqa-phobert-baseline")
p.add_argument("--smoke", action="store_true")
a = p.parse_args()
if a.epochs < 1:
    p.error("Epochs must be positive")
if len(set(a.ratios)) != len(a.ratios):
    p.error("Duplicate FLOPs ratios")
if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", a.name):
    p.error("Name must be a lowercase Kaggle slug, e.g. vlogqa-bert-dual-cp")
if any(r not in [1., .9, .8, .7, .6, .5, .4, .3, .2] for r in a.ratios):
    p.error("Use ratios 1.0 or 0.9 through 0.2")
here = Path(__file__).resolve().parent
data_dir = Path(__import__("os").environ["VLOGQA_DATA_DIR"])
for split in ('train', 'dev', 'test'):
    print(split, len(read_split(data_dir, split)), 'questions')
data_hashes = manifest(data_dir)
data_digest = hashlib.sha256(json.dumps(data_hashes, sort_keys=True).encode()).hexdigest()[:12]
dataset_slug = 'vlogqa-local-' + data_digest
dataset_ref = f'{a.username}/{dataset_slug}'
dataset_folder = here / 'data_upload' / dataset_slug
dataset_folder.mkdir(parents=True, exist_ok=True)
for split in ('train', 'dev', 'test'):
    shutil.copyfile(data_dir / f'{split}.json', dataset_folder / f'{split}.json')
(dataset_folder / 'data_manifest.json').write_text(json.dumps(data_hashes, indent=2), encoding='utf-8')
(dataset_folder / 'dataset-metadata.json').write_text(json.dumps({
    'id': dataset_ref, 'title': dataset_slug,
    'licenses': [{'name': 'other'}],
    'description': 'Private experiment copy of locally supplied VlogQA JSON files. Original source: uitnlp/vlogqa. Original data terms remain applicable; no new license is granted.'
}, indent=2), encoding='utf-8')
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("run.py", "qa_train.py", "reload_model.py", "local_data.py", "history.py", "settings.py", "model_support.py", "features.py"):
        z.write(here / name, here.name + "/" + name)
    for name in ("src/mask/collect.py", "src/mask/cluster.py", "src/utils/submodule.py",
                 "src/utils/extract.py", "src/utils/flops.py"):
        z.write(here.parents[1] / "shared" / "P-pruning-main" / name, "P-pruning-main/" + name)
payload = buffer.getvalue()
packages = [line.strip() for line in (here/'requirements.txt').read_text().splitlines() if line.strip()]
job = here / "jobs" / a.name
job.mkdir(parents=True, exist_ok=True)
cli = ["run.py", "--seed", str(a.seed), "--epochs", str(a.epochs), "--ratios", *map(str, a.ratios)] + (["--smoke"] if a.smoke else [])
code = f'''import os, sys, subprocess
os.environ.update(USE_TF="0", USE_FLAX="0", CUDA_VISIBLE_DEVICES="0")
subprocess.run([sys.executable,"-m","pip","install","-q"]+{packages!r},check=True)
import base64, io, zipfile, runpy
from pathlib import Path
root=Path("/kaggle/working/local_source")
root.mkdir(parents=True,exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(payload).decode()!r}))).extractall(root)
expected_hashes={data_hashes!r}
import hashlib
candidates=[]
for candidate in Path('/kaggle/input').rglob('train.json'):
    folder=candidate.parent
    if all((folder/(name+'.json')).is_file() for name in expected_hashes):
        hashes={{name:hashlib.sha256((folder/(name+'.json')).read_bytes()).hexdigest() for name in expected_hashes}}
        if hashes==expected_hashes:
            candidates.append(folder)
if len(candidates)!=1:
    raise RuntimeError('Expected one attached VlogQA dataset with matching hashes; found '+str(candidates))
os.environ['VLOGQA_DATA_DIR']=str(candidates[0])
print("Source SHA256:", {hashlib.sha256(payload).hexdigest()!r}, flush=True)
sys.path.insert(0,str(root/{here.name!r}))
sys.argv={cli!r}
runpy.run_path(str(root/{(here.name+'/run.py')!r}),run_name="__main__")
'''
(job / "run.py").write_text(code, encoding="utf-8")
meta = dict(id=f"{a.username}/{a.name}", title=a.name, code_file="run.py", language="python",
            kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
            machine_shape="NvidiaTeslaT4", dataset_sources=[dataset_ref], competition_sources=[],
            model_sources=[], kernel_sources=[])
(job / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
(job / "data_manifest.json").write_text(json.dumps(data_hashes, indent=2), encoding="utf-8")
(job / 'upload_config.json').write_text(json.dumps({'dataset_ref':dataset_ref, 'folder':str(dataset_folder.resolve())},indent=2),encoding='utf-8')
print(job.relative_to(here))
