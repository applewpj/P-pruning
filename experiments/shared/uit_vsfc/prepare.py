import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--username", required=True)
parser.add_argument("--experiment", choices=["table2", "figure4"], required=True)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--model-dataset", default="phamthinhzoro/uit-vsfc-phobert-base-v2")
args = parser.parse_args()
here = Path(__file__).resolve().parent
experiments = here.parents[1]
source = experiments / "shared/P-pruning-main/src"
adapters = experiments / "figure2/vlogqa/postprune"
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
    bundle.write(here / "run.py", "run.py")
    bundle.write(adapters / "kcm.py", "kcm.py")
    bundle.writestr("mask_tuning.py", (adapters / "mask_tuning.py").read_text().replace(
        "classification_task=False", "classification_task=True"))
    for root, name in [(source, "src"), (adapters / "compat", "compat")]:
        for file in root.rglob("*.py"):
            bundle.write(file, f"{name}/{file.relative_to(root).as_posix()}")
slug = f"uit-vsfc-{args.experiment}" + ("-smoke" if args.smoke else "")
job = experiments / args.experiment / "uit-vsfc" / "jobs" / slug
job.mkdir(parents=True, exist_ok=True)
payload = base64.b64encode(buffer.getvalue()).decode()
cli = ["run.py", "--experiment", args.experiment, "--model", "vinai/phobert-base-v2", "--kaggle-checkpoint"] + (["--smoke"] if args.smoke else [])
deps = (experiments / "figure2/vlogqa/requirements.txt").read_text().splitlines() + ["scikit-learn"]
(job / "run.py").write_text(f'''import base64, io, os, runpy, subprocess, sys, zipfile
from pathlib import Path
os.environ.update(USE_TF="0", USE_FLAX="0", CUDA_VISIBLE_DEVICES="0")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{deps!r}], check=True)
root = Path("/tmp/uit_vsfc_source")
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as bundle:
    bundle.extractall(root)
sys.path.insert(0, str(root))
sys.argv = {cli!r}
runpy.run_path(str(root / "run.py"), run_name="__main__")
''')
(job / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.username}/{slug}", "title": slug, "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "dataset_sources": [args.model_dataset], "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4"
}, indent=2))
print(job.relative_to(experiments.parent))
