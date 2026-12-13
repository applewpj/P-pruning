"""Build a private Kaggle script locally."""
import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--username", required=True)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--baseline-only", action="store_true")
mode.add_argument("--pruning-only", action="store_true")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
here = Path(__file__).resolve().parent
qa = here.parents[1] / "figure2" / "vlogqa"
repo = here.parents[1] / "shared" / "P-pruning-main"
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
    for file in ("run.py", "dataset.py", "left.py", "kcm.py", "mask_tuning.py"):
        bundle.write(here / file, f"project/{here.name}/{file}")
    for file in ("settings.py", "features.py", "local_data.py", "qa_train.py", "history.py", "model_support.py"):
        bundle.write(qa / file, f"project/vlogqa-phobert/{file}")
    for path in (here / "compat").rglob("*.py"):
        bundle.write(path, f"project/{here.name}/{path.relative_to(here).as_posix()}")
    for folder in ("mask", "utils"):
        for path in (repo / "src" / folder).glob("*.py"):
            bundle.write(path, f"P-pruning-main/{path.relative_to(repo).as_posix()}")
packages = (qa / "requirements.txt").read_text().splitlines()
slug = "vibidlqa-figure4" + ("-baseline-lr2e5" if args.baseline_only else "-pruning-lr2e5" if args.pruning_only else "") + ("-smoke" if args.smoke else "")
job = here / "jobs" / slug
job.mkdir(parents=True, exist_ok=True)
payload = base64.b64encode(buffer.getvalue()).decode()
cli = ["run.py"] + (["--smoke", "--epochs", "1"] if args.smoke else []) + (["--methods", "baseline"] if args.baseline_only else ["--methods", "cs"] if args.pruning_only else [])
(job / "run.py").write_text(f"""import base64, io, os, runpy, subprocess, sys, zipfile
from pathlib import Path
os.environ.update(USE_TF='0', USE_FLAX='0')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + {packages!r}, check=True)
root = Path('/kaggle/working/source/workspace')
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as bundle:
    bundle.extractall(root)
app = root / 'project' / 'vibidlqa'
sys.path.insert(0, str(app))
sys.argv = {cli!r}
runpy.run_path(str(app / 'run.py'), run_name='__main__')
""", encoding="utf-8")
(job / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{args.username}/{slug}", title=slug, code_file="run.py", language="python",
    kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    dataset_sources=[], kernel_sources=[]), indent=2), encoding="utf-8")
print(job.relative_to(here))
