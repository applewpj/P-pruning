"""Package a private Kaggle input and an inference-only VlogQA job."""
import argparse
import os
import base64
import io
import json
from pathlib import Path
import re
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--username', required=True)
parser.add_argument('--package', action='store_true', help='Build the checkpoint archive for upload')
args = parser.parse_args()
if not re.fullmatch(r'[A-Za-z0-9_-]+', args.username):
    parser.error('Invalid Kaggle username')
here = Path(__file__).resolve().parent
baseline = Path(os.environ["VLOGQA_CHECKPOINT_DIR"]).parent
upload = here / 'context_eval_upload'
job = here / 'jobs' / 'vlogqa-context-eval'
upload.mkdir(exist_ok=True)
job.mkdir(parents=True, exist_ok=True)
archive_path = upload / 'context_eval.tar.gz'
paths = [(Path(os.environ['VLOGQA_DATA_DIR'])/'dev.json', 'data/dev.json'),
         (baseline/'phobert-vlogqa-checkpoint', 'baseline')]
for ratio in ['0.8', '0.5', '0.2']:
    paths.append((baseline/'phobert-pruned-checkpoints'/f'flops_{ratio}', f'pruned/flops_{ratio}'))
files = ['evaluate_context_groups.py','settings.py','features.py','local_data.py','reload_model.py','model_support.py','qa_train.py']
source_files = ['src/utils/submodule.py','src/utils/extract.py','src/utils/flops.py']
for name in files:
    paths.append((here/name, 'vlogqa-phobert/'+name))
for name in source_files:
    paths.append((here.parents[1]/'shared/P-pruning-main'/name, 'P-pruning-main/'+name))
for path, _ in paths:
    if not path.exists():
        raise FileNotFoundError(path)
if args.package:
    print('Packaging checkpoints and dev data. This may take several minutes.', flush=True)
    with tarfile.open(archive_path, 'w:gz', compresslevel=1) as tar:
        for path, name in paths:
            # Safetensors duplicates the pruned state_dict; keep only reload inputs.
            if name.startswith('pruned/'):
                for child in ['best_state_dict.pt','dense_config.json','masks.pt','run_config.json']:
                    if (path/child).exists():
                        tar.add(path/child, arcname=name+'/'+child)
            else:
                tar.add(path, arcname=name)
    print('Checkpoint archive ready.', flush=True)
ref = f'{args.username}/vlogqa-context-eval-input'
(upload/'dataset-metadata.json').write_text(json.dumps({'id':ref,'title':'VlogQA context evaluation input',
    'licenses':[{'name':'other'}], 'description':'Private VlogQA dev and user checkpoints. Original dataset terms apply.'},indent=2),encoding='utf-8')
code = '''import os, sys, subprocess, tarfile, runpy
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
inputs=Path('/kaggle/input')
archives=list(inputs.rglob('context_eval.tar.gz'))
roots=[p.parent for p in inputs.rglob('vlogqa-phobert')
       if (p/'evaluate_context_groups.py').is_file()]
if len(archives)==1:
    root=Path('/kaggle/working/context_eval')
    root.mkdir(exist_ok=True)
    with tarfile.open(archives[0]) as tar:
        tar.extractall(root,filter='data')
elif not archives and len(roots)==1:
    root=roots[0]
else:
    raise RuntimeError(f'Expected one archive or extracted input. Archives: {archives}; extracted: {roots}; mounts: {list(inputs.iterdir())}')
for required in ['data/dev.json','baseline/model.safetensors','vlogqa-phobert/evaluate_context_groups.py',
                 *[f'pruned/flops_{ratio}/best_state_dict.pt' for ratio in ('0.8','0.5','0.2')]]:
    if not (root/required).is_file():
        raise FileNotFoundError(root/required)
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.3','tokenizers==0.22.1','pyvi==0.1.1','scipy','accelerate==1.11.0'],check=True)
sys.path.insert(0,str(root/'vlogqa-phobert'))
sys.argv=['evaluate_context_groups.py','--runs-root',str(root/'pruned'),'--baseline-dir',str(root/'baseline'),'--data-dir',str(root/'data'),'--device','cuda','--batch-size','8']
runpy.run_path(str(root/'vlogqa-phobert/evaluate_context_groups.py'),run_name='__main__')
'''
(job/'run.py').write_text(code,encoding='utf-8')
(job/'kernel-metadata.json').write_text(json.dumps({'id':f'{args.username}/vlogqa-context-eval','title':'vlogqa-context-eval',
    'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,
    'enable_gpu':True,'enable_internet':True,'dataset_sources':[ref]},indent=2),encoding='utf-8')
print('Kaggle evaluation files prepared.',flush=True)
