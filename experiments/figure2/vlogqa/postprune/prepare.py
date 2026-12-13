import argparse,json,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--username',required=True);p.add_argument('--method',choices=['both','kcm','mask_tuning'],default='both');p.add_argument('--ratios',type=float,nargs='+',default=[.9,.8,.7,.6,.5,.4,.3,.2]);a=p.parse_args()
if any(not 0<r<1 for r in a.ratios):p.error('Ratios must be between 0 and 1')
here=Path(__file__).resolve().parent;base=here.parent;upload=here/'upload';job=here/'job'
upload.mkdir(exist_ok=True);job.mkdir(exist_ok=True)
(here/'options.json').write_text(json.dumps({'method':a.method,'ratios':a.ratios}))
import os
data_dir = Path(os.environ["VLOGQA_DATA_DIR"])
checkpoint = Path(os.environ["VLOGQA_CHECKPOINT_DIR"])
for name in ['train.json','dev.json','test.json']:
    if not (data_dir/name).is_file(): raise FileNotFoundError(data_dir/name)
if not (checkpoint/'model.safetensors').is_file(): raise FileNotFoundError('Missing baseline checkpoint')
with tarfile.open(upload/'vlogqa_postprune.tar.gz','w:gz',compresslevel=1) as t:
    for name in ['runner.py','kcm.py','mask_tuning.py','options.json','compat']:t.add(here/name,arcname=name,filter=lambda x:None if '__pycache__' in x.name else x)
    for name in ['settings.py','features.py','local_data.py','qa_train.py']:t.add(base/name,arcname=name)
    t.add(checkpoint,arcname='checkpoint')
    for split in ['train','dev','test']:t.add(data_dir/(split+'.json'),arcname='data/'+split+'.json')
ref=a.username+'/vlogqa-postprune-input'
(upload/'dataset-metadata.json').write_text(json.dumps({'id':ref,'title':'vlogqa-postprune-input','licenses':[{'name':'other'}]}))
code="""import os,sys,subprocess,tarfile,runpy
from pathlib import Path
os.environ.update(USE_TF='0',USE_FLAX='0')
subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.3','pyvi','scipy'],check=True)
inputs = Path('/kaggle/input')
roots = [p.parent for p in inputs.rglob('runner.py')
         if (p.parent / 'checkpoint/model.safetensors').is_file()
         and (p.parent / 'options.json').is_file()]
archives = list(inputs.rglob('vlogqa_postprune.tar.gz'))
if len(roots) == 1:
    root = roots[0]
elif len(archives) == 1:
    root = Path('/kaggle/working/app')
    root.mkdir(exist_ok=True)
    with tarfile.open(archives[0]) as archive:
        archive.extractall(root, filter='data')
else:
    mounted = [str(p.relative_to(inputs)) for p in list(inputs.glob('*'))]
    raise RuntimeError(f'VlogQA input unavailable. Mounted inputs: {mounted}; archives: {archives}; extracted roots: {roots}')
sys.path.insert(0,str(root));runpy.run_path(str(root/'runner.py'),run_name='__main__')
"""
(job/'run.py').write_text(code)
(job/'kernel-metadata.json').write_text(json.dumps({'id':a.username+'/vlogqa-phobert-postprune','title':'vlogqa-phobert-postprune','code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':[ref]},indent=2))
print('Prepared',job)
