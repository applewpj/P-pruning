import ast, json, string, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import settings
from features import SpanWindows
from local_data import read_split
import kcm, mask_tuning
from utils.arch import MaskNeurons


def run_left(checkpoint, data_dir, out):
    torch.manual_seed(2024)
    tok=AutoTokenizer.from_pretrained(checkpoint,use_fast=False)
    train=SpanWindows(read_split(data_dir,'train'),True,tok,settings)
    generator=torch.Generator().manual_seed(2024)
    indices=torch.randperm(len(train),generator=generator)[:128].tolist()
    cal=torch.utils.data.DataLoader(torch.utils.data.Subset(train,indices),batch_size=2)
    unlabelled=[{k:v.cuda() for k,v in b.items() if k not in ('start_positions','end_positions')} for b in cal]
    tree=ast.parse((Path(__file__).resolve().parent.parent/'vlogqa-phobert/qa_train.py').read_text(encoding='utf-8'))
    names={'norm','compare','decode','score_predictions'}
    ns={'Counter':Counter,'string':string,'settings':settings,'np':np}
    exec(compile(ast.Module(body=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'metrics','exec'),ns)
    features={s:SpanWindows(read_split(data_dir,s),False,tok,settings) for s in ['dev','test']}
    results=[]
    for method in ('kcm', 'mask_tuning'):
        model=AutoModelForQuestionAnswering.from_pretrained(checkpoint,attn_implementation='eager').cuda().eval()
        torch.cuda.synchronize()
        started = time.perf_counter()
        if method=='kcm':
            stats=kcm.collect_statistics(model,unlabelled,scale_tokens=512,seed=2024)
            scores,diagnostics=kcm.build_rankings(model,stats)
        else:
            hg,ng=mask_tuning.collect_gradients(model,cal)
        torch.cuda.synchronize()
        calibration_seconds = time.perf_counter() - started
        del model
        for ratio in (.6, .2):
            model = AutoModelForQuestionAnswering.from_pretrained(
                checkpoint, attn_implementation='eager'
            ).cuda().eval()
            torch.cuda.synchronize()
            started = time.perf_counter()
            print(f'START {method} FLOPs={ratio}',flush=True)
            context=None;heads=None
            label = method
            if method == 'kcm':
                attention, cost, filters = kcm.flops_budget(model, settings.MAX_LENGTH)
                total = attention + cost * filters
                layers = model.config.num_hidden_layers
                head_count = model.config.num_attention_heads
                budget = ratio * total
                retained_attention = attention
                if budget < attention + cost * layers:
                    label = 'kcm_head_extension'
                    keep = max(1, int(ratio * head_count))
                    generator = torch.Generator().manual_seed(2024)
                    heads = torch.zeros(layers, head_count)
                    for layer in range(layers):
                        heads[layer, torch.randperm(head_count, generator=generator)[:keep]] = 1
                    retained_attention = attention * keep / head_count
                    print(f'START {label} FLOPs={ratio}: keeping {keep} random heads per layer', flush=True)
                proxy_ratio = (budget + attention - retained_attention) / total
                recipe = kcm.make_recipe(model, scores, stats, proxy_ratio, settings.MAX_LENGTH)
                actual = (retained_attention + cost * sum(int(mask.sum()) for mask in recipe['masks'])) / total
                recipe.update(target_ratio=ratio, actual_ratio=actual, head_mask=heads, method=label)
                kcm.apply_recipe(model, recipe)
                torch.save(recipe, out / f'{label}_{ratio}_recipe.pt')
                if heads is not None:
                    heads = heads.cuda()
            else:
                heads,neurons,audit=mask_tuning.build_masks(model,hg,ng,cal,ratio,settings.MAX_LENGTH)
                torch.save({'heads':heads.cpu(),'neurons':neurons.cpu(),'audit':audit},out/f'mask_tuning_{ratio}_masks.pt')
                heads=heads.cuda();context=MaskNeurons(model,neurons.cuda());context.__enter__()
            result={'method':label,'target':ratio,'actual':actual if method=='kcm' else audit['actual_relative_flops']}
            torch.cuda.synchronize()
            result['pruning_seconds'] = calibration_seconds + time.perf_counter() - started
            try:
                for split,feat in features.items():
                    starts=[];ends=[]
                    with torch.inference_mode():
                        for batch in torch.utils.data.DataLoader(feat,batch_size=8):
                            batch={k:v.cuda() for k,v in batch.items()}
                            output=model(**batch,**({'head_mask':heads} if heads is not None else {}))
                            starts.extend(output.start_logits.cpu().numpy());ends.extend(output.end_logits.cpu().numpy())
                    rows=read_split(data_dir,split)
                    predictions=ns['decode'](rows,feat,starts,ends)
                    result[split]=ns['score_predictions'](rows,predictions)
                    (out/f'{label}_{ratio}_{split}_predictions.json').write_text(json.dumps(predictions,ensure_ascii=False),encoding='utf-8')
            finally:
                if context:context.__exit__(None,None,None)
            results.append(result)
            print(f'DONE {label} FLOPs={ratio}: {json.dumps(result)}',flush=True)
            del model;torch.cuda.empty_cache()
