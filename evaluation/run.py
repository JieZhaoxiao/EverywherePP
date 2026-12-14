"""Evaluate saved PNGs, one model at a time."""
import argparse
import gc
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import time

from EverywherePP.dataset import ROOT, DATA, load_labels
from .registry import FAMILIES, GROUPS, PAPER, local_weights

BATCH = {'blip2_flan_t5_xl':8,'instructblip_vicuna_13b':1,'llava_1_5_7b':8,
         'internvl3_8b':4,'qwen3_5_9b':4,'clip_rn50':64,'clip_vit_b32':64,
         'openclip_h14':32,'siglip':64}


def add_arguments(parser):
    parser.add_argument('--images', type=Path, help='Directory containing the adversarial PNGs')
    parser.add_argument('--labels', type=Path, default=DATA/'labels.csv')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--group', choices=[*PAPER,'all'],default='cnn',help='Paper targets (default: cnn)')
    which.add_argument('--models', nargs='+',choices=list(FAMILIES),help='Explicit model names')
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--device',default='auto', help='auto, cpu, cuda or cuda:0')
    parser.add_argument('--weights',type=Path,help='JSON mapping model IDs to local weights')
    parser.add_argument('--batch',type=int)
    parser.add_argument('--limit',type=int,help='Use the first N rows for a smoke test')
    parser.add_argument('--report',type=Path, help='Save all predictions and metrics in JSON')


def percent(hits, count):
    return (Decimal(100)*hits/count).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP)


def averages(results):
    values=defaultdict(list)
    for result in results:
        if result['model'] != 'resnet50':
            values[result['group']].append(Decimal(str(result['ASR'])))
    return {name:float((sum(group)/len(group)).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP))
            for name,group in values.items()}


def load_predictor(name,device,weights):
    family=FAMILIES[name]
    if family=='CLIP':
        from .clip import ClipClassifier
        return ClipClassifier(name,device,weights).predict
    if family=='MLLM':
        from .mllm import Captioner
        from .caption_match import tokens
        tokens('image')
        return Captioner(name,device,weights).caption
    from .classifiers import classifier
    import numpy as np
    import torch
    model=classifier(name,device,weights)

    def predict(images):
        batch=torch.stack([torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/255 for im in images])
        logits=model(batch.to(device))
        if logits.shape!=(len(images),1000) or not torch.isfinite(logits).all():
            raise ValueError(f'Unexpected classifier output for {name}')
        return logits.argmax(1).cpu().tolist()
    return predict


def score(name, folder, rows, device, batch_size, weights):
    import torch
    from PIL import Image
    from .caption_match import match
    from EverywherePP.dataset import clean_pixels
    family=FAMILIES[name]
    cuda=device.type=='cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    predict=load_predictor(name,device,weights)
    records=[]
    batch=batch_size or BATCH.get(name,32)
    seconds=0.0
    offset=0
    with torch.inference_mode():
        while offset<len(rows):
            group=rows[offset:offset+batch]
            images=[]
            for row in group:
                with Image.open(folder/row['filename']) as im:
                    if im.size!=(224,224) or im.mode!='RGB' or im.format!='PNG':
                        raise ValueError(f"Expected RGB 224x224 PNG: {row['filename']}")
                    images.append(im.copy())
            try:
                clean=predict([Image.fromarray(clean_pixels(r['filename'])) for r in group])
                if cuda:
                    torch.cuda.synchronize(device)
                tick=time.perf_counter()
                adv=predict(images)
                if cuda:
                    torch.cuda.synchronize(device)
                seconds+=time.perf_counter()-tick
            except torch.OutOfMemoryError:
                if batch==1:
                    raise
                batch=max(1,batch//2)
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
                continue
            for row,raw,original in zip(group,adv,clean,strict=True):
                t=row['targeted_label']
                record=dict(row)
                if family=='MLLM':
                    result=match(raw,t)
                    record.update(caption=raw,clean_caption=original,assessment=result,
                                  clean_assessment=match(original,t),success=result['success'])
                else:
                    record.update(adversarial_prediction=raw,clean_prediction=original,success=raw==t)
                records.append(record)
            offset+=len(group)
    hits=sum(r['success'] for r in records)
    out=dict(model=name,group='Defense' if family=='EnsembleAdv' else family,
             metric='Caption_target_presence_ASR_strict' if family=='MLLM' else 'Top1_targeted_ASR',
             weights='local_verified' if name in weights else 'library_pretrained',
             successes=hits,images=len(rows),ASR=float(percent(hits,len(rows))),
             batch=batch,inference_seconds=round(seconds,4),elapsed_seconds=round(time.perf_counter()-start,4),
             peak_allocated_GiB=round(torch.cuda.max_memory_allocated(device)/2**30,3) if cuda else None,
             predictions=records)
    if family=='MLLM':
        from .mllm import CAPTION_PROMPT
        out.update(prompt=CAPTION_PROMPT,manual_review_images=sum(r['assessment']['requires_manual_review'] for r in records),
                   clean_target_presence_ASR=float(percent(sum(r['clean_assessment']['success'] for r in records),len(rows))))
    return out


def run(args):
    if args.list_models:
        for group,names in GROUPS.items():
            print(group,', '.join(names))
        return
    if args.images is None:
        raise ValueError('--images is required for evaluation')
    names=args.models or (sum(PAPER.values(),[]) if args.group=='all' else PAPER[args.group])
    if len(set(names))!=len(names):
        raise ValueError('Specify each target once')
    if args.batch is not None and args.batch<1:
        raise ValueError('Batch size must be positive')
    rows=load_labels(args.labels)
    if args.limit is not None:
        if not 1<=args.limit<=len(rows):
            raise ValueError('The sample limit exceeds the label set or is not positive')
        rows=rows[:args.limit]
    if not args.images.is_dir():
        raise FileNotFoundError(args.images)
    expected={r['filename'] for r in rows}
    actual={p.name for p in args.images.glob('*.png')}
    if expected-actual or (args.limit is None and actual!=expected):
        raise ValueError(f'Image/label mismatch. Missing {len(expected-actual)}, extra {len(actual-expected)}')
    if args.report:
        path=args.report.resolve()
        if path.suffix.lower()!='.json' or path.exists() or path.is_relative_to(args.images.resolve()):
            raise ValueError('Choose a new .json report file outside the input directory')
        args.report.parent.mkdir(parents=True, exist_ok=True)
    weights=local_weights(args.weights)
    import torch
    import torchvision
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use --device cpu for CPU execution.')
        torch.cuda.set_device(device.index or 0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    report=dict(panel=args.images.name,images=len(rows),device=str(device),
                scope='full' if len(rows)==1000 else 'subset',torch=torch.__version__,
                torchvision=torchvision.__version__,requested=names,results=[],complete=False)
    for name in names:
        print(f'Evaluating {name} on {len(rows)} images',flush=True)
        result=score(name,args.images,rows,device,args.batch,weights)
        report['results'].append(result)
        report['averages']=averages(report['results'])
        report['complete']=len(report['results'])==len(names)
        print(f"{name}: {result['successes']}/{len(rows)} ({result['ASR']:.1f}%)",flush=True)
        if args.report:
            tmp=args.report.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
            tmp.replace(args.report)
        gc.collect()
        if device.type=='cuda':
            torch.cuda.empty_cache()
    for key, value in report['averages'].items():
        print(f'AVG.{key}: {value:.1f}%')
    return report


def main():
    parser=argparse.ArgumentParser(prog='python -m evaluation')
    add_arguments(parser)
    run(parser.parse_args())
