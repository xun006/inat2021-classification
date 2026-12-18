"""All writes are restricted to TLFD; external classifiers/data are read-only."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from .common import config,write_json,output_path
from .features import VARIANTS,REGISTRY


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    doctor=sub.add_parser('doctor',help='Read-only prerequisite check; no training')
    doctor.add_argument('--config',type=Path,default=Path(__file__).parent/'config_c.json')
    audit=sub.add_parser('audit');audit.add_argument('--config',type=Path,required=True);audit.add_argument('--out',type=Path,required=True)
    proto=sub.add_parser('prototypes')
    export=sub.add_parser('export')
    for cmd in (proto,export):
        cmd.add_argument('--config',type=Path,required=True)
        cmd.add_argument('--audit',type=Path,required=True)
        cmd.add_argument('--out',type=Path,required=True)
        cmd.add_argument('--device',default='cuda');cmd.add_argument('--batch-size',type=int,default=32)
        cmd.add_argument('--workers',type=int,default=8)
    export.add_argument('--split',choices=['detector_train','detector_calibration','official_val'],required=True)
    export.add_argument('--prototypes',type=Path)
    export.add_argument('--groups',nargs='+',choices=list(REGISTRY),default=list(REGISTRY))
    export.add_argument('--allow-official-val',action='store_true');export.add_argument('--model',type=Path)
    fit=sub.add_parser('fit')
    fit.add_argument('--train-cache',type=Path,required=True);fit.add_argument('--calibration-cache',type=Path,required=True)
    fit.add_argument('--out',type=Path,required=True);fit.add_argument('--config',type=Path,required=True)
    fit.add_argument('--variant',choices=list(VARIANTS),default='full')
    fit.add_argument('--detector',choices=['logistic','mlp'],default='logistic');fit.add_argument('--seed',type=int,default=0)
    evaluate=sub.add_parser('evaluate')
    evaluate.add_argument('--cache',type=Path,required=True);evaluate.add_argument('--model',type=Path,required=True)
    evaluate.add_argument('--out',type=Path,required=True);evaluate.add_argument('--allow-official-val',action='store_true')
    smoke=sub.add_parser('smoke');smoke.add_argument('--out',type=Path,required=True)
    return p


def doctor(cfg):
    from .teacher import teacher_group
    modules={m:importlib.util.find_spec(m) is not None for m in ['numpy','sklearn','torch','torchvision','timm','PIL']}
    files={k:{'path':cfg[k],'exists':Path(cfg[k]).is_file()} for k in ['checkpoint','classifier_config','class_map','pretrained']}
    splits={s:(Path(cfg['data_root'])/s).is_dir() for s in ['classifier_train','classifier_val','detector_train','detector_calibration','official_val']}
    cuda=None
    if modules['torch']:
        import torch
        cuda={'available':torch.cuda.is_available(),'version':torch.__version__}
    result={'group':teacher_group(cfg),'dependencies':modules,'files':files,'splits':splits,'torch':cuda,
            'all_writes_under':str(output_path(cfg['output_root']))}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if all(modules.values()) and all(f['exists'] for f in files.values()) and all(splits.values()) else 2


def main(argv=None):
    args=parser().parse_args(argv)
    # Keep download/compiler/temp/cache output within this package, including subprocesses.
    base=Path(__file__).resolve().parent
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    for key in ('TORCH_HOME','HF_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR','XDG_CACHE_HOME'):
        os.environ[key]=str(base/'.runtime_cache'/key.lower())
    sys.dont_write_bytecode=True
    if hasattr(args,'out'): output_path(args.out)
    if args.command=='doctor': return doctor(config(args.config))
    from . import workflow
    if args.command=='audit':
        from .data import audit
        audit(config(args.config),args.out)
    elif args.command=='prototypes':
        workflow.build_prototypes(config(args.config),args.audit,args.out,args.device,args.batch_size,args.workers)
    elif args.command=='export':
        workflow.export_features(config(args.config),args.split,args.audit,args.out,args.prototypes,args.groups,
                                 args.device,args.batch_size,args.workers,args.allow_official_val,args.model)
    elif args.command=='fit':
        cfg=config(args.config)
        workflow.fit(args.train_cache,args.calibration_cache,args.out,args.variant,args.detector,
                     cfg.get('detectors',{}).get(args.detector,{}),args.seed,cfg=cfg)
    elif args.command=='evaluate':
        print(json.dumps(workflow.evaluate(args.cache,args.model,args.out,args.allow_official_val),indent=2))
    elif args.command=='smoke':
        from .synthetic import run_smoke
        run_smoke(args.out)
    print(f'Completed {args.command}',flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
