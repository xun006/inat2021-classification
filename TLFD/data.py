"""ImageFolder split discovery and cross-split path/inode leakage audit."""
from __future__ import annotations
import hashlib
import sqlite3
from pathlib import Path
from .common import new_directory,write_json,read_json,sha256,output_path

SPLITS=('classifier_train','classifier_val','detector_train','detector_calibration','official_val')
IMAGE_EXTS={'.jpg','.jpeg','.png','.ppm','.bmp','.pgm','.tif','.tiff','.webp'}


def records(root,split,mapping):
    folder=(Path(root)/split).resolve()
    if not folder.is_dir(): raise FileNotFoundError(f'Missing split: {folder}')
    folders={p.name for p in folder.iterdir() if p.is_dir()}
    if folders!=set(mapping): raise ValueError(f'Class folders differ from mapping: {folder}')
    result=[]
    for name in sorted(mapping,key=mapping.get):
        paths=sorted(p for p in (folder/name).rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not paths: raise ValueError(f'Empty class: {folder/name}')
        for path in paths:
            stat=path.stat()
            result.append({'path':str(path),'sample_key':path.relative_to(folder).as_posix(),
                           'target':int(mapping[name]),'size':stat.st_size,
                           'physical_id':f'{stat.st_dev}:{stat.st_ino}' if stat.st_ino else str(path.resolve())})
    return result


def fingerprint(rows):
    h=hashlib.sha256()
    for r in rows: h.update(f"{r['sample_key']}\t{r['target']}\t{r['size']}\t{r['physical_id']}\n".encode())
    return h.hexdigest()


def audit(cfg,out):
    out=new_directory(out)
    mapping=read_json(cfg['class_map'])
    db=sqlite3.connect(output_path(out/'split_audit.sqlite'))
    db.execute('CREATE TABLE samples (key TEXT UNIQUE, physical TEXT UNIQUE, split TEXT)')
    summaries={}
    try:
        for split in SPLITS:
            rows=records(cfg['data_root'],split,mapping)
            try:
                db.executemany('INSERT INTO samples VALUES (?,?,?)',
                               ((r['sample_key'],r['physical_id'],split) for r in rows))
                db.commit()
            except sqlite3.IntegrityError as e:
                raise ValueError(f'Duplicate sample key / hardlink across or within splits: {split}') from e
            expected=cfg.get('expected_counts',{}).get(split)
            if expected is not None and len(rows)!=expected: raise ValueError(f'{split}: {len(rows)} != {expected}')
            summaries[split]={'samples':len(rows),'fingerprint':fingerprint(rows)}
    finally: db.close()
    result={'data_root':cfg['data_root'],'class_map_sha256':sha256(cfg['class_map']),
            'splits':summaries,'checks':'relative class/file keys and physical inode; no content/group metadata audit'}
    write_json(out/'audit.json',result)
    return result


def checked_records(cfg,split,audit_path):
    report=read_json(audit_path)
    if report['data_root']!=cfg['data_root'] or report['class_map_sha256']!=sha256(cfg['class_map']):
        raise ValueError('Audit belongs to different data root/class map')
    rows=records(cfg['data_root'],split,read_json(cfg['class_map']))
    if fingerprint(rows)!=report['splits'][split]['fingerprint']:
        raise ValueError(f'Dataset changed after audit: {split}')
    return rows


class ImageRecords:
    def __init__(self,rows,size):
        from Classifier.data import transform
        self.rows=rows;self.transform=transform(size,False)

    def __len__(self): return len(self.rows)

    def __getitem__(self,i):
        from PIL import Image
        with Image.open(self.rows[i]['path']) as image:
            tensor=self.transform(image.convert('RGB'))
        return tensor,i


def loader(rows,size,batch_size,workers,device):
    from torch.utils.data import DataLoader
    return DataLoader(ImageRecords(rows,size),batch_size=batch_size,shuffle=False,
                      num_workers=workers,pin_memory=str(device).startswith('cuda'))
