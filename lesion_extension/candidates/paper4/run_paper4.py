"""Windows-safe train and inference entry point; no absolute dataset paths."""
from pathlib import Path
import argparse,json,hashlib
from dataclasses import asdict
from irb2020 import IRBModel,IRBConfig
from irb2020.io import load_cases,save_result

def main():
    p=argparse.ArgumentParser(description='Chen et al., Pattern Recognition 2020, individualized background learning')
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('--train',required=True);t.add_argument('--calibration',required=True)
    t.add_argument('--train-masks');t.add_argument('--calibration-masks');t.add_argument('--model',default='models/paper4_idrid.npz')
    t.add_argument('--config');t.add_argument('--quantile',type=float,default=.995)
    s=sub.add_parser('predict');s.add_argument('--input',required=True);s.add_argument('--masks')
    s.add_argument('--model',default='models/paper4_idrid.npz');s.add_argument('--output',default='new_predictions')
    c=sub.add_parser('config');c.add_argument('--output',default='config.json')
    a=p.parse_args()
    if a.command=='config':
        Path(a.output).write_text(json.dumps(asdict(IRBConfig()),indent=2),encoding='utf-8');return
    if a.command=='train':
        train=load_cases(a.train,a.train_masks);cal=load_cases(a.calibration,a.calibration_masks)
        hashes=lambda rows:{hashlib.sha256(c['image'].tobytes()).hexdigest() for c in rows}
        if hashes(train)&hashes(cal):raise ValueError('Exact image duplicate between training and calibration; use disjoint normal images')
        config=IRBConfig(**json.loads(Path(a.config).read_text(encoding='utf-8'))) if a.config else IRBConfig()
        print(f'Fitting {config.atoms}-atom GLOBAL normal dictionary: {len(train)} normal training images',flush=True)
        m=IRBModel(config).fit([c['image'] for c in train],[c['mask'] for c in train],[c['key'] for c in train])
        print('Dictionary fitted. Calibrating on held-out normals:',len(cal),flush=True)
        # Progress is explicit because RPCA over global images takes CPU time.
        vals={k:[] for k in ['score','stage1_score','single_sc_score']};records=[]
        import numpy as np
        for i,c in enumerate(cal):
            r=m.reconstruct(c['image'],c['mask']);valid=r['analysis_mask']
            for k in vals:vals[k].append(r[k][valid])
            records.append(r['metadata']);print(f'Calibration {i+1}/{len(cal)}: {c["key"]} {r["metadata"]["seconds"]:.1f}s',flush=True)
        m.thresholds={k:max(1e-6,float(np.quantile(np.concatenate(v),a.quantile))) for k,v in vals.items()}
        m.calibration_metadata=dict(normal_calibration_count=len(cal),calibration_ids=[c['key'] for c in cal],quantile=a.quantile,thresholds=m.thresholds,normal_only=True,records=records)
        Path(a.model).parent.mkdir(parents=True,exist_ok=True);m.save(a.model)
        print('Saved',a.model,'thresholds',m.thresholds,flush=True)
    else:
        m=IRBModel.load(a.model);cases=load_cases(a.input,a.masks)
        for i,c in enumerate(cases):
            r=m.predict(c['image'],c['mask']);save_result(r,Path(a.output)/c['key'])
            print(f'{i+1}/{len(cases)} {c["key"]}: {r["metadata"]["seconds"]:.1f}s; warnings={r["metadata"]["warnings"]}',flush=True)
if __name__=='__main__':main()
