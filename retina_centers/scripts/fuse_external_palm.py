"""Target-domain ensemble experiment; freeze candidates before any new score."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import numpy as np,torch
from external_palm_experiment import load,WORK,OUT,RECIPES,decode,stats,sha
from prepare_external_palm import save

FUSION=OUT/'fusion';ALPHAS=[0.,.25,.5]


def read(p):return json.loads(p.read_text(encoding='utf8'))


def materialize(cohort,alpha):
    source=WORK/'maps'/cohort;name=f'fusion_{int(alpha*100)}';path=source/(name+'.npy')
    members={group:[np.load(source/(m+'.npy'),mmap_mode='r') for m in names] for group,names in
             dict(base=['initial_a','initial_b'],mixed=['mixed_a','mixed_b'],control=['control_a','control_b']).items()}
    metadata=dict(alpha=alpha,source_hashes={m:sha(source/(m+'.npy')) for m in ['initial_a','initial_b','mixed_a','mixed_b','control_a','control_b']})
    stamp=path.with_suffix('.json')
    if stamp.exists():assert read(stamp)==metadata
    else:
        shape=members['base'][0].shape;array=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=shape)
        for i in range(len(array)):
            base=(members['base'][0][i,0]+members['base'][1][i,0])/2
            mixed=(members['mixed'][0][i,0]+members['mixed'][1][i,0])/2
            array[i,0]=(1-alpha)*base+alpha*mixed
            array[i,1]=(members['control'][0][i,1]+members['control'][1][i,1])/2
        array.flush();del array;save(stamp,metadata)
    RECIPES[name]=[name];return name


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['select','test']);args=parser.parse_args()
    torch.set_num_threads(4);cache,split,c83,_=load()
    protocol=dict(main_protocol_sha256=sha(WORK/'protocol.json'),alphas=ALPHAS,od='control83 heatmap',
                  fovea='(1-alpha)*baseline83 heatmap+alpha*mixed83 heatmap, then fixed original anatomy prior strength0.5 anchored to control83 predicted OD',
                  selection='Minimum IDRiD325 historical-regression fovea mean; do not consult PALM Testing. All3 candidates and alpha0 no-external control reported',
                  evidence='Started after observing individual mixed83 regression, therefore development exploration; IDRiD325 is not independent testing',
                  inference='Fixed global alpha; no labels/IDs/per-image model selection at inference',
                  allowed_ids=[cache[i]['image_id'] for i in split['training83']+split['palm_training']])
    p=FUSION/'protocol.json'
    if p.exists():assert read(p)==protocol
    else:save(p,protocol)
    if args.phase=='select':
        clean={cache[i]['image_id'] for i in split['id325']};scores={}
        for alpha in ALPHAS:
            name=materialize('id330',alpha);records=decode(name,'id330',cache,split['id330'],c83['prior'],.5)
            save(FUSION/'id330'/(name+'_predictions.json'),records)
            filtered=[r for r in records if r['image_id'] in clean];save(FUSION/'id325'/(name+'_predictions.json'),filtered)
            scores[name]=dict(alpha=alpha,id325=stats(filtered),id330=stats(records))
            print(name,'ID325',json.dumps(scores[name]['id325']),flush=True)
        save(FUSION/'summary.json',scores)
        selected=min(scores,key=lambda n:(scores[n]['id325']['fovea']['mean_px'],scores[n]['alpha']))
        save(FUSION/'frozen_selection.json',dict(selected=selected,alpha=scores[selected]['alpha'],protocol_sha256=sha(p),selection_cohort='id325_historical_regression'))
    else:
        selection=read(FUSION/'frozen_selection.json');assert selection['protocol_sha256']==sha(p)
        # No testing score is read until the selected alpha has been saved above.
        metrics={}
        for alpha in ALPHAS:
            name=materialize('palm_testing',alpha);records=decode(name,'palm_testing',cache,split['palm_testing'],c83['prior'],.5)
            save(FUSION/'palm_testing'/(name+'_predictions.json'),records);metrics[name]=stats(records)
        save(FUSION/'palm_testing/summary.json',metrics)
        print('Frozen fusion external test',json.dumps(metrics),flush=True)


if __name__=='__main__':main()
