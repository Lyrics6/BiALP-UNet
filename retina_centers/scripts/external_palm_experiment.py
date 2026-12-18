"""Fixed-budget PALM addition experiment, with target-only continuation controls."""
from pathlib import Path
import argparse,copy,csv,hashlib,json,math,random,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.heatmap_geometry import original_to_network
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_anatomy import regularize_heatmap
from retina_centers.external_training import MixedImages,masked_point_loss
from prepare_external_palm import save

WORK=ROOT/'work/external_palm_v1';OUT=ROOT/'results/external_palm_v1'
SETTINGS=dict(seed=20261206,steps=300,batch_size=6,encoder_lr=1e-5,decoder_lr=1e-4,
              ema=.98,weight_decay=1e-4,palm_fraction=.5,input_size=512)
INITIAL={
    'a':ROOT/'retina_centers/models/fovea_heatmap_v1/model.pt',
    'b':ROOT/'retina_centers/models/fovea_heatmap_fusion_v1/model_b.pt',
    'full':ROOT/'retina_centers/models/stepwise_v1/global_model.pt'}
RECIPES={
    'baseline83':['initial_a','initial_b'],'control83':['control_a','control_b'],
    'mixed83':['mixed_a','mixed_b'],'baseline408':['initial_full'],
    'control408':['control_full'],'mixed408':['mixed_full']}


def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def seed(value):random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)


def load():
    audit=json.loads((WORK/'data_audit.json').read_text(encoding='utf8'))
    assert not audit['cross_idrid_overlaps']
    # Reuse original image-only geometry. Copy only metadata to restore duplicate aliases and their original labels.
    old=torch.load(ROOT/'work/stepwise_v1/cache.pt',weights_only=False)
    plan=json.loads((ROOT/'work/stepwise_v1/plan.json').read_text(encoding='utf8'))
    aliases={m:d['canonical'] for d in plan['duplicates'] for m in d['members']}
    canonical={r['image_id']:r for r in old};cache=[]
    annotations=list(csv.DictReader((ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig')))
    for r in annotations:
        base=canonical[aliases.get(r['image_id'],r['image_id'])]
        item={k:v for k,v in base.items() if k!='vessels'}
        points=np.array([[float(r['fovea_x']),float(r['fovea_y'])],[float(r['od_x']),float(r['od_y'])]])
        item.update(image_id=r['image_id'],source='IDRiD',split=r['split'],original_points=points,
                    points=original_to_network(points,item['geometry']).astype(np.float32),valid=np.ones(2,bool),
                    image_path=str(ROOT/'data/idrid'/r['image_path']),fov_fallback=False)
        cache.append(item)
    cache.extend(torch.load(WORK/'palm_cache.pt',weights_only=False))
    by_id={r['image_id']:i for i,r in enumerate(cache)}
    config83=json.loads((ROOT/'retina_centers/models/neural_centers_v1/config.json').read_text(encoding='utf8'))
    config408=json.loads((ROOT/'retina_centers/models/stepwise_v1/config.json').read_text(encoding='utf8'))
    training83=[by_id[s] for s in config83['training_ids']];training408=[by_id[s] for s in config408['training_ids']]
    palm=[i for i,r in enumerate(cache) if r['source']=='PALM' and r['split']=='Training' and r['experiment_eligible']]
    validation=[i for i,r in enumerate(cache) if r['source']=='PALM' and r['split']=='Validation' and r['experiment_eligible']]
    testing=[i for i,r in enumerate(cache) if r['source']=='PALM' and r['split']=='Testing' and r['experiment_eligible']]
    idvalidation=[i for i,r in enumerate(cache) if r['source']=='IDRiD' and r['split']=='validation']
    trainhash={sha(Path(cache[i]['image_path'])) for i in training83};unique={}
    for i in idvalidation:
        digest=sha(Path(cache[i]['image_path']))
        if digest not in trainhash:unique.setdefault(digest,i)
    clean=sorted(unique.values());assert len(clean)==325 and len(idvalidation)==330
    split=dict(training83=training83,training408=training408,palm_training=palm,palm_validation=validation,palm_testing=testing,
               id330=idvalidation,id325=clean)
    return cache,split,config83,config408


def protocol(cache,split):
    document=dict(settings=SETTINGS,initial_hashes={k:sha(p) for k,p in INITIAL.items()},
                  annotation_hashes=dict(idrid=sha(ROOT/'data/idrid/annotations.csv'),palm=sha(ROOT/'data/external/palm/annotations.json')),
                  data_audit_sha256=sha(WORK/'data_audit.json'),
                  training_ids={k:[cache[i]['image_id'] for i in split[k]] for k in ['training83','training408','palm_training']},
                  evaluation_ids={k:[cache[i]['image_id'] for i in split[k]] for k in ['id325','id330','palm_validation','palm_testing']},
                  recipes=RECIPES,
                  comparison='Same starting checkpoint,300 updates,batch6,EMA and augmentation; controls draw6 IDRiD, mixed draw3 IDRiD+3 official PALM Training in every batch',
                  masks='Invisible foveae and absent disc masks have zero loss and are excluded per-head from metrics',
                  idrid_prior='Retain each baseline anatomy prior and strength0.5 for all continuations; isolates training changes; no calibration on held-out labels',
                  palm_prior_selection='Select fixed strength from [0,0.5] using only PALM Validation fovea mean/FOV for each recipe; freeze before any Testing prediction',
                  model_selection='83 and408 are separate tracks. In each, select recipe with lowest PALM Validation fovea mean/FOV. All six recipes reported on official Testing after freezing; no test-driven recipe selection',
                  idrid_evaluation='325 unique images without initial83 training byte overlap; historical regression, cohort already reviewed. 408-track IDRiD numbers are training fit only and are not exported as validation',
                  missing_od_prior='PALM uses predicted OD only; label visibility never changes inference',
                  initialization='83-track uses only old83-trained A/B;408 weights never enter83 track',
                  checkpoint_selection='Fixed final EMA after300 updates; no early stopping or test checkpoints',
                  inference='512 letterbox, network2 heads, horizontal flip TTA per model;83-track average A/B heatmaps;408-track single model')
    path=WORK/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==document,'Protocol drift'
    else:save(path,document)
    return document


def train_one(name,cache,split):
    mode,member=name.split('_');assert mode in ['control','mixed'];start_path=INITIAL[member]
    folder=WORK/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    training=split['training408' if member=='full' else 'training83'];palm=split['palm_training']
    seed_value=SETTINGS['seed']+{'a':1,'b':2,'full':3}[member];seed(seed_value)
    rng=np.random.default_rng(seed_value+10);schedule=[]
    # Exactly the same first three target draws in each paired control/mixed batch.
    for _ in range(SETTINGS['steps']):
        ids=rng.choice(training,6,replace=True).tolist();extra=rng.choice(palm,3,replace=True).tolist()
        schedule.extend(ids if mode=='control' else ids[:3]+extra)
    metadata=dict(name=name,settings=SETTINGS,initial_sha256=sha(start_path),protocol_sha256=sha(WORK/'protocol.json'),
                  training_ids=[cache[i]['image_id'] for i in training+(palm if mode=='mixed' else [])],
                  sampled_ids=[cache[i]['image_id'] for i in schedule],seed=seed_value)
    if (folder/'model.pt').exists():
        state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);assert state['metadata']==metadata
        print('Retained',name,flush=True);return
    model=FoveaHeatmapNet();model.load_state_dict(torch.load(start_path,map_location='cpu',weights_only=True)['state_dict'])
    model=model.cuda();ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameter_groups(SETTINGS['encoder_lr'],SETTINGS['decoder_lr']),weight_decay=SETTINGS['weight_decay'])
    loader=DataLoader(MixedImages(cache,schedule),batch_size=6,shuffle=False,num_workers=0,pin_memory=True)
    scaler=torch.amp.GradScaler('cuda');history=[];start=time.perf_counter()
    for step,(images,points,valid) in enumerate(loader,1):
        factor=min(1.,step/30)*(.05+.95*.5*(1+math.cos(math.pi*step/SETTINGS['steps'])))
        for group,lr in zip(optimizer.param_groups,[SETTINGS['encoder_lr'],SETTINGS['decoder_lr']]):group['lr']=lr*factor
        model.train();optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):loss=masked_point_loss(model(images.cuda(non_blocking=True)),points.cuda(non_blocking=True),valid.cuda(non_blocking=True))
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        scaler.step(optimizer);scaler.update()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()):a.lerp_(b,1-SETTINGS['ema'])
            for a,b in zip(ema.buffers(),model.buffers()):a.copy_(b)
        if step%50==0:
            row=dict(step=step,loss=float(loss.detach()),seconds=time.perf_counter()-start);history.append(row)
            print(name,json.dumps(row),flush=True)
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in ema.state_dict().items()},metadata=metadata),folder/'model.pt')
    save(folder/'training.json',history);save(folder/'provenance.json',metadata)
    del model,ema,optimizer;torch.cuda.empty_cache()


def model_path(name):return INITIAL[name.removeprefix('initial_')] if name.startswith('initial_') else WORK/'models'/name/'model.pt'


@torch.inference_mode()
def infer(name,cache,indices,cohort):
    folder=WORK/'maps'/cohort;folder.mkdir(parents=True,exist_ok=True);path=folder/(name+'.npy');stamp=path.with_suffix('.json')
    metadata=dict(checkpoint_sha256=sha(model_path(name)),ids=[cache[i]['image_id'] for i in indices],dtype='float32',tta='horizontal_flip',protocol_sha256=sha(WORK/'protocol.json'))
    if path.exists() and stamp.exists():
        assert json.loads(stamp.read_text())==metadata;return
    model=FoveaHeatmapNet();model.load_state_dict(torch.load(model_path(name),map_location='cpu',weights_only=True)['state_dict']);model=model.cuda().eval()
    output=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(indices),2,256,256))
    start=time.perf_counter()
    for pos in range(0,len(indices),8):
        batch=torch.from_numpy(np.stack([cache[i]['image'].transpose(2,0,1) for i in indices[pos:pos+8]])).cuda().float()/255
        with torch.autocast('cuda'):output[pos:pos+len(batch)]=probability_maps(model,batch,flip=True).cpu().numpy()
    output.flush();del output,model;torch.cuda.empty_cache();save(stamp,metadata)
    print('Inferred',name,cohort,len(indices),'seconds',round(time.perf_counter()-start,1),flush=True)


def decode(recipe,cohort,cache,indices,prior,strength):
    members=[np.load(WORK/'maps'/cohort/(m+'.npy'),mmap_mode='r') for m in RECIPES[recipe]];records=[]
    for pos,i in enumerate(indices):
        item=cache[i];maps=sum(m[pos] for m in members)/len(members)
        od=heatmap_point(maps[1],item['geometry']);raw=heatmap_point(maps[0],item['geometry'])
        fv=heatmap_point(regularize_heatmap(maps[0],item['geometry'],od,item['radius'],prior,strength),item['geometry']) if strength else raw
        record=dict(image_id=item['image_id'],source=item['source'],split=item['split'],recipe=recipe,prior_strength=strength,
                    fov_diameter=2*item['radius'],fov_fallback=item['fov_fallback'],image_path=item['image_path'],
                    od_center=od.tolist(),fovea_center=fv.tolist(),raw_fovea_center=raw.tolist(),
                    od_valid=bool(item['valid'][1]),fovea_valid=bool(item['valid'][0]))
        for key,k,point in [('od',1,od),('fovea',0,fv)]:
            valid=bool(item['valid'][k]);gt=item['original_points'][k]
            error=float(np.linalg.norm(point-gt)) if valid else None
            record[key+'_gt']=gt.tolist() if valid else None
            record[key+'_error_px']=error;record[key+'_error_fov']=error/(2*item['radius']) if valid else None
        records.append(record)
    return records


def stats(records):
    result={}
    for key in ['od','fovea']:
        errors=np.array([r[key+'_error_px'] for r in records if r[key+'_valid']]);ratios=np.array([r[key+'_error_fov'] for r in records if r[key+'_valid']])
        result[key]=dict(n=len(errors),mean_px=float(errors.mean()),median_px=float(np.median(errors)),p90_px=float(np.percentile(errors,90)),max_px=float(errors.max()),
                         mean_fov=float(ratios.mean()),within_5pct_fov=float(np.mean(ratios<=.05)),failed_5pct_fov=int(np.sum(ratios>.05)))
    return result


def evaluate(cache,split,c83,c408,testing=False):
    cohort='palm_testing' if testing else 'palm_validation';indices=split[cohort]
    selection_path=OUT/'frozen_selection.json'
    if testing:
        selection=json.loads(selection_path.read_text(encoding='utf8'));assert selection['protocol_sha256']==sha(WORK/'protocol.json')
    for name in sorted({m for members in RECIPES.values() for m in members}):infer(name,cache,indices,cohort)
    metrics={};choice={}
    for recipe in RECIPES:
        config=c408 if recipe.endswith('408') else c83
        variants=[selection['prior_strength'][recipe]] if testing else [0.,.5];candidate=[]
        for strength in variants:
            records=decode(recipe,cohort,cache,indices,config['prior'],strength);score=stats(records)
            candidate.append((score['fovea']['mean_fov'],strength,records,score))
            save(OUT/cohort/recipe/f'prior_{strength:g}_metrics.json',score)
        _,strength,records,score=min(candidate,key=lambda x:(x[0],x[1]));choice[recipe]=strength;metrics[recipe]=score
        save(OUT/cohort/(recipe+'_predictions.json'),records)
    save(OUT/cohort/'summary.json',metrics)
    if not testing:
        best={track:min([r for r in RECIPES if r.endswith(track)],key=lambda r:metrics[r]['fovea']['mean_fov']) for track in ['83','408']}
        frozen=dict(protocol_sha256=sha(WORK/'protocol.json'),prior_strength=choice,selected_on_validation=best,criterion='PALM Validation mean fovea Euclidean error / estimated FOV diameter; never use Testing')
        save(selection_path,frozen)
        # Original330 only for83-trained networks; all408 models have seen these images.
        for name in sorted({m for r,members in RECIPES.items() if r.endswith('83') for m in members}):infer(name,cache,split['id330'],'id330')
        clean_ids={cache[i]['image_id'] for i in split['id325']};idmetrics={}
        for recipe in ['baseline83','control83','mixed83']:
            records=decode(recipe,'id330',cache,split['id330'],c83['prior'],.5)
            save(OUT/'id330'/(recipe+'_predictions.json'),records)
            clean=[r for r in records if r['image_id'] in clean_ids];save(OUT/'id325'/(recipe+'_predictions.json'),clean)
            idmetrics[recipe]=dict(id330=stats(records),id325=stats(clean))
        save(OUT/'idrid_summary.json',idmetrics)
    print(cohort,json.dumps({r:{k:round(v['mean_px'],3) for k,v in s.items()} for r,s in metrics.items()}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['train','validate','test']);parser.add_argument('--name');args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    cache,split,c83,c408=load();protocol(cache,split)
    if args.phase=='train':
        for name in ([args.name] if args.name else ['control_a','mixed_a','control_b','mixed_b','control_full','mixed_full']):train_one(name,cache,split)
    else:evaluate(cache,split,c83,c408,testing=args.phase=='test')


if __name__=='__main__':main()
