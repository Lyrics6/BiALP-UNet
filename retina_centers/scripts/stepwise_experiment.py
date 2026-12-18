"""Controlled grouped five-fold experiment: more data, vessels, then learned ROIs."""
from pathlib import Path
import argparse,copy,csv,hashlib,json,math,os,random,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('TORCH_HOME',str(ROOT/'work/torch_cache'))
import cv2,numpy as np,torch
from torch.utils.data import DataLoader,RandomSampler
from retina_centers.detector import read_image
from retina_centers.heatmap_geometry import letterbox,original_to_network
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_anatomy import fit_anatomy,regularize_heatmap
from retina_centers.neural_centers import estimate_field
from retina_centers.stepwise_models import VesselCenterNet,LocalFoveaNet,point_loss
from retina_centers.stepwise_data import GlobalImages,LocalImages,vessel_channels,sample_patch,from_patch

WORK=ROOT/'work/stepwise_v1';OUTPUT=ROOT/'results/stepwise_v1'
SETTINGS=dict(seed=20261205,folds=5,steps=300,batch_size=6,encoder_lr=.0001,decoder_lr=.001,
              weight_decay=.0001,ema=.98,prior_strength=.5,small_count=83,local_size=384,local_half_radius=.4)


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def seed(value):random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)


def prepare():
    if (WORK/'cache.pt').exists():print('Existing cache retained',flush=True);return
    rows=list(csv.DictReader((ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig')));groups={}
    for row in rows:
        h=hashlib.sha256((ROOT/'data/idrid'/row['image_path']).read_bytes()).hexdigest();groups.setdefault(h,[]).append(row)
    chosen=[min(v,key=lambda r:r['image_id']) for v in groups.values()];chosen.sort(key=lambda r:r['image_id'])
    order=np.random.default_rng(SETTINGS['seed']).permutation(len(chosen));folds=np.empty(len(chosen),int);folds[order]=np.arange(len(chosen))%5
    duplicates=[dict(canonical=min(v,key=lambda r:r['image_id'])['image_id'],members=[r['image_id'] for r in v],
                     annotations=[{k:r[k] for k in ['image_id','od_x','od_y','fovea_x','fovea_y']} for r in v]) for v in groups.values() if len(v)>1]
    partitions=[]
    for f in range(5):
        tr=np.flatnonzero(folds!=f).tolist();va=np.flatnonzero(folds==f).tolist()
        small=np.random.default_rng(SETTINGS['seed']+100+f).choice(tr,83,replace=False).tolist();small.sort()
        partitions.append(dict(fold=f,training=tr,held_out=va,small_training=small))
    plan=dict(settings=SETTINGS,canonical_ids=[r['image_id'] for r in chosen],fold_ids=folds.tolist(),partitions=partitions,
              labels_sha256=hashlib.sha256((ROOT/'data/idrid/annotations.csv').read_bytes()).hexdigest(),
              duplicates=duplicates,duplicate_policy='Exact SHA256 duplicates collapse to lexicographically first ID; its original labels retained without averaging',
              stages=['small83','expanded','vessel','local','local_half'],
              comparison='One ResNet18 U-Net + horizontal-flip TTA in all global variants; same seed,300 optimizer updates,batch6 and augmentation; stages change data or vessel branch',
              training_sampler='With replacement, exactly1800 augmented examples per fold per stage; same draw order for expanded/vessel',
              external_data_added=False,evaluation='All408 unique images receive OOF predictions; cohort previously reviewed, not independent external testing; patient IDs unavailable',
              initialization='ImageNet only for global networks; never use prior83 retinal checkpoints, which would leak outer held-out images',
              local='Train on outer-training labels only; ROI around same-fold vessel model training predictions with random jitter; test ROI uses predicted center only; no GT centering',
              prior='Fixed strength0.5, fit using only stage-specific training images and that fold model predictions',
              selection='No checkpoint selection on held-out folds; fixed300 final EMA; report full local and predeclared0.5 blend, including negative contributions')
    save(WORK/'plan.json',plan);cache=[]
    for i,row in enumerate(chosen):
        path=ROOT/'data/idrid'/row['image_path'];image=read_image(path);rgb,geo=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),512)
        points=np.array([[float(row['fovea_x']),float(row['fovea_y'])],[float(row['od_x']),float(row['od_y'])]])
        radius,low=estimate_field(image)
        cache.append(dict(image_id=row['image_id'],image_path=str(path),image=rgb,geometry=geo,points=original_to_network(points,geo).astype(np.float32),
                          original_points=points,radius=radius,low_contrast=low,vessels=vessel_channels(rgb).astype(np.float16)))
        if (i+1)%40==0:print('Prepare',i+1,'/',len(chosen),flush=True)
    plan['image_sizes']={r['image_id']:r['geometry']['original_size'] for r in cache};save(WORK/'plan.json',plan)
    torch.save(cache,WORK/'cache.pt');print('Prepared',len(cache),'unique images and fixed folds',flush=True)


def load():
    plan=json.loads((WORK/'plan.json').read_text(encoding='utf8'))
    assert plan['settings']==SETTINGS,'Experiment settings changed; use a separate experiment directory'
    assert plan['labels_sha256']==hashlib.sha256((ROOT/'data/idrid/annotations.csv').read_bytes()).hexdigest(),'Annotations changed'
    return plan,torch.load(WORK/'cache.pt',weights_only=False)


def fit(model,dataset,folder,seed_value,size,stage,ids):
    seed(seed_value);folder.mkdir(parents=True,exist_ok=True);model=model.cuda();ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameter_groups(SETTINGS['encoder_lr'],SETTINGS['decoder_lr']),weight_decay=SETTINGS['weight_decay'])
    sampler=RandomSampler(dataset,replacement=True,num_samples=SETTINGS['steps']*SETTINGS['batch_size'],generator=torch.Generator().manual_seed(seed_value+10))
    loader=DataLoader(dataset,batch_size=SETTINGS['batch_size'],sampler=sampler,num_workers=0,pin_memory=True)
    scaler=torch.amp.GradScaler('cuda');history=[];start=time.perf_counter()
    for step,(images,points) in enumerate(loader,1):
        fraction=step/SETTINGS['steps'];factor=min(1.,step/30)*(.05+.95*.5*(1+math.cos(math.pi*fraction)))
        for group,lr in zip(optimizer.param_groups,[SETTINGS['encoder_lr'],SETTINGS['decoder_lr']]):group['lr']=lr*factor
        model.train();optimizer.zero_grad(set_to_none=True);images=images.cuda(non_blocking=True);points=points.cuda(non_blocking=True)
        with torch.autocast('cuda'):loss=point_loss(model(images),points,size)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        scaler.step(optimizer);scaler.update()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()):a.lerp_(b,1-SETTINGS['ema'])
            for a,b in zip(ema.buffers(),model.buffers()):a.copy_(b)
        if step%50==0:
            r=dict(step=step,loss=float(loss.detach()),seconds=time.perf_counter()-start);history.append(r)
            print(stage,folder.name,json.dumps(r),flush=True)
    state=dict(state_dict={k:v.detach().cpu() for k,v in ema.state_dict().items()},stage=stage,training_ids=ids,settings=SETTINGS)
    torch.save(state,folder/'model.pt');save(folder/'training.json',history);return ema


@torch.inference_mode()
def infer_global(model,cache,indices,vessel):
    maps={}
    for start in range(0,len(indices),8):
        ids=indices[start:start+8];images=[]
        for i in ids:
            item=cache[i];x=item['image'].astype(np.float32)/255
            if vessel:x=np.concatenate([x,item['vessels'].astype(np.float32)],-1)
            images.append(x.transpose(2,0,1))
        batch=torch.from_numpy(np.stack(images)).cuda()
        with torch.autocast('cuda'):heat=probability_maps(model,batch,flip=True).cpu().numpy()
        maps.update(zip(ids,heat))
    return maps


def record(item,fold,od,fovea,raw=None):
    return dict(image_id=item['image_id'],fold=fold,od_center=np.asarray(od).tolist(),fovea_center=np.asarray(fovea).tolist(),
                raw_fovea_center=np.asarray(raw if raw is not None else fovea).tolist(),radius=item['radius'],
                od_error_px=float(np.linalg.norm(od-item['original_points'][1])),fovea_error_px=float(np.linalg.norm(fovea-item['original_points'][0])))


def global_fold(stage,fold,plan,cache):
    part=plan['partitions'][fold];training=part['small_training'] if stage=='small83' else part['training'];held=part['held_out']
    folder=WORK/stage/f'fold_{fold}'
    if (folder/'oof.json').exists():print('Retain',stage,fold,flush=True);return
    seed_value=SETTINGS['seed']+1000+fold;seed(seed_value)
    model=(VesselCenterNet if stage=='vessel' else FoveaHeatmapNet)(pretrained=True)
    ids=[cache[i]['image_id'] for i in training];save(folder/'split.json',dict(training_ids=ids,held_out_ids=[cache[i]['image_id'] for i in held]))
    if (folder/'model.pt').exists():
        state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        assert state['settings']==SETTINGS and state['training_ids']==ids and state['stage']==stage
        model.load_state_dict(state['state_dict']);model=model.cuda().eval()
    else:model=fit(model,GlobalImages(cache,training,stage=='vessel'),folder,seed_value,512,stage,ids)
    indices=sorted(set(training+held));maps=infer_global(model,cache,indices,stage=='vessel');ods={};offsets=[]
    for i in indices:ods[i]=heatmap_point(maps[i][1],cache[i]['geometry'])
    for i in training:
        item=cache[i];od=ods[i];side=1 if od[0]<item['geometry']['original_size'][0]/2 else -1
        offsets.append((item['original_points'][0]-od)*[side,1]/item['radius'])
    prior=fit_anatomy(offsets);coarse={};records=[]
    for i in indices:
        item=cache[i];heat=regularize_heatmap(maps[i][0],item['geometry'],ods[i],item['radius'],prior,SETTINGS['prior_strength'])
        point=heatmap_point(heat,item['geometry']);coarse[item['image_id']]=point.tolist()
        if i in held:records.append(record(item,fold,ods[i],point,heatmap_point(maps[i][0],item['geometry'])))
    save(folder/'prior.json',prior);save(folder/'coarse.json',coarse);save(folder/'oof.json',records)
    print('OOF',stage,fold,'mean',np.mean([r['fovea_error_px'] for r in records]),flush=True)
    del model,maps;torch.cuda.empty_cache()


def globals_phase(stage=None):
    plan,cache=load()
    for name in ([stage] if stage else ['small83','expanded','vessel']):
        for fold in range(5):global_fold(name,fold,plan,cache)


def local_phase():
    plan,cache=load();by_id={item['image_id']:item for item in cache}
    for fold in range(5):
        folder=WORK/'local'/f'fold_{fold}';source=WORK/'vessel'/f'fold_{fold}';part=plan['partitions'][fold]
        if (folder/'oof.json').exists():print('Retain local',fold,flush=True);continue
        coarse=json.loads((source/'coarse.json').read_text(encoding='utf8'));seed_value=SETTINGS['seed']+2000+fold;seed(seed_value)
        model=LocalFoveaNet();global_state=torch.load(source/'model.pt',map_location='cpu',weights_only=True)['state_dict']
        transfer={k:v for k,v in global_state.items() if not k.startswith('vessel_branch')}
        transfer['output.weight']=transfer['output.weight'][:1];transfer['output.bias']=transfer['output.bias'][:1];model.load_state_dict(transfer)
        ids=[cache[i]['image_id'] for i in part['training']]
        save(folder/'split.json',dict(training_ids=ids,held_out_ids=[cache[i]['image_id'] for i in part['held_out']],coarse_source='same_fold_vessel'))
        if (folder/'model.pt').exists():
            state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
            assert state['settings']==SETTINGS and state['training_ids']==ids and state['stage']=='local'
            model.load_state_dict(state['state_dict']);model=model.cuda().eval()
        else:model=fit(model,LocalImages(cache,part['training'],coarse),folder,seed_value,384,'local',ids)
        predictions=json.loads((source/'oof.json').read_text(encoding='utf8'));records=[]
        for previous in predictions:
            item=by_id[previous['image_id']];image=cv2.cvtColor(read_image(item['image_path']),cv2.COLOR_BGR2RGB)
            patch,geo=sample_patch(image,previous['fovea_center'],item['radius']*.4,384)
            batch=torch.from_numpy(patch.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255
            with torch.inference_mode(),torch.autocast('cuda'):heat=probability_maps(model,batch,flip=True)[0,0].cpu().numpy()
            # Local map has no letterbox padding; reuse the same subpixel decoder.
            from retina_centers.heatmap_geometry import decode_heatmaps
            point=from_patch(decode_heatmaps(heat,384)[0],geo);w,h=item['geometry']['original_size'];point=np.clip(point,[0,0],[w-1,h-1])
            output=record(item,fold,np.array(previous['od_center']),point);output.update(coarse_fovea_center=previous['fovea_center'],patch_geometry=geo,
                      half_blend_point=((point+previous['fovea_center'])/2).tolist(),coarse_to_fine_movement_px=float(np.linalg.norm(point-previous['fovea_center'])))
            records.append(output)
        save(folder/'oof.json',records);print('OOF local',fold,'mean',np.mean([r['fovea_error_px'] for r in records]),flush=True)
        del model;torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['prepare','globals','local']);parser.add_argument('--stage',choices=['small83','expanded','vessel']);args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    if args.phase=='prepare':prepare()
    elif args.phase=='globals':globals_phase(args.stage)
    else:local_phase()
