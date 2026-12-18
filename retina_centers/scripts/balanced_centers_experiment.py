"""Balanced source rehearsal and anatomy selection; new official IDRiD test never selects."""
from pathlib import Path
import argparse,copy,hashlib,json,math,random,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from external_palm_experiment import load as load_base,model_path as old_path,WORK as OLD,OUT as OLDOUT,sha,stats
from prepare_external_palm import save
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.external_training import MixedImages,masked_point_loss
from retina_centers.balanced_anatomy import fit_bilateral,apply_prior
from retina_centers.heatmap_fusion import heatmap_point

WORK=ROOT/'work/balanced_centers_v1';OUT=ROOT/'results/balanced_centers_v1'
SETTINGS=dict(seed=20261207,steps=300,batch_size=8,encoder_lr=5e-6,decoder_lr=5e-5,ema=.98,weight_decay=1e-4)
GROUPS=dict(original83=['initial_a','initial_b'],mixed83=['mixed_a','mixed_b'],replay50=['replay50_a','replay50_b'],replay75=['replay75_a','replay75_b'])


def read(p):return json.loads(p.read_text(encoding='utf8'))


def checkpoint(name):return WORK/'models'/name/'model.pt' if name.startswith('replay') else old_path(name)


def protocol(cache,split):
    value=dict(settings=SETTINGS,groups=GROUPS,
               starts={n:sha(old_path(n)) for n in ['initial_a','initial_b','mixed_a','mixed_b']},
               training_ids={k:[cache[i]['image_id'] for i in split[k]] for k in ['training83','palm_training']},
               validation_ids={k:[cache[i]['image_id'] for i in split[k]] for k in ['id325','palm_validation']},
               training='Start both replay families from existing mixed_a/b. Replay50 batches4 IDRiD+4PALM; replay75 batches6IDRiD+2PALM. Same300 updates,batch8 and learning rates',
               candidates='4 model groups times4 fixed common postprocess settings: raw, old single-sided prior0.5, bilateral0.25, bilateral0.5. One configuration applies to all domains',
               prior_training='Bilateral prior uses visible label pairs from original83 and399PALM Training only, equal source weights, covariance sigma floor0.2R',
               selection='Ratios of validation mean error/FOV for four entries(ID OD,ID FV,PALM OD,PALM FV), divided by original83 ID reference and mixed83 raw PALM reference; minimize(max ratio,mean ratio)',
               adequacy='Each of4 mean error ratios <=1.15; each <=5%FOV proportion no more than2percentage points below its domain reference; exploratory acceptance target, not course/clinical standard',
               held_out='Official103 IDRiD test downloaded separately, byte/pixel duplicates removed; never train or choose on it. PALM Testing never selects this model; it was viewed for prior experiments, so report that history',
               id325='Image-disjoint historical validation, already repeatedly reviewed; not a fresh independent test',
               primary='The selected83+PALM A/B ensemble itself, not an unvalidated408 retraining; teacher413 results include83 training pool and held-out remainder',
               inference='Image only,512 letterbox, horizontal flip per member, average2 heatmaps; output original coordinates; missing ground truth changes only loss/metrics')
    p=WORK/'protocol.json'
    if p.exists():assert read(p)==value,'Frozen balanced protocol drift'
    else:save(p,value)
    return value


def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)


def train(name,cache,split):
    family,member=name.split('_');palm_per_batch=4 if family=='replay50' else 2;assert family in ['replay50','replay75']
    s=SETTINGS['seed']+{'a':1,'b':2}[member];seed(s);rng=np.random.default_rng(s+10);schedule=[]
    for _ in range(SETTINGS['steps']):
        source=rng.choice(split['training83'],8,replace=True).tolist();external=rng.choice(split['palm_training'],4,replace=True).tolist()
        schedule.extend(source[:8-palm_per_batch]+external[:palm_per_batch])
    metadata=dict(name=name,settings=SETTINGS,seed=s,source_sha256=sha(old_path('mixed_'+member)),protocol_sha256=sha(WORK/'protocol.json'),
                  training_ids=[cache[i]['image_id'] for i in split['training83']+split['palm_training']],
                  sampled_ids=[cache[i]['image_id'] for i in schedule],palm_per_batch=palm_per_batch)
    folder=WORK/'models'/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'model.pt').exists():assert torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['metadata']==metadata;print('Retain',name,flush=True);return
    model=FoveaHeatmapNet();model.load_state_dict(torch.load(old_path('mixed_'+member),map_location='cpu',weights_only=True)['state_dict']);model=model.cuda();ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameter_groups(SETTINGS['encoder_lr'],SETTINGS['decoder_lr']),weight_decay=SETTINGS['weight_decay'])
    loader=DataLoader(MixedImages(cache,schedule),batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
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
            row=dict(step=step,loss=float(loss.detach()),seconds=time.perf_counter()-start);history.append(row);print(name,json.dumps(row),flush=True)
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in ema.state_dict().items()},metadata=metadata),folder/'model.pt')
    save(folder/'provenance.json',metadata);save(folder/'training.json',history)
    del model,ema,optimizer;torch.cuda.empty_cache()


@torch.inference_mode()
def infer(name,cache,indices,cohort):
    if not name.startswith('replay'):
        old=OLD/'maps'/cohort/(name+'.npy')
        if old.exists():
            stamp=read(old.with_suffix('.json'))
            assert stamp['ids']==[cache[i]['image_id'] for i in indices] and stamp['checkpoint_sha256']==sha(checkpoint(name))
            return old
    target=WORK/'maps'/cohort/(name+'.npy');target.parent.mkdir(parents=True,exist_ok=True)
    metadata=dict(weight_sha256=sha(checkpoint(name)),ids=[cache[i]['image_id'] for i in indices],tta='horizontal_flip',protocol_sha256=sha(WORK/'protocol.json'))
    stamp=target.with_suffix('.json')
    if target.exists() and stamp.exists():assert read(stamp)==metadata;return target
    model=FoveaHeatmapNet();model.load_state_dict(torch.load(checkpoint(name),map_location='cpu',weights_only=True)['state_dict']);model=model.cuda().eval()
    array=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(len(indices),2,256,256))
    for start in range(0,len(indices),8):
        batch=torch.from_numpy(np.stack([cache[i]['image'].transpose(2,0,1) for i in indices[start:start+8]])).cuda().float()/255
        with torch.autocast('cuda'):array[start:start+len(batch)]=probability_maps(model,batch,flip=True).cpu().numpy()
    array.flush();del model,array;torch.cuda.empty_cache();save(stamp,metadata);print('Maps',name,cohort,len(indices),flush=True);return target


def records(group,maps,cache,indices,post):
    result=[]
    for pos,i in enumerate(indices):
        item=cache[i];value=sum(m[pos] for m in maps)/len(maps);od=heatmap_point(value[1],item['geometry'])
        heat=apply_prior(value[0],item['geometry'],od,item['radius'],post);fv=heatmap_point(heat,item['geometry'])
        row=dict(image_id=item['image_id'],source=item['source'],split=item['split'],recipe=group,
                 od_center=od.tolist(),fovea_center=fv.tolist(),fov_diameter=2*item['radius'],postprocess=post['name'])
        for h,k,point in [('od',1,od),('fovea',0,fv)]:
            valid=bool(item['valid'][k]);gt=item['original_points'][k];error=float(np.linalg.norm(point-gt)) if valid else None
            row.update({h+'_valid':valid,h+'_gt':gt.tolist() if valid else None,h+'_error_px':error,h+'_error_fov':error/(2*item['radius']) if valid else None})
        result.append(row)
    return result


def select(cache,split,c83):
    offsets=[]
    for key in ['training83','palm_training']:
        offsets.append([(cache[i]['original_points'][0]-cache[i]['original_points'][1])/cache[i]['radius'] for i in split[key] if cache[i]['valid'].all()])
    bilateral=fit_bilateral(offsets);save(WORK/'bilateral_prior.json',bilateral)
    posts=[dict(name='raw',kind='none',strength=0.),dict(name='original_05',kind='original',strength=.5,prior=c83['prior']),
           dict(name='bilateral_025',kind='bilateral',strength=.25,prior=bilateral),dict(name='bilateral_05',kind='bilateral',strength=.5,prior=bilateral)]
    save(WORK/'postprocess_candidates.json',posts)
    clean={cache[i]['image_id'] for i in split['id325']};all_scores={};cohort_maps={}
    for cohort in ['id330','palm_validation']:
        cohort_maps[cohort]={name:np.load(infer(name,cache,split[cohort],cohort),mmap_mode='r') for name in {m for names in GROUPS.values() for m in names}}
    for group,names in GROUPS.items():
        for post in posts:
            key=group+'__'+post['name'];metrics={}
            for cohort in ['id330','palm_validation']:
                r=records(group,[cohort_maps[cohort][n] for n in names],cache,split[cohort],post)
                if cohort=='id330':r=[v for v in r if v['image_id'] in clean];cohort='id325'
                save(OUT/'validation'/key/(cohort+'_predictions.json'),r);metrics[cohort]=stats(r)
            all_scores[key]=dict(group=group,postprocess=post,metrics=metrics)
            print('Validation',key,'ID_FV',round(metrics['id325']['fovea']['mean_px'],3),'PALM_FV',round(metrics['palm_validation']['fovea']['mean_px'],3),flush=True)
    reference=dict(id325=all_scores['original83__original_05']['metrics']['id325'],
                   palm_validation=all_scores['mixed83__raw']['metrics']['palm_validation'])
    for score in all_scores.values():
        ratios=[];passes=[]
        for cohort in ['id325','palm_validation']:
            for h in ['od','fovea']:
                v=score['metrics'][cohort][h];ref=reference[cohort][h]
                ratios.append(v['mean_fov']/ref['mean_fov']);passes.append(v['within_5pct_fov']>=ref['within_5pct_fov']-.02)
        score.update(ratios=ratios,worst_ratio=max(ratios),mean_ratio=float(np.mean(ratios)),meets_adequacy=max(ratios)<=1.15 and all(passes))
    chosen=min(all_scores,key=lambda n:(all_scores[n]['worst_ratio'],all_scores[n]['mean_ratio'],n));score=all_scores[chosen]
    save(OUT/'validation_summary.json',all_scores)
    selected=dict(name=chosen,group=score['group'],members=GROUPS[score['group']],postprocess=score['postprocess'],
                  meets_adequacy=score['meets_adequacy'],worst_ratio=score['worst_ratio'],mean_ratio=score['mean_ratio'],
                  metrics=score['metrics'],protocol_sha256=sha(WORK/'protocol.json'),
                  chosen_without_official_idrid_test_predictions=True)
    save(OUT/'frozen_selection.json',selected)
    folder=ROOT/'retina_centers/models/balanced_centers_v1';folder.mkdir(parents=True,exist_ok=True)
    config=dict(method_version='balanced_centers_v1',group=selected['group'],postprocess=selected['postprocess'],
                weights={name:dict(filename=f'member_{i}.pt',sha256=sha(checkpoint(name))) for i,name in enumerate(selected['members'])},
                training_pool_counts=dict(IDRiD=83,PALM=399) if selected['group']!='original83' else dict(IDRiD=83,PALM=0),
                validation_selection_sha256=sha(OUT/'frozen_selection.json'),protocol_sha256=sha(WORK/'protocol.json'),
                selection_metric='Minimize worst relative meanFOV over two centers and two validation domains',
                validation_meets_adequacy=selected['meets_adequacy'])
    config['config_sha256_without_self']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    for name,value in config['weights'].items():shutil.copy2(checkpoint(name),folder/value['filename'])
    save(folder/'config.json',config);print('FROZEN BALANCED SELECTION',json.dumps(selected,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['train','select']);args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    cache,split,c83,c408=load_base();protocol(cache,split)
    if args.phase=='train':
        for name in ['replay50_a','replay50_b','replay75_a','replay75_b']:train(name,cache,split)
    else:select(cache,split,c83)


if __name__=='__main__':main()
