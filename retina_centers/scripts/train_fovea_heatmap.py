"""Development-only heatmap cross-validation, selection and fixed-length final fit.

No validation-split labels enter training, checkpoint selection or refinement selection.
"""
from pathlib import Path
import argparse,copy,csv,hashlib,json,math,os,random,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TORCH_HOME',str(ROOT/'work/torch_cache'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from retina_centers.detector import read_image
from retina_centers.heatmap_geometry import letterbox,original_to_network,network_to_original,decode_heatmaps
from retina_centers.heatmap_model import FoveaHeatmapNet,heatmap_loss,probability_maps
from retina_centers.fine_localization import refine_fovea

WORK=ROOT/'work/heatmap_v1'
MODEL=ROOT/'retina_centers/models/fovea_heatmap_v1'
CONFIG=dict(input_size=512,heatmap_stride=2,epochs=80,batch_size=6,folds=5,seed=20261204,
            encoder_lr=.0001,decoder_lr=.001,weight_decay=.0001,target_sigma=4.,ema_decay=.98,
            eval_interval=10,architecture='ResNet18_UNet_stride2',pretraining='ImageNet1K_V1',
            channels=['fovea','auxiliary_od'],auxiliary_od_loss_weight=.25)


def save(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def records():
    with (ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='development']
    assert len(rows)==83 and len({r['image_id'] for r in rows})==83
    return rows


def cached_development():
    rows=records();cache=[]
    for row in rows:
        image=read_image(ROOT/'data/idrid'/row['image_path'])
        rgb,geometry=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),CONFIG['input_size'])
        points=np.array([[float(row['fovea_x']),float(row['fovea_y'])],[float(row['od_x']),float(row['od_y'])]])
        cache.append(dict(image=rgb,points=original_to_network(points,geometry).astype(np.float32),
                          original_points=points,geometry=geometry,image_id=row['image_id']))
    return rows,cache


class TrainingImages(Dataset):
    def __init__(self,cache,indices):self.cache=cache;self.indices=list(indices)
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        item=self.cache[self.indices[index]];image=item['image'].copy();points=item['points'].copy();size=image.shape[0]
        # Geometry applies to both landmarks; reject transforms removing a target.
        for _ in range(10):
            angle=np.random.uniform(-12,12);scale=np.random.uniform(.9,1.1)
            matrix=cv2.getRotationMatrix2D(((size-1)/2,(size-1)/2),angle,scale)
            matrix[:,2]+=np.random.uniform(-.035,.035,2)*size
            transformed=np.c_[points,np.ones(len(points))]@matrix.T
            if np.all(transformed>=1) and np.all(transformed<size-1):break
        else:matrix=np.array([[1.,0.,0.],[0.,1.,0.]]);transformed=points
        image=cv2.warpAffine(image,matrix,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        points=transformed.astype(np.float32)
        if np.random.rand()<.5:image=image[:,::-1].copy();points[:,0]=size-1-points[:,0]
        gamma=np.random.uniform(.8,1.25);gain=np.random.uniform(.88,1.12,(1,1,3))
        image=np.clip((image.astype(np.float32)/255)**gamma*gain+np.random.uniform(-.035,.035),0,1)
        if np.random.rand()<.15:image=cv2.GaussianBlur(image,(5,5),np.random.uniform(.3,1.2))
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1),dtype=np.float32)),torch.from_numpy(points)


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)


@torch.inference_mode()
def evaluate(model,cache,indices,device):
    model.eval();output=[]
    for start in range(0,len(indices),6):
        batch=[cache[i] for i in indices[start:start+6]]
        inputs=torch.from_numpy(np.stack([i['image'].transpose(2,0,1) for i in batch]).astype(np.float32)/255).to(device)
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            normal=probability_maps(model,inputs,flip=False)
            mirrored=probability_maps(model,inputs.flip(-1),flip=False).flip(-1)
        for item,a,b in zip(batch,normal.cpu().numpy(),((normal+mirrored)/2).cpu().numpy()):
            variants={}
            for method,maps in [('plain',a),('flip',b)]:
                point=network_to_original(decode_heatmaps(maps,CONFIG['input_size']),item['geometry'])
                w,h=item['geometry']['original_size'];point=np.clip(point,[0,0],[w-1,h-1])
                variants[method]=dict(point=point[0].tolist(),auxiliary_od=point[1].tolist(),
                                      error_px=float(np.linalg.norm(point[0]-item['original_points'][0])))
            output.append(dict(image_id=item['image_id'],variants=variants))
    return output


def fit(cache,train_indices,valid_indices,folder,epochs,seed_value):
    seed(seed_value);folder.mkdir(parents=True,exist_ok=True);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda':raise RuntimeError('CUDA is required for this configured training experiment')
    model=FoveaHeatmapNet(pretrained=True).to(device)
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameter_groups(CONFIG['encoder_lr'],CONFIG['decoder_lr']),weight_decay=CONFIG['weight_decay'])
    def lr_factor(epoch):
        if epoch<3:return (epoch+1)/3
        return .05+.95*.5*(1+math.cos(math.pi*(epoch-3)/max(CONFIG['epochs']-3,1)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    scaler=torch.amp.GradScaler('cuda')
    loader=DataLoader(TrainingImages(cache,train_indices),batch_size=CONFIG['batch_size'],shuffle=True,num_workers=0,pin_memory=True)
    history=[];start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();loss_total=0.;count=0
        for images,points in loader:
            images=images.to(device,non_blocking=True);points=points.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                loss=heatmap_loss(model(images),points,CONFIG['input_size'])
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optimizer);scaler.update()
            with torch.no_grad():
                for a,b in zip(ema.parameters(),model.parameters()):a.lerp_(b,1-CONFIG['ema_decay'])
                for a,b in zip(ema.buffers(),model.buffers()):a.copy_(b)
            loss_total+=float(loss.detach())*len(images);count+=len(images)
        scheduler.step()
        info=dict(epoch=epoch,loss=loss_total/count,elapsed_seconds=time.perf_counter()-start)
        if epoch%CONFIG['eval_interval']==0 or epoch==epochs:
            state={k:v.detach().cpu() for k,v in ema.state_dict().items()}
            torch.save(dict(state_dict=state,epoch=epoch,config=CONFIG),folder/f'epoch_{epoch:03d}.pt')
            if valid_indices:
                predicted=evaluate(ema,cache,valid_indices,device)
                save(folder/f'epoch_{epoch:03d}_predictions.json',predicted)
                for method in ['plain','flip']:info[method+'_mean_px']=float(np.mean([r['variants'][method]['error_px'] for r in predicted]))
            save(folder/'history.json',history+[info])
            print(folder.name,json.dumps(info),flush=True)
        elif epoch%5==0:print(folder.name,'epoch',epoch,'loss',round(info['loss'],4),'seconds',round(info['elapsed_seconds'],1),flush=True)
        history.append(info)
    return ema


def cross_validate(fold_only=None):
    rows,cache=cached_development();seed(CONFIG['seed'])
    order=np.random.default_rng(2026).permutation(len(rows));folds=np.empty(len(rows),int);folds[order]=np.arange(len(rows))%CONFIG['folds']
    save(WORK/'training_config.json',dict(**CONFIG,training_ids=[r['image_id'] for r in rows],
                                        training_split='development',fold_ids=folds.tolist(),
                                        labels_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()))
    for fold in range(CONFIG['folds']):
        if fold_only is not None and fold!=fold_only:continue
        out=WORK/'cv'/f'fold_{fold}'
        if (out/f'epoch_{CONFIG["epochs"]:03d}_predictions.json').exists():
            print('Existing completed fold retained:',fold,flush=True);continue
        train=np.flatnonzero(folds!=fold).tolist();valid=np.flatnonzero(folds==fold).tolist()
        assert not set(train)&set(valid)
        save(out/'split.json',dict(training_ids=[rows[i]['image_id'] for i in train],held_out_ids=[rows[i]['image_id'] for i in valid]))
        fit(cache,train,valid,out,CONFIG['epochs'],CONFIG['seed']+fold)
        torch.cuda.empty_cache()


def select():
    rows=records();expected={r['image_id'] for r in rows};scores=[];all_predictions={}
    for epoch in range(CONFIG['eval_interval'],CONFIG['epochs']+1,CONFIG['eval_interval']):
        combined=[]
        for fold in range(CONFIG['folds']):combined+=json.loads((WORK/'cv'/f'fold_{fold}'/f'epoch_{epoch:03d}_predictions.json').read_text(encoding='utf8'))
        assert len(combined)==83 and {r['image_id'] for r in combined}==expected
        for method in ['plain','flip']:
            errors=[r['variants'][method]['error_px'] for r in combined]
            scores.append(dict(epoch=epoch,augmentation=method,mean_px=float(np.mean(errors)),median_px=float(np.median(errors)),p90_px=float(np.percentile(errors,90))))
            all_predictions[epoch,method]=combined
    best=min(scores,key=lambda r:r['mean_px']);oof=all_predictions[best['epoch'],best['augmentation']]
    by_id={r['image_id']:r for r in rows}
    baseline={r['image_id']:r for r in csv.DictReader((ROOT/'results/development_v3/predictions.csv').open(encoding='utf-8-sig'))}
    errors={blend:[] for blend in [0.,.5,1.]};records_out=[]
    for r in oof:
        name=r['image_id'];row=by_id[name];base=baseline[name]
        point=np.array(r['variants'][best['augmentation']]['point']);truth=np.array([float(row['fovea_x']),float(row['fovea_y'])])
        refined=refine_fovea(read_image(ROOT/'data/idrid'/row['image_path']),point,float(base['estimated_fov_diameter'])/2,blend=1.)
        variants={}
        for blend in errors:
            p=(1-blend)*point+blend*np.asarray(refined['point']);e=float(np.linalg.norm(p-truth));errors[blend].append(e)
            variants[str(blend)]=dict(point=p.tolist(),error_px=e)
        records_out.append(dict(image_id=name,variants=variants,refinement_applied=refined['applied']))
    refinement_scores=[dict(blend=b,mean_px=float(np.mean(e)),median_px=float(np.median(e)),p90_px=float(np.percentile(e,90))) for b,e in errors.items()]
    selected=min(refinement_scores,key=lambda r:r['mean_px'])
    config=dict(**CONFIG,selected_epoch=best['epoch'],flip_tta=best['augmentation']=='flip',refinement_blend=selected['blend'],
                training_ids=[r['image_id'] for r in rows],training_split='development',selection='five-fold development OOF mean; no validation labels',
                epoch_tta_scores=scores,refinement_scores=refinement_scores,selected_oof=selected)
    save(MODEL/'config.json',config);save(WORK/'oof_selected.json',records_out)
    print('Frozen development selection:',json.dumps({k:config[k] for k in ['selected_epoch','flip_tta','refinement_blend','selected_oof']}),flush=True)


def final_fit():
    config=json.loads((MODEL/'config.json').read_text(encoding='utf8'));rows,cache=cached_development()
    assert config['training_ids']==[r['image_id'] for r in rows]
    model=fit(cache,list(range(len(rows))),[],WORK/'final_fit',config['selected_epoch'],CONFIG['seed']+100)
    MODEL.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},config=config),MODEL/'model.pt')
    config['model_sha256']=hashlib.sha256((MODEL/'model.pt').read_bytes()).hexdigest()
    save(MODEL/'config.json',config)
    print('Final 83-image model saved:',MODEL/'model.pt',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['cv','select','fit'])
    parser.add_argument('--fold',type=int,choices=range(5));args=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    if args.phase=='cv':cross_validate(args.fold)
    elif args.phase=='select':select()
    else:final_fit()
