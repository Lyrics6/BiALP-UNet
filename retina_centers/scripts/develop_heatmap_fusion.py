"""Train an independent seed and choose complementary fusion on development OOF."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from train_fovea_heatmap import cached_development,fit,CONFIG,save
from retina_centers.detector import read_image
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.heatmap_geometry import letterbox
from retina_centers.heatmap_anatomy import fit_anatomy,regularize_heatmap
from retina_centers.heatmap_fusion import GROUPS,RECIPES,align_heatmap,heatmap_point,combine_point

WORK=ROOT/'work/heatmap_fusion_v1';OUT=ROOT/'retina_centers/models/fovea_heatmap_fusion_v1'
BASE=ROOT/'retina_centers/models/fovea_heatmap_v1'
SEED=20261205+1000


def setup():
    rows,cache=cached_development()
    old=json.loads((ROOT/'work/heatmap_v1/training_config.json').read_text(encoding='utf8'))
    assert [r['image_id'] for r in rows]==old['training_ids']
    folds=np.asarray(old['fold_ids'])
    base=json.loads((BASE/'config.json').read_text(encoding='utf8'))
    return rows,cache,folds,base


def train():
    rows,cache,folds,base=setup()
    save(WORK/'plan.json',dict(training_ids=base['training_ids'],epochs=base['selected_epoch'],seed=SEED,
                              groups=GROUPS,recipes=RECIPES,selection='lowest mean; within 0.5px select lower p90',
                              evaluation='Frozen development OOF selection before regression; no additional data'))
    for fold in range(5):
        folder=WORK/'cv'/f'fold_{fold}'
        if (folder/f'epoch_{base["selected_epoch"]:03d}.pt').exists():continue
        tr=np.flatnonzero(folds!=fold).tolist();va=np.flatnonzero(folds==fold).tolist()
        save(folder/'split.json',dict(training_ids=[rows[i]['image_id'] for i in tr],held_out_ids=[rows[i]['image_id'] for i in va]))
        fit(cache,tr,va,folder,base['selected_epoch'],SEED+fold);torch.cuda.empty_cache()


def stats(errors):
    a=np.asarray(errors)
    return dict(mean_px=float(a.mean()),median_px=float(np.median(a)),p90_px=float(np.percentile(a,90)),max_px=float(a.max()))


def choose(rows):
    best=min(r['mean_px'] for r in rows)
    return min([r for r in rows if r['mean_px']<=best+.5],key=lambda r:(r['p90_px'],r['mean_px']))


def select():
    rows,cache,folds,base=setup();epoch=base['selected_epoch']
    baselines={r['image_id']:r for r in csv.DictReader((ROOT/'results/development_v3/predictions.csv').open(encoding='utf-8-sig'))}
    traditional_records=json.loads((ROOT/'results/combination_123/development_oof.json').read_text(encoding='utf8'))['records']
    traditional={r['image_id']:r['variants']['triple_direct']['point'] for r in traditional_records}
    views=[];geometries=[];offsets=[]
    for r,item in zip(rows,cache):
        image=read_image(ROOT/'data/idrid'/r['image_path']);image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        big,big_geo=letterbox(image,640);views.append((item['image'],big,item['geometry'],big_geo))
        a=baselines[r['image_id']];od=np.array([float(a['od_x']),float(a['od_y'])]);radius=float(a['estimated_fov_diameter'])/2
        side=1 if od[0]<image.shape[1]/2 else -1
        offsets.append((item['original_points'][0]-od)*[side,1]/radius);geometries.append((od,radius))
    offsets=np.asarray(offsets);records=[];errors={k:[] for k in GROUPS}
    for fold in range(5):
        models={}
        for name,folder in [('a',ROOT/'work/heatmap_v1'),('b',WORK)]:
            m=FoveaHeatmapNet().cuda().eval();state=torch.load(folder/'cv'/f'fold_{fold}'/f'epoch_{epoch:03d}.pt',map_location='cpu',weights_only=True)
            m.load_state_dict(state['state_dict']);models[name]=m
        prior=fit_anatomy(offsets[folds!=fold]);indices=np.flatnonzero(folds==fold).tolist()
        for start in range(0,len(indices),6):
            ids=indices[start:start+6];predicted={}
            for name in ['a','b']:
                for size,flip in [(512,False),(512,True),(640,False)]:
                    batch=torch.from_numpy(np.stack([views[i][0 if size==512 else 1] for i in ids]).transpose(0,3,1,2).astype(np.float32)/255).cuda()
                    with torch.inference_mode(),torch.autocast('cuda'):
                        maps=probability_maps(models[name],batch.flip(-1) if flip else batch)[:,0]
                    if flip:maps=maps.flip(-1)
                    predicted[name,size,flip]=maps.cpu().numpy()
            for j,i in enumerate(ids):
                item=cache[i];od,radius=geometries[i];geo=item['geometry'];maps={}
                for key,value in predicted.items():
                    maps[key]=align_heatmap(value[j],views[i][2 if key[1]==512 else 3],geo)
                record=dict(image_id=item['image_id'],fold=fold,groups={})
                for group,members in GROUPS.items():
                    fused=np.mean([maps[tuple(k)] for k in members],axis=0)
                    fused=regularize_heatmap(fused,geo,od,radius,prior,1.)
                    point=heatmap_point(fused,geo)
                    member_points=[heatmap_point(regularize_heatmap(maps[tuple(k)],geo,od,radius,prior,1.),geo).tolist() for k in members]
                    error=float(np.linalg.norm(point-item['original_points'][0]));errors[group].append(error)
                    record['groups'][group]=dict(point=point.tolist(),member_points=member_points,error_px=error)
                records.append(record)
        print('Fusion OOF inference fold',fold,'complete',flush=True)
        del models;torch.cuda.empty_cache()
    scores=[dict(group=k,**stats(v)) for k,v in errors.items()];selected=choose(scores);group=selected['group']
    by_id={r['image_id']:i for i,r in enumerate(rows)};recipe_errors={r['name']:[] for r in RECIPES}
    for record in records:
        i=by_id[record['image_id']];selected_point=record['groups'][group];od,radius=geometries[i]
        record['recipes']={}
        for recipe in RECIPES:
            point,detail=combine_point(selected_point['point'],traditional[record['image_id']],radius,selected_point['member_points'],recipe)
            error=float(np.linalg.norm(point-cache[i]['original_points'][0]));recipe_errors[recipe['name']].append(error)
            record['recipes'][recipe['name']]=dict(point=point.tolist(),error_px=error,**detail)
    recipe_scores=[dict(recipe=k,**stats(v)) for k,v in recipe_errors.items()];recipe_selected=choose(recipe_scores)
    config=dict(group=group,members=GROUPS[group],point_recipe=next(r for r in RECIPES if r['name']==recipe_selected['recipe']),
                training_ids=base['training_ids'],training_split='development',epoch=epoch,seed_b=SEED,
                prior=fit_anatomy(offsets),prior_strength=1.,selection='lowest mean; within 0.5px lower p90',
                group_scores=scores,recipe_scores=recipe_scores,selected_oof=recipe_selected,
                base_model_sha256=base['model_sha256'])
    save(OUT/'config.json',config);save(WORK/'oof.json',records)
    print('Group scores:',json.dumps(scores),flush=True);print('Recipe scores:',json.dumps(recipe_scores),flush=True)
    print('SELECTED',group,config['point_recipe'],recipe_selected,flush=True)


def final_fit():
    rows,cache,folds,base=setup();config=json.loads((OUT/'config.json').read_text(encoding='utf8'))
    config.pop('config_sha256_without_self',None)
    config.pop('model_b_sha256',None)
    if any(m[0]=='b' for m in config['members']):
        model=fit(cache,list(range(83)),[],WORK/'final_b',base['selected_epoch'],SEED+100)
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},config=config),OUT/'model_b.pt')
        config['model_b_sha256']=hashlib.sha256((OUT/'model_b.pt').read_bytes()).hexdigest()
    config['config_sha256_without_self']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    save(OUT/'config.json',config);print('Final fusion configuration frozen',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['train','select','fit']);args=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    {'train':train,'select':select,'fit':final_fit}[args.phase]()
