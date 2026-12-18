"""Fit and select broad heatmap regularization on development folds only."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from train_fovea_heatmap import cached_development,CONFIG,WORK,MODEL,save
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.heatmap_anatomy import fit_anatomy,regularize_heatmap
from retina_centers.heatmap_geometry import decode_heatmaps,network_to_original


def main():
    cv2.setNumThreads(1);torch.set_num_threads(4)
    config=json.loads((MODEL/'config.json').read_text(encoding='utf8'))
    assignment=json.loads((WORK/'training_config.json').read_text(encoding='utf8'))
    rows,cache=cached_development();folds=np.asarray(assignment['fold_ids'])
    baseline={r['image_id']:r for r in csv.DictReader((ROOT/'results/development_v3/predictions.csv').open(encoding='utf-8-sig'))}
    offsets=[];geometry=[]
    for r,item in zip(rows,cache):
        a=baseline[r['image_id']];od=np.array([float(a['od_x']),float(a['od_y'])]);radius=float(a['estimated_fov_diameter'])/2
        side=1 if od[0]<item['geometry']['original_size'][0]/2 else -1
        offsets.append((item['original_points'][0]-od)*[side,1]/radius);geometry.append((od,radius))
    offsets=np.asarray(offsets);strengths=[0.,.25,.5,1.];records=[];errors={k:[] for k in strengths}
    for fold in range(5):
        prior=fit_anatomy(offsets[folds!=fold]);indices=np.flatnonzero(folds==fold).tolist()
        model=FoveaHeatmapNet().cuda().eval()
        state=torch.load(WORK/'cv'/f'fold_{fold}'/f'epoch_{config["selected_epoch"]:03d}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['state_dict'])
        for start in range(0,len(indices),6):
            batch_indices=indices[start:start+6]
            batch=torch.from_numpy(np.stack([cache[i]['image'].transpose(2,0,1) for i in batch_indices]).astype(np.float32)/255).cuda()
            with torch.inference_mode(),torch.autocast('cuda'):
                maps=probability_maps(model,batch,flip=config['flip_tta']).cpu().numpy()
            for i,heat in zip(batch_indices,maps):
                item=cache[i];od,radius=geometry[i];record=dict(image_id=item['image_id'],fold=fold,variants={})
                for strength in strengths:
                    corrected=regularize_heatmap(heat[0],item['geometry'],od,radius,prior,strength)
                    p=network_to_original(decode_heatmaps(corrected,config['input_size'])[0],item['geometry'])
                    w,h=item['geometry']['original_size'];p=np.clip(p,[0,0],[w-1,h-1])
                    e=float(np.linalg.norm(p-item['original_points'][0]));errors[strength].append(e)
                    record['variants'][str(strength)]=dict(point=p.tolist(),error_px=e)
                records.append(record)
        print('Development anatomy fold',fold,'complete',flush=True)
        del model;torch.cuda.empty_cache()
    scores=[dict(strength=k,mean_px=float(np.mean(v)),median_px=float(np.median(v)),p90_px=float(np.percentile(v,90)),max_px=float(np.max(v))) for k,v in errors.items()]
    best=min(scores,key=lambda r:r['mean_px'])
    model=dict(prior=fit_anatomy(offsets),strength=best['strength'],training_ids=config['training_ids'],training_split='development',
               base_model_sha256=config['model_sha256'],development_scores=scores,selection='5-fold development mean only',
               research_context='Added after inspecting first neural trial regression tails; parameters and strength selected only on development folds')
    save(ROOT/'retina_centers/models/fovea_heatmap_anatomy_v1/config.json',model)
    save(WORK/'anatomy_oof.json',dict(scores=scores,records=records))
    print('Anatomy development selection',json.dumps(scores),'selected',best['strength'],flush=True)


if __name__=='__main__':main()
