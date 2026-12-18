"""Fit the OOF-selected experimental recipe on all408 unique images."""
from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from stepwise_experiment import load,seed,fit,infer_global,save,SETTINGS,WORK,OUTPUT
from retina_centers.heatmap_model import FoveaHeatmapNet
from retina_centers.stepwise_models import VesselCenterNet,LocalFoveaNet
from retina_centers.stepwise_data import GlobalImages,LocalImages
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_anatomy import fit_anatomy,regularize_heatmap
from retina_centers.stepwise_centers import MODEL_DIR


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);plan,cache=load()
    selection=json.loads((OUTPUT/'selection.json').read_text(encoding='utf8'));recipe=selection['selected_recipe']
    if recipe=='small83':
        print('Small-sample control was best; no larger-data deployment model will be presented as an improvement',flush=True);return
    stage='vessel' if recipe in ['vessel','local','local_half'] else 'expanded';indices=list(range(len(cache)));ids=[r['image_id'] for r in cache]
    folder=WORK/'final'/stage;seed_value=SETTINGS['seed']+9000;seed(seed_value)
    model=(VesselCenterNet if stage=='vessel' else FoveaHeatmapNet)(pretrained=True)
    if (folder/'model.pt').exists():model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)['state_dict']);model=model.cuda().eval()
    else:model=fit(model,GlobalImages(cache,indices,stage=='vessel'),folder,seed_value,512,stage,ids)
    maps=infer_global(model,cache,indices,stage=='vessel');ods={i:heatmap_point(maps[i][1],cache[i]['geometry']) for i in indices}
    offsets=[]
    for i,item in enumerate(cache):
        od=ods[i];side=1 if od[0]<item['geometry']['original_size'][0]/2 else -1
        offsets.append((item['original_points'][0]-od)*[side,1]/item['radius'])
    prior=fit_anatomy(offsets);coarse={item['image_id']:heatmap_point(regularize_heatmap(maps[i][0],item['geometry'],ods[i],item['radius'],prior,.5),item['geometry']).tolist() for i,item in enumerate(cache)}
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    torch.save(torch.load(folder/'model.pt',map_location='cpu',weights_only=True),MODEL_DIR/'global_model.pt')
    blend=1. if recipe=='local' else .5 if recipe=='local_half' else 0.
    if blend:
        local=LocalFoveaNet();state={k:v for k,v in model.state_dict().items() if not k.startswith('vessel_branch')}
        state['output.weight']=state['output.weight'][:1];state['output.bias']=state['output.bias'][:1];local.load_state_dict(state)
        local_folder=WORK/'final/local'
        if (local_folder/'model.pt').exists():local.load_state_dict(torch.load(local_folder/'model.pt',map_location='cpu',weights_only=True)['state_dict']);local=local.cuda().eval()
        else:local=fit(local,LocalImages(cache,indices,coarse),local_folder,SETTINGS['seed']+10000,384,'local',ids)
        torch.save(torch.load(local_folder/'model.pt',map_location='cpu',weights_only=True),MODEL_DIR/'local_model.pt')
    names=['global_model.pt']+(['local_model.pt'] if blend else [])
    config=dict(method_version='stepwise_v1',selected_recipe=recipe,global_stage=stage,local_blend=blend,local_half_radius=.4,
                prior=prior,prior_strength=.5,training_ids=ids,training_count=len(ids),settings=SETTINGS,
                weight_sha256={n:hashlib.sha256((MODEL_DIR/n).read_bytes()).hexdigest() for n in names},
                oof_selection=selection,training_scope='All408 canonical unique IDRiD images; no independent external evaluation',
                evaluation_warning='OOF report is experimental, cohort previously reviewed; final model outputs on these408 are training-fit outputs')
    config['config_sha256_without_self']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    save(MODEL_DIR/'config.json',config);print('Selected final model fitted:',recipe,MODEL_DIR,flush=True)


if __name__=='__main__':main()
