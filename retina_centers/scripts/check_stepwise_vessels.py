"""Input ablation on held-out images: aligned, zero and mismatched vessel maps."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from stepwise_experiment import load,WORK,OUTPUT,save,SETTINGS
from retina_centers.stepwise_models import VesselCenterNet
from retina_centers.heatmap_model import probability_maps
from retina_centers.heatmap_anatomy import regularize_heatmap
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.reporting import write_csv,error_statistics


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);plan,cache=load();records=[]
    for fold in range(5):
        folder=WORK/'vessel'/f'fold_{fold}';state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        model=VesselCenterNet().cuda().eval();model.load_state_dict(state['state_dict'])
        prior=json.loads((folder/'prior.json').read_text(encoding='utf8'));ids=plan['partitions'][fold]['held_out']
        mismatched={i:ids[(j+1)%len(ids)] for j,i in enumerate(ids)}
        for kind in ['aligned','zero','shuffled']:
            for start in range(0,len(ids),8):
                block=ids[start:start+8];images=[]
                for i in block:
                    rgb=cache[i]['image'].astype(np.float32)/255
                    vessels=(np.zeros_like(cache[i]['vessels']) if kind=='zero' else cache[mismatched[i] if kind=='shuffled' else i]['vessels']).astype(np.float32)
                    images.append(np.concatenate([rgb,vessels],-1).transpose(2,0,1))
                with torch.inference_mode(),torch.autocast('cuda'):
                    maps=probability_maps(model,torch.from_numpy(np.stack(images)).cuda(),flip=True).cpu().numpy()
                for i,heat in zip(block,maps):
                    item=cache[i];od=heatmap_point(heat[1],item['geometry'])
                    fovea=heatmap_point(regularize_heatmap(heat[0],item['geometry'],od,item['radius'],prior,.5),item['geometry'])
                    error=float(np.linalg.norm(fovea-item['original_points'][0]));r=item['radius'];w,h=item['geometry']['original_size']
                    records.append(dict(image_id=item['image_id'],fold=fold,condition=kind,status='ok',od_x=od[0],od_y=od[1],fovea_x=fovea[0],fovea_y=fovea[1],
                                        fovea_error_px=error,fovea_error_fov=error/(2*r),fovea_error_diagonal=error/np.hypot(w,h)))
        del model;torch.cuda.empty_cache();print('Vessel input controls fold',fold,'complete',flush=True)
    scores={kind:error_statistics([r for r in records if r['condition']==kind],'fovea') for kind in ['aligned','zero','shuffled']}
    save(OUTPUT/'vessel_input_controls.json',dict(samples=408,conditions=scores,
         note='Same trained vessel models and identical held-out batches; input-only diagnostic, no retraining; zero/mismatched inputs are distribution shifts'))
    write_csv(OUTPUT/'vessel_input_controls.csv',records);print(json.dumps(scores,indent=2),flush=True)


if __name__=='__main__':main()
