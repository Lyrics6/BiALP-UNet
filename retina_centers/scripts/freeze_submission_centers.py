"""Copy exact selected weights into a new frozen combined-model directory."""
from pathlib import Path
import hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
from prepare_external_palm import save


def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()


def main():
    target=ROOT/'retina_centers/models/submission_centers_v1';target.mkdir(exist_ok=True)
    sources=dict(od_a=ROOT/'work/external_palm_v1/models/control_a/model.pt',od_b=ROOT/'work/external_palm_v1/models/control_b/model.pt',
                 fovea=ROOT/'retina_centers/models/stepwise_v1/global_model.pt')
    prior=json.loads((ROOT/'retina_centers/models/stepwise_v1/config.json').read_text(encoding='utf8'))
    original=json.loads((ROOT/'retina_centers/models/neural_centers_v1/config.json').read_text(encoding='utf8'))
    config=dict(method_version='submission_centers_v1',input_size=512,horizontal_flip_tta=True,
                weights={k:dict(filename=k+'.pt',sha256=sha(p)) for k,p in sources.items()},
                od_method='Average of source-only continued A/B OD heatmaps; no PALM in these checkpoints',
                fovea_method='Retain full408 RGB fovea network, its own OD anchor and its original prior',
                fovea_prior=prior['prior'],fovea_prior_strength=prior['prior_strength'],
                od_training_pool_ids=original['training_ids'],fovea_training_pool_ids=prior['training_ids'],
                evaluation='Re-run on all413 teacher files; no OOF replacement; reference comparison on training-pool images, not independent testing',
                fov='Image-only field mask bbox short side; same as retained methods',
                coordinates='Original-image zero-based float x,y; original manual labels unmodified')
    config['config_sha256_without_self']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    path=target/'config.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==config,'Frozen submission config drift'
    for k,p in sources.items():
        dst=target/config['weights'][k]['filename']
        if dst.exists():assert sha(dst)==sha(p)
        else:shutil.copy2(p,dst)
    save(path,config);print('Frozen combined weights',json.dumps({k:v['sha256'] for k,v in config['weights'].items()}))


if __name__=='__main__':main()
