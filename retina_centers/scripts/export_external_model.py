"""Freeze the full408-track candidate chosen on PALM Validation."""
from pathlib import Path
import hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
from external_palm_experiment import WORK,OUT,sha
from prepare_external_palm import save


def main():
    selection=json.loads((OUT/'frozen_selection.json').read_text(encoding='utf8'))
    recipe=selection['selected_on_validation']['408'];assert recipe=='mixed408','Review different selected source explicitly'
    source=WORK/'models/mixed_full/model.pt';folder=ROOT/'retina_centers/models/external_palm_v1';folder.mkdir(parents=True,exist_ok=True)
    prior=json.loads((ROOT/'retina_centers/models/stepwise_v1/config.json').read_text(encoding='utf8'))['prior']
    provenance=json.loads((WORK/'models/mixed_full/provenance.json').read_text(encoding='utf8'))
    config=dict(method_version='external_palm_v1',recipe=recipe,weight_sha256=sha(source),prior=prior,
                prior_strength=selection['prior_strength'][recipe],training_protocol_sha256=sha(WORK/'protocol.json'),
                selection_sha256=sha(OUT/'frozen_selection.json'),training_pool_counts=dict(IDRiD=408,PALM=399),
                fine_tune_unique_sampled_counts={src:len({n for n in provenance['sampled_ids'] if n.startswith(prefix)}) for src,prefix in [('IDRiD','IDRiD_'),('PALM','PALM_')]},
                target='External generalization candidate selected using deduplicated PALM Validation, not an improvement claim on IDRiD',
                source='https://doi.org/10.6084/m9.figshare.21299148.v1')
    config['config_sha256_without_self']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    shutil.copy2(source,folder/'model.pt');save(folder/'config.json',config)
    save(folder/'provenance.json',provenance);print(json.dumps(config,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
