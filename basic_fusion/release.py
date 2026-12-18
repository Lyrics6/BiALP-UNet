"""Pin the online (image-only) dependencies independently from historical data."""
from pipeline import HOME,BASE,STAGES,CF,BASIC,RC,VERSION,sha,lock
MANIFEST=HOME/'runtime_manifest.json'

def files(folder,names):
    return [folder/name for name in names.split()]

def hashes(paths):
    return {p.relative_to(BASE).as_posix():sha(p) for p in sorted(paths)}

def main():
    src=RC/'retina_centers'
    basic=files(HOME,'pipeline.py upstream_adapter.py')+files(BASIC,'frozen_manifest.json')
    basic+=files(STAGES,'views.py common.py quality.py quality_reference.json')
    basic+=files(CF,'fusion.py evidence.py opinions.py anatomy.py reference.json anatomy.npz')
    basic+=list(src.glob('*.py'))
    for name in ['submission_centers_v1','external_palm_v1','balanced_centers_v1']:
        basic.extend(p for p in (src/'models'/name).iterdir() if p.suffix in ('.pt','.json'))
    pca=files(HOME,'stages.py prepare.py calibration.py')
    pca+=files(STAGES,'calibration.json noise.npz conservative.json background.py conservative.py calibrate.py design_ready.json')
    pca+=files(BASE/'lesion_fov_demo','adaptive.py patch_basis.npz')
    pca+=files(BASE/'lesion_extension','methods.py candidates/normal_pca.py candidates/paper3/model.py models_round1/normal_pca/model.npz models_round1/normal_pca/fit.json')
    stamp=dict(version=VERSION,default='full',basic=hashes(basic),pca=hashes(pca))
    lock(MANIFEST,stamp)
    print(sha(MANIFEST),len(stamp['basic']),len(stamp['pca']))
if __name__=='__main__':main()
