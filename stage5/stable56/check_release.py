"""Verify the frozen project files and optional mask archive without loading models."""
from pathlib import Path
import argparse,hashlib,json,csv
here=Path(__file__).resolve().parent
root=here.parents[1]
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def collect():
    files={root/'basic_fusion/runtime_manifest.json',here/'stable.json',here/'review.json',here/'verification.json',
           here/'per_image.csv',here/'per_lesion.csv',here/'masks.csv',here/'results.json'}
    for folder in [root/'stage5',root/'adaptive_pca_3',root/'unet_stage4']:
        for pattern in ['*.py','*.pt','*.joblib','selection.json','design.json','recipe.json','verifier_selection.json',
                        'limit_selection.json','seed_choice.json','protocol.json','done.json']:
            files.update(p for p in folder.rglob(pattern) if p.is_file() and not set(p.parts).intersection({'cache','patches','training','smoke','data','inference','__pycache__'}))
    files.update((root/'adaptive_pca_3/model').glob('*.npz'))
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(files)}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--masks',action='store_true')
    args=parser.parse_args()
    fp=here/'release_manifest.json'
    if args.seal:
        with fp.open('x',encoding='utf-8') as f:json.dump(collect(),f,ensure_ascii=False,indent=2)
    records=json.loads(fp.read_text(encoding='utf-8'))
    count=0
    if args.masks:
        with (here/'masks.csv').open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                for g in ['native','aligned']:
                    name='stage5/stable56/masks/'+g+'/'+row['id']+'.png'
                    records[name]=row[g+'_sha256']
                    count+=1
        if count!=232:raise ValueError('Incomplete mask list')
    bad=[name for name,sha in records.items() if not (root/name).is_file() or digest(root/name)!=sha]
    if bad:raise ValueError(bad)
    print('Verified files',len(records),'including masks',count)
