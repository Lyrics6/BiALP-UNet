"""Apply the development-selected regional rule to a new raw fundus photograph."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
sys.path.insert(0,str(ROOT))
import experiment as ex


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'new_predictions')
    parser.add_argument('--method',choices=ex.RULE_NAMES,default=None)
    args=parser.parse_args()
    lock=ex.read(ROOT/'selection_lock.json')
    assert lock['experiment_code_sha256']==ex.digest(ROOT/'experiment.py')
    ex.verify_frozen()
    source=args.image.resolve();source_sha=ex.digest(source)
    name='new_'+source_sha[:14]
    output=args.output.resolve()/name
    output.mkdir(parents=True,exist_ok=True)
    manifest=output/'manifest.json'
    row=dict(image_id=name,role='new_image',source_dataset='unlabelled_input',label=None,
             image_path=str(source),sha256=source_sha,prepared_root=str(output/'prepared_v6'),
             preparation_manifest=str(manifest))
    value=dict(version='new_image_frozen_region_fusion',rows=[row])
    if manifest.exists():
        assert ex.read(manifest)==value
    else:
        ex.dump(manifest,value)
    prep=ex.module('region_newimage_prepare',PROJECT/'lesion_extension/prepare_parallel.py')
    prep.initialize(str(output/'prepared_v6'),ex.digest(manifest))
    print('PREPARE',prep.prepare(row),flush=True)
    prep.ENGINE=None;gc.collect()
    ex.ROOT=output
    ex.initialize()
    print('BRANCHES',ex.cache_one(row),flush=True)
    masks,a,meta=ex.branch_masks(row)
    chosen=args.method or lock['selected']
    selected=masks[chosen]
    for method in dict.fromkeys(['baseline',chosen]):
        Image.fromarray(np.uint8(masks[method])*255).save(output/(method+'_mask_canvas.png'))
    with Image.open(source) as im:
        original=np.asarray(im.convert('RGB')).copy()
    inverse=np.linalg.inv(a['matrix'])
    restored=ex.PREPROCESS.warp(Image.fromarray(np.uint8(selected)*255),inverse,
                               (original.shape[1],original.shape[0]),True)
    mask=np.asarray(restored)>0
    Image.fromarray(np.uint8(mask)*255).save(output/'mask_original.png')
    overlay=original.copy();overlay[mask]=np.uint8(.35*overlay[mask]+.65*np.array([255,45,60]))
    Image.fromarray(overlay).save(output/'overlay_original.jpg',quality=94)
    preview=Image.fromarray(overlay);preview.thumbnail((1200,900));preview.save(output/'preview.jpg',quality=91)
    result=dict(image_path=str(source),source_sha256=source_sha,selected=chosen,
                development_selected=lock['selected'],selection_lock_sha256=ex.digest(ROOT/'selection_lock.json'),
                mask_canvas_pixels=int(selected.sum()),mask_original_pixels=int(mask.sum()),
                inference_uses_no_lesion_labels=True,new_weights_trained=False,
                basic_version='basic_v6_frozen_20261212',branch_identity=meta['identity'],
                center_review_reasons=meta['center_review_reasons'],
                original_to_canvas=a['matrix'].tolist(),
                interpretation='Lesion location candidates; not disease labels or disease probabilities')
    ex.dump(output/'result.json',result)
    print('DONE',str(output),flush=True)


if __name__=='__main__':
    main()
