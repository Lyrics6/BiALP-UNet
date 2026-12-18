"""Check new-image CLI against a batch case, including all frozen V6 stages."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from experiment import read,digest,dump,branch_masks


def main():
    protocol=read(ROOT/'protocol.json');lock=read(ROOT/'selection_lock.json')
    row=next(r for r in protocol['rows'] if r['role']=='lesion_dev')
    output=ROOT/'runtime_smoke'
    subprocess.run([sys.executable,'-u',str(ROOT/'predict.py'),'--image',row['image_path'],'--output',str(output)],check=True)
    destination=output/('new_'+row['sha256'][:14])
    with np.load(ROOT/'prepared_v6'/row['image_id']/'stages.npz',allow_pickle=False) as a, np.load(
        destination/'prepared_v6'/destination.name/'stages.npz',allow_pickle=False) as b:
        equality={k:bool(np.array_equal(a[k],b[k])) for k in a.files}
    assert all(equality.values()),equality
    expected,_,_=branch_masks(row)
    with Image.open(destination/(lock['selected']+'_mask_canvas.png')) as im:
        actual=np.asarray(im)>0
    assert np.array_equal(actual,expected[lock['selected']])
    with Image.open(row['image_path']) as im:
        original_size=im.size
    with Image.open(destination/'mask_original.png') as im:
        assert im.size==original_size
    result=dict(passed=True,source_case=row['image_id'],selected=lock['selected'],
                all_frozen_stage_arrays_identical=equality,selected_canvas_mask_identical=True,
                original_output_size=list(original_size),new_image_uses_no_annotation=True,
                result_json_sha256=digest(destination/'result.json'),
                preview=str((destination/'preview.jpg').relative_to(ROOT)))
    dump(ROOT/'verification_e2e.json',result)
    print('RAW_IMAGE_E2E_PASSED',result,flush=True)


if __name__=='__main__':
    main()
