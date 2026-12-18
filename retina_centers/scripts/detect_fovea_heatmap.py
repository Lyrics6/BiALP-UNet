"""Run the trained image-only detector on one image without annotations."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from retina_centers.learned_fovea import HeatmapCenterDetector
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import overlay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,default=Path('results/single_heatmap_v1'))
    parser.add_argument('--device',choices=['cuda','cpu']);parser.add_argument('--anatomy',action='store_true');args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4)
    anatomy_path=Path(__file__).resolve().parents[1]/'retina_centers/models/fovea_heatmap_anatomy_v1/config.json' if args.anatomy else None
    detector=HeatmapCenterDetector(device=args.device,anatomy_path=anatomy_path)
    result,debug=detector.detect(read_image(args.input),return_debug=True)
    args.output.mkdir(parents=True,exist_ok=True)
    payload=dict(image_path=str(args.input),method='heatmap_anatomy_v1' if args.anatomy else 'heatmap_v1',**result.to_dict(),learned_localization=debug['learned_localization'])
    (args.output/'prediction.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    write_image(args.output/'overlay.jpg',overlay(read_image(args.input),result))
    small=debug['image'];response=cv2.resize(debug['fovea_heatmap'],small.shape[1::-1])
    response=response/max(float(response.max()),1e-12)
    heat=cv2.applyColorMap(np.uint8(np.clip(response,0,1)*255),cv2.COLORMAP_TURBO)
    write_image(args.output/'fovea_heatmap.jpg',cv2.addWeighted(small,.5,heat,.5,0))
    print(json.dumps(result.to_dict(),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
