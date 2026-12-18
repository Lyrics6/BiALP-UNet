"""Image-only inference with the frozen development-selected heatmap ensemble."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,torch
from retina_centers.fused_fovea import FusedHeatmapCenterDetector
from retina_centers.neural_centers import NeuralCenterDetector
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import overlay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--traditional-od',action='store_true',help='Reproduce the previous fixed-traditional-OD ensemble')
    parser.add_argument('--device',choices=['cpu','cuda']);args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4)
    detector=(FusedHeatmapCenterDetector(device=args.device) if args.traditional_od else NeuralCenterDetector(device=args.device))
    if args.output is None:args.output=Path('results/single_heatmap_fusion_v1' if args.traditional_od else 'results/single_neural_centers_v1')
    image=read_image(args.input)
    result,debug=detector.detect(image,return_debug=True);args.output.mkdir(parents=True,exist_ok=True)
    detail=debug['fusion'] if args.traditional_od else debug['neural_localization']
    payload=dict(image_path=str(args.input),method='heatmap_fusion_v1' if args.traditional_od else 'neural_centers_v1',localization=detail,**result.to_dict())
    (args.output/'prediction.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    write_image(args.output/'overlay.jpg',overlay(image,result))
    small=debug['image'];heat=cv2.resize(debug['heatmap'] if args.traditional_od else debug['fovea_heatmap'],small.shape[1::-1]);heat/=max(float(heat.max()),1e-12)
    heat=cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO)
    write_image(args.output/'fovea_heatmap.jpg',cv2.addWeighted(small,.5,heat,.5,0))
    if not args.traditional_od:
        heat=cv2.resize(debug['od_heatmap'],small.shape[1::-1]);heat/=max(float(heat.max()),1e-12)
        heat=cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO)
        write_image(args.output/'od_heatmap.jpg',cv2.addWeighted(small,.5,heat,.5,0))
    print(json.dumps(result.to_dict(),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
