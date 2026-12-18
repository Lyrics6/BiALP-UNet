"""Run the separately fitted best stepwise recipe on one original image."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.stepwise_centers import StepwiseCenterDetector
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import overlay,write_csv
from retina_centers.__main__ import prediction_row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,default=ROOT/'results/single_stepwise_v1')
    parser.add_argument('--device',choices=['cpu','cuda']);args=parser.parse_args();cv2.setNumThreads(2);torch.set_num_threads(4)
    detector=StepwiseCenterDetector(device=args.device);image=read_image(args.input);result,debug=detector.detect(image,return_debug=True)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'prediction.json').write_text(json.dumps(dict(image_path=str(args.input),**result.to_dict(),localization=debug['localization']),ensure_ascii=False,indent=2),encoding='utf8')
    row=prediction_row(args.input.stem,args.input,result);row.update(method_version='stepwise_v1',selected_recipe=detector.config['selected_recipe']);write_csv(args.output/'predictions.csv',[row])
    write_image(args.output/'overlay.jpg',overlay(image,result))
    for key in ['od_heatmap','fovea_heatmap']:
        small=debug['image'];heat=cv2.resize(debug[key],small.shape[1::-1]);heat/=max(float(heat.max()),1e-12)
        heat=cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO);write_image(args.output/(key+'.jpg'),cv2.addWeighted(small,.5,heat,.5,0))
    if 'local_patch' in debug:write_image(args.output/'local_patch.jpg',debug['local_patch'])
    print(json.dumps(result.to_dict(),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
