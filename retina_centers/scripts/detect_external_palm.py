"""Run the optional external-data model on an image, without loading annotations."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,torch
from retina_centers.external_centers import ExternalCenterDetector
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import overlay,write_csv
from retina_centers.__main__ import prediction_row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results/single_external_palm_v1');parser.add_argument('--device',choices=['cpu','cuda']);args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4);detector=ExternalCenterDetector(device=args.device)
    result,debug=detector.detect(read_image(args.input),return_debug=True);args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'prediction.json').write_text(json.dumps(dict(image_path=str(args.input),**result.to_dict(),localization=debug['localization']),ensure_ascii=False,indent=2),encoding='utf8')
    row=prediction_row(args.input.stem,args.input,result);row.update(method_version='external_palm_v1');write_csv(args.output/'predictions.csv',[row])
    write_image(args.output/'overlay.jpg',overlay(read_image(args.input),result));print(json.dumps(result.to_dict(),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
