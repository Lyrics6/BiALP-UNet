"""Internal development helper: never selects validation samples."""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageDraw
from retina_centers.detector import CenterDetector, read_image


def main():
    cv2.setNumThreads(2)
    rows = list(csv.DictReader(Path('data/idrid/annotations.csv').open(encoding='utf-8-sig')))
    rows = [r for r in rows if r['split'] == 'development']
    detector = CenterDetector()
    tiles = []
    errors = []
    start = time.perf_counter()
    for i, row in enumerate(rows):
        im = read_image(Path('data/idrid') / row['image_path'])
        result = detector.detect(im)
        od = np.array([float(row['od_x']), float(row['od_y'])])
        fv = np.array([float(row['fovea_x']), float(row['fovea_y'])])
        eod = np.linalg.norm(od - result.od_center)
        efv = np.linalg.norm(fv - result.fovea_center)
        errors.append([row['image_id'], float(eod), float(efv), result.to_dict()])
        thumb = cv2.resize(im, (384, 255))
        for point, color, true in [(result.od_center,(0,255,255),False), (result.fovea_center,(255,255,0),False), (od,(0,255,0),True), (fv,(0,255,0),True)]:
            p = (round(point[0]*384/im.shape[1]), round(point[1]*255/im.shape[0]))
            cv2.drawMarker(thumb,p,color,cv2.MARKER_CROSS if true else cv2.MARKER_TILTED_CROSS,12,1)
        tile=Image.new('RGB',(384,282),'white');tile.paste(Image.fromarray(cv2.cvtColor(thumb,cv2.COLOR_BGR2RGB)))
        ImageDraw.Draw(tile).text((8,260),f"{row['image_id']} OD {eod:.0f} FV {efv:.0f}px",fill='black')
        tiles.append(tile)
    Path('work').mkdir(exist_ok=True)
    Path('work/development.json').write_text(json.dumps(errors,indent=2),encoding='utf8')
    for part in range((len(tiles)+23)//24):
        sheet=Image.new('RGB',(384*4,282*6),'white')
        for j,tile in enumerate(tiles[part*24:(part+1)*24]):sheet.paste(tile,((j%4)*384,(j//4)*282))
        sheet.save(f'work/development_{part+1}.jpg')
    a=np.array([[r[1],r[2]] for r in errors]);print('N',len(rows),'mean',a.mean(axis=0),'median',np.median(a,axis=0),'p90',np.percentile(a,90,axis=0),'sec',time.perf_counter()-start)
    print('worst',sorted([(r[0],round(r[1]),round(r[2])) for r in errors],key=lambda r:r[2],reverse=True)[:20])


if __name__=='__main__':main()
