"""Repeatable native-cascade rotation smoke check, not a pose benchmark."""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from helper import ROOT,read_image,write_image
from maskdetection import MaskDetector
from detectors import rotated_view
from utils import draw_overlay

analyzer = MaskDetector()
rows,thumbs = [],[]
for file in ['Dataset/withoutmask/without_mask_100_count_1.jpg',
             'Dataset/withmask/with_mask_76_count_1.jpg']:
    image = read_image(ROOT/file)
    image = cv2.resize(image,(320,round(image.shape[0]*320/image.shape[1])))
    for angle in (0,15,-15,30,-30,45,-45):
        rotated,_ = rotated_view(image,angle)
        start = time.perf_counter()
        found = analyzer.detect(rotated)
        rows.append(dict(file=file,angle=angle,ms=round((time.perf_counter()-start)*1000,2),
            faces=[dict(box=r.box,source=r.source,mask=r.mask,glasses=r.glasses,
                        scan_angle=r.angle) for r in found]))
        overlay = draw_overlay(rotated.copy(),[r.box for r in found],'lbp',None,found)
        tile = np.full((250,240,3),240,np.uint8)
        scale = min(240/overlay.shape[1],225/overlay.shape[0])
        small = cv2.resize(overlay,(round(overlay.shape[1]*scale),round(overlay.shape[0]*scale)))
        tile[:small.shape[0],:small.shape[1]] = small
        cv2.putText(tile,f'{Path(file).parent.name} {angle}: {len(found)}',(3,244),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        thumbs.append(tile)
        print(Path(file).parent.name,angle,len(found),[r.mask for r in found],flush=True)
(ROOT/'artifacts/rotation_results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
write_image(ROOT/'artifacts/rotation_results.jpg',
            np.vstack([np.hstack(thumbs[i:i+7]) for i in (0,7)]))
print('Average analysis ms',sum(r['ms'] for r in rows)/len(rows))
