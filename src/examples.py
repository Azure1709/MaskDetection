from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from detector import *
import json,joblib,sys
model=joblib.load((ROOT/'models/mask.joblib'))
metrics=json.loads((ROOT/'results/metrics.json').read_text())
thresholds=metrics.get('class_thresholds', [metrics['threshold']] * 2)
output = ROOT / 'results/predictions'
def save_jpg(name, image):
    ok, data = cv.imencode('.jpg', image)
    if not ok:
        raise ValueError(f"Cannot encode image: {name}")
    (output / name).write_bytes(data.tobytes())

a=read_image(ROOT/'samples/astronaut.png')
rows=detect(a,model)
print(rows)
save_jpg('external.jpg',draw(a,filter_detections(rows, thresholds)))
data=json.load(open((ROOT/'dataset/splits/split.json')))
pred=json.load(open((ROOT/'results/pred.json')))
for key in (sys.argv[1:] or ['114','244']):
    k='maksssksksss'+key
    assert k in data['groups']['test']
    a=read_image(ROOT/'dataset/images'/(k+'.png'))
    save_jpg(key+'-gt.jpg',draw(a,[(b,c,None) for b,c in data['gt'][k]]))
    save_jpg(key+'-pred.jpg',draw(a,filter_detections(pred[k], thresholds)))
