from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
from detector import *
import hashlib, json, xml.etree.ElementTree as ET, joblib,sys
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
root=Path(sys.argv[1] if len(sys.argv)>1 else ROOT/'dataset')
gt={}; seen=set(); excluded=0;dup=0
for path in sorted((root/'annotations').glob('*.xml')):
    objs=ET.parse(path).findall('object')
    if any(o.findtext('name') not in names for o in objs):
        excluded+=1;continue
    key=path.stem
    raw=(root/'images'/(key+'.png')).read_bytes()
    h=hashlib.sha256(raw).digest()
    if h in seen:dup+=1;continue
    seen.add(h)
    gt[key]=[([int(o.findtext('bndbox/'+v)) for v in ('xmin','ymin','xmax','ymax')],names.index(o.findtext('name'))) for o in objs]
print('excluded,duplicates',excluded,dup)
def split(keys,size):
    return train_test_split(keys,test_size=size,random_state=42,stratify=[str(sorted(set(c for b,c in gt[k]))) for k in keys])
train,rest=split(list(gt),.30)
val,test=split(rest,.5)
groups=dict(train=train,val=val,test=test)
for name,keys in groups.items():
    print(name,len(keys),np.bincount([c for k in keys for b,c in gt[k]]))
json.dump(dict(groups=groups,gt=gt),open((ROOT/'dataset/splits/split.json'),'w'))
def read(k):
    return read_image(root / 'images' / (k + '.png'))
X=[];Y=[]
net = create_face_detector()
offsets = []
for k in train:
    a=read(k)
    samples = list(gt[k])
    # Estimate the typical shift from a YuNet face to the annotated mask-status box.
    # Crop the original face for classification; adjust only the reported coordinates.
    truth = np.array([box for box, _ in gt[k]]).reshape(-1, 4)
    for box, _ in face_candidates(a, net):
        if not len(truth):
            break
        size = np.subtract(box[2:], box[:2])
        top_left = np.maximum(truth[:, :2], box[:2])
        bottom_right = np.minimum(truth[:, 2:], box[2:])
        intersection = np.maximum(0, bottom_right - top_left).prod(axis=1)
        union = size.prod() + (truth[:, 2:] - truth[:, :2]).prod(axis=1) - intersection
        overlaps = intersection / union
        best = overlaps.argmax()
        if overlaps[best] >= 0.45:
            offsets.append((truth[best] - box) / np.tile(size, 2))
        if overlaps[best] >= 0.5:
            samples.append((box, gt[k][best][1]))
    for (x,y,r,u),c in samples:
        patch=a[max(0,y):u,max(0,x):r]
        for p in [patch,cv.flip(patch,1)]:
            X.append(feature(p));Y.append(c)
classifier = ExtraTreesClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=4)
model = {
    'classifier': classifier.fit(X, Y),
    'box_offsets': np.median(offsets, axis=0) if offsets else np.zeros(4),
    'class_score_power': 0.25,
}
joblib.dump(model,(ROOT/'models/mask.joblib'),compress=3)
print('trained')
pred={k:detect(read(k),model,net) for k in val+test}
json.dump(pred,open((ROOT/'results/pred.json'),'w'))
import evaluate
