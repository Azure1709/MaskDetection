from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import cv2 as cv
import numpy as np
names=['with_mask','without_mask']
cv.setNumThreads(1)
hog=cv.HOGDescriptor((48,48),(16,16),(8,8),(8,8),9)

def read_image(path):
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image

def filter_detections(rows, thresholds):
    return [row for row in rows if row[2] >= thresholds[row[1]]]
def feature(im):
    a=cv.resize(im,(48,48))
    lab=cv.cvtColor(a,cv.COLOR_BGR2LAB).astype('float32')
    cells=lab.reshape(6,8,6,8,3)
    return np.r_[cells.mean((1,3)).ravel(),cells.std((1,3)).ravel(),
                 (lab[24:].mean((0,1))-lab[:24].mean((0,1))),hog.compute(a).ravel()]

def create_face_detector():
    # Let pathlib handle Unicode paths on Windows; OpenCV only receives model bytes.
    model_bytes = (ROOT / 'models' / 'yunet.onnx').read_bytes()
    return cv.FaceDetectorYN.create('onnx', model_bytes, b'', (960, 960), 0.4, 0.35)

def face_candidates(im, net, long_edge=960):
    h,w=im.shape[:2]
    scale=long_edge/max(h,w)
    a=cv.resize(im,(max(1, round(w*scale)), max(1, round(h*scale))))
    net.setInputSize(a.shape[1::-1])
    faces=net.detect(a)[1]
    if faces is None:return
    for f in faces:
        x,y,b,d=f[:4]/scale
        l,t,r,u=np.clip(np.rint([x,y,x+b,y+d]),0,[w,h,w,h]).astype(int).tolist()
        if r<=l or u<=t:continue
        yield [l,t,r,u], float(f[-1])

def detect(im, model, net=None):
    if net is None:
        net = create_face_detector()
    candidates = [candidate for size in (960, 640, 480) for candidate in face_candidates(im, net, size)]
    if not candidates:
        return []
    rectangles = [(l, t, r-l, u-t) for (l,t,r,u), _ in candidates]
    keep = cv.dnn.NMSBoxes(rectangles, [s for _, s in candidates], 0., 0.30)
    # Older saved models are plain classifiers and use unadjusted YuNet boxes.
    bundle = model if isinstance(model, dict) else {'classifier': model}
    classifier = bundle['classifier']
    offsets = bundle.get('box_offsets', np.zeros(4))
    class_score_power = bundle.get('class_score_power', 1.0)
    height, width = im.shape[:2]
    boxes, scores, features = [], [], []
    for index in keep:
        box, face_score = candidates[index]
        l,t,r,u = box
        size = np.array([r-l, u-t, r-l, u-t])
        adjusted = np.clip(np.rint(box + size * offsets), 0, [width,height,width,height]).astype(int)
        if adjusted[2] <= adjusted[0] or adjusted[3] <= adjusted[1]:
            adjusted = box
        x, y, right, bottom = adjusted
        features.extend([feature(im[t:u, l:r]), feature(im[y:bottom, x:right])])
        boxes.append(list(map(int, adjusted)))
        scores.append(face_score)
    # Average the original face and the mask-oriented crop before selecting a class.
    probabilities = classifier.predict_proba(features).reshape(len(boxes), 2, -1).mean(axis=1)
    rows = []
    for box, face_score, probs in zip(boxes, scores, probabilities):
        label = int(np.argmax(probs))
        rows.append((box, label, float(face_score * probs[label] ** class_score_power)))
    return rows

def draw(im,rows):
    a=im.copy()
    labels = []
    for b,c,s in rows:
        x,y,r,u=b; color=[(105,220,50),(0,140,255)][c]
        cv.rectangle(a,(x,y),(r,u),color,2)
        label=names[c]+(' %.2f'%s if s is not None else '')
        k=max(.36,min(.76,a.shape[1]/1200))
        (w,h),_=cv.getTextSize(label,0,k,1)
        x=max(0,min(x,a.shape[1]-w-5))
        above = y - 4
        below = min(a.shape[0]-4, u+h+4)
        overlaps_label = any(x < right and x+w+4 > left and above+3 > top and above-h-3 < bottom
                             for left, top, right, bottom in labels)
        y = above if above >= h+3 and not overlaps_label else below
        labels.append((x, y-h-3, x+w+4, y+3))
        cv.rectangle(a,(x,y-h-3),(x+w+4,y+3),color,-1)
        cv.putText(a,label,(x+2,y),0,k,(10,20,25),1,cv.LINE_AA)
    return a
