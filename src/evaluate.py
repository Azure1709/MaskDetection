from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import json,numpy as np
data=json.load(open((ROOT/'dataset/splits/split.json')))
groups,gt=data['groups'],data['gt']
pred=json.load(open((ROOT/'results/pred.json')))
def iou(a,b):
    def area(v):return max(0,v[2]-v[0])*max(0,v[3]-v[1])
    inter=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return inter/(area(a)+area(b)-inter)
def measure(keys,c,threshold,overlap=.5):
    truth={k:[b for b,y in gt[k] if y==c] for k in keys}
    n=sum(map(len,truth.values()))
    rows=sorted([(s,k,b) for k in keys for b,y,s in pred[k] if y==c and s>=threshold],reverse=True)
    hits=[]
    for s,k,b in rows:
        v,j=max(((iou(b,a),j) for j,a in enumerate(truth[k])),default=(0,None))
        hits.append(int(v>=overlap))
        if hits[-1]:truth[k].pop(j)
    tp=sum(hits);fp=len(rows)-tp;fn=n-tp
    cum=np.cumsum(hits)
    prec=cum/np.arange(1,len(rows)+1)
    ap=float(sum(np.maximum.accumulate(prec[::-1])[::-1]*hits)/max(n,1))
    return [tp,fp,fn,tp/max(1,len(rows)),tp/max(1,n),2*tp/max(1,n+len(rows)),ap]
grid = [i / 100 for i in range(20, 96, 5)]
val_f1 = [[measure(groups['val'], c, t)[5] for t in grid] for c in range(2)]
thresholds = [grid[np.argmax(scores)] for scores in val_f1]
out = {
    'threshold': grid[np.argmax(np.mean(val_f1, axis=0))],  # best single threshold for older callers
    'class_thresholds': thresholds,  # with_mask, without_mask
    'validation_macro_f1': float(np.mean(np.max(val_f1, axis=1))),
}
for g in ('val','test'):
    out[g]=[]
    for c in range(2):
        r=measure(groups[g],c,thresholds[c])[:6]
        aps=[measure(groups[g],c,0,i/100)[-1] for i in range(50,96,5)]
        out[g].append(dict(zip('TP FP FN precision recall F1 AP50 AP50_95'.split(),r+[aps[0],float(np.mean(aps))])))
print(out)
json.dump(out,open((ROOT/'results/metrics.json'),'w'),indent=2)
