from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import streamlit as st
from detector import *
import joblib,json
from PIL import Image,ImageOps,UnidentifiedImageError
st.set_page_config(page_title='Mask Detection')
st.title('Phát hiện đeo khẩu trang')
st.caption('YuNet + Extra Trees  •  Xanh lá là đeo khẩu trang, cam là không đeo.')
@st.cache_resource
def load(path, modified_ns):
    # Include the file version in the cache key so retraining updates a running app.
    return joblib.load(path)
source=st.file_uploader('Chọn ảnh của bạn',type=['png','jpg','jpeg','webp'])
metrics = json.loads((ROOT / 'results/metrics.json').read_text())
defaults = metrics.get('class_thresholds', [metrics['threshold']] * 2)
labels = ['Đeo khẩu trang', 'Không đeo']
with st.expander('Điều chỉnh ngưỡng điểm theo lớp'):
    thresholds = [st.slider(label, 0., 1., default, .01) for label, default in zip(labels, defaults)]
if source is None:
    st.caption('Đang dùng ảnh mẫu astronaut của scikit-image.')
    source=(ROOT/'samples/astronaut.png')
try:
    with Image.open(source) as im:
        if im.width*im.height>25000000 or min(im.size)<16:
            st.error('Chọn ảnh dưới 25 megapixel, mỗi cạnh ít nhất 16 px.');st.stop()
        a=cv.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert('RGB')),cv.COLOR_RGB2BGR)
except (UnidentifiedImageError, OSError,Image.DecompressionBombError):
    st.error('Không đọc được ảnh.');st.stop()
model_path = ROOT / 'models/mask.joblib'
rows = filter_detections(detect(a, load(model_path, model_path.stat().st_mtime_ns)), thresholds)
for i,col in enumerate(st.columns(2)):
    col.metric(labels[i],sum(c==i for b,c,s in rows))
result=draw(a,rows)
st.image(result,channels='BGR')
if rows:
    st.dataframe([dict(Lớp=names[c],Điểm=round(s,3),xmin=b[0],ymin=b[1],xmax=b[2],ymax=b[3]) for b,c,s in rows])
else:st.info('Không phát hiện khuôn mặt nào đạt ngưỡng.')
st.download_button('Tải ảnh kết quả',cv.imencode('.png',result)[1].tobytes(),'ket-qua.png','image/png')
st.caption('Mô hình chỉ học hai lớp. Những trường hợp đeo sai cách cần được kiểm tra riêng.')
