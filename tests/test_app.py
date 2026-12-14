from pathlib import Path
from io import BytesIO
from unittest.mock import patch
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from streamlit.testing.v1 import AppTest
app=AppTest.from_file(str(ROOT/'src/app.py'),default_timeout=30).run()
assert not app.exception and app.metric[1].value=='1'
app.slider[1].set_value(.95).run()
assert not app.exception and app.metric[1].value=='0'

# Regression: the blurry face on the left is unmasked, not a second masked person.
photo = ROOT / 'dataset/images/maksssksksss0.png'
with patch('streamlit.file_uploader', return_value=BytesIO(photo.read_bytes())):
    app = AppTest.from_file(str(ROOT/'src/app.py'), default_timeout=30).run()
assert not app.exception
assert [metric.value for metric in app.metric] == ['1', '2']
left_to_right = app.dataframe[0].value.sort_values('xmin')
assert list(left_to_right['Lớp']) == ['without_mask', 'with_mask', 'without_mask']
print('OK')
