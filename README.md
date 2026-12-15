# Phát hiện đeo khẩu trang

[Chạy demo trực tuyến trên Streamlit](https://azure1709-maskdetection.streamlit.app/) — chọn ảnh để nhận diện khẩu trang, không cần cài Python.

Giải nén toàn bộ ZIP và mở thư mục [MaskDetection](https://github.com/Azure1709/MaskDetection) trong VS Code. Dữ liệu gốc và trọng số đã có sẵn.

## Chạy demo trên Windows

Mở PowerShell tại thư mục có README.md. Dùng Python 3.12.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run src/app.py

Trên macOS hoặc Linux, tạo môi trường với python3.12 -m venv .venv và dùng .venv/bin/python cho hai lệnh sau. Chọn ảnh trong giao diện để thay ảnh mẫu, chỉnh ngưỡng và tải ảnh dự đoán.

## Tìm tệp

| Thư mục | Nội dung |
|---|---|
| dataset/images | 853 ảnh PNG gốc |
| dataset/annotations | 853 tệp XML Pascal VOC cùng tên gốc với ảnh |
| dataset/splits | train.txt, val.txt, test.txt và excluded.txt liệt kê tên gốc. split.json chứa khung chuẩn và danh sách dùng trong mã |
| models | YuNet ONNX, giấy phép và bộ phân loại Extra Trees đã huấn luyện |
| notebooks | Mask.ipynb để xem kết quả và tùy chọn huấn luyện lại |
| src | app.py, detector.py, train.py, evaluate.py, examples.py |
| reports | Báo cáo Word và PDF |
| results | pred.json và metrics.json. Ảnh minh họa nằm trong predictions |
| samples | Ảnh thử ngoài dataset |
| tests | Kiểm tra ứng dụng |

## Tái lập thí nghiệm

Chạy từ thư mục gốc bằng Python của môi trường đã cài. Trên Windows có thể thay python bằng .\.venv\Scripts\python.exe.

    python src/train.py
    python src/evaluate.py
    python src/examples.py
    python tests/test_app.py

Lệnh train giữ nguyên YuNet, huấn luyện Extra Trees trên cả khung chú thích và khung YuNet khớp nhãn (IoU ≥ 0,5), rồi ghi lại split.json, mask.joblib, pred.json và metrics.json. Độ dịch khung YuNet so với khung chú thích được ước lượng trên tập train; vùng ảnh đưa vào bộ phân loại không bị dịch.

Điểm hiển thị là điểm xếp hạng: điểm YuNet nhân với căn bậc bốn của xác suất lớp Extra Trees, không phải xác suất dự đoán đúng. Lệnh evaluate chọn ngưỡng từng lớp theo F1 trên validation rồi giữ nguyên khi đánh giá test. Các chỉ số và ngưỡng theo thứ tự with_mask, without_mask. AP được tính bằng tích phân mọi điểm. Lệnh examples xuất lại ảnh 114, 244 và ảnh astronaut. Chỉ nạp tệp joblib từ nguồn đáng tin cậy.

Để dùng notebook trong VS Code, cài ipykernel trong môi trường trên và chọn kernel tương ứng. Chạy lần lượt các ô. Chỉ bật TRAIN khi muốn huấn luyện lại.

## Dữ liệu

Giữ nguyên cả 853 cặp gốc. Thí nghiệm hai lớp loại 97 ảnh có nhãn đeo sai và 3 bản sao trùng tệp còn lại. 753 ảnh được chia thành 527 ảnh train, 113 ảnh validation và 113 ảnh test. Các danh sách TXT mô tả lần chia này, giúp tra cứu mà không phải nhân bản ảnh.

- [Dữ liệu thực hành](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view)
- [OpenCV Zoo – YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [Ảnh astronaut của NASA do scikit-image phân phối](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png)
