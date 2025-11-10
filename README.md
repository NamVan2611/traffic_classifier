# 🚦 Hệ thống Phân loại Tình trạng Giao thông

Dự án Python hoàn chỉnh để phân loại tình trạng ùn tắc giao thông từ dữ liệu GPS của taxi hoặc xe buýt.

## 📋 Mục tiêu

Phân loại trạng thái giao thông thành 3 mức:
- ✅ **Bình thường**: Tốc độ cao (40-80 km/h), mật độ thấp (0-20 xe/km)
- ⚠️ **Ùn tắc nhẹ**: Tốc độ trung bình (20-40 km/h), mật độ trung bình (20-40 xe/km)
- 🔴 **Ùn tắc nặng**: Tốc độ thấp (0-20 km/h), mật độ cao (40-80 xe/km)

## 🎯 Tính năng

- Huấn luyện và đánh giá 3 mô hình học máy:
  - **Support Vector Machine (SVM)**
  - **Decision Tree**
  - **Artificial Neural Network (ANN - MLPClassifier)**
- Giao diện HMI bằng Streamlit với các chức năng:
  - Nhập dữ liệu thủ công hoặc tải file CSV
  - Chọn mô hình để sử dụng
  - Hiển thị kết quả phân loại với biểu đồ trực quan
  - Xuất kết quả ra Excel/PDF
- Đánh giá mô hình bằng:
  - Accuracy
  - F1-score
  - Confusion Matrix
- Tự động tạo báo cáo PDF

## 📁 Cấu trúc thư mục

```
traffic_classifier/
├── data/                     # Dữ liệu gốc hoặc mô phỏng
│   └── traffic_data.csv
├── models/                   # Lưu mô hình huấn luyện
│   ├── SVM_model.pkl
│   ├── SVM_scaler.pkl
│   ├── DecisionTree_model.pkl
│   ├── DecisionTree_scaler.pkl
│   ├── ANN_model.pkl
│   └── ANN_scaler.pkl
├── report/                   # Xuất kết quả (Excel/PDF)
│   ├── traffic_report.pdf
│   ├── confusion_matrices.png
│   └── data_distribution.png
├── app.py                    # File giao diện HMI (Streamlit)
├── train_models.py           # File huấn luyện & đánh giá mô hình
├── utils.py                  # Hàm hỗ trợ load, chuẩn hóa, vẽ biểu đồ
├── requirements.txt          # Thư viện cần thiết
└── README.md                 # File hướng dẫn này
```

## 🚀 Cài đặt

### 1. Cài đặt Python

Đảm bảo bạn đã cài đặt Python 3.10 trở lên.

### 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

Hoặc cài đặt thủ công:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit reportlab openpyxl
```

## 💻 Sử dụng

### Bước 1: Tạo dữ liệu mẫu (nếu chưa có)

Dữ liệu sẽ được tự động tạo khi chạy `train_models.py` nếu chưa tồn tại. Hoặc bạn có thể tạo thủ công:

```python
from utils import generate_synthetic_data
generate_synthetic_data(n_samples=1000, save_path='data/traffic_data.csv')
```

### Bước 2: Huấn luyện mô hình

Chạy script huấn luyện để train tất cả 3 mô hình:

```bash
python train_models.py
```

Script này sẽ:
- Tạo dữ liệu mẫu nếu chưa có
- Huấn luyện 3 mô hình (SVM, Decision Tree, ANN)
- Đánh giá và hiển thị kết quả
- Lưu các mô hình vào thư mục `models/`
- Tạo báo cáo PDF trong `report/traffic_report.pdf`

### Bước 3: Chạy giao diện HMI

Khởi động ứng dụng Streamlit:

```bash
streamlit run app.py
```

Giao diện sẽ mở trong trình duyệt tại `http://localhost:8501`

## 📊 Sử dụng giao diện HMI

### Nhập dữ liệu thủ công:
1. Chọn mô hình từ dropdown (SVM, Decision Tree, hoặc ANN)
2. Chọn "Nhập thủ công"
3. Nhập tốc độ (km/h) và mật độ xe (xe/km)
4. Nhấn nút "Phân loại"
5. Xem kết quả và biểu đồ xác suất

### Tải file CSV:
1. Chọn mô hình
2. Chọn "Tải file CSV"
3. Upload file CSV có các cột: `speed_kmh`, `density_veh_per_km`
4. Nhấn "Phân loại tất cả"
5. Xem kết quả và phân bố
6. Xuất kết quả ra Excel nếu cần

## 📈 Định dạng dữ liệu CSV

File CSV cần có định dạng như sau:

```csv
speed_kmh,density_veh_per_km
50.5,25.3
35.2,45.1
15.8,65.2
```

## 📝 Ví dụ kết quả

Sau khi huấn luyện, bạn sẽ nhận được:
- **Báo cáo PDF** với đầy đủ metrics cho từng mô hình
- **Confusion Matrix** cho cả 3 mô hình
- **Biểu đồ phân bố dữ liệu**
- **Các mô hình đã được lưu** để sử dụng trong ứng dụng

## 🔧 Yêu cầu hệ thống

- Python 3.10+
- RAM: Tối thiểu 4GB
- Disk: ~500MB cho dữ liệu và mô hình

## 📚 Thư viện sử dụng

- **pandas**: Xử lý dữ liệu
- **numpy**: Tính toán số học
- **matplotlib & seaborn**: Vẽ biểu đồ
- **scikit-learn**: Học máy
- **streamlit**: Giao diện web
- **reportlab**: Tạo PDF
- **openpyxl**: Xử lý Excel

## 🤝 Đóng góp

Mọi đóng góp đều được chào đón! Vui lòng tạo issue hoặc pull request.

## 📄 License

Dự án này được phát hành dưới giấy phép MIT.

## 👨‍💻 Tác giả

Dự án được phát triển cho mục đích học tập và nghiên cứu.

---

**Lưu ý**: Đảm bảo chạy `train_models.py` trước khi sử dụng `app.py` để các mô hình được huấn luyện và lưu trữ.

