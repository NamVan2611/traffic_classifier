# 🚀 Hướng dẫn Nhanh

## Bước 1: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

## Bước 2: Tạo dữ liệu mẫu (tùy chọn)

```bash
python generate_data.py
```

Hoặc dữ liệu sẽ được tự động tạo khi chạy `train_models.py`.

## Bước 3: Huấn luyện mô hình

```bash
python train_models.py
```

Quá trình này sẽ:
- ✅ Tạo dữ liệu nếu chưa có
- ✅ Huấn luyện 3 mô hình (SVM, Decision Tree, ANN)
- ✅ Đánh giá và hiển thị kết quả
- ✅ Lưu mô hình vào `models/`
- ✅ Tạo báo cáo PDF trong `report/`

## Bước 4: Chạy giao diện HMI

```bash
streamlit run app.py
```

Ứng dụng sẽ mở tại: `http://localhost:8501`

## 📝 Sử dụng giao diện

1. **Chọn mô hình** từ sidebar (SVM, Decision Tree, hoặc ANN)
2. **Nhập dữ liệu**:
   - **Thủ công**: Nhập tốc độ (km/h) và mật độ (xe/km)
   - **File CSV**: Upload file có cột `speed_kmh` và `density_veh_per_km`
3. **Nhấn "Phân loại"** để xem kết quả
4. **Xem biểu đồ** và **xuất kết quả** ra Excel

## 📊 Định dạng CSV mẫu

```csv
speed_kmh,density_veh_per_km
50.5,25.3
35.2,45.1
15.8,65.2
```

## ⚠️ Lưu ý

- Đảm bảo chạy `train_models.py` trước khi sử dụng `app.py`
- Mô hình được lưu trong `models/` và có thể tái sử dụng
- Báo cáo PDF được tạo tự động trong `report/traffic_report.pdf`

