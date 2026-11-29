# Tài liệu Bộ dữ liệu: UCI Default of Credit Card Clients (`credit_risk_uci.csv`)

## 1. Nguồn gốc, Phiên bản & Quyền sử dụng (Provenance & License)
- **Tên bộ dữ liệu gốc:** Default of Credit Card Clients Dataset (Taiwan, April–September 2005).
- **Nguồn chính thức (UCI ML Repository):** [https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **DOI chính thức:** `10.24432/C55S3H`
- **Phân phối chuẩn trên OpenML:** Dataset ID **`42477`** (`default-of-credit-card-clients`, Version `1`) — [https://www.openml.org/d/42477](https://www.openml.org/d/42477)
- **Giấy phép sử dụng (License):** Creative Commons Attribution 4.0 International (**`CC BY 4.0`**) — được phép sử dụng, tái phân phối công khai cho mục đích học thuật và portfolio với điều kiện ghi nhận nguồn tác giả gốc.
- **Trích dẫn học thuật (Citation):** I-Cheng Yeh & Che-hui Lien (2009), *"The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients"*, Expert Systems with Applications, 36(2), 2473–2480.
- **Tệp dữ liệu cục bộ:** `data/credit_risk_uci.csv` (~2.73 MB, đã ẩn danh hoàn toàn từ nguồn UCI, không chứa thông tin định danh cá nhân PII).

## 2. Hướng dẫn Tải lại Dữ liệu Tái lập (Reproducible Download)
Tệp `data/credit_risk_uci.csv` đã được đóng gói sẵn trong repository. Nếu muốn tải lại trực tiếp từ nguồn chính thức OpenML (`data_id=42477`) để đối chiếu toàn vẹn, chạy đoạn mã Python sau từ thư mục gốc dự án:

```python
from sklearn.datasets import fetch_openml

ds = fetch_openml(data_id=42477, as_frame=True)
df = ds.frame.copy()
df = df.astype("int64")
df.to_csv("data/credit_risk_uci.csv", index=False)
print("Saved:", df.shape)  # (30000, 24)
```

## 3. Thống kê tổng quan & Mất cân bằng lớp
- **Số lượng mẫu:** 30.000 hồ sơ khách hàng.
- **Số cột:** 24 cột (23 biến đặc trưng đầu vào `x1`–`x23` và 1 biến mục tiêu nhị phân `y`).
- **Giá trị khuyết (Missing values):** 0 (dữ liệu hoàn chỉnh, toàn bộ ở dạng số nguyên `int64`).
- **Phân bố biến mục tiêu (`y`):**
  - Lớp `0` (Không vỡ nợ / Bình thường): **23.364** mẫu (**77.88%**).
  - Lớp `1` (Vỡ nợ / Default payment next month): **6.636** mẫu (**22.12%**).
  - Tỷ lệ mất cân bằng: ~**3.52 : 1** (lớp thiểu số `1` chiếm 22.12%).
- **Chiến lược chia dữ liệu chống rò rỉ:** Stratified Train/Test Split tỷ lệ 80% / 20% với `random_state = 42`:
  - Tập Huấn luyện (Train): **24.000** mẫu (5.309 vỡ nợ = 22.12%) — dùng cho 3-Fold Stratified Cross-Validation và phân tích độ nhạy ngưỡng Out-of-Fold (OOF).
  - Tập Kiểm thử độc lập (Test): **6.000** mẫu (1.327 vỡ nợ = 22.12%) — khóa chặt trong suốt quá trình HPO & threshold sweep, chỉ dùng đánh giá cuối cùng.

## 4. Schema chi tiết 24 cột

| Cột trong CSV | Tên chuẩn UCI | Kiểu dữ liệu | Khoảng giá trị thực tế | Mô tả nghiệp vụ tài chính |
| :--- | :--- | :---: | :---: | :--- |
| `x1` | `LIMIT_BAL` | `int64` | `[10,000 ; 1,000,000]` | Hạn mức tín dụng được cấp (Đài tệ - NT$) |
| `x2` | `SEX` | `int64` | `{1, 2}` | Giới tính (`1` = Nam, `2` = Nữ) |
| `x3` | `EDUCATION` | `int64` | `{0, 1, 2, 3, 4, 5, 6}` | Trình độ học vấn (`1` = Sau ĐH, `2` = ĐH, `3` = THPT, `4` = Khác, `0/5/6` = Không xác định) |
| `x4` | `MARRIAGE` | `int64` | `{0, 1, 2, 3}` | Tình trạng hôn nhân (`1` = Kết hôn, `2` = Độc thân, `3` = Khác, `0` = Không xác định) |
| `x5` | `AGE` | `int64` | `[21 ; 79]` | Tuổi của khách hàng (năm) |
| `x6` | `PAY_0` | `int64` | `[-2 ; 8]` | Lịch sử trạng thái trả nợ tháng 9/2005 (`-2`: không phát sinh, `-1`: trả đủ đúng hạn, `0`: dùng tín dụng quay vòng, `1..8`: trễ hạn `1..8` tháng) |
| `x7` | `PAY_2` | `int64` | `[-2 ; 8]` | Trạng thái trả nợ tháng 8/2005 |
| `x8` | `PAY_3` | `int64` | `[-2 ; 8]` | Trạng thái trả nợ tháng 7/2005 |
| `x9` | `PAY_4` | `int64` | `[-2 ; 8]` | Trạng thái trả nợ tháng 6/2005 |
| `x10` | `PAY_5` | `int64` | `[-2 ; 8]` | Trạng thái trả nợ tháng 5/2005 |
| `x11` | `PAY_6` | `int64` | `[-2 ; 8]` | Trạng thái trả nợ tháng 4/2005 |
| `x12` | `BILL_AMT1` | `int64` | `[-165,580 ; 964,511]` | Dư nợ sao kê tháng 9/2005 (NT$) |
| `x13` | `BILL_AMT2` | `int64` | `[-69,777 ; 983,931]` | Dư nợ sao kê tháng 8/2005 (NT$) |
| `x14` | `BILL_AMT3` | `int64` | `[-157,264 ; 1,664,089]` | Dư nợ sao kê tháng 7/2005 (NT$) |
| `x15` | `BILL_AMT4` | `int64` | `[-170,000 ; 891,586]` | Dư nợ sao kê tháng 6/2005 (NT$) |
| `x16` | `BILL_AMT5` | `int64` | `[-81,334 ; 927,171]` | Dư nợ sao kê tháng 5/2005 (NT$) |
| `x17` | `BILL_AMT6` | `int64` | `[-339,603 ; 961,664]` | Dư nợ sao kê tháng 4/2005 (NT$) |
| `x18` | `PAY_AMT1` | `int64` | `[0 ; 873,552]` | Số tiền đã thanh toán tháng 9/2005 (NT$) |
| `x19` | `PAY_AMT2` | `int64` | `[0 ; 1,684,259]` | Số tiền đã thanh toán tháng 8/2005 (NT$) |
| `x20` | `PAY_AMT3` | `int64` | `[0 ; 896,040]` | Số tiền đã thanh toán tháng 7/2005 (NT$) |
| `x21` | `PAY_AMT4` | `int64` | `[0 ; 621,000]` | Số tiền đã thanh toán tháng 6/2005 (NT$) |
| `x22` | `PAY_AMT5` | `int64` | `[0 ; 426,529]` | Số tiền đã thanh toán tháng 5/2005 (NT$) |
| `x23` | `PAY_AMT6` | `int64` | `[0 ; 528,666]` | Số tiền đã thanh toán tháng 4/2005 (NT$) |
| `y` | `default.payment.next.month` | `int64` | `{0, 1}` | Biến mục tiêu (`1` = Vỡ nợ tháng kế tiếp, `0` = Bình thường); chuẩn hóa thành `target` khi nạp dữ liệu |

## 5. Quy trình Tiền xử lý Dữ liệu (Preprocessing Pipeline)
Toàn bộ các bước tiền xử lý được đóng gói tái lập trong [`src/data_loader.py`](../src/data_loader.py) (`load_dataset` và `get_train_test_split`) theo nguyên tắc **chống rò rỉ dữ liệu tuyệt đối (Zero Data Leakage)**:
1. **Loại bỏ cột định danh (nếu tồn tại):** Tự động kiểm tra và loại bỏ các cột chỉ số/định danh không mang thông tin dự báo (`ID`, `Unnamed: 0`, `customer_id`).
2. **Chuẩn hóa biến mục tiêu:** Đổi tên cột nhãn cuối cùng `y` thành `target` và ép kiểu nhị phân nguyên `int64` (`0` = bình thường, `1` = vỡ nợ).
3. **Kiểm tra dữ liệu khuyết (Missing Values):** Toàn bộ 30.000 × 24 ô đều đầy đủ (`0` giá trị `NaN`/rỗng), không cần bước điền khuyết (imputation).
4. **Biểu diễn đặc trưng & Lý do không chuẩn hóa (Feature Scaling):** Chuyển 23 cột đặc trưng (`x1`–`x23`) sang `np.float32` để tối ưu bộ nhớ và tốc độ huấn luyện. Vì mô hình chính là `RandomForestClassifier` (dựa trên cây quyết định phân tách theo thứ tự ngưỡng), thuật toán **bất biến với phép biến đổi đơn điệu** nên không cần `StandardScaler`/`MinMaxScaler`, qua đó vừa giữ nguyên ý nghĩa vật lý của biến vừa tránh hoàn toàn nguy cơ fit scaler rò rỉ thống kê giữa tập Train và Test.
5. **Tách tập Train/Test độc lập ngay từ đầu:** Sử dụng `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` để tách cố định **24.000 mẫu Train** (5.309 vỡ nợ = 22.12%) và **6.000 mẫu Test** (1.327 vỡ nợ = 22.12%). Tập Test bị khóa hoàn toàn khỏi 3-Fold Stratified CV, quá trình HPO và phân tích độ nhạy ngưỡng OOF.
