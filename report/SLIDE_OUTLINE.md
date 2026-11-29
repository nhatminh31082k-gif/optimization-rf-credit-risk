# DÀN Ý SLIDE BẢO VỆ ĐỒ ÁN (7 SLIDES) & KỊCH BẢN THUYẾT TRÌNH + DEMO (5–7 PHÚT)

- **Môn học:** Nhập môn Tối ưu hóa
- **Đề tài:** Tối ưu hóa siêu tham số mô hình Random Forest trong bài toán đánh giá rủi ro tín dụng
- **Sinh viên thực hiện:** Phạm Nhật Minh — MSSV: `2474802010240`
- **Đơn vị:** Khoa Công nghệ thông tin — Chuyên ngành Trí tuệ nhân tạo, Trường Đại học Văn Lang
- **Giảng viên hướng dẫn:** Thạc sĩ Nguyễn Thị Diễm Anh
- **GitHub Repository:** `https://github.com/nhatminh31082k-gif/optimization-rf-credit-risk` *(Release/Tag: `v1.0`)*
- **File trình chiếu:** `report/SLIDE_BAO_VE.pptx` và `report/SLIDE_BAO_VE.pdf`
- **Tổng thời lượng mục tiêu:** **6 phút 00 giây** (Thuyết trình 7 slides: ~4 phút 30 giây | Live Demo trực tiếp: ~1 phút 30 giây).

---

## CẤU TRÚC 7 SLIDES & KỊCH BẢN THUYẾT TRÌNH

### Slide 1: Trang bìa & Thông điệp Cốt lõi *(0:00 – 0:25 | 25 giây)*
- **Nội dung:**
  - Tiêu đề đề tài: *Tối ưu hóa siêu tham số mô hình Random Forest trong bài toán đánh giá rủi ro tín dụng*.
  - Môn học: **Nhập môn Tối ưu hóa** | Sinh viên thực hiện: **Phạm Nhật Minh (`2474802010240`)** — Khoa CNTT (Chuyên ngành AI), Trường ĐH Văn Lang | GVHD: **Thạc sĩ Nguyễn Thị Diễm Anh**.
  - Bộ dữ liệu chuẩn UCI Credit Card Clients (`30.000` hồ sơ, `DOI: 10.24432/C55S3H`, OpenML `42477`, `CC BY 4.0`) | GitHub: `https://github.com/nhatminh31082k-gif/optimization-rf-credit-risk` (Tag `v1.0`).
  - **3 con số nổi bật (3 Optimization Seeds Mean ± Std):**
    - $F_{2,\text{test}}$: `0.4039` $\longrightarrow$ **`0.5835 ± 0.0041`** (Seed 42: `0.5882`, **-22.85%** tổn thất tài chính)
    - Quy mô cây (`seed=42`): `693,842` nút $\longrightarrow$ **`22,669` nút** (**-96.73%**, độ trễ 1T: `66.51 -> 21.02 ms`)
    - Tối ưu đa seed: Optuna TPE thắng **3/3 seeds**, nhanh hơn **26.3%** (`60.53 s` vs `82.13 s`)

### Slide 2: Bối cảnh Bài toán & Mô hình hóa Toán học *(0:25 – 1:10 | 45 giây)*
- **Nội dung:**
  - **Chi phí bất đối xứng 5:1:** $\text{Cost} = (5 \cdot FN + FP)/N$; cả `Baseline_Default` (`F2=0.4039, 693k nút`) lẫn `Baseline_Balanced` (`F2=0.3819, 771k nút`) đều thất bại kép.
  - **7 biến quyết định $x \in \Omega$:** 4 nguyên (`n_estimators` [50–250], `max_depth` [4–25], `min_samples_split` [2–30], `min_samples_leaf` [1–20]) + 3 thực (`max_features` [0.2–1.0], `class_weight_pos` [1.0–6.0], $\tau$ [0.20–0.80]).
  - **Hàm mục tiêu:** $\min f(x) = 1 - F_{2,\text{CV}}(x)$.
  - **2 Ràng buộc tất định 100%:** $g_1(x): N_{\text{nodes}}(x) \le 100{,}000$ và $g_2(x): \text{FPR}_{\text{CV}}(x) \le 0.22$.
  - **Hàm phạt bậc hai:** $F_{\text{penalized}}(x) = (1 - F_{2,\text{CV}}) + 5\max(0, \frac{N_{\text{nodes}}-100k}{100k})^2 + 10\max(0, \text{FPR}-0.22)^2$.

### Slide 3: Thiết kế Thực nghiệm Công bằng & Chống Rò rỉ *(1:10 – 1:50 | 40 giây)*
- **Nội dung:**
  - **Dữ liệu UCI (`30,000 x 24`, 0 missing, `22.12%` vỡ nợ):** Stratified 80/20 (`SEED=42`) $\to$ **24.000 Train** (3-Fold Stratified CV + OOF Threshold Sweep) | **6.000 Test** (khóa chặt, chỉ đánh giá cuối cùng qua cache nguồn duy nhất).
  - **Đa seed cho bộ tối ưu:** 3 optimization seeds `[42, 100, 2024]` × 40 trials/seed cho Random Search vs Optuna Multivariate TPE ($\arg\max l(x)/g(x)$) + đối chứng `Baseline_Default` & `Baseline_Balanced`.
  - **Kiểm chứng công bằng 100%:** 10 startup trials `0..9` trên cả 3 seeds khớp tuyệt đối (`max|ΔF2|=0`, `max|ΔNodes|=0`, `10/10` feasibility); độ trễ báo cáo đơn luồng `n_jobs=1` (3 warmup + median 20 lần).

### Slide 4: Kết quả So sánh Định lượng (3 Seeds Mean ± Std) *(1:50 – 2:35 | 45 giây)*
- **Nội dung:**
  - Bảng so sánh 4 phương pháp từ `results/summary_comparison.csv`:
    - `Baseline_Default`: `F2_cv = 0.4111±0.0067` | `Feas = 0%` | `F2_test = 0.4039±0.0016` | `Nodes = 692,925` | `Lat 1T = 64.88 ms` | `Time = 0.85 s`
    - `Baseline_Balanced`: `F2_cv = 0.3840±0.0027` | `Feas = 0%` | `F2_test = 0.3819±0.0025` | `Nodes = 770,807` | `Lat 1T = 64.53 ms` | `Time = 0.83 s`
    - `Random Search`: `F2_cv = 0.5795±0.0034` | `Feas = 34.17%` | `F2_test = 0.5764±0.0029` | `Nodes = 48,552` | `Lat 1T = 27.06 ms` | `Time = 82.13 s`
    - **`Optuna TPE` (Thắng động):** **`F2_cv = 0.5873±0.0060`** | **`Feas = 47.50%`** | **`F2_test = 0.5835±0.0041`** | `Nodes = 49,509` | `Lat 1T = 27.28 ms` | **`Time = 60.53 s`**
  - Callout: `Baseline_Balanced` kém hơn `Baseline_Default` $\implies$ chứng minh HPO + điều chuẩn lá + tối ưu ngưỡng mang lại giá trị cốt lõi.

### Slide 5: Phân tích Hội tụ, Biên Pareto & Độ nhạy Ngưỡng OOF *(2:35 – 3:25 | 50 giây)*
- **Hình ảnh nhúng:** `01_convergence_plot.png`, `02_pareto_f2_latency.png`, `03_threshold_cost_sensitivity.png`.
- **Điểm nhấn:**
  - Hội tụ 3 seeds: Trùng khít 100% ở trials 1–10; từ trial 11 TPE bứt tốc rõ rệt và tìm được `28/40` nghiệm khả thi ở `seed=42`.
  - Biên Pareto: Nghiệm TPE (`20.7k` nút, `F2_cv=0.5942`) nén **96.73%** nút so với Baseline.
  - OOF Train Sensitivity (không dùng Test): Tại `w_pos=5.31`, $\tau=0.50$ gây $\text{FPR}_{\text{OOF}}=0.2862$ (vi phạm); $\tau^*=0.5392$ kéo về đúng biên `0.2190 <= 0.22`.

### Slide 6: Độ ổn định 5 Seeds, Constraint Generalization Gap & Failure Cases *(3:25 – 4:10 | 45 giây)*
- **Hình ảnh nhúng:** `04_stability_boxplot.png`.
- **Điểm nhấn:**
  - Ổn định 5 seeds RF (`seed=42` config): Optuna TPE `F2 = 0.5893 ± 0.0021`, `Lat 1T = 21.77 ± 0.74 ms` (giảm 67% so với Baseline `65.98 ms`).
  - **Constraint Generalization Gap:** Nghiệm `seed=42` bám quá sát biên `FPR_cv = 0.2190` nên sang Test nhích lên `0.2251` (`+0.0051`); trong khi `seed=100` (`FPR_cv = 0.2058`) giữ vững khả thi Test (`0.2084 <= 0.22`, `25,554 <= 100k`). Cây sâu (`depth>=14`) phình nút `+35%–50%` khi retrain 16k $\to$ 24k mẫu.
  - **Failure Cases (Test):** `479 FN` có `95.4%` `PAY_0 <= 0` (*Sudden Default* không dấu hiệu trước); `1,052 FP` có `18.6%` `PAY_0 >= 2`, thanh toán rất thấp (`408 NT$`).

### Slide 7: Kết luận, Điều kiện Áp dụng & Hướng phát triển *(4:10 – 4:40 | 30 giây + Demo)*
- **Nội dung:**
  - **Nghiệm đề xuất:** Optuna Multivariate TPE thắng toàn diện 3/3 seeds.
    - *Kịch bản tối đa $F_2$:* cấu hình `seed=42` (`F2=0.5882`, `-22.85%` chi phí, `22.7k` nút).
    - *Kịch bản tuân thủ trần cứng FPR $\le 0.22$ trên production:* cấu hình `seed=100` (`FPR_test=0.2084`, `25.6k` nút, `F2=0.5810`) hoặc tối ưu với **biên đệm an toàn** (`MAX_FPR_CV = 0.20`, `MAX_NODES_CV = 80,000`).
  - **Hạn chế & Mở rộng:** Chi phí cá nhân hóa theo `LIMIT_BAL` (EAD), bổ sung đặc trưng tỷ lệ sử dụng tín dụng, mở rộng LightGBM + `MOTPE`/`NSGA-II` + ONNX Runtime.
  - **Chuyển sang Live Demo (1.5 phút):** Hiển thị `summary_comparison.csv`, kiểm chứng startup trials 0..9 khớp 100%, và chạy đánh giá trực tiếp `Baseline_Default` vs `Optuna TPE` trong `< 2 giây`.

---

## LỆNH LIVE DEMO NHANH (1 PHÚT 30 GIÂY)

```powershell
# 1. Xem bảng so sánh 3 seeds & xác nhận 10 startup trials khớp 100%
python -c "import pandas as pd, json; print(pd.read_csv('results/summary_comparison.csv')[['method','best_f2_cv_mean','feasible_rate_mean','f2_test_mean','total_nodes_test_mean','latency_ms_test_mean','search_runtime_sec_mean']].to_string(index=False)); print('\nStartup 0..9 match:', json.load(open('results/best_config.json'))['startup_trials_verification']['all_passed'])"

# 2. Chạy suy luận trực tiếp Baseline_Default vs Best Optuna TPE trên 6,000 mẫu Test
python -c "import json; from src.config import BASELINE_DEFAULT_CONFIG; from src.data_loader import get_train_test_split; from src.evaluate import evaluate_on_test; X_tr, X_te, y_tr, y_te, _ = get_train_test_split(); best = json.load(open('results/best_config.json'))['best_params']; keys = ['f2_test','fpr_test','total_cost_test','total_nodes_test','latency_ms_test','is_feasible_test']; print('Baseline_Default:', {k: round(v,4) if isinstance(v,float) else v for k,v in evaluate_on_test(BASELINE_DEFAULT_CONFIG, X_tr, y_tr, X_te, y_te).items() if k in keys}); print('Optuna TPE      :', {k: round(v,4) if isinstance(v,float) else v for k,v in evaluate_on_test(best, X_tr, y_tr, X_te, y_te).items() if k in keys})"
```
