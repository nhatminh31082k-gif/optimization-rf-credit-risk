# Tối ưu hóa Đồng thời Siêu tham số và Ngưỡng Quyết định cho Random Forest trong Quản trị Rủi ro Tín dụng

[![Python](https://img.shields.io/badge/Python-3.13.2-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-5.0.0-2B5B84)](https://optuna.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Credit%20Card%20(CC%20BY%204.0)-10B981)](data/README.md)

Đồ án môn học **Nhập môn Tối ưu hóa**: Giải bài toán tối ưu hóa phi tuyến hỗn hợp có ràng buộc (Constrained Mixed-Integer Nonlinear Optimization) nhằm **tối ưu đồng thời 6 siêu tham số mô hình `RandomForestClassifier` và 1 ngưỡng quyết định phân loại $\tau$** trên dữ liệu rủi ro tín dụng chuẩn UCI, thỏa mãn đồng thời **ràng buộc độ phức tạp cấu trúc tất định 100% ($\text{TotalNodes} \le 100{,}000$ nút cây)** để đảm bảo suy luận gọn nhẹ và **giới hạn tỷ lệ từ chối nhầm khách hàng tốt ($\text{FPR} \le 0.22$)**.

---

## 1. Tổng quan Bài toán (Problem Statement)

Trong hệ thống chấm điểm tín dụng (Credit Scoring) của ngân hàng:
- **Chi phí sai lầm bất đối xứng ($5:1$):** Bỏ lọt một khách hàng vỡ nợ (**False Negative - FN**) gây mất vốn gốc lẫn lãi vay, thiệt hại nặng gấp 5 lần so với từ chối nhầm một khách hàng tốt (**False Positive - FP**). Hàm chi phí kỳ vọng trên mỗi khách hàng là $\text{Cost} = \frac{5 \cdot FN + 1 \cdot FP}{N}$.
- **Thất bại kép của cả hai Baseline không tối ưu cấu trúc:**
  1. **`Baseline_Default`** (`class_weight=None`, $\tau=0.50$, `max_depth=None`, `min_samples_leaf=1`): bỏ sót tới **63.00%** ca vỡ nợ (`Recall = 0.3700`, $F_{2,\text{test}} = 0.4039 \pm 0.0016$, tổng chi phí `4,468` trên 6.000 khách hàng ở seed 42), đồng thời phình to tới **`692,925 ± 1,149` nút cây** (gấp **6.9 lần** giới hạn `100,000` nút, độ trễ đơn luồng `64.88 ± 1.57 ms`).
  2. **`Baseline_Balanced`** (`class_weight='balanced'`, $\tau=0.50$, không điều chuẩn lá): chỉ bật cân bằng trọng số lớp mà không điều chuẩn độ sâu/lá và ngưỡng $\tau$ thậm chí làm hiệu năng **giảm sâu hơn** ($F_{2,\text{test}} = 0.3819 \pm 0.0025$, tổng chi phí `4,578` ở seed 42) và làm rừng cây phình lớn hơn nữa tới **`770,807 ± 329` nút cây**!

Mục tiêu của dự án là sử dụng **Optuna Multivariate TPE** đối chiếu công bằng với **Random Search** qua **3 optimization seeds (`[42, 100, 2024]`)** trong cùng ngân sách 40 trials/seed, dùng ràng buộc **tất định 100%** để đảm bảo kết quả tái lập hoàn toàn trên mọi phần cứng.

---

## 2. Mô hình hóa Toán học (Optimization Formulation)

### 2.1. Vector 7 biến quyết định ($x$)

Tìm vector $x = (n_{\text{est}}, d_{\max}, s_{\text{split}}, s_{\text{leaf}}, f_{\max}, w_{\text{pos}}, \tau) \in \Omega$ gồm 4 biến nguyên và 3 biến thực liên tục:

$$
x = \begin{pmatrix} n_{\text{est}} \\ d_{\max} \\ s_{\text{split}} \\ s_{\text{leaf}} \\ f_{\max} \\ w_{\text{pos}} \\ \tau \end{pmatrix} \in \Omega = \begin{cases}
n_{\text{est}} \in \{50, 51, \dots, 250\} \subset \mathbb{Z}^+ & \text{(`n_estimators`: số lượng cây)} \\
d_{\max} \in \{4, 5, \dots, 25\} \subset \mathbb{Z}^+ & \text{(`max_depth`: độ sâu tối đa mỗi cây)} \\
s_{\text{split}} \in \{2, 3, \dots, 30\} \subset \mathbb{Z}^+ & \text{(`min_samples_split`: số mẫu tối thiểu để tách nút)} \\
s_{\text{leaf}} \in \{1, 2, \dots, 20\} \subset \mathbb{Z}^+ & \text{(`min_samples_leaf`: số mẫu tối thiểu tại lá)} \\
f_{\max} \in [0.20, 1.00] \subset \mathbb{R} & \text{(`max_features`: tỷ lệ đặc trưng xét mỗi phép chia)} \\
w_{\text{pos}} \in [1.00, 6.00] \subset \mathbb{R} & \text{(`class_weight` lớp vỡ nợ `1`; lớp `0` cố định bằng 1.0)} \\
\tau \in [0.20, 0.80] \subset \mathbb{R} & \text{(`decision_threshold`: } \hat{y}_i = \mathbb{I}(\hat{p}_i \ge \tau)\text{)}
\end{cases}
$$

### 2.2. Hàm mục tiêu ($f(x)$)

Ưu tiên phát hiện khách hàng vỡ nợ (Recall quan trọng gấp đôi Precision) thông qua cực đại hóa $F_{2,\text{CV}}(x)$ trên 3-Fold Stratified Cross-Validation, tương đương cực tiểu hóa:

$$
\min_{x \in \Omega} \; f(x) = 1 - F_{2,\text{CV}}(x), \qquad F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}} = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}
$$

Đồng thời theo dõi chỉ số chi phí tài chính kỳ vọng quy đổi trên mỗi khách hàng:

$$
\text{Cost}(x) = \frac{5 \cdot FN + 1 \cdot FP}{N}
$$

### 2.3. Ràng buộc Tất định ($g_1(x), g_2(x)$) và Hàm mục tiêu Phạt

Thay vì đưa thời gian thực wall-clock (nhạy cảm với nhiễu CPU và không tái lập được giữa các máy) vào hàm mục tiêu, bài toán sử dụng **2 ràng buộc bất đẳng thức cứng hoàn toàn tất định**:

$$
\begin{aligned}
g_1(x) &= \text{TotalNodes}_{\text{CV}}(x) - 100{,}000 \le 0 && \text{với } \text{TotalNodes} = \sum_{b=1}^{n_{\text{est}}} \text{node\_count}(T_b) \\
g_2(x) &= \text{FPR}_{\text{CV}}(x) - 0.22 \le 0 && \text{với } \text{FPR} = \frac{FP}{FP + TN}
\end{aligned}
$$

> **Cơ sở chọn ngưỡng `MAX_TOTAL_NODES = 100,000`:** Khảo sát 60 cấu hình lấy mẫu ngẫu nhiên trên $\Omega$ cho thấy ngưỡng `100,000` nút loại bỏ hoàn toàn các cấu hình phình sâu không điều chuẩn (`Baseline_Default` ~463k nút, `Baseline_Balanced` ~519k nút), đồng thời giữ lại `58.3%` cấu hình thỏa mãn $g_1$ và **`38.3%` cấu hình khả thi đồng thời** ($g_1 \le 0 \land g_2 \le 0$) — tạo bài toán tối ưu có ràng buộc đủ thách thức nhưng vẫn khả thi cao.

Hàm mục tiêu phạt ngoại biên bậc hai dùng để dẫn hướng bộ giải:

$$
F_{\text{penalized}}(x) = \left(1 - F_{2,\text{CV}}(x)\right) + \lambda_1 \cdot \max\left(0, \frac{\text{TotalNodes}_{\text{CV}}(x) - 100{,}000}{100{,}000}\right)^2 + \lambda_2 \cdot \max\left(0, \text{FPR}_{\text{CV}}(x) - 0.22\right)^2
$$

trong đó $\lambda_1 = 5.0$ và $\lambda_2 = 10.0$. Nghiệm tốt nhất của mỗi seed được chọn từ các trial khả thi ($g_1 \le 0 \land g_2 \le 0$) có $F_{2,\text{CV}}$ lớn nhất. Độ trễ suy luận đơn luồng $T_{\text{inf}}$ (`n_jobs=1`, 3 warmup + trung vị `np.median` của 20 lần chạy trên lô 6.000 mẫu) được đo và ghi log riêng để báo cáo thực nghiệm, **không tham gia hàm mục tiêu**.

---

## 3. Bộ dữ liệu (Dataset Provenance & License)

- **Nguồn chính thức:** *UCI Default of Credit Card Clients Dataset* — [UCI ML Repository (ID 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), **DOI:** `10.24432/C55S3H`.
- **Phân phối chuẩn OpenML:** Dataset ID **`42477`** (`default-of-credit-card-clients`, Version `1`) — [https://www.openml.org/d/42477](https://www.openml.org/d/42477).
- **Giấy phép sử dụng (License):** **`CC BY 4.0`** (Creative Commons Attribution 4.0 International).
- **Trích dẫn học thuật:** I-Cheng Yeh & Che-hui Lien (2009), *"The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients"*, *Expert Systems with Applications*, 36(2), 2473–2480.
- **Quy mô & đặc điểm:** [`data/credit_risk_uci.csv`](data/credit_risk_uci.csv) (~2.73 MB), **30.000 khách hàng**, 23 biến đặc trưng (`x1`–`x23`), 1 biến mục tiêu `y` (`target`), **0 giá trị khuyết**. Lớp vỡ nợ chiếm **6.636 / 30.000 (22.12%)**, tỷ lệ mất cân bằng `3.52 : 1`.
- **Tiền xử lý & Chống rò rỉ dữ liệu (`src/data_loader.py`):** Loại bỏ cột định danh (nếu có), chuẩn hóa nhãn `y -> target` (`int64`), xác nhận 0 giá trị khuyết, ép kiểu đặc trưng `float32` (không cần feature scaling do Random Forest bất biến đơn điệu, tránh rò rỉ thống kê giữa Train/Test), sau đó chia Stratified Train/Test `80% / 20%` (`SEED = 42`) $\rightarrow$ **24.000** mẫu Train (dùng cho 3-Fold Stratified CV và quét độ nhạy ngưỡng OOF) và **6.000** mẫu Test độc lập (khóa chặt, chỉ đánh giá cuối cùng). Xem chi tiết schema, quy trình tiền xử lý và script tải lại tại [`data/README.md`](data/README.md).

---

## 4. Phương pháp Thực nghiệm (Methodology)

So sánh công bằng **4 phương pháp** trên cùng dữ liệu, cùng 3-Fold Stratified CV và cùng giao thức đánh giá:
1. **`Baseline_Default`:** Random Forest mặc định (`n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', class_weight=None, tau=0.50`).
2. **`Baseline_Balanced`:** Random Forest mặc định có bật cân bằng trọng số lớp (`class_weight='balanced', tau=0.50`), dùng để tách bạch đóng góp thực sự của HPO so với chỉ cân bằng trọng số đơn giản.
3. **`Random Search` (3 seeds × 40 trials):** Lấy mẫu ngẫu nhiên đồng đều độc lập $x^{(t)} \sim \mathcal{U}(\Omega)$ với `optuna.samplers.RandomSampler(seed=s)` trên 3 optimization seeds `OPT_SEEDS = [42, 100, 2024]` làm mốc tối ưu không có mô hình thay thế (model-free).
4. **`Optuna TPE` (3 seeds × 40 trials):** Tối ưu hóa Bayes tuần tự với `optuna.samplers.TPESampler(seed=s, multivariate=True)` trên cùng 3 seeds `OPT_SEEDS = [42, 100, 2024]`:
   - **Input / Output:** Nhận lịch sử đánh giá $\mathcal{D}_{t-1} = \{(x^{(i)}, F_{\text{penalized}}(x^{(i)}))\}$ trên miền hỗn hợp nguyên–thực $\Omega$, xuất đề xuất ứng viên mới $x^{(t)} \in \Omega$ tối ưu kỳ vọng cải thiện (Expected Improvement).
   - **Nguyên lý hoạt động:** Sau 10 startup trials khởi động giống hệt Random Search, TPE tách lịch sử theo ngưỡng phân vị $\gamma$ thành hai ước lượng mật độ hạt nhân đa biến $l(x) = p(x \mid y < y^*)$ (nhóm nghiệm tốt) và $g(x) = p(x \mid y \ge y^*)$ (nhóm nghiệm kém/vi phạm), rồi chọn $x^{(t)} = \arg\max_{x \in \Omega} l(x)/g(x)$. Tùy chọn `multivariate=True` giúp mô hình học đồng thời hai cặp tương quan sống còn: `(n_estimators, max_depth, min_samples_leaf)` để khóa $\text{TotalNodes} \le 100{,}000$ và `(class_weight_pos, decision_threshold)` để giữ $\text{FPR} \le 0.22$.

**Đảm bảo công bằng & tái lập tuyệt đối:**
- Phương pháp chiến thắng được chọn **tự động (không hardcode)** theo trung bình `f2_cv` khả thi cao nhất qua 3 optimization seeds (`select_winning_method` trong `src/evaluate.py`).
- Mọi đánh giá Test cho cùng cặp `(config, seed)` đi qua bộ nhớ đệm nguồn duy nhất (`evaluate_on_test_cached`), đảm bảo nhất quán 100% giữa `opt_multiseed_runs.csv`, `summary_comparison.csv`, `stability_multiseed.csv` và `best_config.json`.
- **Phân tích độ nhạy ngưỡng** $\tau \in [0.10, 0.90]$ chạy hoàn toàn trên **Out-of-Fold (OOF) predictions của 24.000 mẫu Train** (tuyệt đối không chạm tập Test).
- **Kiểm định độ ổn định đa hạt giống RF** đánh giá cấu hình đại diện (`seed=42`) của cả 4 phương pháp qua 5 seeds `[42, 100, 2024, 777, 999]`.

---

## 5. Kết quả Chính (Key Results)

### 5.1. Bảng Tổng hợp Đa hạt giống (3 Optimization Seeds `[42, 100, 2024]`, Mean ± Std)

| Phương pháp | `best_f2_cv` (Mean ± Std) | Tỷ lệ trial khả thi (`feasible_rate`) | `f2_test` (Mean ± Std) | `fpr_test` (Mean ± Std) | `roc_auc_test` (Mean ± Std) | `pr_auc_test` (Mean ± Std) | Chi phí kỳ vọng Test (Mean ± Std) | `total_nodes_test` (Mean ± Std) | Độ trễ 1T Test (ms, Mean ± Std) | Thời gian search (s, Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_Default`** | `0.4111 ± 0.0067` | `0.00%` | `0.4039 ± 0.0016` | `0.0630 ± 0.0012` | `0.7529 ± 0.0021` | `0.5313 ± 0.0006` | `0.7446 ± 0.0016` | `692,925 ± 1,149` | `64.88 ± 1.57` | `0.85 ± 0.03` |
| **`Baseline_Balanced`** | `0.3840 ± 0.0027` | `0.00%` | `0.3819 ± 0.0025` | `0.0569 ± 0.0008` | `0.7539 ± 0.0018` | `0.5303 ± 0.0010` | `0.7660 ± 0.0031` | `770,807 ± 329` | `64.53 ± 0.36` | `0.83 ± 0.03` |
| **`Random Search`** | `0.5795 ± 0.0034` | `34.17% ± 12.33%` | `0.5764 ± 0.0029` | `0.1964 ± 0.0041` | `0.7698 ± 0.0059` | `0.5487 ± 0.0004` | `0.5827 ± 0.0028` | `48,552 ± 73,349` | `27.06 ± 23.29` | `82.13 ± 3.84` |
| **`Optuna TPE`** *(Thắng)* | **`0.5873 ± 0.0060`** | **`47.50% ± 20.46%`** | **`0.5835 ± 0.0041`** | `0.2138 ± 0.0098` | **`0.7721 ± 0.0043`** | `0.5469 ± 0.0032` | **`0.5779 ± 0.0029`** | `49,509 ± 44,013` | `27.28 ± 5.49` | **`60.53 ± 12.10`** |

### 5.2. Cấu hình Đại diện (`seed = 42`) & Kiểm định Ổn định 5 Seeds

| Hạng mục / Chỉ số (`seed = 42`) | `Baseline_Default` | `Baseline_Balanced` | `Random Search` | **`Optuna TPE`** |
| :--- | :---: | :---: | :---: | :---: |
| Cấu hình `(n_est, depth, split, leaf, feat, w_pos, tau)` | `(100, None, 2, 1, sqrt, None, 0.50)` | `(100, None, 2, 1, sqrt, balanced, 0.50)` | `(98, 6, 28, 19, 0.7065, 2.6951, 0.4095)` | **`(87, 8, 2, 12, 0.5786, 5.3094, 0.5392)`** |
| **$F_{2,\text{CV}}$ / $\text{FPR}_{\text{CV}}$ / `total_nodes_cv`** | `0.4151` / `0.0592` / `463,048` | `0.3840` / `0.0534` / `518,814` | `0.5807` / `0.1975` / `9,375` | **`0.5942`** / `0.2190` / `20,688` |
| **$F_{2,\text{test}}$ / $\text{FPR}_{\text{test}}$** | `0.4033` / `0.0616` | `0.3844` / `0.0563` | `0.5795` / `0.2009` | **`0.5882`** / `0.2251` *(vượt nhẹ +0.0051)* |
| **Tổng chi phí tổn thất Test (6.000 KH)** | `4,468` | `4,578` | `3,479` (`-22.14%`) | **`3,447`** (**`-22.85%`**, tiết kiệm `1,021`) |
| **`total_nodes_test` / Độ trễ 1T Test (ms)** | `693,842` / `66.51 ms` | `770,452` / `64.34 ms` | **`9,934`** / **`16.53 ms`** | **`22,669`** (`-96.73%`) / **`21.02 ms`** |
| **Ổn định 5 seeds RF ($F_2$ Test / Độ trễ 1T)** | `0.4039 ± 0.0023` / `65.98 ± 3.04 ms` | `0.3799 ± 0.0049` / `66.39 ± 2.60 ms` | `0.5790 ± 0.0012` / `16.81 ± 0.28 ms` | **`0.5893 ± 0.0021`** / `21.77 ± 0.74 ms` |

### 5.3. Phát hiện Chính & Kiểm chứng Công bằng Thực nghiệm
- **Kiểm chứng Startup Trials 0..9 đạt 100% tuyệt đối:** Trên cả 3 seeds (`42, 100, 2024`), 10 startup trials đầu tiên của Random Search và Optuna TPE có 7 tham số, `f2_cv`, `total_nodes`, `penalized_obj` và `is_feasible` khớp **tuyệt đối 10/10** (`max|ΔF2| = 0.00e+00`, `max|ΔNodes| = 0.00e+00`; tương quan độ trễ đơn luồng `r = 0.9985–0.9997`).
- **Optuna TPE vượt trội nhất quán qua cả 3 seeds:** Thắng Random Search ở cả 3 seeds về $F_{2,\text{CV}}$ (`0.5873` vs `0.5795`), $F_{2,\text{test}}$ (`0.5835` vs `0.5764`), tỷ lệ tìm nghiệm khả thi (`47.50%` vs `34.17%`), và **nhanh hơn 26.3%** thời gian tìm kiếm (`60.53 s` vs `82.13 s`) do chủ động tránh các cấu hình cây quá sâu/cồng kềnh.
- **Tách bạch đóng góp của HPO:** `Baseline_Balanced` tụt xuống $F_{2,\text{test}} = 0.3819$ và phình lên `770,807` nút, chứng minh việc chỉ chỉnh trọng số lớp mà bỏ qua điều chuẩn lá + tối ưu ngưỡng $\tau$ hoàn toàn thất bại.
- **Phát hiện *Constraint Generalization Gap*:** Tại `seed=42`, Optuna TPE đẩy $\text{FPR}_{\text{CV}} = 0.2190$ quá sát biên `0.2200` (slack chỉ `-0.0010`), nên sang tập Test nhích nhẹ lên `0.2251` (`is_feasible_test = False`), trong khi ở `seed=100` ($\text{FPR}_{\text{CV}} = 0.2058$, biên đệm rộng hơn), Optuna TPE giữ vững khả thi trên cả tập Test (`FPR_test = 0.2084 <= 0.22`, `total_nodes_test = 25,554 <= 100,000`). Do đó khi triển khai thực tế, cần đặt **biên an toàn ràng buộc** (ví dụ `MAX_FPR_CV = 0.20`, `MAX_NODES_CV = 80,000`).

### 5.4. Quyết định Nghiệm Cuối cùng (Final Decision)
- **Phương pháp tối ưu được chọn:** **Optuna Multivariate TPE** (thắng nhất quán 3/3 seeds, $F_{2,\text{test}} = 0.5835 \pm 0.0041$, tỷ lệ khả thi `47.50%`, nhanh hơn `26.3%` so với Random Search và vượt xa cả hai Baseline).
- **Lựa chọn cấu hình theo kịch bản triển khai thực tế:**
  - *Ưu tiên tối đa $F_2$-score và cắt giảm tổn thất tài chính (chấp nhận thẩm định nhẹ quanh biên FPR 22.5%):* Chọn cấu hình **`Optuna TPE (seed=42)`** (`n_est=87, depth=8, split=2, leaf=12, feat=0.5786, w_pos=5.3094, tau=0.5392`) — đạt **$F_{2,\text{test}} = 0.5882$**, giảm **22.85%** chi phí (`4,468 -> 3,447`), nén **96.73%** số nút cây (`22,669` nút, độ trễ 1T `21.02 ms`).
  - *Bắt buộc tuân thủ trần cứng $\text{FPR} \le 0.22$ trên dữ liệu production mới:* Chọn cấu hình **`Optuna TPE (seed=100)`** (`n_est=142, depth=7, split=5, leaf=10, feat=0.8958, w_pos=2.3999, tau=0.3801`) — thỏa mãn đồng thời cả hai ràng buộc trên tập Test (`FPR_test = 0.2084 <= 0.22`, `total_nodes_test = 25,554 <= 100,000`, $F_{2,\text{test}} = 0.5810$, giảm `22.14%` chi phí so với `Baseline_Default`), hoặc tối ưu lại với biên đệm an toàn `MAX_FPR_CV = 0.20`.

---

## 6. Trực quan hóa Kết quả (Visualizations)

| Tốc độ Hội tụ Đa hạt giống (3 Seeds) | Đánh đổi $F_2$ – Độ phức tạp (`TotalNodes`) & Biên Pareto |
| :---: | :---: |
| ![Convergence Plot](figures/01_convergence_plot.png) | ![Pareto Frontier](figures/02_pareto_f2_latency.png) |
| **Độ nhạy Ngưỡng $\tau$ trên OOF Train (Không dùng Test)** | **Kiểm định Độ ổn định 5 Seeds RF (4 Phương pháp)** |
| ![Threshold Sensitivity](figures/03_threshold_cost_sensitivity.png) | ![Stability Boxplot](figures/04_stability_boxplot.png) |

---

## 7. Hướng dẫn Cài đặt & Chạy Thực nghiệm (How to Run)

### Môi trường & Tham số Tái lập
- **Phiên bản Python kiểm thử:** `Python 3.13.2`
- **Hạt giống ngẫu nhiên:** Split `SEED = 42`, tối ưu đa seed `OPT_SEEDS = [42, 100, 2024]`, kiểm định ổn định RF `STABILITY_SEEDS = [42, 100, 2024, 777, 999]`.
- **Dữ liệu:** Đã có sẵn tại [`data/credit_risk_uci.csv`](data/credit_risk_uci.csv) hoặc tải lại từ OpenML `data_id=42477` theo hướng dẫn ở [`data/README.md`](data/README.md).

### Bước 1: Chuẩn bị môi trường
```bash
git clone https://github.com/nhatminh31082k-gif/optimization-rf-credit-risk.git
cd optimization-rf-credit-risk
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chạy toàn bộ pipeline thực nghiệm (3 seeds × 40 trials + kiểm chứng + xuất 4 biểu đồ)
```bash
python -m src.run_experiments
```
Hoặc kiểm tra nhanh từng module độc lập:
```bash
python -m src.data_loader   # Kiểm tra nạp dữ liệu & chia Stratified 80/20 (seed=42)
python -m src.objective     # Đánh giá nhanh Baseline_Default & Baseline_Balanced trên 3-Fold CV
python -m src.optimizers    # Chạy 3-seed Random Search vs Optuna TPE & xác minh 10 startup trials
```

### Bước 3: Khám phá qua Jupyter Notebooks
Mở hai notebook đã được chạy sẵn và lưu đầy đủ kết quả đầu ra khớp 100% với `results/`:
- [`notebooks/01_eda_and_baseline.ipynb`](notebooks/01_eda_and_baseline.ipynb): Khám phá dữ liệu UCI, phân tích mất cân bằng và thất bại của `Baseline_Default` & `Baseline_Balanced`.
- [`notebooks/02_optimization_analysis.ipynb`](notebooks/02_optimization_analysis.ipynb): Tổng hợp so sánh 3 seeds, kiểm chứng startup trials 0..9, phân tích 4 biểu đồ và ổn định 5 seeds.

---

## 8. Cấu trúc Repository (Repository Structure)

```text
optimization-rf-credit-risk/
├── data/
│   ├── credit_risk_uci.csv                 # Bộ dữ liệu UCI Default of Credit Card Clients (30,000 x 24)
│   └── README.md                           # Provenance (UCI/DOI/OpenML 42477), License CC BY 4.0, script tải & schema
├── figures/
│   ├── 01_convergence_plot.png             # Hội tụ đa hạt giống (Mean ± Std, 3 seeds) F_penalized & Feasible F2
│   ├── 02_pareto_f2_latency.png            # Đánh đổi F2 vs Tổng số nút cây (tất định 100%) & Biên Pareto
│   ├── 03_threshold_cost_sensitivity.png   # Độ nhạy ngưỡng tau trên OOF Train (Zero Test Leakage)
│   └── 04_stability_boxplot.png            # Boxplot kiểm định ổn định 5 seeds cho 4 phương pháp
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb           # EDA dữ liệu UCI & đối chứng Baseline_Default vs Baseline_Balanced
│   └── 02_optimization_analysis.ipynb      # Tổng hợp 3-seed HPO, kiểm chứng startup trials & 4 biểu đồ
├── report/
│   ├── BAO_CAO_BAI_TAP_LON.pdf             # Báo cáo kỹ thuật hoàn chỉnh (10 trang, bản nộp PDF)
│   ├── BAO_CAO_BAI_TAP_LON.docx            # Bản nguồn Word của báo cáo kỹ thuật
│   ├── BAO_CAO_BAI_TAP_LON.md              # Bản nguồn Markdown (7 chương + Phụ lục)
│   ├── SLIDE_BAO_VE.pdf                    # 7 slides bảo vệ đồ án (bản nộp PDF)
│   ├── SLIDE_BAO_VE.pptx                   # Bản nguồn PowerPoint (7 slides)
│   └── SLIDE_OUTLINE.md                    # Dàn ý 7 slides thuyết trình + kịch bản & lệnh demo 5–7 phút
├── results/
│   ├── best_config.json                    # Cấu hình thắng chọn động, chỉ số 3-seed/5-seed & kiểm chứng startup
│   ├── opt_multiseed_runs.csv              # Kết quả chi tiết từng optimization seed [42, 100, 2024]
│   ├── stability_multiseed.csv             # Kiểm định ổn định 5 RF seeds cho 4 phương pháp
│   ├── summary_comparison.csv              # Bảng tổng hợp Mean ± Std qua 3 seeds & ổn định 5 seeds
│   ├── threshold_sensitivity_oof.csv       # Đường cong độ nhạy ngưỡng trên 24,000 mẫu OOF Train
│   ├── trials_optuna_tpe.csv               # Nhật ký đầy đủ 120 trials Optuna TPE (3 seeds x 40 trials)
│   └── trials_random_search.csv            # Nhật ký đầy đủ 120 trials Random Search (3 seeds x 40 trials)
├── src/
│   ├── __init__.py
│   ├── config.py                           # Hằng số, không gian tìm kiếm Omega, MAX_TOTAL_NODES=100,000 & 2 Baselines
│   ├── data_loader.py                      # Nạp dữ liệu, chuẩn hóa target & chia Stratified 80/20
│   ├── objective.py                        # 3-Fold CV tất định (total_nodes + FPR) & đo độ trễ đơn luồng median 20 lần
│   ├── optimizers.py                       # 2 Baselines, 3-seed Random Search & Optuna TPE + verify_startup_trials_match
│   ├── evaluate.py                         # Đánh giá Test có cache nguồn duy nhất, chọn động winner & OOF threshold sweep
│   ├── visualize.py                        # Sinh 4 biểu đồ 300 DPI chuẩn công bố
│   └── run_experiments.py                  # Script điều phối chạy trọn bộ pipeline & tự động kiểm chứng
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 9. Hạn chế & Hướng phát triển (Limitations & Future Work)

- **Khoảng cách tổng quát hóa ràng buộc (*Constraint Generalization Gap*):** Khi tối ưu sát biên cứng trên CV (như $\text{FPR}_{\text{CV}} = 0.2190 \approx 0.22$ ở `seed=42`, hoặc tăng dữ liệu train từ 16.000 mẫu/fold lên 24.000 mẫu toàn tập làm tăng số nút cây), nghiệm có thể vượt nhẹ biên ràng buộc trên Test (`FPR_test = 0.2251`). Giải pháp triển khai thực tế là áp đặt **biên đệm an toàn (safety margin)** trong pha CV (ví dụ siết `MAX_FPR_CV = 0.20`, `MAX_NODES_CV = 80,000`).
- **Ma trận chi phí đồng nhất:** Trọng số $5:1$ giả định thiệt hại vỡ nợ đồng đều cho mọi khách hàng; trong thực tế có thể mở rộng thành chi phí phụ thuộc hạn mức dư nợ (`LIMIT_BAL` / Exposure at Default).
- **Mở rộng thuật toán:** Có thể so sánh thêm với `LightGBM` / `XGBoost`, tối ưu đa mục tiêu thực thụ (`NSGA-II` / Multi-objective TPE) và biên dịch mô hình sang ONNX Runtime / `treelite` khi triển khai production.

---

## 10. Tuyên bố Sử dụng AI Hỗ trợ (AI Assistance)

Trong quá trình thực hiện bài tập lớn, công cụ AI (**Antigravity CLI / Gemini**) được sử dụng với vai trò trợ lý kỹ thuật để hỗ trợ tái cấu trúc module Python (`src/`), chuẩn hóa mã vẽ biểu đồ `matplotlib` và rà soát biên tập tài liệu. Toàn bộ các khâu trọng yếu sau đều được sinh viên trực tiếp thực thi, kiểm toán và xác minh độc lập trên mã nguồn và dữ liệu gốc:
1. **Kiểm toán raw CSV log & xử lý lỗi nhiễu phần cứng:** Phát hiện việc dùng wall-clock latency `n_jobs=-1` trong hàm mục tiêu gây sai lệch độ trễ 2x–4x giữa Random Search và Optuna TPE ở các phiên bản thử nghiệm đầu, từ đó chuyển sang ràng buộc cấu trúc **tất định 100%** (`total_nodes <= 100,000`) và chuẩn hóa đo độ trễ báo cáo đơn luồng (`n_jobs=1`, 3 warmup + median 20 lần).
2. **Xác minh công bằng thực nghiệm đa hạt giống:** Tự động kiểm tra chéo 10 startup trials `0..9` trên cả 3 optimization seeds `[42, 100, 2024]` đạt khớp tuyệt đối `100%` (`max|ΔF2| = 0`, `max|ΔNodes| = 0`) và xóa bỏ toàn bộ hardcode chọn phương pháp thắng.
3. **Kiểm tra chống rò rỉ dữ liệu tập Test:** Xác minh tập Test 6.000 mẫu bị khóa hoàn toàn khỏi HPO và chuyển quy trình phân tích độ nhạy ngưỡng (`compute_threshold_sensitivity`) sang chạy trên 24.000 mẫu Out-of-Fold (OOF) của tập Train.
