# Tối ưu hóa Đồng thời Siêu tham số và Ngưỡng Quyết định cho Random Forest trong Quản trị Rủi ro Tín dụng

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-5.0.0-2B5B84)](https://optuna.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Credit%20Card%20(30k)-10B981)](data/README.md)

Đồ án môn học **Thực hành Tối ưu hóa**: Giải bài toán tối ưu hóa phi tuyến hỗn hợp (Mixed-Integer Constrained Optimization) nhằm **tối ưu đồng thời 6 siêu tham số mô hình `RandomForestClassifier` và 1 ngưỡng quyết định phân loại $\tau$** trên dữ liệu rủi ro tín dụng thực tế, thỏa mãn đồng thời **ràng buộc SLA độ trễ suy luận thời gian thực ($\le 20.0\text{ ms}$)** và **giới hạn tỷ lệ từ chối nhầm khách hàng tốt ($\text{FPR} \le 0.22$)**.

---

## 1. Tổng quan Bài toán (Problem Statement)

Trong hệ thống chấm điểm tín dụng (Credit Scoring) của ngân hàng:
- **Chi phí sai lầm bất đối xứng:** Bỏ lọt một khách hàng vỡ nợ (**False Negative - FN**) gây mất vốn gốc lẫn lãi vay, thiệt hại nặng hơn gấp nhiều lần so với từ chối nhầm một khách hàng tốt (**False Positive - FP**). Với tỷ lệ tổn thất $5:1$, hàm chi phí kỳ vọng trên mỗi khách hàng là $\text{Cost} = \frac{5 \cdot FN + 1 \cdot FP}{N}$.
- **Thất bại kép của Random Forest mặc định (Baseline):**
  1. Dữ liệu mất cân bằng lớp (`22.12%` vỡ nợ) kết hợp `class_weight=None` và ngưỡng mặc định $\tau = 0.50$ khiến Baseline bỏ sót tới **63.00%** trường hợp vỡ nợ (`Recall = 0.3700`, `F2 = 0.4033`, tổng chi phí tổn thất `4,468` đơn vị trên 6.000 khách hàng kiểm thử).
  2. Cấu hình `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` với 100 cây cho phép cây mọc sâu không kiểm soát, khiến độ trễ suy luận cho lô 6.000 khách hàng lên tới **27.35 ms** (trung bình 5 seeds: **28.22 ± 0.36 ms**), **vi phạm nghiêm trọng ngưỡng vận hành 20.0 ms**.

Mục tiêu của dự án là sử dụng **Optuna Multivariate TPE** để tìm nghiệm tối ưu khả thi, vừa nâng cao năng lực phát hiện nợ xấu ($F_2\text{-score}$), cắt giảm tổn thất tài chính, vừa nén độ trễ suy luận xuống dưới ngưỡng SLA một cách ổn định qua nhiều hạt giống ngẫu nhiên.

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

Ưu tiên phát hiện khách hàng vỡ nợ (trọng số Recall gấp đôi Precision) thông qua cực đại hóa $F_{2,\text{CV}}(x)$ trên 3-Fold Stratified Cross-Validation, tương đương bài toán cực tiểu hóa:

$$
\min_{x \in \Omega} \; f(x) = 1 - F_{2,\text{CV}}(x), \qquad \text{với } F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}} = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}
$$

Đồng thời theo dõi chỉ số chi phí tài chính kỳ vọng quy đổi trên mỗi khách hàng:

$$
\text{Cost}(x) = \frac{5 \cdot FN + 1 \cdot FP}{N}
$$

### 2.3. Ràng buộc thực tế ($g_1(x), g_2(x)$) và Hàm mục tiêu Phạt

Bài toán chịu 2 ràng buộc bất đẳng thức cứng:

$$
\begin{aligned}
g_1(x) &= T_{\text{inf}}(x) - 20.0 \le 0 && \text{(Độ trễ suy luận lô 6.000 khách hàng không quá } 20.0\text{ ms)} \\
g_2(x) &= \text{FPR}_{\text{CV}}(x) - 0.22 \le 0 && \text{(Tỷ lệ báo động giả } \text{FPR} = \frac{FP}{FP + TN} \text{ không quá } 22\%\text{)}
\end{aligned}
$$

Để dẫn hướng bộ giải Optuna TPE và Random Search tránh vùng vi phạm, sử dụng hàm mục tiêu phạt bậc hai:

$$
F_{\text{penalized}}(x) = \left(1 - F_{2,\text{CV}}(x)\right) + \lambda_1 \cdot \max\left(0, \frac{T_{\text{inf}}(x) - 20.0}{20.0}\right)^2 + \lambda_2 \cdot \max\left(0, \text{FPR}_{\text{CV}}(x) - 0.22\right)^2
$$

trong đó $\lambda_1 = 5.0$ và $\lambda_2 = 10.0$. Nghiệm tốt nhất của mỗi phương pháp được chọn từ các trial khả thi ($g_1 \le 0 \land g_2 \le 0$) có $F_{2,\text{CV}}$ lớn nhất.

---

## 3. Bộ dữ liệu (Dataset Provenance)

- **Nguồn chuẩn học thuật:** *UCI Default of Credit Card Clients Dataset* (I-Cheng Yeh & Che-hui Lien, 2009, *Expert Systems with Applications*), tệp cục bộ [`data/credit_risk_uci.csv`](data/credit_risk_uci.csv) (~2.8 MB).
- **Quy mô:** **30.000 khách hàng**, 23 biến đặc trưng (`x1`–`x23`: hạn mức tín dụng `LIMIT_BAL`, nhân khẩu học, lịch sử trả nợ 6 tháng `PAY_0`–`PAY_6`, dư nợ sao kê `BILL_AMT1`–`6`, số tiền thanh toán `PAY_AMT1`–`6`) và 1 biến mục tiêu nhị phân `y` (`target`). Không có giá trị khuyết (`0` missing values).
- **Mất cân bằng lớp:** **6.636** khách hàng vỡ nợ (**22.12%**) so với **23.364** bình thường (**77.88%**), tỷ lệ `3.52 : 1`.
- **Phân chia chống rò rỉ dữ liệu:** Stratified Train/Test Split tỷ lệ `80% / 20%` (`random_state=42`) tạo ra **24.000** mẫu huấn luyện (dùng cho 3-Fold Stratified CV khi tối ưu) và **6.000** mẫu kiểm thử độc lập (khóa chặt, chỉ dùng đánh giá cuối cùng). Xem chi tiết tại [`data/README.md`](data/README.md).

---

## 4. Phương pháp Thực nghiệm (Methodology)

So sánh 3 phương pháp trong cùng điều kiện dữ liệu và giao thức đo độ trễ (`predict_proba` trên 6.000 mẫu, 1 lần warmup + trung bình 5 lần đo bằng `time.perf_counter()`, `n_jobs=-1`):
1. **Baseline (Default RF):** `n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', class_weight=None, tau=0.50`.
2. **Random Search (40 trials):** Lấy mẫu ngẫu nhiên đồng đều trong $\Omega$ với `optuna.samplers.RandomSampler(seed=42)`.
3. **Optuna TPE (40 trials):** Tối ưu hóa Bayes với `optuna.samplers.TPESampler(seed=42, multivariate=True)`, cho phép mô hình hóa đồng thời tương quan giữa các biến quyết định (đặc biệt là cặp `n_estimators`–`min_samples_leaf` cho độ trễ và `class_weight_pos`–`decision_threshold` cho cân bằng $F_2$/FPR).

Cuối cùng, thực hiện **kiểm định độ ổn định đa hạt giống (Multi-seed Stability)** trên 5 seeds `[42, 100, 2024, 777, 999]` và **phân tích độ nhạy ngưỡng** $\tau \in [0.10, 0.90]$.

---

## 5. Kết quả Chính (Key Results)

### 5.1. Cấu hình Tối ưu Đề xuất (Optuna Multivariate TPE)

| Biến quyết định | Giá trị Baseline | Giá trị Random Search | **Giá trị Optuna TPE** | Vai trò cơ chế |
| :--- | :---: | :---: | :---: | :--- |
| `n_estimators` ($n_{\text{est}}$) | `100` | `98` | **`71`** | Giảm 29% số cây, tạo biên an toàn độ trễ (~17 ms) |
| `max_depth` ($d_{\max}$) | `None` | `6` | **`21`** | Đủ sâu để nắm bắt tương tác phi tuyến tài chính |
| `min_samples_split` ($s_{\text{split}}$) | `2` | `28` | **`16`** | Ngăn phân tách nhiễu cục bộ ở các nhánh nhỏ |
| `min_samples_leaf` ($s_{\text{leaf}}$) | `1` | `19` | **`19`** | Cắt tỉa cấu trúc mạnh, giảm chiều sâu duyệt trung bình |
| `max_features` ($f_{\max}$) | `sqrt` (~0.21) | `0.7065` | **`0.3589`** | Xét ~8/23 đặc trưng mỗi nút, giữ độ đa dạng 71 cây |
| `class_weight_pos` ($w_{\text{pos}}$) | `None` (1.0) | `2.6951` | **`4.1120`** | Phạt nặng bỏ sót vỡ nợ khi học cây quyết định |
| `decision_threshold` ($\tau$) | `0.5000` | `0.4095` | **`0.4592`** | Tinh chỉnh ranh giới phân quyết sát ngưỡng $\text{FPR} \le 0.22$ |

### 5.2. Bảng So sánh Hiệu năng, Ràng buộc & Chi phí Tài chính

| Chỉ số đánh giá | Baseline (Default RF) | Random Search (40 trials) | **Optuna TPE (40 trials)** | Mức cải thiện (Optuna vs Baseline) |
| :--- | :---: | :---: | :---: | :---: |
| Số trial khả thi (trong 40 trials) | — | 3 / 40 (7.5%) | **19 / 40 (47.5%)** | Gấp **6.33 lần** tỷ lệ tìm vùng khả thi |
| **$F_2$-score (3-Fold CV)** | `0.4151` | `0.5807` | **`0.5973`** | `+0.1822` |
| **FPR (3-Fold CV, trần 0.22)** | `0.0592` | `0.1975` | **`0.2184`** ($\le 0.22$) | Thỏa mãn $g_2(x) \le 0$ |
| **Độ trễ CV $T_{\text{inf}}$ (trần 20.0 ms)** | `28.49 ms` (Vi phạm) | `17.58 ms` | **`17.09 ms`** ($\le 20.0$) | `-11.40 ms` (`-40.01%`) |
| **$F_2$-score (Test 6.000 mẫu)** | `0.4033` | `0.5795` | **`0.5860`** | **`+0.1827` (+45.30%)** |
| **Recall / Precision (Test)** | `0.3700` / `0.6303` | `0.6172` / `0.4659` | **`0.6323`** / `0.4533` | Phát hiện thêm **+348 ca vỡ nợ** (`TP`: 491 $\to$ 839) |
| **FPR (Test, trần 0.22)** | `0.0616` | `0.2009` | **`0.2166`** ($\le 0.22$) | Kiểm soát báo động giả dưới trần |
| **ROC-AUC / PR-AUC (Test)** | `0.7506` / `0.5317` | `0.7736` / `0.5492` | **`0.7728`** / **`0.5473`** | Cải thiện phân hạng tổng thể |
| **Độ trễ Test $T_{\text{inf}}$ (6.000 mẫu)** | `27.35 ms` (**Vi phạm**) | `18.40 ms` | **`17.00 ms`** ($\le 20.0$) | **`-10.35 ms` (-37.84%)** |
| **Chi phí kỳ vọng / KH (Test)** | `0.7447` | `0.5798` | **`0.5753`** | **Giảm 22.74% tổn thất tài chính** |
| **Tổng chi phí tổn thất (6.000 KH)** | `4,468` | `3,479` | **`3,452`** | Tiết kiệm **1,016 đơn vị chi phí** |
| **Kiểm định 5 Seeds ($F_2$ Test)** | `0.4039 ± 0.0023` | `0.5790 ± 0.0012` | **`0.5862 ± 0.0034`** | Ổn định cao, sai lệch < 0.004 |
| **Kiểm định 5 Seeds (Độ trễ Test)** | `28.22 ± 0.36 ms` | `19.03 ± 4.84 ms` | **`16.37 ± 0.38 ms`** | Không bị dao động vượt trần |
| **Tỷ lệ Khả thi 5 Seeds** | `0.0%` (0/5) | `80.0%` (4/5) | **`100.0%` (5/5)** | Đạt SLA tuyệt đối qua mọi seed |

> **Kết luận ngắn:** Optuna TPE giải quyết triệt để bài toán: so với Baseline (`F2=0.4033`, vi phạm độ trễ ở `27.35 ms`), mô hình tối ưu đạt **`F2=0.5860`**, **`FPR=0.2166 <= 0.22`**, độ trễ **`17.00 ms <= 20.0 ms`**, **giảm 22.74% chi phí tổn thất** và đạt **100% (5/5 seeds) khả thi**.

---

## 6. Trực quan hóa Kết quả (Visualizations)

| Tốc độ Hội tụ qua 40 Trials | Đánh đổi $F_2$ – Độ trễ & Biên Pareto |
| :---: | :---: |
| ![Convergence Plot](figures/01_convergence_plot.png) | ![Pareto Frontier](figures/02_pareto_f2_latency.png) |
| **Độ nhạy Ngưỡng $\tau$ & Chi phí Tài chính** | **Kiểm định Độ ổn định 5 Seeds** |
| ![Threshold Sensitivity](figures/03_threshold_cost_sensitivity.png) | ![Stability Boxplot](figures/04_stability_boxplot.png) |

---

## 7. Hướng dẫn Cài đặt & Chạy Thực nghiệm (How to Run)

### Bước 1: Chuẩn bị môi trường
```bash
git clone <repository-url>
cd optimization-rf-credit-risk
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chạy toàn bộ pipeline thực nghiệm (tối ưu, đánh giá & xuất 4 biểu đồ)
```bash
python src/run_experiments.py
```
Hoặc chạy kiểm tra từng thành phần độc lập:
```bash
python src/data_loader.py   # Kiểm tra nạp dữ liệu & chia Stratified 80/20
python src/objective.py     # Chạy đánh giá nhanh Baseline RF trên 3-Fold CV
python src/optimizers.py    # Chạy so sánh Random Search vs Optuna TPE (40 trials)
```

### Bước 3: Khám phá qua Jupyter Notebooks
Mở và xem các notebook phân tích đã chạy sẵn kết quả trong thư mục `notebooks/`:
- [`notebooks/01_eda_and_baseline.ipynb`](notebooks/01_eda_and_baseline.ipynb): Khám phá dữ liệu UCI, phân tích mất cân bằng và nguyên nhân thất bại của Baseline.
- [`notebooks/02_optimization_analysis.ipynb`](notebooks/02_optimization_analysis.ipynb): Tải kết quả từ `results/` và hiển thị phân tích 4 biểu đồ từ `figures/`.

---

## 8. Cấu trúc Repository (Repository Structure)

```text
optimization-rf-credit-risk/
├── data/
│   ├── credit_risk_uci.csv                 # Bộ dữ liệu UCI Default of Credit Card Clients (30,000 x 24)
│   └── README.md                           # Tài liệu provenance, thống kê & schema 24 cột
├── figures/
│   ├── 01_convergence_plot.png             # Biểu đồ hội tụ F_penalized & Feasible F2 qua 40 trials
│   ├── 02_pareto_f2_latency.png            # Phân tán nghiệm khả thi/vi phạm & Biên Pareto
│   ├── 03_threshold_cost_sensitivity.png   # Độ nhạy ngưỡng tau lên F2, FPR và Chi phí tài chính
│   └── 04_stability_boxplot.png            # Boxplot kiểm định ổn định trên 5 random seeds
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb           # EDA dữ liệu & phân tích Baseline RF
│   └── 02_optimization_analysis.ipynb      # Tổng hợp kết quả tối ưu & trực quan hóa 4 biểu đồ
├── report/
│   ├── BAO_CAO_BAI_TAP_LON.md              # Báo cáo kỹ thuật hoàn chỉnh (7 mục + Phụ lục)
│   └── SLIDE_OUTLINE.md                    # Dàn ý 8 slides thuyết trình + kịch bản & hướng dẫn demo
├── results/
│   ├── best_config.json                    # Cấu hình tối ưu & các chỉ số đối chiếu JSON
│   ├── stability_multiseed.csv             # Kết quả chi tiết qua 5 random seeds
│   ├── summary_comparison.csv              # Bảng tổng hợp Baseline vs Random Search vs Optuna TPE
│   ├── trials_optuna_tpe.csv               # Nhật ký 40 trials Optuna Multivariate TPE
│   └── trials_random_search.csv            # Nhật ký 40 trials Random Search
├── src/
│   ├── __init__.py
│   ├── config.py                           # Hằng số, không gian tìm kiếm Omega & ngưỡng ràng buộc
│   ├── data_loader.py                      # Nạp dữ liệu, chuẩn hóa target & chia Stratified 80/20
│   ├── objective.py                        # Đánh giá 3-Fold CV, đo độ trễ & tính hàm mục tiêu phạt
│   ├── optimizers.py                       # Cài đặt Baseline, Random Search & Optuna Multivariate TPE
│   ├── evaluate.py                         # Đánh giá Test độc lập, stability 5 seeds & threshold sweep
│   ├── visualize.py                        # Sinh 4 biểu đồ chất lượng cao 300 DPI
│   └── run_experiments.py                  # Script điều phối chạy toàn bộ pipeline
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 9. Hạn chế & Hướng phát triển (Limitations & Future Work)

- **Phụ thuộc phần cứng khi đo độ trễ:** Giá trị $T_{\text{inf}}$ phụ thuộc vào CPU/luồng thực thi tại máy chạy (`Windows 11, 24 logical CPUs, n_jobs=-1`). Khi triển khai lên server production có ít vCPU hơn hoặc chạy đơn luồng (`n_jobs=1`), cần hiệu chuẩn lại `MAX_LATENCY_MS` hoặc biên dịch sang ONNX/treelite.
- **Ma trận chi phí đồng nhất:** Trọng số $5:1$ giả định thiệt hại vỡ nợ đồng đều cho mọi khách hàng; trong thực tế ngân hàng có thể mở rộng thành chi phí theo hạn mức dư nợ (`LIMIT_BAL` / Exposure at Default).
- **Mở rộng thuật toán:** Có thể so sánh thêm với Gradient Boosted Decision Trees (`LightGBM`, `XGBoost`) và áp dụng tối ưu đa mục tiêu thực thụ (Multi-objective TPE / NSGA-II) để trả về trọn vẹn tập Pareto thay vì hàm phạt vô hướng.

---

## 10. Tuyên bố Sử dụng AI Hỗ trợ (AI Assistance)

Trong quá trình thực hiện đồ án, công cụ AI (coding assistant) được sử dụng với vai trò hỗ trợ kỹ thuật ở các khâu: rà soát cấu trúc module Python (`src/`), kiểm tra xử lý biên và chuẩn hóa mã nguồn vẽ biểu đồ (`matplotlib`), cũng như hỗ trợ biên tập trình bày báo cáo Markdown và tài liệu hóa. Toàn bộ mô hình hóa toán học (7 biến quyết định, hàm mục tiêu $F_2$, 2 ràng buộc $g_1, g_2$), bộ dữ liệu UCI thực tế, quy trình chạy thực nghiệm 40 trials + kiểm định 5 seeds, và toàn bộ số liệu định lượng trong `results/` đều được thực thi trực tiếp trên mã nguồn dự án và kiểm chứng độc lập.
