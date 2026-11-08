# DÀN Ý SLIDE BẢO VỆ ĐỒ ÁN (8 SLIDES) & KỊCH BẢN THUYẾT TRÌNH + DEMO (5–7 PHÚT)

**Tên đề tài:** Tối ưu hóa Đồng thời Siêu tham số và Ngưỡng Quyết định cho Random Forest trong Quản trị Rủi ro Tín dụng dưới Ràng buộc Chi phí Tài chính và Độ trễ  
**Tổng thời lượng mục tiêu:** **6 phút 00 giây** (Thuyết trình 8 slides: ~4 phút 30 giây | Live Demo trực tiếp: ~1 phút 30 giây).

---

## CẤU TRÚC 8 SLIDES & KỊCH BẢN THUYẾT TRÌNH

### Slide 1: Trang bìa & Thông điệp Cốt lõi *(0:00 – 0:25 | 25 giây)*
- **Nội dung hiển thị trên Slide:**
  - Tiêu đề đồ án tiếng Việt & tiếng Anh (`optimization-rf-credit-risk`).
  - Thông tin nhóm/tác giả, môn học *Thực hành Tối ưu hóa*, bộ dữ liệu benchmark **UCI Default of Credit Card Clients (30.000 hồ sơ)**.
  - **Callout kết quả nổi bật (3 con số vàng):**
    - $F_{2,\text{test}}$: `0.4033` $\longrightarrow$ **`0.5860`** (`+45.30%`)
    - Tổn thất tài chính: **`-22.74%`** (`4,468` $\longrightarrow$ `3,452`)
    - Độ trễ 6.000 mẫu: `27.35 ms` (Vi phạm) $\longrightarrow$ **`17.00 ms`** ($\le 20.0\text{ ms}$, **5/5 seeds khả thi**)
- **Kịch bản thuyết trình (Speaker Notes):**
  > "Xin chào thầy/cô và các bạn. Hôm nay em xin trình bày đồ án tối ưu hóa đồng thời siêu tham số và ngưỡng quyết định cho mô hình Random Forest trong bài toán Quản trị Rủi ro Tín dụng. Điểm cốt lõi của đồ án là giải quyết tình trạng mô hình mặc định vừa bỏ lọt nợ xấu nặng nề, vừa vi phạm trần độ trễ 20 mili-giây — và bộ giải Optuna Multivariate TPE đã giúp tăng $F_2$-score lên `0.5860`, giảm `22.74%` tổn thất tài chính và nén độ trễ xuống `17.00 ms` ổn định tuyệt đối 5/5 hạt giống."

---

### Slide 2: Bối cảnh Nghiệp vụ & Thất bại Kép của Baseline *(0:25 – 1:05 | 40 giây)*
- **Nội dung hiển thị trên Slide:**
  - **Hai bài toán thực tiễn tại ngân hàng:**
    1. *Chi phí bất đối xứng ($5:1$):* Bỏ lọt vỡ nợ ($FN$) tốn gấp 5 lần từ chối nhầm khách hàng tốt ($FP$), tức $\text{Cost} = \frac{5\cdot FN + FP}{N}$, nhưng vẫn phải giới hạn báo động giả $\text{FPR} \le 22\%$.
    2. *Ràng buộc SLA thời gian thực:* Thời gian chấm điểm `predict_proba` cho lô 6.000 khách hàng phải $\le 20.0\text{ ms}$.
  - **Vì sao Default Random Forest Baseline thất bại kép?**
    - Dữ liệu mất cân bằng (`22.12%` vỡ nợ), `class_weight=None` + $\tau=0.50$ $\implies$ `Recall = 37.00%`, bỏ lọt `836/1.327` ca vỡ nợ ($F_2 = 0.4033$, tổng chi phí `4,468`).
    - `max_depth=None`, `min_samples_leaf=1`, `n_estimators=100` $\implies$ cây phình sâu $\implies$ độ trễ `27.35 ms > 20.0 ms` (Vi phạm $100\%$).
- **Kịch bản thuyết trình:**
  > "Trong chấm điểm tín dụng, bỏ lọt một người vỡ nợ gây thiệt hại gấp 5 lần từ chối nhầm khách hàng tốt, đồng thời hệ thống cần phản hồi dưới 20 ms cho lô 6.000 hồ sơ. Khi chạy Random Forest mặc định trên dữ liệu chuẩn UCI, mô hình gặp thất bại kép: chỉ bắt được 37% ca vỡ nợ do ngưỡng 0.50 không có trọng số lớp, và 100 cây mọc sâu vô hạn khiến độ trễ vọt lên 27.35 ms, vi phạm hoàn toàn SLA."

---

### Slide 3: Mô hình hóa Toán học Bài toán Tối ưu *(1:05 – 1:50 | 45 giây)*
- **Nội dung hiển thị trên Slide:**
  - **7 biến quyết định $x \in \Omega$:**
    - 4 biến nguyên: $n_{\text{est}} \in [50, 250]$, $d_{\max} \in [4, 25]$, $s_{\text{split}} \in [2, 30]$, $s_{\text{leaf}} \in [1, 20]$.
    - 3 biến thực: $f_{\max} \in [0.2, 1.0]$, $w_{\text{pos}} \in [1.0, 6.0]$, ngưỡng $\tau \in [0.20, 0.80]$.
  - **Hàm mục tiêu tối thiểu hóa:** $f(x) = 1 - F_{2,\text{CV}}(x)$ (trọng số Recall gấp đôi Precision).
  - **2 Ràng buộc cứng:**
    - $g_1(x) = T_{\text{inf}}(x) - 20.0 \le 0$ (ms)
    - $g_2(x) = \text{FPR}_{\text{CV}}(x) - 0.22 \le 0$
  - **Hàm phạt bậc hai:** $F_{\text{penalized}}(x) = (1 - F_{2,\text{CV}}) + 5\max\left(0, \frac{T_{\text{inf}}-20}{20}\right)^2 + 10\max(0, \text{FPR}-0.22)^2$.
- **Kịch bản thuyết trình:**
  > "Chúng em mô hình hóa bài toán dưới dạng tối ưu phi tuyến hỗn hợp gồm 7 biến quyết định: 6 siêu tham số của Random Forest và biến thứ 7 là ngưỡng quyết định $\tau$, được tối ưu đồng thời thay vì tách rời. Hàm mục tiêu tối thiểu hóa $1 - F_2$ trên 3-Fold CV dưới hai ràng buộc cứng là độ trễ tối đa 20 ms và FPR tối đa 0.22, được tích hợp vào bộ giải thông qua hàm phạt ngoại biên bậc hai."

---

### Slide 4: Dữ liệu UCI & Quy trình Thực nghiệm Chống rò rỉ *(1:50 – 2:25 | 35 giây)*
- **Nội dung hiển thị trên Slide:**
  - **Bộ dữ liệu chuẩn UCI Credit Card Clients (Yeh & Lien, 2009):** 30.000 mẫu, 23 biến đặc trưng (`x1`–`x23`), 0 giá trị khuyết, tỷ lệ vỡ nợ `22.12%` (6.636 / 30.000).
  - **Sơ đồ Pipeline chống rò rỉ dữ liệu:**
    - `Stratified 80/20 Split (seed=42)` $\longrightarrow$ **Train (24.000)** dùng 3-Fold Stratified CV cho 40 trials | **Test (6.000)** khóa chặt chỉ đánh giá cuối cùng.
    - So sánh **Baseline** vs **Random Search (40 trials)** vs **Optuna Multivariate TPE (40 trials)**.
    - Giao thức đo độ trễ chuẩn: 1 warmup + trung bình 5 lần `time.perf_counter()` (`predict_proba` trên 6.000 mẫu, `n_jobs=-1`).
- **Kịch bản thuyết trình:**
  > "Dữ liệu sử dụng là bộ benchmark UCI gồm 30.000 khách hàng với 0 missing values. Chúng em chia Stratified 80/20: toàn bộ 40 trials của Random Search và Optuna Multivariate TPE chỉ chạy 3-Fold CV trên 24.000 mẫu Train, khóa hoàn toàn 6.000 mẫu Test để đánh giá độc lập sau cùng và đo độ trễ chuẩn hóa bằng trung bình 5 lần chạy sau warmup."

---

### Slide 5: Kết quả Hội tụ & Biên Pareto ($F_2$ vs Độ trễ) *(2:25 – 3:10 | 45 giây)*
- **Nội dung hiển thị trên Slide:**
  - **Hình ảnh:** Ghép 2 biểu đồ `../figures/01_convergence_plot.png` và `../figures/02_pareto_f2_latency.png`.
  - **Bảng đối chiếu nhanh (Test 6.000 mẫu):**
    - Baseline: `F2 = 0.4033` | `FPR = 0.0616` | `Cost = 4,468` | `Latency = 27.35 ms` (**Vi phạm**)
    - Random Search (`3/40` trials khả thi): `F2 = 0.5795` | `FPR = 0.2009` | `Cost = 3,479` | `Latency = 18.40 ms`
    - **Optuna TPE (`19/40` trials khả thi):** **`F2 = 0.5860`** | **`FPR = 0.2166`** | **`Cost = 3,452 (-22.74%)`** | **`Latency = 17.00 ms`**
- **Kịch bản thuyết trình:**
  > "Trên biểu đồ hội tụ bên trái và mặt phẳng Pareto bên phải, Optuna Multivariate TPE thể hiện ưu thế rõ rệt nhờ học được tương quan giữa các biến: tìm được 19/40 nghiệm khả thi (47.5%), cao gấp 6.3 lần so với 3/40 của Random Search. Trên tập Test độc lập, Optuna TPE đạt F2 bằng 0.5860, cắt giảm 22.74% tổn thất tài chính từ 4,468 xuống 3,452 và giữ độ trễ 17.00 ms nằm gọn trên đỉnh Biên Pareto khả thi."

---

### Slide 6: Giải mã Cấu hình Tối ưu & Độ nhạy Ngưỡng Quyết định *(3:10 – 3:55 | 45 giây)*
- **Nội dung hiển thị trên Slide:**
  - **Hình ảnh:** `../figures/03_threshold_cost_sensitivity.png`.
  - **Giải mã 3 cặp cơ chế của nghiệm Optuna TPE:**
    1. `n_estimators = 71` + `min_samples_leaf = 19` + `min_samples_split = 16` + `max_depth = 21`: Cắt 29% số cây và nén kích thước lá $\implies$ giảm **37.84%** độ trễ (`27.35` $\to$ `17.00 ms`), nhưng vẫn giữ đủ độ sâu cho tín hiệu phi tuyến (`ROC-AUC`: `0.7506` $\to$ `0.7728`).
    2. `max_features = 0.3589` (~8/23 biến mỗi nút): Tốt hơn `sqrt` (~4 biến) để bắt đúng các biến mạnh như `PAY_0` mà vẫn giữ đa dạng giữa 71 cây.
    3. `class_weight_pos = 4.112` + `tau = 0.4592`: Hiệp đồng kéo Recall từ `37.00%` lên `63.23%` (**+348 ca vỡ nợ được phát hiện**) mà vẫn dừng sát trần $\text{FPR} = 0.2166 \le 0.22$.
- **Kịch bản thuyết trình:**
  > "Tại sao cấu hình tối ưu của Optuna TPE lại đạt hiệu quả kép? Thứ nhất, giảm xuống 71 cây kết hợp min_samples_leaf = 19 giúp tỉa gọn cấu trúc lá, vừa chống overfit vừa tăng tốc truy vấn CPU giảm 38% độ trễ, trong khi max_depth = 21 và max_features = 0.3589 vẫn bảo toàn ROC-AUC ở mức 0.7728. Thứ hai, trọng số lớp 4.112 kết hợp tinh chỉnh ngưỡng $\tau^* = 0.4592$ trên đường cong độ nhạy giúp bắt thêm 348 ca vỡ nợ nhưng vẫn khóa chặt FPR ở mức 0.2166 dưới ngưỡng trần 0.22."

---

### Slide 7: Kiểm định Độ ổn định Đa hạt giống (5 Random Seeds) *(3:55 – 4:30 | 35 giây)*
- **Nội dung hiển thị trên Slide:**
  - **Hình ảnh:** `../figures/04_stability_boxplot.png`.
  - **Bảng tóm tắt 5 seeds (`[42, 100, 2024, 777, 999]`):**
    - **Optuna TPE:** `F2 = 0.5862 ± 0.0034` | `Latency = 16.37 ± 0.38 ms` | **Khả thi: `100%` (5/5)**
    - **Random Search:** `F2 = 0.5790 ± 0.0012` | `Latency = 19.03 ± 4.84 ms` (vọt `27.52 ms` tại seed 42) | **Khả thi: `80%` (4/5)**
    - **Baseline:** `F2 = 0.4039 ± 0.0023` | `Latency = 28.22 ± 0.36 ms` | **Khả thi: `0%` (0/5)**
- **Kịch bản thuyết trình:**
  > "Khi kiểm định lại qua 5 hạt giống ngẫu nhiên độc lập, một điểm rất đáng chú ý xuất hiện: Random Search dùng 98 cây nằm quá sát ngưỡng 20 ms nên tại seed 42 bị dao động lên 27.52 ms và mất tính khả thi (chỉ đạt 4/5). Trong khi đó, Optuna TPE với 71 cây duy trì biên an toàn hơn 3.6 ms, đạt độ trễ trung bình 16.37 ms với độ lệch chuẩn chỉ 0.38 ms và đạt 100% (5/5 seeds) khả thi."

---

### Slide 8: Kết luận, Hạn chế & Hướng phát triển *(4:30 – 4:50 | 20 giây + chuyển sang Demo)*
- **Nội dung hiển thị trên Slide:**
  - **Tổng kết:** Pipeline tối ưu đồng thời bằng Optuna Multivariate TPE đáp ứng đồng thời mục tiêu tài chính (-22.74% tổn thất), độ nhạy bắt nợ xấu (+45.30% $F_2$) và SLA vận hành (100% khả thi $\le 20\text{ ms}$).
  - **Hạn chế & Hướng mở rộng:**
    - Độ trễ phụ thuộc CPU thực thi $\to$ biên dịch ONNX / `treelite`.
    - Hàm chi phí 5:1 đồng nhất $\to$ mở rộng chi phí cá nhân hóa theo dư nợ (`LIMIT_BAL`).
    - Mở rộng sang LightGBM + Multi-objective TPE (`NSGA-II` / `MOTPE`).
- **Kịch bản thuyết trình:**
  > "Tổng kết lại, đồ án đã chứng minh giá trị của việc tối ưu đồng thời siêu tham số và ngưỡng quyết định dưới ràng buộc thực tế. Hướng mở rộng tiếp theo là biên dịch mô hình sang ONNX và dùng hàm chi phí gắn với hạn mức tín dụng từng khách hàng. Ngay sau đây em xin thực hiện phần demo ngắn trên hệ thống mã nguồn thực tế."

---

## HƯỚNG DẪN LIVE DEMO TRỰC TIẾP *(4:50 – 6:20 | ~1 phút 30 giây)*

> **Nguyên tắc demo trong 5–7 phút:** Không chạy lại toàn bộ 40 trials (vì 3-Fold CV x 80 trials mất thời gian chờ không cần thiết trên sân khấu). Thay vào đó, trình diễn cấu trúc repo sạch, kiểm chứng nhanh dữ liệu & đánh giá trực tiếp mô hình tối ưu `best_config.json` trên tập Test trong **< 2 giây**, và mở notebook kết quả.

### Bước 1: Hiển thị kết quả tổng hợp & cấu hình tối ưu đã lưu *(20 giây)*
```powershell
python -c "import pandas as pd, json; print(pd.read_csv('results/summary_comparison.csv')[['method','f2_test','fpr_test','total_cost_test','latency_ms_test','feasible_rate_5seeds']].to_string(index=False)); print('\nBest params:', json.load(open('results/best_config.json'))['best_params'])"
```
- **Điểm cần chỉ cho Hội đồng:** Chỉ thẳng các cột `f2_test` (`0.4033` $\to$ `0.5860`), `total_cost_test` (`4468` $\to$ `3452`), `latency_ms_test` (`27.35` $\to$ `17.00`), và `feasible_rate_5seeds` (`0.0` $\to$ `1.0`).

### Bước 2: Chạy suy luận trực tiếp Baseline vs Best Optuna TPE trên 6.000 mẫu Test *(40 giây)*
```powershell
python -c "import json; from src.config import BASELINE_CONFIG; from src.data_loader import get_train_test_split; from src.evaluate import evaluate_on_test; X_tr, X_te, y_tr, y_te, _ = get_train_test_split(); best = json.load(open('results/best_config.json'))['best_params']; print('Baseline:', {k: round(v,4) if isinstance(v,float) else v for k,v in evaluate_on_test(BASELINE_CONFIG, X_tr, y_tr, X_te, y_te).items() if k in ['f2_test','fpr_test','total_cost_test','latency_ms_test','is_feasible_test']}); print('Optuna TPE:', {k: round(v,4) if isinstance(v,float) else v for k,v in evaluate_on_test(best, X_tr, y_tr, X_te, y_te).items() if k in ['f2_test','fpr_test','total_cost_test','latency_ms_test','is_feasible_test']})"
```
- **Điểm nhấn trực tiếp:** Hội đồng thấy ngay thời gian thực thi thật trên CPU lúc bảo vệ: Baseline vượt 20 ms (`is_feasible_test: False`), còn cấu hình Optuna TPE chạy xong tức thì dưới 20 ms (`is_feasible_test: True`) với tổng chi phí giảm rõ rệt.

### Bước 3: Mở nhanh Notebook trực quan `notebooks/02_optimization_analysis.ipynb` *(30 giây)*
- Mở sẵn `notebooks/02_optimization_analysis.ipynb` trong VS Code / JupyterLab để lướt nhanh qua 4 biểu đồ 300 DPI (`01_convergence_plot.png` đến `04_stability_boxplot.png`) và bảng kiểm định 5 seeds phục vụ trả lời câu hỏi Q&A.

---

## DỰ PHÒNG CÂU HỎI PHẢN BIỆN (Q&A CHEAT SHEET)

1. **Hỏi:** *Tại sao lại dùng hàm phạt đơn mục tiêu ($F_{\text{penalized}}$) mà không dùng trực tiếp thuật toán đa mục tiêu như NSGA-II?*  
   **Đáp:** Ngân sách thực nghiệm giới hạn ở 40 trials với 3-Fold CV cho mỗi trial; thuật toán tiến hóa đa mục tiêu (NSGA-II) thường cần hàng trăm đến hàng nghìn lần đánh giá để hội tụ quần thể. Hơn nữa trong nghiệp vụ, ngưỡng $20.0\text{ ms}$ và $\text{FPR} \le 0.22$ là ngưỡng SLA/rủi ro cứng, nên chuyển về bài toán tối ưu đơn mục tiêu có ràng buộc qua Optuna Multivariate TPE cho tốc độ hội tụ vượt trội (19/40 trials khả thi ngay trong 40 trials).
2. **Hỏi:** *Tại sao FPR trên Test là `0.2166` khá sát `0.22`? Nếu sang dữ liệu mới FPR bị nhích qua `0.22` thì sao?*  
   **Đáp:** Trên cả 5 seeds kiểm định (`stability_multiseed.csv`), FPR dao động trong khoảng hẹp `0.2108 – 0.2166` (trung bình `0.2134`), tức $5/5$ seeds đều nằm dưới `0.22`. Nếu ngân hàng muốn biên an toàn FPR rộng hơn nữa trong production, có thể siết `MAX_FPR = 0.20` khi tối ưu hoặc dịch chuyển nhẹ ngưỡng $\tau$ lên `0.47` dựa trên đường cong độ nhạy ở Hình 3.
3. **Hỏi:** *Việc gán trọng số `class_weight_pos = 4.112` và hạ ngưỡng `tau = 0.4592` có dư thừa nhau không?*  
   **Đáp:** Không dư thừa mà bổ trợ cho nhau: `class_weight_pos` thay đổi cách hàm Gini chia nút bên trong cây quyết định (tức làm thay đổi **thứ hạng xác suất** và ROC-AUC tăng từ `0.7506` lên `0.7728`), còn $\tau$ quyết định **điểm cắt nhị phân** trên xác suất đầu ra để khớp chính xác vào biên $\text{FPR} \le 0.22$. Kết hợp cả hai mới tạo được $F_{2,\text{test}} = 0.5860$.
