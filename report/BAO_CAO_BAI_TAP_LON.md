# TRƯỜNG ĐẠI HỌC VĂN LANG
## KHOA CÔNG NGHỆ THÔNG TIN — CHUYÊN NGÀNH TRÍ TUỆ NHÂN TẠO

---

# BÁO CÁO BÀI TẬP LỚN CÁ NHÂN
## MÔN HỌC: NHẬP MÔN TỐI ƯU HÓA

**Đề tài:**  
**Tối ưu hóa siêu tham số mô hình Random Forest trong bài toán đánh giá rủi ro tín dụng**  
*(Joint Constrained Hyperparameter and Decision Threshold Optimization for Random Forest in Credit Risk Management under Deterministic Complexity and Business Risk Constraints)*

- **Sinh viên thực hiện:** Phạm Nhật Minh
- **MSSV:** `2474802010240`
- **Đơn vị:** Khoa Công nghệ thông tin — Chuyên ngành Trí tuệ nhân tạo, Trường Đại học Văn Lang
- **Giảng viên hướng dẫn:** Thạc sĩ Nguyễn Thị Diễm Anh
- **Bộ dữ liệu chuẩn:** UCI Default of Credit Card Clients (Yeh & Lien, 2009 — 30.000 khách hàng, `CC BY 4.0`)
- **GitHub Repository:** `https://github.com/nhatminh31082k-gif/optimization-rf-credit-risk` *(Release/Tag: `v1.0`)*

---

## CHƯƠNG 1. ĐẶT VẤN ĐỀ

### 1.1. Bối cảnh thực tiễn trong Quản trị Rủi ro Tín dụng
Trong nghiệp vụ cấp tín dụng bán lẻ tại ngân hàng, hệ thống chấm điểm tín dụng (Credit Scoring) phải phân loại hàng nghìn hồ sơ mỗi ngày thành hai nhóm: trả nợ đúng hạn (`y = 0`) và vỡ nợ tháng kế tiếp (`y = 1`). Khác với các bài toán phân loại cân bằng thông thường, sai lầm dự báo trong tài chính mang tính **bất đối xứng sâu sắc**:
- **Sai lầm loại II (False Negative — $FN$):** Phê duyệt nhầm cho khách hàng sẽ vỡ nợ, gây mất vốn gốc, lãi vay và phát sinh chi phí thu hồi nợ xấu.
- **Sai lầm loại I (False Positive — $FP$):** Từ chối nhầm khách hàng tốt, gây mất chi phí cơ hội lãi suất và giảm trải nghiệm khách hàng.

Trong thực tiễn quản trị rủi ro bán lẻ, thiệt hại của một ca $FN$ thường được định lượng gấp **5 lần** một ca $FP$ ($C_{FN}=5.0, C_{FP}=1.0$). Tuy nhiên, ngân hàng không thể từ chối ồ ạt mọi hồ sơ nghi ngờ để kéo $FN$ về 0 vì sẽ làm tỷ lệ báo động giả ($\text{FPR}$) tăng vọt, phá vỡ mục tiêu tăng trưởng khách hàng. Do đó, nghiệp vụ đặt ra giới hạn trần báo động giả $\text{FPR} \le 0.22$. Song song đó, hạ tầng chấm điểm trực tuyến đòi hỏi mô hình có cấu trúc gọn nhẹ, kiểm soát chặt tổng số nút cây ($N_{\text{nodes}} \le 100{,}000$) nhằm duy trì bộ nhớ nhỏ gọn và độ trễ suy luận thấp, ổn định trên mọi môi trường phần cứng.

### 1.2. Thất bại kép của mô hình mặc định và động lực tối ưu hóa
Thực nghiệm đối chứng trên bộ dữ liệu chuẩn UCI Credit Card Clients (tỷ lệ vỡ nợ $22.12\%$) chỉ ra rằng cả hai cấu hình Random Forest cơ sở không tối ưu đều thất bại toàn diện:
1. **`Baseline_Default`** (`class_weight=None`, $\tau=0.50$, `max_depth=None`, `min_samples_leaf=1`): Chỉ đạt $F_{2,\text{test}} = 0.4039 \pm 0.0016$ (bỏ sót tới $63.0\%$ khách hàng vỡ nợ ở `seed=42`, tổng chi phí `4,468` trên 6.000 mẫu), đồng thời rừng 100 cây không giới hạn độ sâu phình to tới **`692,925 ± 1,149` nút cây** (vượt trần `100,000` nút gần **7 lần**, độ trễ đơn luồng `64.88 ± 1.57 ms`).
2. **`Baseline_Balanced`** (`class_weight='balanced'`, $\tau=0.50$): Cách khắc phục kinh điển bằng cân bằng trọng số lớp mà không điều chuẩn lá và không tối ưu ngưỡng thậm chí làm $F_{2,\text{test}}$ **tụt xuống `0.3819 ± 0.0025`** và đẩy quy mô rừng cây lên **`770,807 ± 329` nút**.

### 1.3. Mục tiêu và Câu hỏi tối ưu
Đồ án chuyển hóa bài toán quản trị rủi ro tín dụng thành bài toán **tối ưu hóa phi tuyến hỗn hợp có ràng buộc** nhằm trả lời trực tiếp ba câu hỏi:
1. Làm thế nào để tối ưu **đồng thời** 6 siêu tham số cấu trúc/trọng số của Random Forest và ngưỡng quyết định $\tau$ sao cho cực đại hóa $F_2$-score, cắt giảm chi phí tài chính 5:1 mà vẫn thỏa mãn hai ràng buộc cứng $N_{\text{nodes}} \le 100{,}000$ và $\text{FPR} \le 0.22$?
2. Dưới cùng ngân sách đánh giá (40 trials/seed trên 3 seeds độc lập), **Optuna Multivariate TPE** có vượt trội một cách nhất quán và công bằng so với **Random Search** và hai mốc Baseline về chất lượng nghiệm, tỷ lệ tìm vùng khả thi và chi phí tính toán hay không?
3. Nghiệm tìm được trên Cross-Validation khái quát hóa ràng buộc sang tập Kiểm thử độc lập ra sao, đâu là các trường hợp sai sót điển hình (*failure cases*), và điều kiện triển khai thực tế là gì?

---

## CHƯƠNG 2. MÔ HÌNH HÓA BÀI TOÁN

### 2.1. Vector biến quyết định ($x \in \Omega$)
Bài toán tìm vector biến quyết định 7 chiều $x = (n_{\text{est}}, d_{\max}, s_{\text{split}}, s_{\text{leaf}}, f_{\max}, w_{\text{pos}}, \tau) \in \Omega$ gồm 4 biến nguyên rời rạc và 3 biến thực liên tục:

$$
\Omega = \begin{cases}
n_{\text{est}} \in \{50, 51, \dots, 250\} \subset \mathbb{Z}^+ & \text{(`n_estimators`: số cây trong rừng)} \\
d_{\max} \in \{4, 5, \dots, 25\} \subset \mathbb{Z}^+ & \text{(`max_depth`: độ sâu tối đa mỗi cây)} \\
s_{\text{split}} \in \{2, 3, \dots, 30\} \subset \mathbb{Z}^+ & \text{(`min_samples_split`: số mẫu tối thiểu tách nút)} \\
s_{\text{leaf}} \in \{1, 2, \dots, 20\} \subset \mathbb{Z}^+ & \text{(`min_samples_leaf`: số mẫu tối thiểu tại nút lá)} \\
f_{\max} \in [0.20, 1.00] \subset \mathbb{R} & \text{(`max_features`: tỷ lệ đặc trưng xét mỗi phép chia)} \\
w_{\text{pos}} \in [1.00, 6.00] \subset \mathbb{R} & \text{(`class_weight` lớp `1`; lớp `0` cố định bằng 1.0)} \\
\tau \in [0.20, 0.80] \subset \mathbb{R} & \text{(`decision_threshold`: } \hat{y}_i = \mathbb{I}(\hat{p}_i \ge \tau)\text{)}
\end{cases}
$$

Việc đưa đồng thời $w_{\text{pos}}$ và $\tau$ vào chung không gian tìm kiếm là bắt buộc vì $w_{\text{pos}}$ thay đổi trọng số Gini trong lúc xây cây (làm dịch chuyển phân phối xác suất hậu nghiệm $\hat{p}_i$), do đó ngưỡng cắt tối ưu $\tau$ phụ thuộc chặt chẽ vào $w_{\text{pos}}$.

### 2.2. Hàm mục tiêu ($f(x)$) và Thước đo chi phí tài chính
Vì bỏ lọt vỡ nợ nghiêm trọng hơn từ chối nhầm, hàm mục tiêu chọn $F_2$-score ($\beta = 2$, đặt trọng số Recall gấp đôi Precision) đánh giá trên 3-Fold Stratified Cross-Validation của tập huấn luyện, quy về bài toán cực tiểu hóa:

$$
\min_{x \in \Omega} \; f(x) = 1 - F_{2,\text{CV}}(x), \qquad F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}} = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}
$$

Song song đó, chi phí tổn thất tài chính kỳ vọng trên mỗi khách hàng theo tỷ lệ bất đối xứng $5:1$ được theo dõi trực tiếp:

$$
\text{Expected Cost}(x) = \frac{5 \cdot FN + 1 \cdot FP}{N}, \qquad \text{Total Cost}(x) = 5 \cdot FN + 1 \cdot FP
$$

### 2.3. Ràng buộc tất định ($g_1(x), g_2(x)$) và Hàm phạt ngoại biên
Một thiết kế cốt lõi của bài toán là **loại bỏ hoàn toàn thời gian wall-clock ra khỏi hàm mục tiêu tối ưu**. Đo thời gian chạy trực tiếp (`time.perf_counter()` đa luồng) chịu nhiễu lớn từ tiến trình nền hệ điều hành và tải CPU, phá vỡ tính tái lập và làm sai lệch quá trình học hậu nghiệm của bộ tối ưu Bayes. Thay vào đó, đồ án sử dụng hai ràng buộc bất đẳng thức cứng **tất định 100%** (bất biến trên mọi cấu hình phần cứng):

$$
\begin{aligned}
g_1(x) &= N_{\text{nodes}}(x) - 100{,}000 \le 0, && N_{\text{nodes}}(x) = \frac{1}{K}\sum_{k=1}^{K}\sum_{b=1}^{n_{\text{est}}} \text{node\_count}(T_{k,b}) \\
g_2(x) &= \text{FPR}_{\text{CV}}(x) - 0.22 \le 0, && \text{FPR} = \frac{FP}{FP + TN}
\end{aligned}
$$

- **Cơ sở định lượng chọn ngưỡng $N_{\max} = 100{,}000$:** Khảo sát 60 cấu hình lấy mẫu ngẫu nhiên trên $\Omega$ (3-Fold CV) cho thấy `Baseline_Default` có `463,048` nút và `Baseline_Balanced` có `518,814` nút. Tại ngưỡng `100,000` nút, $58.3\%$ không gian mẫu thỏa mãn $g_1(x) \le 0$ và **$38.3\%$ thỏa mãn đồng thời cả $g_1, g_2$** — nằm đúng vùng cân bằng lý tưởng ($30\%–60\%$) để đánh giá năng lực tìm kiếm có ràng buộc mà vẫn nén quy mô mô hình gấp 5–7 lần so với Baseline.
- **Hàm mục tiêu phạt bậc hai:** Tích hợp ràng buộc vào bộ giải đơn mục tiêu thông qua hàm phạt chuẩn hóa không đối xứng:

$$
F_{\text{penalized}}(x) = \left(1 - F_{2,\text{CV}}(x)\right) + \lambda_1 \cdot \max\left(0, \frac{N_{\text{nodes}}(x) - 100{,}000}{100{,}000}\right)^2 + \lambda_2 \cdot \max\left(0, \text{FPR}_{\text{CV}}(x) - 0.22\right)^2
$$

với $\lambda_1 = 5.0$ và $\lambda_2 = 10.0$. Trong miền khả thi ($g_1 \le 0 \land g_2 \le 0$), hai số hạng phạt triệt tiêu về 0 nên $F_{\text{penalized}}(x) \equiv 1 - F_{2,\text{CV}}(x)$. Độ trễ suy luận đơn luồng (`n_jobs=1`, 3 warmup + trung vị 20 lần đo) chỉ được ghi nhận riêng để báo cáo thực nghiệm.

### 2.4. Giả định bài toán (Assumptions)
1. **Tính dừng phân phối (i.i.d.):** Dữ liệu huấn luyện và kiểm thử được rút từ cùng phân phối rủi ro tín dụng, được bảo toàn tỷ lệ lớp qua phân chia Stratified.
2. **Chi phí đồng nhất theo đầu người:** Trọng số $5:1$ áp dụng đồng đều cho mọi hồ sơ (chưa nhân trọng số theo hạn mức `LIMIT_BAL` hay dư nợ thực tế từng khách hàng).
3. **Đại diện độ phức tạp suy luận:** Tổng số nút cây $N_{\text{nodes}}$ là đại lượng proxy tất định phản ánh trực tiếp dung lượng bộ nhớ và chi phí duyệt cây của Random Forest.
4. **Hàm mục tiêu hộp đen không khả vi:** Do tồn tại biến nguyên ($n_{\text{est}}, d_{\max}, s_{\text{split}}, s_{\text{leaf}}$) và hàm đếm bậc thang ($F_2, \text{FPR}$), bài toán không có gradient giải tích và phù hợp với tối ưu hóa hộp đen (Black-box Optimization).

---

## CHƯƠNG 3. PHƯƠNG PHÁP

### 3.1. Hai mô hình cơ sở (Baselines)
Để đo lường khách quan đóng góp thực sự của tối ưu hóa đồng thời, hai cấu hình cơ sở được thiết lập:
- **`Baseline_Default`:** Cấu hình chuẩn của `scikit-learn` (`n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features='sqrt', class_weight=None, tau=0.50`).
- **`Baseline_Balanced`:** Giữ nguyên cấu trúc mặc định nhưng bật `class_weight='balanced'` ($\tau=0.50$) nhằm tách bạch xem việc xử lý mất cân bằng lớp đơn giản có đủ thay thế HPO hay không.

### 3.2. Tìm kiếm Ngẫu nhiên (Random Search)
`Random Search` (`optuna.samplers.RandomSampler`) lấy mẫu độc lập và đồng đều các tọa độ $x^{(t)} \sim \mathcal{U}(\Omega)$ trong ngân sách $T = 40$ trials. Ưu điểm là cài đặt đơn giản, không phụ thuộc giả định trơn của hàm mục tiêu và dễ song song hóa. Tuy nhiên, vì không khai thác lịch sử các trial trước đó, xác suất rơi vào vùng giao hẹp thỏa mãn đồng thời hai ràng buộc trong không gian 7 chiều bị giới hạn.

### 3.3. Tối ưu hóa Bayes bằng Optuna Multivariate TPE
**Tree-structured Parzen Estimator (TPE)** (Bergstra et al., 2011; Akiba et al., 2019; Watanabe, 2023) là thuật toán tối ưu hóa tuần tự dựa trên mô hình (SMBO) phù hợp với không gian hỗn hợp nguyên–thực. Thay vì mô hình hóa trực tiếp $p(y \mid x)$ như Gaussian Process, TPE mô hình hóa hai mật độ điều kiện $p(x \mid y)$:
1. **Phân tách theo ngưỡng phân vị $\gamma$:** Từ lịch sử quan sát $\mathcal{D}_{t-1} = \{(x^{(i)}, y^{(i)})\}_{i=1}^{t-1}$ với $y^{(i)} = F_{\text{penalized}}(x^{(i)})$, chọn ngưỡng $y^*$ là phân vị mức $\gamma \in (0, 1)$ sao cho $p(y < y^*) = \gamma$ (trong Optuna, số lượng mẫu tốt tăng theo quy tắc $\min(\lceil 0.1 \cdot n \rceil, 25)$).
2. **Ước lượng mật độ hạt nhân $l(x)$ và $g(x)$:** Chia tập lịch sử thành nhóm nghiệm tốt ($y < y^*$) và nhóm nghiệm kém ($y \ge y^*$) để xây dựng hai ước lượng mật độ hạt nhân (KDE):

$$
p(x \mid y) = \begin{cases} l(x), & \text{nếu } y < y^* \\ g(x), & \text{nếu } y \ge y^* \end{cases}
$$

3. **Tối đa hóa kỳ vọng cải thiện (Expected Improvement — EI):** Với mức tham chiếu $y^*$, hàm thu nạp EI có dạng:

$$
\text{EI}_{y^*}(x) = \int_{-\infty}^{y^*} (y^* - y)\, p(y \mid x)\, dy = \frac{\int_{-\infty}^{y^*} (y^* - y)\, p(x \mid y)\, p(y)\, dy}{\gamma l(x) + (1-\gamma) g(x)} \propto \left(\gamma + \frac{g(x)}{l(x)}(1-\gamma)\right)^{-1}
$$

Do đó, tối đa hóa $\text{EI}_{y^*}(x)$ **tương đương tuyệt đối với tối đa hóa tỷ số mật độ**:

$$
x^{(t)} = \arg\max_{x \in \Omega} \frac{l(x)}{g(x)}
$$

4. **Vai trò của `multivariate=True`:** TPE nguyên thủy giả định các biến độc lập ($l(x) = \prod_j l_j(x_j)$), bỏ qua tương quan chéo. Phiên bản **Multivariate TPE** (Falkner et al., 2018) ước lượng mật độ đồng thời trên toàn bộ vector 7 chiều, nhờ đó học trực tiếp hai cặp tương quan sống còn của bài toán: (i) tổ hợp $(n_{\text{est}}, d_{\max}, s_{\text{leaf}})$ để khóa $N_{\text{nodes}} \le 100{,}000$, và (ii) cặp $(w_{\text{pos}}, \tau)$ để giữ $\text{FPR} \le 0.22$ sát biên tối ưu $F_2$. Trong mỗi seed, 10 trials đầu (`0..9`) là pha khởi động ngẫu nhiên (startup trials) hoàn toàn trùng khớp với Random Search, 30 trials sau (`10..39`) do Multivariate TPE dẫn hướng.

---

## CHƯƠNG 4. DỮ LIỆU & THIẾT KẾ THỰC NGHIỆM

### 4.1. Nguồn gốc, Phiên bản, Bản quyền và Đặc điểm Dữ liệu
Đồ án sử dụng bộ dữ liệu benchmark công khai **Default of Credit Card Clients Dataset** (Đài Loan, 04–09/2005) do I-Cheng Yeh & Che-hui Lien (2009) công bố trên *Expert Systems with Applications* (36(2), 2473–2480):
- **Nguồn chính thức:** UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients`), **DOI:** `10.24432/C55S3H`.
- **Phân phối tái lập trên OpenML:** Dataset ID **`42477`** (`default-of-credit-card-clients`, Version `1`, nạp trực tiếp qua `fetch_openml(data_id=42477)`).
- **Quyền sử dụng (License):** **`CC BY 4.0`** (dữ liệu đã ẩn danh hoàn toàn, không chứa PII, được phép công khai trên GitHub kèm trích dẫn nguồn).
- **Cấu trúc & EDA:** Gồm **30.000 hồ sơ** và **24 cột** (23 đặc trưng số nguyên `x1`–`x23`: hạn mức `LIMIT_BAL`, nhân khẩu học `SEX/EDUCATION/MARRIAGE/AGE`, lịch sử trả nợ 6 tháng `PAY_0`–`PAY_6`, sao kê `BILL_AMT1`–`6`, thanh toán `PAY_AMT1`–`6`; cùng 1 nhãn nhị phân `y`). Không có giá trị khuyết (`0` missing). Phân bố lớp mất cân bằng **3.52 : 1** (`6.636` vỡ nợ = `22.12%`, `23.364` bình thường = `77.88%`). Biến `PAY_0` mang tín hiệu phi tuyến rất mạnh: nhóm trả đúng hạn (`PAY_0 <= 0`) chỉ có tỷ lệ vỡ nợ $12.8\%–16.8\%$, nhưng trễ hạn 1, 2 và 3 tháng lần lượt vọt lên **$33.95\%$**, **$69.14\%$** và **$75.78\%$**.

### 4.2. Thiết kế Thực nghiệm Công bằng và Chống Rò rỉ Dữ liệu
Toàn bộ thí nghiệm được chuẩn hóa trong `src/` theo quy trình chống rò rỉ nghiêm ngặt:
- **Phân chia dữ liệu (`src/data_loader.py`):** Chuyển đặc trưng sang `float32`, chia Stratified Train/Test tỷ lệ `80% / 20%` (`SEED = 42`) tạo **24.000 mẫu Train** (5.309 vỡ nợ = $22.12\%$) và **6.000 mẫu Test độc lập** (1.327 vỡ nợ = $22.12\%$). Tập Test bị khóa hoàn toàn trong suốt quá trình tối ưu và phân tích độ nhạy ngưỡng.
- **Đánh giá nội bộ (CV) & Ngân sách:** Tất cả 4 phương pháp dùng chung 3-Fold Stratified CV trên 24.000 mẫu Train (16.000 train / 8.000 val mỗi fold). Random Search và Optuna TPE cùng có ngân sách `N_TRIALS = 40` trials/seed.
- **Đa hạt giống cho bộ tối ưu (3 Optimization Seeds):** Để tránh sai lệch kết luận do chỉ chạy 1 seed với thuật toán stochastic, cả 4 phương pháp được chạy qua **3 optimization seeds độc lập `OPT_SEEDS = [42, 100, 2024]`** (tổng 120 trials/bộ giải), ghi nhận thời gian tìm kiếm thuần `search_runtime_sec` (đã tách riêng thời gian đo độ trễ báo cáo) và báo cáo `Mean ± Std`.
- **Chọn phương pháp thắng tự động & Nguồn kết quả duy nhất:** Phương pháp chiến thắng được chọn hoàn toàn tự động theo trung bình `f2_cv` khả thi cao nhất qua 3 seeds (`select_winning_method`, không hardcode). Mọi đánh giá trên tập Test đi qua bộ đệm `evaluate_on_test_cached` để mỗi cặp `(config, seed)` chỉ chạy đúng 1 lần, loại bỏ hoàn toàn sai lệch số liệu giữa các file CSV/JSON.
- **Độ nhạy ngưỡng trên OOF Train & Ổn định 5 seeds RF:** Quét 81+1 mức ngưỡng $\tau \in [0.10, 0.90]$ trên **Out-of-Fold predictions của 24.000 mẫu Train** (tuyệt đối không dùng tập Test). Cấu hình đại diện `seed=42` của cả 4 phương pháp tiếp tục được kiểm định độ ổn định huấn luyện RF trên 5 seeds `STABILITY_SEEDS = [42, 100, 2024, 777, 999]`.
- **Môi trường & Đo độ trễ báo cáo:** `Windows 11`, `Python 3.13.2`, `scikit-learn 1.8.0`, `optuna 5.0.0`, `numpy 2.2.4`, `pandas 2.3.3`. Hàm `measure_inference_latency_ms` chạy cố định đơn luồng **`n_jobs=1`**, thực hiện **3 lần warmup** và lấy **trung vị (`np.median`) của 20 lần đo** trên lô chuẩn 6.000 mẫu để loại bỏ nhiễu CPU.

---

## CHƯƠNG 5. KẾT QUẢ THỰC NGHIỆM

### 5.1. Kiểm chứng Công bằng 10 Startup Trials (`0..9`)
Trước khi so sánh kết quả, hệ thống chạy tự động hàm `verify_startup_trials_match` đối chiếu 10 trials khởi động đầu tiên giữa `trials_random_search.csv` và `trials_optuna_tpe.csv` trên cả 3 optimization seeds:

| Optimization Seed | Số trial kiểm tra | Khớp 7 tham số | `max \|ΔF2_cv\|` | `max \|ΔTotalNodes\|` | Khớp `is_feasible` | Tương quan độ trễ 1T | Kết luận |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | 10 (`0..9`) | 10/10 | `0.00e+00` | `0.00e+00` | **10 / 10** | `r = 0.9985` | **PASS** |
| `100` | 10 (`0..9`) | 10/10 | `0.00e+00` | `0.00e+00` | **10 / 10** | `r = 0.9991` | **PASS** |
| `2024` | 10 (`0..9`) | 10/10 | `0.00e+00` | `0.00e+00` | **10 / 10** | `r = 0.9997` | **PASS** |

Kết quả xác nhận 100% tính tất định và công bằng tuyệt đối ở giai đoạn khởi động giữa hai bộ tối ưu.

### 5.2. So sánh Định lượng Đa hạt giống (3 Seeds `Mean ± Std`) và Cấu hình Đại diện
Bảng 5.1 tổng hợp kết quả từ `results/summary_comparison.csv` qua 3 optimization seeds `[42, 100, 2024]`:

| Phương pháp | `best_f2_cv` (Mean ± Std) | Tỷ lệ khả thi (`feasible_rate`) | `f2_test` (Mean ± Std) | `fpr_test` (Mean ± Std) | `roc_auc_test` (Mean ± Std) | `pr_auc_test` (Mean ± Std) | Chi phí Test / KH | `total_nodes_test` (Mean ± Std) | Độ trễ 1T Test (ms) | Search time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_Default`** | `0.4111 ± 0.0067` | `0.00%` | `0.4039 ± 0.0016` | `0.0630 ± 0.0012` | `0.7529 ± 0.0021` | `0.5313 ± 0.0006` | `0.7446 ± 0.0016` | `692,925 ± 1,149` | `64.88 ± 1.57` | `0.85 ± 0.03` |
| **`Baseline_Balanced`** | `0.3840 ± 0.0027` | `0.00%` | `0.3819 ± 0.0025` | `0.0569 ± 0.0008` | `0.7539 ± 0.0018` | `0.5303 ± 0.0010` | `0.7660 ± 0.0031` | `770,807 ± 329` | `64.53 ± 0.36` | `0.83 ± 0.03` |
| **`Random Search`** | `0.5795 ± 0.0034` | `34.17% ± 12.33%` | `0.5764 ± 0.0029` | `0.1964 ± 0.0041` | `0.7698 ± 0.0059` | **`0.5487 ± 0.0004`** | `0.5827 ± 0.0028` | `48,552 ± 73,349` | `27.06 ± 23.29` | `82.13 ± 3.84` |
| **`Optuna TPE`** *(Thắng)* | **`0.5873 ± 0.0060`** | **`47.50% ± 20.46%`** | **`0.5835 ± 0.0041`** | `0.2138 ± 0.0098` | **`0.7721 ± 0.0043`** | `0.5469 ± 0.0032` | **`0.5779 ± 0.0029`** | `49,509 ± 44,013` | `27.28 ± 5.49` | **`60.53 ± 12.10`** |

Bộ chọn động xác định **Optuna TPE** là phương pháp thắng với $F_{2,\text{CV}} = 0.5873 \pm 0.0060$ và $F_{2,\text{test}} = 0.5835 \pm 0.0041$ — vượt trội Random Search trên **cả 3/3 seeds** (`0.5882` vs `0.5795`; `0.5810` vs `0.5760`; `0.5813` vs `0.5738`), đồng thời đạt tỷ lệ trial khả thi cao hơn (`47.50%` vs `34.17%`) và thời gian tìm kiếm nhanh hơn **26.3%** (`60.53 s` vs `82.13 s`).

Bảng 5.2 trình bày **Ma trận Nhầm lẫn và Chỉ số chi tiết trên 6.000 mẫu Test** của cấu hình đại diện tại `seed = 42` (`1.327` ca vỡ nợ, `4.673` khách hàng tốt):

| Phương pháp (`seed = 42`) | TN | FP | FN | TP | Recall / Precision | $F_{2,\text{test}}$ | $\text{FPR}_{\text{test}}$ | Tổng chi phí ($5FN+FP$) | `total_nodes_test` | Độ trễ 1T | Khả thi Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_Default`** | `4,385` | `288` | `836` | `491` | `37.00%` / `63.03%` | `0.4033` | `0.0616` | `4,468` | `693,842` | `66.51 ms` | `False` |
| **`Baseline_Balanced`** | `4,410` | `263` | `863` | `464` | `34.97%` / `63.82%` | `0.3844` | `0.0563` | `4,578` | `770,452` | `64.34 ms` | `False` |
| **`Random Search`** | `3,734` | `939` | `508` | `819` | `61.72%` / `46.59%` | `0.5795` | `0.2009` | `3,479` (`-22.14%`) | **`9,934`** | **`16.53 ms`** | **`True`** |
| **`Optuna TPE`** | `3,621` | `1,052` | **`479`** | **`848`** | **`63.90%`** / `44.63%` | **`0.5882`** | `0.2251` | **`3,447` (`-22.85%`)** | `22,669` (`-96.73%`) | `21.02 ms` | `False` *(FPR)* |

So với `Baseline_Default`, nghiệm đại diện của Optuna TPE (`n_est=87, max_depth=8, min_samples_split=2, min_samples_leaf=12, max_features=0.5786, w_pos=5.3094, tau=0.5392`) phát hiện thêm **+357 ca vỡ nợ** (`TP`: 491 $\to$ 848), cắt giảm **22.85%** tổn thất tài chính (`4,468 -> 3,447`, tiết kiệm `1,021` đơn vị) và nén quy mô rừng cây giảm **96.73%** (`693,842 -> 22,669` nút; độ trễ đơn luồng giảm từ `66.51 ms` xuống `21.02 ms`).

### 5.3. Phân tích Hội tụ Đa hạt giống & Biên Pareto
![Biểu đồ Hội tụ Đa hạt giống](../figures/01_convergence_plot.png)
*Hình 5.1: Đường hội tụ `Mean ± Std` qua 3 optimization seeds của hàm mục tiêu phạt $F_{\text{penalized}}$ (trái, thang log) và $F_{2,\text{CV}}$ khả thi tốt nhất (phải).*

Hình 5.1 minh họa trực quan tính công bằng: trong 10 trials đầu tiên (bên trái đường kẻ dọc), hai đường cong của Random Search và Optuna TPE **chồng khít 100%**. Ngay từ trial 11 khi Multivariate TPE bắt đầu lấy mẫu từ tỷ số $l(x)/g(x)$, đường hội tụ $F_{2,\text{CV}}$ khả thi của Optuna TPE bứt tốc rõ rệt (đạt trung bình `~0.583` ngay ở trial 18), trong khi Random Search phải đợi tới trial 28 mới tiệm cận `0.5795` với dải phương sai rộng hơn.

![Biểu đồ Đánh đổi F2 và Tổng số nút cây](../figures/02_pareto_f2_latency.png)
*Hình 5.2: Mặt phẳng đánh đổi giữa $F_{2,\text{CV}}$ và Tổng số nút cây tất định (`seed=42`) cùng Biên Pareto khả thi.*

Trên Hình 5.2, cả hai mốc Baseline (`463k` và `519k` nút) nằm hoàn toàn tách biệt về phía vi phạm bên phải. Trong 40 trials của `seed=42`, Optuna TPE đưa được **28/40 (70.0%)** nghiệm vào vùng khả thi (so với 17/40 = 42.5% của Random Search), với nghiệm tối ưu chiếm lĩnh đỉnh **Biên Pareto khả thi** tại `(20,688 nút, F2_cv = 0.5942)`.

### 5.4. Độ nhạy Ngưỡng trên OOF Train & Độ ổn định 5 Seeds RF
![Phân tích Độ nhạy Ngưỡng trên OOF Tập Train](../figures/03_threshold_cost_sensitivity.png)
*Hình 5.3: Biến thiên của $F_2$-score, $\text{FPR}$ và Chi phí kỳ vọng theo ngưỡng $\tau \in [0.10, 0.90]$ tính hoàn toàn trên 24.000 mẫu OOF Tập Train (không dùng Test).*

Hình 5.3 khẳng định vai trò không thể thay thế của tối ưu ngưỡng $\tau$: trên cấu hình đã gán trọng số lớn `class_weight_pos = 5.3094`, nếu giữ nguyên ngưỡng mặc định $\tau = 0.5000$, $\text{FPR}_{\text{OOF}}$ vọt lên **`0.2862 > 0.22`** (vi phạm nặng). Optuna TPE tự động nâng ngưỡng lên chính xác $\tau^* = 0.5392$, đưa mô hình về đúng ranh giới vùng xanh khả thi ($\text{FPR}_{\text{OOF}} = 0.2190 \le 0.22$, $F_{2,\text{OOF}} = 0.5942$, chi phí `0.5650`/KH).

![Kiểm định Độ ổn định 5 Seeds RF](../figures/04_stability_boxplot.png)
*Hình 5.4: Phân phối $F_{2,\text{test}}$ và Độ trễ đơn luồng (`n_jobs=1`, median 20 lần) của 4 phương pháp qua 5 hạt giống RF `[42, 100, 2024, 777, 999]`.*

Hình 5.4 cho thấy độ ổn định rất cao của phép đo độ trễ đơn luồng sau khi chuẩn hóa: Optuna TPE đạt $F_{2,\text{test}} = 0.5893 \pm 0.0021$ và độ trễ `21.77 ± 0.74 ms` (`22,842` nút); Random Search đạt `0.5790 ± 0.0012` và `16.81 ± 0.28 ms` (`9,918` nút, `5/5` khả thi Test); hai Baseline duy trì độ trễ `65.98–66.39 ms` với `0/5` khả thi.

---

## CHƯƠNG 6. THẢO LUẬN

### 6.1. Đóng góp thực sự của HPO so với `Baseline_Balanced`
Một phát hiện phản trực giác nhưng rất có ý nghĩa là `Baseline_Balanced` (`class_weight='balanced'`, $\tau=0.50$) đạt $F_{2,\text{test}} = 0.3819$ — **thấp hơn cả `Baseline_Default` (`0.4039`)** và phình thêm `+77.9k` nút cây. Nguyên nhân cơ học nằm ở chỗ: khi `max_depth=None` và `min_samples_leaf=1`, mỗi cây quyết định mọc sâu cho tới khi các nút lá gần như thuần khiết (chỉ chứa 1–2 mẫu). Việc nâng trọng số lớp thiểu số ép cây tạo thêm nhiều nhánh chia sâu hơn để cô lập các mẫu vỡ nợ nhiễu, dẫn đến overfitting nặng và không nâng được xác suất dự báo trung bình của mẫu vỡ nợ ngoài tập huấn luyện vượt qua ngưỡng `0.50`. Ngược lại, Optuna TPE kết hợp **điều chuẩn lá mạnh** (`min_samples_leaf=12`, `max_depth=8`) giúp làm mượt ước lượng xác suất lá, sau đó mới khuếch đại bằng `class_weight_pos=5.31` và khóa biên bằng $\tau^*=0.5392$, qua đó nâng $F_{2,\text{test}}$ thêm `+0.20` so với `Baseline_Balanced`.

### 6.2. Hiện tượng phình số nút cây khi huấn luyện lại từ CV lên Full Train
Một quy luật cấu trúc rõ rệt xuất hiện khi đối chiếu `total_nodes_cv` (mỗi fold train trên **16.000 mẫu**) và `total_nodes_test` (train lại trên toàn bộ **24.000 mẫu**, tăng $+50\%$ dữ liệu):
- Với cấu hình giới hạn độ sâu thấp (`max_depth=6..8` như `RS seed=42` hay `TPE seed=42, 100`), số nút cây chỉ tăng nhẹ **`+6.0% đến +9.6%`** (`9,375 -> 9,934`; `20,688 -> 22,669`; `23,534 -> 25,554`), giữ vững $N_{\text{nodes}} \ll 100{,}000$.
- Ngược lại, với cấu hình cho phép cây mọc sâu (`max_depth=14..25` như `RS seed=100` và `TPE seed=2024`), lượng dữ liệu tăng $+50\%$ cho phép các nhánh tiếp tục phân tách sâu hơn, khiến số nút phình thêm **`+35.2% đến +50.1%`** (`98,490 -> 133,142` và `66,823 -> 100,304`), làm mất tính khả thi trên tập Test dù đạt chuẩn trên CV.

### 6.3. Khoảng cách Tổng quát hóa Ràng buộc (*Constraint Generalization Gap*)
Tương tự với ràng buộc $g_2(x)$, vì $F_2$-score đơn điệu tăng khi cho phép FPR tăng trong vùng quanh $0.22$, bộ tối ưu mạnh như Optuna TPE có xu hướng **đẩy nghiệm áp sát biên ràng buộc tích cực (active constraint boundary)**. Tại `seed=42`, nghiệm TPE đạt $\text{FPR}_{\text{CV}} = 0.2190$ (khoảng trống an toàn `slack = -0.0010`). Dưới phương sai lấy mẫu tự nhiên giữa tập CV và tập Test 6.000 mẫu, $\text{FPR}_{\text{test}}$ nhích lên **`0.2251`** (vượt trần `+0.0051`, làm `feasible_rate_5seeds = 0.0` dù `total_nodes` chỉ `22.7k`). Trong khi đó, tại `seed=100` (nghiệm TPE có `FPR_cv = 0.2058`, `slack = -0.0142`), mô hình giữ vững **khả thi tuyệt đối trên tập Test** (`FPR_test = 0.2084 <= 0.22`, `total_nodes_test = 25,554 <= 100,000`, $F_{2,\text{test}} = 0.5810$). Bài học kỹ thuật trực tiếp cho triển khai thực tế: **luôn đặt biên đệm an toàn (constraint safety margin) khi tối ưu trên CV** (ví dụ siết `MAX_FPR_CV = 0.20` và `MAX_NODES_CV = 80,000` cho trần production `0.22` và `100,000`).

### 6.4. Hiệu quả Chi phí Tính toán (`search_runtime_sec`)
Nhờ cơ chế ước lượng mật độ đa biến tránh các cấu hình rừng cây phình to ($n_{\text{est}}$ lớn, $d_{\max}$ sâu, $s_{\text{leaf}}$ nhỏ) vốn tốn nhiều thời gian huấn luyện, Optuna TPE hoàn thành 40 trials trung bình chỉ trong **`60.53 ± 12.10 giây`**, **nhanh hơn 26.3%** so với Random Search (`82.13 ± 3.84 giây`) trên cùng phần cứng và cùng số lần đánh giá.

### 6.5. Phân tích Trường hợp Sai sót (Failure Cases) trên Tập Test
Phân rã đặc trưng của 4 nhóm kết quả dự báo của mô hình Optuna TPE (`seed=42`) trên 6.000 mẫu Test làm sáng tỏ giới hạn tự nhiên của dữ liệu lịch sử 6 tháng:

| Nhóm dự báo (Test = 6.000) | Số mẫu | Xác suất TB $\bar{p}$ | Trung vị `LIMIT_BAL` | Trung bình `PAY_0` | Tỷ lệ `PAY_0 <= 0` | Tỷ lệ `PAY_0 >= 2` | Trung vị `PAY_AMT1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **True Positive (TP)** | `848` | `0.801` | `80,000 NT$` | `+1.22` | `24.8%` | `51.8%` | `1,200 NT$` |
| **False Negative (FN — Bỏ sót)** | **`479`** | `0.411` | **`150,000 NT$`** | **`-0.40`** | **`95.4%`** | **`0.0%`** | `2,249 NT$` |
| **False Positive (FP — Báo động giả)** | **`1,052`** | `0.696` | **`75,000 NT$`** | **`+0.40`** | `48.1%` | **`18.6%`** | **`408 NT$`** |
| **True Negative (TN)** | `3,621` | `0.369` | `180,000 NT$` | `-0.39` | `96.7%` | `0.0%` | `3,005 NT$` |

- **479 ca False Negative (Vỡ nợ đột ngột — Sudden Default):** Có tới **`95.4%`** khách hàng bị bỏ sót không hề trễ nợ tháng gần nhất (`PAY_0 <= 0`, `0.0%` trễ $\ge 2$ tháng), sở hữu hạn mức khá cao (`150,000 NT$`) và thanh toán đều đặn (`2,249 NT$`) — gần như **không thể phân biệt về mặt thống kê** với nhóm TN (`96.7%` có `PAY_0 <= 0`, `PAY_0_mean = -0.39`). Đây là các cú sốc vỡ nợ ngoại sinh (mất việc, biến cố cá nhân) nằm ngoài thông tin 23 biến sao kê lịch sử.
- **1.052 ca False Positive (Rủi ro biên vượt cạn — Near-Default Survivors):** Nhóm này có tín hiệu cảnh báo rõ rệt: `18.6%` từng trễ hạn từ 2 tháng trở lên, hạn mức tín dụng thấp (`75,000 NT$`) và số tiền thanh toán tháng gần nhất cực thấp (`408 NT$`). Trong bối cảnh chi phí $5:1$, việc mô hình đưa nhóm này vào diện cảnh báo hoặc thẩm định bổ sung là quyết định thận trọng hợp lý về mặt quản trị rủi ro.

---

## CHƯƠNG 7. KẾT LUẬN

Đồ án đã hoàn thiện trọn vẹn chuỗi tối ưu hóa khoa học: *Bài toán $\to$ Mô hình hóa tất định $\to$ 2 Baselines $\to$ Tối ưu đa hạt giống $\to$ Kiểm chứng công bằng & chống rò rỉ $\to$ Phân tích cơ chế & ra quyết định*:
1. **Quyết định lựa chọn phương pháp và cấu hình triển khai:** Chọn **Optuna Multivariate TPE** làm phương pháp tối ưu chính vì thắng nhất quán Random Search trên cả 3 seeds (`best_f2_cv = 0.5873 ± 0.0060`, `f2_test = 0.5835 ± 0.0041`, tỷ lệ khả thi `47.50%`, nhanh hơn `26.3%` thời gian chạy), đồng thời vượt xa cả `Baseline_Default` (`0.4039`) lẫn `Baseline_Balanced` (`0.3819`).
2. **Điều kiện áp dụng cấu hình vào sản xuất (Production Decision):**
   - Nếu ưu tiên tối đa $F_2$-score và chấp nhận thẩm định thủ công nhẹ quanh biên $22.5\%$, cấu hình `seed=42` (`n_est=87, depth=8, split=2, leaf=12, feat=0.5786, w_pos=5.3094, tau=0.5392`) đạt **$F_{2,\text{test}}=0.5882$**, giảm **22.85%** tổn thất (`4,468 -> 3,447`) và nén **96.73%** số nút cây (`22,669` nút, độ trễ 1T `21.02 ms`).
   - Nếu hệ thống áp đặt trần cứng tuyệt đối $\text{FPR} \le 0.22$ trên dữ liệu mới, khuyến nghị sử dụng **nghiệm Optuna TPE tại `seed=100`** (`n_est=142, depth=7, split=5, leaf=10, feat=0.8958, w_pos=2.3999, tau=0.3801`), đạt đồng thời cả hai ràng buộc trên Test (`FPR_test = 0.2084 <= 0.22`, `total_nodes_test = 25,554 <= 100,000`, $F_{2,\text{test}} = 0.5810$, giảm `22.14%` tổn thất), hoặc tinh chỉnh lại ngưỡng $\tau$ với biên đệm `MAX_FPR_CV = 0.20` trên tập OOF Train.
3. **Hạn chế & Hướng phát triển:** Mở rộng từ ma trận chi phí hằng số $5:1$ sang chi phí theo dư nợ (`LIMIT_BAL` / EAD), bổ sung đặc trưng tỷ lệ sử dụng hạn mức (`BILL_AMT / LIMIT_BAL`) và thu nhập ngoài sao kê để giảm nhóm *Sudden Default*, đồng thời so sánh thêm LightGBM kết hợp tối ưu đa mục tiêu `NSGA-II` / `MOTPE` và biên dịch suy luận bằng ONNX Runtime.

---

## TÀI LIỆU THAM KHẢO

1. **Yeh, I. C., & Lien, C. H. (2009).** *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480. DOI: `10.24432/C55S3H`.
2. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32.
3. **Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011).** *Algorithms for hyper-parameter optimization.* Advances in Neural Information Processing Systems (NeurIPS), 24, 2546–2554.
4. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019).** *Optuna: A next-generation hyperparameter optimization framework.* Proc. 25th ACM SIGKDD, 2623–2631.
5. **Falkner, S., Klein, A., & Hutter, F. (2018).** *BOHB: Robust and efficient hyperparameter optimization at scale.* Proc. 35th ICML, 1437–1446.
6. **Watanabe, S. (2023).** *Tree-Structured Parzen Estimator: Understanding its algorithm components and their roles for better empirical performance.* arXiv:2304.11127.
7. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.

---

## PHỤ LỤC (APPENDIX)

### Phụ lục A. Không gian Tìm kiếm $\Omega$ và Cấu hình Các Mốc Baseline

| Biến quyết định | Ký hiệu | Kiểu | Miền tìm kiếm $\Omega$ | `Baseline_Default` | `Baseline_Balanced` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `n_estimators` | $n_{\text{est}}$ | Nguyên | $\{50, \dots, 250\}$ | `100` | `100` |
| `max_depth` | $d_{\max}$ | Nguyên | $\{4, \dots, 25\}$ | `None` | `None` |
| `min_samples_split` | $s_{\text{split}}$ | Nguyên | $\{2, \dots, 30\}$ | `2` | `2` |
| `min_samples_leaf` | $s_{\text{leaf}}$ | Nguyên | $\{1, \dots, 20\}$ | `1` | `1` |
| `max_features` | $f_{\max}$ | Thực | $[0.20, 1.00]$ | `'sqrt'` | `'sqrt'` |
| `class_weight_pos` | $w_{\text{pos}}$ | Thực | $[1.00, 6.00]$ | `None` (`1.0`) | `'balanced'` |
| `decision_threshold` | $\tau$ | Thực | $[0.20, 0.80]$ | `0.50` | `0.50` |

### Phụ lục B. Mã giả (Pseudocode) Thuật toán Tối ưu hóa Có Ràng buộc Tất định Đa hạt giống

```text
Algorithm 1: Deterministic Multi-Seed Constrained HPO & Threshold Optimization
Input : Dataset (X, y), Search space Omega, Budget T = 40, Seeds S = [42, 100, 2024],
        Constraints N_max = 100000, FPR_max = 0.22, Penalties lambda1 = 5.0, lambda2 = 10.0
Output: Winning method M*, Optimal configuration x*, Multi-seed summary statistics

1. Split (X, y) into (X_train, y_train) [80%] and locked (X_test, y_test) [20%] via StratifiedSplit(seed=42)
2. Initialize single-source evaluation cache C <- {}
3. For each seed s in S:
     Create 3-Fold StratifiedKFold(n_splits=3, shuffle=True, random_state=s) on X_train
     Evaluate Baseline_Default and Baseline_Balanced via EvaluateCV()
     For each optimizer M in {RandomSampler(s), TPESampler(s, multivariate=True)}:
       Initialize study history H <- []
       For trial t = 0 .. T - 1:
         If t < 10 or M is RandomSampler: sample x^(t) ~ Uniform(Omega) using seed s
         Else: fit multivariate KDEs l(x), g(x) on H and choose x^(t) = argmax l(x)/g(x)
         Compute F2_cv, FPR_cv, TotalNodes_cv = mean_k sum_b node_count(T_{k,b}) on 3-Fold CV
         Compute deterministic penalty:
           P_nodes = lambda1 * max(0, (TotalNodes_cv - N_max) / N_max)^2
           P_fpr   = lambda2 * max(0, FPR_cv - FPR_max)^2
           F_pen   = (1 - F2_cv) + P_nodes + P_fpr
           Feasible = (TotalNodes_cv <= N_max) AND (FPR_cv <= FPR_max)
         Log latency_ms (n_jobs=1, 3 warmup + median of 20 runs on batch 6000) for reporting only
         Append (x^(t), F_pen, F2_cv, FPR_cv, TotalNodes_cv, Feasible) to H
       Select x*_{M,s} = argmax_{x in H : Feasible(x)} F2_cv(x)   (fallback: argmin F_pen)
     Verify 100% exact match on startup trials t = 0..9 between RandomSampler and TPESampler
4. Evaluate each selected x*_{M,s} ONCE on locked (X_test, y_test) via cache C
5. Dynamically select M* = argmax_M Mean_{s in S}(F2_cv(x*_{M,s}))   // No hardcoding
6. Compute OOF Train threshold sensitivity on (X_train, y_train) and 5-seed RF stability using cache C
7. Export CSV/JSON logs, 4 figures (300 DPI), and return (M*, x*_{M*,42})
```

### Phụ lục C. Kết quả Chi tiết từng Optimization Seed & Liên kết GitHub Repository

| Phương pháp | Seed | Trials khả thi | $F_{2,\text{CV}}$ | $\text{FPR}_{\text{CV}}$ | `Nodes_CV` | $F_{2,\text{test}}$ | $\text{FPR}_{\text{test}}$ | `Nodes_Test` | Latency 1T | Khả thi Test | Search (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random Search` | `42` | `17/40` | `0.5807` | `0.1975` | `9,375` | `0.5795` | `0.2009` | `9,934` | `16.53 ms` | `True` | `86.42` |
| `Random Search` | `100` | `16/40` | `0.5821` | `0.1976` | `98,490` | `0.5760` | `0.1954` | `133,142` | `53.75 ms` | `False` | `80.96` |
| `Random Search` | `2024` | `8/40` | `0.5756` | `0.1942` | `2,565` | `0.5738` | `0.1930` | `2,580` | `10.90 ms` | `True` | `79.01` |
| `Optuna TPE` | `42` | `28/40` | `0.5942` | `0.2190` | `20,688` | `0.5882` | `0.2251` | `22,669` | `21.02 ms` | `False` | `47.58` |
| `Optuna TPE` | `100` | `17/40` | `0.5830` | `0.2058` | `23,534` | `0.5810` | `0.2084` | `25,554` | `29.59 ms` | **`True`** | `71.54` |
| `Optuna TPE` | `2024` | `12/40` | `0.5847` | `0.2095` | `66,823` | `0.5813` | `0.2078` | `100,304` | `31.24 ms` | `False` | `62.47` |

- **Đường dẫn GitHub Repository:** `https://github.com/nhatminh31082k-gif/optimization-rf-credit-risk`
- **Phiên bản nộp cuối (Release/Tag):** `v1.0`
- **Lệnh tái lập toàn bộ thực nghiệm:** `python -m src.run_experiments` (Python `3.13.2`, pin đầy đủ phiên bản tại `requirements.txt`).

### Phụ lục D. Công cụ Hỗ trợ / AI Assistance
Trong quá trình thực hiện bài tập lớn, sinh viên sử dụng công cụ AI (**Antigravity CLI / Gemini**) ở vai trò trợ lý kỹ thuật để hỗ trợ tổ chức cấu trúc mã nguồn `src/`, chuẩn hóa biểu đồ `matplotlib` và rà soát biên tập trình bày báo cáo. Toàn bộ các khâu khoa học cốt lõi đều do sinh viên trực tiếp kiểm toán, thực thi và xác minh độc lập trên mã nguồn và raw log:
1. Kiểm tra chéo raw CSV log phát hiện nhiễu CPU làm lệch 2x–4x độ trễ wall-clock ở phiên bản thử nghiệm ban đầu, từ đó tái thiết kế ràng buộc sang tổng số nút cây tất định 100% (`MAX_TOTAL_NODES = 100,000`) và chuẩn hóa đo độ trễ báo cáo đơn luồng (`n_jobs=1`, 3 warmup + median 20 lần).
2. Tự động kiểm chứng 10 startup trials (`0..9`) khớp 100% tuyệt đối giữa Random Search và Optuna TPE trên cả 3 optimization seeds `[42, 100, 2024]`, xóa bỏ hoàn toàn hardcode chọn phương pháp thắng.
3. Kiểm tra chống rò rỉ dữ liệu tập Test: khóa chặt 6.000 mẫu Test khỏi HPO, chuyển toàn bộ quét độ nhạy ngưỡng sang 24.000 mẫu OOF Tập Train và tự trích xuất thống kê Failure Cases (479 FN / 1.052 FP) từ dữ liệu thực nghiệm.
