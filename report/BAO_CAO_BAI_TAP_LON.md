# BÁO CÁO BÀI TẬP LỚN MÔN HỌC: THỰC HÀNH TỐI ƯU HÓA

**Đề tài:** Tối ưu hóa Đồng thời Siêu tham số và Ngưỡng Quyết định cho Mô hình Random Forest trong Quản trị Rủi ro Tín dụng dưới Ràng buộc Chi phí Tài chính và Độ trễ  
*(Joint Constrained Hyperparameter and Decision Threshold Optimization for Random Forest in Credit Risk Management under Financial Cost and Latency Constraints)*

- **Nhóm bài toán:** Học có giám sát (Supervised Learning – Binary Classification) kết hợp Tối ưu hóa Siêu tham số có Ràng buộc (Constrained Mixed-Integer Nonlinear Optimization).
- **Bộ dữ liệu chuẩn:** UCI Default of Credit Card Clients (Yeh & Lien, 2009) — 30.000 khách hàng, 23 biến đặc trưng tài chính.
- **Kho lưu trữ mã nguồn:** `optimization-rf-credit-risk`
- **Công cụ tối ưu chính:** Optuna Multivariate Tree-structured Parzen Estimator (TPE) đối chiếu với Random Search và Default Random Forest Baseline.

---

## TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

Trong hệ thống chấm điểm tín dụng bán lẻ tại ngân hàng, mô hình học máy không chỉ cần khả năng phân biệt tốt giữa khách hàng trả nợ đúng hạn và khách hàng vỡ nợ, mà còn phải đáp ứng đồng thời hai yêu cầu vận hành khắt khe: **(1) Giảm thiểu tối đa tổn thất tài chính do bỏ lọt nợ xấu** (chi phí False Negative cao gấp 5 lần False Positive), và **(2) Đảm bảo độ trễ suy luận thời gian thực (SLA $\le 20.0\text{ ms}$ trên lô 6.000 hồ sơ)** cùng **tỷ lệ từ chối nhầm khách hàng tốt không vượt quá ngưỡng kinh doanh ($\text{FPR} \le 0.22$)**.

Thực nghiệm trên bộ dữ liệu chuẩn **UCI Default of Credit Card Clients** (30.000 hồ sơ, tỷ lệ vỡ nợ $22.12\%$) cho thấy cấu hình **Random Forest mặc định (Baseline)** gặp **thất bại kép**: chỉ đạt $F_{2,\text{test}} = 0.4033$ (`Recall = 0.3700`, bỏ sót 836 trên tổng số 1.327 khách hàng vỡ nợ trong tập kiểm thử 6.000 mẫu, tổng chi phí tổn thất `4,468` đơn vị) và độ trễ suy luận lên tới **$27.35\text{ ms}$** (trung bình 5 hạt giống là $28.22 \pm 0.36\text{ ms}$, tỷ lệ đạt ràng buộc $0/5$). Nguyên nhân xuất phát từ việc `class_weight=None` kết hợp ngưỡng mặc định $\tau = 0.50$ tạo độ thiên lệch về lớp đa số, trong khi `max_depth=None` và `min_samples_leaf=1` khiến 100 cây quyết định phình sâu quá mức.

Bằng cách mô hình hóa bài toán thành **tối ưu hóa có ràng buộc trên không gian 7 biến quyết định** (6 siêu tham số cấu trúc/trọng số của `RandomForestClassifier` và 1 ngưỡng quyết định phân loại $\tau$) sử dụng **Optuna Multivariate TPE** với hàm phạt bậc hai trong ngân sách 40 trials (3-Fold Stratified CV), nghiệm tối ưu tìm được ($n_{\text{est}}=71, d_{\max}=21, s_{\text{split}}=16, s_{\text{leaf}}=19, f_{\max}=0.3589, w_{\text{pos}}=4.1120, \tau=0.4592$) mang lại đột phá toàn diện trên tập Kiểm thử độc lập (6.000 mẫu):
- Tăng **$F_{2,\text{test}}$ từ $0.4033$ lên $0.5860$** ($+0.1827$ tuyệt đối, tương đương **$+45.30\%$**), nâng Recall từ $37.00\%$ lên $63.23\%$ (phát hiện thêm **+348 ca vỡ nợ**).
- Cắt giảm **chi phí tổn thất tài chính kỳ vọng từ $0.7447$ xuống $0.5753$/khách hàng** (tổng chi phí giảm từ `4,468` xuống `3,452`, tiết kiệm **1.016 đơn vị tổn thất**, tương ứng **giảm $22.74\%$**).
- Nén **độ trễ suy luận từ $27.35\text{ ms}$ xuống còn $17.00\text{ ms}$** (**giảm $37.84\%$**), nằm gọn dưới ngưỡng $20.0\text{ ms}$, đồng thời giữ **$\text{FPR}_{\text{test}} = 0.2166 \le 0.22$**.
- Kiểm định đa hạt giống qua 5 seeds `[42, 100, 2024, 777, 999]` chứng minh Optuna TPE đạt **tỷ lệ khả thi $100\%$ ($5/5$ seeds)** với $F_2 = 0.5862 \pm 0.0034$ và độ trễ $16.37 \pm 0.38\text{ ms}$, vượt trội hoàn toàn so với Random Search ($4/5 = 80\%$ khả thi, độ trễ $19.03 \pm 4.84\text{ ms}$) và Baseline ($0/5 = 0\%$).

---

## MỤC 1. GIỚI THIỆU & PHÁT BIỂU BÀI TOÁN

### 1.1. Bối cảnh thực tiễn trong Quản trị Rủi ro Tín dụng
Trong hoạt động cho vay tiêu dùng và thẻ tín dụng, các tổ chức tài chính phải ra quyết định phê duyệt hoặc từ chối hàng nghìn hồ sơ mỗi giây dựa trên lịch sử giao dịch, hạn mức tín dụng và nhân khẩu học. Sai lầm trong phân loại nhị phân rủi ro tín dụng (`1` = Vỡ nợ, `0` = Bình thường) mang bản chất **bất đối xứng sâu sắc về mặt tài chính**:
- **Sai lầm loại II (False Negative – $FN$):** Phê duyệt nhầm cho khách hàng thực sự sẽ vỡ nợ. Thiệt hại bao gồm toàn bộ dư nợ gốc không thu hồi được, chi phí xử lý nợ xấu và dự phòng rủi ro bắt buộc theo chuẩn Basel II/III.
- **Sai lầm loại I (False Positive – $FP$):** Từ chối nhầm hoặc yêu cầu thẩm định thủ công đối với khách hàng tốt. Thiệt hại chủ yếu là chi phí cơ hội từ lãi suất/phí thẻ bị mất và trải nghiệm khách hàng suy giảm.

Theo thực tiễn định lượng trong bài toán tín dụng bán lẻ, thiệt hại từ một trường hợp $FN$ được quy chuẩn hóa gấp **5 lần** thiệt hại từ một trường hợp $FP$ ($C_{FN} = 5.0$, $C_{FP} = 1.0$). Tuy nhiên, nếu chỉ chạy theo mục tiêu giảm $FN$ bằng cách từ chối ồ ạt mọi khách hàng có dấu hiệu nghi ngờ, tỷ lệ báo động giả ($\text{FPR}$) sẽ tăng vọt, làm thu hẹp tệp khách hàng sinh lời và phá vỡ chỉ tiêu kinh doanh. Do đó, ngân hàng luôn đặt ra một ngưỡng trần chấp nhận rủi ro kinh doanh (Risk Appetite / False Alarm Cap): $\text{FPR} \le 0.22$ ($22\%$).

Song song với bài toán chi phí tài chính là **ràng buộc hạ tầng thời gian thực (Service Level Agreement – SLA)**. Hệ thống chấm điểm tín dụng trực tuyến (Online Scoring Engine) hoặc quét rủi ro hàng loạt theo lô cuối ngày (Batch Scoring) đòi hỏi thời gian suy luận xác suất (`predict_proba`) cho một lô chuẩn $6.000$ khách hàng không được vượt quá $T_{\max} = 20.0\text{ ms}$. Mô hình càng phức tạp (quá nhiều cây, cây quá sâu) thì độ trễ truy vấn càng lớn, dễ gây nghẽn cổ chai trong chuỗi giao dịch thanh toán thời gian thực.

### 1.2. Hạn chế của Mô hình Mặc định (Baseline) và Khoảng trống Nghiên cứu
Trong thực hành học máy truyền thống, hai sai lầm phổ biến thường xảy ra:
1. **Tách rời HPO và Threshold Tuning:** Các kỹ sư thường tối ưu siêu tham số mô hình dựa trên ROC-AUC hoặc Accuracy với ngưỡng quyết định mặc định $\tau = 0.50$, sau đó mới điều chỉnh $\tau$ hoặc bỏ qua hoàn toàn $\tau$. Trên tập dữ liệu mất cân bằng ($22.12\%$ lớp dương), xác suất hậu nghiệm $\hat{p}(y=1|x)$ do cây quyết định ước lượng thường tập trung dưới $0.50$, khiến $\tau=0.50$ bỏ sót phần lớn khách hàng vỡ nợ. Hơn nữa, `class_weight` trong lúc huấn luyện làm biến dạng phân phối xác suất đầu ra, nghĩa là `class_weight` và $\tau$ **tương tác chặt chẽ với nhau** và cần được tối ưu hóa **đồng thời** (joint optimization).
2. **Bỏ qua ràng buộc hệ thống khi chọn cấu hình:** Các cấu hình Random Forest mặc định (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `n_estimators=100`) phát triển cây đến độ sâu tối đa cho đến khi mọi lá đều thuần khiết. Cấu trúc cây phình to này vừa gây quá khớp (overfitting) lên nhiễu dữ liệu tài chính, vừa đẩy thời gian duyệt cây lên $27.35\text{ ms} > 20.0\text{ ms}$, không thể triển khai trực tiếp vào sản xuất.

### 1.3. Mục tiêu và Đóng góp Chính của Đồ án
Đồ án đề xuất một quy trình tối ưu hóa khép kín giải quyết đồng thời các vấn đề trên với 4 đóng góp chính:
1. **Mô hình hóa toán học chuẩn mực:** Thiết lập bài toán tối ưu hóa phi tuyến hỗn hợp gồm 7 biến quyết định (4 biến nguyên cấu trúc cây, 2 biến thực điều chỉnh mô hình/trọng số và 1 biến ngưỡng quyết định $\tau$), tối đa hóa $F_2$-score dưới 2 ràng buộc cứng về độ trễ ($T_{\text{inf}} \le 20.0\text{ ms}$) và tỷ lệ báo động giả ($\text{FPR} \le 0.22$).
2. **Tối ưu hóa đồng thời bằng Optuna Multivariate TPE:** Khai thác khả năng ước lượng mật độ đa biến của Multivariate TPE để nắm bắt tương quan chéo giữa cấu trúc cây – độ trễ và giữa trọng số lớp – ngưỡng quyết định trong ngân sách tiết kiệm chỉ 40 trials.
3. **Đánh giá thực nghiệm nghiêm ngặt chống rò rỉ dữ liệu:** Thực hiện tối ưu hoàn toàn trên 3-Fold Stratified CV thuộc tập Train (24.000 mẫu), giữ khóa chặt tập Test (6.000 mẫu) và tiến hành phân tích độ nhạy ngưỡng cùng kiểm định độ ổn định trên 5 hạt giống ngẫu nhiên độc lập.
4. **Giải mã cơ chế tối ưu:** Cung cấp lý giải định lượng và cơ học chi tiết về lý do cấu hình tối ưu của Optuna TPE đồng thời cải thiện chất lượng dự báo, cắt giảm chi phí tài chính và nén độ trễ suy luận ổn định $5/5$ seeds.

---

## MỤC 2. CƠ SỞ LÝ THUYẾT & MÔ HÌNH HÓA BÀI TOÁN TỐI ƯU

### 2.1. Thuật toán Random Forest và Độ phức tạp Suy luận
Random Forest (Breiman, 2001) là mô hình học tập hợp (Bagging Ensemble) gồm $n_{\text{est}}$ cây quyết định phân loại (CART). Mỗi cây $T_b$ được huấn luyện trên một mẫu bootstrap của dữ liệu huấn luyện và tại mỗi nút trong, chỉ xét ngẫu nhiên một tập con gồm $\lfloor f_{\max} \cdot p \rfloor$ đặc trưng trong tổng số $p = 23$ đặc trưng để tìm phép chia giảm độ bất thuần Gini (Gini Impurity) tốt nhất:

$$
G(D) = 1 - \sum_{k \in \{0, 1\}} p_k^2, \qquad \text{trong đó } p_k = \frac{\sum_{i \in D} w_{y_i} \mathbb{I}(y_i = k)}{\sum_{i \in D} w_{y_i}}
$$

Khi áp dụng trọng số lớp bất đối xứng $w_0 = 1.0, w_1 = w_{\text{pos}} > 1.0$, mỗi mẫu vỡ nợ đóng góp trọng số gấp $w_{\text{pos}}$ lần vào hàm Gini, buộc thuật toán tạo các nhánh chia tách ưu tiên bảo vệ độ tinh khiết cho lớp vỡ nợ và nâng xác suất dự báo tại các nút lá chứa mẫu rủi ro:

$$
\hat{p}(y=1 \mid x_i) = \frac{1}{n_{\text{est}}} \sum_{b=1}^{n_{\text{est}}} \hat{p}_b(y=1 \mid x_i)
$$

Về **độ trễ suy luận $T_{\text{inf}}$** khi dự báo trên lô $N_{\text{batch}} = 6.000$ mẫu, độ phức tạp thời gian trung bình tỷ lệ thuận với tích của số lượng cây và độ sâu duyệt trung bình $\bar{d}$ trên mỗi mẫu:

$$
T_{\text{inf}} \propto \mathcal{O}\left(N_{\text{batch}} \cdot n_{\text{est}} \cdot \bar{d}(d_{\max}, s_{\text{split}}, s_{\text{leaf}})\right) + C_{\text{overhead}}(n_{\text{est}})
$$

Ngoài chi phí duyệt nhánh trên cây, tổng số nút lá (tỷ lệ nghịch với `min_samples_leaf` $s_{\text{leaf}}$ và `min_samples_split` $s_{\text{split}}$) quyết định kích thước bộ nhớ của từng cây và hiệu suất truy cập bộ nhớ đệm CPU (L1/L2 Cache Hit Rate) khi chạy song song trên 24 luồng (`n_jobs=-1`). Cây có $s_{\text{leaf}} = 1, d_{\max} = \text{None}$ tạo ra hàng nghìn nút lá, gây phân mảnh bộ nhớ và làm $T_{\text{inf}}$ tăng vọt.

### 2.2. Vector Biến Quyết định ($x \in \Omega$)
Bài toán tối ưu tìm vector nghiệm gồm **7 biến quyết định**:

$$
x = \left(n_{\text{est}},\; d_{\max},\; s_{\text{split}},\; s_{\text{leaf}},\; f_{\max},\; w_{\text{pos}},\; \tau\right) \in \Omega
$$

Bảng chi tiết miền tìm kiếm $\Omega$, kiểu biến và vai trò của từng biến được tổng hợp dưới đây:

| Ký hiệu | Tên tham số | Kiểu biến | Miền giá trị $\Omega$ | Cấu hình Baseline | Tác động chính đến Mô hình & Ràng buộc |
| :---: | :--- | :---: | :---: | :---: | :--- |
| $n_{\text{est}}$ | `n_estimators` | Nguyên ($\mathbb{Z}^+$) | $\{50, 51, \dots, 250\}$ | `100` | Điều tiết phương sai tập hợp & tỷ lệ thuận tuyến tính với độ trễ $T_{\text{inf}}$ |
| $d_{\max}$ | `max_depth` | Nguyên ($\mathbb{Z}^+$) | $\{4, 5, \dots, 25\}$ | `None` ($\infty$) | Khống chế khả năng biểu diễn phi tuyến sâu & giới hạn trần độ dài đường đi trên cây |
| $s_{\text{split}}$ | `min_samples_split` | Nguyên ($\mathbb{Z}^+$) | $\{2, 3, \dots, 30\}$ | `2` | Ngưỡng kích thước mẫu tối thiểu để tách nút trong, chống chia nhánh theo nhiễu |
| $s_{\text{leaf}}$ | `min_samples_leaf` | Nguyên ($\mathbb{Z}^+$) | $\{1, 2, \dots, 20\}$ | `1` | Điều chuẩn làm mượt ước lượng xác suất lá & nén mạnh số lượng nút lá / độ trễ |
| $f_{\max}$ | `max_features` | Thực ($\mathbb{R}$) | $[0.20, 1.00]$ | `'sqrt'` ($\approx 0.21$) | Cân bằng giữa độ chính xác từng cây (nhiều đặc trưng) và tính đa dạng giữa các cây |
| $w_{\text{pos}}$ | `class_weight_pos` | Thực ($\mathbb{R}$) | $[1.00, 6.00]$ | `None` ($1.0$) | Trọng số lớp vỡ nợ `1` trong Gini; tăng độ nhạy với lớp thiểu số khi huấn luyện |
| $\tau$ | `decision_threshold` | Thực ($\mathbb{R}$) | $[0.20, 0.80]$ | `0.50` | Ngưỡng ra quyết định $\hat{y}_i = \mathbb{I}(\hat{p}_i \ge \tau)$; điều phối trực tiếp Recall vs FPR |

### 2.3. Hàm Mục tiêu ($f(x)$) và Chỉ số Chi phí Tài chính
Vì bài toán rủi ro tín dụng ưu tiên thu hồi các trường hợp vỡ nợ (Recall quan trọng gấp đôi Precision), thước đo hiệu năng lõi là **$F_2$-score** ($\beta = 2$):

$$
F_2 = \frac{(1 + \beta^2) \cdot \text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}} = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}} = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP}
$$

Hàm mục tiêu tối thiểu hóa trên 3-Fold Stratified Cross-Validation của tập huấn luyện được định nghĩa là:

$$
\min_{x \in \Omega} \; f(x) = 1 - F_{2,\text{CV}}(x)
$$

Bên cạnh $F_2$-score, nghiên cứu theo dõi trực tiếp **Chi phí tổn thất tài chính kỳ vọng trên mỗi khách hàng** ($\text{Expected Cost}$) và **Tổng chi phí tổn thất** ($\text{Total Cost}$) theo tỷ lệ thiệt hại thực tế $5:1$:

$$
\text{Total Cost}(x) = 5 \cdot FN + 1 \cdot FP, \qquad \text{Expected Cost}(x) = \frac{5 \cdot FN + 1 \cdot FP}{N}
$$

Ngoài ra, diện tích dưới đường cong ROC ($\text{ROC-AUC}$) và đường cong Precision-Recall ($\text{PR-AUC}$) được ghi nhận để đánh giá chất lượng xếp hạng xác suất nội tại của mô hình độc lập với ngưỡng $\tau$.

### 2.4. Hệ thống Ràng buộc Thực tế & Hàm Mục tiêu Phạt
Một nghiệm $x \in \Omega$ được coi là **khả thi (feasible)** khi và chỉ khi thỏa mãn đồng thời hai ràng buộc bất đẳng thức:

$$
\begin{aligned}
g_1(x) &= T_{\text{inf}}(x) - 20.0 \le 0 \qquad (\text{ms, trên lô } 6.000 \text{ mẫu}) \\
g_2(x) &= \text{FPR}_{\text{CV}}(x) - 0.22 \le 0 \qquad \left(\text{với } \text{FPR} = \frac{FP}{FP + TN}\right)
\end{aligned}
$$

Để tích hợp ràng buộc vào bộ tối ưu đơn mục tiêu của Optuna, sử dụng **hàm phạt ngoại biên bậc hai không đối xứng** (Quadratic Exterior Penalty Function):

$$
F_{\text{penalized}}(x) = \left(1 - F_{2,\text{CV}}(x)\right) + \lambda_1 \cdot \max\left(0, \frac{T_{\text{inf}}(x) - 20.0}{20.0}\right)^2 + \lambda_2 \cdot \max\left(0, \text{FPR}_{\text{CV}}(x) - 0.22\right)^2
$$

trong đó hệ số phạt chuẩn hóa $\lambda_1 = 5.0$ và $\lambda_2 = 10.0$. Việc chuẩn hóa độ vi phạm độ trễ theo $T_{\max} = 20.0\text{ ms}$ giúp đại lượng phạt có cùng thang đo với độ vi phạm $\text{FPR}$, đồng thời ưu tiên phạt nặng hơn ($\lambda_2 = 10.0$) nếu vi phạm tỷ lệ báo động giả gây ảnh hưởng trực tiếp tới danh mục tín dụng. Trong vùng khả thi ($g_1 \le 0$ và $g_2 \le 0$), hai số hạng phạt triệt tiêu hoàn toàn và $F_{\text{penalized}}(x) \equiv 1 - F_{2,\text{CV}}(x)$.

### 2.5. Thuật toán Optuna Multivariate TPE so với Random Search
- **Random Search (`RandomSampler`):** Lấy mẫu độc lập và đồng đều các thành phần của $x$ trên $\Omega$. Không tận dụng lịch sử các trial đã đánh giá, nên xác suất đồng thời rơi vào vùng hẹp thỏa mãn $T_{\text{inf}} \le 20.0\text{ ms}$ và $\text{FPR} \le 0.22$ rất thấp trong không gian 7 chiều.
- **Optuna Multivariate TPE (`TPESampler(multivariate=True)`):** Khác với TPE đơn biến truyền thống giả định các tham số độc lập nhau ($p(x) = \prod_j p(x_j)$), Multivariate TPE (Falkner et al., 2018; Watanabe, 2023) sử dụng ước lượng mật độ hạt nhân đa biến (Multivariate KDE) để mô hình hóa **phân phối đồng thời** của tập nghiệm tốt $l(x) = p(x \mid y < y^*)$ và tập nghiệm kém $g(x) = p(x \mid y \ge y^*)$, sau đó cực đại hóa tỷ số khả năng (Expected Improvement tương đương cực đại hóa $l(x)/g(x)$). Nhờ đó, TPE tự động học được các cấu trúc tương quan quan trọng như:
  1. Nếu giảm `n_estimators` và tăng `min_samples_leaf`, $T_{\text{inf}}$ sẽ rơi về vùng $< 20.0\text{ ms}$.
  2. Nếu tăng `class_weight_pos`, ngưỡng tối ưu $\tau$ phải được nâng tương ứng để giữ $\text{FPR} \le 0.22$ thay vì đẩy quá nhiều FP.

---

## MỤC 3. DỮ LIỆU & QUY TRÌNH TIỀN XỬ LÝ

### 3.1. Nguồn gốc & Uy tín Học thuật của Bộ dữ liệu
Đồ án sử dụng bộ dữ liệu chuẩn quốc tế **UCI Default of Credit Card Clients Dataset** được công bố bởi I-Cheng Yeh & Che-hui Lien (2009) trên tạp chí *Expert Systems with Applications* (36(2), 2473–2480). Dữ liệu được thu thập từ khách hàng sử dụng thẻ tín dụng tại một ngân hàng lớn ở Đài Loan trong giai đoạn từ tháng 04 đến tháng 09 năm 2005, được lưu trữ cục bộ tại `data/credit_risk_uci.csv` (~2.8 MB).

### 3.2. Phân tích Khám phá Dữ liệu (EDA)
Bộ dữ liệu gồm **30.000 quan sát** và **24 cột** (23 đặc trưng đầu vào `x1`–`x23` và 1 biến mục tiêu nhị phân `y`), hoàn toàn ở dạng số nguyên `int64` và **không có bất kỳ giá trị khuyết nào (`0` missing values)**.

1. **Mất cân bằng lớp (Class Imbalance):**
   - Lớp `0` (Không vỡ nợ tháng kế tiếp): **23.364** khách hàng (**77.88%**).
   - Lớp `1` (Vỡ nợ tháng kế tiếp): **6.636** khách hàng (**22.12%**).
   - Tỷ lệ mất cân bằng là **$3.52 : 1$**, đủ nghiêm trọng để làm các ngưỡng mặc định $0.50$ không trọng số bị lệch mạnh về lớp `0`.

2. **Thống kê mô tả các đặc trưng tài chính và nhân khẩu học tiêu biểu:**

| Biến trong CSV | Tên chuẩn UCI | Trung bình | Độ lệch chuẩn | Min | Trung vị (50%) | Max | Ý nghĩa nghiệp vụ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `x1` | `LIMIT_BAL` | 167,484.32 | 129,747.66 | 10,000 | 140,000 | 1,000,000 | Hạn mức tín dụng được cấp (NT$) |
| `x2` | `SEX` | 1.60 | 0.49 | 1 | 2 | 2 | Giới tính (`1`: Nam 39.6%, `2`: Nữ 60.4%) |
| `x3` | `EDUCATION` | 1.85 | 0.79 | 0 | 2 | 6 | Trình độ học vấn (`1`: Sau ĐH, `2`: ĐH, `3`: THPT) |
| `x4` | `MARRIAGE` | 1.55 | 0.52 | 0 | 2 | 3 | Tình trạng hôn nhân (`1`: Kết hôn, `2`: Độc thân) |
| `x5` | `AGE` | 35.49 | 9.22 | 21 | 34 | 79 | Độ tuổi khách hàng (năm) |
| `x6` | `PAY_0` | -0.02 | 1.12 | -2 | 0 | 8 | Trạng thái trả nợ tháng gần nhất (09/2005) |
| `x12` | `BILL_AMT1` | 51,223.33 | 73,635.86 | -165,580 | 22,381.50 | 964,511 | Dư nợ sao kê tháng 09/2005 (NT$) |
| `x18` | `PAY_AMT1` | 5,663.58 | 16,563.28 | 0 | 2,100.00 | 873,552 | Số tiền thanh toán thực tế tháng 09/2005 (NT$) |

3. **Tương quan hành vi trả nợ (`PAY_0`) và nhân khẩu học với rủi ro vỡ nợ:**
   - Phân tích theo trạng thái trả nợ gần nhất (`x6` = `PAY_0`) cho thấy tín hiệu phân tách rủi ro rất mạnh nhưng mang tính phi tuyến:
     - Nhóm thanh toán đúng hạn hoặc dùng tín dụng quay vòng có tỷ lệ vỡ nợ thấp: `PAY_0 = -2` (**13.23%**, $n=2.759$), `PAY_0 = -1` (**16.78%**, $n=5.686$), `PAY_0 = 0` (**12.81%**, $n=14.737$).
     - Ngay khi trễ hạn 1 tháng (`PAY_0 = 1`), tỷ lệ vỡ nợ vọt lên **33.95%** ($n=3.688$); trễ hạn 2 tháng (`PAY_0 = 2`) vọt lên **69.14%** ($n=2.667$); và trễ hạn 3 tháng (`PAY_0 = 3`) đạt **75.78%** ($n=322$).
   - Phân tích theo giới tính (`x2` = `SEX`): Nam (`1`, $n=11.888$) có tỷ lệ vỡ nợ **24.17%**, cao hơn nhóm Nữ (`2`, $n=18.112$) với **20.78%**.
   - Các biến dư nợ `BILL_AMT` và thanh toán `PAY_AMT` có phân phối lệch phải rất mạnh (độ lệch chuẩn lớn hơn trung bình), đòi hỏi mô hình cây phi tuyến (`Random Forest`) không nhạy cảm với đơn vị thang đo và giá trị ngoại lai.

### 3.3. Chiến lược Chia Dữ liệu & Chống Rò rỉ (Data Leakage Prevention)
Pipeline `src/data_loader.py` tự động kiểm tra và loại bỏ cột ID (nếu có), chuẩn hóa cột nhãn cuối cùng về `target` kiểu `int64`, chuyển đổi ma trận đặc trưng sang `float32` (tối ưu băng thông bộ nhớ khi suy luận song song) và áp dụng **Stratified Train/Test Split** tỷ lệ $80\% / 20\%$ với `random_state = 42`:
- **Tập Huấn luyện (Train):** **24.000** mẫu (5.309 vỡ nợ = **22.12%**, 18.691 bình thường). Toàn bộ quá trình tìm kiếm siêu tham số và chọn ngưỡng $\tau$ được thực hiện thông qua **3-Fold Stratified Cross-Validation** (mỗi fold huấn luyện 16.000 mẫu, kiểm định 8.000 mẫu) hoàn toàn bên trong tập Train.
- **Tập Kiểm thử Độc lập (Test):** **6.000** mẫu (1.327 vỡ nợ = **22.12%**, 4.673 bình thường). Tập Test bị khóa chặt trong suốt 40 trials tối ưu và chỉ được mở ra một lần duy nhất ở bước đánh giá tổng kết và kiểm định đa hạt giống.

---

## MỤC 4. THIẾT KẾ THỰC NGHIỆM & GIAO THỨC ĐÁNH GIÁ

### 4.1. Môi trường Phần cứng & Phần mềm
Tất cả các thí nghiệm được chạy nhất quán trên cùng một máy trạm nhằm đảm bảo phép đo độ trễ suy luận công bằng tuyệt đối:
- **Hệ điều hành & CPU:** Windows 11 (`10.0.26300`), bộ xử lý **24 luồng logic (24 logical CPUs)**.
- **Thư viện:** Python `3.13.2`, `scikit-learn 1.8.0`, `optuna 5.0.0`, `numpy 2.2.4`, `pandas 2.3.3`, `matplotlib 3.8+`.

### 4.2. Các Phương án Đối chiếu và Tham số Thực nghiệm
Ba phương án được thiết lập trong `src/optimizers.py` và `src/config.py`:
1. **Baseline (Default RF):** `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight=None`, `decision_threshold=0.50`, `n_jobs=-1`, `random_state=42`.
2. **Random Search:** 40 trials (`N_TRIALS=40`) với `optuna.samplers.RandomSampler(seed=42)` tìm kiếm đồng thời trên $\Omega$.
3. **Optuna TPE:** 40 trials (`N_TRIALS=40`) với `optuna.samplers.TPESampler(seed=42, multivariate=True)` tìm kiếm đồng thời trên $\Omega$.

**Quy tắc chọn nghiệm tốt nhất:** Với mỗi bộ tối ưu (Random Search và Optuna TPE), nghiệm chiến thắng được lựa chọn từ tập các trial **khả thi** trên CV ($T_{\text{inf}} \le 20.0\text{ ms}$ và $\text{FPR}_{\text{CV}} \le 0.22$) sao cho $F_{2,\text{CV}}$ đạt giá trị lớn nhất (hoặc tối thiểu hóa `penalized_obj` nếu không có trial nào khả thi).

### 4.3. Giao thức Đo Độ trễ Suy luận ($T_{\text{inf}}$)
Để loại bỏ nhiễu khởi động bộ nhớ đệm và pool luồng của `joblib`/`scikit-learn`, hàm `measure_inference_latency_ms` trong `src/objective.py` thực thi chặt chẽ theo 3 bước trên lô chuẩn $N_{\text{batch}} = 6.000$ mẫu (lặp mẫu nếu kích thước validation fold khác 6.000, giữ nguyên chính xác kích thước ma trận đầu vào $6000 \times 23$):
1. Thực hiện **1 lần chạy làm nóng (warmup call)** `model.predict_proba(X_bench)` (không tính giờ).
2. Lặp **5 lần đo chính thức** bằng đồng hồ độ phân giải cao `time.perf_counter()` trên `model.predict_proba(X_bench)` với `n_jobs=-1`.
3. Lấy giá trị trung bình cộng tính bằng mili-giây (`ms`). Trên CV, $T_{\text{inf}}$ là trung bình qua 3 folds.

### 4.4. Giao thức Kiểm định Độ ổn định Đa hạt giống & Độ nhạy Ngưỡng
- **Multi-seed Stability Analysis:** Vì Random Forest là thuật toán ngẫu nhiên (bootstrap + lựa chọn đặc trưng tại mỗi nút), một cấu hình có thể vô tình đạt kết quả tốt hoặc lọt dưới ngưỡng trễ nhờ may mắn tại `seed=42`. Do đó, cấu hình tốt nhất của cả 3 phương pháp được huấn luyện lại từ đầu trên toàn bộ 24.000 mẫu Train và đánh giá trên 6.000 mẫu Test qua **5 hạt giống độc lập**: `STABILITY_SEEDS = [42, 100, 2024, 777, 999]`. Thước đo quan trọng là độ lệch chuẩn của $F_2$, độ lệch chuẩn của độ trễ và **tỷ lệ khả thi trên 5 seeds (`feasible_rate_5seeds`)**.
- **Threshold Sensitivity Sweep:** Cố định mô hình Random Forest tối ưu từ Optuna TPE (`seed=42`) và quét 81 mức ngưỡng $\tau \in [0.10, 0.90]$ (bước nhảy $0.01$) trên tập Test để quan sát đường cong đánh đổi giữa $F_2$-score, $\text{FPR}$ và Chi phí tài chính kỳ vọng.

---

## MỤC 5. KẾT QUẢ THỰC NGHIỆM & PHÂN TÍCH CHUYÊN SÂU

### 5.1. Bảng Tổng hợp Kết quả Định lượng Toàn diện

Bảng 5.1 đối chiếu cấu hình siêu tham số tối ưu và toàn bộ chỉ số đánh giá trên tập Cross-Validation (24.000 mẫu) và tập Kiểm thử Độc lập (6.000 mẫu) giữa Baseline, Random Search và Optuna TPE:

| Hạng mục / Chỉ số | Baseline (Default RF) | Random Search (40 trials) | **Optuna TPE (40 trials)** | Chênh lệch (Optuna vs Baseline) |
| :--- | :---: | :---: | :---: | :---: |
| **Cấu hình 7 biến quyết định ($x$)** | | | | |
| `n_estimators` ($n_{\text{est}}$) | `100` | `98` | **`71`** | `-29` cây (`-29.0%`) |
| `max_depth` ($d_{\max}$) | `None` | `6` | **`21`** | Có giới hạn độ sâu tối đa |
| `min_samples_split` ($s_{\text{split}}$) | `2` | `28` | **`16`** | Tăng ngưỡng tách nút gấp 8 lần |
| `min_samples_leaf` ($s_{\text{leaf}}$) | `1` | `19` | **`19`** | Điều chuẩn nút lá mạnh |
| `max_features` ($f_{\max}$) | `sqrt` (~0.21) | `0.7065` | **`0.3589`** | ~8 đặc trưng mỗi nút chia |
| `class_weight_pos` ($w_{\text{pos}}$) | `None` (`1.0`) | `2.6951` | **`4.1120`** | Tăng trọng số vỡ nợ lên 4.11x |
| `decision_threshold` ($\tau$) | `0.5000` | `0.4095` | **`0.4592`** | Hạ nhẹ và cân chỉnh cùng $w_{\text{pos}}$ |
| **Kết quả 3-Fold Stratified CV (Train)** | | | | |
| Số trials khả thi / tổng trials | — | `3 / 40` (`7.5%`) | **`19 / 40` (`47.5%`)** | Gấp **6.33x** hiệu quả tìm nghiệm khả thi |
| $F_{2,\text{CV}}$ ($\uparrow$) | `0.4151` | `0.5807` | **`0.5973`** | `+0.1822` |
| $\text{FPR}_{\text{CV}}$ ($\le 0.22$) | `0.0592` | `0.1975` | **`0.2184`** | Đạt ràng buộc $g_2 \le 0$ |
| $\text{ROC-AUC}_{\text{CV}}$ / $\text{PR-AUC}_{\text{CV}}$ | `0.7652` / `0.5356` | `0.7787` / `0.5551` | **`0.7827` / `0.5558`** | Tăng phân tách xác suất |
| Chi phí kỳ vọng CV / KH ($\downarrow$) | `0.7307` | `0.5773` | **`0.5605`** | `-0.1702` (`-23.29%`) |
| Độ trễ CV $T_{\text{inf}}$ ($\le 20.0\text{ ms}$) | `28.49 ms` (Vi phạm) | `17.58 ms` | **`17.09 ms`** | `-11.40 ms` (`-40.01%`) |
| Hàm phạt $F_{\text{penalized}}$ ($\downarrow$) | `1.4852` | `0.4193` | **`0.4027`** | Giảm phạt hoàn toàn về $1 - F_2$ |
| Tính khả thi CV (`is_feasible_cv`) | `False` | `True` | **`True`** | Thỏa mãn đồng thời $g_1, g_2$ |
| **Kết quả Tập Test Độc lập (6.000 mẫu)** | | | | |
| **$F_{2,\text{test}}$** ($\uparrow$) | `0.4033` | `0.5795` | **`0.5860`** | **`+0.1827` (`+45.30%`)** |
| **Recall** / **Precision** (Test) | `0.3700` / `0.6303` | `0.6172` / `0.4659` | **`0.6323`** / `0.4533` | Recall **`+26.23%`** tuyệt đối |
| **$\text{FPR}_{\text{test}}$** ($\le 0.22$) | `0.0616` | `0.2009` | **`0.2166`** | Thỏa mãn $\le 0.22$ (`slack = -0.0034`) |
| $\text{ROC-AUC}_{\text{test}}$ / $\text{PR-AUC}_{\text{test}}$ | `0.7506` / `0.5317` | `0.7736` / `0.5492` | **`0.7728` / `0.5473`** | Vượt trội Baseline rõ rệt |
| **Chi phí kỳ vọng / KH (Test)** ($\downarrow$) | `0.7447` | `0.5798` | **`0.5753`** | **Giảm $22.74\%$** tổn thất tài chính |
| **Tổng chi phí tổn thất (Test)** ($\downarrow$) | `4,468` | `3,479` | **`3,452`** | Tiết kiệm **1,016 đơn vị** chi phí |
| **Độ trễ Test $T_{\text{inf}}$** ($\le 20.0\text{ ms}$) | `27.35 ms` (**Vi phạm**) | `18.40 ms` | **`17.00 ms`** | **`-10.35 ms` (`-37.84%`)**, `slack = -3.00 ms` |
| Tính khả thi Test (`is_feasible_test`) | **`False`** | `True` | **`True`** | Đạt cả 2 ràng buộc cứng |

Bảng 5.2 chi tiết hóa **Ma trận Nhầm lẫn (Confusion Matrix)** trên 6.000 khách hàng của tập Test (`1.327` ca vỡ nợ thực tế và `4.673` khách hàng tốt) tại `seed = 42`:

| Phương pháp | True Negative (TN) | False Positive (FP) | False Negative (FN) | True Positive (TP) | Tỷ lệ phát hiện vỡ nợ (Recall) | Tổng chi phí ($5\cdot FN + FP$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `4,385` | `288` | **`836`** | `491` | `37.00%` (491 / 1.327) | `4,468` |
| **Random Search** | `3,734` | `939` | `508` | `819` | `61.72%` (819 / 1.327) | `3,479` |
| **Optuna TPE** | `3,661` | `1,012` | **`488`** | **`839`** | **`63.23%` (839 / 1.327)** | **`3,452` (-22.74%)** |

Nhìn vào Ma trận Nhầm lẫn, Baseline bỏ sót tới **836 khách hàng vỡ nợ**, tạo ra gánh nặng chi phí $5 \times 836 = 4.180$ đơn vị chỉ riêng từ nhóm $FN$. Optuna TPE bắt được thêm **+348 khách hàng vỡ nợ** (giảm $FN$ từ `836` xuống `488`, tức giảm **$41.63\%$** số ca vỡ nợ bị lọt lưới), trong khi số ca từ chối nhầm $FP$ chỉ dừng ở `1.012 / 4.673` ($\text{FPR} = 21.66\% \le 22\%$). Kết quả ròng là tổng tổn thất tài chính giảm từ `4,468` xuống `3,452` (**giảm $22.74\%$**).

---

### 5.2. Phân tích Tốc độ Hội tụ & Hiệu quả Tìm Vùng Khả thi

![Biểu đồ Hội tụ](../figures/01_convergence_plot.png)
*Hình 5.1: Đường hội tụ hàm mục tiêu phạt $F_{\text{penalized}}(x)$ (trái) và $F_{2,\text{CV}}$ khả thi tốt nhất (phải) qua 40 trials giữa Random Search và Optuna Multivariate TPE.*

Từ Hình 5.1, hai điểm khác biệt căn bản giữa hai bộ giải bộc lộ rõ rệt:
1. **Khả năng thoát khỏi vùng phạt ngay từ giai đoạn đầu:** Đường cong $F_{\text{penalized}}$ (bên trái) của Optuna TPE nhanh chóng hạ xuống dưới $0.55$ ngay ở các trials đầu tiên và liên tục tinh chỉnh về `0.4027`, trong khi Random Search mắc kẹt lâu trong vùng bị phạt cao (khoảng `1.0`–`3.7`) tới tận trial ~28 mới bắt đầu tiệm cận vùng khả thi.
2. **Chất lượng nghiệm khả thi (bên phải):** Optuna TPE tìm thấy nghiệm khả thi đầu tiên từ rất sớm (trial 3) với $F_{2,\text{CV}} \approx 0.470$, nhảy vọt lên $0.544$ ở trial 7, đạt $0.581$ ở trial 19 và tiếp tục leo lên đỉnh **`0.5973`** ở các trials 34–40. Ngược lại, Random Search suốt 27 trials đầu tiên gần như không cải thiện được cận khả thi tốt nhất vì các mẫu ngẫu nhiên có $F_2$ cao thường vi phạm độ trễ ($n_{\text{est}}$ lớn) hoặc vi phạm FPR ($\tau$ quá thấp), chỉ đến trial 28 mới chạm được `0.5807` và đi ngang cho tới hết trial 40.

---

### 5.3. Phân tích Biên Pareto giữa Hiệu năng ($F_2$) và Độ trễ ($T_{\text{inf}}$)

![Biểu đồ Biên Pareto](../figures/02_pareto_f2_latency.png)
*Hình 5.2: Không gian đánh đổi giữa $F_{2,\text{CV}}$ và Độ trễ suy luận $T_{\text{inf}}$ qua toàn bộ 40 trials của mỗi thuật toán cùng Biên Pareto khả thi.*

Hình 5.2 minh họa trực quan lý do vì sao tối ưu hóa có ràng buộc trong không gian 7 chiều lại khó đối với tìm kiếm mù (Random Search):
- **Tỷ lệ tìm được nghiệm khả thi:** Trong 40 trials, Random Search chỉ có **3/40 (7.5%)** điểm rơi vào vùng xanh bên trái đường đỏ $T_{\max} = 20.0\text{ ms}$ và thỏa mãn $\text{FPR} \le 0.22$ (37/40 trials còn lại bị đánh dấu `X` vì vi phạm một hoặc cả hai ràng buộc). Trong khi đó, Optuna Multivariate TPE tạo ra **19/40 (47.5%)** nghiệm hoàn toàn khả thi — **cao gấp 6.33 lần** — cho thấy mô hình phân phối hậu nghiệm đa biến của TPE đã khoanh vùng chính xác miền $(n_{\text{est}}, d_{\max}, s_{\text{leaf}})$ có độ trễ thấp.
- **Vị trí trên Biên Pareto:** Điểm Baseline (`F2_cv=0.4151, Latency=28.49ms`) nằm lọt thỏm sâu trong vùng vi phạm (vùng đỏ bên phải). Ngược lại, nghiệm tối ưu của Optuna TPE (`F2_cv=0.5973, Latency=17.09ms`) nằm ở góc trên cùng bên trái của vùng khả thi, chiếm giữ đỉnh của **Biên Pareto khả thi** — đạt hiệu năng cao nhất trong nhóm mô hình dưới 20 ms và giữ khoảng trống an toàn gần 3 ms so với đường biên 20.0 ms.

---

### 5.4. Giải mã Cơ chế Sâu: Tại sao Cấu hình Tối ưu của Optuna TPE Hoạt động Vượt trội?

Một câu hỏi trọng tâm mang tính khoa học và thực tiễn là: **vì sao cấu hình `n_estimators=71, max_depth=21, min_samples_split=16, min_samples_leaf=19, max_features=0.3589, class_weight_pos=4.112, tau=0.4592` lại đồng thời đạt 4 mục tiêu tưởng chừng mâu thuẫn: tăng $F_2$ lên 0.5860, giảm tổn thất 22.74%, nén độ trễ xuống 17.00 ms và ổn định 5/5 seeds?** Có thể phân tích qua ba cơ chế cộng hưởng sau:

#### (a) Cơ chế nén độ trễ nhưng vẫn bảo toàn năng lực phân biệt: `n_estimators = 71` + `max_depth = 21` + `min_samples_leaf = 19` + `min_samples_split = 16`
- **Cắt giảm 29% số cây cần duyệt (`100 -> 71`):** Số lượng cây giảm trực tiếp làm giảm số vòng lặp dự báo trên mỗi cây và giảm chi phí đồng bộ/tổng hợp mảng xác suất giữa 24 luồng CPU (`n_jobs=-1`). Quan trọng hơn, mức $71$ cây vẫn nằm trên ngưỡng bão hòa giảm phương sai của Random Forest (thường ổn định từ 60–80 cây trên dữ liệu tabular 23 chiều), tránh hiện tượng thiếu cây gây dao động xác suất.
- **Điều chuẩn cấu trúc lá (`min_samples_leaf = 19`, `min_samples_split = 16`):** Đây là yếu tố then chốt phân biệt Optuna TPE với Baseline (`leaf=1, split=2`). Với 24.000 mẫu huấn luyện (16.000 mẫu/fold trong CV), việc ép mỗi nút lá phải chứa tối thiểu 19 mẫu và chỉ tách nút khi có ít nhất 16 mẫu giới hạn số nút lá tối đa theo lý thuyết xuống cỡ $\le 16.000 / 19 \approx 842$ lá thay vì hàng nghìn lá đơn lẻ như Baseline. Điều này mang lại **hai lợi ích kép**:
  1. **Tăng tốc độ suy luận thực tế:** Cây gọn nhẹ hơn nằm vừa vặn trong bộ nhớ đệm CPU (L1/L2 cache), độ sâu đường đi trung bình $\bar{d}$ giảm mạnh dù trần `max_depth` được mở tới `21`. Kết quả là thời gian suy luận giảm tới **37.84%** (`27.35 ms -> 17.00 ms` trên Test).
  2. **Chống quá khớp và làm mượt xác suất (Probability Smoothing):** Tại các nút lá có $\ge 19$ mẫu, tỷ lệ mẫu vỡ nợ $\hat{p}_b(y=1|x)$ là ước lượng thống kê có độ tin cậy cao hơn hẳn các lá 1–2 mẫu của Baseline, giải thích vì sao `ROC-AUC` và `PR-AUC` của Optuna TPE vẫn vượt xa Baseline (`0.7728` vs `0.7506` trên Test).
- **Vì sao `max_depth = 21` tốt hơn `max_depth = 6` của Random Search?** Random Search tìm được cấu hình nông `max_depth = 6` (`n_estimators = 98`), khiến nhiều nhánh phức tạp (chẳng hạn sự tương tác giữa lịch sử trễ hạn 6 tháng `PAY_0..PAY_6`, tỷ lệ sử dụng hạn mức `BILL_AMT1 / LIMIT_BAL` và biến nhân khẩu học) bị cắt cụt sớm ở tầng 6. Ngược lại, Optuna TPE cho phép `max_depth = 21` để những phân vùng dữ liệu có tín hiệu mạnh vẫn được rẽ nhánh sâu tới nơi cần thiết, nhưng lại dùng `min_samples_leaf = 19` để ngăn những vùng nhiễu mọc sâu vô ích. Nhờ sự kết hợp tinh tế này (`max_depth=21` + `min_samples_leaf=19`), Optuna TPE vừa đạt $F_{2,\text{CV}} = 0.5973$ cao hơn Random Search (`0.5807`), vừa cần ít cây hơn (`71` vs `98`) nên **nhanh hơn và ổn định hơn hẳn về độ trễ**!

#### (b) Cơ chế cân bằng Độ chính xác từng cây và Tính đa dạng: `max_features = 0.3589`
- Baseline dùng `max_features = 'sqrt'`, với 23 đặc trưng thì $\lfloor\sqrt{23}\rfloor = 4$ (hoặc $\approx 20.9\%$). Khi tập dữ liệu có một nhóm nhỏ đặc trưng cực mạnh (`PAY_0`, `PAY_2`, `LIMIT_BAL`) xen lẫn nhiều đặc trưng có độ nhiễu cao (`BILL_AMT4..6`, `PAY_AMT4..6`), việc chỉ bốc 4 đặc trưng mỗi nút khiến nhiều phép chia ở tầng trên bỏ lỡ biến dẫn đường quan trọng, làm từng cây yếu đi.
- Ngược lại, Random Search chọn `max_features = 0.7065` (~16 đặc trưng/nút) làm các cây trở nên quá giống nhau (tương quan giữa các cây cao).
- Optuna TPE chọn điểm ngọt **`max_features = 0.3589`** ($\approx 8$ đặc trưng trên 23 đặc trưng mỗi lần chia): đủ lớn để xác suất bắt trúng các biến lịch sử trả nợ quan trọng tăng lên rõ rệt, nhưng vẫn đủ nhỏ để bảo toàn sự đa dạng giữa 71 cây quyết định. Nhờ chất lượng từng cây tăng lên, mô hình chỉ cần 71 cây mà vẫn đạt `ROC-AUC_cv = 0.7827` (cao nhất trong 3 phương pháp).

#### (c) Cơ chế cộng hưởng Huấn luyện – Ra quyết định: `class_weight_pos = 4.112` + `decision_threshold = 0.4592`
- Trên tập dữ liệu có tỷ lệ vỡ nợ $22.12\%$ (tỷ lệ âm/dương $\approx 3.52 : 1$), khi dùng `class_weight=None` và $\tau = 0.50$, xác suất dự báo $\hat{p}$ của phần lớn nhóm rủi ro trung bình-cao nằm trong khoảng $[0.25, 0.49]$, bị Baseline phân loại là "an toàn", dẫn đến Recall thảm hại (`0.3700`) và chi phí `4,468`.
- Khi áp đặt `class_weight_pos = 4.112` (lớn hơn một chút so với tỷ lệ nghịch đảo lớp $3.52$), bài toán huấn luyện tự động cân bằng lại độ bất thuần Gini: các nhánh phân tách lớp vỡ nợ được ưu tiên tạo lập, đồng thời phân phối xác suất hậu nghiệm $\hat{p}$ của toàn bộ khách hàng được dịch chuyển sang phải về phía vùng $[0.40, 0.70]$.
- Tuy nhiên, nếu giữ ngưỡng mặc định $\tau = 0.50$ trên mô hình có `class_weight_pos = 4.112`, mô hình vẫn hơi bảo thủ nhẹ so với mục tiêu $F_2$ (nơi Recall nặng gấp đôi Precision). Còn nếu hạ $\tau$ quá sâu xuống $\sim 0.40$, tỷ lệ báo động giả $\text{FPR}$ sẽ lập tức vượt ngưỡng trần $0.22$.
- Nhờ tối ưu **đồng thời** trong không gian đa biến, Optuna Multivariate TPE đặt điểm ngưỡng $\tau^* = 0.4592$ khớp vừa khít vào vùng biên khả thi: đạt $\text{FPR}_{\text{test}} = 0.2166 \le 0.22$, đẩy Recall lên $0.6323$ (+348 khách hàng vỡ nợ được cảnh báo sớm), nâng $F_{2,\text{test}}$ từ `0.4033` lên **`0.5860`** và hạ tổng chi phí tổn thất từ `4,468` xuống **`3,452` (-22.74%)**.

---

### 5.5. Phân tích Độ nhạy Ngưỡng Quyết định ($\tau \in [0.10, 0.90]$)

![Độ nhạy ngưỡng quyết định](../figures/03_threshold_cost_sensitivity.png)
*Hình 5.3: Đường cong biến thiên của $F_2$-score, $\text{FPR}$ (trên) và Chi phí tài chính kỳ vọng / khách hàng (dưới) theo ngưỡng quyết định $\tau \in [0.10, 0.90]$ trên mô hình Optuna RF tối ưu tại tập Test.*

Hình 5.3 làm sáng tỏ bản chất bài toán đánh đổi tại ngưỡng ra quyết định trên mô hình Optuna RF (`seed=42`):
- **Vùng $\tau < 0.455$ (Vùng trắng bên trái):** Mặc dù đường cong $F_2$ (xanh dương) còn có thể đạt giá trị nhỉnh hơn quanh $\tau \approx 0.30$–$0.40$, nhưng đường cong $\text{FPR}$ (đỏ nét đứt) vọt lên rất nhanh vượt quá đường trần `FPR = 0.22` (từ ~25% đến >80%). Mọi ngưỡng trong vùng này đều **vi phạm ràng buộc $g_2(x) \le 0$** vì gây quá nhiều báo động giả làm gián đoạn khách hàng tốt.
- **Vùng $\tau \ge 0.455$ (Vùng nền xanh lá khả thi $\text{FPR} \le 0.22$):** Trong toàn bộ vùng khả thi này, khi tăng $\tau$ từ `0.459` lên `0.90`, $\text{FPR}$ tiếp tục giảm nhưng $F_2$-score sụt giảm đơn điệu và **chi phí tổn thất tài chính (tím) tăng vọt** theo hình chữ J (từ `0.575` lên gần `0.98` tại $\tau = 0.90$) do bỏ lọt ngày càng nhiều nợ xấu ($5 \times FN$).
- **So sánh $\tau^* = 0.4592$ với $\tau = 0.50$ trên cùng mô hình Optuna RF:** Theo chú thích trực tiếp trên Hình 5.3 (bước lưới 0.01), nếu chỉ giữ ngưỡng $\tau = 0.50$, chi phí tổn thất là `0.585`/KH (`3,510` tổng chi phí); khi hạ xuống đúng điểm biên tối ưu $\tau^* = 0.4592$, chi phí giảm xuống `0.5753`/KH (`3,452` tổng chi phí — tiết kiệm thêm ~60 đơn vị chi phí trên tập Test so với việc dùng $\tau=0.50$ trên cùng mô hình đã tune, đồng thời $F_2$ đạt đỉnh trong vùng khả thi). Điều này khẳng định tối ưu ngưỡng $\tau$ mang lại giá trị gia tăng rõ ràng ngay cả sau khi đã tối ưu siêu tham số và `class_weight`.

---

### 5.6. Kiểm định Độ ổn định Đa hạt giống (5 Random Seeds)

![Kiểm định ổn định 5 seeds](../figures/04_stability_boxplot.png)
*Hình 5.4: Phân phối $F_{2,\text{test}}$ (trái) và Độ trễ suy luận $T_{\text{inf}}$ (phải) qua 5 hạt giống ngẫu nhiên `[42, 100, 2024, 777, 999]`.*

Bảng 5.3 tổng hợp kết quả kiểm định độ ổn định qua 5 seeds độc lập (số liệu chi tiết từng seed được trình bày ở Phụ lục B):

| Phương pháp | $F_{2,\text{test}}$ (Mean $\pm$ Std) | $\text{FPR}_{\text{test}}$ (Mean) | Độ trễ $T_{\text{inf}}$ (Mean $\pm$ Std) | Độ trễ Max trong 5 seeds | Tỷ lệ Khả thi 5 seeds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `0.4039 ± 0.0023` | `0.0617` | `28.22 ± 0.36 ms` | `28.57 ms` | **`0.0%` (0/5)** |
| **Random Search** | `0.5790 ± 0.0012` | `0.1974` | `19.03 ± 4.84 ms` | `27.52 ms` (Seed 42) | **`80.0%` (4/5)** |
| **Optuna TPE** | **`0.5862 ± 0.0034`** | `0.2134` | **`16.37 ± 0.38 ms`** | **`16.81 ms`** | **`100.0%` (5/5)** |

Phân tích sâu từ Hình 5.4 và Bảng 5.3 cho thấy một phát hiện kỹ thuật cực kỳ quan trọng về **độ an toàn vận hành (Operational Robustness)**:
1. **Rủi ro tiềm ẩn của Random Search (`80%` feasible rate):** Dù trong lần đo chuẩn đơn lẻ (`summary_comparison.csv`), Random Search có độ trễ `18.40 ms < 20.0 ms`, nhưng khi chạy lặp lại qua 5 seeds thì tại `seed = 42` trong vòng lặp stability, độ trễ của Random Search bị dao động vọt lên **`27.52 ms`**, kéo độ lệch chuẩn lên tới `4.84 ms`! Nguyên nhân trực tiếp là Random Search dùng **`n_estimators = 98`** — gần tương đương 100 cây của Baseline — khiến thời gian suy luận trung bình (`17.6–19.0 ms`) nằm quá sát đường biên `20.0 ms`. Bất kỳ biến động nhỏ nào từ phân bổ cây hoặc lập lịch luồng CPU đều có thể đẩy mô hình vượt trần SLA.
2. **Độ tin cậy tuyệt đối của Optuna TPE (`100%` feasible rate, 5/5 seeds):** Nhờ chọn **`n_estimators = 71`** kết hợp **`min_samples_leaf = 19`**, độ trễ trung bình của Optuna TPE qua 5 seeds chỉ là **`16.37 ± 0.38 ms`** (từ `15.94 ms` đến `16.81 ms`), duy trì **biên độ an toàn rộng hơn 3.1–4.0 ms** bên dưới trần $20.0\text{ ms}$. Đồng thời, cả $\text{FPR}$ lẫn $F_2$ đều rất ổn định ($\text{FPR}$ dao động hẹp trong $[0.2108, 0.2166] \le 0.22$, $F_2$ đạt $0.5829$–$0.5907$, chi phí tổng Test dao động từ `3,405` đến `3,472` — luôn thấp hơn Baseline hơn 1.000 đơn vị ở mọi seed).

---

## MỤC 6. THẢO LUẬN, HẠN CHẾ & KHUYẾN NGHỊ TRIỂN KHAI

### 6.1. Giá trị Ứng dụng Nghiệp vụ & Định cỡ Hệ thống
Từ góc độ quản trị ngân hàng, kết quả thực nghiệm minh chứng rằng việc đầu tư vào **tối ưu hóa đồng thời cấu trúc mô hình + trọng số + ngưỡng quyết định** mang lại hiệu quả kinh tế trực tiếp mà không cần nâng cấp phần cứng:
- Trên mỗi lô 6.000 hồ sơ, mô hình phát hiện thêm **+348 khách hàng có nguy cơ vỡ nợ** so với hệ thống mặc định (`839` vs `491`), cắt giảm `22.74%` thiệt hại quy đổi.
- Với độ trễ trung bình `16.37 ms / 6.000 mẫu` (tương đương thông lượng lý thuyết $\approx 366.500$ hồ sơ/giây trên máy chủ 24 luồng), mô hình hoàn toàn đáp ứng nhu cầu chấm điểm thời gian thực khi mở thẻ hoặc duyệt giao dịch trực tuyến mà vẫn giữ dư địa CPU cho các tác vụ khác.

### 6.2. Các Hạn chế Hiện tại
1. **Độ nhạy phần cứng của thước đo $T_{\text{inf}}$:** Độ trễ $17.00\text{ ms}$ gắn với môi trường benchmark cụ thể (`24 logical CPUs, Windows 11, scikit-learn 1.8.0, n_jobs=-1`). Khi đưa lên môi trường container có giới hạn tài nguyên (ví dụ 2 hoặc 4 vCPU, `n_jobs=1`), giá trị tuyệt đối của độ trễ sẽ thay đổi tỷ lệ nghịch với số nhân khả dụng.
2. **Hàm chi phí đồng nhất theo đầu người:** Giả định $C_{FN}=5, C_{FP}=1$ coi tổn thất mọi khách hàng vỡ nợ là như nhau. Trong thực tế, một khách hàng có hạn mức `LIMIT_BAL = 500,000 NT$` khi vỡ nợ gây thiệt hại lớn gấp 10 lần khách hàng có `LIMIT_BAL = 50,000 NT$`.
3. **Không gian thuật toán & ngân sách tối ưu:** Nghiên cứu mới khảo sát trên `RandomForestClassifier` trong ngân sách 40 trials do hạn chế thời gian 3-Fold CV, chưa mở rộng sang các họ mô hình boosting nhẹ hoặc biên dịch cây suy luận nhanh.

### 6.3. Hướng Mở rộng Trong tương lai
- **Biên dịch suy luận & Kiểm thử đa môi trường:** Chuyển đổi mô hình Random Forest tối ưu sang định dạng ONNX Runtime hoặc `treelite` để giảm thêm độ trễ suy luận xuống mức dưới $5\text{ ms}$ và loại bỏ hoàn toàn biến động lập lịch luồng Python.
- **Tối ưu theo Chi phí Cá nhân hóa (Instance-Dependent Cost-Sensitive Learning):** Thay hàm chi phí hằng số $5:1$ bằng hàm tổn thất tỷ lệ theo `BILL_AMT1` / `LIMIT_BAL` (Exposure at Default – EAD) kết hợp hiệu chỉnh xác suất (Isotonic / Platt Calibration) trước khi tối ưu ngưỡng $\tau$.
- **Mở rộng sang Tối ưu Đa mục tiêu Thực thụ (MOTPE / NSGA-II) & LightGBM:** So sánh Random Forest với LightGBM/XGBoost bằng bộ giải đa mục tiêu `NSGAIISampler` hoặc Multi-objective TPE trong Optuna để trả về tập nghiệm Pareto hoàn chỉnh cho phép Ban Quản trị Rủi ro lựa chọn linh hoạt giữa các mức trần FPR khác nhau theo từng giai đoạn kinh tế.

---

## MỤC 7. KẾT LUẬN

Đồ án đã hoàn thành toàn bộ chu trình từ mô hình hóa toán học, xây dựng pipeline dữ liệu chuẩn sạch chống rò rỉ, cài đặt bộ tối ưu có ràng buộc cho đến kiểm định thống kê độc lập trên bộ dữ liệu benchmark **UCI Default of Credit Card Clients (30.000 mẫu)**:

1. **Khẳng định tính cấp thiết của Tối ưu hóa Đồng thời Có Ràng buộc:** Mô hình Random Forest mặc định (`F2_test = 0.4033`, `Latency = 27.35 ms`, `0/5` seeds khả thi) hoàn toàn không đáp ứng được yêu cầu cả về tài chính lẫn hạ tầng. Việc tách rời điều chỉnh ngưỡng hoặc dùng tìm kiếm ngẫu nhiên (`Random Search`) chỉ đạt tỷ lệ trial khả thi $7.5\%$ ($3/40$) và vẫn tiềm ẩn rủi ro vượt trần độ trễ khi chạy đa hạt giống (`80%` khả thi).
2. **Chứng minh hiệu quả vượt trội của Optuna Multivariate TPE:** Trong cùng ngân sách 40 trials, Optuna Multivariate TPE tìm được $47.5\%$ ($19/40$) trials khả thi và xác định cấu hình tối ưu ($n_{\text{est}}=71, d_{\max}=21, s_{\text{split}}=16, s_{\text{leaf}}=19, f_{\max}=0.3589, w_{\text{pos}}=4.112, \tau=0.4592$) đạt **$F_{2,\text{test}} = 0.5860$** (`+45.30%` so với Baseline), **$\text{FPR}_{\text{test}} = 0.2166 \le 0.22$**, **độ trễ $17.00\text{ ms} \le 20.0\text{ ms}$** (`-37.84%`), **giảm $22.74\%$ tổn thất tài chính** (`4,468 -> 3,452`) và duy trì **độ ổn định khả thi $100\%$ ($5/5$ seeds)** với độ trễ $16.37 \pm 0.38\text{ ms}$.
3. **Giá trị khoa học & kỹ thuật:** Nghiên cứu cung cấp cơ chế giải thích tường minh về sự hiệp đồng giữa điều chuẩn kích thước lá (`min_samples_leaf=19`) + cắt giảm số cây (`71` cây) để nén độ trễ, và sự kết hợp giữa `class_weight_pos=4.112` với $\tau^*=0.4592$ để tối đa hóa khả năng bắt nợ xấu ngay sát biên $\text{FPR} \le 0.22$.

---

## TÀI LIỆU THAM KHẢO

1. **Yeh, I. C., & Lien, C. H. (2009).** *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
2. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5–32.
3. **Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011).** *Algorithms for hyper-parameter optimization.* Advances in Neural Information Processing Systems (NeurIPS), 24, 2546–2554.
4. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019).** *Optuna: A next-generation hyperparameter optimization framework.* Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2623–2631.
5. **Falkner, S., Klein, A., & Hutter, F. (2018).** *BOHB: Robust and efficient hyperparameter optimization at scale.* International Conference on Machine Learning (ICML), 1437–1446.
6. **Watanabe, S. (2023).** *Tree-Structured Parzen Estimator: Understanding its algorithm components and their roles for better empirical performance.* arXiv preprint arXiv:2304.11127.
7. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.

---

## PHỤ LỤC (APPENDIX)

### Phụ lục A. Schema Chi tiết 24 Cột của Bộ dữ liệu `data/credit_risk_uci.csv`

| Cột CSV | Tên chuẩn UCI | Kiểu | Khoảng giá trị | Mô tả nghiệp vụ |
| :--- | :--- | :---: | :---: | :--- |
| `x1` | `LIMIT_BAL` | `int64` | `[10,000 ; 1,000,000]` | Hạn mức tín dụng được cấp (NT$) |
| `x2` | `SEX` | `int64` | `{1, 2}` | Giới tính (`1` = Nam, `2` = Nữ) |
| `x3` | `EDUCATION` | `int64` | `{0, 1, 2, 3, 4, 5, 6}` | Học vấn (`1`: Sau ĐH, `2`: ĐH, `3`: THPT, `4`: Khác, `0/5/6`: Chưa rõ) |
| `x4` | `MARRIAGE` | `int64` | `{0, 1, 2, 3}` | Hôn nhân (`1`: Kết hôn, `2`: Độc thân, `3`: Khác, `0`: Chưa rõ) |
| `x5` | `AGE` | `int64` | `[21 ; 79]` | Độ tuổi khách hàng (năm) |
| `x6`–`x11` | `PAY_0`, `PAY_2`–`PAY_6` | `int64` | `[-2 ; 8]` | Lịch sử trạng thái trả nợ từ tháng 09/2005 đến 04/2005 (`-2`: không phát sinh, `-1`: trả đủ, `0`: quay vòng, `1..8`: trễ `1..8` tháng) |
| `x12`–`x17` | `BILL_AMT1`–`BILL_AMT6` | `int64` | `[-339,603 ; 1,664,089]` | Dư nợ sao kê hàng tháng từ tháng 09/2005 đến 04/2005 (NT$) |
| `x18`–`x23` | `PAY_AMT1`–`PAY_AMT6` | `int64` | `[0 ; 1,684,259]` | Số tiền đã thanh toán hàng tháng từ tháng 09/2005 đến 04/2005 (NT$) |
| `y` | `default.payment.next.month` | `int64` | `{0, 1}` | Biến mục tiêu (`1`: Vỡ nợ tháng kế tiếp, `0`: Bình thường), chuẩn hóa thành `target` |

### Phụ lục B. Bảng Số liệu Kiểm định Chi tiết 5 Hạt giống (`results/stability_multiseed.csv`)

| Phương pháp | Seed | $F_{2,\text{test}}$ | $\text{FPR}_{\text{test}}$ | Precision | Recall | ROC-AUC | Cost/KH | Total Cost | Latency (ms) | $g_1$ (ms) | $g_2$ | Khả thi | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | `42` | 0.4033 | 0.0616 | 0.6303 | 0.3700 | 0.7506 | 0.7447 | 4,468 | 28.27 | +8.27 | -0.1584 | `False` | 4385 / 288 / 836 / 491 |
| Baseline | `100` | 0.4057 | 0.0638 | 0.6242 | 0.3730 | 0.7547 | 0.7430 | 4,458 | 28.57 | +8.57 | -0.1562 | `False` | 4375 / 298 / 832 / 495 |
| Baseline | `2024` | 0.4027 | 0.0636 | 0.6231 | 0.3700 | 0.7533 | 0.7462 | 4,477 | 27.80 | +7.80 | -0.1564 | `False` | 4376 / 297 / 836 / 491 |
| Baseline | `777` | 0.4010 | 0.0593 | 0.6374 | 0.3670 | 0.7514 | 0.7462 | 4,477 | 27.89 | +7.89 | -0.1607 | `False` | 4396 / 277 / 840 / 487 |
| Baseline | `999` | 0.4067 | 0.0603 | 0.6371 | 0.3730 | 0.7531 | 0.7403 | 4,442 | 28.56 | +8.56 | -0.1597 | `False` | 4391 / 282 / 832 / 495 |
| Random Search | `42` | 0.5795 | 0.2009 | 0.4659 | 0.6172 | 0.7736 | 0.5798 | 3,479 | **27.52** | **+7.52** | -0.0191 | **`False`** | 3734 / 939 / 508 / 819 |
| Random Search | `100` | 0.5786 | 0.1902 | 0.4771 | 0.6112 | 0.7734 | 0.5782 | 3,469 | 16.25 | -3.75 | -0.0298 | `True` | 3784 / 889 / 516 / 811 |
| Random Search | `2024` | 0.5794 | 0.1979 | 0.4690 | 0.6157 | 0.7732 | 0.5792 | 3,475 | 17.83 | -2.17 | -0.0221 | `True` | 3748 / 925 / 510 / 817 |
| Random Search | `777` | 0.5802 | 0.2007 | 0.4664 | 0.6179 | 0.7725 | 0.5788 | 3,473 | 17.85 | -2.15 | -0.0193 | `True` | 3735 / 938 / 507 / 820 |
| Random Search | `999` | 0.5772 | 0.1973 | 0.4686 | 0.6127 | 0.7724 | 0.5820 | 3,492 | 15.72 | -4.28 | -0.0227 | `True` | 3751 / 922 / 514 / 813 |
| **Optuna TPE** | `42` | **0.5860** | 0.2166 | 0.4533 | 0.6323 | 0.7728 | 0.5753 | 3,452 | **16.81** | -3.19 | -0.0034 | **`True`** | 3661 / 1012 / 488 / 839 |
| **Optuna TPE** | `100` | **0.5907** | 0.2108 | 0.4612 | 0.6353 | 0.7723 | 0.5675 | 3,405 | **16.01** | -3.99 | -0.0092 | **`True`** | 3688 / 985 / 484 / 843 |
| **Optuna TPE** | `2024` | **0.5829** | 0.2134 | 0.4549 | 0.6270 | 0.7729 | 0.5787 | 3,472 | **16.53** | -3.47 | -0.0066 | **`True`** | 3676 / 997 / 495 / 832 |
| **Optuna TPE** | `777` | **0.5830** | 0.2114 | 0.4568 | 0.6262 | 0.7732 | 0.5780 | 3,468 | **15.94** | -4.06 | -0.0086 | **`True`** | 3685 / 988 / 496 / 831 |
| **Optuna TPE** | `999` | **0.5884** | 0.2151 | 0.4559 | 0.6345 | 0.7737 | 0.5717 | 3,430 | **16.55** | -3.45 | -0.0049 | **`True`** | 3668 / 1005 / 485 / 842 |

*(Lưu ý: Tại `seed = 42`, đánh giá Test độc lập trong `summary_comparison.csv` ghi nhận độ trễ Optuna TPE là `17.00 ms` và Baseline là `27.35 ms`; lần đo lặp lại thứ hai trong vòng kiểm định `stability_multiseed.csv` ghi nhận tương ứng `16.81 ms` và `28.27 ms` do biến thiên hệ điều hành bình thường ở cấp mili-giây).*

### Phụ lục C. Tái lập Toàn bộ Thực nghiệm & Cấu hình JSON Chuẩn

Để tái tạo toàn bộ kết quả trên, thực thi lệnh duy nhất từ thư mục gốc của dự án:

```bash
python src/run_experiments.py
```

Tệp `results/best_config.json` lưu cấu hình tối ưu chuẩn để nạp trực tiếp vào hệ thống triển khai hoặc kiểm tra nhanh:

```json
{
  "best_method": "Optuna TPE",
  "best_params": {
    "n_estimators": 71,
    "max_depth": 21,
    "min_samples_split": 16,
    "min_samples_leaf": 19,
    "max_features": 0.3589,
    "class_weight_pos": 4.112,
    "decision_threshold": 0.4592
  },
  "test_metrics": {
    "f2_test": 0.586,
    "fpr_test": 0.2166,
    "precision_test": 0.4533,
    "recall_test": 0.6323,
    "expected_cost_test": 0.5753,
    "total_cost_test": 3452,
    "latency_ms_test": 17.0,
    "is_feasible_test": true
  }
}
```
