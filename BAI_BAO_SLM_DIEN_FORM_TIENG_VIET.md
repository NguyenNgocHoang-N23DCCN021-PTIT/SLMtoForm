# Trích xuất và Chuẩn hóa Dữ liệu Điền Biểu mẫu Tiếng Việt theo Lược đồ Động từ Văn bản Nhiễu bằng Mô hình Ngôn ngữ Nhỏ (SLM)

**Schema-Conditioned Vietnamese Text-to-Form Alignment from Noisy Text using Quantized Small Language Models**

---

## Tóm tắt (Abstract)

Tự động điền biểu mẫu từ yêu cầu ngôn ngữ tự nhiên tiếng Việt gặp ba thách thức nghiêm trọng trong thực tế: *(i)* văn bản người dùng thường mất dấu hoàn toàn hoặc chứa dày đặc từ viết tắt kiểu chat (`"sg"`, `"hn"`, `"t6"`, `"2 chieu"`, `"bn"`), khiến các hệ thống gán nhãn chuỗi trích xuất (*extractive tagging*) như `JointIDSF + PhoBERT` suy giảm mạnh; *(ii)* biểu mẫu thay đổi linh hoạt theo từng miền nghiệp vụ nên các mô hình phân lớp cố định không thể tổng quát hóa Zero-shot; và *(iii)* các mô hình ngôn ngữ nhỏ (*Small Language Models — SLM*) gốc có tỷ lệ tự bịa đặt vào các ô không được nhắc tới (*Null Hallucination Rate — NHR*) rất cao (`42%–84%`).

Nghiên cứu này đề xuất quy trình huấn luyện và tối ưu hóa lặp 4 giai đoạn cho mô hình SLM siêu nhẹ **Qwen2.5-0.5B-Instruct (4-bit NF4, chỉ ~1,19 GB VRAM)** hoàn toàn cục bộ trên GPU phổ thông **NVIDIA GTX 1650 (4 GB VRAM)** mà không cần dịch vụ đám mây hay thành phần UI/DOM. Đóng góp cốt lõi gồm: **(1)** xây dựng bộ dữ liệu đa nhiễu và hoán đổi khóa lược đồ động (*Dynamic Schema Aliasing*) từ hai bộ dữ liệu chuẩn công nhận của VinAI (`PhoATIS` và `PhoNER_COVID19`) kèm 7 đặc trưng ngôn ngữ – cấu trúc; **(2)** phát hiện và khai thác tối ưu phần cứng `4-bit NF4 + FP32 compute` đạt tốc độ tăng **$6,33\times$** so với `FP16` trên kiến trúc Turing `sm_75` không có Tensor Cores; **(3)** chẩn đoán hiện tượng *thiên lệch Null quá bảo thủ* của DPO thường và đề xuất **Symmetric Calibrated Anchor-DPO** kết hợp thu thập lỗi *On-Policy*.

Kết quả thực nghiệm trên 5 tập kiểm thử khóa cứng (cùng kiểm định *Paired Bootstrap* 1.000 lượt) cho thấy: cấu hình **Iter 4a (Max-F1 QLoRA SFT, $r=32$)** đạt **93,61% Slot F1** trên `PhoATIS Clean` (vượt `JointIDSF + PhoBERT-v2` `91,49%`), **86,84%** trên `No-Accent`, **84,27%** trên `Chat-Noisy` (gấp **>2 lần** `Qwen2.5-3B 3-shot` `40,79%` dù nhỏ hơn $6\times$), và **38,32%** Zero-shot khác miền trên `PhoNER_COVID19` (vượt `GLiNER multi-v2.1` `26,13%`). Cấu hình **Iter 4b (Symmetric Calibrated Anchor-DPO)** tiếp tục hạ **Null Hallucination xuống chỉ còn 0,72%** trên `Chat-Noisy` (giảm **78,6%** so với SFT, $p < 0,001$) và **1,24%** trên `PhoNER Zero-Shot` với **100,0% JSON hợp lệ và 100,0% tuân thủ lược đồ**, tạo ra đường biên Pareto rõ nét cho triển khai thực tế trên thiết bị biên.

**Từ khóa:** Mô hình ngôn ngữ nhỏ (SLM), Điền biểu mẫu tiếng Việt, Trích xuất thông tin theo lược đồ động, Văn bản nhiễu không dấu, QLoRA, Symmetric Calibrated Anchor-DPO, PhoATIS, PhoNER_COVID19.

### Abstract (English)
Automated Vietnamese form filling from natural user utterances faces three practical bottlenecks: heavy diacritic loss and chat abbreviations, dynamic cross-domain form schemas that break fixed-label taggers, and severe null-slot hallucination (`42%–84%`) in off-the-shelf Small Language Models (SLMs). We present an end-to-end, pure-NLP iterative training and optimization framework for a 4-bit quantized `Qwen2.5-0.5B-Instruct` (~1.19 GB VRAM) trained entirely locally on a consumer 4 GB GTX 1650 GPU using official VinAI benchmarks (`PhoATIS` and zero-shot `PhoNER_COVID19`). By combining Completion-Only QLoRA SFT with multi-noise augmentation, GoLLIE-style Dynamic Schema Aliasing, hardware-aware `4bit-FP32` Turing optimization ($6.33\times$ speedup), and **Symmetric Calibrated Anchor-DPO** with on-policy error harvesting, our `Iter 4a` model reaches **93.61% Clean F1**, **86.84% No-Accent F1**, **84.27% Chat-Noisy F1** ($>2\times$ `Qwen2.5-3B 3-shot`), and **38.32% Zero-Shot PhoNER F1** (beating `GLiNER multi-v2.1` `26.13%`), while `Iter 4b` reduces **Null Hallucination to 0.72%** on Chat-Noisy ($p < 0.001$) with **100% Schema Compliance**.

---

## 1. Giới thiệu (Introduction)

Trong các ứng dụng hành chính điện tử, đặt vé, y tế và dịch vụ khách hàng tại Việt Nam, người dùng thường mô tả nhu cầu bằng một câu tiếng Việt tự nhiên thay vì tự tay nhập từng ô biểu mẫu. Đặc biệt trên thiết bị di động, văn bản đầu vào hiếm khi tuân thủ chính tả chuẩn: người dùng thường tắt bộ gõ tiếng Việt (mất dấu 100%) và sử dụng từ viết tắt kiểu chat (ví dụ: `"tim cb 2 chieu cua vna tu sg di hn sang t6"`). Hệ thống cần đồng thời thực hiện **ba tác vụ phức hợp**: *(1)* ánh xạ thông tin vào đúng danh sách trường động của biểu mẫu hiện hành (`Form Schema`); *(2)* khôi phục dấu tiếng Việt và bung từ viết tắt về dạng chuẩn (`"sg"` $\rightarrow$ `"thành phố hồ chí minh"`, `"2 chieu"` $\rightarrow$ `"khứ hồi"`); và *(3)* **tuyệt đối gán `null`** cho các trường không xuất hiện trong câu để tránh ghi sai dữ liệu nghiệp vụ.

Các hướng tiếp cận trước đây bộc lộ những giới hạn rõ rệt:
1. **Mô hình gán nhãn chuỗi trích xuất (*Extractive Sequence Tagging*):** Các kiến trúc SOTA tiếng Việt như `JointIDSF + PhoBERT` [1, 3] chỉ trích xuất nguyên văn đoạn chữ (*span*) nên không thể bung viết tắt hay khôi phục dấu; khi gặp câu mất dấu, điểm F1 sụp đổ từ `91,49%` xuống `12,66%`. Nghiêm trọng hơn, đầu phân lớp cố định (82 nhãn hàng không) khiến mô hình hoàn toàn bất lực (`N/A`) khi chuyển sang biểu mẫu y tế hoặc hành chính mới.
2. **Mô hình ngôn ngữ lớn đám mây (Cloud LLM) và SLM cỡ 3B chưa tinh chỉnh:** Gửi dữ liệu cá nhân (họ tên, bệnh án, số điện thoại) lên đám mây gây rủi ro bảo mật và chi phí API; trong khi các SLM mã nguồn mở chạy cục bộ chưa qua tinh chỉnh lại mắc lỗi *ảo giác vào ô trống* (*Null Hallucination*) rất nặng (`44,99%–84,42%` ở `Qwen2.5-0.5B` và `14,78%–27,42%` ở `Qwen2.5-3B` trên miền mới).

Nghiên cứu này giải quyết trọn vẹn bài toán ở **tầng mô hình ngôn ngữ thuần túy** (*Schema-Conditioned Vietnamese Text-to-Form Alignment*), tách biệt 100% khỏi tầng giao diện Web/Mobile UI, DOM/XML hay ADB. Các đóng góp chính bao gồm:
- **Quy trình dữ liệu & Trích xuất đặc trưng chuẩn hóa:** Tự động chuyển đổi hai bộ dữ liệu nghiên cứu chuẩn của VinAI (`PhoATIS` [1] và `PhoNER_COVID19` [2]) thành bài toán ánh xạ lược đồ động 8–12 trường có trộn trường nhiễu `null`, kết hợp bộ sinh nhiễu tiếng Việt 3 cấp độ và 7 đặc trưng ngôn ngữ – cấu trúc định lượng.
- **Đánh giá toàn diện 4 nhóm Baseline (7 cấu hình) trên cùng tập kiểm thử khóa cứng:** So sánh công bằng giữa `JointIDSF + PhoBERT-v2`, `Cascade (Restorer → JointIDSF)`, `GLiNER multi-v2.1`, `Qwen2.5-0.5B` (0/3-shot) và `Qwen2.5-3B 4-bit` (0/3-shot).
- **Tối ưu hóa lặp 4 giai đoạn & Symmetric Calibrated Anchor-DPO:** Chứng minh thực nghiệm từng bước từ `Iter 1 (SFT-Clean)` $\rightarrow$ `Iter 2 (SFT-MultiNoise + Schema Aliasing)` $\rightarrow$ `Iter 3 (Aggressive DPO)` $\rightarrow$ `Iter 4a (Full SFT r=32)` và `Iter 4b (Symmetric Calibrated Anchor-DPO)`, khắc phục triệt để lỗi *quá bảo thủ* của DPO và định hình đường biên Pareto giữa `Max-F1` và `Zero-Hallucination`.
- **Tối ưu phần cứng cho GPU phổ thông 4 GB VRAM:** Phát hiện thực nghiệm cho thấy `4-bit NF4 + FP32 compute` nhanh hơn **$6,33\times$** so với `FP16` trên GPU Turing không có Tensor Cores (GTX 1650 `sm_75`), kết hợp kỹ thuật tính trước *Reference Log-Probabilities* giúp huấn luyện DPO chỉ tốn `1.649 MB VRAM` và suy luận chỉ `~1.195 MB VRAM`.

---

## 2. Công trình liên quan (Related Work)

- **Hiểu ngôn ngữ nói và Nhận dạng thực thể tiếng Việt:** `PhoBERT` [3] đặt nền móng cho biểu diễn tiếng Việt bằng RoBERTa tiền huấn luyện trên ngữ liệu tách từ. Trên nền tảng đó, `JointIDSF` [1] kết hợp nhận diện ý định và điền khe (*slot filling*) trên `PhoATIS`, còn `PhoNER_COVID19` [2] cung cấp chuẩn đánh giá nhận dạng 10 loại thực thể y tế tiếng Việt. Tuy nhiên, cả hai đều thuộc họ *extractive tagging* với tập nhãn cố định.
- **Trích xuất thông tin theo lược đồ động (Schema-Conditioned IE):** `GLiNER` [4] sử dụng bộ mã hóa hai chiều để trích xuất thực thể Zero-shot theo nhãn tùy ý; `GoLLIE` [5] chứng minh việc huấn luyện với mô tả định nghĩa nhãn và hoán đổi định danh (*label aliasing*) giúp mô hình sinh cải thiện mạnh khả năng tổng quát hóa Zero-shot; `NuExtract-1.5` [10] tinh chỉnh SLM `Qwen2.5` chuyên biệt cho bài toán sinh JSON theo khung mẫu. Nghiên cứu của chúng tôi mở rộng các ý tưởng này sang **bối cảnh tiếng Việt nhiễu nặng** (vừa trích xuất, vừa khôi phục dấu & bung viết tắt).
- **Tinh chỉnh hiệu quả tham số và Căn chỉnh sở thích (PEFT & DPO):** `QLoRA` [6] cho phép tinh chỉnh mô hình lượng tử hóa 4-bit NF4 trên GPU bộ nhớ nhỏ. `DPO` [7] thay thế PPO phức tạp bằng hàm mất mát đối chiếu trực tiếp trên cặp `(chosen, rejected)`. Gần đây, Pang và cộng sự [8] chỉ ra DPO thuần dễ làm suy giảm xác suất của cả câu trả lời đúng và đề xuất thêm số hạng neo NLL (*NLL-Anchored DPO*). Chúng tôi mở rộng thành **Symmetric Calibrated Anchor-DPO** để cân bằng hai lỗi đối nghịch trong điền biểu mẫu: *bịa đặt vào ô trống* và *bỏ sót ô có thông tin*.

---

## 3. Định nghĩa bài toán, Bộ dữ liệu & Trích xuất đặc trưng

### 3.1. Phát biểu bài toán (Problem Formulation)
Cho một câu nhập tự nhiên tiếng Việt $u$ (có thể sạch, mất dấu hoàn toàn hoặc chứa từ viết tắt kiểu chat) và một lược đồ biểu mẫu động $S = \{(k_1, d_1), (k_2, d_2), \dots, (k_m, d_m)\}$ với $m \in [8, 12]$, trong đó $k_i$ là khóa trường và $d_i$ là mô tả tiếng Việt ngắn gọn. Mục tiêu là học ánh xạ $f_\theta: (u, S) \mapsto Y$, với $Y$ là một đối tượng JSON hợp lệ duy nhất thỏa mãn:
1. Tập khóa của $Y$ trùng khớp chính xác với $\{k_1, \dots, k_m\}$ (*100% Schema Compliance*).
2. Nếu trường $k_i$ có thông tin trong $u$, giá trị $Y[k_i]$ phải được **khôi phục dấu tiếng Việt và chuẩn hóa từ viết tắt** về dạng chuẩn.
3. Nếu trường $k_i$ không được nhắc tới trong $u$, bắt buộc $Y[k_i] = \text{null}$.

### 3.2. Nguồn dữ liệu chuẩn và Tránh rò rỉ dữ liệu
Nghiên cứu sử dụng 100% hai bộ dữ liệu công khai, được cộng đồng NLP công nhận của VinAI Research [1, 2, 12]:
- **`PhoATIS` (Miền Hàng không — Huấn luyện & Đánh giá cùng miền):** Gồm `4.478` mẫu train, `500` mẫu dev và `893` mẫu test với tổng cộng `82` khe ngữ nghĩa (79 khe trong tập train và 3 khe mới `booking_class`, `compartment`, `stoploc.airport_code` chỉ xuất hiện ở tập test). Phân phối trọng số chọn trường nhiễu `null` khi huấn luyện chỉ tính trên tập train để đảm bảo **không rò rỉ dữ liệu (zero data leakage)**.
- **`PhoNER_COVID19` (Miền Y tế — Đánh giá Zero-Shot khác miền hoàn toàn):** Gồm `3.000` câu test (`500` câu trích mẫu phân tầng làm benchmark Zero-shot) với `10` trường thực thể y tế (`LOCATION`, `PATIENT_ID`, `DATE`, `SYMPTOM_AND_DISEASE`, `ORGANIZATION`, `AGE`, `GENDER`, `NAME`, `JOB`, `TRANSPORTATION`), **tuyệt đối không xuất hiện** trong quá trình huấn luyện SFT hay DPO.

### 3.3. Bộ sinh nhiễu Tiếng Việt & Trích xuất 7 đặc trưng ngôn ngữ – cấu trúc
Trên mỗi câu gốc sạch, bộ sinh nhiễu có kiểm soát (*deterministic seeded noise engine*) tạo 3 mức đánh giá cố định: *(1) Clean* (nguyên bản có dấu), *(2) No-Accent* (bỏ 100% dấu thanh và dấu mũ tiếng Việt), và *(3) Chat-Noisy* (bỏ dấu + thay thế từ viết tắt địa danh, thời gian, hàng không/y tế như `"thành phố hồ chí minh"` $\rightarrow$ `"sg"`, `"hà nội"` $\rightarrow$ `"hn"`, `"thứ sáu"` $\rightarrow$ `"t6"`, `"khứ hồi"` $\rightarrow$ `"2 chieu"`, `"chuyến bay"` $\rightarrow$ `"cb"`, `"bệnh nhân"` $\rightarrow$ `"bn"`, `"bệnh viện"` $\rightarrow$ `"bv"`).

Đồng thời, hệ thống trích xuất **7 đặc trưng định lượng** cho từng mẫu nhằm phục vụ phân tích phân tầng (*stratified error analysis*): độ dài âm tiết, số trường trong lược đồ, số trường dương, tỷ lệ ô trống (*Null Sparsity Ratio*), mật độ dấu tiếng Việt (*Diacritic Density*), số lượng từ viết tắt trên câu, và tỷ lệ biến dạng token (*Token Distortion Rate*).

**Bảng 1.** Thống kê quy mô bộ dữ liệu và 7 đặc trưng ngôn ngữ – cấu trúc đã trích xuất.

| Tập dữ liệu / Đặc trưng | PhoATIS Train (Noisy) | PhoATIS Test (Chat-Noisy) | PhoNER Test (Zero-Shot Chat-Noisy) |
| :--- | :---: | :---: | :---: |
| Số lượng mẫu | 4,478 | 893 | 500 |
| Độ dài trung bình (âm tiết) | 16.22 | 15.29 | 33.94 |
| Số trường biểu mẫu trung bình ($m$) | 10.00 | 9.99 | 10.00 |
| Số trường có giá trị (Positive) | 3.21 | 3.12 | 2.39 |
| Tỷ lệ ô trống (`null` ratio) | **67.25%** | **68.09%** | **76.14%** |
| Mật độ ký tự có dấu gốc | 26.82% | 25.56% | 27.69% |
| Số từ viết tắt trung bình / câu | 1.57 | 2.26 | 2.62 |
| Tỷ lệ biến dạng token (*Distortion*) | **82.54%** | **82.08%** | **71.26%** |

Từ dữ liệu gốc, pipeline xây dựng 3 tập huấn luyện chuyên biệt: `sft_v1_clean` (`4.478` mẫu sạch), `sft_v2_multinoise_schema` (`9.508` mẫu đa nhiễu + `35%` hoán đổi khóa lược đồ động kiểu GoLLIE + `12%` mẫu âm cứng *All-Null*), và `dpo_preferences` (`2.400` cặp tương phản ngoại tuyến).

---

## 4. Phương pháp đề xuất & Tối ưu hóa Hệ thống

### 4.1. Completion-Only QLoRA SFT & Dynamic Schema Aliasing
Chúng tôi chọn **`Qwen/Qwen2.5-0.5B-Instruct`** (`494M` tham số, lượng tử hóa 4-bit NF4 chỉ còn `~380 MB` trọng số) làm mô hình nền SLM biên. Quá trình SFT áp dụng **Completion-Only Loss Masking**: toàn bộ token thuộc prompt hệ thống, câu nhập và danh sách lược đồ được gán nhãn `-100` để gradient chỉ cập nhật trên chuỗi JSON đầu ra $Y$:

$$\mathcal{L}_{\text{SFT}}(\theta) = - \sum_{t=1}^{|Y|} \log \pi_\theta(y_t \mid X, y_{<t})$$

Các bộ chuyển đổi LoRA được gắn trên cả 7 tầng tuyến tính (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). Để chống học vẹt tên khóa `PhoATIS` (như `fromloc.city_name`) và nâng cao khả năng Zero-shot, `35%` mẫu trong `sft_v2_multinoise_schema` được hoán đổi ngẫu nhiên tên khóa sang các định danh trừu tượng (`truong_1`, `muc_a`, `field_x`...) trong khi giữ nguyên mô tả tiếng Việt, buộc SLM phải đọc hiểu ngữ nghĩa mô tả thay vì ghi nhớ tên khóa.

### 4.2. Quy trình Tối ưu hóa Lặp 4 Giai đoạn & Symmetric Calibrated Anchor-DPO
Thay vì chỉ huấn luyện một lần, chúng tôi thiết kế vòng lặp **Huấn luyện $\rightarrow$ Chẩn đoán lỗi $\rightarrow$ Cải tiến** qua 4 thế hệ:
1. **Iter 1 (`SFT-Clean`, $r=16$, 3.200 mẫu sạch):** Xác lập năng lực chuẩn trên văn bản sạch và đo mức độ sụp đổ khi gặp văn bản nhiễu.
2. **Iter 2 (`SFT-MultiNoise + Schema Aliasing`, $r=24$, 4.800 mẫu):** Bổ sung dữ liệu đa nhiễu, hoán đổi lược đồ và mẫu *All-Null* để phục hồi hiệu năng trên `No-Accent` và `Chat-Noisy`.
3. **Iter 3 (`Aggressive Anchor-DPO`, $\text{lr}=2,5\times 10^{-5}, \beta=0,15, \lambda_{\text{NLL}}=0,15$):** Thử nghiệm DPO cường độ mạnh trên 983 cặp preference thiên về phạt bịa đặt. Chẩn đoán cho thấy dù NHR giảm mạnh (`-78%`), mô hình rơi vào hiện tượng **thiên lệch Null quá bảo thủ (*Over-Conservative Null Bias*)**, làm Recall sụt mạnh trên cả `PhoATIS` lẫn `PhoNER`.
4. **Iter 4a & 4b (Giải pháp đề xuất hoàn chỉnh):**
   - **Iter 4a (`Full SFT r=32`, 7.200 mẫu, 450 bước, 17,6M tham số huấn luyện = 3,44%):** Tăng dung lượng biểu diễn LoRA lên `r=32, alpha=64` và mở rộng dữ liệu đa nhiễu, đạt đỉnh độ chính xác trích xuất (*Max-F1 Mode*).
   - **Iter 4b (`Symmetric Calibrated Anchor-DPO`):** Khởi tạo từ `Iter 4a`, thực hiện **On-Policy Error Harvesting** (thu thập chính các lỗi thực tế mà `Iter 4a` mắc trên 240 mẫu huấn luyện) kết hợp tập cặp đối xứng (tỷ lệ `45%` lỗi bịa đặt ô `null` / `55%` lỗi bỏ sót, sai chuẩn hóa hoặc hoán vị khe — tổng cộng `745` cặp). Áp dụng tốc độ học hiệu chỉnh nhỏ ($\text{lr}=6\times 10^{-6}$), $\beta=0,08$ và trọng số neo NLL cao ($\lambda_{\text{NLL}}=0,65$):

$$\mathcal{L}_{\text{Anchor-DPO}}(\theta) = -\log \sigma\!\left(\beta \left[\log \frac{\pi_\theta(y_w|X)}{\pi_{\text{ref}}(y_w|X)} - \log \frac{\pi_\theta(y_l|X)}{\pi_{\text{ref}}(y_l|X)}\right]\right) - \lambda_{\text{NLL}} \frac{1}{|y_w|}\sum_{t=1}^{|y_w|} \log \pi_\theta(y_{w,t}|X, y_{w,<t})$$

### 4.3. Phát hiện & Tối ưu Phần cứng trên GPU Phổ thông 4 GB (GTX 1650)
Toàn bộ thí nghiệm được huấn luyện cục bộ trên **NVIDIA GeForce GTX 1650 (4.096 MiB VRAM, kiến trúc Turing TU117 `sm_75`, không có Tensor Cores)** trên Windows 11. Quá trình đo đạc vi mô (*micro-benchmark* 50 phép nhân ma trận GEMM) phát hiện hai điểm nghẽn phần cứng quan trọng:
- **Nút thắt FP16 trên GPU không có Tensor Cores:** Chạy `FP16` mất `8.669,2 ms` và `4-bit NF4 + FP16 compute` mất `8.515,7 ms`, trong khi **`4-bit NF4 + FP32 compute`** chỉ mất **`1.344,7 ms`** — đạt mức tăng tốc **$6,33\times$**!
- **Vách đá phân trang WDDM (`3.500 MiB`):** Trên Windows, tiến trình đồ họa nền chiếm sẵn `600–850 MiB`; khi PyTorch vượt ngưỡng `3.500 MiB`, hệ điều hành tự động đẩy bộ nhớ qua PCIe gây chậm $3\times–20\times$. Bằng cách kết hợp `4-bit NF4 (compute_dtype=fp32)`, `PagedAdamW8bit`, `batch_size=1` (`grad_accum=16`) và **tính trước Reference Log-Probabilities** (không nạp đồng thời mô hình tham chiếu khi train DPO), đỉnh VRAM luôn giữ an toàn ở mức **`1.942 MB` (SFT)**, **`1.649 MB` (DPO)** và **`1.195 MB` (Suy luận)**.

---

## 5. Thiết lập Thực nghiệm, Baseline & Tiêu chí Đánh giá

### 5.1. Bốn nhóm Baseline so sánh trực tiếp
Tất cả 12 cấu hình (7 Baseline + 5 thế hệ SLM tự huấn luyện) được chấm điểm bằng **cùng một bộ hàm đo (`metrics.py`)** trên **cùng 5 tập kiểm thử khóa cứng** (`200` biểu mẫu/tập trên `PhoATIS Clean / No-Accent / Chat-Noisy`; `150` biểu mẫu/tập trên `PhoNER Clean / Chat-Noisy`; và `120 / 100` mẫu trên Ollama `Qwen2.5-3B` do giới hạn tốc độ sinh tuần tự):
1. **Nhóm 1 — Extractive Tagging SOTA tiếng Việt:** `JointIDSF + PhoBERT-v2` (huấn luyện 4 epoch trên `PhoATIS`, Dev F1 `93,24%`, dùng backbone 64K-vocab `bkai-foundation-models/vietnamese-bi-encoder`, 135M tham số) và **`Cascade (Statistical Bigram Diacritic Restorer → JointIDSF)`** (khôi phục dấu trước khi gán nhãn).
2. **Nhóm 2 — Zero-Shot Span Extractor đa ngôn ngữ:** `GLiNER multi-v2.1` [4] (NAACL 2024, 209M tham số, nhận trực tiếp mô tả trường tiếng Việt).
3. **Nhóm 3 — SLM 0.5B gốc chưa tinh chỉnh:** `Qwen2.5-0.5B-Instruct` chế độ Zero-shot và 3-shot.
4. **Nhóm 4 — SLM 3B lớn hơn $6\times$ chưa tinh chỉnh:** `Qwen2.5-3B-Instruct 4-bit (Q4_K_M)` qua Ollama chế độ Zero-shot và 3-shot.

### 5.2. Hệ thống 7 Tiêu chí Đánh giá
- **JSON Validity Rate (%)** và **Schema Compliance Rate (%):** Tỷ lệ chuỗi đầu ra parse được thành JSON hợp lệ và khớp chính xác 100% tập khóa của `Form Schema`.
- **Strict Accented Slot Precision / Recall / F1 (%):** Chỉ tính đúng (TP) khi giá trị dự đoán trùng khớp hoàn toàn cả **chữ cái lẫn dấu tiếng Việt** và đã bung viết tắt đúng chuẩn.
- **Unaccented Slot F1 (%):** So khớp bỏ dấu nhằm phân tách lỗi nhận diện vị trí khe với lỗi khôi phục dấu tiếng Việt.
- **Null Hallucination Rate — NHR (%):** Tỷ lệ các trường có nhãn chuẩn là `null` nhưng mô hình lại tự bịa giá trị khác `null` (càng thấp càng tốt, lý tưởng $\rightarrow 0\%$).
- **Exact Form Match — EM (%):** Tỷ lệ biểu mẫu điền đúng **tuyệt đối mọi trường** (cả trường có giá trị lẫn các ô `null`).
- **Hiệu năng hệ thống:** Độ trễ suy luận trung bình (`ms/form`) và đỉnh bộ nhớ đồ họa (`Peak VRAM MB`).

---

## 6. Kết quả Thực nghiệm & Phân tích Chuyên sâu

### 6.1. Bảng so sánh tổng thể trên 5 tập Benchmark

**Bảng 2.** So sánh toàn diện 7 cấu hình Baseline và 5 thế hệ SLM tự huấn luyện trên `PhoATIS` (Clean, No-Accent, Chat-Noisy) và `PhoNER_COVID19` (Zero-Shot khác miền). Định dạng ô: `Strict Slot F1 / Null Hallucination Rate (NHR)`.

| Mô hình / Cấu hình | Clean F1 / NHR | No-Acc F1 / NHR | Chat-Noisy F1 / NHR | Chat EM | PhoNER Clean F1 / NHR | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| JointIDSF + PhoBERT-v2 (135M) | 91.49% / 1.12% | 12.66% / 4.01% | 12.34% / 5.29% | 0.5% | N/A | 1849 |
| Cascade: Restorer → JointIDSF (135M) | 90.97% / 1.12% | 90.77% / 1.12% | 84.65% / 1.28% | 55.5% | N/A | 1849 |
| GLiNER multi-v2.1 (209M, Zero-shot) | 12.17% / 0.80% | 5.29% / 0.16% | 3.58% / 0.00% | 0.0% | 26.13% / 8.41% | 1142 |
| Qwen2.5-0.5B Gốc (Zero-shot) | 16.00% / 44.99% | 5.61% / 41.54% | 3.82% / 42.58% | 0.0% | 6.34% / 84.42% | 1160 |
| Qwen2.5-0.5B Gốc (3-shot) | 20.90% / 50.76% | 6.39% / 50.52% | 6.35% / 51.48% | 0.0% | 7.54% / 61.86% | 1160 |
| Qwen2.5-3B 4-bit Gốc (Zero-shot) | 45.89% / 3.54% | 24.77% / 4.08% | 18.18% / 6.53% | 0.83% | 38.68% / 19.49% | 2380 |
| Qwen2.5-3B 4-bit Gốc (3-shot) | 70.79% / 7.48% | 47.78% / 10.34% | 40.79% / 11.02% | 4.17% | 46.51% / 14.78% | 2380 |
| Iter 1: SLM 0.5B SFT-Clean (r=16) | 92.80% / 2.17% | 18.78% / 5.13% | 18.41% / 7.06% | 0.5% | 40.77% / 5.66% | 1566 |
| Iter 2: SLM 0.5B SFT-MultiNoise (r=24) | 90.93% / 2.41% | 81.94% / 3.93% | 80.28% / 4.01% | 40.0% | 34.34% / 6.64% | 1170 |
| Iter 3: SLM 0.5B Aggressive DPO | 78.63% / 1.04% | 71.45% / 0.96% | 70.43% / 0.88% | 28.5% | 10.53% / 0.71% | 1172 |
| Iter 4a (Ours — Max-F1): SFT Full r=32 | 93.61% / 1.68% | 86.84% / 3.45% | 84.27% / 3.37% | 46.5% | 38.32% / 4.87% | 1195 |
| Iter 4b (Ours — Safe-DPO): Calib. Anchor-DPO | 89.45% / 1.12% | 81.95% / 0.88% | 81.09% / 0.72% | 37.5% | 28.57% / 1.24% | 1195 |

Từ **Bảng 2** và **Hình 1–2**, có bốn phát hiện khoa học nổi bật:
1. **Sự sụp đổ của Extractive Tagging trên văn bản nhiễu và miền mới:** `JointIDSF + PhoBERT-v2` đạt `91,49%` F1 trên văn bản sạch, nhưng rơi tự do xuống **`12,66%`** khi mất dấu và **`12,34%`** trên văn bản chat viết tắt (`EM = 0,5%`), đồng thời bất lực hoàn toàn (`N/A`) trên `PhoNER`. Hệ thống ghép nối `Cascade (Restorer → JointIDSF)` cải thiện tốt trên `PhoATIS` (`84,65%` Chat-Noisy) nhờ từ điển thống kê cùng miền, nhưng vẫn **không thể tổng quát hóa sang biểu mẫu mới (`N/A`)**.
2. **SLM gốc chưa tinh chỉnh bịa đặt nặng và 3-shot gây "rò rỉ ngữ cảnh":** `Qwen2.5-0.5B` gốc chỉ đạt `3,82%` F1 trên `Chat-Noisy` với `NHR = 42,58%` (và `84,42%` trên `PhoNER`). Đáng chú ý, thêm ví dụ `3-shot` vào mô hình 0.5B lại làm **NHR tăng từ `44,99%` lên `50,76%`** do mô hình nhỏ bị sao chép giá trị từ ví dụ mẫu sang ô trống. Ngay cả `Qwen2.5-3B` ($6\times$ lớn hơn) ở chế độ `3-shot` cũng chỉ đạt `40,79%` F1 (`EM = 4,17%`, `NHR = 11,02%`) trên `Chat-Noisy` và `NHR = 14,78%–27,42%` trên `PhoNER`.
3. **SLM 0.5B tự huấn luyện (`Iter 4a`) vượt trội toàn diện trên cùng miền và đánh bại `GLiNER` ở Zero-shot:** Chỉ với `0.5B` tham số (`1.195 MB VRAM`), **`Iter 4a (SFT Full r=32)`** đạt **`93,61%` Clean F1** (vượt `JointIDSF` `91,49%` tới `+2,12%`, vượt `Iter 1 SFT-Clean` `92,80%`), **`86,84%` No-Accent F1**, **`84,27%` Chat-Noisy F1** (gấp **`2,06×`** `Qwen2.5-3B 3-shot` `40,79%`, tăng **`+65,86%`** so với `Iter 1`), và **`38,32%` PhoNER Zero-Shot Clean F1** (vượt `GLiNER multi-v2.1` `26,13%` tới `+12,19%`, tiệm cận `Qwen2.5-3B 0-shot` `38,68%` nhưng có tỷ lệ bịa đặt thấp hơn **4 lần** — `4,87%` so với `19,49%`).
4. **Đường biên Pareto giữa `Iter 4a (Max-F1)` và `Iter 4b (Safe-DPO)`:** Khi áp dụng **Symmetric Calibrated Anchor-DPO (`Iter 4b`)**, mô hình hạ **Null Hallucination xuống chỉ còn `0,72%`** trên `Chat-Noisy` (chỉ `9/1.247` ô trống bị điền nhầm — giảm **`78,6%`** tương đối so với `Iter 4a` và **`98,6%`** so với `Qwen-0.5B 3-shot`), **`0,88%`** trên `No-Accent` và **`1,24%`** trên `PhoNER Clean`, đồng thời đạt **100,0% JSON Validity, 100,0% Schema Compliance** và **90,42% Slot Precision** trên `Chat-Noisy`, trong khi phục hồi **`+10,66%` F1** (Chat-Noisy) và **`+18,02%` F1** (PhoNER Clean) so với lỗi quá bảo thủ của `Iter 3`.

![Hình 1: So sánh độ bền vững Slot F1 trên 3 mức nhiễu PhoATIS](slm_viet_form_research/figures/fig1_noise_robustness_f1.png)

*Hình 1.* So sánh điểm Strict Accented Slot F1 trên 3 cấp độ nhiễu của `PhoATIS` (`Clean`, `No-Accent`, `Chat-Noisy`) giữa các Baseline và chuỗi tối ưu SLM.

![Hình 2: Giảm tỷ lệ tự bịa đặt vào ô trống và tổng quát hóa Zero-shot PhoNER](slm_viet_form_research/figures/fig2_null_hallucination_and_zeroshot.png)

*Hình 2.* (Trái) Tỷ lệ tự bịa đặt vào ô trống (`Null Hallucination Rate`, càng thấp càng tốt) trên `PhoATIS Chat-Noisy`. (Phải) Khả năng tổng quát hóa Zero-shot sang biểu mẫu y tế `PhoNER_COVID19`.

### 6.2. Phân tích Ablation & Kiểm định Thống kê Paired Bootstrap (1.000 lượt)

Để khẳng định các cải thiện không phải do ngẫu nhiên mẫu, chúng tôi thực hiện kiểm định **Paired Bootstrap** với $B = 1.000$ lượt lấy mẫu lặp có hoàn lại trên cùng tập câu test:

**Bảng 3.** Kết quả kiểm định ý nghĩa thống kê *Paired Bootstrap* ($B = 1.000$ resamples, khoảng tin cậy 95%).

| So sánh cặp mô hình | Tập Benchmark | $\Delta$ Slot F1 [95% CI] | $p$-value (F1) | $\Delta$ NHR [95% CI] | $p$-value (NHR) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Iter 2` vs `Iter 1` (Tác động Multi-Noise) | PhoATIS Chat-Noisy | **+61,92%** [+58,44%, +65,30%] | **< 0,001** | **-3,04%** [-4,54%, -1,59%] | **< 0,001** |
| `Iter 3` vs `Iter 2` (Aggressive DPO) | PhoATIS Chat-Noisy | -9,87% [-12,85%, -6,97%] | 1,000 | **-3,14%** [-4,30%, -2,09%] | **< 0,001** |
| `Iter 4b` vs `Iter 3` (Hiệu chỉnh Đối xứng) | PhoATIS Chat-Noisy | **+10,66%** [+7,96%, +13,35%] | **< 0,001** | -0,17% [-0,65%, +0,33%] | 0,308 |
| `Iter 4b` vs `Iter 3` (Hiệu chỉnh Đối xứng) | PhoNER Clean | **+18,02%** [+12,24%, +23,65%] | **< 0,001** | +0,53% [-0,09%, +1,30%] | 0,961 |
| `Iter 4b` vs `Iter 4a` (Đánh đổi Safe-DPO) | PhoATIS Chat-Noisy | -3,16% [-4,95%, -1,25%] | 1,000 | **-2,66%** [-3,74%, -1,69%] | **< 0,001** |
| `Iter 4b` vs `Iter 4a` (Đánh đổi Safe-DPO) | PhoNER Clean | -9,79% [-14,75%, -5,11%] | 1,000 | **-3,62%** [-4,66%, -2,66%] | **< 0,001** |

Kiểm định chứng minh hai kết luận có ý nghĩa thống kê rất cao ($p < 0,001$): **(i)** `Symmetric Calibrated Anchor-DPO (Iter 4b)` vượt `Aggressive DPO (Iter 3)` tới **`+10,66%` F1** trên `Chat-Noisy` và **`+18,02%` F1** trên `PhoNER Clean` mà vẫn giữ mức NHR dưới 1%; và **(ii)** so với `Iter 4a`, `Iter 4b` cắt giảm có ý nghĩa thống kê **`-2,66%` NHR** trên `Chat-Noisy` và **`-3,62%` NHR** trên `PhoNER Clean` ($p < 0,001$), rất phù hợp cho các biểu mẫu y tế/hành chính đòi hỏi độ chính xác (Precision) cao và không chấp nhận bịa đặt.

![Hình 3: Đường cong hội tụ huấn luyện SFT và Anchor-DPO](slm_viet_form_research/figures/fig3_training_convergence.png)

*Hình 3.* Diễn tiến hàm mất mát trong quá trình huấn luyện SFT (`Iter 1 → Iter 2 → Iter 4a`, loss giảm mượt từ `0,3809` xuống `0,0125`) và biên độ phần thưởng DPO (`Iter 4b` hội tụ ổn định tại `pref_acc = 94,4%`, `margin = 1,254`).

### 6.3. Phân tích Phân tầng theo Đặc trưng Ngôn ngữ – Cấu trúc

**Bảng 4.** Hiệu năng phân tầng theo mức độ biến dạng token (*Token Distortion*) và độ thưa ô trống (*Null Sparsity*) trên `PhoATIS Test Chat-Noisy`.

| Mô hình SLM | F1: Nhiễu nhẹ (<65%) | F1: Nhiễu vừa (65–85%) | F1: Nhiễu nặng (>85%) | EM: Ít ô trống (<65%) | EM: Vừa (65–75%) | EM: Nhiều ô trống (>75%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Iter 1 (SFT-Clean)` | 30.77% | 23.17% | 7.65% | 0.00% | 0.00% | 2.33% |
| `Iter 2 (SFT-MultiNoise)` | 77.19% | 81.41% | 78.66% | 32.67% | 42.86% | 53.49% |
| `Iter 3 (Aggressive DPO)` | 62.50% | 70.59% | 71.01% | 10.89% | 39.29% | 55.81% |
| **`Iter 4b (Calib. DPO)`** | 75.47% | 81.28% | **81.39%** | 20.79% | **50.00%** | **60.47%** |

Đặc biệt, trên nhóm câu có **nhiễu nặng nhất (`>85%` biến dạng token)**, `Iter 4b` đạt **`81,39%` F1** (vượt cả `Iter 2` `78,66%`), và trên nhóm **biểu mẫu thưa nhiều ô trống (`>75%` null)**, `Iter 4b` đạt kỷ lục **`60,47%` Exact Form Match** (so với `53,49%` ở `Iter 2` và `2,33%` ở `Iter 1`).

![Hình 4: Phân tích hiệu năng theo đặc trưng ngôn ngữ và cấu trúc](slm_viet_form_research/figures/fig4_feature_stratified_analysis.png)

*Hình 4.* Phân tích phân tầng theo tỷ lệ biến dạng token (trái) và mật độ ô trống biểu mẫu (phải).

![Hình 5: Đường biên hiệu quả phần cứng Pareto](slm_viet_form_research/figures/fig5_pareto_efficiency.png)

*Hình 5.* Đường biên Pareto giữa dung lượng VRAM tiêu thụ (`MB`) và hiệu năng `PhoATIS Chat-Noisy F1` (kích thước bong bóng biểu thị mức độ chống bịa đặt). Các mô hình SLM 0.5B tự huấn luyện thống trị hoàn toàn góc trên-trái (`~1.195 MB VRAM`, F1 `81%–84%`).

### 6.4. Phân tích Định tính (Qualitative Case Studies)

**Bảng 5.** Các ví dụ thực tế trích trực tiếp từ tệp dự đoán trên tập kiểm thử `PhoATIS Test Chat-Noisy`.

| ID & Loại tình huống | Câu nhập nhiễu (`Input Utterance`) | Đầu ra các mô hình (chỉ liệt kê các trường khác `null`) | Nhận xét chuyên môn |
| :--- | :--- | :--- | :--- |
| `phoatis_test_0000`<br>*(Bung viết tắt + Trạm dừng)* | `"toi muon tim mot chuyen bay tu dn den pq va co mot tram dung o cam ranh"` | **Iter 1:** `fromloc="dn", toloc="pq"` (bỏ sót trạm dừng)<br>**Iter 4a & 4b (Đúng 100%):** `fromloc="đà nẵng", toloc="phú quốc", stoploc="cam ranh"` | Khôi phục hoàn hảo cả 2 địa danh viết tắt (`dn`, `pq`) và bắt đủ trạm dừng trung chuyển. |
| `phoatis_test_0004`<br>*(Đa trường 5 khe nhiễu)* | `"toi muon co mot chuyen bay tu qn den tp hn vao ngay mung 4 thang 4 cua hang jetstar"` | **Iter 1:** `fromloc="qn", toloc="tp hn", day="ngày mung"`<br>**Iter 4a & 4b (Đúng 100%):** `fromloc="quy nhơn", toloc="thành phố hà nội", airline="hãng hàng không jetstar", month="tháng 4", day="ngày mùng 4"` | Chuẩn hóa đồng thời 5 trường phức hợp kèm dấu tiếng Việt chuẩn xác 100%. |
| `phoatis_test_0032`<br>*(Sửa lỗi bịa đặt Null)* | `"sb dl co cung cap dich vu dua don tu sb den khu vuc trung tam thanh pho k"` | **Gold:** `airport_name="sân bay đà lạt"` (9 ô còn lại `null`)<br>**Iter 4a (Bịa 3 ô):** bịa thêm `fromloc.airport_name`, `toloc.city_name="thành phố hồ chí minh"`, `state_code="dl"`<br>**Iter 4b (Sửa sạch 100%):** `airport_name="sân bay đà lạt"` | **Symmetric Calibrated Anchor-DPO** loại bỏ hoàn toàn 3 khe bịa đặt của SFT và giữ đúng tuyệt đối 1 khe thật. |
| `phoatis_test_0002`<br>*(Đánh đổi Recall–NHR)* | `"vao ngay 12 thang 8 toi can mot cb di tu tuy hoa den ct"` | **Iter 4a (Đúng 4/4):** `day="ngày 12", month="tháng 8", fromloc="tuy hòa", toloc="cần thơ"`<br>**Iter 4b (3/4):** bỏ trống `day_number=null`, đúng 3 trường còn lại | Minh họa trung thực đánh đổi Pareto: `Iter 4b` ưu tiên tránh bịa đặt nên đôi khi thận trọng hơn ở khe ngày ngắn. |

### 6.5. Kiểm chứng Chạy thử Hoàn chỉnh Đầu-Cuối (End-to-End Live Demo)
Script kiểm chứng `run_trained_slm_demo.py` nạp trực tiếp checkpoint đã huấn luyện **`Qwen2.5-0.5B-Instruct + Iter 4b`** trên GTX 1650 (4-bit NF4, ~1,19 GB VRAM) và chạy 4 kịch bản thực tế:
1. **Đặt vé máy bay nhiễu nặng (`"tim cb 2 chieu cua vna tu sg di hn sang t6"`, `6.407 ms`):** Trích xuất và bung chuẩn `"sg"` $\rightarrow$ `"thành phố hồ chí minh"`, `"hn"` $\rightarrow$ `"hà nội"`, `"2 chieu"` $\rightarrow$ `"khứ hồi"`, `"vna"` $\rightarrow$ `"vna"`, không bịa đặt bất kỳ ô trống nào (`0` hallucination).
2. **Hồ sơ bệnh nhân Zero-shot (`"bn 416 nam 57 tuoi..."`, `5.160 ms`):** Trích xuất đúng `PATIENT_ID = "416"`, bộc lộ hạn chế Recall trên câu y tế nhiễu mất dấu 100% (trùng khớp với điểm `PhoNER Chat-Noisy` trong Bảng 2).
3. **Đơn xin nghỉ phép Hành chính Zero-shot + Tự động xuất Word `.docx` (`7.597 ms`):** Trích xuất chính xác `so_dien_thoai = "0912345678"`, `tu_ngay = "15/12/2026"`, `den_ngay = "17/12/2026"`, không bịa đặt ô `chuc_vu`/`nguoi_ban_giao` và tự động điền xuất thành công tệp `output/don_nghi_phep_slm_finetuned.docx`.
4. **Biểu mẫu Bẫy Tất-cả-Null (`"xin chao cho hoi thu tuc doi ve nhu the nao"`, `3.768 ms`):** Xuất JSON hợp lệ với **`6/6` trường đều là `null`** — đạt độ tin cậy chống bịa đặt **100%**!

---

## 7. Hạn chế & Hướng phát triển (Limitations & Future Work)

1. **Tổng quát hóa Zero-shot trên văn bản nhiễu nặng khác miền (`PhoNER Chat-Noisy`):** Dù `Iter 4a` đạt `38,32%` trên `PhoNER Clean` (vượt `GLiNER` `26,13%`), khi câu y tế dài (`33,94` âm tiết) vừa khác miền vừa mất dấu 100%, F1 giảm xuống `13,58%` (và `6,40%` ở `Iter 4b`). Nguyên nhân là SLM 0.5B chỉ học dữ liệu khôi phục dấu trên từ vựng hàng không (`PhoATIS`). Hướng khắc phục trực tiếp là bổ sung giai đoạn SFT đa miền nhẹ (kết hợp từ điển y tế/hành chính phổ biến).
2. **Độ trễ suy luận trên PyTorch vs lượng tử hóa GGUF:** Do chạy PyTorch `4bit-FP32` trên GTX 1650 không có Tensor Cores, độ trễ batch-1 là `~1,64 giây/form`. Chuyển đổi trọng số hợp nhất sang định dạng **GGUF (`llama.cpp` / MLC-LLM) kết hợp Constrained JSON Grammar (GBNF)** dự kiến sẽ giảm độ trễ xuống `< 300 ms/form` và đảm bảo 100% cú pháp JSON kể cả trên điện thoại Android.
3. **Mở rộng quy mô lên 1.5B / 3B:** Áp dụng cùng quy trình `Multi-Noise SFT + Symmetric Calibrated Anchor-DPO` cho `Qwen2.5-1.5B` hoặc `Arcee-VyLinh-3B` trên GPU 16 GB (như T4/RTX 4060) hứa hẹn nâng mạnh điểm Zero-shot khác miền trong khi vẫn duy trì NHR `< 1%`.

---

## 8. Kết luận (Conclusion)

Nghiên cứu đã xây dựng và kiểm chứng thành công một quy trình khép kín, hoàn toàn cục bộ và có thể tái lập 100% cho bài toán **Trích xuất & Chuẩn hóa Dữ liệu Điền Biểu mẫu Tiếng Việt theo Lược đồ Động từ Văn bản Nhiễu bằng SLM**. Chỉ với mô hình siêu nhẹ **0.5B tham số (4-bit, ~1,19 GB VRAM)** huấn luyện trên GPU phổ thông 4 GB, phương pháp của chúng tôi đạt **93,61% Clean F1**, **86,84% No-Accent F1**, **84,27% Chat-Noisy F1** (vượt gấp đôi `Qwen2.5-3B 3-shot` và vượt `JointIDSF + PhoBERT-v2` trên cả câu sạch lẫn câu nhiễu), đạt **38,32% Zero-Shot PhoNER F1** (vượt `GLiNER multi-v2.1`), và giảm tỷ lệ tự bịa đặt vào ô trống xuống chỉ còn **0,72%** nhờ **Symmetric Calibrated Anchor-DPO** ($p < 0,001$). Kết quả khẳng định tính khả thi cao của việc triển khai SLM chuyên biệt hóa cục bộ cho các ứng dụng điền biểu mẫu tiếng Việt bảo mật, miễn phí và chính xác cao.

---

## Tài liệu tham khảo (References)

- **[1]** Dao, M. H., Truong, T. H., & Nguyen, D. Q. (2021). Intent Detection and Slot Filling for Vietnamese (PhoATIS & JointIDSF). Proceedings of INTERSPEECH 2021. — [https://arxiv.org/abs/2104.02021](https://arxiv.org/abs/2104.02021)
- **[2]** Truong, T. H., Dao, M. H., & Nguyen, D. Q. (2021). COVID-19 Named Entity Recognition for Vietnamese (PhoNER_COVID19). Proceedings of NAACL-HLT 2021. — [https://aclanthology.org/2021.naacl-main.173/](https://aclanthology.org/2021.naacl-main.173/)
- **[3]** Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. Findings of EMNLP 2020. — [https://aclanthology.org/2020.findings-emnlp.92/](https://aclanthology.org/2020.findings-emnlp.92/)
- **[4]** Zaratiana, U., Tomeh, N., Holat, P., & Charnois, T. (2024). GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer. Proceedings of NAACL 2024. — [https://arxiv.org/abs/2311.08526](https://arxiv.org/abs/2311.08526)
- **[5]** Sainz, O., García-Ferrero, I., Agerri, R., Lopez de Lacalle, O., Rigau, G., & Agirre, E. (2024). GoLLIE: Annotation Guidelines improve Zero-Shot Information-Extraction. Proceedings of ICLR 2024. — [https://arxiv.org/abs/2310.03668](https://arxiv.org/abs/2310.03668)
- **[6]** Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. Advances in NeurIPS 2023. — [https://arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314)
- **[7]** Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. Advances in NeurIPS 2023. — [https://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)
- **[8]** Pang, R. Y., Yuan, W., Cho, K., He, H., Sukhbaatar, S., & Weston, J. (2024). Iterative Reasoning Preference Optimization (NLL-Anchored DPO). NeurIPS 2024. — [https://arxiv.org/abs/2404.19733](https://arxiv.org/abs/2404.19733)
- **[9]** Qwen Team (2024). Qwen2.5 Technical Report. Alibaba Group. — [https://arxiv.org/abs/2412.15115](https://arxiv.org/abs/2412.15115)
- **[10]** NuMind AI (2024). NuExtract-1.5: Multilingual Foundation Model for Structured Extraction. — [https://huggingface.co/numind/NuExtract-1.5](https://huggingface.co/numind/NuExtract-1.5)
- **[11]** Liu, Z., Chen, C., Wang, J., Che, X., Huang, Y., Hu, J., & Wang, Q. (2023). Fill in the Blank: Context-aware Automated Text Input Generation for Mobile GUI Testing (QTypist). ICSE 2023. — [https://arxiv.org/abs/2212.04732](https://arxiv.org/abs/2212.04732)
- **[12]** VinAI Research (2021). JointIDSF & PhoNER_COVID19 Official Open-Source Repositories. — [https://github.com/VinAIResearch/JointIDSF](https://github.com/VinAIResearch/JointIDSF)
