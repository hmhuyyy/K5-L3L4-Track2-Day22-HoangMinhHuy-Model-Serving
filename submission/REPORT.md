# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Hoàng Minh Huy · Máy: 12th Gen Intel Core i7-1255U (10 nhân / 12 luồng: 2 P-core + 8 E-core, CPU-only), 16 GB RAM, Windows 11 · Engine + phiên bản: `llama.cpp 1.1.1-dev` (build 13069, commit `aace1f594`, bản Windows x86_64 CPU `ggml-cpu-alderlake.dll` — AVX2/AVX_VNNI/FMA/OPENMP)  
Model: `Qwen3-0.6B` (`--tier smoke`, chọn vì ổ `C:` ban đầu chỉ còn 3.3 GB trống và máy chỉ có CPU; đề bài chuẩn dùng `Qwen3-8B`) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (`llama.cpp` b13069, chạy kèm `--cache-ram 0`) với **`Qwen3-0.6B-Q8_0`**, **`-np 1`**, và **bố cục prompt A** (khối system + 18 tool cố định đặt ở đầu, giờ và câu hỏi đặt ở cuối; TTFT trung vị **980 ms** thay vì **37,388 ms** ở bố cục B). Bản `Qwen3-0.6B-Q8_0` **QUA** cả Cửa 1 (mean KLD **0.0013**, trùng top-1 **97.6%**) lẫn Cửa 3 (**22/30** câu tiếng Việt, tụt **0.0** điểm % so với BF16) với tốc độ decode **18.1 ± 0.9 t/s** (nhanh gấp 1.72× BF16); còn `Qwen3-0.6B-Q4_K_M` tuy decode nhanh hơn (**24.5 ± 2.2 t/s**) nhưng **TRƯỢT** gate ở Cửa 3 (chỉ đạt **14/30**, tụt 26.7 điểm %) nên không được chọn.

Với SLO đã chốt trước (`TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`), trên CPU i7-1255U không có mức `-np` nào đạt được knee ở dải tải đo `0.12–0.38 req/s` (**knee < 0.12 req/s**, `knee_rate = None`), vì riêng một request có cache khi máy rỗi đã mất TTFT **1.60–1.82 s**. Trong các cấu hình đã đo, **`-np 1`** là lựa chọn tốt nhất vì duy trì **ITL p50 = 66–81 ms** (đạt SLO ITL ≤ 100 ms) và cho **goodput tối đa 0.053 req/s** (cao gấp ~3× `-np 2` và `-np 4`), trong khi tăng slot lên 2 hoặc 4 làm ITL vỡ nặng (170–413 ms) mà không tăng được knee. Để phục vụ lưu lượng thật ≥ 0.12 req/s dưới SLO `p95 TTFT ≤ 2.0 s`, cần chạy trên máy có GPU/Apple Silicon hoặc nới ngưỡng SLO TTFT.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | < 0.12 (`None` — vượt SLO ngay ở 0.12 req/s; goodput max 0.053 req/s) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (GQA/MHA không có sliding window hay trạng thái tuyến tính):

$$\text{bytes/token} = 2\ (\text{K và V}) \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$

Trong đó `f16` dùng `2` byte/phần tử, `q8_0` dùng `34/32` byte/phần tử (32 int8 + 1 scale fp16 cho mỗi block 32), và `q4_0` dùng `18/32` byte/phần tử. Hàm trong `servekit/kv.py` chủ động từ chối (ném `ValueError`) với model MLA (có `kv_lora_rank` như DeepSeek), model hybrid (có layer không phải `full_attention` như Qwen3.5/Qwen4) và sliding-window attention để tránh trả về con số sai.

Kết quả tính từ 5 file `data/configs/*.json` (KV kiểu `f16`):

| Config | Layers | KV heads | Head dim | Bytes/token (f16) | MiB @ `-c 4096` | MiB @ 32k |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114,688 | 448.0 | 3,584.0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114,688 | 448.0 | 3,584.0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147,456 | 576.0 | 4,608.0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147,456 | 576.0 | 4,608.0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163,840 | 640.0 | 5,120.0 |

Đối chiếu với `llama-server -v` chạy `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096`, `-np 1` (bỏ qua lượt thử "fit" 0.00 MiB đầu tiên, lấy dòng cấp phát thật sau):
- **f16** (`-ctk f16 -ctv f16`): tính **448.00 MiB** · server báo **448.0 MiB** · lệch **0.00%**
- **q8_0** (`-ctk q8_0 -ctv q8_0 -fa on`): tính **238.00 MiB** · server báo **238.0 MiB** · lệch **0.00%**
- **q4_0** (`-ctk q4_0 -ctv q4_0 -fa on`): tính **126.00 MiB** · server báo **126.0 MiB** · lệch **0.00%**

Cả ba cấu hình đều khớp tuyệt đối (`0.00% ≤ 2%`), xác nhận Qwen3 sử dụng GQA chuẩn toàn bộ các lớp (`n_swa = 0`) và `llama.cpp` cấp phát đúng theo kích thước block của từng kiểu lượng tử hoá KV.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** B đặt timestamp thay đổi ở đầu system prompt nên phá vỡ prefix cache, khiến TTFT chậm hơn A nhiều lần (~15–30× trên CPU do phải prefill lại ~3,000 token mỗi lượt), và `--cache-reuse 256` kỳ vọng không cứu được B vì token thời gian thay đổi ở đầu prompt chặn phép khớp tiền tố.

**Cấu hình đo:** `Qwen3-0.6B-Q4_K_M.gguf`, `-c 8192 -np 1 --cache-ram 0`, 20 lượt/biến thể (có 1 lượt warm-up không tính), `n_predict = 8`, `temperature = 0`. *(Ghi chú kỹ thuật: trên `llama.cpp b13069`, cờ `--cache-ram` mặc định 8192 MiB tự sao chép ~332 MiB KV mỗi lượt B không trùng prefix vào RAM dẫn tới lỗi `bad allocation` và treo trên máy 16 GB; tắt RAM cache bằng `--cache-ram 0` giữ nguyên hoàn toàn KV cache trong slot và giúp phép đo ổn định).*

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị | So với A |
|---|---:|---:|---:|---:|---:|
| `A·reuse 0` | **980** | 994 | 42 | **2990** | 1.0× |
| `B·reuse 0` | **37388** | 35805 | 3018 | 14 | **38.2×** chậm hơn |
| `B·reuse 256` | **39289** | 39331 | 3018 | 14 | **40.1×** chậm hơn |

- **Kết quả khớp hướng dự đoán, nhưng mức phạt còn lớn hơn dự đoán (38.2× thay vì 15–30×):** Ở bố cục A, `cache_n = 2990` token được tái sử dụng từ KV cache trong slot và CPU chỉ phải prefill **42** token phần câu hỏi + giờ mới (`980 ms`). Ở bố cục B, token thời gian ở đầu prompt đổi mỗi lượt khiến tiền tố chỉ khớp được **14** token đầu (`<|im_start|>system\nThời điểm hiện tại: ...`), buộc server tính lại **3018** token mỗi lượt (`37.4 s`), đồng thời CPU laptop nóng dần khi chạy liên tục làm tốc độ prefill giảm từ ~116 xuống ~80 t/s.
- **`--cache-reuse 256` không cứu được B:** `cache_n` vẫn là **14** và `prompt_n` vẫn là **3018** (`TTFT = 39,289 ms`). Lý do là thuật toán KV-shifting reuse trong `llama-server` chỉ bỏ qua token dư trong cache cũ chứ không bỏ qua token bị thay đổi ở đầu prompt mới.
- **Thí nghiệm tuỳ chọn `--trim-demo`** (prompt mới *bỏ hẳn* ghi chú ca trước ở đầu thay vì thay đổi token giờ):
  - `reuse 0`: `old` = **17587 ms** (`prompt_n=3052, cache_n=0`) → `new` = **15978 ms** (`prompt_n=3000, cache_n=3`, không tái sử dụng được).
  - `reuse 256`: `old` = **17120 ms** (`prompt_n=3052, cache_n=0`) → `new` = **133 ms** (`prompt_n=1, cache_n=3002`, nhanh hơn **129×**). Điều này chứng minh `--cache-reuse` hữu ích cho kịch bản cắt lịch sử hội thoại, không thay thế được việc thiết kế prompt đặt khối cố định ở đầu.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` lúc `2026-12-08T15:29:46`, trước thời điểm đo `2026-12-08T17:03:26`): **mean KLD ≤ 0.10**, **trùng token đầu (same-top) ≥ 85%**, **tụt điểm 30 task tiếng Việt ≤ 5 điểm %** so với bản BF16. Lý do: chấp nhận sai lệch phân phối mức vừa để đổi lấy tốc độ decode trên CPU laptop, nhưng không để chất lượng tác vụ vận hành tiếng Việt tụt quá ~1–2 câu.

**Cấu hình đo:** `llama-bench -p 512 -n 128 -r 5` (5 lần lặp), KLD bằng `llama-perplexity --kl-divergence -c 512 --chunks 8` so với base logits tự tính từ `Qwen3-0.6B-BF16.gguf` trên `data/logix/kld_text.txt`, và 30 task tiếng Việt (`data/logix/vi_tasks.jsonl`, `temperature = 0`, `seed = 0`, `n_predict = 32`).

| Bản quant | GiB | `tg128` (t/s) | `pp512` (t/s) | Mean KLD | PPL ratio | Same-top (%) | VN (/30) | Tụt VN (điểm %) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | **24.5 ± 2.2** | 126.2 ± 2.5 | 0.0592 | 1.0456 | 85.4 | 14/30 (46.7%) | 26.7 | **TRƯỢT** |
| `Qwen3-0.6B-Q8_0` | 0.60 | **18.1 ± 0.9** | 55.4 ± 4.8 | 0.0013 | 1.0008 | 97.6 | 22/30 (73.3%) | 0.0 | **QUA** |
| `Qwen3-0.6B-BF16` | 1.12 | **10.5 ± 0.2** | 89.6 ± 5.0 | 0.0000 | 1.0000 | 100.0 | 22/30 (73.3%) | 0.0 | **QUA** |

- **Pha decode tăng tốc rõ, pha prefill không tăng đơn điệu theo nén:** Tốc độ `tg128` tăng đều khi trọng số nhỏ đi (`10.5 → 18.1 → 24.5 t/s`, tức `Q8_0` nhanh gấp **1.72×** và `Q4_K_M` nhanh gấp **2.33×** BF16) vì decode là bài toán memory-bandwidth bound (mỗi token sinh ra phải đọc toàn bộ trọng số qua RAM). Ngược lại, `pp512` trên CPU phụ thuộc kernel tính toán ma trận (`Q4_K_M` hưởng lợi từ kernel `AVX_VNNI`/`REPACK` đạt 126 t/s, còn `Q8_0` trên CPU tụt xuống 55 t/s thấp hơn cả BF16 90 t/s, cộng hưởng thêm nhiệt độ CPU sau lượt chạy trước).
- **Ý nghĩa của gate nhiều cửa:** `Q4_K_M` vừa khít qua Cửa 1 (`KLD = 0.0592 ≤ 0.10`, `same-top = 85.4% ≥ 85%`), nhưng lại **trượt rất sâu ở Cửa 3** (chỉ đúng 14/30 câu tiếng Việt so với 22/30 của BF16 — ví dụ cộng sai `364 + 368 + 178 = 1010 kg` ở `vi00`, trả mã đơn thay vì biển số ở `vi11`/`vi21`). Nếu chỉ nhìn KLD hoặc tốc độ decode mà bỏ qua bài test nghiệp vụ tiếng Việt, ta đã chọn nhầm bản model chất lượng kém. `Q8_0` giữ nguyên **22/30** câu tiếng Việt như BF16, KLD gần bằng 0 (`0.0013`), nên là bản được chọn để đem đi đo Task 4.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Dự đoán trước khi đo (SLO chốt trước: `TTFT p95 ≤ 2.0 s`, `ITL ≤ 100 ms`):** Trên CPU i7-1255U dùng chung băng thông RAM, `-np 2` có thể cải thiện nhẹ hoặc tương đương `-np 1`, trong khi `-np 4` sẽ bị nghẽn băng thông bộ nhớ và kéo ITL tăng mạnh.

**Cấu hình đo:** Open-loop Poisson (`burstiness = 1.0`, `seed = 22`, dùng chung mẫu khoảng cách đến cho mọi mức tải), `20` request/mức, `n_predict = 32` với `ignore_eos = True`, `prefix = shared` (đã warm-up `2 × -np` request vào mọi slot), `-c = 4096 × -np`, `--cache-ram 0`, `--timeout 60`, chạy trên bản qua gate **`Qwen3-0.6B-Q8_0.gguf`** với `-np ∈ {1, 2, 4}` ở 4 mức tải `0.12, 0.18, 0.26, 0.38 req/s`. Một request chạy một mình sau warm-up có `cache_n = 2986`, TTFT **1.60–1.82 s**, e2e **3.65–4.53 s** (`μ ≈ 0.22–0.27 req/s`).

| `-np` | Rate (req/s) | Thành công | Ổn định | TTFT p50 (s) | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | Achieved (req/s) | Goodput (req/s) | Đạt cả 2 SLO |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.12 | 20/20 | Có | 2.01 | 8.41 | 70 | 93 | 0.117 | **0.053** | 45.0% |
| 1 | 0.18 | 20/20 | Có | 3.74 | 8.05 | 66 | 98 | 0.166 | 0.050 | 30.0% |
| 1 | 0.26 | 20/20 | Có | 12.88 | 17.77 | 77 | 103 | 0.205 | 0.020 | 10.0% |
| 1 | 0.38 | 20/20 | Không | 21.22 | 36.40 | 81 | 102 | 0.213 | 0.021 | 10.0% |
| 2 | 0.12 | 20/20 | Có | 2.52 | 10.90 | 170 | 281 | 0.116 | 0.012 | 10.0% |
| 2 | 0.18 | 20/20 | Có | 3.10 | 10.90 | 185 | 227 | 0.172 | 0.017 | 10.0% |
| 2 | 0.26 | 20/20 | Có | 10.19 | 15.26 | 186 | 256 | 0.215 | 0.000 | 0.0% |
| 2 | 0.38 | 20/20 | Không | 14.14 | 26.58 | 189 | 211 | 0.238 | 0.000 | 0.0% |
| 4 | 0.12 | 20/20 | Có | 2.28 | 5.45 | 165 | 424 | 0.116 | 0.017 | 15.0% |
| 4 | 0.18 | 20/20 | Có | 4.47 | 9.91 | 388 | 499 | 0.166 | 0.000 | 0.0% |
| 4 | 0.26 | 6/20 (14 timeout) | Không | 6.48 | 6.84 | 413 | 825 | 0.043 | 0.000 | 0.0% |
| 4 | 0.38 | 20/20 | Có | 4.34 | 9.79 | 264 | 318 | 0.316 | 0.000 | 0.0% |

- **Đọc knee:** Cả ba đường `-np 1`, `-np 2`, `-np 4` đều có **`knee = None` (`< 0.12 req/s`)** ở SLO `TTFT p95 ≤ 2.0 s`. Nguyên nhân rất rõ: ngay khi máy rỗi hoàn toàn, prefill 42 token mới với KV cache ~3k token của `Q8_0` trên CPU đã mất **1.60–1.82 s** (sát trần 2 s). Do tải Poisson luôn có những cặp request đến gần nhau (ở 0.12 req/s có khoảng cách nhỏ nhất 0.14 s và 0.28 s), chỉ cần 2 request chồng lên nhau là p95 TTFT lập tức vượt 5–10 s.
- **Cái giá đắt của việc thêm slot trên CPU laptop (sai một phần so với dự đoán):** Dự đoán trước rằng `-np 2` có thể ngang hoặc nhỉnh hơn `-np 1`, nhưng số đo thực tế cho thấy **`-np 1` vượt trội rõ rệt**:
  - Ở `-np 1`, **ITL p50 giữ ổn định 66–81 ms** (dưới SLO 100 ms ở mọi mức tải), giúp đạt **goodput cao nhất 0.053 req/s** (45% request thỏa đồng thời cả hai SLO ở 0.12 req/s).
  - Tăng lên `-np 2` làm **ITL p50 tăng 2.5× lên 170–189 ms** (phá vỡ SLO ITL 100 ms ở mọi mức tải), đẩy goodput sụt 3× còn **0.017 req/s** và về **0.000 req/s** từ 0.26 req/s trở lên.
  - Tăng lên `-np 4` làm **ITL p50 vọt tới 165–413 ms** (`ITL p95` lên tới **825 ms**, gấp >8× SLO), goodput giảm về **0.000 req/s** ngay từ 0.18 req/s; tại 0.26 req/s, 4 slot tranh băng thông RAM khiến thời gian hoàn tất mỗi request kéo dài 14–31 s và làm **14/20 request bị `timeout after 60s`**.

![Knee](../results/sweep.svg)

## Giới hạn

- **Cỡ model nhỏ hơn đề bài:** Do máy chỉ chạy CPU và dung lượng ổ `C:` lúc bắt đầu đo chỉ còn 3.3 GB trống, toàn bộ thí nghiệm dùng `Qwen3-0.6B` (`--tier smoke`) thay vì `Qwen3-8B`. Với `Qwen3-8B`, khối lượng tính toán và bộ nhớ lớn hơn nhiều lần nên thứ tự độ nhạy của quant (Cửa 1 & Cửa 3) và tốc độ tuyệt đối sẽ khác đáng kể (thường 8B ít tụt chất lượng ở Q4_K_M hơn 0.6B).
- **Nhiễu nhiệt và tác vụ nền trên laptop Windows:** Laptop Intel i7-1255U có TDP thấp và kiến trúc hybrid (2 P-core + 8 E-core), dễ giảm xung khi chạy dài (prefill ở Task 2 giảm từ ~116 xuống ~77 t/s giữa phiên; `-np 4` rate 0.26 req/s bị nghẽn timeout trong khi rate 0.38 req/s ngay sau lại thoát được với ITL 264 ms). Mọi số chỉ nên so sánh trong phạm vi máy này, không so chéo với máy khác.
- **Khác biệt cờ `--cache-ram 0` của `llama.cpp b13069`:** Bản b13069 bật mặc định RAM prompt cache 8192 MiB gây tràn bộ nhớ khi prompt thay đổi liên tục trên máy 16 GB; chúng tôi tắt bằng `--cache-ram 0` và ghi đủ cờ vào `results/*.json` để đảm bảo tái lập.
- **Cỡ mẫu còn nhỏ:** Sweep dùng `20` request/mức (p95 là giá trị lớn thứ 19 nên dễ răng cưa giữa các mức gần nhau); KLD đo trên `8` chunk × `512` token văn bản synthetic LogiX; bài test tiếng Việt chỉ gồm `30` câu.
- **Chưa đo Cửa 2 (context dài):** Thí nghiệm needle-in-a-haystack ở 16k/32k (tùy chọn trong lab) chưa được thực hiện và bắt buộc phải bổ sung trước khi triển khai production.
