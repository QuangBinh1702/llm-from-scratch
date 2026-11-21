# LLM từ số 0 – Hướng C (Reasoning & Test-Time Compute)

Đồ án cuối khóa "Xây dựng, tối ưu và căn chỉnh mô hình ngôn ngữ lớn từ số 0" (cá nhân, 4 tuần).
Toàn bộ tokenizer, mô hình Transformer, KV cache, vòng huấn luyện, sinh văn bản và chấm điểm
được tự cài đặt bằng PyTorch thuần. Mô hình được huấn luyện **từ khởi tạo ngẫu nhiên**, không dùng
trọng số hay tokenizer có sẵn nào, rồi được tinh chỉnh để giải toán đố GSM8K theo chuỗi tư duy
`<think>...</think>`, kèm Majority Voting và Best-of-N lúc suy luận.

**Kết quả chính (GSM8K test, 1.319 bài):** mô hình 30 triệu tham số tự huấn luyện đạt **8,19%**
với giải mã tham lam có máy tính, **10,54%** với Majority Voting trên 20 mẫu (McNemar p < 0,001 so với
greedy) và Pass@20 **32,2%**; mô hình nền chưa SFT đạt 1,29%, SFT không chuỗi tư duy 3,11%, mức may rủi
0,7%. Báo cáo: [`report/main.pdf`](report/main.pdf).

## Đối chiếu với yêu cầu đề bài

| Yêu cầu | Ở đâu |
| --- | --- |
| Tự code Transformer decoder-only | `llm/model.py`: RMSNorm, RoPE, SwiGLU, chú ý nhân quả cài tay, tied embedding |
| Tự xây KV Cache + profiling (tokens/s, first/next token latency, VRAM, bật/tắt, L = 128…2048) | `llm/model.py` (`KVCache`), `scripts/profile_kvcache.py`, `results/profiling_t4_batch{1,16}.{json,png}` |
| Tự code tokenizer | `llm/tokenizer.py`: BPE mức byte, chỉ dùng thư viện chuẩn |
| Pretrain từ mô hình tự khởi tạo | `scripts/pretrain.py`; log trong `results/logs/` và `results/tb/` |
| SFT với CoT dạng `<think>...</think>` | `llm/gsm8k.py`, `scripts/sft.py` |
| Majority Voting và Best-of-N | `llm/evaluation.py`, `scripts/analyze_eval.py`, `scripts/demo.py` |
| Phân tích độ dài suy luận và độ chính xác | `scripts/analyze_eval.py` (`length_analysis`), mục 4.5 trong báo cáo |
| Pass@1, Pass@k trên GSM8K test (1.319 bài), trích đáp án bằng regex | `scripts/evaluate.py`, `llm/evaluation.py` (`extract_answer`, `pass_at_k`) |
| Error analysis ≥ 5 trường hợp | `results/error_examples_m30_calc.md`, mục 4.6 trong báo cáo (7 trường hợp) |
| Dữ liệu: GSM8K train + Open-R1 subset | `scripts/prepare_tokenizer.py`, `scripts/prepare_pretrain_data.py`, `scripts/sft.py` |
| Log TensorBoard | `results/tb/` (`tensorboard --logdir results/tb`) |
| Báo cáo 6–8 trang | `report/main.pdf` (mã nguồn LaTeX trong `report/`) |
| Chạy bằng một lệnh | `bash run_all.sh` (thử nhanh: `SMOKE=1 bash run_all.sh`) |
| Demo | `scripts/demo.py` (dòng lệnh hoặc Gradio) |

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| `llm/tokenizer.py` | Tokenizer BPE mức byte (vocab 8.192, mỗi chữ số một token, 5 token đặc biệt) |
| `llm/model.py` | Mô hình kiểu LLaMA và KV cache tăng dung lượng gấp đôi khi đầy |
| `llm/generate.py` | Sinh theo lô có đệm trái (greedy, nhiệt độ, top-k/top-p), ép token cho máy tính |
| `llm/data.py` | Chọn lời giải Open-R1, ghép văn bản GSM8K, tách 500 bài dev cố định |
| `llm/gsm8k.py` | Định dạng prompt/câu trả lời SFT, NLL của lời giải chuẩn |
| `llm/calculator.py` | Máy tính điền kết quả `<<biểu thức=` lúc sinh (bộ phân tích cú pháp tự viết, không dùng `eval`) |
| `llm/evaluation.py` | Trích đáp án, Majority Voting, Pass@k không chệch, kiểm tra phép tính, Wilson, McNemar |
| `llm/train_utils.py` | Đọc dữ liệu memmap, lịch learning rate cosine, AdamW, lưu checkpoint an toàn |
| `scripts/` | Các bước của quy trình (xem `run_all.sh`), demo, vẽ biểu đồ, kiểm tra rò rỉ dữ liệu |
| `scripts/kaggle/` | Script đã dùng trong notebook Kaggle (SFT + đánh giá theo từng GPU, xuất kết quả) |
| `tests/` | 46 kiểm thử đơn vị (`python -m pytest -q tests`) |
| `results/` | Kết quả đo được, biểu đồ, log huấn luyện, log TensorBoard |
| `report/` | Báo cáo LaTeX và bản PDF |

## Cài đặt và chạy

```bash
pip install -r requirements.txt
python -m pytest -q tests                 # 46 kiểm thử, chạy trên CPU trong vài giây
SMOKE=1 bash run_all.sh                   # chạy thử mọi bước với dữ liệu/mô hình rất nhỏ
bash run_all.sh                           # cấu hình đầy đủ (GPU, khoảng 16 giờ trên một T4)
```

`run_all.sh` chạy lần lượt: kiểm thử → huấn luyện tokenizer → mã hóa dữ liệu → pretrain →
profiling KV cache → SFT → chọn nhiệt độ trên dev → đánh giá GSM8K test (có/không máy tính) →
phân tích → hai đối chứng (mô hình nền, SFT không CoT) → kiểm tra rò rỉ dữ liệu. Cần Internet để
tải `openai/gsm8k` và `open-r1/OpenR1-Math-220k` từ Hugging Face (chỉ đọc dữ liệu).

### Demo

Demo dùng mô hình cuối cùng: mô hình 30M sau SFT, chính là checkpoint dùng cho mọi kết quả
GSM8K trong báo cáo. `tokenizer.json` đã có sẵn trong repo. Checkpoint nặng 119,6 MB, vượt giới
hạn 100 MB/file của GitHub nên không đưa vào git:

| File | Lấy ở đâu | Đặt vào | Kích thước | MD5 |
| --- | --- | --- | --- | --- |
| Checkpoint 30M | Kaggle `llm-w3-sft-eval` → Output → `repo/runs/m30/sft/ckpt_best.pt` | `checkpoints/m30_ckpt_best.pt` | 119 602 261 B | `7fe1a4c245139078360dc62ad21f57cb` |
| Tokenizer | có sẵn (cũng là `repo/tokenizer.json` trong output trên) | `tokenizer.json` | 98 954 B | `bb06e76c9a447f1887094489ca55059c` |

```bash
pip install -r requirements.txt
python scripts/demo.py                    # dòng lệnh: nhập câu hỏi tiếng Anh, dòng trống để thoát
python scripts/demo.py --gradio           # web Gradio tại http://127.0.0.1:7860 (thêm --share để có link công khai)
python scripts/demo.py --strategy "Majority Voting" --k 8   # đổi chiến lược ở dòng lệnh
```

Mặc định: nhiệt độ 0,5 (chọn trên dev cho mô hình 30M), K = 8, bật máy tính cho `<<...>>`.
Chạy được trên CPU, không cần GPU. Đã kiểm tra trên CPU 2 nhân: tải mô hình vài giây, mỗi câu
greedy mất 0,7–2,8 giây, Majority Voting với K = 8 mất khoảng 2,5 giây. Với 12 bài GSM8K test có
lời giải greedy được lưu trong `results/error_examples_m30_calc.md`, demo trên CPU (fp32) cho kết
quả trùng từng ký tự ở 11 bài. Bài còn lại tách ra sau 385 ký tự vì sai khác số học nhỏ giữa fp32
(CPU) và fp16 (GPU T4 trên Kaggle).

![Demo Gradio](results/demo_gradio.png)

Xem log huấn luyện: `tensorboard --logdir results/tb`.

### Chạy trên Kaggle (cách đã dùng cho kết quả trong báo cáo)

| Notebook | Việc | Thời gian |
| --- | --- | --- |
| `llm-w2-data-smoke` | Tokenizer, mã hóa 584 triệu token, profiling KV cache batch 1 | ~20 phút |
| `llm-w2-pretrain` | Pretrain song song 14M (GPU 0) và 30M (GPU 1), profiling batch 16 | 6,3 giờ |
| `llm-w3-sft-eval` | `scripts/kaggle/sft_eval.sh` cho mỗi mô hình, kiểm tra rò rỉ, `SMOKE=1 run_all.sh` | 80 + 91 phút (2 lần chạy) |

Mỗi notebook nhận output của notebook trước làm đầu vào. Checkpoint `.pt` nằm trong output
Kaggle (không đưa vào git); các file kết quả nhỏ được `scripts/kaggle/export_results.py` in ra
log kèm md5 rồi chép vào `results/`.

## Kết quả

Toàn bộ số liệu dưới đây đo trên Kaggle (GPU T4) và nằm trong `results/`.

### Tokenizer

| Phép đo | Kết quả |
| --- | --- |
| Open-R1 tập default | 93.595 bài có lời giải đúng, trung vị 11.954 ký tự mỗi bài |
| Tokenizer BPE, vocab 8.192 | Huấn luyện 25 giây trên 72,3 triệu ký tự Open-R1 + GSM8K train lặp 5 lần |
| Mật độ trên dữ liệu không dùng để huấn luyện | Open-R1: 2,45 ký tự/token; GSM8K test: 2,59 ký tự/token |
| Open-R1 vừa trọn block size | 1,3% bài vừa 1.024 token; 10,3% vừa 2.048 token |
| Mã hóa rồi giải mã | Khớp toàn bộ 1.000 bài Open-R1 và 1.319 bài GSM8K test |

### KV cache (mô hình 13,8 triệu tham số, fp16, 64 token mới)

| L | Batch 1: có cache / không cache (token/s) | Batch 16: có cache / không cache (token/s) | Next-token latency batch 16 (ms) |
| --- | --- | --- | --- |
| 128 | 129 / 117 | 2.051 / 1.346 | 7,7 / 11,9 |
| 512 | 132 / 124 | 1.847 / 256 | 8,0 / 62,7 |
| 1024 | 135 / 87 | 1.578 / 85 | 7,8 / 187,5 |
| 2048 | 125 / 27 | 989 / 22 | 7,7 / 713,9 |

Bộ nhớ cache ở L = 2048: 18,6 MiB (batch 1) và 297 MiB (batch 16), khớp công thức
`2 · n_layer · L · d · 2 byte`. Biểu đồ: `results/profiling_t4_batch{1,16}.png`.

### Huấn luyện nền (420 triệu token mỗi mô hình, 2 × T4 song song)

| | 14M | 30M |
| --- | --- | --- |
| Cấu hình | d384, 6 lớp, 6 head, FFN 1.024 | d512, 8 lớp, 8 head, FFN 1.408 |
| Tốc độ / thời gian | 35.500 token/s / 3,6 giờ | 20.000 token/s / 6,0 giờ |
| Loss kiểm định tốt nhất | 1,090 | 0,986 |

Đường cong: `results/pretrain_curves.png`; log TensorBoard: `results/tb/`.

### SFT và GSM8K test (lần chạy 2, chọn checkpoint theo độ chính xác dev)

| Cấu hình | T | Greedy | Pass@1 | Majority@20 | Best-of-20 (log-prob) | Pass@20 |
| --- | --- | --- | --- | --- | --- | --- |
| 30M + máy tính | 0,5 | **8,19%** (108) | 7,80% | **10,54%** | 9,17% | 32,22% |
| 30M | 0,5 | 7,43% | 7,20% | 9,48% | 8,26% | 33,06% |
| 14M + máy tính | 0,3 | 4,25% | 5,32% | 6,14% | 6,90% | 28,13% |
| 14M, checkpoint cuối + máy tính | 0,3 | 5,53% | 5,50% | 7,13% | 7,73% | 26,54% |
| 14M không chuỗi tư duy | 0,3 | 3,11% | 3,05% | 3,34% | 3,26% | 24,03% |
| 14M nền (chưa SFT) | – | 1,29% | – | – | – | – |

- Pass@1 là độ chính xác trung bình một mẫu ở nhiệt độ T (Chen et al., 2021); T chọn trên dev.
- Độ dài suy luận: tỷ lệ mẫu đúng giảm từ 18,1% (ngũ phân vị ngắn nhất) xuống 2,1% (dài nhất); trong
  cùng một bài, mẫu đúng ngắn hơn mẫu sai 7,0 token (KTC 95% [−9,5; −4,8], 414 bài).
- Phân tích lỗi: 88% bài sai có phép tính đúng nhưng lập luận sai; ví dụ nguyên văn trong
  `results/error_examples_m30_calc.md`.
- Không câu hỏi GSM8K test nào trùng dãy 13 từ với đề bài Open-R1 (`results/contamination.json`).
- Lần chạy 1 chọn checkpoint theo NLL dev và cho kết quả thấp hơn (30M: 3,03%); lý do đổi tiêu chí
  và số liệu đầy đủ trong `results/v1_nll_selection/README.md`.

Số liệu chi tiết của mọi cấu hình: `results/gsm8k_test_summary.json`; biểu đồ: `results/m30_test_calc.png`,
`results/sft_curves.png`.


## Quy ước commit

Lịch sử commit theo [Conventional Commits](https://www.conventionalcommits.org/):
`<loại>(<phạm vi>): <mô tả ngắn ở thể mệnh lệnh>`, với các loại `feat` (tính năng), `fix` (sửa lỗi),
`test` (kiểm thử), `docs` (tài liệu, kết quả), `build` (script chạy, đóng gói), `refactor`, `chore`.
Ví dụ: `feat(sft): select checkpoint by dev NLL and add a no-CoT ablation`.
