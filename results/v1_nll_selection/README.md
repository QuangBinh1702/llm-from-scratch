# Lần chạy 1: chọn checkpoint SFT theo NLL dev (giao thức ban đầu)

Kaggle notebook `llm-w3-sft-eval`, version 1 (21/11/2026), 2 × T4, 80 phút. Giao thức được định
trước khi chạy: chọn checkpoint SFT có NLL lời giải chuẩn thấp nhất trên 500 bài dev, chọn nhiệt độ
theo Pass@1 theo mẫu trên dev, rồi đánh giá GSM8K test một lần. File trong thư mục này là bản chép
nguyên văn từ log notebook (đã kiểm md5); các số bên dưới chép từ các file `*_test_*.json` của lần
chạy này (vẫn nằm trong output version 1 trên Kaggle).

## Vì sao đổi tiêu chí

Trên dev, NLL đạt thấp nhất rất sớm trong khi độ chính xác greedy vẫn tăng (dev acc đo trên 200 bài
đầu, không có máy tính):

| Mô hình | Epoch NLL thấp nhất (acc lúc đó) | Epoch acc cao nhất (acc) | Spearman(NLL, acc) qua 10 checkpoint |
| --- | --- | --- | --- |
| 14M | 6 (2,0%) | 12 (7,0%) | +0,59 (p = 0,08) |
| 30M | 2 (4,5%) | 20 (11,5%) | +0,79 (p = 0,007) |
| 14M không CoT | 2 (1,5%) | 4 (5,0%) | −0,06 |

NLL tăng cùng chiều với độ chính xác (mô hình ngày càng tự tin quá mức), nên NLL chọn ra checkpoint
học chưa đủ: checkpoint 30M ở epoch 2 sinh lặp tới hết độ dài ở 19,6% số mẫu trên dev (T = 0,3).
Hiện tượng này giống điều Cobbe et al. (2021, mục 4.1) ghi nhận khi tinh chỉnh trên GSM8K: loss test
tăng sau epoch đầu nhưng tỷ lệ giải đúng vẫn tăng. Vì vậy lần chạy 2 chọn theo độ chính xác dev
(trung bình trượt 3 lần đo, 500 bài, có máy tính). Quyết định dựa trên các đường cong dev ở trên;
kết quả test của lần chạy 1 đã được xem trước khi đổi, nên cả hai lần đều được báo cáo.

## Kết quả GSM8K test (1.319 bài, T = 0,3 chọn trên dev, 20 mẫu/bài)

| | 14M + máy tính | 14M không máy tính | 30M + máy tính | 14M không CoT | 14M nền (chưa SFT) |
| --- | --- | --- | --- | --- | --- |
| Greedy | 5,00% (66) | 4,17% (55) | 3,03% (40) | 3,11% (41) | 1,29% (17) |
| Pass@1 theo mẫu | 4,10% | 3,62% | 3,13% | 3,05% | – |
| Pass@5 / Pass@20 | 12,65% / 27,29% | 12,16% / 27,52% | 9,77% / 20,24% | 11,15% / 24,03% | – |
| Majority@20 | 5,84% | 5,53% | 5,61% | 3,34% | – |
| Best-of-20 (log-prob) | 6,07% | 4,40% | 5,00% | 3,26% | – |
| Best-of-20 (kiểm tra) | 5,99% | 5,38% | 5,00% | 3,26% | – |
| Bỏ phiếu sau lọc | 5,76% | 5,69% | 5,69% | 3,34% | – |
| Majority@20 so với greedy (McNemar) | +36/−25, p = 0,20 | +39/−21, p = 0,027 | +49/−15, p < 0,001 | +22/−19, p = 0,76 | – |
| Greedy bị cắt | 6,8% | 7,3% | 29,2% | 0% | 52,8% |
| Bước tính đầu đúng | 27,4% | 26,0% | 28,2% | – | 8,1% |
| Mức may rủi (ghép đáp án) | 0,77% | 0,92% | 0,47% | 1,49% | 1,01% |

Lần chạy 30M không máy tính bị dừng giữa chừng vì lỗi tràn số khi kiểm tra một phép tính có kết
quả 400 chữ số (đã sửa trong commit `fix(eval): avoid float overflow ...`), nên không có số liệu.

Kiểm tra rò rỉ (`../contamination.json`): không câu hỏi GSM8K test nào trùng dãy 13 từ với đề bài
trong 93.595 bài Open-R1 dùng để huấn luyện.
