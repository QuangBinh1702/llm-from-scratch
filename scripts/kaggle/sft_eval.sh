#!/usr/bin/env bash
# Một GPU, một mô hình: SFT -> chọn nhiệt độ trên dev -> đánh giá GSM8K test -> phân tích.
# Đây là script đã dùng trong notebook Kaggle "llm-w3-sft-eval" (2 GPU T4, mỗi GPU chạy một lệnh):
#   CUDA_VISIBLE_DEVICES=0 bash scripts/kaggle/sft_eval.sh m14 <ckpt pretrain 14M> 1 &
#   CUDA_VISIBLE_DEVICES=1 bash scripts/kaggle/sft_eval.sh m30 <ckpt pretrain 30M> 0 &
# Tham số thứ 3 = 1: chạy thêm hai đối chứng (mô hình nền chưa SFT, SFT không có chuỗi tư duy).
# Mọi bước đánh giá đều chạy tiếp được nếu bị ngắt (file JSONL ghi dần từng bài).
set -u
NAME=$1
BASE=$2
EXTRA=${3:-0}
QPB=${QPB:-16}                 # số câu hỏi mỗi lô sinh (x số mẫu = số chuỗi sinh song song)
R=runs/$NAME
mkdir -p "$R" results
log() { echo "[$(date '+%H:%M:%S')] $NAME: $*"; }

log "SFT"
python scripts/sft.py --base "$BASE" --out "$R/sft" > "$R/sft.log" 2>&1
CK=$R/sft/ckpt_best.pt
tail -3 "$R/sft.log"

log "chọn nhiệt độ trên 500 bài dev (10 mẫu/bài, có máy tính)"
FILES=""
for T in 0.3 0.5 0.7 1.0; do
  python scripts/evaluate.py --ckpt "$CK" --split dev --n-samples 10 --temperature $T --calculator \
    --questions-per-batch $QPB --out "$R/dev_t$T.jsonl" > "$R/dev_t$T.log" 2>&1
  FILES="$FILES $R/dev_t$T.jsonl"
done
python scripts/select_temperature.py $FILES --out "results/${NAME}_temperature_dev.json" > "$R/temperature.txt"
cat "$R/temperature.txt"
T_BEST=$(tail -1 "$R/temperature.txt")

for MODE in calc plain; do
  FLAG=""; [ "$MODE" = "calc" ] && FLAG="--calculator"
  log "GSM8K test ($MODE), T = $T_BEST, 20 mẫu/bài"
  python scripts/evaluate.py --ckpt "$CK" --split test --n-samples 20 --temperature "$T_BEST" $FLAG \
    --questions-per-batch $QPB --out "$R/test_$MODE.jsonl" > "$R/test_$MODE.log" 2>&1
  python scripts/analyze_eval.py "$R/test_$MODE.jsonl" --out "results/${NAME}_test_$MODE" > /dev/null
done

log "tham chiếu không qua chọn lọc: checkpoint cuối (epoch 20), test có máy tính"
python scripts/evaluate.py --ckpt "$R/sft/ckpt_last.pt" --split test --n-samples 20 --temperature "$T_BEST" \
  --calculator --questions-per-batch $QPB --out "$R/test_last_calc.jsonl" > "$R/test_last_calc.log" 2>&1
python scripts/analyze_eval.py "$R/test_last_calc.jsonl" --out "results/${NAME}_test_last_calc" > /dev/null

if [ "$EXTRA" = "1" ]; then
  log "đối chứng 1: mô hình nền chưa SFT, greedy"
  python scripts/evaluate.py --ckpt "$BASE" --prompt-format base --split test --n-samples 0 \
    --max-new-tokens 256 --questions-per-batch 64 --out "$R/test_base.jsonl" > "$R/test_base.log" 2>&1
  python scripts/analyze_eval.py "$R/test_base.jsonl" --out "results/${NAME}_test_base" > /dev/null
  log "đối chứng 2: SFT không có chuỗi tư duy"
  python scripts/sft.py --base "$BASE" --out "$R/sft_nocot" --no-cot > "$R/sft_nocot.log" 2>&1
  python scripts/evaluate.py --ckpt "$R/sft_nocot/ckpt_best.pt" --split test --n-samples 20 \
    --temperature "$T_BEST" --questions-per-batch $QPB --out "$R/test_nocot.jsonl" > "$R/test_nocot.log" 2>&1
  python scripts/analyze_eval.py "$R/test_nocot.jsonl" --out "results/${NAME}_test_nocot" > /dev/null
fi
log "xong"
