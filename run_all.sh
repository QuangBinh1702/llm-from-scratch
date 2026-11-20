#!/usr/bin/env bash
# Chạy toàn bộ đồ án bằng một lệnh: tokenizer -> dữ liệu -> pretrain -> profiling KV cache
# -> SFT -> chọn nhiệt độ trên dev -> đánh giá GSM8K test -> phân tích -> đối chứng -> kiểm tra rò rỉ.
# Demo chạy riêng: python scripts/demo.py --ckpt runs/sft/ckpt_best.pt --gradio
#
#   bash run_all.sh            # cấu hình đầy đủ (cần GPU, khoảng 16 giờ trên một T4)
#   SMOKE=1 bash run_all.sh    # chạy thử nhanh mọi bước với dữ liệu và mô hình rất nhỏ (~15 phút)
#
# Biến môi trường tùy chọn:
#   OUT=runs        thư mục chứa checkpoint, log và kết quả
#   SKIP_DATA=1     bỏ qua tạo tokenizer và dữ liệu nếu đã có (tokenizer.json, data/pretrain)
#   PRETRAIN_CKPT=  dùng checkpoint pretrain có sẵn, bỏ qua bước pretrain
# Cần Internet để tải openai/gsm8k và open-r1/OpenR1-Math-220k từ Hugging Face.
set -euo pipefail
cd "$(dirname "$0")"

SMOKE=${SMOKE:-0}
OUT=${OUT:-runs}
mkdir -p "$OUT" results data

if [ "$SMOKE" = "1" ]; then
  echo "== Chế độ SMOKE: kết quả chỉ để kiểm tra pipeline chạy được, không có ý nghĩa đo lường =="
  TOK_ARGS="--openr1-every 400"
  DATA_ARGS="--max-openr1-docs 2000"
  MODEL_ARGS="--d-model 128 --n-layers 2 --n-heads 4 --ffn-hidden 384 --block-size 512"
  PRE_ARGS="--max-tokens 2e6 --batch-size 8 --grad-accum 1 --warmup-steps 50 --eval-interval 100 --eval-iters 5"
  SFT_ARGS="--epochs 1 --dev-size 32 --eval-every-epochs 1"
  EVAL_ARGS="--limit 16 --n-samples 4"
  LIMIT_ARG="--limit 16"
  TEMPS="0.5 1.0"; DEV_SAMPLES=2; DEV_LIMIT="--limit 16"
  PROFILE_ARGS="--lengths 128 512 --new-tokens 16 --repeats 1"
else
  TOK_ARGS=""
  DATA_ARGS=""
  MODEL_ARGS=""                      # mặc định 13,8 triệu tham số: d384, 6 lớp, 6 head
  PRE_ARGS="--max-tokens 420e6 --time-limit-hours 7.5"
  SFT_ARGS="--epochs 20"
  EVAL_ARGS="--n-samples 20"
  LIMIT_ARG=""
  TEMPS="0.3 0.5 0.7 1.0"; DEV_SAMPLES=10; DEV_LIMIT=""
  PROFILE_ARGS=""
fi

step() { echo; echo "==== $(date '+%H:%M:%S') $*"; }

step "0. Kiểm thử đơn vị"
python -m pytest -q tests

if [ "${SKIP_DATA:-0}" != "1" ]; then
  step "1. Huấn luyện tokenizer BPE (vocab 8192)"
  python scripts/prepare_tokenizer.py --out tokenizer.json $TOK_ARGS
  step "2. Mã hóa dữ liệu pretrain (Open-R1 + GSM8K train, trừ 500 bài dev)"
  python scripts/prepare_pretrain_data.py --tokenizer tokenizer.json --out data/pretrain $DATA_ARGS
fi

if [ -z "${PRETRAIN_CKPT:-}" ]; then
  step "3. Pretrain từ khởi tạo ngẫu nhiên"
  python scripts/pretrain.py --data data/pretrain --out "$OUT/pretrain" $MODEL_ARGS $PRE_ARGS
  PRETRAIN_CKPT="$OUT/pretrain/ckpt_best.pt"
fi

step "4. Profiling KV cache (bật/tắt, L = 128..2048)"
python scripts/profile_kvcache.py --ckpt "$PRETRAIN_CKPT" --out "results/profiling" $PROFILE_ARGS

step "5. SFT với chuỗi tư duy <think>...</think>, chọn checkpoint theo NLL trên 500 bài dev"
python scripts/sft.py --base "$PRETRAIN_CKPT" --out "$OUT/sft" $SFT_ARGS
SFT_CKPT="$OUT/sft/ckpt_best.pt"

step "6. Chọn nhiệt độ lấy mẫu trên dev (Pass@1 theo mẫu, có máy tính)"
DEV_FILES=""
for T in $TEMPS; do
  python scripts/evaluate.py --ckpt "$SFT_CKPT" --split dev --n-samples $DEV_SAMPLES --temperature $T \
    --calculator $DEV_LIMIT --out "$OUT/dev_t$T.jsonl"
  DEV_FILES="$DEV_FILES $OUT/dev_t$T.jsonl"
done
T_BEST=$(python scripts/select_temperature.py $DEV_FILES --out results/temperature_dev.json | tail -1)
echo "Nhiệt độ được chọn: $T_BEST"

for MODE in calc plain; do
  FLAG=""; [ "$MODE" = "calc" ] && FLAG="--calculator"
  step "7. Đánh giá GSM8K test ($MODE): greedy + lấy mẫu cho Pass@k, Majority Voting, Best-of-N"
  python scripts/evaluate.py --ckpt "$SFT_CKPT" --split test $EVAL_ARGS --temperature "$T_BEST" $FLAG \
    --out "$OUT/eval_test_$MODE.jsonl"
  step "8. Phân tích kết quả ($MODE)"
  python scripts/analyze_eval.py "$OUT/eval_test_$MODE.jsonl" --out "results/gsm8k_test_$MODE"
done

step "9. Đối chứng: mô hình nền chưa SFT (greedy) và SFT không có chuỗi tư duy"
python scripts/evaluate.py --ckpt "$PRETRAIN_CKPT" --prompt-format base --split test --n-samples 0 \
  --max-new-tokens 256 $LIMIT_ARG --out "$OUT/eval_test_base.jsonl"
python scripts/analyze_eval.py "$OUT/eval_test_base.jsonl" --out results/gsm8k_test_base
python scripts/sft.py --base "$PRETRAIN_CKPT" --out "$OUT/sft_nocot" --no-cot $SFT_ARGS
python scripts/evaluate.py --ckpt "$OUT/sft_nocot/ckpt_best.pt" --split test $EVAL_ARGS --temperature "$T_BEST" \
  --out "$OUT/eval_test_nocot.jsonl"
python scripts/analyze_eval.py "$OUT/eval_test_nocot.jsonl" --out results/gsm8k_test_nocot

step "10. Kiểm tra rò rỉ: câu hỏi GSM8K test trong đề bài Open-R1 (trùng dãy 13 từ)"
python scripts/check_contamination.py --out results/contamination.json

step "Xong. Kết quả trong results/, checkpoint và log TensorBoard trong $OUT/"
echo "Xem log huấn luyện: tensorboard --logdir $OUT"
echo "Chạy demo:          python scripts/demo.py --ckpt $OUT/sft/ckpt_best.pt --gradio"
