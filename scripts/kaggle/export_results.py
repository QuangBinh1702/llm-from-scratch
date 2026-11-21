"""Gom các kết quả nhỏ của một lần chạy Kaggle vào một thư mục và in ra log kèm md5.

Máy làm báo cáo không tải được file trực tiếp từ Kaggle, nên các file nhỏ (bảng phân tích,
chỉ số JSON, log.csv đã thưa bớt) được in ra log notebook rồi chép về kho mã; md5 in kèm
để kiểm tra bản chép khớp từng byte. Checkpoint .pt và JSONL đầy đủ vẫn nằm trong output Kaggle.

  python scripts/kaggle/export_results.py --out export \
      --csv runs/m14/sft/log.csv=sft_m14.csv --pretrain-csv <đường dẫn>/pre_14m/log.csv=pretrain_14m.csv \
      --result results/m14_test_calc --temperature results/m14_temperature_dev.json
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import os


def thin_pretrain_csv(path, every=4):
    """Giữ dòng tiêu đề, mọi dòng có val_loss và 1/every số dòng còn lại."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    vi = head.index("val_loss")
    keep = [r for i, r in enumerate(body) if r[vi] or i % every == 0 or i == len(body) - 1]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(keep)
    return buf.getvalue()


def compact_result(path):
    """Bỏ phần ví dụ lỗi (đã có trong file .md) để file JSON gọn."""
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    res["errors"] = {k: v for k, v in res["errors"].items() if k != "examples"}
    return json.dumps(res, ensure_ascii=False, indent=1) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", nargs="*", default=[], help="nguồn=tên_đích, chép nguyên văn")
    ap.add_argument("--pretrain-csv", nargs="*", default=[], help="nguồn=tên_đích, thưa bớt")
    ap.add_argument("--result", nargs="*", default=[], help="tiền tố kết quả của analyze_eval.py")
    ap.add_argument("--json", nargs="*", default=[], help="file JSON nhỏ chép nguyên văn")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = {}
    for spec in args.csv:
        src, dst = spec.split("=")
        if os.path.exists(src):
            files[dst] = open(src, encoding="utf-8").read().replace("\r\n", "\n")
    for spec in args.pretrain_csv:
        src, dst = spec.split("=")
        if os.path.exists(src):
            files[dst] = thin_pretrain_csv(src)
    for prefix in args.result:
        name = os.path.basename(prefix)
        if os.path.exists(prefix + ".json"):
            files[name + ".json"] = compact_result(prefix + ".json")
            files[name + ".md"] = open(prefix + ".md", encoding="utf-8").read() + "\n"
    for pattern in args.json:
        for src in glob.glob(pattern):
            files[os.path.basename(src)] = open(src, encoding="utf-8").read()
    files = {k: v if v.endswith("\n") else v + "\n" for k, v in files.items()}   # để dấu END nằm trên dòng riêng
    for name, text in files.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print("==== DANH SÁCH")
    for name, text in files.items():
        print(f"{name}\t{len(text.encode())}\t{hashlib.md5(text.encode()).hexdigest()}")
    for name, text in files.items():
        print(f"\n==== FILE {name}\n{text}==== END {name}")


if __name__ == "__main__":
    main()
