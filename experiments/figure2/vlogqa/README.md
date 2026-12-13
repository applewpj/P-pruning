# VlogQA — phobert

Checkpoint `vinai/phobert-base-v2`. Full local data `baseline/train.json`, `dev.json`, `test.json`.

- Batch thật **16**, gradient accumulation **1**, FP16, mặc định 4 epoch, seed 2024, LR 5e-5.
- Cửa sổ 256 token, chồng 64 token. Câu hỏi giới hạn 64 subword token để dành chỗ cho context, số câu hỏi bị cắt được ghi trong label audit.
- Mỗi câu hỏi được đọc qua toàn bộ cửa sổ context. Cửa sổ âm gán CLS. Dev/test được giải mã thành span nguyên văn trong transcript gốc.
- Baseline FLOPs 1.0. Dual-CP 0.9 đến 0.2 prune độc lập từ pretrained rồi fine-tune. Không KCM/mask tuning. Calibration chỉ lấy cửa sổ train, cùng seed và cùng kết quả clustering cho các mức trong một job.
- FLOPs tính theo MAC attention+FFN của repo tại chiều dài padding 256, không gồm embeddings/head QA. Ghi target và actual ratio. Dùng lambda=5, có proportional fallback được ghi rõ khi ngân sách không khả thi.
- Chấm dev mỗi epoch, chọn checkpoint có dev F1 cao nhất rồi chấm test. In START, PROGRESS (train loss mỗi 50 bước, dev loss/EM/F1 mỗi epoch), TRAIN_SUMMARY và đúng một DONE cho mỗi mức.
- Lưu summary.json, predictions dev/test, learning_curves.csv/.png, train_history.json, trainer_state.json, model/tokenizer, best_state_dict.pt, dense_config.json và masks.pt cho nhánh prune. Khôi phục checkpoint prune bằng reload_model.load_model(run_dir).

## Kaggle từ thư mục gốc dự án

```powershell
.\baseline\vlogqa-phobert\submit.ps1 -Name vlogqa-phobert-baseline -RelativeFlops 1.0 -Epochs 4
.\baseline\vlogqa-phobert\submit.ps1 -RelativeFlops 0.9,0.8,0.7 -Epochs 4
```

Bỏ -RelativeFlops sẽ chạy nối tiếp đủ 0.9 đến 0.2. -PrepareOnly chỉ đóng gói. Dataset private được dùng chung cho ba model. Không cần HF token. Dùng -Name khác để giữ phiên Kaggle cũ. Batch 16 ở chiều dài 256 cần được kiểm tra bộ nhớ trên GPU đã chọn, không tự giảm batch âm thầm.

## Vast hoặc Linux

```bash
python -m pip install -r baseline/vlogqa-phobert/requirements.txt
python baseline/vlogqa-phobert/run.py --ratios 1.0 --epochs 4 --output /workspace/results/vlogqa-phobert-baseline
python baseline/vlogqa-phobert/run.py --ratios 0.9 0.8 0.7 --epochs 4 --output /workspace/results/vlogqa-phobert-dual-cp
```

Giữ cấu trúc thư mục baseline cùng P-pruning-main/src và ba file JSON. Có thể đặt VLOGQA_DATA_DIR để đổi thư mục dữ liệu. Từng output flops phải mới.

## PhoBERT

Tách từ bằng PyVi 0.1.1. Dùng native slow tokenizer/BPE gốc, không xây lại vocabulary hoặc resize embeddings. Ánh xạ từng ký tự sau tách từ về transcript gốc, xác nhận token ID khớp native tokenizer và từ chối nếu tách từ thay đổi ký tự ngoài khoảng trắng/dấu nối từ. Phần Dual-CP giữ thuật toán clustering, thay adapter module sang roberta.encoder. Đây là bản chuyển triển khai sang PhoBERT, chưa phải kết quả được tác giả P-pruning báo cáo.
