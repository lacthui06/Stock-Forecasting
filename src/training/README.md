# Phân hệ Huấn luyện & Tối ưu Siêu tham số (Training & Tuning)

Phân hệ `src/training/` chịu trách nhiệm quản lý môi trường phần cứng, ghi lưu điểm kiểm tra an toàn (atomic checkpointing), vòng lặp huấn luyện hội tụ sớm và tối ưu hóa siêu tham số tự động với Optuna.

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [runtime.py](runtime.py) | Tự động lựa chọn phần cứng (`cuda` hoặc `cpu`), công cụ đo thời gian chính xác `Timer`, ghi nhận thông tin phần cứng `get_hardware_info()`. |
| [checkpoint.py](checkpoint.py) | Ghi đĩa nguyên tử (`atomic_write`) kèm mã băm SHA256 chống hỏng file; nạp lại checkpoint tái lập kết quả trùng khớp ($atol=10^{-6}$). |
| [trainer.py](trainer.py) | Vòng lặp huấn luyện `fit()` tích hợp AdamW, `CosineAnnealingLR`, `clip_grad_norm_`, Early Stopping (`patience=10`), phát hiện `NonFiniteLossError`, và hàm `sanity_overfit()`. |
| [tuning.py](tuning.py) | Quản lý nghiên cứu Optuna (`run_study`), hỗ trợ cả Vanilla LSTM, 1D-CNN và BiLSTM, điều phối `TPESampler`, `MedianPruner`, kiểm soát ngân sách `BudgetGuard` (tối đa 10 trial/study), ghi vết bất biến `StudyStore` (`.jsonl`), và khóa vĩnh viễn `lock_selection_manifest()` kèm mã băm SHA256. |

---

## 2. Tiêu chuẩn Kỹ thuật

- **Mục tiêu tối ưu**: Giảm thiểu `MSELoss` trên tập Validation trong miền giá trị chuẩn hóa (MinMax-scaled).
- **Cắt tỉa an toàn (Safe Pruning)**: `MedianPruner` với `n_startup_trials=5` và `n_warmup_steps=10` đảm bảo không cắt nhầm mô hình hội tụ tốt.
- **Bảo toàn ngân sách**: Không sinh trial bù khi trial trước đó bị cắt tỉa (pruned) hoặc thất bại (failed).
- **Khóa lựa chọn bất biến**: `selection_manifest.json` ghi nhận chính xác trial tối ưu của 6 studies cùng mã băm SHA256 của từng file checkpoint. Tập Test chỉ được mở khi `selection_locked=True`.
