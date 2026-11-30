# Module `training` — Huấn luyện, Checkpointing & Kiểm chứng Siêu tham số

## 1. Thông Tin Mô-đun (Name & Metadata)

- **Tên mô-đun:** `src/training` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Nhánh áp dụng:** `main` (Expanding CV) & `rolling` (Fixed Rolling CV 600 phiên).
- **Tệp tài liệu chính thức:** `src/training/README.md`

---

## 2. Mục Đích (Purpose)

Module quản lý môi trường tính toán, vòng lặp huấn luyện PyTorch, lưu/nạp checkpoint nguyên tử kèm mã băm SHA256, theo dõi đường cong hội tụ (`Learning Curves`) và hỗ trợ tối ưu hóa siêu tham số sạch leakage.

**Trách nhiệm và ranh giới:**
- **Hai luồng vận hành cần phân biệt rõ**:
  1. **Pipeline thực nghiệm chính thức `CTR.VN`** (`scripts/run_pure_h1_experiments.py`, `scripts/run_pure_multistep_experiments.py`, `scripts/generate_learning_curves.py`): Huấn luyện cố định `20 epochs` (`Adam`, `lr=0.005`, `HuberLoss`, `batch_size=32`, `seed=42`) cho `Single-Split` & `TH1 Cold Start`; và kế thừa `state_dict` fine-tune `12 epochs` (`lr=0.002`, `seed=101`) cho `TH2 Warm Start`.
  2. **Tầng thư viện mở rộng** (`src/training/trainer.py`, `src/training/tuning.py`): Cung cấp vòng lặp `fit()` đầy đủ `AdamW`, `CosineAnnealingLR`, `Early Stopping (patience=10)`, `sanity_overfit()`, và `Optuna` (`TPESampler`, `MedianPruner`, `BudgetGuard`) phục vụ nghiên cứu mở rộng và kiểm thử tự động.
- `training` nhận dữ liệu từ `datasets` và kiến trúc từ `models`; không tự ý sửa đổi dữ liệu hay đọc Holdout Test trong lúc chọn siêu tham số.

---

## 3. Khởi Tạo Huấn Luyện & Cơ Chế Hoạt Động

### 3.1. Cơ chế Huấn luyện Chính thức trên `CTR.VN` (`L = 5`)

1. **Hàm mất mát `HuberLoss`**: Kết hợp độ mượt L2 quanh vùng sai số nhỏ và độ bền vững L1 trước các phiên giật biên độ trần/sàn $\pm 7\%$ trên sàn HOSE.
2. **Chiến lược `TH1 Cold Start` vs `TH2 Warm Start`**:
   - **`TH1` (Khởi tạo lạnh)**: Reset lại toàn bộ trọng số ở mỗi Fold (`epochs=20, lr=0.005, seed=42`).
   - **`TH2` (Khởi tạo ấm)**: Fold 1 train `20 epochs (lr=0.004, seed=101)`; từ Fold 2 $\to$ Fold 3 $\to$ Holdout Test nạp lại `state_dict` liền trước và fine-tune `12 epochs (lr=0.002)`.
3. **Giám sát Hội tụ & Kiểm chứng Siêu tham số**:
   - `scripts/generate_learning_curves.py` đo `Train` & `Val HuberLoss` trên `Fold 3` của cả hai nhánh **Expanding CV (`0..900`)** và **Rolling CV (`300..900`)** (cùng `Val 900..1051`) để xác nhận không overfit trong `20 epochs`.
   - Lưới kiểm chứng Validation Audit (`ctr_val_hyperparam_audit.png`) trên `Val (866..1051)` xác nhận cấu hình mặc định `hidden_dim=32, lr=0.005, epochs=20` đạt tối ưu trên chuỗi ngắn `L = 5`.

### 3.2. Đầu Vào, Đầu Ra & Bản Đồ File (`src/training/`)

| Tệp mã nguồn | Ký hiệu / Hàm chính | Việc đảm nhiệm |
| :--- | :--- | :--- |
| [runtime.py](runtime.py) | `select_device`, `Timer`, `get_hardware_info` | Chọn CPU/CUDA, đo wall-clock time và ghi snapshot phần cứng. |
| [checkpoint.py](checkpoint.py) | `save_checkpoint`, `load_checkpoint` | Lưu/nạp trọng số an toàn (`atomic_write`) kèm hash SHA256, kiểm chứng roundtrip $atol = 10^{-6}$. |
| [trainer.py](trainer.py) | `fit`, `FitResult`, `sanity_overfit` | Vòng lặp `AdamW + CosineAnnealingLR + Early Stopping`, phát hiện `NonFiniteLossError`. |
| [tuning.py](tuning.py) | `run_study`, `BudgetGuard`, `StudyStore`, `lock_selection_manifest` | Quản lý nghiên cứu Optuna với `MedianPruner` và khóa lựa chọn trước khi test. |
| [final.py](final.py) | `train_final_model` | Huấn luyện lại mô hình cuối cùng trên cấu hình đã khóa. |

- **Sản phẩm đầu ra thực tế (`outputs/published/models/`)**: Checkpoints `.pt` (PyTorch), `.pkl` (ARIMA), `.json` (Linear Regression) được lập chỉ mục trong `registry.json` cùng metrics đo thật.

---

## 4. Thảo Luận & Quyết Định Kỹ Thuật

- **Vì sao ở bước Holdout Test của `Expanding`/`Rolling CV` không dùng `Early Stopping` trên `Val`?** Vì sau Fold 3, hai nhánh CV đã gộp `Train + Val (0..1051)` để tận dụng dữ liệu mới nhất trước khi dự báo Holdout Test `[1051..1238]`. Nếu dùng Holdout Test để canh Early Stopping sẽ vi phạm **Data Leakage**. Thay vào đó, cố định `20 epochs` đã được kiểm chứng không overfit thông qua Learning Curves trên `Fold 3` của chính hai nhánh `Expanding CV` & `Rolling CV`.
- **Vì sao dùng cấu hình gọn `32` thay vì auto-search lớn (`64/128`)?** Với `866` mẫu train và cửa sổ `L = 5 → 4 bước log_return`, mô hình kích thước lớn dễ học nhiễu; dò trên Validation chứng minh `hidden=32, lr=0.005, 20 epochs` đạt `Val R² = 0.6727 (H=5)` và `0.5583 (H=7)` ngang với `ARIMA(5,1,0)`.
