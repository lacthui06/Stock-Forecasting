# Module `utils` — Cấu hình, An toàn I/O, Seed & Truy vết (`CTR.VN`)

## 1. Thông Tin Mô-đun (Name & Metadata)

- **Tên mô-đun:** `src/utils` — StockVision (`CTR.VN`, `L = 5`, `H ∈ {1, 5, 7}`, VND).
- **Tầng kiến trúc:** `L0 Foundation` (nền tảng dùng chung, không phụ thuộc các tầng trên).
- **Tệp tài liệu chính thức:** `src/utils/README.md`

---

## 2. Mục Đích (Purpose)

Module cung cấp hạ tầng cốt lõi dùng chung cho toàn dự án: nạp & kiểm định cấu hình YAML, khóa seed ngẫu nhiên tái lập, ghi đĩa nguyên tử (`atomic_write`), lọc đường dẫn tương đối an toàn chống lộ thông tin cá nhân, định nghĩa phân cấp ngoại lệ tường minh và quản lý nhật ký thực nghiệm (`provenance`).

**Trách nhiệm và ranh giới:**
- `utils` không chứa logic nghiệp vụ tài chính hay mô hình; mọi module `datasets`, `models`, `training`, `predict`, `evaluation` đều có thể import từ `utils`.

---

## 3. Đầu Vào, Đầu Ra & Bản Đồ Source Files

### 3.1. Nhóm Công Cụ Nền Tảng (`L0 Toolset`)

| Nhóm công cụ | Đầu vào | Sản phẩm đầu ra | Mục đích |
| :--- | :--- | :--- | :--- |
| **Config (`config.py`)** | `config/default_config.yaml` | `AppConfig` (validated) | Khóa `ticker=CTR.VN`, `lookback=5`, `epochs=20`, `lr=0.005`, `hidden_dim=32`, `dropout=0.1` |
| **Errors (`errors.py`)** | Điều kiện vi phạm schema/shape/leakage | Ngoại lệ chuyên biệt | Dừng sớm với thông báo nguyên nhân rõ ràng |
| **Atomic I/O (`io.py`)** | Dữ liệu JSON / YAML / Path | File ghi nguyên tử + `relpath_str` | Tránh hỏng file khi ghi ngắt quãng và ẩn path cục bộ |
| **Seed & Provenance** | `seed=42`, Git revision | `environment_snapshot.json`, `provenance.json` | Bảo đảm tái lập thí nghiệm và truy vết mã nguồn |

### 3.2. Tệp Mã Nguồn (`src/utils/`)

| Tệp mã nguồn | Ký hiệu / Hàm chính | Việc đảm nhiệm |
| :--- | :--- | :--- |
| [config.py](config.py) | `AppConfig`, `DataConfig`, `TrainingConfig`, `ModelConfig`, `load_config`, `validate_config` | Parse YAML cấu hình và kiểm tra ràng buộc split = 1.0, dương/hợp lệ. |
| [errors.py](errors.py) | `StockVisionError`, `ConfigError`, `DataQualityError`, `LeakageError`, `ShapeError`, `NonFiniteLossError`, `InsufficientSamplesError` | Phân cấp exception chuẩn toàn dự án. |
| [io.py](io.py) | `atomic_write`, `ensure_dir`, `sha256_text`, `relpath_str` | Ghi file an toàn, tạo hash SHA256 và chuẩn hóa đường dẫn tương đối. |
| [logging_utils.py](logging_utils.py) | `get_logger` | Logger thống nhất định dạng thời gian và cấp độ thông báo. |
| [plotting.py](plotting.py) | `save_figure`, định dạng matplotlib chuẩn | Lưu biểu đồ sạch độ phân giải cao. |
| [provenance.py](provenance.py) | `RunContext`, ghi metadata run | Quản lý ngữ cảnh chạy và snapshot môi trường thực nghiệm. |
| [seed.py](seed.py) | `set_global_seed` | Khóa seed cố định cho Python, NumPy và PyTorch. |

---

## 4. Thảo Luận & Quyết Định Kỹ Thuật

- **Kiểm tra cấu hình chặt bằng PyTest (`tests/test_config.py`)**: Mọi thay đổi ở `config/default_config.yaml` (như `CTR.VN`, `lookback=5`, `epochs=20`, `hidden_dim=32`) đều được kiểm chứng tự động qua `load_config` & `validate_config`.
- **Đường dẫn tương đối sạch (`relpath_str`)**: Ngăn chặn ghi đè đường dẫn tuyệt đối của máy cá nhân (`C:\Users\...`) vào metadata và các file JSON/CSV xuất bản khi push lên GitHub.
