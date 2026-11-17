# Phân hệ Tiện ích Cơ sở (Foundation Utilities)

Phân hệ `src/utils/` cung cấp hạ tầng dùng chung cho toàn bộ dự án, bảo đảm tính xác thực số liệu, ghi nhận nguồn gốc thực nghiệm (provenance), và ngăn chặn rò rỉ đường dẫn cá nhân.

---

## 1. Danh mục các Module

| Module | Mô tả vai trò |
| :--- | :--- |
| [config.py](config.py) | Định nghĩa các lớp cấu hình bất biến `AppConfig`, `DataConfig`, `TrainingConfig`, `ModelConfig` và hàm kiểm định hợp lệ `validate_config()`. |
| [errors.py](errors.py) | Hệ thống phân cấp ngoại lệ tùy chỉnh của dự án (`ConfigError`, `DataQualityError`, `LeakageError`, `NonFiniteLossError`, `ShapeError`, `BudgetExceededError`...). |
| [io.py](io.py) | Ghi đĩa nguyên tử (`atomic_write`), nạp/ghi JSON, YAML và hàm lọc đường dẫn sạch `relpath_str()` chống lộ path máy cá nhân. |
| [logging_utils.py](logging_utils.py) | Cấu hình logger tập trung chuẩn hóa định dạng thời gian và cấp độ log (`INFO`, `WARNING`, `ERROR`). |
| [plotting.py](plotting.py) | Định dạng đồ thị học thuật khổ ngang 14 inch, chuẩn font, 300 DPI và hàm lưu an toàn `save_figure()`. |
| [provenance.py](provenance.py) | Quản lý thư mục thực nghiệm `RunContext`, ghi nhận snapshot môi trường `environment_snapshot.json` và vết băm Git commit `provenance.json`. |
| [seed.py](seed.py) | Khóa hạt giống ngẫu nhiên toàn cục `set_global_seed(seed=42)` cho Python, NumPy và PyTorch (CPU & CUDA). |
