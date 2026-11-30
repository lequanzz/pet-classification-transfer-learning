# Hướng dẫn cài đặt môi trường cho nhóm

Dự án: **pet-classification-transfer-learning** (phân loại 37 giống chó, mèo Oxford-IIIT Pet bằng Transfer Learning với ResNet18 và EfficientNet-B0).

Hướng dẫn này đã được nhóm làm thực tế trên Windows 11, PowerShell, RTX 3060 Laptop (6 GB VRAM). 

## 1. Phiên bản đã khóa

| Thành phần | Phiên bản |
|---|---|
| Python | 3.12.x, 64-bit (nhóm dùng 3.12.10) |
| PyTorch | 2.5.1 |
| Torchvision | 0.20.1 |
| CUDA wheel cho GPU | cu121 |
| Driver NVIDIA | Dòng `CUDA Version` trong `nvidia-smi` phải từ 12.1 trở lên |

Các thư viện còn lại (`scikit-learn`, `pandas`, `matplotlib`, `numpy`, `fastapi`, `uvicorn`, `python-multipart`, `Pillow`) chưa ghim số phiên bản. Sau khi cài ổn định, chạy `pip freeze` để ghi lại.

Không tự nâng phiên bản trong khi các cấu hình đang được so sánh. Cả 12 cấu hình phải chạy trên cùng một môi trường. Nếu bắt buộc thay đổi, cả nhóm phải cập nhật cùng lúc và ghi lại.

Ổ cứng cần trống khoảng 10 GB (ước lượng): PyTorch bản GPU vài GB, dữ liệu khoảng 800 MB, checkpoint khoảng 360 MB.

## 2. Cài Python

Python.org hiện cung cấp **Python install manager** cho Windows.

1. Tải và cài Python install manager từ <https://www.python.org/downloads/>.
2. Mở PowerShell mới và chạy:

```powershell
pymanager install 3.12
pymanager exec -V:3.12 --version
```

Kết quả phải bắt đầu bằng `Python 3.12`.

Lệnh `py` trên máy có thể trỏ sang bản Python cũ, nên hãy dùng `pymanager exec -V:3.12 ...` như bên dưới. Không dùng Python 3.15 vì một số thư viện chưa có bản dựng sẵn.

## 3. Clone dự án

```powershell
git clone <https://github.com/lequanzz/pet-classification-transfer-learning.git>
cd pet-classification-transfer-learning
```

Thành viên đã clone trước đó chỉ cần cập nhật nhánh đang làm từ `main`.

## 4. Chọn chế độ cài theo phần cứng

Tạo môi trường ảo (làm một lần, dùng chung cho cả hai chế độ):

```powershell
pymanager exec -V:3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Dòng cuối phải ra `Python 3.12.x` và đầu dòng lệnh có chữ `(.venv)`. Nếu chưa đúng, dừng lại, không cài tiếp.

Cài PyTorch riêng, **trước** `requirements.txt`. File `requirements.txt` không chứa `torch` và `torchvision`, vì cài chung dễ làm bản GPU bị ghi đè bằng bản CPU.

### GPU: máy có NVIDIA (máy huấn luyện chính)

```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Bản GPU nặng khoảng 2,4 GB nên tải lâu. Không ngắt giữa chừng.

### CPU: máy không có NVIDIA GPU

```powershell
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Chế độ này đủ để viết code, chạy thử `--epochs 1` và chạy web demo, nhưng không dùng để huấn luyện 12 cấu hình hay đo tốc độ GPU. Nếu lệnh lỗi, xem lệnh đúng tại <https://pytorch.org/get-started/previous-versions/>. Lệnh cài bản CPU này nhóm chưa kiểm chứng như bản GPU.

### Các thư viện còn lại (cả hai chế độ)

```powershell
python -m pip install -r requirements.txt
```

## 5. Kích hoạt môi trường

Mỗi lần mở PowerShell mới tại thư mục dự án:

```powershell
cd <đường dẫn thư mục dự án>
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script, chạy cho phiên hiện tại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Có thể bỏ qua việc kích hoạt bằng cách luôn gọi `.\.venv\Scripts\python.exe` thay cho `python`. Không commit hoặc gửi thư mục `.venv` cho thành viên khác.

## 6. Kiểm tra môi trường

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Với máy GPU, cần kiểm tra:

- `torch` là `2.5.1+cu121`;
- `torchvision` là `0.20.1+cu121`;
- `torch.cuda.is_available()` là `True`;
- tên GPU đúng với máy.

Với máy CPU, kết quả đúng là `2.5.1+cpu` và `False`.

## 7. Dữ liệu và checkpoint

### Dữ liệu

Không cần tải tay. Lần đầu chạy lệnh nào gọi `get_datasets()`, torchvision tự tải Oxford-IIIT Pet (khoảng 800 MB) vào `data\oxford-iiit-pet`. Cần mạng ổn định. Kiểm tra:

```powershell
python -c "from src.dataset import get_datasets; tr,va,te,cl=get_datasets(); print(len(tr),len(va),len(te),len(cl))"
```

Kết quả đúng là `2944 736 3669 37`. Thư mục `data/` không đưa lên GitHub.

### Checkpoint

Không muốn huấn luyện lại thì tải checkpoint đã huấn luyện sẵn tại `<https://drive.google.com/file/d/1S9zmBSG8DfwLrcyWTR0UfGPc-kCig4LM/view?usp=drive_link>`, giải nén vào thư mục `checkpoints\`. Web demo cần các file `.pth` này.

## 8. Chạy dự án

Chạy mọi lệnh từ thư mục gốc của dự án, trong môi trường `(.venv)`.

### Huấn luyện thử 1 epoch

```powershell
python src/train.py --model resnet18 --strategy freeze --aug basic --epochs 1 --amp --num_workers 4
python src/evaluate.py --run resnet18_freeze_basic
```

### Chạy cả 12 cấu hình

2 mô hình x 3 chiến lược (`freeze`, `partial`, `full`) x 2 augmentation (`basic`, `strong`), 15 epoch.

```powershell
python scripts/run_all.py --dry_run
python scripts/run_all.py --epochs 15 --num_workers 4
python scripts/collect_results.py
```

Lệnh đầu chỉ in danh sách, không huấn luyện. Lệnh cuối gộp kết quả thành `results\comparison.csv`. Nhóm đo thực tế trên RTX 3060 Laptop: mỗi cấu hình khoảng 12 đến 16 phút, tổng khoảng 2,8 giờ. Các tham số hữu ích: `--preset lite` (8 cấu hình), `--models resnet18`, `--force` (chạy lại cấu hình đã có checkpoint).

### Chạy web demo

```powershell
python -m uvicorn backend.main:app --reload
```

- Giao diện: `http://localhost:8000/`
- Thử API: `http://localhost:8000/docs`

## 9. Google Colab và Kaggle (dự phòng)

Chỉ dùng khi máy không có GPU. Phải ghi lại phiên bản Python, PyTorch, Torchvision, CUDA và tên GPU trước khi huấn luyện. Nếu môi trường trên đó khác phiên bản đã khóa, cài lại đúng cặp `torch==2.5.1` và `torchvision==0.20.1`, không để các cấu hình chạy trên hai môi trường khác nhau.

Tải `checkpoints\` và `results\` về máy sau khi chạy xong, vì phiên làm việc có thể bị ngắt và mất dữ liệu.

## 10. Lỗi thường gặp

### `python` ra Python 3.15 hoặc 3.9

- Chưa kích hoạt `.venv`, hoặc `.venv` được tạo bằng Python sai.
- Xóa `.venv`, tạo lại bằng `pymanager exec -V:3.12 -m venv .venv`.

### `pip install` báo lỗi biên dịch `scikit-learn`

- Trong log có chữ `cp315`: đang dùng Python 3.15.
- Dùng đúng Python 3.12 trong `.venv` rồi cài lại.

### `No module named 'numpy'` (hoặc thư viện khác)

- Đang chạy Python ngoài `.venv`.
- Kích hoạt lại, hoặc gọi trực tiếp `.\.venv\Scripts\python.exe`.

### `Activate.ps1 cannot be loaded` (PowerShell chặn script)

- Chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` rồi kích hoạt lại.
- Hoặc dùng CMD với `.venv\Scripts\activate.bat`.

### `Found no NVIDIA driver on your system`

- Driver NVIDIA quá cũ so với bản CUDA của PyTorch.
- Chạy `nvidia-smi` xem dòng `CUDA Version` (phải từ 12.1 trở lên), rồi cập nhật driver tại nvidia.com/Download.

### `torch.cuda.is_available()` trả về `False` trên máy có GPU

- Có thể đã cài nhầm bản CPU.
- Gỡ bằng `pip uninstall -y torch torchvision`, rồi cài lại theo mục 4 (chế độ GPU).
- Kiểm tra đúng `.venv` của dự án đang được kích hoạt.

### `CUDA out of memory`

- Thêm `--batch_size 16`, đóng trình duyệt và các ứng dụng đang dùng GPU.
- Dùng cùng một `batch_size` cho mọi cấu hình đang so sánh với nhau, và ghi lại giá trị đã dùng.

### DataLoader treo hoặc lỗi trên Windows

- Thêm `--num_workers 0`.

### `Cannot find path ...` hoặc `not a git repository`

- Đang đứng sai thư mục. Dùng `cd` vào thư mục dự án.

### Web không có mô hình để chọn

- Thư mục `checkpoints\` đang trống. Tải checkpoint theo mục 7 hoặc tự huấn luyện.

