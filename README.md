# Phân loại 37 giống chó, mèo bằng Transfer Learning

So sánh **ResNet18** và **EfficientNet-B0** khi fine-tune trên Oxford-IIIT Pet, kèm web demo nhận diện giống từ ảnh.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision 0.20.1](https://img.shields.io/badge/Torchvision-0.20.1-EE4C2C)](https://pytorch.org/vision/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Frontend](https://img.shields.io/badge/Frontend-HTML%20%2F%20CSS%20%2F%20JS-F7DF1E?logo=javascript&logoColor=black)](frontend/)

## Trạng thái hiện tại

- Đã huấn luyện và đánh giá đủ **12 cấu hình** (2 mô hình × 3 chiến lược × 2 mức augmentation), mỗi cấu hình 15 epoch.
- Mọi số liệu trong README lấy từ `results/comparison.csv` và `results/per_class/`. README không chứa số liệu giả.
- Web demo gồm backend FastAPI và frontend HTML/CSS/JS thuần, đọc các checkpoint có trong `checkpoints/`.
- Dataset và checkpoint (`*.pth`) không đưa vào Git.

## Bài toán

Đầu vào là ảnh một con chó hoặc mèo. Đầu ra là **top-5 giống** kèm xác suất, trong **37 giống** (25 chó, 12 mèo) của Oxford-IIIT Pet.

Với mỗi kiến trúc, nhóm so sánh ba chiến lược fine-tune từ trọng số ImageNet:

| Chiến lược | Phần được huấn luyện | ResNet18 | EfficientNet-B0 |
|---|---|---:|---:|
| `freeze` | Chỉ lớp phân loại mới (`fc` / `classifier`) | 18.981 | 47.397 |
| `partial` | Khối cuối và lớp phân loại (`layer4` + `fc` / `features[-2:]` + `classifier`) | 8.412.709 | 1.176.789 |
| `full` | Toàn bộ mạng | 11.195.493 | 4.054.945 |

*Hai cột cuối là số tham số được huấn luyện.* Phần còn lại giữ nguyên (`requires_grad = False`).

Hai mức augmentation:

| Mức | Biến đổi ảnh khi huấn luyện |
|---|---|
| `basic` | `RandomResizedCrop(224)`, `RandomHorizontalFlip`, chuẩn hóa ImageNet |
| `strong` | `basic` kèm `TrivialAugmentWide`, `RandomErasing(p=0.25)` và label smoothing 0,1 |

```mermaid
flowchart LR
    A["Ảnh tải lên"] --> B["FastAPI: POST /predict"]
    B --> C["Resize 256, CenterCrop 224, Normalize"]
    C --> D{"Chọn mô hình"}
    D --> E["ResNet18"]
    D --> F["EfficientNet-B0"]
    E --> G["Softmax, top-5 giống"]
    F --> G
    G --> H["Giao diện: thanh xác suất"]
```

## Dữ liệu và giao thức

Bộ dữ liệu [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) được `torchvision.datasets.OxfordIIITPet` tự tải về `data/` ở lần chạy đầu tiên (khoảng 800 MB). Xem điều khoản sử dụng và cách trích dẫn tại trang của nhóm tác giả.

| Tập | Số ảnh | Cách tạo |
|---|---:|---|
| Train | 2.944 | 80% của `trainval`, tách phân tầng theo nhãn, seed 42 |
| Validation | 736 | 20% còn lại của `trainval` |
| Test | 3.669 | Split `test` có sẵn của bộ dữ liệu |

Giao thức đánh giá:

- Train dùng augmentation. Validation, test và suy luận trên web dùng cùng một phép tiền xử lý: `Resize(256)`, `CenterCrop(224)`, chuẩn hóa ImageNet.
- Checkpoint của mỗi cấu hình được chọn theo `val_acc` cao nhất. Tập test chỉ dùng trong `src/evaluate.py` để báo cáo, không dùng để chọn checkpoint hay siêu tham số.
- Cả 12 cấu hình dùng cùng seed 42, `batch_size` 32 và mixed precision (`--amp`).
- Huấn luyện trên **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)**, Windows 11.

## Kết quả

Số liệu trên tập test (3.669 ảnh), một lần chạy cho mỗi cấu hình. Nguồn: `results/comparison.csv`.

| Mô hình | Chiến lược | Augmentation | Test accuracy ↑ | Macro F1 ↑ | Thời gian train (s) | Tham số huấn luyện |
|---|---|---|---:|---:|---:|---:|
| ResNet18 | `freeze` | `basic` | 0.8694 | 0.8659 | 950.4 | 18.981 |
| ResNet18 | `freeze` | `strong` | 0.8615 | 0.8576 | 764.6 | 18.981 |
| ResNet18 | `partial` | `basic` | 0.8793 | 0.8761 | 725.8 | 8.412.709 |
| ResNet18 | `partial` | `strong` | 0.8741 | 0.8704 | 879.7 | 8.412.709 |
| ResNet18 | `full` | `basic` | **0.8893** | **0.8865** | 843.1 | 11.195.493 |
| ResNet18 | `full` | `strong` | 0.8806 | 0.8772 | 800.0 | 11.195.493 |
| EfficientNet-B0 | `freeze` | `basic` | 0.8182 | 0.8121 | 834.6 | 47.397 |
| EfficientNet-B0 | `freeze` | `strong` | 0.8335 | 0.8271 | 827.1 | 47.397 |
| EfficientNet-B0 | `partial` | `basic` | 0.8332 | 0.8277 | 884.8 | 1.176.789 |
| EfficientNet-B0 | `partial` | `strong` | 0.8397 | 0.8344 | 836.1 | 1.176.789 |
| EfficientNet-B0 | `full` | `basic` | 0.8463 | 0.8415 | 976.5 | 4.054.945 |
| EfficientNet-B0 | `full` | `strong` | 0.8362 | 0.8306 | 858.1 | 4.054.945 |

Quan sát từ bảng:

- Cao nhất là ResNet18 `full` + `basic` (0.8893). Thấp nhất là EfficientNet-B0 `freeze` + `basic` (0.8182).
- ResNet18 cao hơn EfficientNet-B0 ở cả 6 cặp cùng chiến lược và augmentation, chênh từ 2,8 đến 5,1 điểm phần trăm.
- Với `basic`, mở thêm tầng làm accuracy tăng dần (`freeze` < `partial` < `full`) ở cả hai mô hình. Với `strong`, quy luật này đúng cho ResNet18 nhưng không đúng cho EfficientNet-B0 (`partial` cao hơn `full`).
- `strong` không luôn tốt hơn `basic`: ResNet18 giảm 0,5 đến 0,9 điểm ở cả ba chiến lược; EfficientNet-B0 tăng 1,5 (`freeze`) và 0,7 (`partial`) nhưng giảm 1,0 (`full`).
- Thời gian huấn luyện mỗi cấu hình khoảng 12 đến 16 phút và ít khác nhau giữa các chiến lược. Tổng cho 12 cấu hình khoảng 2,8 giờ (chưa gồm đánh giá).

Mỗi cấu hình chỉ chạy một lần với một seed, và tập test chỉ có 3.669 ảnh, nên các chênh lệch dưới khoảng 1 điểm phần trăm chưa đủ để kết luận. Các nhận xét chỉ áp dụng cho Oxford-IIIT Pet, công thức huấn luyện và máy nêu trên.

### Đánh giá theo từng lớp

Phân tích dưới đây dùng `results/per_class/resnet18_full_basic_per_class.csv` (mô hình tốt nhất). Mỗi lớp có khoảng 100 ảnh test, nên chênh lệch nhỏ giữa các giống chỉ là nhiễu.

| Giống | Precision | Recall | F1 |
|---|---:|---:|---:|
| American Pit Bull Terrier | 0.7647 | 0.3900 | 0.5166 |
| Staffordshire Bull Terrier | 0.6500 | 0.5843 | 0.6154 |
| Ragdoll | 0.6695 | 0.7900 | 0.7248 |
| American Bulldog | 0.6522 | 0.9000 | 0.7563 |
| Maine Coon | 0.7476 | 0.7700 | 0.7586 |
| Keeshond | 0.9900 | 1.0000 | 0.9950 |
| Leonberger | 0.9900 | 0.9900 | 0.9900 |
| Japanese Chin | 0.9802 | 0.9900 | 0.9851 |

*Năm dòng đầu là năm giống có F1 thấp nhất, ba dòng cuối là ba giống cao nhất.*

- F1 trung bình của mèo (0.840) thấp hơn chó (0.909).
- Các giống yếu tập trung ở nhóm chó bull terrier/bulldog và nhóm mèo lông dài, lông xù.
- Bảng này cho biết mức độ nhầm nhưng không cho biết nhầm sang giống nào. Các cặp nhầm nhiều nhất nằm trong `results/per_class/<run>_top_confused.csv`, ma trận nhầm lẫn nằm trong `results/figures/`.

## Demo

Giao diện web cho phép:

- Tải ảnh JPG, PNG hoặc WEBP (tối đa 5 MB) bằng cách chọn file hoặc kéo thả.
- Chọn mô hình trong các checkpoint có sẵn (`<mô hình>_<chiến lược>_<augmentation>`).
- Xem top-5 giống dự đoán dạng thanh xác suất.
- Xem trang so sánh kết quả của các cấu hình (`comparison.html`).

![Test Accuracy](report/figures/demo/test_accuracy_comparison.png)
![Model Results](report/figures/demo/model_results_comparison.png)

Lưu ý khi dùng demo:

- Mô hình chỉ biết 37 giống. Ảnh ngoài 37 giống (thú khác, người, đồ vật) vẫn bị gán vào một giống nào đó.
- Các mô hình `strong` huấn luyện với label smoothing nên xác suất hiển thị thấp hơn các mô hình `basic` dù có thể vẫn đoán đúng. Không so sánh trực tiếp phần trăm giữa hai nhóm này.
- Ảnh rõ nét, con vật chiếm phần lớn khung hình cho kết quả tốt hơn.

## Cài đặt và chạy

### Môi trường

Phiên bản đã khóa: Python 3.12, PyTorch 2.5.1, Torchvision 0.20.1 (CUDA 12.1 cho máy có GPU NVIDIA). Tóm tắt trên Windows PowerShell:

```powershell
git clone <LINK_REPO_GITHUB>
cd pet-classification-transfer-learning
pymanager exec -V:3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Máy không có GPU NVIDIA, lỗi thường gặp: xem hướng dẫn đầy đủ tại [`HUONG_DAN_CAI_DAT.md`](HUONG_DAN_CAI_DAT.md).

### Checkpoint demo

Tải checkpoint đã huấn luyện sẵn tại `<https://drive.google.com/file/d/1S9zmBSG8DfwLrcyWTR0UfGPc-kCig4LM/view?usp=drive_link>`, giải nén vào thư mục `checkpoints/` theo dạng:

```text
checkpoints/
├── resnet18_freeze_basic.pth
├── resnet18_full_basic.pth
├── efficientnet_b0_full_basic.pth
└── ... (tổng cộng 12 file, mỗi file tên <mô hình>_<chiến lược>_<augmentation>.pth)
```

| Mô hình | Kích thước mỗi file | Nội dung checkpoint |
|---|---:|---|
| ResNet18 | khoảng 44 MB | `state_dict`, `class_names` (37 giống), `model_name`, `strategy`, `aug`, `val_acc`, `epoch` |
| EfficientNet-B0 | khoảng 16 MB | như trên |

Kiểm tra toàn vẹn khi bàn giao file:

```powershell
Get-FileHash checkpoints\resnet18_full_basic.pth -Algorithm SHA256
```

### Chạy demo

Chạy từ thư mục gốc của dự án, trong môi trường `(.venv)`:

```powershell
python -m uvicorn backend.main:app --reload
```

Backend phục vụ luôn thư mục `frontend/`, nên chỉ cần một cửa sổ PowerShell.

- Giao diện: `http://localhost:8000/`
- Thử API: `http://localhost:8000/docs`

## Tái lập thí nghiệm

```powershell
# Huấn luyện thử 1 epoch cho một cấu hình
python src/train.py --model resnet18 --strategy freeze --aug basic --epochs 1 --amp --num_workers 4
python src/evaluate.py --run resnet18_freeze_basic

# Xem danh sách 12 cấu hình (không huấn luyện)
python scripts/run_all.py --dry_run

# Huấn luyện và đánh giá cả 12 cấu hình (khoảng 2,8 giờ trên RTX 3060 Laptop)
python scripts/run_all.py --epochs 15 --num_workers 4

# Gộp kết quả thành results/comparison.csv
python scripts/collect_results.py
```

Các tham số hữu ích của `run_all.py`: `--preset lite` (8 cấu hình), `--models resnet18`, `--force` (chạy lại cấu hình đã có checkpoint). Nếu gặp `CUDA out of memory`, thêm `--batch_size 16` cho **mọi** cấu hình đang so sánh với nhau.

Cấu hình huấn luyện mặc định: SGD momentum 0,9, weight decay 1e-4, learning rate 1e-3 cho lớp phân loại mới và 1e-4 cho các tầng được mở, `StepLR` (7 epoch, gamma 0,1), 15 epoch, `batch_size` 32.

## Kiểm tra nhanh

Dự án không có bộ kiểm thử tự động. Các lệnh sau dùng để kiểm tra từng bước:

```powershell
# Dữ liệu: kết quả đúng là "2944 736 3669 37"
python -c "from src.dataset import get_datasets; tr,va,te,cl=get_datasets(); print(len(tr),len(va),len(te),len(cl))"

# Môi trường: PyTorch 2.5.1+cu121 và True trên máy có GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Danh sách cấu hình
python scripts/run_all.py --dry_run
```

## Giới hạn

- Kết quả chỉ có ý nghĩa với tập test của Oxford-IIIT Pet (3.669 ảnh). Ảnh chụp ngoài đời (độ phân giải thấp, nền và ánh sáng khác) có thể cho kết quả kém hơn.
- Mỗi cấu hình chạy một lần với một seed. Chưa có khoảng tin cậy hay kiểm định thống kê.
- Hai kiến trúc dùng chung một công thức huấn luyện, chưa tinh chỉnh riêng cho EfficientNet-B0. Vì vậy kết quả không cho phép kết luận chung rằng EfficientNet-B0 kém ResNet18.
- Thời gian huấn luyện gồm cả đọc và biến đổi ảnh. Chưa đo riêng tốc độ suy luận một ảnh.
- Mô hình chỉ biết 37 giống, không có cơ chế từ chối ảnh ngoài phạm vi.
- Hệ thống dùng cho học tập và minh họa.

## Tài liệu liên quan

- [`HUONG_DAN_CAI_DAT.md`](HUONG_DAN_CAI_DAT.md): hướng dẫn cài đặt môi trường chi tiết và các lỗi thường gặp.
- [`results/comparison.csv`](results/comparison.csv): bảng tổng hợp 12 cấu hình.
- [`results/per_class/`](results/per_class/): precision, recall, F1 theo từng lớp và các cặp nhầm lẫn.
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/): trang của bộ dữ liệu.
- [PyTorch Transfer Learning Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html): tài liệu tham khảo cho quy trình fine-tune.
