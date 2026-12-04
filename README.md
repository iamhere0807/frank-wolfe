# Thuật toán Frank–Wolfe cho Bài toán Bất đẳng thức Biến phân

Project nghiên cứu bằng Python 3 cài đặt và thực nghiệm số cho **Thuật toán 1 (Thuật toán Frank–Wolfe một hướng)** theo bài báo khoa học trong thư mục `docs/research_paper.pdf`.

Mã nguồn được tổ chức đơn giản, tách bạch từng thành phần và viết đầy đủ chú thích tiếng Việt để dễ học, dễ đọc và thuận tiện trình bày trước giảng viên.

## Cấu trúc thư mục

```text
frank-wolfe/
├── .venv/                           # Môi trường ảo Python cục bộ (đã cài sẵn thư viện)
├── docs/                            # Tài liệu tham khảo và bài báo nghiên cứu
│   └── research_paper.pdf           # Bài báo gốc (Mục 3.1.1 và Ví dụ 4.1)
├── src/                             # Gói mã nguồn chính
│   ├── __init__.py                  # Đánh dấu src là gói Python
│   ├── algorithms/                  # Cài đặt các thuật toán tối ưu hóa
│   │   ├── __init__.py
│   │   └── one_direction_fw.py      # Thuật toán 1 (Frank–Wolfe một hướng, Mục 3.1.1)
│   ├── problems/                    # Định nghĩa các bài toán kiểm thử VI(G, U)
│   │   ├── __init__.py
│   │   └── example_4_1.py           # Dữ liệu và phép toán của Ví dụ 4.1
│   └── utils/                       # Các hàm tiện ích hỗ trợ thực nghiệm
│       ├── __init__.py
│       └── plotting.py              # Hàm vẽ biểu đồ quỹ đạo 2D và sai số hội tụ
├── experiments/                     # Script chạy thực nghiệm số
│   └── run_example_4_1.py           # Chạy Ví dụ 4.1, in kết quả và lưu biểu đồ
├── tests/                           # Kiểm thử tự động bằng pytest
│   └── test_algorithm_1.py          # Kiểm tra công thức, tính chấp nhận được và hội tụ
├── results/                         # Lưu hình vẽ và kết quả đầu ra
│   ├── example_4_1_trajectory.png   # Hình 1: Quỹ đạo 2D trong tập U = [-1, 1]^2
│   └── example_4_1_error.png        # Hình 2: Sai số ||u_k - u*||_2 theo số bước lặp k
├── requirements.txt                 # Danh sách thư viện Python cần dùng
└── README.md                        # Tài liệu giới thiệu và hướng dẫn sử dụng
```

## Chức năng của từng file chính

- **`src/algorithms/one_direction_fw.py`**: Cài đặt **Thuật toán 1** (`thuat_toan_frank_wolfe_mot_huong`) theo đúng 3 bước trong Mục 3.1.1 của bài báo:
  - **Bước 1**: Giải bài toán con cực tiểu tuyến tính (LMO) tìm $z_k$, tính $p_k = z_k - u_k$, $d_k = \langle G(u_k), u_k - z_k \rangle$; dừng nếu $d_k = 0$.
  - **Bước 2**: Tính cỡ bước $\bar{\theta}_k$, $\theta_k^* = \frac{d_k}{2 L \|p_k\|^2}$, $\hat{\theta}_k = \min(\bar{\theta}_k, \theta_k^*)$ và điểm thăm dò $v_k = u_k + \hat{\theta}_k p_k$; dừng nếu $G(v_k) = 0$.
  - **Bước 3**: Tính $g_k = G(v_k)$, $\delta_k = \frac{\langle g_k, u_k - v_k \rangle}{\|g_k\|^2}$ và cập nhật $u_{k+1} = P_U(u_k - \gamma_k \delta_k g_k)$.
- **`src/problems/example_4_1.py`**: Định nghĩa dữ liệu và các hàm cơ bản cho **Ví dụ 4.1** ($U = [-1, 1]^2$, $G(u) = Mu + q$, $L = \|M\|_2$, LMO, $\bar{\theta}_k$, phép chiếu Euclid $P_U$, kiểm tra $u \in U$).
- **`src/utils/plotting.py`**: Vẽ và lưu 2 biểu đồ tiếng Việt bằng Matplotlib (`ve_quy_dao_2d` và `ve_sai_so_hoi_tu`).
- **`experiments/run_example_4_1.py`**: Chương trình chính chạy thực nghiệm Ví dụ 4.1, in bảng tóm tắt kết quả bằng tiếng Việt ra Terminal và xuất 2 hình vào `results/`.
- **`tests/test_algorithm_1.py`**: Bộ kiểm thử `pytest` xác minh tính đúng đắn của công thức toán học, tính chấp nhận được và sự hội tụ.

## Phân biệt hai tiêu chuẩn dừng

- **Tiêu chuẩn dừng tổng quát của Thuật toán 1** (dùng khi không biết trước nghiệm chính xác $u^*$, tức `u_star=None`): dừng ở Bước 1 khi $d_k = 0$, dừng ở Bước 2 khi $G(v_k) = 0$, hoặc dừng khi đạt số bước lặp tối đa.
- **Tiêu chuẩn dừng tham chiếu của Ví dụ 4.1** (chỉ dùng cho bài toán kiểm thử biết trước $u^* = (0, 0)$): dừng khi $\|u_k - u^*\|_2 \le 10^{-9}$ với tối đa 400 bước lặp.

## Hướng dẫn sử dụng

Thực hiện các lệnh sau tại thư mục gốc `frank-wolfe`:

### 1. Kích hoạt môi trường ảo `.venv`

```bash
source .venv/bin/activate
```

*(Nếu cài đặt trên máy mới chưa có thư viện, chạy thêm `pip install -r requirements.txt`.)*

### 2. Chạy thực nghiệm Ví dụ 4.1

```bash
python experiments/run_example_4_1.py
```

Chương trình sẽ in đầy đủ kết quả ra Terminal và tự động tạo 2 biểu đồ trong thư mục `results/`:
- `results/example_4_1_trajectory.png`
- `results/example_4_1_error.png`

### 3. Chạy kiểm thử tự động

```bash
pytest -v
```
