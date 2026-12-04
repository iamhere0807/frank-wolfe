# Hai Thuật toán Frank–Wolfe giải Bài toán Bất đẳng thức Biến phân

Project nghiên cứu bằng Python 3 cài đặt, kiểm thử và thực nghiệm số đầy đủ **5 ví dụ (Ví dụ 4.1 – Ví dụ 4.5)** cho hai thuật toán Frank–Wolfe trong bài báo khoa học lưu tại `docs/research_paper.pdf`:

- **Thuật toán 1 — Thuật toán Frank–Wolfe một hướng** (Mục 3.1.1): cài đặt riêng tại `src/algorithms/one_direction_fw.py`.
- **Thuật toán 2 — Thuật toán Frank–Wolfe tăng cường hướng** (Mục 3.2.1): cài đặt riêng tại `src/algorithms/direction_enhanced_fw.py`.

Toàn bộ mã nguồn nằm trong một repository duy nhất, được viết bằng Python cơ bản (chỉ dùng hàm `def`, không dùng `class`, `lambda`, decorator hay cú pháp phức tạp) kèm chú thích và biểu đồ hoàn toàn bằng tiếng Việt có dấu để dễ học tập, kiểm chứng và trình bày trước giảng viên.

---

## Cấu trúc thư mục

```text
frank-wolfe/
├── .venv/                                # Môi trường ảo Python cục bộ
├── docs/                                 # Tài liệu tham khảo
│   └── research_paper.pdf                # Bài báo gốc (Mục 3.1, 3.2 và Mục 4)
├── src/                                  # Gói mã nguồn chính
│   ├── __init__.py
│   ├── algorithms/                       # Hai thuật toán Frank–Wolfe (2 file riêng)
│   │   ├── __init__.py
│   │   ├── one_direction_fw.py           # Thuật toán 1: Frank–Wolfe một hướng
│   │   └── direction_enhanced_fw.py      # Thuật toán 2: Frank–Wolfe tăng cường hướng
│   ├── problems/                         # Các miền khả thi và 5 ví dụ kiểm thử
│   │   ├── __init__.py
│   │   ├── geometry.py                   # LMO, theta_bar, phép chiếu cho hình hộp & đơn hình co giãn
│   │   ├── example_4_1.py                # Ví dụ 4.1: bài toán affine 2D trên [-1, 1]^2
│   │   ├── example_4_2.py                # Ví dụ 4.2: ma trận ba đường chéo đối xứng trên [0, a]
│   │   ├── example_4_3.py                # Ví dụ 4.3: toán tử đơn điệu mạnh có quay trên [0, 1]^n
│   │   ├── example_4_4.py                # Ví dụ 4.4: toán tử giả đơn điệu phi tuyến trên [-0.5, 0.5]^n
│   │   └── example_4_5.py                # Ví dụ 4.5: toán tử quay mạnh trên đơn hình co giãn
│   └── utils/                            # Tiện ích vẽ biểu đồ tiếng Việt
│       ├── __init__.py
│       └── plotting.py                   # Vẽ quỹ đạo 2D, sai số đơn và so sánh nhiều thuật toán
├── experiments/                          # Các script chạy thực nghiệm số cho từng ví dụ
│   ├── run_example_4_1.py                # Chạy Ví dụ 4.1 (Thuật toán 1)
│   ├── run_example_4_2.py                # Chạy Ví dụ 4.2 (Thuật toán 1, n = 100, 200, 500, 1000)
│   ├── run_example_4_3.py                # Chạy Ví dụ 4.3 (TT1 vs TT2, n = 1000)
│   ├── run_example_4_4.py                # Chạy Ví dụ 4.4 (TT1 vs TT2, n = 1000)
│   └── run_example_4_5.py                # Chạy Ví dụ 4.5 (TT1 vs TT2, n = 100, 200, 500; tùy chọn 1500)
├── tests/                                # Bộ kiểm thử tự động bằng pytest (17 bài test)
│   ├── test_algorithm_1.py               # Kiểm thử Thuật toán 1 và Ví dụ 4.1
│   └── test_algorithm_2.py               # Kiểm thử geometry.py, Thuật toán 2 và Ví dụ 4.2–4.5
├── results/                              # Toàn bộ 10 biểu đồ đầu ra (.png) bằng tiếng Việt
│   ├── example_4_1_trajectory.png
│   ├── example_4_1_error.png
│   ├── example_4_2_n500_iter.png
│   ├── example_4_2_n500_time.png
│   ├── example_4_3_n1000_iter.png
│   ├── example_4_3_n1000_time.png
│   ├── example_4_4_n1000_iter.png
│   ├── example_4_4_n1000_time.png
│   ├── example_4_5_n100_iter.png
│   └── example_4_5_n100_time.png
├── requirements.txt                      # Danh sách thư viện Python (numpy, matplotlib, pytest)
└── README.md                             # Tài liệu giới thiệu, hướng dẫn và kết quả thực nghiệm
```

---

## Chức năng các file chính

- **`src/algorithms/one_direction_fw.py`**: Cài đặt **Thuật toán 1** (`thuat_toan_frank_wolfe_mot_huong`) theo đúng 3 bước ở Mục 3.1.1 (tìm hướng Frank–Wolfe, tính cỡ bước $\hat{\theta}_k$ và điểm thăm dò $v_k$, phép chiếu cập nhật $u_{k+1}$). Hỗ trợ `luu_quy_dao=False` để tiết kiệm bộ nhớ ở chiều lớn và lưu lịch sử thời gian chạy.
- **`src/algorithms/direction_enhanced_fw.py`**: Cài đặt **Thuật toán 2** (`thuat_toan_frank_wolfe_tang_cuong_huong`) và thủ tục vòng lặp trong `truy_duoi_huong` theo đúng 5 bước ở Mục 3.2.1 (tính chỉ số thẳng hàng $\rho_k$, kích hoạt Truy đuổi hướng khi $\rho_k < \tau$, mặc định $K = 5, \tau = 0.9, \delta = 10^{-3}$).
- **`src/problems/geometry.py`**: Cung cấp 8 hàm hình học cơ bản (LMO, cỡ bước lớn nhất $\bar{\theta}$, phép chiếu Euclid $P_U$, kiểm tra thuộc $U$) cho **miền hình hộp** $[l, r]$ và **miền đơn hình co giãn** $\{u \ge 0 \mid \sum u_i \le R\}$.
- **`src/problems/example_4_1.py` – `example_4_5.py`**: Định nghĩa dữ liệu, toán tử $G(u)$, hằng số Lipschitz $L$, điểm khởi tạo $u_0$ và nghiệm chính xác $u^*$ của cả 5 ví dụ trong Mục 4. Riêng Ví dụ 4.2 và 4.5 tính toán tử bằng phép cộng vectơ $O(n)$ theo cấu trúc ba đường chéo.
- **`src/utils/plotting.py`**: Vẽ biểu đồ tiếng Việt bằng Matplotlib (font `DejaVu Sans`/`Noto Sans`), gồm vẽ quỹ đạo 2D, sai số đơn và so sánh nhiều thuật toán theo số bước lặp lẫn thời gian thực (hỗ trợ cả thang `semilogy` và log tự nhiên $\ln\|u_k - u^*\|_2$).
- **`tests/test_algorithm_1.py` & `tests/test_algorithm_2.py`**: 17 bài test tự động kiểm tra công thức Mục 3.1.1 & 3.2.1, điều kiện KKT cho phép chiếu/LMO trên cả 2 miền, Định lý 3.22(i), Bổ đề 3.10, Bổ đề 3.12(ii), tính đơn điệu Fejér (Bổ đề 3.5 & 3.24) và hội tụ trên cả 5 ví dụ.

---

## Hướng dẫn cài đặt và chạy chương trình

Thực hiện các lệnh sau tại thư mục gốc `frank-wolfe`:

### 1. Kích hoạt môi trường ảo `.venv`

```bash
source .venv/bin/activate
```

*(Nếu cài đặt trên máy mới chưa có `.venv`, tạo môi trường và cài thư viện bằng:)*

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Chạy toàn bộ bộ kiểm thử tự động

```bash
pytest -v
```

### 3. Chạy từng ví dụ thực nghiệm (từ Ví dụ 4.1 đến Ví dụ 4.5)

```bash
python experiments/run_example_4_1.py
python experiments/run_example_4_2.py
python experiments/run_example_4_3.py
python experiments/run_example_4_4.py
python experiments/run_example_4_5.py
```

Riêng **Ví dụ 4.5**, mặc định chạy nhanh cho $n \in \{100, 200, 500\}$. Nếu muốn chạy thêm chiều lớn $n = 1500$, truyền thêm cờ `--chay-1500`:

```bash
python experiments/run_example_4_5.py --chay-1500
```

Tất cả hình vẽ mới nhất được tự động lưu vào thư mục `results/`.

---

## Bảng tổng hợp kết quả thực nghiệm mới nhất

Các kết quả dưới đây được chạy đồng bộ trên bản code cuối cùng (bộ kiểm thử `pytest -v` đạt **17/17 PASSED**):

### Ví dụ 4.1 ($n = 2$, $U = [-1, 1]^2$, $\gamma = 1$, dung sai $10^{-9}$)

| Thuật toán | Số bước lặp | Sai số cuối | Thời gian thực (s) | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Thuật toán 1 | 256 *(257 điểm quỹ đạo)* | $9.7175 \times 10^{-10}$ | 0.0135 | Khớp Hình 1 của bài báo |

### Ví dụ 4.2 (Hình hộp $U = [0, a]$, $\gamma = 1$, dung sai $10^{-6}$)

| Số chiều $n$ | Thuật toán | Số bước lặp | Sai số cuối | Thời gian thực (s) | Đối chiếu Bảng 1 bài báo |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 100 | Thuật toán 1 | 22 | $6.4569 \times 10^{-7}$ | 0.0022 | 22 bước / $6.4569 \times 10^{-7}$ |
| 200 | Thuật toán 1 | 22 | $9.5206 \times 10^{-7}$ | 0.0022 | 22 bước / $9.5206 \times 10^{-7}$ |
| 500 | Thuật toán 1 | 23 | $8.1499 \times 10^{-7}$ | 0.0032 | 23 bước / $8.1499 \times 10^{-7}$ |
| 1000 | Thuật toán 1 | 24 | $6.1333 \times 10^{-7}$ | 0.0039 | 24 bước / $6.1333 \times 10^{-7}$ |

### Ví dụ 4.3 ($n = 1000$, `seed = 42`, $U = [0, 1]^n$, $L = 10$, dung sai $10^{-5}$)

| Thuật toán | Tham số | Số bước lặp | Sai số cuối | Thời gian thực (s) |
| :--- | :--- | :---: | :---: | :---: |
| Thuật toán 1 | $\gamma = 1$ | 24,265 | $9.9990 \times 10^{-6}$ | 39.1352 |
| Thuật toán 2 | $\gamma = 1, K = 5, \tau = 0.9, \delta = 10^{-3}$ | **16,547** | $9.9931 \times 10^{-6}$ | **34.5708** |

### Ví dụ 4.4 ($n = 1000$, `seed = 42`, $U = [-0.5, 0.5]^n$, toán tử giả đơn điệu, dung sai $10^{-6}$)

| Thuật toán | Tham số | Số bước lặp | Sai số cuối | Thời gian thực (s) |
| :--- | :--- | :---: | :---: | :---: |
| Thuật toán 1 | $\gamma = 1$ | 10,197 | $9.9523 \times 10^{-7}$ | 15.8119 |
| Thuật toán 2 | $\gamma = 1, K = 5, \tau = 0.9, \delta = 10^{-3}$ | **6,219** | $9.9208 \times 10^{-7}$ | **12.6486** |

### Ví dụ 4.5 (Đơn hình co giãn $U = \{u \ge 0 \mid \sum u_i \le n\}$, $\gamma = 1$, dung sai $10^{-5}$, TT2 dùng $K = 5, \tau = 0.9, \delta = 10^{-3}$)

| Số chiều $n$ | Thuật toán | Số bước lặp | Sai số cuối | Thời gian thực (s) |
| :---: | :--- | :---: | :---: | :---: |
| 100 | Thuật toán 1 | 18,058 | $9.9717 \times 10^{-6}$ | 1.6595 |
| 100 | Thuật toán 2 | **4,200** | $9.9909 \times 10^{-6}$ | **1.2475** |
| 200 | Thuật toán 1 | 52,729 | $9.9993 \times 10^{-6}$ | 4.9826 |
| 200 | Thuật toán 2 | **10,309** | $9.9815 \times 10^{-6}$ | **3.3235** |
| 500 | Thuật toán 1 | 163,484 | $9.9919 \times 10^{-6}$ | 17.0122 |
| 500 | Thuật toán 2 | **25,671** | $9.9868 \times 10^{-6}$ | **9.1720** |

---

## Ghi chú thực nghiệm

1. **Cách chốt tham số $\delta = 10^{-3}$ cho Thuật toán 2**:
   - Bài báo yêu cầu chọn ngưỡng cải thiện độ thẳng hàng $\delta > 0$ trong Mục 3.2.1 nhưng không nêu cụ thể con số ở phần thực nghiệm.
   - Khi khảo sát nhanh trên **Ví dụ 4.5 ($n = 100$, bài toán tất định không ngẫu nhiên)** với $\delta \in \{10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}\}$, giá trị **`delta = 1e-3`** cho kết quả **4,200 bước lặp và sai số $9.99 \times 10^{-6}$**, khớp chính xác từng bước lặp với Bảng 4 của bài báo (trong khi Thuật toán 1 cũng khớp chính xác **18,058 bước**). Vì vậy `delta = 1e-3` được chốt làm giá trị mặc định cho toàn bộ project.

2. **Giải thích chênh lệch ở Ví dụ 4.5 ($n = 200$ và $n = 500$) so với Bảng 4 của bài báo**:
   - **Tại $n = 500$**: Bảng 4 của bài báo ghi sai số cuối cỡ $9.547 \times 10^{-7}$ (166,101 bước cho Thuật toán 1) mặc dù văn bản mô tả đặt dung sai $10^{-5}$. Khi kiểm chứng chạy Thuật toán 1 ở $n = 500$ với dung sai $10^{-6}$, chương trình cho **166,052 bước** (sai số $9.99 \times 10^{-7}$), gần trùng khớp với 166,101 bước của bài báo — xác nhận dòng $n = 500$ trong Bảng 4 được dừng ở ngưỡng $10^{-6}$.
   - **Tại $n = 200$**: Thuật toán 2 nhạy với $\delta$: khi thử $\delta = 10^{-2}$ ở $n = 200$, Thuật toán 2 chạy **47,554 bước** (rất sát 47,605 bước của Bảng 4); còn khi giữ đồng nhất $\delta = 10^{-3}$, vòng lặp Truy đuổi hướng hoạt động hiệu quả hơn hẳn và chỉ cần **10,309 bước** ở $n = 200$ và **25,671 bước** ở $n = 500$. Script `experiments/run_example_4_5.py` giữ đồng nhất `dung_sai = 1e-5` và `delta = 1e-3` cho mọi chiều $n$ để đảm bảo nhất quán thực nghiệm.

3. **Đo thời gian thực (`time.perf_counter()`) và cấu hình 1 luồng BLAS**:
   - Cả hai thuật toán sử dụng `time.perf_counter()` thay cho `time.process_time()` để đo đúng **thời gian thực (wall-clock time)** mà người dùng cảm nhận, tránh hiện tượng `process_time()` cộng dồn thời gian của tất cả các luồng OpenBLAS khi nhân ma trận cỡ lớn.
   - Riêng ở **Ví dụ 4.3 và Ví dụ 4.4** ($n = 1000$, dùng nhân ma trận đặc `M @ u`), hai script đặt `OPENBLAS_NUM_THREADS=1` và `OMP_NUM_THREADS=1` trước khi `import numpy`. Kiểm chứng trên Ví dụ 4.4 cho thấy chế độ 1 luồng loại bỏ chi phí đồng bộ luồng trên các phép tính vectơ nhỏ bên trong vòng lặp Truy đuổi hướng, giúp thời gian Thuật toán 2 giảm từ `19.14s` xuống `12.65s` (nhanh hơn Thuật toán 1 ở `15.81s`).

4. **Phân biệt tiêu chuẩn dừng và hạt giống ngẫu nhiên**:
   - Tiêu chuẩn dừng $\|u_k - u^*\|_2 \le \varepsilon$ chỉ dùng cho 5 ví dụ kiểm thử biết trước $u^*$. Khi chạy bài toán tổng quát không biết $u^*$ (truyền `u_star=None`), cả hai thuật toán sử dụng đúng tiêu chuẩn dừng lý thuyết của bài báo ($d_k = 0$ ở Bước 1, $G(v_k) = 0$ ở Bước 2/Bước 4, hoặc đạt số bước lặp tối đa).
   - Ở Ví dụ 4.3 và 4.4 (bài báo không nêu random seed), project cố định `seed = 42` tường minh để mọi lần chạy đều cho kết quả lặp lại hoàn toàn giống nhau.
