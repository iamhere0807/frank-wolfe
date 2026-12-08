# Thuật toán Frank–Wolfe Tăng cường Hướng cho Bất đẳng thức Biến phân

## 1. Giới thiệu & Tài liệu tham khảo

Project này là bản **tái cài đặt độc lập hoàn toàn bằng Python 3 và NumPy** cho cả **2 thuật toán đề xuất** và **4 thuật toán so sánh** cùng **toàn bộ 5 ví dụ thực nghiệm (Ví dụ 4.1 – Ví dụ 4.5, Bảng 1–4 và Hình 1–9)** của bài báo nghiên cứu:

> T. N. Hai, N. T. Doan, N. Van Manh (2026). *Direction-enhanced Frank–Wolfe algorithms for pseudomonotone variational inequalities*. Communications in Nonlinear Science and Numerical Simulation, Vol. 163, 110854.
> DOI: https://doi.org/10.1016/j.cnsns.2026.110854

**Đặc điểm của bản cài đặt:**
- Bài báo gốc thực nghiệm trên MATLAB và không công bố mã nguồn cũng như hạt giống ngẫu nhiên (`random seed`). Do đó, project tái cài đặt độc lập bằng Python/NumPy và cố định `seed = 42` ở các ví dụ có ma trận ngẫu nhiên (Ví dụ 4.3 và 4.4) để đảm bảo mọi người đều có thể tái lập cùng một kết quả.
- Mã nguồn được thiết kế **đơn giản, mạch lạc hết mức** (chỉ dùng hàm `def` cơ bản, không dùng `class`, `lambda`, decorator hay cú pháp rút gọn phức tạp), đặt tên biến tiếng Việt rõ ràng và chú thích tương ứng từng bước công thức trong bài báo.

**Các thuật toán đã cài đặt:**
1. **Thuật toán 1** — *Thuật toán Frank–Wolfe một hướng* (Mục 3.1.1): `src/algorithms/one_direction_fw.py`.
2. **Thuật toán 2** — *Thuật toán Frank–Wolfe tăng cường hướng* (Mục 3.2.1): `src/algorithms/direction_enhanced_fw.py`.
3. **Extragradient** (Korpelevich, 1976 — công thức (1)): `src/algorithms/baselines/extragradient.py`.
4. **Konnov (2001)** (*Conditional Gradient Combined Relaxation*): `src/algorithms/baselines/konnov_cg.py`.
5. **Yan Alg. 3.1** (*Inertial Subgradient Extragradient*, Yan et al., 2025): `src/algorithms/baselines/inertial_subgradient_eg.py`.
6. **Yan Alg. 3.2** (*Inertial Tseng's Extragradient*, Yan et al., 2025): `src/algorithms/baselines/inertial_tseng_eg.py`.

---

## 2. Cấu trúc thư mục

```text
frank-wolfe/
├── src/                                         # Gói mã nguồn chính
│   ├── __init__.py
│   ├── algorithms/                              # Cài đặt thuật toán
│   │   ├── __init__.py
│   │   ├── one_direction_fw.py                  # Thuật toán 1 (Mục 3.1.1)
│   │   ├── direction_enhanced_fw.py             # Thuật toán 2 & Truy đuổi hướng (Mục 3.2.1)
│   │   └── baselines/                           # 4 thuật toán so sánh trong Mục 4
│   │       ├── __init__.py
│   │       ├── extragradient.py                 # Extragradient (Korpelevich, 1976)
│   │       ├── konnov_cg.py                     # Conditional Gradient của Konnov (2001)
│   │       ├── inertial_subgradient_eg.py       # Yan Alg. 3.1 (chiếu nửa không gian T_k)
│   │       └── inertial_tseng_eg.py             # Yan Alg. 3.2 (Tseng 1 phép chiếu)
│   ├── problems/                                # Hình học miền ràng buộc & 5 ví dụ kiểm thử
│   │   ├── __init__.py
│   │   ├── geometry.py                          # LMO, theta_bar, phép chiếu cho hình hộp & đơn hình
│   │   ├── example_4_1.py                       # Ví dụ 4.1: affine 2D trên [-1, 1]^2
│   │   ├── example_4_2.py                       # Ví dụ 4.2: ma trận ba đường chéo trên [0, a]
│   │   ├── example_4_3.py                       # Ví dụ 4.3: đơn điệu mạnh có quay trên [0, 1]^n
│   │   ├── example_4_4.py                       # Ví dụ 4.4: giả đơn điệu phi tuyến trên [-0.5, 0.5]^n
│   │   └── example_4_5.py                       # Ví dụ 4.5: quay mạnh trên đơn hình co giãn
│   └── utils/                                   # Vẽ biểu đồ tiếng Việt bằng Matplotlib
│       ├── __init__.py
│       └── plotting.py                          # Quỹ đạo 2D, sai số đơn, so sánh 3–4 thuật toán
├── experiments/                                 # Các script chạy thực nghiệm số
│   ├── run_example_4_1.py                       # Chạy Ví dụ 4.1 (Hình 1)
│   ├── run_example_4_2.py                       # Chạy Ví dụ 4.2 (Bảng 1, Hình 2 & 3)
│   ├── run_example_4_3.py                       # Chạy Ví dụ 4.3 (Bảng 2, Hình 4 & 5)
│   ├── run_example_4_4.py                       # Chạy Ví dụ 4.4 (Bảng 3, Hình 6 & 7)
│   ├── run_example_4_5.py                       # Chạy Ví dụ 4.5 (Bảng 4, Hình 8 & 9)
│   └── run_sensitivity_4_5.py                   # Khảo sát độ nhạy tham số K và delta (Ví dụ 4.5)
├── tests/                                       # Bộ kiểm chứng số tự động bằng pytest (22 bài test)
│   ├── test_algorithm_1.py                      # Kiểm chứng số Thuật toán 1 & Ví dụ 4.1
│   ├── test_algorithm_2.py                      # Kiểm chứng số geometry, TT2 & Ví dụ 4.2–4.5
│   └── test_baselines.py                        # Kiểm chứng số 4 thuật toán so sánh
├── results/                                     # 11 biểu đồ tiếng Việt (.png)
├── requirements.txt                             # Thư viện Python cần thiết (numpy, matplotlib, pytest)
└── README.md                                    # Tài liệu hướng dẫn, kết quả và phân tích phản biện
```

---

## 3. Hướng dẫn cài đặt và chạy trên 3 môi trường

### Cách 1: Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Chạy toàn bộ 22 bài kiểm chứng số
pytest -v

# Chạy từng ví dụ thực nghiệm và khảo sát tham số
python experiments/run_example_4_1.py
python experiments/run_example_4_2.py
python experiments/run_example_4_3.py
python experiments/run_example_4_4.py
python experiments/run_example_4_5.py
python experiments/run_sensitivity_4_5.py
```

### Cách 2: Windows (PowerShell / Command Prompt)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

pytest -v
python experiments/run_example_4_1.py
python experiments/run_example_4_2.py
python experiments/run_example_4_3.py
python experiments/run_example_4_4.py
python experiments/run_example_4_5.py
python experiments/run_sensitivity_4_5.py
```

### Cách 3: Google Colab

Tạo một notebook mới trên Google Colab và chạy lần lượt các ô lệnh sau:

```python
!git clone https://github.com/iamhere0807/frank-wolfe
%cd frank-wolfe
!pip install -q -r requirements.txt
!pytest -v
```

```python
!python experiments/run_example_4_1.py
!python experiments/run_example_4_2.py
!python experiments/run_example_4_3.py
!python experiments/run_example_4_4.py
!python experiments/run_example_4_5.py
!python experiments/run_sensitivity_4_5.py
```

**Tùy chọn dòng lệnh hỗ trợ chạy nhanh hoặc mở rộng:**
- Bỏ qua Konnov ở Ví dụ 4.3 nếu máy yếu: `python experiments/run_example_4_3.py --bo-qua-konnov`
- Chạy thêm chiều lớn $n = 1500$ ở Ví dụ 4.5: `python experiments/run_example_4_5.py --chay-1500`

---

## 4. Bảng tổng hợp kết quả thực nghiệm đối chiếu trực tiếp với bài báo

> **Lưu ý về thời gian thực thi:** Code Python chạy trên máy Linux dùng `time.perf_counter()` (đo thời gian thực, đặt 1 luồng BLAS ở Ví dụ 4.3 và 4.4), còn bài báo gốc chạy bằng MATLAB R2026a trên Intel Core i5-1235U. Do khác ngôn ngữ biên dịch/thông dịch và phần cứng, **thời gian giữa hai cột chỉ mang ý nghĩa so sánh xu hướng tương đối**, không so sánh trực tiếp số giây tuyệt đối. Bộ kiểm chứng `pytest -v` đạt **22/22 PASSED**.

### Ví dụ 4.1 ($n = 2$, $U = [-1, 1]^2$, $\gamma = 1$, dung sai $10^{-9}$)

| Thuật toán | Code Python: Số bước / Sai số / Thời gian | Bài báo (MATLAB): Hình 1 |
| :--- | :---: | :---: |
| Thuật toán 1 | **256 bước** *(257 điểm quỹ đạo)* / $9.72 \times 10^{-10}$ / `0.0129 s` | **257 iterations** *(lệch 1 bước so với bài báo, có thể do khác biệt về cách đếm bước lặp)* |

### Ví dụ 4.2 (Hình hộp $U = [0, a]$, dung sai $10^{-6}$ — Đối chiếu Bảng 1)

| $n$ | Thuật toán | Code Python: Số bước / Sai số / Thời gian | Bài báo (MATLAB): Số bước / Sai số / Thời gian |
| :---: | :--- | :---: | :---: |
| **100** | Thuật toán 1 | **22** / $6.4569 \times 10^{-7}$ / `0.0037 s` | **22** / $6.4569 \times 10^{-7}$ / `0.00219 s` |
| | Konnov (2001) | 33 / $7.4774 \times 10^{-7}$ / `0.0146 s` | 12 / $3.8629 \times 10^{-7}$ / `0.00771 s` |
| | Extragradient | **108** / $9.9051 \times 10^{-7}$ / `0.0063 s` | **108** / $9.9051 \times 10^{-7}$ / `0.00683 s` |
| **200** | Thuật toán 1 | **22** / $9.5206 \times 10^{-7}$ / `0.0020 s` | **22** / $9.5206 \times 10^{-7}$ / `0.00293 s` |
| | Konnov (2001) | 32 / $8.0122 \times 10^{-7}$ / `0.0075 s` | 12 / $5.4626 \times 10^{-7}$ / `0.00425 s` |
| | Extragradient | **112** / $9.2613 \times 10^{-7}$ / `0.0054 s` | **112** / $9.2613 \times 10^{-7}$ / `0.00607 s` |
| **500** | Thuật toán 1 | **23** / $8.1499 \times 10^{-7}$ / `0.0032 s` | **23** / $8.1499 \times 10^{-7}$ / `0.00579 s` |
| | Konnov (2001) | 36 / $8.0216 \times 10^{-7}$ / `0.0145 s` | 12 / $8.6369 \times 10^{-7}$ / `0.01162 s` |
| | Extragradient | **116** / $9.4741 \times 10^{-7}$ / `0.0102 s` | **116** / $9.4741 \times 10^{-7}$ / `0.01824 s` |
| **1000** | Thuật toán 1 | **24** / $6.1333 \times 10^{-7}$ / `0.0039 s` | **24** / $6.1333 \times 10^{-7}$ / `0.00997 s` |
| | Konnov (2001) | 36 / $9.5803 \times 10^{-7}$ / `0.0167 s` | 13 / $5.3954 \times 10^{-7}$ / `0.02827 s` |
| | Extragradient | **119** / $9.4976 \times 10^{-7}$ / `0.0118 s` | **119** / $9.4976 \times 10^{-7}$ / `0.09292 s` |

### Ví dụ 4.3 ($n = 1000$, `seed = 42`, $U = [0, 1]^n$, $L = 10$, dung sai $10^{-5}$ — Đối chiếu Bảng 2)

| Thuật toán | Code Python: Số bước / Sai số / Thời gian | Bài báo (MATLAB): Số bước / Sai số / Thời gian |
| :--- | :---: | :---: |
| Thuật toán 1 ($\gamma = 1$) | 24,265 / $9.9990 \times 10^{-6}$ / `37.04 s` | 26,984 / $1.000 \times 10^{-5}$ / `10.726 s` |
| **Thuật toán 2** ($K=5, \tau=0.9, \delta=10^{-3}$) | **16,547** / $9.9931 \times 10^{-6}$ / **`31.14 s`** | **18,559** / $9.997 \times 10^{-6}$ / **`8.920 s`** |
| Konnov (2001) (Armijo) | 8,242 / $9.9875 \times 10^{-6}$ / `107.15 s` | 165,108 / $1.000 \times 10^{-5}$ / `854.518 s` |

*(Ghi chú về Konnov ở Ví dụ 4.3: Bài báo gốc không ghi công thức chi tiết của thuật toán Konnov. Dự án cài đặt lại theo sơ đồ tìm cỡ bước Armijo chuẩn nên số bước lặp khác với bài báo — cụ thể code ra `8,242` bước trong khi bài báo ghi `165,108` bước — do đó việc đối chiếu với bài báo chủ yếu chỉ có ý nghĩa về mặt so sánh xu hướng và thời gian chạy tương đối. Tính riêng theo số bước lặp ở Ví dụ 4.3, bản cài đặt Konnov của dự án cho ít bước lặp hơn Thuật toán 2 (`8,242` so với `16,547` bước), nhưng lại chậm nhất về thời gian thực (`107.15 s` so với `31.14 s` của Thuật toán 2) do phải gọi $G(v)$ nhiều lần trong tìm kiếm đường thẳng Armijo.)*

### Ví dụ 4.4 ($n = 1000$, `seed = 42`, $U = [-0.5, 0.5]^n$, toán tử giả đơn điệu, dung sai $10^{-6}$ — Đối chiếu Bảng 3)

| Thuật toán | Code Python: Số bước / Sai số / Thời gian | Bài báo (MATLAB): Số bước / Sai số / Thời gian |
| :--- | :---: | :---: |
| Thuật toán 1 ($\gamma = 1$) | 10,197 / $9.9523 \times 10^{-7}$ / `15.03 s` | 10,569 / $7.27 \times 10^{-7}$ / `3.819 s` |
| **Thuật toán 2** ($K=5, \tau=0.9, \delta=10^{-3}$) | **6,219** / $9.9208 \times 10^{-7}$ / **`12.01 s`** | **6,494** / $6.024 \times 10^{-7}$ / **`3.500 s`** |
| Yan Alg. 3.1 (Subgradient EG) | 43,056 / $9.9998 \times 10^{-7}$ / `84.02 s` | 48,529 / $9.988 \times 10^{-7}$ / `26.017 s` |
| Yan Alg. 3.2 (Tseng's EG) | 176,534 / $1.0000 \times 10^{-6}$ / `349.13 s` | 176,531 / $9.997 \times 10^{-7}$ / `74.006 s` |

### Ví dụ 4.5 (Đơn hình co giãn $U = \{u \ge 0 \mid \sum u_i \le n\}$, dung sai $10^{-5}$ — Đối chiếu Bảng 4)

| $n$ | Thuật toán | Code Python: Số bước / Sai số / Thời gian | Bài báo (MATLAB): Số bước / Sai số / Thời gian |
| :---: | :--- | :---: | :---: |
| **100** | Thuật toán 1 | **18,058** / $9.9717 \times 10^{-6}$ / `1.50 s` | **18,058** / $9.97 \times 10^{-6}$ / `2.1866 s` |
| | **Thuật toán 2** | **4,200** / $9.9909 \times 10^{-6}$ / **`1.22 s`** | **4,200** / $9.99 \times 10^{-6}$ / **`1.5630 s`** |
| | Yan Alg. 3.1 | 100,000* / $2.5417 \times 10^{-5}$ / `14.34 s` | 100,000* / $5.47 \times 10^{-5}$ / `8.4383 s` |
| | Yan Alg. 3.2 | 100,000* / $4.5425 \times 10^{-5}$ / `8.61 s` | 100,000* / $9.87 \times 10^{-5}$ / `5.0196 s` |
| **200** | Thuật toán 1 | 52,729 / $9.9993 \times 10^{-6}$ / `5.58 s` | 52,780 / $9.189 \times 10^{-6}$ / `4.3255 s` |
| | **Thuật toán 2** | **10,309** / $9.9815 \times 10^{-6}$ / **`3.26 s`** | 47,605 / $7.874 \times 10^{-6}$ / `3.9613 s` |
| | Yan Alg. 3.1 | 100,000* / $3.7115 \times 10^{-5}$ / `15.53 s` | 100,000* / $8.151 \times 10^{-5}$ / `16.8313 s` |
| | Yan Alg. 3.2 | 100,000* / $7.2836 \times 10^{-5}$ / `9.75 s` | 100,000* / $1.390 \times 10^{-4}$ / `17.4654 s` |
| **500** | Thuật toán 1 | 163,484 / $9.9919 \times 10^{-6}$ / `15.95 s` | 166,101 / $9.547 \times 10^{-7}$ / `33.5847 s` |
| | **Thuật toán 2** | **25,671** / $9.9868 \times 10^{-6}$ / **`8.41 s`** | 84,177 / $8.767 \times 10^{-7}$ / `10.7296 s` |
| | Yan Alg. 3.1 | 400,000* / $1.5530 \times 10^{-5}$ / `69.75 s` | 400,000* / $3.348 \times 10^{-5}$ / `207.4464 s` |
| | Yan Alg. 3.2 | 400,000* / $2.7918 \times 10^{-5}$ / `41.68 s` | 400,000* / $5.723 \times 10^{-5}$ / `204.3687 s` |
| **1500** | Thuật toán 1 | **733,608** / $9.9984 \times 10^{-6}$ / `103.40 s` | **733,660** / $9.816 \times 10^{-6}$ / `1387.71 s` |
| | **Thuật toán 2** | **387,096** / $9.9911 \times 10^{-6}$ / `156.78 s` | 632,483 / $9.077 \times 10^{-6}$ / `1148.90 s` |
| | Yan Alg. 3.1 | *(bỏ qua ở mặc định; chạy bằng `--chay-1500`)* | 1,000,000* / $2.366 \times 10^{-5}$ / `2233.27 s` |
| | Yan Alg. 3.2 | *(bỏ qua ở mặc định; chạy bằng `--chay-1500`)* | 1,000,000* / $4.050 \times 10^{-5}$ / `2452.36 s` |

*(\* Dấu sao biểu thị hai thuật toán của Yan dừng do chạm giới hạn bước lặp tối đa trước khi đạt dung sai $10^{-5}$.)*

---

## 5. Biểu đồ kết quả trực quan (Hình 1 – Hình 9 & Khảo sát $K$)

### Ví dụ 4.1 — Quỹ đạo 2D (Hình 1) và Hội tụ sai số

| Quỹ đạo trong tập $U = [-1, 1]^2$ | Hội tụ sai số theo số bước lặp |
| :---: | :---: |
| ![Quỹ đạo Ví dụ 4.1](results/example_4_1_trajectory.png) | ![Sai số Ví dụ 4.1](results/example_4_1_error.png) |

### Ví dụ 4.2 ($n = 500$) — Hình 2 và Hình 3

| Theo số bước lặp (Hình 2) | Theo thời gian thực (Hình 3) |
| :---: | :---: |
| ![Ví dụ 4.2 bước lặp](results/example_4_2_n500_iter.png) | ![Ví dụ 4.2 thời gian](results/example_4_2_n500_time.png) |

### Ví dụ 4.3 ($n = 1000$) — Hình 4 và Hình 5

| Theo số bước lặp (Hình 4) | Theo thời gian thực (Hình 5) |
| :---: | :---: |
| ![Ví dụ 4.3 bước lặp](results/example_4_3_n1000_iter.png) | ![Ví dụ 4.3 thời gian](results/example_4_3_n1000_time.png) |

### Ví dụ 4.4 ($n = 1000$) — Hình 6 và Hình 7

| Theo số bước lặp (Hình 6) | Theo thời gian thực (Hình 7) |
| :---: | :---: |
| ![Ví dụ 4.4 bước lặp](results/example_4_4_n1000_iter.png) | ![Ví dụ 4.4 thời gian](results/example_4_4_n1000_time.png) |

### Ví dụ 4.5 ($n = 100$) — Hình 8 và Hình 9

| Theo số bước lặp (Hình 8) | Theo thời gian thực (Hình 9) |
| :---: | :---: |
| ![Ví dụ 4.5 bước lặp](results/example_4_5_n100_iter.png) | ![Ví dụ 4.5 thời gian](results/example_4_5_n100_time.png) |

---

## 6. Kết quả khảo sát tham số $K$ và $\delta$ (Ví dụ 4.5, $n = 100$)

### Ảnh hưởng của số bước vòng lặp trong $K$ (giữ $\tau = 0.9, \delta = 10^{-3}$)

| Cấu hình | Số bước lặp | Sai số cuối | Thời gian thực (s) | Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| Thuật toán 1 (mốc) | 18,058 | $9.9717 \times 10^{-6}$ | 1.4615 | — |
| Thuật toán 2 ($K = 1$) | 18,058 | $9.9717 \times 10^{-6}$ | 2.3765 | Trùng bước lặp TT1 (minh họa Nhận xét 3.20) |
| Thuật toán 2 ($K = 3$) | 6,171 | $9.9471 \times 10^{-6}$ | 1.3773 | Giảm gần 3 lần số bước lặp |
| **Thuật toán 2 ($K = 5$)** | **4,200** | $9.9909 \times 10^{-6}$ | **1.1639** | **Tối ưu thời gian thực** (khớp Bảng 4) |
| Thuật toán 2 ($K = 10$) | 2,639 | $9.9012 \times 10^{-6}$ | 1.2295 | Ít bước ngoài nhất nhưng tăng chi phí vòng trong |

![Khảo sát tham số K trên Ví dụ 4.5](results/example_4_5_sensitivity_K.png)

### Độ nhạy của ngưỡng cải thiện $\delta$ (giữ $K = 5, \tau = 0.9$)

| Cấu hình | Số bước lặp | Sai số cuối | Thời gian thực (s) |
| :--- | :---: | :---: | :---: |
| Thuật toán 2 ($\delta = 10^{-1}$) | 18,146 | $9.9846 \times 10^{-6}$ | 3.0534 |
| Thuật toán 2 ($\delta = 10^{-2}$) | 5,457 | $9.9660 \times 10^{-6}$ | 1.3608 |
| **Thuật toán 2 ($\delta = 10^{-3}$)** | **4,200** | $9.9909 \times 10^{-6}$ | **1.2015** |
| Thuật toán 2 ($\delta = 10^{-4}$) | 4,205 | $9.9277 \times 10^{-6}$ | 1.2002 |

---

## 7. Phân tích phản biện & Ghi chú quan trọng khi bảo vệ

### 7.1. Nguồn gốc tham số $\delta$, độ nhạy của $\delta$ và dòng $n = 500$ ở Bảng 4
- Trong Mục 3.2.1 của bài báo, Thuật toán 2 có ngưỡng thoát sớm vòng lặp trong $\delta > 0$, nhưng ở Mục 4 (Ví dụ 4.3, 4.4, 4.5) bài báo chỉ ghi $K = 5, \tau = 0.9$ mà **không công bố giá trị $\delta$**.
- Khảo sát trên Ví dụ 4.5 ($n = 100$, bài toán tất định không ngẫu nhiên) cho thấy $\delta = 10^{-3}$ tái hiện chính xác **4,200 bước lặp và sai số $9.99 \times 10^{-6}$** như Bảng 4.
- Độ nhạy theo $\delta$ ở $n = 200$: với $\delta = 10^{-2}$, Thuật toán 2 cần **47,554 bước** (rất sát con số **47,605** của Bảng 4), còn khi giữ đồng nhất $\delta = 10^{-3}$ thì chỉ cần **10,309 bước** (và **25,671 bước** ở $n = 500$).
- Kiểm chứng dòng $n = 500$ của Bảng 4: văn bản đặt dung sai $10^{-5}$ nhưng Bảng 4 ghi sai số cỡ $9.547 \times 10^{-7}$ (166,101 bước cho TT1). Khi thử chạy TT1 ở $n = 500$ với dung sai $10^{-6}$, code Python ra **166,052 bước** (sai số $9.99 \times 10^{-7}$), xác nhận dòng $n = 500$ trong Bảng 4 đã dừng ở ngưỡng $10^{-6}$.

### 7.2. Hai điểm không thống nhất nhỏ trong văn bản bài báo gốc
1. **Ví dụ 4.2**: Phần văn bản trang 15 nhận xét *"Thuật toán 1 cần ít bước lặp hơn thuật toán của Konnov"*, nhưng chính Bảng 1 (trang 16) lại ghi Thuật toán 1 là `22–24` bước còn Konnov (2001) là `12–13` bước — Thuật toán 1 thực chất thắng Konnov về **thời gian CPU** (do không mất chi phí tìm kiếm đường thẳng Armijo).
   - *Lưu ý minh bạch về bản cài đặt Konnov (2001)*: Bài báo gốc không ghi công thức chi tiết của thuật toán Konnov. Dự án cài đặt lại theo sơ đồ tìm cỡ bước Armijo chuẩn, nên số bước lặp khác với bài báo (ở Ví dụ 4.2 ra `32–36` bước thay vì `12–13` bước; đặc biệt ở Ví dụ 4.3 code ra `8,242` bước trong khi bài báo ghi `165,108` bước). Do đó, việc đối chiếu Konnov với bài báo chủ yếu chỉ có ý nghĩa về mặt so sánh xu hướng và thời gian chạy tương đối; riêng tính theo số bước lặp ở Ví dụ 4.3, bản cài đặt Konnov của dự án cho ít bước lặp hơn Thuật toán 2 (`8,242` so với `16,547` bước), dù thời gian thực chậm hơn nhiều (`107.15 s` so với `31.14 s`).
2. **Ví dụ 4.3**: Phần mô tả trang 16 ghi dung sai $\varepsilon = 10^{-6}$, nhưng tiêu đề Bảng 2, Hình 4, Hình 5 và cột sai số cuối ($1.000 \times 10^{-5}$) đều sử dụng **$\varepsilon = 10^{-5}$**. Project dùng $\varepsilon = 10^{-5}$ để khớp với Bảng 2 và Hình 4–5.

### 7.3. So sánh công bằng chi phí vòng lặp và lợi thế LMO so với phép chiếu
- **Chi phí ẩn của vòng lặp trong Thuật toán 2**: Mỗi bước lặp ngoài của Thuật toán 2 có thể gọi thêm tối đa $K - 1 = 4$ lần LMO (không gọi thêm toán tử $G(u)$ vì chỉ gọi đúng 2 lần ở $u_k^B$ và $v_k^B$). Vì vậy **số bước lặp ngoài ít hơn không tự động đảm bảo chạy nhanh hơn** — cần luôn đánh giá song song theo **thời gian thực**.
- **Độ phức tạp LMO vs phép chiếu Euclid**:
  - Trên **hình hộp** $[l, r]$: cả LMO (lấy dấu từng tọa độ) và phép chiếu (`clip`) đều tốn $O(n)$.
  - Trên **đơn hình co giãn** $\{u \ge 0 \mid \sum u_i \le n\}$: LMO chỉ cần tìm phần tử nhỏ nhất trong $O(n)$, trong khi phép chiếu Euclid phải sắp xếp vectơ nên tốn $O(n \log n)$. Phương pháp Extragradient cần **2 phép chiếu** mỗi bước, còn Thuật toán 1 & 2 thay phép chiếu thứ nhất bằng LMO $O(n)$.
  - Ở **Ví dụ 4.5 ($n = 1500$)**, Thuật toán 2 chậm hơn Thuật toán 1 về thời gian chạy (`156.78 s` so với `103.40 s`) dù số bước lặp ngoài giảm gần một nửa (`387,096` so với `733,608`) — kết quả này **ngược với kết quả trong bài báo** (nơi Thuật toán 2 nhanh hơn Thuật toán 1: `1148.90 s` so với `1387.71 s`). Một **giả thuyết giải thích** (chưa được kiểm chứng thực nghiệm riêng biệt) là do chi phí vòng lặp trong chạy bằng Python thuần cộng với việc phép nhân ma trận ba đường chéo của $G(u)$ đã được tối ưu xuống $O(n)$. Ngược lại, khi đánh giá $G(u)$ tốn kém ($O(n^2)$ như Ví dụ 4.3 và 4.4), Thuật toán 2 nhanh hơn rõ rệt cả về số bước lẫn thời gian thực.

### 7.4. Chứng minh ngắn Ví dụ 4.4 giả đơn điệu nhưng không đơn điệu & Hạn chế tập ví dụ
- Trong Ví dụ 4.4, $G(u) = \frac{M u}{1 + \|u\|_2^2}$ với $M = S + 0.1 I_n$ ($S^\top = -S$):
  - **Giả đơn điệu**: Với mọi $u, v$, $\langle G(u), v - u \rangle \ge 0 \iff \langle M u, v - u \rangle \ge 0$. Vì $\langle Mv - Mu, v - u \rangle = 0.1 \|v - u\|_2^2 \ge 0$, suy ra $\langle Mv, v - u \rangle \ge 0 \implies \langle G(v), v - u \rangle \ge 0$.
  - **Không đơn điệu**: Xét $n = 10$, chọn $u = (0.5, \dots, 0.5)^\top \in U$ ($\|u\|_2^2 = 2.5$) và $v = 0.5 u \in U$ ($\|v\|_2^2 = 0.625$). Khi đó:
    $$\langle G(v) - G(u), v - u \rangle = (0.5 - 1)\left(\frac{0.5}{1.625} - \frac{1}{3.5}\right)\cdot 0.1 \|u\|_2^2 \approx -0.00275 < 0.$$
  - Phản ví dụ này đã được đưa vào bài test tự động `test_vi_du_4_4_gia_don_dieu_khong_don_dieu` trong `tests/test_algorithm_2.py`.
- **Nhận xét hạn chế của bộ ví dụ bài báo**: Mặc dù lý thuyết của bài báo nhắm tới bất đẳng thức biến phân **giả đơn điệu**, 3 trong 4 bài toán đa chiều (Ví dụ 4.2, 4.3, 4.5) thực chất đều có toán tử affine **đơn điệu mạnh** (cũng như Ví dụ 4.1 có phần đối xứng $10^{-3} I_2 \succ 0$); chỉ có duy nhất **Ví dụ 4.4** thực sự là giả đơn điệu nhưng không đơn điệu.

### 7.5. Vai trò của bộ kiểm thử `pytest`, đo thời gian thực và độ lặp lại (reproducibility)
- Toàn bộ 22 bài test trong thư mục `tests/` đóng vai trò **kiểm chứng số và minh họa thực nghiệm** các tính chất lý thuyết (công thức bước lặp, điều kiện KKT của phép chiếu/LMO, tính chất của Định lý 3.22(i), Bổ đề 3.5, 3.10, 3.12(ii), 3.24) trên các trường hợp thử nghiệm hữu hạn — **không thay thế cho chứng minh toán học tổng quát**.
- Đo thời gian dùng `time.perf_counter()` (thời gian thực) kết hợp `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` cho Ví dụ 4.3 và 4.4 giúp loại bỏ nhiễu đồng bộ đa luồng OpenBLAS trên các phép tính vectơ cỡ $n = 1000$.
- **Độ lặp lại giữa các nền tảng (reproducibility)**: Khi chạy lại mã nguồn trên môi trường Windows với NumPy 2.5, kết quả khớp trong phạm vi sai lệch ±1 bước do khác biệt dấu phẩy động giữa các nền tảng và phiên bản thư viện (ví dụ: ở Ví dụ 4.5 với $n = 500$ cho ra `163,483` bước so với `163,484` bước ghi trong README).
