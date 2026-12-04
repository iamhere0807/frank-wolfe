"""Định nghĩa bài toán kiểm thử cho Ví dụ 4.3 trong bài báo nghiên cứu.

Bài toán bất đẳng thức biến phân VI(G, U) ở Mục 4, Ví dụ 4.3 (trang 16-18):
    Tìm u* thuộc U sao cho <G(u*), u - u*> >= 0 với mọi u thuộc U.

Dữ liệu chính xác của Ví dụ 4.3:
    - Tập chấp nhận được (hình hộp n chiều): U = [0, 1]^n
    - Toán tử affine: G(u) = M @ u + q (đơn điệu mạnh, có phần phản đối xứng gây zíc-zắc)
    - Xây dựng ma trận M:
        + N (n x n): các phần tử độc lập theo phân phối chuẩn tắc N(0, 1)
        + R (n x n): các phần tử độc lập theo phân phối chuẩn tắc N(0, 1)
        + S = 0.5 * (R - R^T) (phản đối xứng)
        + D = diag(d_1, ..., d_n) với d_i phân phối đều trên [1, 3]
        + M = N @ N^T + S + D, sau đó chuẩn hóa để ||M||_2 = 10.0
    - Hằng số Lipschitz: L = ||M||_2 = 10.0
    - Nghiệm chính xác: u* = (0.5, 0.5, ..., 0.5)^T
    - Vectơ q = -M @ u*
    - Điểm xuất phát: u0 = (1.0, 1.0, ..., 1.0)^T

Lưu ý: Bài báo gốc không công bố random seed. Tham số seed=42 được cố định tường minh
để đảm bảo người đọc có thể chạy lại và tái lập cùng một kết quả.
"""

import numpy as np

from src.problems.geometry import (
    kiem_tra_thuoc_hinh_hop,
    lmo_hinh_hop,
    phep_chieu_hinh_hop,
    tinh_theta_bar_hinh_hop,
)


def lay_du_lieu_vi_du_4_3(n=1000, seed=42):
    """Trả về từ điển (dict) gom đầy đủ dữ liệu và hàm toán học của Ví dụ 4.3.

    Tham số đầu vào:
        n: Số chiều của bài toán (mặc định 1000 như Bảng 2 của bài báo).
        seed: Hạt giống ngẫu nhiên cố định để đảm bảo tính lặp lại.

    Giá trị trả về:
        Từ điển bai_toan tương thích với cả Thuật toán 1 và Thuật toán 2.
    """
    if n < 1:
        raise ValueError(f"Số chiều n của Ví dụ 4.3 phải lớn hơn hoặc bằng 1, nhận được {n}.")

    # Miền hình hộp U = [0, 1]^n
    can_duoi = np.zeros(n, dtype=float)
    can_tren = np.ones(n, dtype=float)

    # Dùng bộ sinh ngẫu nhiên cố định để tái lập kết quả
    bo_sinh = np.random.default_rng(seed)

    N = bo_sinh.normal(0.0, 1.0, size=(n, n))
    R = bo_sinh.normal(0.0, 1.0, size=(n, n))
    S = 0.5 * (R - R.T)
    d = bo_sinh.uniform(1.0, 3.0, size=n)

    # M = N @ N^T + S + D, sau đó chuẩn hóa sao cho ||M||_2 = 10.0
    M = N @ N.T + S + np.diag(d)
    chuan_M = float(np.linalg.norm(M, ord=2))
    M = M * (10.0 / chuan_M)
    hang_so_L = 10.0

    # Nghiệm chính xác u*, vectơ q và điểm xuất phát u0
    u_star = np.full(n, 0.5, dtype=float)
    q = -(M @ u_star)
    u0 = np.ones(n, dtype=float)

    def toan_tu_G(u):
        """Tính G(u) = M @ u + q."""
        return M @ u + q

    def lmo(huong):
        """Giải LMO trên miền hình hộp U = [0, 1]^n."""
        return lmo_hinh_hop(huong, can_duoi, can_tren)

    def tinh_theta_bar(u, p):
        """Tính cỡ bước lớn nhất theta_bar trên miền hình hộp U = [0, 1]^n."""
        return tinh_theta_bar_hinh_hop(u, p, can_duoi, can_tren)

    def phep_chieu_U(x):
        """Tính phép chiếu Euclid P_U(x) lên miền hình hộp U = [0, 1]^n."""
        return phep_chieu_hinh_hop(x, can_duoi, can_tren)

    def kiem_tra_thuoc_U(u, sai_so=1e-12):
        """Kiểm tra điểm u có nằm trong hình hộp U = [0, 1]^n hay không."""
        return kiem_tra_thuoc_hinh_hop(u, can_duoi, can_tren, sai_so=sai_so)

    return {
        "n": int(n),
        "seed": seed,
        "can_duoi": can_duoi.copy(),
        "can_tren": can_tren.copy(),
        "M": M,
        "q": q.copy(),
        "u0": u0.copy(),
        "u_star": u_star.copy(),
        "L": hang_so_L,
        "toan_tu_G": toan_tu_G,
        "lmo": lmo,
        "tinh_theta_bar": tinh_theta_bar,
        "phep_chieu_U": phep_chieu_U,
        "kiem_tra_thuoc_U": kiem_tra_thuoc_U,
    }
