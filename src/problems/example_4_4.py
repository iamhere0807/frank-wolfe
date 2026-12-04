"""Định nghĩa bài toán kiểm thử cho Ví dụ 4.4 trong bài báo nghiên cứu.

Bài toán bất đẳng thức biến phân VI(G, U) ở Mục 4, Ví dụ 4.4 (trang 17-19):
    Tìm u* thuộc U sao cho <G(u*), u - u*> >= 0 với mọi u thuộc U.

Dữ liệu chính xác của Ví dụ 4.4:
    - Tập chấp nhận được (hình hộp n chiều): U = [-0.5, 0.5]^n
    - Toán tử phi tuyến giả đơn điệu (không đơn điệu):
          G(u) = (M @ u) / (1 + ||u||_2^2)
    - Xây dựng ma trận M:
        + K (n x n): các phần tử độc lập theo phân phối chuẩn N(0, 1/n)
          (tức trung bình 0 và độ lệch chuẩn 1 / sqrt(n))
        + S = 0.5 * (K - K^T) (phản đối xứng), sau đó chuẩn hóa để ||S||_2 = 5.0
        + M = S + 0.1 * I_n
    - Hằng số Lipschitz: ước lượng L = ||M||_2 (theo bài báo L <= ||M||)
    - Nghiệm chính xác duy nhất: u* = (0, 0, ..., 0)^T
    - Điểm xuất phát: u0 = (0.5, 0.5, ..., 0.5)^T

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


def lay_du_lieu_vi_du_4_4(n=1000, seed=42):
    """Trả về từ điển (dict) gom đầy đủ dữ liệu và hàm toán học của Ví dụ 4.4.

    Tham số đầu vào:
        n: Số chiều của bài toán (mặc định 1000 như Bảng 3 của bài báo).
        seed: Hạt giống ngẫu nhiên cố định để đảm bảo tính lặp lại.

    Giá trị trả về:
        Từ điển bai_toan tương thích với cả Thuật toán 1 và Thuật toán 2.
    """
    if n < 2:
        raise ValueError(f"Số chiều n của Ví dụ 4.4 phải lớn hơn hoặc bằng 2, nhận được {n}.")

    # Miền hình hộp U = [-0.5, 0.5]^n
    can_duoi = np.full(n, -0.5, dtype=float)
    can_tren = np.full(n, 0.5, dtype=float)

    # Dùng bộ sinh ngẫu nhiên cố định để tái lập kết quả
    bo_sinh = np.random.default_rng(seed)

    # Sinh K theo N(0, 1/n) => độ lệch chuẩn là 1 / sqrt(n)
    do_lech_chuan = 1.0 / float(np.sqrt(n))
    K_ngau_nhien = bo_sinh.normal(0.0, do_lech_chuan, size=(n, n))

    # Tạo ma trận phản đối xứng S và chuẩn hóa sao cho ||S||_2 = 5.0
    S = 0.5 * (K_ngau_nhien - K_ngau_nhien.T)
    chuan_S = float(np.linalg.norm(S, ord=2))
    S = S * (5.0 / chuan_S)

    # Ma trận M = S + 0.1 * I_n và hằng số Lipschitz L = ||M||_2
    M = S + 0.1 * np.eye(n, dtype=float)
    hang_so_L = float(np.linalg.norm(M, ord=2))

    # Nghiệm chính xác u* = 0 và điểm xuất phát u0 = (0.5, ..., 0.5)^T
    u_star = np.zeros(n, dtype=float)
    u0 = np.full(n, 0.5, dtype=float)

    def toan_tu_G(u):
        """Tính toán tử giả đơn điệu G(u) = (M @ u) / (1 + ||u||_2^2)."""
        binh_phuong_chuan_u = float(np.dot(u, u))
        return (M @ u) / (1.0 + binh_phuong_chuan_u)

    def lmo(huong):
        """Giải LMO trên miền hình hộp U = [-0.5, 0.5]^n."""
        return lmo_hinh_hop(huong, can_duoi, can_tren)

    def tinh_theta_bar(u, p):
        """Tính cỡ bước lớn nhất theta_bar trên miền hình hộp U = [-0.5, 0.5]^n."""
        return tinh_theta_bar_hinh_hop(u, p, can_duoi, can_tren)

    def phep_chieu_U(x):
        """Tính phép chiếu Euclid P_U(x) lên miền hình hộp U = [-0.5, 0.5]^n."""
        return phep_chieu_hinh_hop(x, can_duoi, can_tren)

    def kiem_tra_thuoc_U(u, sai_so=1e-12):
        """Kiểm tra điểm u có nằm trong hình hộp U = [-0.5, 0.5]^n hay không."""
        return kiem_tra_thuoc_hinh_hop(u, can_duoi, can_tren, sai_so=sai_so)

    return {
        "n": int(n),
        "seed": seed,
        "can_duoi": can_duoi.copy(),
        "can_tren": can_tren.copy(),
        "S": S,
        "M": M,
        "u0": u0.copy(),
        "u_star": u_star.copy(),
        "L": hang_so_L,
        "toan_tu_G": toan_tu_G,
        "lmo": lmo,
        "tinh_theta_bar": tinh_theta_bar,
        "phep_chieu_U": phep_chieu_U,
        "kiem_tra_thuoc_U": kiem_tra_thuoc_U,
    }
