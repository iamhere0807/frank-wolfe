"""Định nghĩa bài toán kiểm thử cho Ví dụ 4.2 trong bài báo nghiên cứu.

Bài toán bất đẳng thức biến phân VI(G, U) ở Mục 4, Ví dụ 4.2 (trang 15-16):
    Tìm u* thuộc U sao cho <G(u*), u - u*> >= 0 với mọi u thuộc U.

Dữ liệu chính xác của Ví dụ 4.2:
    - Cận trên a_i = 0.18 + 0.08 * (i / (n - 1)) với i = 0, 1, ..., n - 1.
    - Tập chấp nhận được (hình hộp n chiều):
          U = { u thuộc R^n | 0 <= u_i <= a_i, với mọi i = 0, ..., n - 1 }
    - Toán tử affine: G(u) = Q @ u + q, trong đó Q là ma trận ba đường chéo đối xứng
      xác định dương:
          Q[i, i] = 4.0 + 0.5 * (i / (n - 1))   (i = 0, ..., n - 1)
          Q[i, i + 1] = Q[i + 1, i] = 0.18      (i = 0, ..., n - 2)
    - Hằng số Lipschitz: L = ||Q||_2
    - Nghiệm chính xác: u* = 0.35 * a
    - Vectơ q = -Q @ u*
    - Điểm xuất phát: u0 = 0.85 * a

Phép nhân Q @ u trong hàm toan_tu_G(u) được tính trực tiếp bằng phép cộng
vectơ O(n) theo cấu trúc ma trận ba đường chéo để chạy nhanh ở chiều lớn.
"""

import numpy as np

from src.problems.geometry import (
    kiem_tra_thuoc_hinh_hop,
    lmo_hinh_hop,
    phep_chieu_hinh_hop,
    tinh_theta_bar_hinh_hop,
)


def tao_ma_tran_Q_vi_du_4_2(n):
    """Dựng ma trận ba đường chéo đối xứng Q kích thước n x n để tính L = ||Q||_2."""
    chi_so_tuyen_tinh = np.arange(n, dtype=float) / float(n - 1)
    duong_cheo_chinh = 4.0 + 0.5 * chi_so_tuyen_tinh

    Q = np.diag(duong_cheo_chinh)
    chi_so_ke = np.arange(n - 1)
    Q[chi_so_ke, chi_so_ke + 1] = 0.18
    Q[chi_so_ke + 1, chi_so_ke] = 0.18
    return Q


def lay_du_lieu_vi_du_4_2(n=500):
    """Trả về từ điển (dict) gom đầy đủ dữ liệu và hàm toán học của Ví dụ 4.2.

    Tham số đầu vào:
        n: Số chiều của bài toán (n >= 2; bài báo kiểm tra n thuộc {100, 200, 500, 1000}).

    Giá trị trả về:
        Từ điển bai_toan tương thích với Thuật toán 1 và Thuật toán 2.
    """
    if n < 2:
        raise ValueError(f"Số chiều n của Ví dụ 4.2 phải lớn hơn hoặc bằng 2, nhận được {n}.")

    # Xây dựng vectơ cận trên a và miền hình hộp U = [0, a]
    chi_so_tuyen_tinh = np.arange(n, dtype=float) / float(n - 1)
    can_duoi = np.zeros(n, dtype=float)
    can_tren = 0.18 + 0.08 * chi_so_tuyen_tinh

    # Đường chéo chính của Q và hằng số Lipschitz L = ||Q||_2
    duong_cheo_Q = 4.0 + 0.5 * chi_so_tuyen_tinh
    ma_tran_Q = tao_ma_tran_Q_vi_du_4_2(n)
    hang_so_L = float(np.linalg.norm(ma_tran_Q, ord=2))

    # Nghiệm chính xác u* = 0.35 * a và vectơ q = -Q @ u* (tính O(n))
    u_star = 0.35 * can_tren
    tich_Q_u_star = duong_cheo_Q * u_star
    tich_Q_u_star[:-1] = tich_Q_u_star[:-1] + 0.18 * u_star[1:]
    tich_Q_u_star[1:] = tich_Q_u_star[1:] + 0.18 * u_star[:-1]
    q = -tich_Q_u_star

    # Điểm xuất phát u0 = 0.85 * a
    u0 = 0.85 * can_tren

    def toan_tu_G(u):
        """Tính G(u) = Q @ u + q bằng phép cộng vectơ O(n)."""
        ket_qua = duong_cheo_Q * u
        ket_qua[:-1] = ket_qua[:-1] + 0.18 * u[1:]
        ket_qua[1:] = ket_qua[1:] + 0.18 * u[:-1]
        return ket_qua + q

    def lmo(huong):
        """Giải LMO trên miền hình hộp U = [0, a]."""
        return lmo_hinh_hop(huong, can_duoi, can_tren)

    def tinh_theta_bar(u, p):
        """Tính cỡ bước lớn nhất theta_bar trên miền hình hộp U = [0, a]."""
        return tinh_theta_bar_hinh_hop(u, p, can_duoi, can_tren)

    def phep_chieu_U(x):
        """Tính phép chiếu Euclid P_U(x) lên miền hình hộp U = [0, a]."""
        return phep_chieu_hinh_hop(x, can_duoi, can_tren)

    def kiem_tra_thuoc_U(u, sai_so=1e-12):
        """Kiểm tra điểm u có nằm trong hình hộp U = [0, a] hay không."""
        return kiem_tra_thuoc_hinh_hop(u, can_duoi, can_tren, sai_so=sai_so)

    return {
        "n": int(n),
        "can_duoi": can_duoi.copy(),
        "can_tren": can_tren.copy(),
        "duong_cheo_Q": duong_cheo_Q.copy(),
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
