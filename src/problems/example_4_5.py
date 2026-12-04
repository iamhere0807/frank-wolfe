"""Định nghĩa bài toán kiểm thử cho Ví dụ 4.5 trong bài báo nghiên cứu.

Bài toán bất đẳng thức biến phân VI(G, U) ở Mục 4, Ví dụ 4.5 (trang 18-19):
    Tìm u* thuộc U sao cho <G(u*), u - u*> >= 0 với mọi u thuộc U.

Dữ liệu chính xác của Ví dụ 4.5:
    - Tập chấp nhận được (đơn hình co giãn):
          U = { u thuộc R^n | u_i >= 0 với mọi i, và tổng(u_i) <= n }
    - Toán tử affine: G(u) = M @ u + q với M = S + A:
        + S là ma trận đường chéo có các phần tử cách đều từ 3.0 giảm về 1.0.
        + A là ma trận ba đường chéo phản đối xứng:
          đường chéo trên (A[i, i+1]) bằng -8.0, đường chéo dưới (A[i+1, i]) bằng +8.0.
    - Nghiệm chính xác: u* = (0.45, 0.45, ..., 0.45)^T
    - Vectơ q = -M @ u*
    - Điểm xuất phát: u0 = (0.95 * n, 0.02 * n, 0, ..., 0)^T
    - Hằng số Lipschitz: L = ||M||_2 (chuẩn phổ của ma trận M)

Để chạy nhanh ở số chiều lớn (n = 100, 200, 500, 1500), phép tính (S + A) @ u
trong hàm toan_tu_G(u) được thực hiện trực tiếp bằng phép cộng vectơ O(n)
thay vì nhân ma trận đặc M @ u tốn O(n^2).
"""

import numpy as np

from src.problems.geometry import (
    kiem_tra_thuoc_don_hinh,
    lmo_don_hinh,
    phep_chieu_don_hinh,
    tinh_theta_bar_don_hinh,
)


def tao_ma_tran_M_vi_du_4_5(n):
    """Dựng ma trận đầy đủ M = S + A kích thước n x n để tính hằng số Lipschitz L = ||M||_2."""
    # Ma trận đối xứng đường chéo S có các phần tử cách đều từ 3.0 đến 1.0
    duong_cheo_S = np.linspace(3.0, 1.0, n)
    M = np.diag(duong_cheo_S)

    # Cộng thêm ma trận ba đường chéo phản đối xứng A (trên bằng -8, dưới bằng +8)
    chi_so = np.arange(n - 1)
    M[chi_so, chi_so + 1] = -8.0
    M[chi_so + 1, chi_so] = 8.0
    return M


def lay_du_lieu_vi_du_4_5(n=100):
    """Trả về từ điển (dict) gom đầy đủ dữ liệu và hàm toán học của Ví dụ 4.5.

    Tham số đầu vào:
        n: Số chiều của bài toán (n >= 2; trong bài báo kiểm tra n thuộc {100, 200, 500, 1500}).

    Giá trị trả về:
        Từ điển bai_toan dùng chung được cho cả Thuật toán 1 và Thuật toán 2.
    """
    if n < 2:
        raise ValueError(f"Số chiều n của Ví dụ 4.5 phải lớn hơn hoặc bằng 2, nhận được {n}.")

    ban_kinh_R = float(n)
    duong_cheo_S = np.linspace(3.0, 1.0, n)

    # Tính hằng số Lipschitz L = ||M||_2 một lần lúc khởi tạo bài toán
    ma_tran_M = tao_ma_tran_M_vi_du_4_5(n)
    hang_so_L = float(np.linalg.norm(ma_tran_M, ord=2))

    # Nghiệm chính xác u* = (0.45, 0.45, ..., 0.45)^T
    u_star = np.full(n, 0.45, dtype=float)

    # Tính q = -M @ u* bằng phép nhân O(n)
    tich_M_u_star = duong_cheo_S * u_star
    tich_M_u_star[:-1] = tich_M_u_star[:-1] - 8.0 * u_star[1:]
    tich_M_u_star[1:] = tich_M_u_star[1:] + 8.0 * u_star[:-1]
    q = -tich_M_u_star

    # Điểm xuất phát gần biên đơn hình: u0 = (0.95*n, 0.02*n, 0, ..., 0)^T
    u0 = np.zeros(n, dtype=float)
    u0[0] = 0.95 * n
    u0[1] = 0.02 * n

    def toan_tu_G(u):
        """Tính G(u) = (S + A) @ u + q bằng phép cộng vectơ O(n)."""
        ket_qua = duong_cheo_S * u
        ket_qua[:-1] = ket_qua[:-1] - 8.0 * u[1:]
        ket_qua[1:] = ket_qua[1:] + 8.0 * u[:-1]
        return ket_qua + q

    def lmo(huong):
        """Giải LMO trên đơn hình co giãn U với R = n."""
        return lmo_don_hinh(huong, ban_kinh_R=ban_kinh_R)

    def tinh_theta_bar(u, p):
        """Tính cỡ bước lớn nhất theta_bar trên đơn hình co giãn U với R = n."""
        return tinh_theta_bar_don_hinh(u, p, ban_kinh_R=ban_kinh_R)

    def phep_chieu_U(x):
        """Tính phép chiếu Euclid P_U(x) lên đơn hình co giãn U với R = n."""
        return phep_chieu_don_hinh(x, ban_kinh_R=ban_kinh_R)

    def kiem_tra_thuoc_U(u, sai_so=1e-12):
        """Kiểm tra điểm u có thuộc đơn hình co giãn U với R = n hay không."""
        return kiem_tra_thuoc_don_hinh(u, ban_kinh_R=ban_kinh_R, sai_so=sai_so)

    return {
        "n": int(n),
        "ban_kinh_R": ban_kinh_R,
        "duong_cheo_S": duong_cheo_S.copy(),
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
