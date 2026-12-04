"""Định nghĩa bài toán kiểm thử cho Ví dụ 4.1 trong bài báo nghiên cứu.

Bài toán bất đẳng thức biến phân VI(G, U) ở Mục 4, Ví dụ 4.1:
    Tìm u* thuộc U sao cho <G(u*), u - u*> >= 0 với mọi u thuộc U.

Dữ liệu chính xác của Ví dụ 4.1:
    - Tập chấp nhận được: U = [-1, 1]^2 (hình vuông 2 chiều)
    - Toán tử affine: G(u) = M @ u + q
    - Ma trận M = [[1e-3, -40], [40, 1e-3]]
    - Vectơ q = [0, 0]
    - Điểm xuất phát: u0 = [0.95, 0.80]
    - Nghiệm chính xác: u* = [0, 0]
    - Hằng số Lipschitz: L = ||M||_2 (chuẩn phổ của ma trận M)
"""

import numpy as np


# -------------------------------------------------------------------------
# Các hằng số toán học của Ví dụ 4.1
# -------------------------------------------------------------------------
CAN_DUOI = np.array([-1.0, -1.0], dtype=float)
CAN_TREN = np.array([1.0, 1.0], dtype=float)

MA_TRAN_M = np.array(
    [
        [1e-3, -40.0],
        [40.0, 1e-3],
    ],
    dtype=float,
)
VECTO_Q = np.array([0.0, 0.0], dtype=float)

DIEM_BAN_DAU_U0 = np.array([0.95, 0.80], dtype=float)
NGHIEM_CHINH_XAC_U_STAR = np.array([0.0, 0.0], dtype=float)

# Hằng số Lipschitz L = ||M||_2 (giá trị kỳ dị lớn nhất của ma trận M)
HANG_SO_LIPSCHITZ_L = float(np.linalg.norm(MA_TRAN_M, ord=2))


def toan_tu_G(u):
    """Tính giá trị toán tử G(u) = M @ u + q tại điểm u."""
    return MA_TRAN_M @ u + VECTO_Q


def giai_bai_toan_con_lmo(huong):
    """Giải bài toán tối ưu tuyến tính (LMO) trên hình hộp U = [-1, 1]^2.

    Tìm điểm z thuộc U sao cho <huong, z> đạt giá trị nhỏ nhất.
    Với miền hình hộp, ta chọn độc lập theo từng tọa độ i:
    - Nếu huong[i] >= 0 thì chọn cận dưới (-1.0) để tích huong[i] * z[i] nhỏ nhất.
    - Nếu huong[i] < 0 thì chọn cận trên (+1.0) để tích huong[i] * z[i] nhỏ nhất.
    """
    return np.where(huong >= 0.0, CAN_DUOI, CAN_TREN)


def tinh_theta_bar(u, p):
    """Tính cỡ bước chấp nhận được lớn nhất theta_bar dọc theo hướng p.

    Công thức trong bài báo:
        theta_bar = sup { theta >= 0 : u + theta * p thuộc U }

    Xét từng tọa độ i:
    - Nếu p[i] > 0: cần u[i] + theta * p[i] <= can_tren[i]
      => theta <= (can_tren[i] - u[i]) / p[i]
    - Nếu p[i] < 0: cần u[i] + theta * p[i] >= can_duoi[i]
      => theta <= (can_duoi[i] - u[i]) / p[i]
    - Nếu p[i] == 0: tọa độ i không giới hạn theta.
    """
    theta_bar = np.inf

    for i in range(len(u)):
        if p[i] > 0.0:
            gioi_han = (CAN_TREN[i] - u[i]) / p[i]
            if gioi_han < theta_bar:
                theta_bar = gioi_han
        elif p[i] < 0.0:
            gioi_han = (CAN_DUOI[i] - u[i]) / p[i]
            if gioi_han < theta_bar:
                theta_bar = gioi_han

    # Bảo vệ số học: đảm bảo sai số dấu phẩy động không làm theta_bar bị âm
    if theta_bar < 0.0:
        return 0.0
    return float(theta_bar)


def phep_chieu_U(x):
    """Tính phép chiếu Euclid P_U(x) lên hình hộp U = [-1, 1]^2.

    Với miền hình hộp, phép chiếu Euclid chính là cắt (clip) từng tọa độ
    của x về đoạn [can_duoi, can_tren].
    """
    return np.clip(x, CAN_DUOI, CAN_TREN)


def kiem_tra_thuoc_U(u, sai_so=1e-12):
    """Kiểm tra điểm u có nằm trong tập chấp nhận được U = [-1, 1]^2 hay không."""
    thoa_can_duoi = np.all(u >= CAN_DUOI - sai_so)
    thoa_can_tren = np.all(u <= CAN_TREN + sai_so)
    return bool(thoa_can_duoi and thoa_can_tren)


def lay_du_lieu_vi_du_4_1():
    """Trả về một từ điển (dict) gom đầy đủ dữ liệu và hàm của Ví dụ 4.1."""
    return {
        "can_duoi": CAN_DUOI.copy(),
        "can_tren": CAN_TREN.copy(),
        "M": MA_TRAN_M.copy(),
        "q": VECTO_Q.copy(),
        "u0": DIEM_BAN_DAU_U0.copy(),
        "u_star": NGHIEM_CHINH_XAC_U_STAR.copy(),
        "L": HANG_SO_LIPSCHITZ_L,
        "toan_tu_G": toan_tu_G,
        "lmo": giai_bai_toan_con_lmo,
        "tinh_theta_bar": tinh_theta_bar,
        "phep_chieu_U": phep_chieu_U,
        "kiem_tra_thuoc_U": kiem_tra_thuoc_U,
    }
