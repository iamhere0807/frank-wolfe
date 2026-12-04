"""Các hàm hình học cơ bản cho hai loại tập chấp nhận được U trong bài báo.

File này cung cấp các phép toán (LMO, cỡ bước chấp nhận được lớn nhất theta_bar,
phép chiếu Euclid P_U và kiểm tra tính chấp nhận được) cho hai miền lồi compact:

1. Miền hình hộp n chiều (dùng cho Ví dụ 4.1, 4.2, 4.3, 4.4):
       U = { u thuộc R^n | can_duoi[i] <= u[i] <= can_tren[i], với mọi i }

2. Miền đơn hình co giãn n chiều (dùng cho Ví dụ 4.5):
       U = { u thuộc R^n | u[i] >= 0 với mọi i, và tổng(u[i]) <= R }
   Trong Ví dụ 4.5, bán kính đơn hình là R = n.
"""

import numpy as np


# =========================================================================
# PHẦN 1: MIỀN HÌNH HỘP U = [can_duoi, can_tren]
# =========================================================================


def lmo_hinh_hop(huong, can_duoi, can_tren):
    """Giải bài toán tối ưu tuyến tính (LMO) trên hình hộp U = [can_duoi, can_tren].

    Tìm điểm z thuộc U sao cho tích vô hướng <huong, z> đạt giá trị nhỏ nhất.
    Với miền hình hộp, mỗi tọa độ i được chọn độc lập:
    - Nếu huong[i] >= 0 thì chọn can_duoi[i] để huong[i] * z[i] nhỏ nhất.
    - Nếu huong[i] < 0 thì chọn can_tren[i] để huong[i] * z[i] nhỏ nhất.
    """
    return np.where(huong >= 0.0, can_duoi, can_tren)


def tinh_theta_bar_hinh_hop(u, p, can_duoi, can_tren):
    """Tính cỡ bước lớn nhất theta_bar >= 0 sao cho u + theta * p thuộc hình hộp U.

    Công thức toán học:
        theta_bar = sup { theta >= 0 : can_duoi <= u + theta * p <= can_tren }

    Xét từng nhóm tọa độ theo dấu của p[i]:
    - Với p[i] > 0: u[i] + theta * p[i] <= can_tren[i]
      => theta <= (can_tren[i] - u[i]) / p[i]
    - Với p[i] < 0: u[i] + theta * p[i] >= can_duoi[i]
      => theta <= (can_duoi[i] - u[i]) / p[i]
    - Với p[i] == 0: tọa độ i không tạo ra ràng buộc trên cho theta.
    """
    theta_bar = np.inf

    # Xét các tọa độ có p[i] > 0 (hướng đi về phía cận trên)
    chi_so_duong = p > 0.0
    if np.any(chi_so_duong):
        gioi_han_tren = (can_tren[chi_so_duong] - u[chi_so_duong]) / p[chi_so_duong]
        gia_tri_nho_nhat_tren = float(np.min(gioi_han_tren))
        if gia_tri_nho_nhat_tren < theta_bar:
            theta_bar = gia_tri_nho_nhat_tren

    # Xét các tọa độ có p[i] < 0 (hướng đi về phía cận dưới)
    chi_so_am = p < 0.0
    if np.any(chi_so_am):
        gioi_han_duoi = (can_duoi[chi_so_am] - u[chi_so_am]) / p[chi_so_am]
        gia_tri_nho_nhat_duoi = float(np.min(gioi_han_duoi))
        if gia_tri_nho_nhat_duoi < theta_bar:
            theta_bar = gia_tri_nho_nhat_duoi

    # Bảo vệ số học: đảm bảo sai số dấu phẩy động không làm theta_bar bị âm
    if theta_bar < 0.0:
        return 0.0
    return float(theta_bar)


def phep_chieu_hinh_hop(x, can_duoi, can_tren):
    """Tính phép chiếu Euclid P_U(x) lên miền hình hộp U = [can_duoi, can_tren].

    Phép chiếu Euclid lên hình hộp đơn giản là cắt từng tọa độ của x
    về đoạn [can_duoi[i], can_tren[i]].
    """
    return np.clip(x, can_duoi, can_tren)


def kiem_tra_thuoc_hinh_hop(u, can_duoi, can_tren, sai_so=1e-12):
    """Kiểm tra điểm u có nằm trong hình hộp U = [can_duoi, can_tren] hay không."""
    thoa_can_duoi = np.all(u >= can_duoi - sai_so)
    thoa_can_tren = np.all(u <= can_tren + sai_so)
    return bool(thoa_can_duoi and thoa_can_tren)


# =========================================================================
# PHẦN 2: MIỀN ĐƠN HÌNH CO GIÃN U = { u >= 0 | tổng(u) <= R }
# =========================================================================


def lmo_don_hinh(huong, ban_kinh_R=None):
    """Giải bài toán tối ưu tuyến tính (LMO) trên đơn hình co giãn U.

    Tìm điểm z thuộc U = { z >= 0 : tổng(z) <= R } sao cho <huong, z> nhỏ nhất.
    Nếu không truyền ban_kinh_R thì mặc định lấy R = n (số chiều của huong).

    Cách giải chính xác trên đơn hình:
    - Tìm tọa độ j có huong[j] nhỏ nhất.
    - Nếu huong[j] >= 0: mọi tọa độ của huong đều không âm nên giá trị nhỏ nhất
      là 0, đạt tại gốc tọa độ z = (0, 0, ..., 0).
    - Nếu huong[j] < 0: đặt toàn bộ khối lượng R vào tọa độ j (z[j] = R, các
      tọa độ khác bằng 0) để đạt giá trị nhỏ nhất là R * huong[j].
    """
    if ban_kinh_R is None:
        R = float(len(huong))
    else:
        R = float(ban_kinh_R)

    if R < 0.0:
        raise ValueError("Bán kính đơn hình ban_kinh_R phải lớn hơn hoặc bằng 0.")

    z = np.zeros_like(huong, dtype=float)
    chi_so_nho_nhat = int(np.argmin(huong))
    gia_tri_nho_nhat = float(huong[chi_so_nho_nhat])

    if gia_tri_nho_nhat < 0.0:
        z[chi_so_nho_nhat] = R

    return z


def tinh_theta_bar_don_hinh(u, p, ban_kinh_R=None):
    """Tính cỡ bước lớn nhất theta_bar >= 0 sao cho u + theta * p thuộc đơn hình U.

    Công thức toán học:
        theta_bar = sup { theta >= 0 : u + theta * p >= 0 và tổng(u + theta * p) <= R }

    Xét hai nhóm điều kiện:
    1. Điều kiện không âm: với các tọa độ có p[i] < 0, cần u[i] + theta * p[i] >= 0
       => theta <= -u[i] / p[i].
    2. Điều kiện tổng không vượt quá R: tổng(u) + theta * tổng(p) <= R.
       Nếu tổng(p) > 0 => theta <= (R - tổng(u)) / tổng(p).
    """
    if ban_kinh_R is None:
        R = float(len(u))
    else:
        R = float(ban_kinh_R)

    theta_bar = np.inf

    # Điều kiện 1: các tọa độ đi xuống (p[i] < 0) không được vượt xuống dưới 0
    chi_so_am = p < 0.0
    if np.any(chi_so_am):
        gioi_han_khong_am = -u[chi_so_am] / p[chi_so_am]
        gia_tri_nho_nhat = float(np.min(gioi_han_khong_am))
        if gia_tri_nho_nhat < theta_bar:
            theta_bar = gia_tri_nho_nhat

    # Điều kiện 2: tổng các tọa độ không được vượt quá R
    tong_p = float(np.sum(p))
    if tong_p > 0.0:
        tong_u = float(np.sum(u))
        gioi_han_tong = (R - tong_u) / tong_p
        if gioi_han_tong < theta_bar:
            theta_bar = gioi_han_tong

    # Bảo vệ số học: đảm bảo sai số dấu phẩy động không làm theta_bar bị âm
    if theta_bar < 0.0:
        return 0.0
    return float(theta_bar)


def phep_chieu_don_hinh(x, ban_kinh_R=None):
    """Tính phép chiếu Euclid P_U(x) lên đơn hình co giãn U = { u >= 0 | tổng(u) <= R }.

    Giải chính xác bài toán:
        argmin_{u >= 0, tổng(u) <= R} (1/2) * ||u - x||_2^2

    Thuật toán chuẩn gồm 3 bước (theo điều kiện KKT, Duchi và cộng sự, 2008):
    - Bước 1: Chiếu x lên góc phần tư không âm: y = max(x, 0).
    - Bước 2: Nếu tổng(y) <= R thì y đã thuộc U và chính là điểm chiếu cần tìm.
    - Bước 3: Ngược lại (tổng(y) > R), điểm chiếu nằm trên mặt phẳng tổng(u) = R.
      Ta sắp xếp y giảm dần để tìm đúng ngưỡng dịch chuyển lam > 0 sao cho
      tổng(max(y - lam, 0)) = R.
    """
    if ban_kinh_R is None:
        R = float(len(x))
    else:
        R = float(ban_kinh_R)

    if R < 0.0:
        raise ValueError("Bán kính đơn hình ban_kinh_R phải lớn hơn hoặc bằng 0.")
    if R == 0.0:
        return np.zeros_like(x, dtype=float)

    # Bước 1: Chiếu lên miền không âm u >= 0
    y = np.maximum(x, 0.0)

    # Bước 2: Nếu tổng đã nhỏ hơn hoặc bằng R thì trả về ngay y
    if float(np.sum(y)) <= R:
        return y

    # Bước 3: Chiếu lên mặt đơn hình { u >= 0 | tổng(u) = R }
    # Sắp xếp các phần tử của y theo thứ tự giảm dần: w[0] >= w[1] >= ... >= w[n-1]
    w = np.sort(y)[::-1]

    # Tính tổng tích lũy: tong_tich_luy[j] = w[0] + w[1] + ... + w[j]
    tong_tich_luy = np.cumsum(w)

    # Tạo mảng chỉ số đếm 1, 2, ..., n
    so_phan_tu = np.arange(1, len(w) + 1, dtype=float)

    # Tính ngưỡng ứng viên tại mỗi vị trí j: (tong_tich_luy[j] - R) / (j + 1)
    nguong_ung_vien = (tong_tich_luy - R) / so_phan_tu

    # Tìm chỉ số lớn nhất mà w[j] > nguong_ung_vien[j] (điều kiện KKT)
    thoa_dieu_kien = w > nguong_ung_vien
    cac_chi_so_thoa = np.nonzero(thoa_dieu_kien)[0]
    chi_so_cuoi = int(cac_chi_so_thoa[-1])

    # Nhân tử Lagrange chính xác là nguong_ung_vien tại chi_so_cuoi
    lam = float(nguong_ung_vien[chi_so_cuoi])

    # Dịch chuyển theo lam và cắt các thành phần âm về 0
    return np.maximum(y - lam, 0.0)


def kiem_tra_thuoc_don_hinh(u, ban_kinh_R=None, sai_so=1e-12):
    """Kiểm tra điểm u có nằm trong đơn hình co giãn U = { u >= 0 | tổng(u) <= R } hay không."""
    if ban_kinh_R is None:
        R = float(len(u))
    else:
        R = float(ban_kinh_R)

    thoa_khong_am = np.all(u >= -sai_so)
    thoa_tong = float(np.sum(u)) <= R + sai_so
    return bool(thoa_khong_am and thoa_tong)
