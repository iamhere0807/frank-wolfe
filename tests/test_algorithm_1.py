"""Các bài kiểm chứng số (pytest) cho Ví dụ 4.1 và Thuật toán 1."""

from pathlib import Path
import sys

import numpy as np
import pytest

# Đảm bảo import được gói src khi chạy pytest trực tiếp
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_1 import (
    giai_bai_toan_con_lmo,
    lay_du_lieu_vi_du_4_1,
    phep_chieu_U,
    tinh_theta_bar,
    toan_tu_G,
)


def test_toan_tu_G_va_hang_so_lipschitz():
    """Kiểm tra công thức G(u) = M @ u + q và hằng số Lipschitz L = ||M||_2."""
    bai_toan = lay_du_lieu_vi_du_4_1()

    u = np.array([0.95, 0.80])
    ket_qua_mong_doi = np.array(
        [1e-3 * 0.95 - 40.0 * 0.80, 40.0 * 0.95 + 1e-3 * 0.80]
    )
    np.testing.assert_allclose(toan_tu_G(u), ket_qua_mong_doi, rtol=1e-12, atol=1e-12)

    # Chuẩn phổ chính xác của M = [[1e-3, -40], [40, 1e-3]] là sqrt(40^2 + (1e-3)^2)
    L_mong_doi = np.sqrt(40.0 ** 2 + (1e-3) ** 2)
    assert np.isclose(bai_toan["L"], L_mong_doi, rtol=1e-12)


def test_lmo_phep_chieu_va_theta_bar():
    """Kiểm tra bài toán con LMO, phép chiếu Euclid P_U và cỡ bước theta_bar trên [-1, 1]^2."""
    # LMO cực tiểu hóa <huong, z> trên [-1, 1]^2
    z = giai_bai_toan_con_lmo(np.array([2.5, -3.0]))
    np.testing.assert_allclose(z, np.array([-1.0, 1.0]))

    # Phép chiếu Euclid cắt các tọa độ vượt ngoài [-1, 1] về biên
    diem_chieu = phep_chieu_U(np.array([2.0, -1.5]))
    np.testing.assert_allclose(diem_chieu, np.array([1.0, -1.0]))

    # Từ u = [0.5, 0.0] theo hướng p = [0.5, -0.5]:
    # u1 + theta * 0.5 <= 1  => theta <= 1.0
    # u2 - theta * 0.5 >= -1 => theta <= 2.0
    # Giá trị lớn nhất chấp nhận được là min(1.0, 2.0) = 1.0
    theta_bar = tinh_theta_bar(np.array([0.5, 0.0]), np.array([0.5, -0.5]))
    assert np.isclose(theta_bar, 1.0)


def test_mot_buoc_lap_khop_cong_thuc_muc_3_1_1():
    """Đối chiếu 1 bước lặp của Thuật toán 1 với công thức tính tay ở Mục 3.1.1."""
    bai_toan = lay_du_lieu_vi_du_4_1()
    u0 = bai_toan["u0"].copy()
    L = bai_toan["L"]
    gamma_0 = 1.0

    # Tính tay chính xác 3 bước theo Mục 3.1.1 của bài báo
    G_u0 = bai_toan["toan_tu_G"](u0)
    z0 = bai_toan["lmo"](G_u0)
    p0 = z0 - u0
    d0 = float(np.dot(G_u0, u0 - z0))

    theta_bar_0 = bai_toan["tinh_theta_bar"](u0, p0)
    theta_star_0 = d0 / (2.0 * L * float(np.dot(p0, p0)))
    theta_hat_0 = min(theta_bar_0, theta_star_0)
    v0 = u0 + theta_hat_0 * p0

    g0 = bai_toan["toan_tu_G"](v0)
    delta_0 = float(np.dot(g0, u0 - v0)) / float(np.dot(g0, g0))
    u1_mong_doi = bai_toan["phep_chieu_U"](u0 - gamma_0 * delta_0 * g0)

    # Chạy Thuật toán 1 đúng 1 bước lặp và so sánh
    ket_qua = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bai_toan,
        u0=u0,
        gamma=gamma_0,
        so_buoc_toi_da=1,
        dung_sai=1e-9,
        u_star=bai_toan["u_star"],
    )
    assert ket_qua["so_buoc_lap"] == 1
    np.testing.assert_allclose(ket_qua["nghiem"], u1_mong_doi, rtol=1e-14, atol=1e-14)


def test_hoi_tu_vi_du_4_1_va_tinh_chap_nhan_duoc():
    """Kiểm chứng số hội tụ, tính chấp nhận được u_k thuộc U và minh họa tính chất Bổ đề 3.5."""
    bai_toan = lay_du_lieu_vi_du_4_1()
    dung_sai = 1e-9

    ket_qua = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        gamma=1.0,
        so_buoc_toi_da=400,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
    )

    assert ket_qua["hoi_tu"] is True
    assert ket_qua["so_buoc_lap"] <= 400
    assert ket_qua["sai_so_cuoi"] is not None
    assert ket_qua["sai_so_cuoi"] <= dung_sai
    assert len(ket_qua["quy_dao"]) == ket_qua["so_buoc_lap"] + 1
    assert len(ket_qua["sai_so"]) == ket_qua["so_buoc_lap"] + 1

    # Mọi điểm lặp đều phải nằm trong tập chấp nhận được U = [-1, 1]^2
    for u_k in ket_qua["quy_dao"]:
        assert bai_toan["kiem_tra_thuoc_U"](u_k, sai_so=0.0)

    # Minh họa thực nghiệm tính chất Bổ đề 3.5 (giảm kiểu Fejér): ||u_{k+1} - u*|| <= ||u_k - u*||
    assert np.all(np.diff(ket_qua["sai_so"]) <= 1e-14)


def test_dung_tong_quat_khi_xuat_phat_tai_nghiem():
    """Kiểm tra tiêu chuẩn dừng tổng quát ở Bước 1 (d_k = 0) khi không truyền u_star."""
    bai_toan = lay_du_lieu_vi_du_4_1()

    ket_qua = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bai_toan,
        u0=bai_toan["u_star"],
        gamma=1.0,
        so_buoc_toi_da=10,
        u_star=None,
    )

    assert ket_qua["hoi_tu"] is True
    assert ket_qua["so_buoc_lap"] == 0
    assert ket_qua["sai_so"] is None
    assert "Bước 1" in ket_qua["loai_tieu_chuan_dung"]


def test_bao_ve_dau_vao_khong_hop_le():
    """Kiểm tra chương trình báo lỗi rõ ràng khi u0 ngoài U hoặc gamma ngoài (0, 2)."""
    bai_toan = lay_du_lieu_vi_du_4_1()

    with pytest.raises(ValueError, match="tập chấp nhận được U"):
        thuat_toan_frank_wolfe_mot_huong(
            bai_toan=bai_toan,
            u0=np.array([1.5, 0.0]),
        )

    with pytest.raises(ValueError, match="gamma"):
        thuat_toan_frank_wolfe_mot_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=2.0,
        )
