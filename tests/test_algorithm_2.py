"""Các bài kiểm chứng số (pytest) cho geometry.py, Ví dụ 4.2–4.5 và Thuật toán 2."""

from pathlib import Path
import sys

import numpy as np
import pytest

# Đảm bảo import được gói src khi chạy pytest trực tiếp
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.direction_enhanced_fw import (
    thuat_toan_frank_wolfe_tang_cuong_huong,
    truy_duoi_huong,
)
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_1 import lay_du_lieu_vi_du_4_1
from src.problems.example_4_2 import lay_du_lieu_vi_du_4_2, tao_ma_tran_Q_vi_du_4_2
from src.problems.example_4_3 import lay_du_lieu_vi_du_4_3
from src.problems.example_4_4 import lay_du_lieu_vi_du_4_4
from src.problems.example_4_5 import lay_du_lieu_vi_du_4_5, tao_ma_tran_M_vi_du_4_5
from src.problems.geometry import (
    kiem_tra_thuoc_don_hinh,
    kiem_tra_thuoc_hinh_hop,
    lmo_don_hinh,
    lmo_hinh_hop,
    phep_chieu_don_hinh,
    phep_chieu_hinh_hop,
    tinh_theta_bar_don_hinh,
    tinh_theta_bar_hinh_hop,
)


def test_kkt_phep_chieu_va_lmo_hinh_hop():
    """Kiểm tra điều kiện KKT cho phép chiếu Euclid và LMO trên miền hình hộp."""
    bo_sinh = np.random.default_rng(42)
    can_duoi = np.array([-1.5, 0.0, -2.0, 0.5, -1.0])
    can_tren = np.array([1.0, 2.5, 0.5, 3.0, 2.0])

    # Kiểm tra điều kiện KKT của phép chiếu: <x - P_U(x), u - P_U(x)> <= 0 với mọi u thuộc U
    for _ in range(10):
        x = bo_sinh.uniform(-4.0, 4.0, size=5)
        p = phep_chieu_hinh_hop(x, can_duoi, can_tren)
        assert kiem_tra_thuoc_hinh_hop(p, can_duoi, can_tren, sai_so=0.0)

        for _ in range(20):
            u = bo_sinh.uniform(can_duoi, can_tren)
            tich_kkt = float(np.dot(x - p, u - p))
            assert tich_kkt <= 1e-12

    # Kiểm tra LMO: <huong, z> <= <huong, u> với mọi u thuộc U
    for _ in range(10):
        huong = bo_sinh.normal(0.0, 3.0, size=5)
        z = lmo_hinh_hop(huong, can_duoi, can_tren)
        assert kiem_tra_thuoc_hinh_hop(z, can_duoi, can_tren, sai_so=0.0)
        gia_tri_z = float(np.dot(huong, z))

        for _ in range(20):
            u = bo_sinh.uniform(can_duoi, can_tren)
            assert gia_tri_z <= float(np.dot(huong, u)) + 1e-12

    # Kiểm tra theta_bar giữ điểm nằm trong biên hình hộp
    u_test = np.array([0.0, 1.0, -1.0, 1.0, 0.0])
    p_test = np.array([0.5, -0.5, 1.0, 2.0, -2.0])
    theta_bar = tinh_theta_bar_hinh_hop(u_test, p_test, can_duoi, can_tren)
    assert kiem_tra_thuoc_hinh_hop(u_test + theta_bar * p_test, can_duoi, can_tren, sai_so=1e-12)
    assert not kiem_tra_thuoc_hinh_hop(
        u_test + (theta_bar + 1e-4) * p_test, can_duoi, can_tren, sai_so=1e-12
    )


def test_kkt_phep_chieu_va_lmo_don_hinh_co_gian():
    """Kiểm tra điều kiện KKT cho phép chiếu Euclid và LMO trên đơn hình co giãn."""
    bo_sinh = np.random.default_rng(123)
    n = 6
    R = float(n)

    def sinh_diem_trong_don_hinh():
        v = bo_sinh.random(n)
        tong = float(np.sum(v))
        ty_le = bo_sinh.uniform(0.0, R)
        return v * (ty_le / tong)

    # Kiểm tra điều kiện KKT của phép chiếu đơn hình: <x - P_U(x), u - P_U(x)> <= 0
    cac_diem_x = [
        np.array([3.0, 2.5, 4.0, -1.0, 2.0, 1.5]),  # tổng dương > R
        np.array([0.5, 0.2, 0.3, -1.0, 0.1, 0.4]),  # tổng dương <= R
        np.array([-2.0, -1.0, -0.5, -3.0, -4.0, -1.0]),  # toàn âm -> chiếu về 0
    ]
    for _ in range(7):
        cac_diem_x.append(bo_sinh.uniform(-3.0, 5.0, size=n))

    for x in cac_diem_x:
        p = phep_chieu_don_hinh(x, ban_kinh_R=R)
        assert kiem_tra_thuoc_don_hinh(p, ban_kinh_R=R, sai_so=1e-12)

        for _ in range(25):
            u = sinh_diem_trong_don_hinh()
            tich_kkt = float(np.dot(x - p, u - p))
            assert tich_kkt <= 1e-11

    # Kiểm tra LMO trên đơn hình: <huong, z> <= <huong, u> với mọi u thuộc U
    cac_huong = [
        np.array([1.0, 2.0, 0.5, 3.0, 4.0, 0.1]),  # toàn dương -> z = 0
        np.array([1.0, -5.0, 2.0, -1.0, 0.0, 3.0]),  # có phần tử âm -> dồn R vào vị trí nhỏ nhất
    ]
    for _ in range(8):
        cac_huong.append(bo_sinh.normal(0.0, 3.0, size=n))

    for huong in cac_huong:
        z = lmo_don_hinh(huong, ban_kinh_R=R)
        assert kiem_tra_thuoc_don_hinh(z, ban_kinh_R=R, sai_so=1e-12)
        gia_tri_z = float(np.dot(huong, z))

        for _ in range(25):
            u = sinh_diem_trong_don_hinh()
            assert gia_tri_z <= float(np.dot(huong, u)) + 1e-12

    # Kiểm tra theta_bar trên đơn hình co giãn
    u_test = np.array([1.0, 1.0, 0.5, 0.5, 0.5, 0.5])
    p_test = np.array([-0.5, 1.0, 0.5, 0.5, 0.5, 0.5])
    theta_bar = tinh_theta_bar_don_hinh(u_test, p_test, ban_kinh_R=R)
    assert kiem_tra_thuoc_don_hinh(u_test + theta_bar * p_test, ban_kinh_R=R, sai_so=1e-12)
    assert not kiem_tra_thuoc_don_hinh(
        u_test + (theta_bar + 1e-4) * p_test, ban_kinh_R=R, sai_so=1e-12
    )


def test_toan_tu_O_n_vi_du_4_5_khop_ma_tran_day_du():
    """Kiểm tra phép tính O(n) trong Ví dụ 4.5 khớp chính xác với M @ u + q."""
    n = 15
    bai_toan = lay_du_lieu_vi_du_4_5(n=n)
    M = tao_ma_tran_M_vi_du_4_5(n)
    q = bai_toan["q"]

    # G(u*) phải bằng 0
    np.testing.assert_allclose(bai_toan["toan_tu_G"](bai_toan["u_star"]), np.zeros(n), atol=1e-12)

    # Kiểm tra khớp trên điểm u0 và một điểm ngẫu nhiên
    bo_sinh = np.random.default_rng(7)
    u_ngau_nhien = bo_sinh.uniform(0.0, 1.0, size=n)
    np.testing.assert_allclose(bai_toan["toan_tu_G"](bai_toan["u0"]), M @ bai_toan["u0"] + q, atol=1e-11)
    np.testing.assert_allclose(bai_toan["toan_tu_G"](u_ngau_nhien), M @ u_ngau_nhien + q, atol=1e-11)


def test_thuat_toan_2_trung_khop_thuat_toan_1_khi_khong_tang_cuong():
    """Kiểm chứng số tính chất của Định lý 3.22(i) trên các trường hợp thử nghiệm: khi rho_k >= tau, TT2 trùng khớp TT1."""
    # Kiểm tra trên Ví dụ 4.1 (miền hình hộp) với tau rất nhỏ để rho_k >= tau ở mọi bước
    bt_4_1 = lay_du_lieu_vi_du_4_1()
    kq1_box = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bt_4_1,
        u0=bt_4_1["u0"],
        gamma=1.0,
        so_buoc_toi_da=400,
        dung_sai=1e-9,
        u_star=bt_4_1["u_star"],
    )
    kq2_box = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt_4_1,
        u0=bt_4_1["u0"],
        gamma=1.0,
        K=5,
        tau=1e-12,
        delta=1e-4,
        so_buoc_toi_da=400,
        dung_sai=1e-9,
        u_star=bt_4_1["u_star"],
    )

    assert kq2_box["so_lan_tang_cuong"] == 0
    assert kq2_box["so_buoc_lap"] == kq1_box["so_buoc_lap"]
    np.testing.assert_allclose(kq2_box["nghiem"], kq1_box["nghiem"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(kq2_box["quy_dao"], kq1_box["quy_dao"], rtol=1e-14, atol=1e-14)

    # Kiểm tra thêm trên Ví dụ 4.5 (miền đơn hình co giãn, n = 20, chạy 50 bước)
    bt_4_5 = lay_du_lieu_vi_du_4_5(n=20)
    kq1_simplex = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bt_4_5,
        u0=bt_4_5["u0"],
        gamma=1.0,
        so_buoc_toi_da=50,
        dung_sai=1e-12,
        u_star=bt_4_5["u_star"],
    )
    kq2_simplex = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt_4_5,
        u0=bt_4_5["u0"],
        gamma=1.0,
        K=5,
        tau=1e-12,
        delta=1e-4,
        so_buoc_toi_da=50,
        dung_sai=1e-12,
        u_star=bt_4_5["u_star"],
    )

    assert kq2_simplex["so_lan_tang_cuong"] == 0
    assert kq2_simplex["so_buoc_lap"] == kq1_simplex["so_buoc_lap"]
    np.testing.assert_allclose(kq2_simplex["nghiem"], kq1_simplex["nghiem"], rtol=1e-14, atol=1e-14)


def test_vong_lap_trong_bo_de_3_10_va_3_12():
    """Minh họa thực nghiệm tính chất của Bổ đề 3.10 (<-G(u_k), p_k^Boost> > 0) và Bổ đề 3.12(ii) (||r_{m+1}|| < ||r_m||)."""
    bt_4_5 = lay_du_lieu_vi_du_4_5(n=30)
    u_k = bt_4_5["u0"]
    G_uk = bt_4_5["toan_tu_G"](u_k)
    z_k = bt_4_5["lmo"](G_uk)

    ket_qua_trong = truy_duoi_huong(
        u_k=u_k,
        G_uk=G_uk,
        z_k=z_k,
        lmo=bt_4_5["lmo"],
        K=5,
        delta=1e-6,
    )

    p_boost = ket_qua_trong["Delta"]
    lich_su_r = ket_qua_trong["lich_su_chuan_phan_du"]

    # Phải chấp nhận ít nhất 1 bước trong
    assert ket_qua_trong["so_buoc_trong"] >= 1
    assert len(lich_su_r) == ket_qua_trong["so_buoc_trong"] + 1

    # Bổ đề 3.10: hướng tổng hợp phải là hướng giảm hợp lệ <-G(u_k), p_k^Boost> > 0
    assert float(np.dot(-G_uk, p_boost)) > 0.0

    # Bổ đề 3.12(ii): chuẩn phần dư giảm chặt ở mọi bước được chấp nhận: ||r_{m+1}|| < ||r_m||
    for i in range(len(lich_su_r) - 1):
        assert lich_su_r[i + 1] < lich_su_r[i]


def test_fejer_va_tinh_chap_nhan_duoc_tren_hinh_hop_va_don_hinh():
    """Kiểm chứng số tính chất của Bổ đề 3.24 (giảm Fejér) và mọi u_k^B thuộc U trên 2 miền thử nghiệm."""
    # 1. Miền hình hộp (Ví dụ 4.1) với chế độ tăng cường kích hoạt (tau = 0.9)
    bt_4_1 = lay_du_lieu_vi_du_4_1()
    kq_box = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt_4_1,
        u0=bt_4_1["u0"],
        gamma=1.0,
        K=5,
        tau=0.9,
        delta=1e-4,
        so_buoc_toi_da=400,
        dung_sai=1e-9,
        u_star=bt_4_1["u_star"],
        luu_quy_dao=True,
    )

    assert kq_box["hoi_tu"] is True
    assert kq_box["so_lan_tang_cuong"] > 0
    assert kq_box["sai_so_cuoi"] <= 1e-9
    assert len(kq_box["thoi_gian_lich_su"]) == kq_box["so_buoc_lap"] + 1
    # Minh họa thực nghiệm tính chất Bổ đề 3.24: ||u_{k+1}^B - u*|| <= ||u_k^B - u*||
    assert np.all(np.diff(kq_box["sai_so"]) <= 1e-13)
    # Mọi điểm lặp đều thuộc U = [-1, 1]^2
    for u_k in kq_box["quy_dao"]:
        assert bt_4_1["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)

    # 2. Miền đơn hình co giãn (Ví dụ 4.5, n = 20)
    bt_4_5 = lay_du_lieu_vi_du_4_5(n=20)
    kq_simplex = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt_4_5,
        u0=bt_4_5["u0"],
        gamma=1.0,
        K=5,
        tau=0.9,
        delta=1e-4,
        so_buoc_toi_da=300,
        dung_sai=1e-5,
        u_star=bt_4_5["u_star"],
        luu_quy_dao=True,
    )

    assert kq_simplex["so_lan_tang_cuong"] > 0
    assert len(kq_simplex["thoi_gian_lich_su"]) == kq_simplex["so_buoc_lap"] + 1
    # Minh họa thực nghiệm tính chất Bổ đề 3.24: ||u_{k+1}^B - u*|| <= ||u_k^B - u*||
    assert np.all(np.diff(kq_simplex["sai_so"]) <= 1e-11)
    # Mọi điểm lặp đều thuộc đơn hình co giãn U
    for u_k in kq_simplex["quy_dao"]:
        assert bt_4_5["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)


def test_thuat_toan_2_luu_quy_dao_false_va_dau_vao_loi():
    """Kiểm tra tùy chọn luu_quy_dao=False và báo lỗi đầu vào không hợp lệ."""
    bt_4_1 = lay_du_lieu_vi_du_4_1()

    kq = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt_4_1,
        u0=bt_4_1["u0"],
        gamma=1.0,
        K=5,
        tau=0.9,
        delta=1e-4,
        so_buoc_toi_da=400,
        dung_sai=1e-9,
        u_star=bt_4_1["u_star"],
        luu_quy_dao=False,
    )
    assert kq["hoi_tu"] is True
    assert kq["quy_dao"] is None
    assert len(kq["thoi_gian_lich_su"]) == kq["so_buoc_lap"] + 1

    with pytest.raises(ValueError, match="tau"):
        thuat_toan_frank_wolfe_tang_cuong_huong(bai_toan=bt_4_1, u0=bt_4_1["u0"], tau=1.0)

    with pytest.raises(ValueError, match="delta"):
        thuat_toan_frank_wolfe_tang_cuong_huong(bai_toan=bt_4_1, u0=bt_4_1["u0"], delta=0.0)


def test_vi_du_4_2_chieu_nho():
    """Kiểm tra Ví dụ 4.2 (n = 10): G(u*) = 0, hằng số L, hội tụ và tính chấp nhận được."""
    n = 10
    bt = lay_du_lieu_vi_du_4_2(n=n)
    Q = tao_ma_tran_Q_vi_du_4_2(n)

    # Kiểm tra G(u*) = 0, khớp phép nhân O(n) và L = ||Q||_2
    np.testing.assert_allclose(bt["toan_tu_G"](bt["u_star"]), np.zeros(n), atol=1e-12)
    np.testing.assert_allclose(bt["toan_tu_G"](bt["u0"]), Q @ bt["u0"] + bt["q"], atol=1e-12)
    assert np.isclose(bt["L"], float(np.linalg.norm(Q, ord=2)), rtol=1e-12)

    kq1 = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=500, dung_sai=1e-6, u_star=bt["u_star"]
    )
    kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=500, dung_sai=1e-6, u_star=bt["u_star"]
    )

    assert kq1["hoi_tu"] is True and kq1["sai_so_cuoi"] <= 1e-6
    assert kq2["hoi_tu"] is True and kq2["sai_so_cuoi"] <= 1e-6
    for u_k in kq1["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)
    for u_k in kq2["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)


def test_vi_du_4_3_chieu_nho():
    """Kiểm tra Ví dụ 4.3 (n = 10): G(u*) = 0, L = ||M||_2 = 10, hội tụ và mọi u_k thuộc U."""
    n = 10
    bt = lay_du_lieu_vi_du_4_3(n=n, seed=42)

    np.testing.assert_allclose(bt["toan_tu_G"](bt["u_star"]), np.zeros(n), atol=1e-12)
    assert np.isclose(bt["L"], 10.0, rtol=1e-12)
    assert np.isclose(float(np.linalg.norm(bt["M"], ord=2)), 10.0, rtol=1e-12)

    kq1 = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=5000, dung_sai=1e-5, u_star=bt["u_star"]
    )
    kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=5000, dung_sai=1e-5, u_star=bt["u_star"]
    )

    assert kq1["hoi_tu"] is True and kq1["sai_so_cuoi"] <= 1e-5
    assert kq2["hoi_tu"] is True and kq2["sai_so_cuoi"] <= 1e-5
    for u_k in kq1["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)
    for u_k in kq2["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)


def test_vi_du_4_4_chieu_nho():
    """Kiểm tra Ví dụ 4.4 (n = 10): G(u*) = 0, ||S||_2 = 5, L = ||M||_2, hội tụ và u_k thuộc U."""
    n = 10
    bt = lay_du_lieu_vi_du_4_4(n=n, seed=42)

    np.testing.assert_allclose(bt["toan_tu_G"](bt["u_star"]), np.zeros(n), atol=1e-12)
    assert np.isclose(float(np.linalg.norm(bt["S"], ord=2)), 5.0, rtol=1e-12)
    assert np.isclose(bt["L"], float(np.linalg.norm(bt["M"], ord=2)), rtol=1e-12)

    kq1 = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=10000, dung_sai=1e-5, u_star=bt["u_star"]
    )
    kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=10000, dung_sai=1e-5, u_star=bt["u_star"]
    )

    assert kq1["hoi_tu"] is True and kq1["sai_so_cuoi"] <= 1e-5
    assert kq2["hoi_tu"] is True and kq2["sai_so_cuoi"] <= 1e-5
    for u_k in kq1["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)
    for u_k in kq2["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)


def test_vi_du_4_5_chieu_nho():
    """Kiểm tra Ví dụ 4.5 (n = 10): G(u*) = 0, L = ||M||_2, cả 2 thuật toán hội tụ trong U."""
    n = 10
    bt = lay_du_lieu_vi_du_4_5(n=n)
    M = tao_ma_tran_M_vi_du_4_5(n)

    np.testing.assert_allclose(bt["toan_tu_G"](bt["u_star"]), np.zeros(n), atol=1e-12)
    assert np.isclose(bt["L"], float(np.linalg.norm(M, ord=2)), rtol=1e-12)

    kq1 = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=5000, dung_sai=1e-5, u_star=bt["u_star"]
    )
    kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bt, u0=bt["u0"], gamma=1.0, so_buoc_toi_da=5000, dung_sai=1e-5, u_star=bt["u_star"]
    )

    assert kq1["hoi_tu"] is True and kq1["sai_so_cuoi"] <= 1e-5
    assert kq2["hoi_tu"] is True and kq2["sai_so_cuoi"] <= 1e-5
    for u_k in kq1["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)
    for u_k in kq2["quy_dao"]:
        assert bt["kiem_tra_thuoc_U"](u_k, sai_so=1e-12)


def test_vi_du_4_4_gia_don_dieu_khong_don_dieu():
    """Minh họa thực nghiệm tính chất Ví dụ 4.4 (n = 10): G không đơn điệu nhưng giả đơn điệu trên U."""
    n = 10
    bt = lay_du_lieu_vi_du_4_4(n=n, seed=42)
    G = bt["toan_tu_G"]

    # 1. Phản ví dụ tường minh chứng tỏ G KHÔNG đơn điệu trên U = [-0.5, 0.5]^10:
    #    Chọn u = [0.5, ..., 0.5] và v = 0.5 * u đều thuộc U.
    u = np.full(n, 0.5, dtype=float)
    v = 0.5 * u
    assert bt["kiem_tra_thuoc_U"](u, sai_so=0.0)
    assert bt["kiem_tra_thuoc_U"](v, sai_so=0.0)

    tich_don_dieu = float(np.dot(G(v) - G(u), v - u))
    assert tich_don_dieu < 0.0

    # 2. Kiểm chứng số tính giả đơn điệu trên 200 cặp điểm mẫu ngẫu nhiên trong U:
    #    Mỗi khi <G(u_i), v_i - u_i> >= 0 thì đều phải có <G(v_i), v_i - u_i> >= 0.
    bo_sinh = np.random.default_rng(2026)
    so_cap_kiem_chung = 0
    for _ in range(200):
        u_mau = bo_sinh.uniform(-0.5, 0.5, size=n)
        v_mau = bo_sinh.uniform(-0.5, 0.5, size=n)
        if float(np.dot(G(u_mau), v_mau - u_mau)) >= 0.0:
            so_cap_kiem_chung = so_cap_kiem_chung + 1
            assert float(np.dot(G(v_mau), v_mau - u_mau)) >= -1e-12

    assert so_cap_kiem_chung > 0
