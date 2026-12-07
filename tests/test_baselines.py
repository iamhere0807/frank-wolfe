"""Các bài kiểm chứng số (pytest) cho 4 thuật toán so sánh trong src/algorithms/baselines/."""

from pathlib import Path
import sys

import numpy as np

# Đảm bảo import được gói src khi chạy pytest trực tiếp
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.baselines.extragradient import thuat_toan_extragradient
from src.algorithms.baselines.inertial_subgradient_eg import (
    phep_chieu_nua_khong_gian,
    thuat_toan_yan_subgradient_eg,
)
from src.algorithms.baselines.inertial_tseng_eg import thuat_toan_yan_tseng_eg
from src.algorithms.baselines.konnov_cg import thuat_toan_konnov_cg
from src.problems.example_4_2 import lay_du_lieu_vi_du_4_2
from src.problems.example_4_4 import lay_du_lieu_vi_du_4_4
from src.problems.example_4_5 import lay_du_lieu_vi_du_4_5


def test_phep_chieu_nua_khong_gian_T_k():
    """Kiểm chứng số công thức chiếu Euclid đóng O(n) lên nửa không gian T_k."""
    phap_tuyen = np.array([1.0, 2.0, -1.0])
    diem_bien = np.array([0.5, 0.0, 0.5])

    # Điểm đã nằm trong T_k: giữ nguyên
    x_trong = np.array([0.0, -1.0, 1.0])
    assert float(np.dot(phap_tuyen, x_trong - diem_bien)) <= 0.0
    np.testing.assert_allclose(phep_chieu_nua_khong_gian(x_trong, phap_tuyen, diem_bien), x_trong)

    # Điểm nằm ngoài T_k: chiếu về đúng siêu phẳng biên <phap_tuyen, z - diem_bien> = 0
    x_ngoai = np.array([3.0, 4.0, -2.0])
    p = phep_chieu_nua_khong_gian(x_ngoai, phap_tuyen, diem_bien)
    assert abs(float(np.dot(phap_tuyen, p - diem_bien))) <= 1e-12


def test_bon_thuat_toan_so_sanh_tren_vi_du_4_2_chieu_nho():
    """Kiểm chứng số: cả 4 thuật toán so sánh đều hội tụ về u* trên Ví dụ 4.2 (n = 10)."""
    bt = lay_du_lieu_vi_du_4_2(n=10)
    dung_sai = 1e-5

    kq_eg = thuat_toan_extragradient(
        bai_toan=bt, u0=bt["u0"], alpha=0.18, so_buoc_toi_da=500, dung_sai=dung_sai, u_star=bt["u_star"]
    )
    kq_konnov = thuat_toan_konnov_cg(
        bai_toan=bt, u0=bt["u0"], alpha=0.5, beta=0.5, theta_tilde=1.0, gamma=1.0,
        so_buoc_toi_da=500, dung_sai=dung_sai, u_star=bt["u_star"]
    )
    kq_yan1 = thuat_toan_yan_subgradient_eg(
        bai_toan=bt, u0=bt["u0"], tau=0.2, l=0.7, mu=0.91, theta_bar=0.6, he_so_rho=20.0,
        so_buoc_toi_da=5000, dung_sai=1e-3, u_star=bt["u_star"]
    )
    kq_yan2 = thuat_toan_yan_tseng_eg(
        bai_toan=bt, u0=bt["u0"], tau=0.2, l=0.1, mu=0.70, theta_bar=0.6, he_so_rho=20.0,
        so_buoc_toi_da=10000, dung_sai=1e-3, u_star=bt["u_star"]
    )

    assert kq_eg["hoi_tu"] is True and kq_eg["sai_so_cuoi"] <= dung_sai
    assert kq_konnov["hoi_tu"] is True and kq_konnov["sai_so_cuoi"] <= dung_sai
    assert kq_yan1["hoi_tu"] is True and kq_yan1["sai_so_cuoi"] <= 1e-3
    assert kq_yan2["hoi_tu"] is True and kq_yan2["sai_so_cuoi"] <= 1e-3

    # Xác nhận đồng nhất khóa kết quả và độ dài lịch sử thời gian
    for kq in [kq_eg, kq_konnov, kq_yan1, kq_yan2]:
        assert len(kq["thoi_gian_lich_su"]) == kq["so_buoc_lap"] + 1
        assert len(kq["sai_so"]) == kq["so_buoc_lap"] + 1
        assert kq["thoi_gian_cpu"] >= 0.0


def test_bon_thuat_toan_so_sanh_tren_vi_du_4_4_chieu_nho():
    """Kiểm chứng số: cả 4 thuật toán so sánh đều hội tụ về u* = 0 trên Ví dụ 4.4 (n = 10)."""
    bt = lay_du_lieu_vi_du_4_4(n=10, seed=42)

    kq_eg = thuat_toan_extragradient(
        bai_toan=bt, u0=bt["u0"], alpha=0.1, so_buoc_toi_da=10000, dung_sai=1e-4, u_star=bt["u_star"]
    )
    kq_konnov = thuat_toan_konnov_cg(
        bai_toan=bt, u0=bt["u0"], so_buoc_toi_da=10000, dung_sai=1e-4, u_star=bt["u_star"]
    )
    kq_yan1 = thuat_toan_yan_subgradient_eg(
        bai_toan=bt, u0=bt["u0"], tau=0.2, l=0.7, mu=0.91, theta_bar=0.6, he_so_rho=20.0,
        so_buoc_toi_da=10000, dung_sai=1e-4, u_star=bt["u_star"]
    )
    kq_yan2 = thuat_toan_yan_tseng_eg(
        bai_toan=bt, u0=bt["u0"], tau=0.2, l=0.1, mu=0.70, theta_bar=0.6, he_so_rho=20.0,
        so_buoc_toi_da=30000, dung_sai=1e-4, u_star=bt["u_star"]
    )

    assert kq_eg["hoi_tu"] is True and kq_eg["sai_so_cuoi"] <= 1e-4
    assert kq_konnov["hoi_tu"] is True and kq_konnov["sai_so_cuoi"] <= 1e-4
    assert kq_yan1["hoi_tu"] is True and kq_yan1["sai_so_cuoi"] <= 1e-4
    assert kq_yan2["hoi_tu"] is True and kq_yan2["sai_so_cuoi"] <= 1e-4


def test_bon_thuat_toan_so_sanh_tren_vi_du_4_5_chieu_nho():
    """Kiểm chứng số: cả 4 thuật toán so sánh đều hội tụ về u* trên đơn hình Ví dụ 4.5 (n = 10)."""
    bt = lay_du_lieu_vi_du_4_5(n=10)

    kq_eg = thuat_toan_extragradient(
        bai_toan=bt, u0=bt["u0"], alpha=0.05, so_buoc_toi_da=5000, dung_sai=1e-4, u_star=bt["u_star"]
    )
    kq_konnov = thuat_toan_konnov_cg(
        bai_toan=bt, u0=bt["u0"], so_buoc_toi_da=10000, dung_sai=1e-4, u_star=bt["u_star"]
    )
    kq_yan1 = thuat_toan_yan_subgradient_eg(
        bai_toan=bt, u0=bt["u0"], tau=0.2, l=0.7, mu=0.91, theta_bar=0.6, he_so_rho=15.0,
        so_buoc_toi_da=10000, dung_sai=1e-3, u_star=bt["u_star"]
    )
    kq_yan2 = thuat_toan_yan_tseng_eg(
        bai_toan=bt, u0=bt["u0"], tau=0.2, l=0.1, mu=0.70, theta_bar=0.6, he_so_rho=20.0,
        so_buoc_toi_da=15000, dung_sai=1e-3, u_star=bt["u_star"]
    )

    assert kq_eg["hoi_tu"] is True and kq_eg["sai_so_cuoi"] <= 1e-4
    assert kq_konnov["hoi_tu"] is True and kq_konnov["sai_so_cuoi"] <= 1e-4
    assert kq_yan1["hoi_tu"] is True and kq_yan1["sai_so_cuoi"] <= 1e-3
    assert kq_yan2["hoi_tu"] is True and kq_yan2["sai_so_cuoi"] <= 1e-3
