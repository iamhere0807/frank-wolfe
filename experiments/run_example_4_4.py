"""Chạy thực nghiệm đầy đủ Ví dụ 4.4: Thuật toán 1, Thuật toán 2, Yan Alg. 3.1 và Yan Alg. 3.2.

Tái lập Mục 4, Ví dụ 4.4 (Bảng 3, Hình 6 và Hình 7 — bài toán giả đơn điệu) của bài báo:
    - Số chiều n = 1000, seed cố định = 42, dung sai = 1e-6, tối đa 500000 bước
    - Thuật toán 1: gamma = 1.0
    - Thuật toán 2: gamma = 1.0, K = 5, tau = 0.9, delta = 1e-3
    - Yan Alg. 3.1 (Inertial Subgradient EG): tau = 0.2, l = 0.7, mu = 0.91, theta_bar = 0.6, rho_k = 1/(20k+5)
    - Yan Alg. 3.2 (Inertial Tseng's EG):     tau = 0.2, l = 0.1, mu = 0.70, theta_bar = 0.6, rho_k = 1/(20k+5)
    - Lưu Hình 6 (theo bước lặp) và Hình 7 (theo thời gian) ở thang log tự nhiên vào results/.
"""

import os
from pathlib import Path
import sys

# Giới hạn BLAS chạy 1 luồng trước khi import NumPy để tránh chi phí đồng bộ luồng
# trên các phép tính vectơ cỡ n = 1000, giúp thời gian đo ổn định và chính xác hơn.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.baselines.inertial_subgradient_eg import thuat_toan_yan_subgradient_eg
from src.algorithms.baselines.inertial_tseng_eg import thuat_toan_yan_tseng_eg
from src.algorithms.direction_enhanced_fw import thuat_toan_frank_wolfe_tang_cuong_huong
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_4 import lay_du_lieu_vi_du_4_4
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy đầy đủ 4 thuật toán cho Ví dụ 4.4 (n = 1000), in bảng kết quả và lưu Hình 6, 7."""
    n = 1000
    seed = 42
    gamma = 1.0
    K = 5
    tau_fw = 0.9
    delta = 1e-3
    dung_sai = 1e-6
    so_buoc_toi_da = 500000

    print(f"Đang khởi tạo dữ liệu Ví dụ 4.4 (n = {n}, seed = {seed})...")
    bai_toan = lay_du_lieu_vi_du_4_4(n=n, seed=seed)

    # 1. Thuật toán 1
    print("Đang chạy Thuật toán 1...")
    kq1 = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        gamma=gamma,
        so_buoc_toi_da=so_buoc_toi_da,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
        luu_quy_dao=False,
    )

    # 2. Thuật toán 2
    print("Đang chạy Thuật toán 2...")
    kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        gamma=gamma,
        K=K,
        tau=tau_fw,
        delta=delta,
        so_buoc_toi_da=so_buoc_toi_da,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
        luu_quy_dao=False,
    )

    # 3. Thuật toán 3.1 của Yan (Inertial Subgradient EG)
    print("Đang chạy Thuật toán 3.1 của Yan (Inertial Subgradient EG)...")
    kq_yan1 = thuat_toan_yan_subgradient_eg(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        tau=0.2,
        l=0.7,
        mu=0.91,
        theta_bar=0.6,
        he_so_rho=20.0,
        so_buoc_toi_da=so_buoc_toi_da,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
        luu_quy_dao=False,
        in_tien_do=20000,
    )

    # 4. Thuật toán 3.2 của Yan (Inertial Tseng's EG)
    print("Đang chạy Thuật toán 3.2 của Yan (Inertial Tseng's EG)...")
    kq_yan2 = thuat_toan_yan_tseng_eg(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        tau=0.2,
        l=0.1,
        mu=0.70,
        theta_bar=0.6,
        he_so_rho=20.0,
        so_buoc_toi_da=so_buoc_toi_da,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
        luu_quy_dao=False,
        in_tien_do=20000,
    )

    print("=" * 88)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.4 (n = 1000) — SO SÁNH 4 THUẬT TOÁN")
    print(
        f"Tham số: seed = {seed}, L = {bai_toan['L']:.6f}, dung sai = {dung_sai:.0e} | "
        f"TT2: K = {K}, tau = {tau_fw}, delta = {delta:.0e}"
    )
    print("=" * 88)
    print(
        f"{'Thuật toán':<24} | {'Số bước lặp':>12} | "
        f"{'Thời gian (s)':>14} | {'Sai số cuối':>13} | {'Trạng thái':<11}"
    )
    print("-" * 88)

    cac_dong = [
        ("Thuật toán 1", kq1),
        ("Thuật toán 2", kq2),
        ("Yan Alg. 3.1 (Subgrad)", kq_yan1),
        ("Yan Alg. 3.2 (Tseng)", kq_yan2),
    ]
    for ten_tt, kq in cac_dong:
        trang_thai = "ĐÃ HỘI TỤ" if kq["hoi_tu"] else "CHƯA HỘI TỤ"
        print(
            f"{ten_tt:<24} | {kq['so_buoc_lap']:>12d} | "
            f"{kq['thoi_gian_cpu']:>14.4f} | {kq['sai_so_cuoi']:>13.4e} | {trang_thai:<11}"
        )
    print("=" * 88)

    # Vẽ và lưu Hình 6 và Hình 7 (thang log tự nhiên giống bài báo)
    thu_muc_ket_qua = THU_MUC_GOC / "results"
    du_lieu_ve = [
        {
            "nhan": f"Thuật toán 1 ({kq1['so_buoc_lap']} bước)",
            "sai_so": kq1["sai_so"],
            "thoi_gian_lich_su": kq1["thoi_gian_lich_su"],
            "mau": "tab:blue",
            "kieu_duong": "-",
        },
        {
            "nhan": f"Thuật toán 2 ({kq2['so_buoc_lap']} bước)",
            "sai_so": kq2["sai_so"],
            "thoi_gian_lich_su": kq2["thoi_gian_lich_su"],
            "mau": "tab:red",
            "kieu_duong": "--",
        },
        {
            "nhan": f"Yan Alg. 3.1 ({kq_yan1['so_buoc_lap']} bước)",
            "sai_so": kq_yan1["sai_so"],
            "thoi_gian_lich_su": kq_yan1["thoi_gian_lich_su"],
            "mau": "tab:green",
            "kieu_duong": "-.",
        },
        {
            "nhan": f"Yan Alg. 3.2 ({kq_yan2['so_buoc_lap']} bước)",
            "sai_so": kq_yan2["sai_so"],
            "thoi_gian_lich_su": kq_yan2["thoi_gian_lich_su"],
            "mau": "tab:purple",
            "kieu_duong": ":",
        },
    ]

    duong_dan_buoc = ve_so_sanh_theo_buoc_lap(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.4 (n = 1000): So sánh sai số theo số bước lặp",
        duong_dan_luu=thu_muc_ket_qua / "example_4_4_n1000_iter.png",
        dung_log_tu_nhien=True,
    )
    duong_dan_thoi_gian = ve_so_sanh_theo_thoi_gian(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.4 (n = 1000): So sánh sai số theo thời gian thực",
        duong_dan_luu=thu_muc_ket_qua / "example_4_4_n1000_time.png",
        dung_log_tu_nhien=True,
    )

    print(f"Hình 6 (theo số bước lặp) đã lưu : {duong_dan_buoc}")
    print(f"Hình 7 (theo thời gian) đã lưu   : {duong_dan_thoi_gian}")


if __name__ == "__main__":
    main()
