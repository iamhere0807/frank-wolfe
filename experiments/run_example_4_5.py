"""Chạy thực nghiệm đầy đủ Ví dụ 4.5: Thuật toán 1, Thuật toán 2, Yan 3.1 và Yan 3.2.

Tái lập Mục 4, Ví dụ 4.5 (Bảng 4, Hình 8 và Hình 9 — miền đơn hình co giãn) của bài báo:
    - Thuật toán 1: gamma = 1.0
    - Thuật toán 2: gamma = 1.0, K = 5, tau = 0.9, delta = 1e-3
    - Yan Alg. 3.1 (Inertial Subgradient EG): tau = 0.2, l = 0.7, mu = 0.91, theta_bar = 0.6, rho_k = 1/(15k+5)
    - Yan Alg. 3.2 (Inertial Tseng's EG):     tau = 0.2, l = 0.1, mu = 0.70, theta_bar = 0.6, rho_k = 1/(20k+5)
    - Dung sai dừng: ||u_k - u*||_2 <= 1e-5, luu_quy_dao = False.
    - Giới hạn số bước lặp cho 2 thuật toán Yan theo đúng Bảng 4:
      100000 (n = 100, 200), 400000 (n = 500), 1000000 (n = 1500).
    - Mặc định chạy n thuộc {100, 200, 500}; thêm cờ --chay-1500 để chạy thêm n = 1500.
    - Lưu Hình 8 (theo bước lặp) và Hình 9 (theo thời gian) cho n = 100 vào results/.
"""

from pathlib import Path
import sys

THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.baselines.inertial_subgradient_eg import thuat_toan_yan_subgradient_eg
from src.algorithms.baselines.inertial_tseng_eg import thuat_toan_yan_tseng_eg
from src.algorithms.direction_enhanced_fw import thuat_toan_frank_wolfe_tang_cuong_huong
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_5 import lay_du_lieu_vi_du_4_5
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy đầy đủ 4 thuật toán cho Ví dụ 4.5, in bảng kết quả và lưu Hình 8, Hình 9 (n = 100)."""
    cac_so_chieu = [100, 200, 500]
    if "--chay-1500" in sys.argv:
        cac_so_chieu.append(1500)

    gamma = 1.0
    K = 5
    tau_fw = 0.9
    delta = 1e-3
    dung_sai = 1e-5
    so_buoc_toi_da_fw = 1000000

    # Số bước lặp tối đa của 2 thuật toán Yan khớp đúng Bảng 4 trong bài báo
    gioi_han_buoc_yan = {
        100: 100000,
        200: 100000,
        500: 400000,
        1500: 1000000,
    }

    print("=" * 94)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.5 (ĐƠN HÌNH CO GIÃN) — SO SÁNH 4 THUẬT TOÁN")
    print(
        f"Tham số: dung sai = {dung_sai:.0e}, gamma = {gamma} | "
        f"TT2: K = {K}, tau = {tau_fw}, delta = {delta:.0e}"
    )
    print("=" * 94)
    print(
        f"{'n':>6} | {'Thuật toán':<24} | {'Số bước lặp':>12} | "
        f"{'Sai số cuối':>13} | {'Thời gian (s)':>14} | {'Trạng thái':<11}"
    )
    print("-" * 94)

    kq_n100_tt1 = None
    kq_n100_tt2 = None
    kq_n100_yan1 = None
    kq_n100_yan2 = None

    for n in cac_so_chieu:
        bai_toan = lay_du_lieu_vi_du_4_5(n=n)
        max_yan = gioi_han_buoc_yan.get(n, 100000)

        # 1. Thuật toán 1
        kq1 = thuat_toan_frank_wolfe_mot_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            so_buoc_toi_da=so_buoc_toi_da_fw,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )

        # 2. Thuật toán 2
        kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            K=K,
            tau=tau_fw,
            delta=delta,
            so_buoc_toi_da=so_buoc_toi_da_fw,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )

        # 3. Yan Alg. 3.1 (Inertial Subgradient EG, rho_k = 1 / (15k + 5))
        print(f"Đang chạy Yan Alg. 3.1 trên Ví dụ 4.5 (n = {n}, tối đa {max_yan} bước)...")
        kq_yan1 = thuat_toan_yan_subgradient_eg(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            tau=0.2,
            l=0.7,
            mu=0.91,
            theta_bar=0.6,
            he_so_rho=15.0,
            so_buoc_toi_da=max_yan,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
            in_tien_do=20000,
        )

        # 4. Yan Alg. 3.2 (Inertial Tseng's EG, rho_k = 1 / (20k + 5))
        print(f"Đang chạy Yan Alg. 3.2 trên Ví dụ 4.5 (n = {n}, tối đa {max_yan} bước)...")
        kq_yan2 = thuat_toan_yan_tseng_eg(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            tau=0.2,
            l=0.1,
            mu=0.70,
            theta_bar=0.6,
            he_so_rho=20.0,
            so_buoc_toi_da=max_yan,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
            in_tien_do=20000,
        )

        cac_dong = [
            ("Thuật toán 1", kq1),
            ("Thuật toán 2", kq2),
            ("Yan Alg. 3.1 (Subgrad)", kq_yan1),
            ("Yan Alg. 3.2 (Tseng)", kq_yan2),
        ]
        for ten_tt, kq in cac_dong:
            trang_thai = "ĐÃ HỘI TỤ" if kq["hoi_tu"] else "HẾT BƯỚC"
            print(
                f"{n:>6d} | {ten_tt:<24} | {kq['so_buoc_lap']:>12d} | "
                f"{kq['sai_so_cuoi']:>13.4e} | {kq['thoi_gian_cpu']:>14.4f} | {trang_thai:<11}"
            )
        print("-" * 94)

        if n == 100:
            kq_n100_tt1 = kq1
            kq_n100_tt2 = kq2
            kq_n100_yan1 = kq_yan1
            kq_n100_yan2 = kq_yan2

    # Vẽ và lưu Hình 8 (theo bước lặp) và Hình 9 (theo thời gian) cho n = 100
    thu_muc_ket_qua = THU_MUC_GOC / "results"
    du_lieu_ve = [
        {
            "nhan": f"Thuật toán 1 ({kq_n100_tt1['so_buoc_lap']} bước)",
            "sai_so": kq_n100_tt1["sai_so"],
            "thoi_gian_lich_su": kq_n100_tt1["thoi_gian_lich_su"],
            "mau": "tab:blue",
            "kieu_duong": "-",
        },
        {
            "nhan": f"Thuật toán 2 ({kq_n100_tt2['so_buoc_lap']} bước)",
            "sai_so": kq_n100_tt2["sai_so"],
            "thoi_gian_lich_su": kq_n100_tt2["thoi_gian_lich_su"],
            "mau": "tab:red",
            "kieu_duong": "--",
        },
        {
            "nhan": f"Yan Alg. 3.1 ({kq_n100_yan1['so_buoc_lap']} bước)",
            "sai_so": kq_n100_yan1["sai_so"],
            "thoi_gian_lich_su": kq_n100_yan1["thoi_gian_lich_su"],
            "mau": "tab:green",
            "kieu_duong": "-.",
        },
        {
            "nhan": f"Yan Alg. 3.2 ({kq_n100_yan2['so_buoc_lap']} bước)",
            "sai_so": kq_n100_yan2["sai_so"],
            "thoi_gian_lich_su": kq_n100_yan2["thoi_gian_lich_su"],
            "mau": "tab:purple",
            "kieu_duong": ":",
        },
    ]

    duong_dan_buoc = ve_so_sanh_theo_buoc_lap(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.5 (n = 100): So sánh sai số theo số bước lặp",
        duong_dan_luu=thu_muc_ket_qua / "example_4_5_n100_iter.png",
        dung_log_tu_nhien=False,
    )
    duong_dan_thoi_gian = ve_so_sanh_theo_thoi_gian(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.5 (n = 100): So sánh sai số theo thời gian thực",
        duong_dan_luu=thu_muc_ket_qua / "example_4_5_n100_time.png",
        dung_log_tu_nhien=False,
    )

    print(f"Hình 8 (theo số bước lặp, n=100) đã lưu : {duong_dan_buoc}")
    print(f"Hình 9 (theo thời gian, n=100) đã lưu   : {duong_dan_thoi_gian}")
    if 1500 not in cac_so_chieu:
        print("Ghi chú: Để chạy thêm chiều lớn n = 1500, hãy thêm cờ --chay-1500.")


if __name__ == "__main__":
    main()
