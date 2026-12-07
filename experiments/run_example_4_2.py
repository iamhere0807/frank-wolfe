"""Chạy thực nghiệm đầy đủ Ví dụ 4.2: Thuật toán 1 vs Konnov (2001) vs Extragradient.

Tái lập Mục 4, Ví dụ 4.2 (Bảng 1, Hình 2 và Hình 3) của bài báo:
    - Chạy trên các số chiều n thuộc {100, 200, 500, 1000}, dung sai 1e-6:
        + Thuật toán 1: gamma = 1.0
        + Konnov (2001): T_k == 0, alpha = 0.5, beta = 0.5, theta_tilde = 1.0, gamma = 1.0
        + Extragradient (Korpelevich): alpha = 0.18
    - In bảng kết quả tiếng Việt (số bước lặp, thời gian thực, sai số cuối)
    - Lưu Hình 2 (theo bước lặp) và Hình 3 (theo thời gian) cho n = 500 vào results/.
"""

from pathlib import Path
import sys

THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.baselines.extragradient import thuat_toan_extragradient
from src.algorithms.baselines.konnov_cg import thuat_toan_konnov_cg
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_2 import lay_du_lieu_vi_du_4_2
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy đầy đủ 3 thuật toán cho Ví dụ 4.2, in bảng kết quả và lưu Hình 2, Hình 3 (n = 500)."""
    cac_so_chieu = [100, 200, 500, 1000]
    dung_sai = 1e-6
    so_buoc_toi_da = 10000

    print("=" * 88)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.2 — THUẬT TOÁN 1 VS KONNOV (2001) VS EXTRAGRADIENT")
    print(f"Dung sai dừng: ||u_k - u*||_2 <= {dung_sai:.0e}")
    print("=" * 88)
    print(
        f"{'n':>6} | {'Thuật toán':<16} | {'Số bước lặp':>12} | "
        f"{'Thời gian (s)':>14} | {'Sai số cuối':>13} | {'Trạng thái':<11}"
    )
    print("-" * 88)

    kq_n500_tt1 = None
    kq_n500_konnov = None
    kq_n500_eg = None

    for n in cac_so_chieu:
        bai_toan = lay_du_lieu_vi_du_4_2(n=n)

        # 1. Thuật toán 1 (gamma = 1.0)
        kq1 = thuat_toan_frank_wolfe_mot_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=1.0,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )

        # 2. Konnov (2001) (alpha = 0.5, beta = 0.5, theta_tilde = 1.0, gamma = 1.0)
        kq_konnov = thuat_toan_konnov_cg(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            alpha=0.5,
            beta=0.5,
            theta_tilde=1.0,
            gamma=1.0,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )

        # 3. Extragradient (alpha = 0.18)
        kq_eg = thuat_toan_extragradient(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            alpha=0.18,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )

        cac_dong = [
            ("Thuật toán 1", kq1),
            ("Konnov (2001)", kq_konnov),
            ("Extragradient", kq_eg),
        ]
        for ten_tt, kq in cac_dong:
            trang_thai = "ĐÃ HỘI TỤ" if kq["hoi_tu"] else "CHƯA HỘI TỤ"
            print(
                f"{n:>6d} | {ten_tt:<16} | {kq['so_buoc_lap']:>12d} | "
                f"{kq['thoi_gian_cpu']:>14.6f} | {kq['sai_so_cuoi']:>13.4e} | {trang_thai:<11}"
            )
        print("-" * 88)

        if n == 500:
            kq_n500_tt1 = kq1
            kq_n500_konnov = kq_konnov
            kq_n500_eg = kq_eg

    # Vẽ và lưu Hình 2 (theo số bước lặp) và Hình 3 (theo thời gian) cho n = 500
    thu_muc_ket_qua = THU_MUC_GOC / "results"
    du_lieu_ve = [
        {
            "nhan": f"Thuật toán 1 ({kq_n500_tt1['so_buoc_lap']} bước)",
            "sai_so": kq_n500_tt1["sai_so"],
            "thoi_gian_lich_su": kq_n500_tt1["thoi_gian_lich_su"],
            "mau": "tab:blue",
            "kieu_duong": "-",
        },
        {
            "nhan": f"Konnov (2001) ({kq_n500_konnov['so_buoc_lap']} bước)",
            "sai_so": kq_n500_konnov["sai_so"],
            "thoi_gian_lich_su": kq_n500_konnov["thoi_gian_lich_su"],
            "mau": "tab:red",
            "kieu_duong": "--",
        },
        {
            "nhan": f"Extragradient ({kq_n500_eg['so_buoc_lap']} bước)",
            "sai_so": kq_n500_eg["sai_so"],
            "thoi_gian_lich_su": kq_n500_eg["thoi_gian_lich_su"],
            "mau": "tab:green",
            "kieu_duong": "-.",
        },
    ]

    duong_dan_buoc = ve_so_sanh_theo_buoc_lap(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.2 (n = 500): So sánh sai số theo số bước lặp",
        duong_dan_luu=thu_muc_ket_qua / "example_4_2_n500_iter.png",
        dung_log_tu_nhien=False,
    )
    duong_dan_thoi_gian = ve_so_sanh_theo_thoi_gian(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.2 (n = 500): So sánh sai số theo thời gian thực",
        duong_dan_luu=thu_muc_ket_qua / "example_4_2_n500_time.png",
        dung_log_tu_nhien=False,
    )

    print(f"Hình 2 (theo số bước lặp, n=500) đã lưu : {duong_dan_buoc}")
    print(f"Hình 3 (theo thời gian, n=500) đã lưu   : {duong_dan_thoi_gian}")


if __name__ == "__main__":
    main()
