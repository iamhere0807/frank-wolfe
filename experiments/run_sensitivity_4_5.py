"""Khảo sát độ nhạy tham số K và delta của Thuật toán 2 trên Ví dụ 4.5 (n = 100).

Chương trình thực hiện hai khảo sát trên Ví dụ 4.5 (n = 100, dung sai = 1e-5, gamma = 1.0):
    1. Khảo sát số bước vòng lặp trong K thuộc {1, 3, 5, 10} (giữ tau = 0.9, delta = 1e-3),
       so sánh với Thuật toán 1 và lưu biểu đồ vào results/example_4_5_sensitivity_K.png.
    2. Khảo sát ngưỡng cải thiện thẳng hàng delta thuộc {1e-1, 1e-2, 1e-3, 1e-4}
       (giữ K = 5, tau = 0.9) để minh họa rõ độ nhạy của tham số delta.
"""

from pathlib import Path
import sys

THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.direction_enhanced_fw import thuat_toan_frank_wolfe_tang_cuong_huong
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_5 import lay_du_lieu_vi_du_4_5
from src.utils.plotting import ve_so_sanh_theo_buoc_lap


def main():
    """Chạy khảo sát tham số K và delta trên Ví dụ 4.5 (n = 100) và lưu biểu đồ khảo sát K."""
    n = 100
    gamma = 1.0
    tau = 0.9
    dung_sai = 1e-5
    so_buoc_toi_da = 50000

    bai_toan = lay_du_lieu_vi_du_4_5(n=n)

    # Chạy Thuật toán 1 làm mốc so sánh
    kq_tt1 = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        gamma=gamma,
        so_buoc_toi_da=so_buoc_toi_da,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
        luu_quy_dao=False,
    )

    # =========================================================================
    # PHẦN 1: KHẢO SÁT THAM SỐ K thuộc {1, 3, 5, 10} (giữ tau = 0.9, delta = 1e-3)
    # =========================================================================
    print("=" * 84)
    print("KHẢO SÁT 1 — ẢNH HƯỞNG CỦA THAM SỐ K (Ví dụ 4.5, n = 100, tau = 0.9, delta = 1e-3)")
    print("=" * 84)
    print(
        f"{'Cấu hình':<28} | {'Số bước lặp':>12} | "
        f"{'Sai số cuối':>13} | {'Thời gian (s)':>14}"
    )
    print("-" * 84)
    print(
        f"{'Thuật toán 1 (mốc)':<28} | {kq_tt1['so_buoc_lap']:>12d} | "
        f"{kq_tt1['sai_so_cuoi']:>13.4e} | {kq_tt1['thoi_gian_cpu']:>14.4f}"
    )

    du_lieu_ve_K = [
        {
            "nhan": f"Thuật toán 1 ({kq_tt1['so_buoc_lap']} bước)",
            "sai_so": kq_tt1["sai_so"],
            "mau": "black",
            "kieu_duong": "-",
        }
    ]
    mau_K = ["tab:purple", "tab:green", "tab:red", "tab:blue"]
    kieu_K = [":", "-.", "--", "-"]

    cac_gia_tri_K = [1, 3, 5, 10]
    for chi_so, K in enumerate(cac_gia_tri_K):
        kq = thuat_toan_frank_wolfe_tang_cuong_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            K=K,
            tau=tau,
            delta=1e-3,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )
        ten = f"Thuật toán 2 (K = {K})"
        print(
            f"{ten:<28} | {kq['so_buoc_lap']:>12d} | "
            f"{kq['sai_so_cuoi']:>13.4e} | {kq['thoi_gian_cpu']:>14.4f}"
        )
        du_lieu_ve_K.append(
            {
                "nhan": f"Thuật toán 2, K = {K} ({kq['so_buoc_lap']} bước)",
                "sai_so": kq["sai_so"],
                "mau": mau_K[chi_so],
                "kieu_duong": kieu_K[chi_so],
            }
        )
    print("=" * 84)

    # Lưu biểu đồ khảo sát K
    duong_dan_hinh_K = ve_so_sanh_theo_buoc_lap(
        danh_sach_ket_qua=du_lieu_ve_K,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.5 (n = 100): Khảo sát ảnh hưởng của số bước trong K (delta = 1e-3)",
        duong_dan_luu=THU_MUC_GOC / "results" / "example_4_5_sensitivity_K.png",
        dung_log_tu_nhien=False,
    )
    print(f"Biểu đồ khảo sát K đã lưu : {duong_dan_hinh_K}")
    print()

    # =========================================================================
    # PHẦN 2: KHẢO SÁT THAM SỐ delta thuộc {1e-1, 1e-2, 1e-3, 1e-4} (giữ K = 5, tau = 0.9)
    # =========================================================================
    print("=" * 84)
    print("KHẢO SÁT 2 — ĐỘ NHẠY CỦA THAM SỐ DELTA (Ví dụ 4.5, n = 100, K = 5, tau = 0.9)")
    print("=" * 84)
    print(
        f"{'Cấu hình':<28} | {'Số bước lặp':>12} | "
        f"{'Sai số cuối':>13} | {'Thời gian (s)':>14}"
    )
    print("-" * 84)

    cac_gia_tri_delta = [1e-1, 1e-2, 1e-3, 1e-4]
    for delta in cac_gia_tri_delta:
        kq = thuat_toan_frank_wolfe_tang_cuong_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            K=5,
            tau=tau,
            delta=delta,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )
        ten = f"Thuật toán 2 (delta = {delta:.0e})"
        print(
            f"{ten:<28} | {kq['so_buoc_lap']:>12d} | "
            f"{kq['sai_so_cuoi']:>13.4e} | {kq['thoi_gian_cpu']:>14.4f}"
        )
    print("=" * 84)


if __name__ == "__main__":
    main()
