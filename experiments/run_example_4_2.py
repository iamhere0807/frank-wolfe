"""Chạy thực nghiệm Ví dụ 4.2 bằng Thuật toán 1 (Frank-Wolfe một hướng).

Chương trình tái lập phần Thuật toán 1 trong Mục 4, Ví dụ 4.2 của bài báo:
    - Chạy với các số chiều n thuộc {100, 200, 500, 1000}
    - Tham số: gamma = 1.0, dung sai = 1e-6, luu_quy_dao = False
    - In bảng kết quả tiếng Việt (số bước lặp, thời gian CPU, sai số cuối)
    - Lưu 2 biểu đồ hội tụ cho n = 500 vào thư mục results/:
        + results/example_4_2_n500_iter.png (sai số theo số bước lặp)
        + results/example_4_2_n500_time.png (sai số theo thời gian CPU)
"""

from pathlib import Path
import sys

# Thêm thư mục gốc của project vào sys.path để chạy trực tiếp được bằng lệnh:
#     python experiments/run_example_4_2.py
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_2 import lay_du_lieu_vi_du_4_2
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy Ví dụ 4.2 cho nhiều số chiều, in bảng kết quả và lưu đồ thị cho n = 500."""
    cac_so_chieu = [100, 200, 500, 1000]
    gamma = 1.0
    dung_sai = 1e-6
    so_buoc_toi_da = 10000

    print("=" * 78)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.2 — THUẬT TOÁN 1 (FRANK-WOLFE MỘT HƯỚNG)")
    print(f"Tham số: gamma = {gamma}, dung sai = {dung_sai:.0e}")
    print("=" * 78)
    print(
        f"{'Số chiều n':>10} | {'Số bước lặp':>12} | "
        f"{'Thời gian CPU (s)':>17} | {'Sai số cuối':>14} | {'Trạng thái':<12}"
    )
    print("-" * 78)

    ket_qua_n500 = None

    for n in cac_so_chieu:
        bai_toan = lay_du_lieu_vi_du_4_2(n=n)
        ket_qua = thuat_toan_frank_wolfe_mot_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )

        trang_thai = "ĐÃ HỘI TỤ" if ket_qua["hoi_tu"] else "CHƯA HỘI TỤ"
        print(
            f"{n:>10d} | {ket_qua['so_buoc_lap']:>12d} | "
            f"{ket_qua['thoi_gian_cpu']:>17.6f} | {ket_qua['sai_so_cuoi']:>14.4e} | {trang_thai:<12}"
        )

        if n == 500:
            ket_qua_n500 = ket_qua

    print("=" * 78)

    # Vẽ và lưu 2 biểu đồ hội tụ cho trường hợp n = 500
    thu_muc_ket_qua = THU_MUC_GOC / "results"
    du_lieu_ve = [
        {
            "nhan": f"Thuật toán 1 ({ket_qua_n500['so_buoc_lap']} bước)",
            "sai_so": ket_qua_n500["sai_so"],
            "thoi_gian_lich_su": ket_qua_n500["thoi_gian_lich_su"],
            "mau": "tab:blue",
            "kieu_duong": "-",
        }
    ]

    duong_dan_buoc = ve_so_sanh_theo_buoc_lap(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.2 (n = 500): Sai số theo số bước lặp — Thuật toán 1",
        duong_dan_luu=thu_muc_ket_qua / "example_4_2_n500_iter.png",
        dung_log_tu_nhien=False,
    )
    duong_dan_thoi_gian = ve_so_sanh_theo_thoi_gian(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.2 (n = 500): Sai số theo thời gian CPU — Thuật toán 1",
        duong_dan_luu=thu_muc_ket_qua / "example_4_2_n500_time.png",
        dung_log_tu_nhien=False,
    )

    print(f"Biểu đồ theo số bước lặp (n=500) đã lưu : {duong_dan_buoc}")
    print(f"Biểu đồ theo thời gian (n=500) đã lưu   : {duong_dan_thoi_gian}")


if __name__ == "__main__":
    main()
