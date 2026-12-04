"""Chạy thực nghiệm so sánh Thuật toán 1 và Thuật toán 2 trên Ví dụ 4.5.

Chương trình tái lập phần so sánh giữa Thuật toán 1 và Thuật toán 2 trong
Mục 4, Ví dụ 4.5 của bài báo (trên miền đơn hình co giãn):
    - Thuật toán 1: gamma = 1.0
    - Thuật toán 2: gamma = 1.0, K = 5, tau = 0.9, delta = 1e-3
    - Dung sai dừng tham chiếu: ||u_k - u*||_2 <= 1e-5, luu_quy_dao = False
    - Mặc định chạy các số chiều n thuộc {100, 200, 500} để chạy nhanh.
    - Nếu truyền thêm tham số dòng lệnh --chay-1500 thì sẽ chạy thêm n = 1500:
          python experiments/run_example_4_5.py --chay-1500
    - Lưu 2 biểu đồ so sánh cho n = 100 vào thư mục results/:
        + results/example_4_5_n100_iter.png (sai số theo số bước lặp)
        + results/example_4_5_n100_time.png (sai số theo thời gian CPU)
"""

from pathlib import Path
import sys

# Thêm thư mục gốc của project vào sys.path để chạy trực tiếp được bằng lệnh:
#     python experiments/run_example_4_5.py
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.direction_enhanced_fw import thuat_toan_frank_wolfe_tang_cuong_huong
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_5 import lay_du_lieu_vi_du_4_5
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy Ví dụ 4.5, in bảng so sánh Thuật toán 1 vs Thuật toán 2 và lưu đồ thị cho n = 100."""
    # Kiểm tra tham số dòng lệnh đơn giản để tùy chọn chạy thêm n = 1500
    cac_so_chieu = [100, 200, 500]
    if "--chay-1500" in sys.argv:
        cac_so_chieu.append(1500)

    gamma = 1.0
    K = 5
    tau = 0.9
    delta = 1e-3
    dung_sai = 1e-5
    so_buoc_toi_da = 1000000

    print("=" * 88)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.5 (ĐƠN HÌNH CO GIÃN) — THUẬT TOÁN 1 VS THUẬT TOÁN 2")
    print(
        f"Tham số: gamma = {gamma}, dung sai = {dung_sai:.0e} | "
        f"Thuật toán 2: K = {K}, tau = {tau}, delta = {delta:.0e}"
    )
    print("=" * 88)
    print(
        f"{'n':>6} | {'Thuật toán':<14} | {'Số bước lặp':>12} | "
        f"{'Sai số cuối':>13} | {'Thời gian CPU (s)':>17} | {'Trạng thái':<11}"
    )
    print("-" * 88)

    ket_qua_1_n100 = None
    ket_qua_2_n100 = None

    for n in cac_so_chieu:
        bai_toan = lay_du_lieu_vi_du_4_5(n=n)

        # Chạy Thuật toán 1 (Frank-Wolfe một hướng)
        kq1 = thuat_toan_frank_wolfe_mot_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )
        trang_thai_1 = "ĐÃ HỘI TỤ" if kq1["hoi_tu"] else "CHƯA HỘI TỤ"
        print(
            f"{n:>6d} | {'Thuật toán 1':<14} | {kq1['so_buoc_lap']:>12d} | "
            f"{kq1['sai_so_cuoi']:>13.4e} | {kq1['thoi_gian_cpu']:>17.4f} | {trang_thai_1:<11}"
        )

        # Chạy Thuật toán 2 (Frank-Wolfe tăng cường hướng)
        kq2 = thuat_toan_frank_wolfe_tang_cuong_huong(
            bai_toan=bai_toan,
            u0=bai_toan["u0"],
            gamma=gamma,
            K=K,
            tau=tau,
            delta=delta,
            so_buoc_toi_da=so_buoc_toi_da,
            dung_sai=dung_sai,
            u_star=bai_toan["u_star"],
            luu_quy_dao=False,
        )
        trang_thai_2 = "ĐÃ HỘI TỤ" if kq2["hoi_tu"] else "CHƯA HỘI TỤ"
        print(
            f"{n:>6d} | {'Thuật toán 2':<14} | {kq2['so_buoc_lap']:>12d} | "
            f"{kq2['sai_so_cuoi']:>13.4e} | {kq2['thoi_gian_cpu']:>17.4f} | {trang_thai_2:<11}"
        )
        print("-" * 88)

        if n == 100:
            ket_qua_1_n100 = kq1
            ket_qua_2_n100 = kq2

    # Vẽ và lưu 2 biểu đồ so sánh cho n = 100
    thu_muc_ket_qua = THU_MUC_GOC / "results"
    du_lieu_ve = [
        {
            "nhan": f"Thuật toán 1 ({ket_qua_1_n100['so_buoc_lap']} bước)",
            "sai_so": ket_qua_1_n100["sai_so"],
            "thoi_gian_lich_su": ket_qua_1_n100["thoi_gian_lich_su"],
            "mau": "tab:blue",
            "kieu_duong": "-",
        },
        {
            "nhan": f"Thuật toán 2 ({ket_qua_2_n100['so_buoc_lap']} bước)",
            "sai_so": ket_qua_2_n100["sai_so"],
            "thoi_gian_lich_su": ket_qua_2_n100["thoi_gian_lich_su"],
            "mau": "tab:red",
            "kieu_duong": "--",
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
        tieu_de="Ví dụ 4.5 (n = 100): So sánh sai số theo thời gian CPU",
        duong_dan_luu=thu_muc_ket_qua / "example_4_5_n100_time.png",
        dung_log_tu_nhien=False,
    )

    print(f"Biểu đồ theo số bước lặp (n=100) đã lưu : {duong_dan_buoc}")
    print(f"Biểu đồ theo thời gian (n=100) đã lưu   : {duong_dan_thoi_gian}")
    if 1500 not in cac_so_chieu:
        print("Ghi chú: Để chạy thêm chiều lớn n = 1500, hãy thêm cờ --chay-1500.")


if __name__ == "__main__":
    main()
