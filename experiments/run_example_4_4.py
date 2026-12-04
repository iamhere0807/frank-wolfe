"""Chạy thực nghiệm so sánh Thuật toán 1 và Thuật toán 2 trên Ví dụ 4.4.

Chương trình tái lập phần so sánh giữa Thuật toán 1 và Thuật toán 2 trong
Mục 4, Ví dụ 4.4 (Bảng 3 và Hình 6, 7 của bài báo — bài toán giả đơn điệu):
    - Số chiều n = 1000, seed cố định = 42
    - Dung sai dừng tham chiếu: ||u_k - u*||_2 <= 1e-6 (khớp Bảng 3 và Hình 6, 7)
    - Số bước lặp tối đa: 500000, luu_quy_dao = False
    - Thuật toán 1: gamma = 1.0
    - Thuật toán 2: gamma = 1.0, K = 5, tau = 0.9, delta = 1e-3
    - Lưu 2 biểu đồ dùng log tự nhiên ln(||u_k - u*||_2) vào thư mục results/:
        + results/example_4_4_n1000_iter.png
        + results/example_4_4_n1000_time.png
"""

import os
from pathlib import Path
import sys

# Giới hạn BLAS chạy 1 luồng trước khi import NumPy để tránh chi phí đồng bộ luồng
# trên các phép tính vectơ cỡ n = 1000, giúp thời gian đo ổn định và chính xác hơn.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Thêm thư mục gốc của project vào sys.path để chạy trực tiếp được bằng lệnh:
#     python experiments/run_example_4_4.py
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.direction_enhanced_fw import thuat_toan_frank_wolfe_tang_cuong_huong
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_4 import lay_du_lieu_vi_du_4_4
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy Ví dụ 4.4 (n = 1000), in bảng so sánh tiếng Việt và lưu 2 đồ thị log tự nhiên."""
    n = 1000
    seed = 42
    gamma = 1.0
    K = 5
    tau = 0.9
    delta = 1e-3
    dung_sai = 1e-6
    so_buoc_toi_da = 500000

    print(f"Đang khởi tạo dữ liệu Ví dụ 4.4 (n = {n}, seed = {seed})...")
    bai_toan = lay_du_lieu_vi_du_4_4(n=n, seed=seed)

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

    trang_thai_1 = "ĐÃ HỘI TỤ" if kq1["hoi_tu"] else "CHƯA HỘI TỤ"
    trang_thai_2 = "ĐÃ HỘI TỤ" if kq2["hoi_tu"] else "CHƯA HỘI TỤ"

    print("=" * 84)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.4 (n = 1000) — THUẬT TOÁN 1 VS THUẬT TOÁN 2")
    print(
        f"Tham số: seed = {seed}, L = {bai_toan['L']:.6f}, gamma = {gamma}, "
        f"dung sai = {dung_sai:.0e} | TT2: K = {K}, tau = {tau}, delta = {delta:.0e}"
    )
    print("=" * 84)
    print(
        f"{'Thuật toán':<18} | {'Số bước lặp':>12} | "
        f"{'Thời gian CPU (s)':>17} | {'Sai số cuối':>13} | {'Trạng thái':<11}"
    )
    print("-" * 84)
    print(
        f"{'Thuật toán 1':<18} | {kq1['so_buoc_lap']:>12d} | "
        f"{kq1['thoi_gian_cpu']:>17.4f} | {kq1['sai_so_cuoi']:>13.4e} | {trang_thai_1:<11}"
    )
    print(
        f"{'Thuật toán 2':<18} | {kq2['so_buoc_lap']:>12d} | "
        f"{kq2['thoi_gian_cpu']:>17.4f} | {kq2['sai_so_cuoi']:>13.4e} | {trang_thai_2:<11}"
    )
    print("=" * 84)

    # Vẽ và lưu 2 biểu đồ dùng log tự nhiên ln(||u_k - u*||_2) giống Hình 6 và 7 của bài báo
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
        tieu_de="Ví dụ 4.4 (n = 1000): So sánh sai số theo thời gian CPU",
        duong_dan_luu=thu_muc_ket_qua / "example_4_4_n1000_time.png",
        dung_log_tu_nhien=True,
    )

    print(f"Biểu đồ theo số bước lặp đã lưu : {duong_dan_buoc}")
    print(f"Biểu đồ theo thời gian đã lưu   : {duong_dan_thoi_gian}")


if __name__ == "__main__":
    main()
