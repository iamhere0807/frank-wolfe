"""Chạy thực nghiệm đầy đủ Ví dụ 4.3: Thuật toán 1 vs Thuật toán 2 vs Konnov (2001).

Tái lập Mục 4, Ví dụ 4.3 (Bảng 2, Hình 4 và Hình 5) của bài báo:
    - Số chiều n = 1000, seed cố định = 42, dung sai = 1e-5 (khớp Bảng 2 và Hình 4, 5)
    - Thuật toán 1: gamma = 1.0
    - Thuật toán 2: gamma = 1.0, K = 5, tau = 0.9, delta = 1e-3
    - Konnov (2001): T_k == 0, alpha = 0.5, beta = 0.5, theta_tilde = 1.0, gamma = 1.0
    - Tùy chọn dòng lệnh: truyền thêm --bo-qua-konnov nếu muốn chạy nhanh bỏ qua Konnov.
    - Lưu Hình 4 (theo bước lặp) và Hình 5 (theo thời gian) ở thang log tự nhiên vào results/.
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

from src.algorithms.baselines.konnov_cg import thuat_toan_konnov_cg
from src.algorithms.direction_enhanced_fw import thuat_toan_frank_wolfe_tang_cuong_huong
from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_3 import lay_du_lieu_vi_du_4_3
from src.utils.plotting import ve_so_sanh_theo_buoc_lap, ve_so_sanh_theo_thoi_gian


def main():
    """Chạy Ví dụ 4.3 (n = 1000), in bảng kết quả tiếng Việt và lưu Hình 4, Hình 5."""
    bo_qua_konnov = "--bo-qua-konnov" in sys.argv

    n = 1000
    seed = 42
    gamma = 1.0
    K = 5
    tau = 0.9
    delta = 1e-3
    dung_sai = 1e-5
    so_buoc_toi_da = 500000

    print(f"Đang khởi tạo dữ liệu Ví dụ 4.3 (n = {n}, seed = {seed})...")
    bai_toan = lay_du_lieu_vi_du_4_3(n=n, seed=seed)

    # 1. Chạy Thuật toán 1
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

    # 2. Chạy Thuật toán 2
    print("Đang chạy Thuật toán 2...")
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

    # 3. Chạy Konnov (2001) (mặc định có chạy, trừ khi người dùng truyền --bo-qua-konnov)
    kq_konnov = None
    if not bo_qua_konnov:
        print("Đang chạy Konnov (2001) (có tìm kiếm Armijo nên tốn thời gian hơn)...")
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
            in_tien_do=20000,
        )

    print("=" * 84)
    print("KẾT QUẢ THỰC NGHIỆM — VÍ DỤ 4.3 (n = 1000) — SO SÁNH CÁC THUẬT TOÁN")
    print(
        f"Tham số: seed = {seed}, L = {bai_toan['L']:.1f}, gamma = {gamma}, "
        f"dung sai = {dung_sai:.0e} | TT2: K = {K}, tau = {tau}, delta = {delta:.0e}"
    )
    print("=" * 84)
    print(
        f"{'Thuật toán':<18} | {'Số bước lặp':>12} | "
        f"{'Thời gian (s)':>14} | {'Sai số cuối':>13} | {'Trạng thái':<11}"
    )
    print("-" * 84)

    cac_dong = [("Thuật toán 1", kq1), ("Thuật toán 2", kq2)]
    if kq_konnov is not None:
        cac_dong.append(("Konnov (2001)", kq_konnov))

    for ten_tt, kq in cac_dong:
        trang_thai = "ĐÃ HỘI TỤ" if kq["hoi_tu"] else "CHƯA HỘI TỤ"
        print(
            f"{ten_tt:<18} | {kq['so_buoc_lap']:>12d} | "
            f"{kq['thoi_gian_cpu']:>14.4f} | {kq['sai_so_cuoi']:>13.4e} | {trang_thai:<11}"
        )
    print("=" * 84)

    # Chuẩn bị dữ liệu vẽ Hình 4 và Hình 5 (thang log tự nhiên giống bài báo)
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
    if kq_konnov is not None:
        du_lieu_ve.append(
            {
                "nhan": f"Konnov (2001) ({kq_konnov['so_buoc_lap']} bước)",
                "sai_so": kq_konnov["sai_so"],
                "thoi_gian_lich_su": kq_konnov["thoi_gian_lich_su"],
                "mau": "tab:green",
                "kieu_duong": "-.",
            }
        )

    duong_dan_buoc = ve_so_sanh_theo_buoc_lap(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.3 (n = 1000): So sánh sai số theo số bước lặp",
        duong_dan_luu=thu_muc_ket_qua / "example_4_3_n1000_iter.png",
        dung_log_tu_nhien=True,
    )
    duong_dan_thoi_gian = ve_so_sanh_theo_thoi_gian(
        danh_sach_ket_qua=du_lieu_ve,
        dung_sai=dung_sai,
        tieu_de="Ví dụ 4.3 (n = 1000): So sánh sai số theo thời gian thực",
        duong_dan_luu=thu_muc_ket_qua / "example_4_3_n1000_time.png",
        dung_log_tu_nhien=True,
    )

    print(f"Hình 4 (theo số bước lặp) đã lưu : {duong_dan_buoc}")
    print(f"Hình 5 (theo thời gian) đã lưu   : {duong_dan_thoi_gian}")


if __name__ == "__main__":
    main()
