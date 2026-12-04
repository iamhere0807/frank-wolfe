"""Chạy thực nghiệm Ví dụ 4.1 bằng Thuật toán 1 (Frank-Wolfe một hướng).

Chương trình này tái lập chính xác Mục 4, Ví dụ 4.1 trong file docs/research_paper.pdf:
    - Tập chấp nhận được: U = [-1, 1]^2
    - Toán tử: G(u) = M @ u + q với M = [[1e-3, -40], [40, 1e-3]], q = [0, 0]
    - Điểm xuất phát: u0 = [0.95, 0.80]
    - Nghiệm chính xác: u* = [0, 0]
    - Hằng số Lipschitz: L = ||M||_2
    - Tham số nới lỏng: gamma_k = 1.0
    - Tiêu chuẩn dừng của ví dụ: ||u_k - u*||_2 <= 1e-9 (tối đa 400 bước lặp)

Sau khi chạy, chương trình in bảng tóm tắt kết quả bằng tiếng Việt ra Terminal
và lưu 2 biểu đồ vào thư mục results/.
"""

from pathlib import Path
import sys

# Thêm thư mục gốc của project vào sys.path để chạy được trực tiếp bằng lệnh:
#     python experiments/run_example_4_1.py
THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

from src.algorithms.one_direction_fw import thuat_toan_frank_wolfe_mot_huong
from src.problems.example_4_1 import lay_du_lieu_vi_du_4_1
from src.utils.plotting import ve_quy_dao_2d, ve_sai_so_hoi_tu


def main():
    """Chạy Ví dụ 4.1, kiểm tra tính chấp nhận được, in kết quả và lưu biểu đồ."""
    # Bước 1: Lấy dữ liệu bài toán kiểm thử Ví dụ 4.1
    bai_toan = lay_du_lieu_vi_du_4_1()

    # Các tham số thực nghiệm đúng theo Mục 4, Ví dụ 4.1 của bài báo
    gamma_k = 1.0
    dung_sai = 1e-9
    so_buoc_toi_da = 400

    # Bước 2: Chạy Thuật toán 1 (truyền u_star để áp dụng tiêu chuẩn dừng của Ví dụ 4.1)
    ket_qua = thuat_toan_frank_wolfe_mot_huong(
        bai_toan=bai_toan,
        u0=bai_toan["u0"],
        gamma=gamma_k,
        so_buoc_toi_da=so_buoc_toi_da,
        dung_sai=dung_sai,
        u_star=bai_toan["u_star"],
    )

    # Bước 3: Kiểm tra mọi điểm lặp u_k đều thuộc tập chấp nhận được U = [-1, 1]^2
    kiem_tra_thuoc_U = bai_toan["kiem_tra_thuoc_U"]
    tat_ca_thuoc_U = all(kiem_tra_thuoc_U(u) for u in ket_qua["quy_dao"])

    # Bước 4: Vẽ và lưu Hình 1 (quỹ đạo 2D) và Hình 2 (sai số theo số bước lặp)
    thu_muc_ket_qua = THU_MUC_GOC / "results"
    duong_dan_hinh_1 = ve_quy_dao_2d(
        quy_dao=ket_qua["quy_dao"],
        can_duoi=bai_toan["can_duoi"],
        can_tren=bai_toan["can_tren"],
        u0=bai_toan["u0"],
        u_star=bai_toan["u_star"],
        duong_dan_luu=thu_muc_ket_qua / "example_4_1_trajectory.png",
        so_buoc_lap=ket_qua["so_buoc_lap"],
    )
    duong_dan_hinh_2 = ve_sai_so_hoi_tu(
        sai_so=ket_qua["sai_so"],
        dung_sai=dung_sai,
        duong_dan_luu=thu_muc_ket_qua / "example_4_1_error.png",
    )

    # Bước 5: In bảng tóm tắt kết quả bằng tiếng Việt ra Terminal
    nghiem = ket_qua["nghiem"]
    u_star = bai_toan["u_star"]
    trang_thai = "ĐÃ HỘI TỤ" if ket_qua["hoi_tu"] else "CHƯA HỘI TỤ"

    print("=" * 72)
    print("KẾT QUẢ THỰC NGHIỆM — THUẬT TOÁN 1 (FRANK-WOLFE MỘT HƯỚNG) — VÍ DỤ 4.1")
    print("=" * 72)
    print(f"1. Số bước lặp                : {ket_qua['so_buoc_lap']}")
    print(f"2. Nghiệm xấp xỉ tìm được     : [{nghiem[0]:.10e}, {nghiem[1]:.10e}]")
    print(f"3. Nghiệm chính xác u*        : [{u_star[0]:.10e}, {u_star[1]:.10e}]")
    print(f"4. Sai số số học cuối cùng    : {ket_qua['sai_so_cuoi']:.10e}")
    print(f"5. Thời gian thực thi CPU     : {ket_qua['thoi_gian_cpu']:.6f} giây")
    print(f"6. Trạng thái hội tụ          : {trang_thai}")
    print(f"   - Tiêu chuẩn dừng áp dụng  : {ket_qua['loai_tieu_chuan_dung']}")
    print(f"   - Chi tiết                 : {ket_qua['ly_do_dung']}")
    print("-" * 72)
    print(f"Hằng số Lipschitz L = ||M||_2 : {bai_toan['L']:.10f}")
    print(f"Mọi điểm lặp đều thuộc U      : {'Đúng' if tat_ca_thuoc_U else 'Sai'}")
    print(f"Hình 1 (Quỹ đạo 2D) đã lưu    : {duong_dan_hinh_1}")
    print(f"Hình 2 (Sai số hội tụ) đã lưu : {duong_dan_hinh_2}")
    print("=" * 72)


if __name__ == "__main__":
    main()
