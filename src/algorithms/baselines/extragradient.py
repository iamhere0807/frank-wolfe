"""Phương pháp Extragradient (Korpelevich, 1976) dùng để so sánh ở Ví dụ 4.2.

Cài đặt công thức (1) ở Mục 1 (trang 2) của bài báo:
    Tại mỗi bước lặp k với điểm hiện tại u_k thuộc U:
        y_k     = P_U(u_k - alpha * G(u_k))
        u_{k+1} = P_U(u_k - alpha * G(y_k))

Nhược điểm chính của Extragradient là cần 2 phép chiếu Euclid P_U ở mỗi bước lặp.
"""

import time

import numpy as np


def thuat_toan_extragradient(
    bai_toan,
    u0,
    alpha=0.18,
    so_buoc_toi_da=10000,
    dung_sai=1e-6,
    u_star=None,
    nguong_khong=1e-15,
    luu_quy_dao=False,
    in_tien_do=0,
):
    """Chạy phương pháp Extragradient (Korpelevich) giải bài toán VI(G, U).

    Tham số đầu vào:
        bai_toan: Từ điển chứa các hàm toán học ("toan_tu_G", "phep_chieu_U", "kiem_tra_thuoc_U").
        u0: Điểm xuất phát thuộc U (mảng NumPy 1 chiều).
        alpha: Cỡ bước cố định alpha > 0 (ở Ví dụ 4.2 chọn alpha = 0.18).
        so_buoc_toi_da: Số bước lặp tối đa.
        dung_sai: Dung sai dừng tham chiếu ||u_k - u*||_2 <= dung_sai.
        u_star: Nghiệm chính xác đã biết (tùy chọn).
        nguong_khong: Ngưỡng số học nhỏ để kiểm tra điểm bất động ||u_k - y_k|| <= nguong_khong.
        luu_quy_dao: Nếu True thì lưu toàn bộ u_k; nếu False trả về "quy_dao": None.
        in_tien_do: Nếu > 0 thì in tiến độ ngắn gọn sau mỗi in_tien_do bước lặp.

    Giá trị trả về:
        Từ điển kết quả đồng nhất định dạng với Thuật toán 1 và Thuật toán 2.
    """
    toan_tu_G = bai_toan["toan_tu_G"]
    phep_chieu_U = bai_toan["phep_chieu_U"]
    kiem_tra_thuoc_U = bai_toan["kiem_tra_thuoc_U"]

    u_k = np.array(u0, dtype=float, copy=True)

    if not kiem_tra_thuoc_U(u_k):
        raise ValueError("Điểm xuất phát u0 phải nằm trong tập chấp nhận được U.")
    if alpha <= 0.0:
        raise ValueError(f"Cỡ bước alpha phải lớn hơn 0, nhận được {alpha}.")
    if so_buoc_toi_da < 0:
        raise ValueError("Số bước lặp tối đa phải lớn hơn hoặc bằng 0.")

    co_nghiem_tham_chieu = u_star is not None
    u_tham_chieu = np.array(u_star, dtype=float, copy=True) if co_nghiem_tham_chieu else None

    if luu_quy_dao:
        quy_dao = [u_k.copy()]
    else:
        quy_dao = None

    danh_sach_sai_so = []
    if co_nghiem_tham_chieu:
        danh_sach_sai_so.append(float(np.linalg.norm(u_k - u_tham_chieu)))

    thoi_gian_lich_su = [0.0]

    so_buoc_lap = 0
    hoi_tu = False
    loai_tieu_chuan_dung = "Tổng quát (đạt số bước lặp tối đa)"
    ly_do_dung = f"Đã đạt số bước lặp tối đa ({so_buoc_toi_da}) nhưng chưa đạt dung sai."

    # Đo thời gian thực bằng perf_counter
    thoi_diem_bat_dau = time.perf_counter()

    if co_nghiem_tham_chieu and danh_sach_sai_so[0] <= dung_sai:
        hoi_tu = True
        loai_tieu_chuan_dung = "Tham chiếu (biết trước u*)"
        ly_do_dung = f"Điểm xuất phát u0 đã thỏa mãn ||u_0 - u*||_2 <= {dung_sai:.1e}."
    else:
        for k in range(so_buoc_toi_da):
            # Bước chiếu thứ nhất (công thức (1)): y_k = P_U(u_k - alpha * G(u_k))
            G_uk = toan_tu_G(u_k)
            y_k = phep_chieu_U(u_k - alpha * G_uk)

            # Tiêu chuẩn dừng tổng quát: nếu y_k = u_k thì u_k là nghiệm của VI(G, U)
            if float(np.linalg.norm(u_k - y_k)) <= nguong_khong:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (||u_k - y_k|| = 0)"
                ly_do_dung = "Dừng vì u_k là điểm bất động của phép chiếu (u_k thuộc U*)."
                break

            # Bước chiếu thứ hai (công thức (1)): u_{k+1} = P_U(u_k - alpha * G(y_k))
            G_yk = toan_tu_G(y_k)
            u_tiep = phep_chieu_U(u_k - alpha * G_yk)

            if not np.all(np.isfinite(u_tiep)):
                loai_tieu_chuan_dung = "Lỗi số học"
                ly_do_dung = f"Phát hiện giá trị không hữu hạn tại bước lặp {k + 1}."
                break

            u_k = u_tiep
            so_buoc_lap = k + 1
            if luu_quy_dao:
                quy_dao.append(u_k.copy())
            thoi_gian_hien_tai = time.perf_counter() - thoi_diem_bat_dau
            thoi_gian_lich_su.append(thoi_gian_hien_tai)

            if co_nghiem_tham_chieu:
                sai_so_k = float(np.linalg.norm(u_k - u_tham_chieu))
                danh_sach_sai_so.append(sai_so_k)

                if in_tien_do > 0 and so_buoc_lap % in_tien_do == 0:
                    print(
                        f"  [Extragradient] Bước {so_buoc_lap:>7d} | "
                        f"sai số = {sai_so_k:.3e} | thời gian = {thoi_gian_hien_tai:.1f}s"
                    )

                if sai_so_k <= dung_sai:
                    hoi_tu = True
                    loai_tieu_chuan_dung = "Tham chiếu (biết trước u*)"
                    ly_do_dung = (
                        f"Hội tụ: đạt ||u_k - u*||_2 <= {dung_sai:.1e} "
                        f"sau {so_buoc_lap} bước lặp."
                    )
                    break

    thoi_gian_cpu = time.perf_counter() - thoi_diem_bat_dau
    mang_quy_dao = np.array(quy_dao, dtype=float) if luu_quy_dao else None
    mang_sai_so = np.array(danh_sach_sai_so, dtype=float) if co_nghiem_tham_chieu else None
    sai_so_cuoi = float(danh_sach_sai_so[-1]) if co_nghiem_tham_chieu else None

    return {
        "nghiem": u_k,
        "so_buoc_lap": so_buoc_lap,
        "hoi_tu": hoi_tu,
        "ly_do_dung": ly_do_dung,
        "loai_tieu_chuan_dung": loai_tieu_chuan_dung,
        "thoi_gian_cpu": thoi_gian_cpu,
        "thoi_gian_lich_su": np.array(thoi_gian_lich_su, dtype=float),
        "quy_dao": mang_quy_dao,
        "sai_so": mang_sai_so,
        "sai_so_cuoi": sai_so_cuoi,
    }
