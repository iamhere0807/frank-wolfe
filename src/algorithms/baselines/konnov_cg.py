"""Phương pháp Conditional Gradient kết hợp nới lỏng của Konnov (2001) [8].

Cài đặt sơ đồ kiểu Frank-Wolfe của Konnov (2001) dùng để so sánh ở Ví dụ 4.2 và 4.3
(với T_k == 0, alpha = 0.5, beta = 0.5, theta_tilde = 1.0, gamma = 1.0):

Tại mỗi bước lặp k với điểm hiện tại u_k thuộc U:
    Bước 1 (Tìm hướng Frank-Wolfe với T_k == 0):
        z_k thuộc argmin_{z thuộc U} <G(u_k), z>
        p_k = z_k - u_k
        d_k = <G(u_k), u_k - z_k>
        Dừng nếu d_k = 0.

    Bước 2 (Tìm kiếm đường thẳng kiểu Armijo — không cần biết hằng số Lipschitz L):
        Tìm số nguyên m >= 0 nhỏ nhất sao cho theta_k = theta_tilde * beta^m thỏa mãn:
            <G(u_k + theta_k * p_k), u_k - z_k> >= alpha * d_k
        Đặt v_k = u_k + theta_k * p_k và g_k = G(v_k).
        Dừng nếu G(v_k) = 0.

    Bước 3 (Phép chiếu siêu phẳng tách kiểu Combined Relaxation):
        delta_k = <g_k, u_k - v_k> / ||g_k||^2
        u_{k+1} = P_U(u_k - gamma * delta_k * g_k)

Ghi chú tối ưu hóa:
- Trong vòng lặp Armijo, ta tái sử dụng bộ đệm v_k (dùng np.add / np.multiply với out=v_k)
  để tránh cấp phát lại mảng NumPy nhiều lần ở các bài toán chiều lớn (n = 1000).
"""

import time

import numpy as np


def thuat_toan_konnov_cg(
    bai_toan,
    u0,
    alpha=0.5,
    beta=0.5,
    theta_tilde=1.0,
    gamma=1.0,
    so_buoc_toi_da=500000,
    dung_sai=1e-6,
    u_star=None,
    nguong_khong=1e-15,
    so_buoc_armijo_toi_da=60,
    luu_quy_dao=False,
    in_tien_do=0,
):
    """Chạy phương pháp Conditional Gradient kết hợp nới lỏng của Konnov (2001).

    Tham số đầu vào:
        bai_toan: Từ điển chứa các hàm ("toan_tu_G", "lmo", "phep_chieu_U", "kiem_tra_thuoc_U").
        u0: Điểm xuất phát thuộc U (mảng NumPy 1 chiều).
        alpha: Tham số điều kiện giảm đủ Armijo trong (0, 1) (mặc định 0.5).
        beta: Hệ số thu hẹp cỡ bước Armijo trong (0, 1) (mặc định 0.5).
        theta_tilde: Cỡ bước khởi đầu của tìm kiếm Armijo trong (0, 1] (mặc định 1.0).
        gamma: Tham số nới lỏng trong (0, 2) (mặc định 1.0).
        so_buoc_toi_da: Số bước lặp ngoài tối đa.
        dung_sai: Dung sai dừng tham chiếu ||u_k - u*||_2 <= dung_sai.
        u_star: Nghiệm chính xác đã biết (tùy chọn).
        nguong_khong: Ngưỡng số học nhỏ tránh chia cho 0.
        so_buoc_armijo_toi_da: Số lần thu hẹp bước Armijo tối đa trong một vòng lặp ngoài.
        luu_quy_dao: Nếu True thì lưu toàn bộ u_k; nếu False trả về "quy_dao": None.
        in_tien_do: Nếu > 0 thì in tiến độ ngắn gọn sau mỗi in_tien_do bước lặp.

    Giá trị trả về:
        Từ điển kết quả đồng nhất định dạng với Thuật toán 1 và Thuật toán 2.
    """
    toan_tu_G = bai_toan["toan_tu_G"]
    lmo = bai_toan["lmo"]
    phep_chieu_U = bai_toan["phep_chieu_U"]
    kiem_tra_thuoc_U = bai_toan["kiem_tra_thuoc_U"]

    u_k = np.array(u0, dtype=float, copy=True)

    if not kiem_tra_thuoc_U(u_k):
        raise ValueError("Điểm xuất phát u0 phải nằm trong tập chấp nhận được U.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Tham số alpha phải nằm trong (0, 1), nhận được {alpha}.")
    if not (0.0 < beta < 1.0):
        raise ValueError(f"Tham số beta phải nằm trong (0, 1), nhận được {beta}.")
    if not (0.0 < theta_tilde <= 1.0):
        raise ValueError(f"Tham số theta_tilde phải nằm trong (0, 1], nhận được {theta_tilde}.")
    if not (0.0 < gamma < 2.0):
        raise ValueError(f"Tham số nới lỏng gamma phải nằm trong (0, 2), nhận được {gamma}.")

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

    # Cấp phát sẵn bộ đệm để tái sử dụng trong vòng Armijo, giảm chi phí bộ nhớ
    v_k = np.empty_like(u_k)
    p_k = np.empty_like(u_k)

    so_buoc_lap = 0
    hoi_tu = False
    loai_tieu_chuan_dung = "Tổng quát (đạt số bước lặp tối đa)"
    ly_do_dung = f"Đã đạt số bước lặp tối đa ({so_buoc_toi_da}) nhưng chưa đạt dung sai."

    thoi_diem_bat_dau = time.perf_counter()

    if co_nghiem_tham_chieu and danh_sach_sai_so[0] <= dung_sai:
        hoi_tu = True
        loai_tieu_chuan_dung = "Tham chiếu (biết trước u*)"
        ly_do_dung = f"Điểm xuất phát u0 đã thỏa mãn ||u_0 - u*||_2 <= {dung_sai:.1e}."
    else:
        for k in range(so_buoc_toi_da):
            # -----------------------------------------------------------------
            # Bước 1: Tìm hướng Frank-Wolfe (với T_k == 0)
            # -----------------------------------------------------------------
            G_uk = toan_tu_G(u_k)
            z_k = lmo(G_uk)
            np.subtract(z_k, u_k, out=p_k)
            d_k = -float(np.dot(G_uk, p_k))

            if d_k <= nguong_khong:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 1: d_k = 0)"
                ly_do_dung = "Dừng ở Bước 1 vì d_k = 0 (u_k là nghiệm chính xác)."
                break

            # -----------------------------------------------------------------
            # Bước 2: Tìm kiếm đường thẳng Armijo (theta_k = theta_tilde * beta^m)
            #   Điều kiện: <G(u_k + theta_k * p_k), u_k - z_k> >= alpha * d_k
            #   (tương đương -<G(v_k), p_k> >= alpha * d_k)
            # -----------------------------------------------------------------
            theta_k = theta_tilde
            nguong_armijo = alpha * d_k
            g_k = None

            for _ in range(so_buoc_armijo_toi_da):
                np.multiply(p_k, theta_k, out=v_k)
                np.add(u_k, v_k, out=v_k)
                g_k = toan_tu_G(v_k)
                gia_tri_armijo = -float(np.dot(g_k, p_k))
                if gia_tri_armijo >= nguong_armijo:
                    break
                theta_k = theta_k * beta

            chuan_g = float(np.linalg.norm(g_k))
            if chuan_g <= nguong_khong:
                u_k = phep_chieu_U(v_k)
                so_buoc_lap = k + 1
                if luu_quy_dao:
                    quy_dao.append(u_k.copy())
                thoi_gian_lich_su.append(time.perf_counter() - thoi_diem_bat_dau)
                if co_nghiem_tham_chieu:
                    danh_sach_sai_so.append(float(np.linalg.norm(u_k - u_tham_chieu)))
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 2: G(v_k) = 0)"
                ly_do_dung = "Dừng ở Bước 2 vì G(v_k) = 0 (v_k là nghiệm chính xác)."
                break

            # -----------------------------------------------------------------
            # Bước 3: Phép chiếu siêu phẳng tách
            #   Lưu ý: u_k - v_k = -theta_k * p_k
            #   delta_k = <g_k, u_k - v_k> / ||g_k||^2
            #   u_{k+1} = P_U(u_k - gamma * delta_k * g_k)
            # -----------------------------------------------------------------
            binh_phuong_chuan_g = float(np.dot(g_k, g_k))
            tich_g_uv = -theta_k * float(np.dot(g_k, p_k))
            delta_k = tich_g_uv / binh_phuong_chuan_g
            u_tiep = phep_chieu_U(u_k - gamma * delta_k * g_k)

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
                        f"  [Konnov 2001] Bước {so_buoc_lap:>7d} | "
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
