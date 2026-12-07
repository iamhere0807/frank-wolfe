"""Thuật toán 3.2 của Yan và cộng sự (2025) [18]: Inertial Tseng's Extragradient.

Dùng để so sánh ở Ví dụ 4.4 (trang 18) và Ví dụ 4.5 (trang 20) trong bài báo.

Khác với Thuật toán 3.1 (chiếu lên nửa không gian T_k), phương pháp Tseng chỉ cần
1 phép chiếu lên tập U ở bước tìm y_k, sau đó cập nhật đại số trực tiếp (giống công thức (2)):

Tại mỗi bước lặp k = 1, 2, ... với hai điểm gần nhất x_{k-1}, x_k:
    Bước 1 (Ngoại suy quán tính):
        rho_k = 1 / (he_so_rho * k + 5)
        t_k   = min(theta_bar, rho_k^1.1 / ||x_k - x_{k-1}||_2)  (nếu x_k != x_{k-1}, ngược lại theta_bar)
        w_k   = x_k + t_k * (x_k - x_{k-1})

    Bước 2 (Tìm cỡ bước Armijo và chiếu duy nhất lên U):
        Tìm m >= 0 nhỏ nhất với lam_k = tau * l^m sao cho điểm y_k = P_U(w_k - lam_k * G(w_k))
        thỏa mãn điều kiện:
            lam_k * ||G(w_k) - G(y_k)||_2 <= mu * ||w_k - y_k||_2

    Bước 3 (Bước cập nhật đại số của Tseng):
        z_k = y_k - lam_k * (G(y_k) - G(w_k))

    Bước 4 (Bước hội tụ mạnh kiểu Halpern):
        x_{k+1} = (1 - rho_k) * z_k
"""

import time

import numpy as np


def thuat_toan_yan_tseng_eg(
    bai_toan,
    u0,
    tau=0.2,
    l=0.1,
    mu=0.70,
    theta_bar=0.6,
    he_so_rho=20.0,
    so_buoc_toi_da=200000,
    dung_sai=1e-6,
    u_star=None,
    nguong_khong=1e-15,
    so_buoc_armijo_toi_da=30,
    luu_quy_dao=False,
    in_tien_do=0,
):
    """Chạy Thuật toán 3.2 của Yan (Inertial Tseng's Extragradient) giải VI(G, U).

    Tham số đầu vào:
        bai_toan: Từ điển chứa các hàm ("toan_tu_G", "phep_chieu_U", "kiem_tra_thuoc_U").
        u0: Điểm xuất phát thuộc U (đặt x_0 = x_1 = u0).
        tau: Cỡ bước khởi đầu của tìm kiếm Armijo (ở Ví dụ 4.4 và 4.5 chọn tau = 0.2).
        l: Hệ số thu hẹp Armijo trong (0, 1) (ở Ví dụ 4.4 và 4.5 chọn l = 0.1).
        mu: Hằng số điều kiện Armijo trong (0, 1) (ở Ví dụ 4.4 và 4.5 chọn mu = 0.70).
        theta_bar: Cận trên của hệ số quán tính t_k (chọn 0.6).
        he_so_rho: Hệ số mẫu số của dãy rho_k = 1 / (he_so_rho * k + 5) (mặc định 20.0).
        so_buoc_toi_da: Số bước lặp tối đa.
        dung_sai: Dung sai dừng tham chiếu ||x_k - u*||_2 <= dung_sai.
        u_star: Nghiệm chính xác đã biết (tùy chọn).
        nguong_khong: Ngưỡng số học nhỏ để kiểm tra w_k = y_k.
        so_buoc_armijo_toi_da: Số lần giảm cỡ bước Armijo tối đa mỗi bước lặp.
        luu_quy_dao: Nếu True thì lưu toàn bộ x_k; nếu False trả về "quy_dao": None.
        in_tien_do: Nếu > 0 thì in tiến độ ngắn gọn sau mỗi in_tien_do bước lặp.

    Giá trị trả về:
        Từ điển kết quả đồng nhất định dạng với Thuật toán 1 và Thuật toán 2.
    """
    toan_tu_G = bai_toan["toan_tu_G"]
    phep_chieu_U = bai_toan["phep_chieu_U"]
    kiem_tra_thuoc_U = bai_toan["kiem_tra_thuoc_U"]

    x_k = np.array(u0, dtype=float, copy=True)
    x_truoc = x_k.copy()

    if not kiem_tra_thuoc_U(x_k):
        raise ValueError("Điểm xuất phát u0 phải nằm trong tập chấp nhận được U.")
    if tau <= 0.0:
        raise ValueError(f"Tham số tau phải lớn hơn 0, nhận được {tau}.")
    if not (0.0 < l < 1.0):
        raise ValueError(f"Tham số l phải nằm trong (0, 1), nhận được {l}.")
    if not (0.0 < mu < 1.0):
        raise ValueError(f"Tham số mu phải nằm trong (0, 1), nhận được {mu}.")

    co_nghiem_tham_chieu = u_star is not None
    u_tham_chieu = np.array(u_star, dtype=float, copy=True) if co_nghiem_tham_chieu else None

    if luu_quy_dao:
        quy_dao = [x_k.copy()]
    else:
        quy_dao = None

    danh_sach_sai_so = []
    if co_nghiem_tham_chieu:
        danh_sach_sai_so.append(float(np.linalg.norm(x_k - u_tham_chieu)))

    thoi_gian_lich_su = [0.0]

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
        for k in range(1, so_buoc_toi_da + 1):
            # -----------------------------------------------------------------
            # Bước 1: Tính hệ số quán tính t_k và điểm ngoại suy w_k
            # -----------------------------------------------------------------
            rho_k = 1.0 / (he_so_rho * float(k) + 5.0)
            hieu_x = x_k - x_truoc
            chuan_hieu_x = float(np.linalg.norm(hieu_x))

            if chuan_hieu_x > nguong_khong:
                t_k = min(theta_bar, (rho_k ** 1.1) / chuan_hieu_x)
            else:
                t_k = theta_bar

            w_k = x_k + t_k * hieu_x
            G_wk = toan_tu_G(w_k)

            # -----------------------------------------------------------------
            # Bước 2: Tìm cỡ bước Armijo lam_k = tau * l^m và chiếu y_k lên U
            # -----------------------------------------------------------------
            lam_k = tau
            y_k = None
            G_yk = None

            for _ in range(so_buoc_armijo_toi_da):
                y_k = phep_chieu_U(w_k - lam_k * G_wk)
                G_yk = toan_tu_G(y_k)
                chuan_hieu_G = float(np.linalg.norm(G_wk - G_yk))
                chuan_hieu_wy = float(np.linalg.norm(w_k - y_k))
                if lam_k * chuan_hieu_G <= mu * chuan_hieu_wy:
                    break
                lam_k = lam_k * l

            if float(np.linalg.norm(w_k - y_k)) <= nguong_khong:
                x_k = y_k
                so_buoc_lap = k
                if luu_quy_dao:
                    quy_dao.append(x_k.copy())
                thoi_gian_lich_su.append(time.perf_counter() - thoi_diem_bat_dau)
                if co_nghiem_tham_chieu:
                    danh_sach_sai_so.append(float(np.linalg.norm(x_k - u_tham_chieu)))
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (w_k = y_k)"
                ly_do_dung = "Dừng vì w_k = y_k (y_k là nghiệm của bài toán)."
                break

            # -----------------------------------------------------------------
            # Bước 3: Bước cập nhật đại số của Tseng (không cần chiếu lại lên U)
            # -----------------------------------------------------------------
            z_k = y_k - lam_k * (G_yk - G_wk)

            # -----------------------------------------------------------------
            # Bước 4: Cập nhật hội tụ mạnh kiểu Halpern
            # -----------------------------------------------------------------
            x_tiep = (1.0 - rho_k) * z_k

            if not np.all(np.isfinite(x_tiep)):
                loai_tieu_chuan_dung = "Lỗi số học"
                ly_do_dung = f"Phát hiện giá trị không hữu hạn tại bước lặp {k}."
                break

            x_truoc = x_k
            x_k = x_tiep
            so_buoc_lap = k
            if luu_quy_dao:
                quy_dao.append(x_k.copy())
            thoi_gian_hien_tai = time.perf_counter() - thoi_diem_bat_dau
            thoi_gian_lich_su.append(thoi_gian_hien_tai)

            if co_nghiem_tham_chieu:
                sai_so_k = float(np.linalg.norm(x_k - u_tham_chieu))
                danh_sach_sai_so.append(sai_so_k)

                if in_tien_do > 0 and so_buoc_lap % in_tien_do == 0:
                    print(
                        f"  [Yan Alg 3.2] Bước {so_buoc_lap:>7d} | "
                        f"sai số = {sai_so_k:.3e} | thời gian = {thoi_gian_hien_tai:.1f}s"
                    )

                if sai_so_k <= dung_sai:
                    hoi_tu = True
                    loai_tieu_chuan_dung = "Tham chiếu (biết trước u*)"
                    ly_do_dung = (
                        f"Hội tụ: đạt ||x_k - u*||_2 <= {dung_sai:.1e} "
                        f"sau {so_buoc_lap} bước lặp."
                    )
                    break

    thoi_gian_cpu = time.perf_counter() - thoi_diem_bat_dau
    mang_quy_dao = np.array(quy_dao, dtype=float) if luu_quy_dao else None
    mang_sai_so = np.array(danh_sach_sai_so, dtype=float) if co_nghiem_tham_chieu else None
    sai_so_cuoi = float(danh_sach_sai_so[-1]) if co_nghiem_tham_chieu else None

    return {
        "nghiem": x_k,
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
