"""Thuật toán 1: Thuật toán Frank-Wolfe một hướng cho bài toán bất đẳng thức biến phân.

Cài đặt chính xác Mục 3.1.1 (Thuật toán 1) trong bài báo:
    Trịnh Ngọc Hải, Nguyễn Trọng Đoàn, Nguyễn Văn Mạnh,
    "Thuật toán Frank-Wolfe tăng cường hướng cho bất đẳng thức biến phân giả đơn điệu",
    Commun Nonlinear Sci Numer Simulat 163 (2026) 110854.

Tại mỗi bước lặp k với điểm hiện tại u_k thuộc U:
    Bước 1 (Tìm hướng Frank-Wolfe):
        z_k thuộc argmin_{z thuộc U} <G(u_k), z>
        p_k = z_k - u_k
        d_k = <G(u_k), u_k - z_k>
        Dừng nếu d_k = 0 (khi đó u_k là nghiệm).

    Bước 2 (Tính cỡ bước và điểm thăm dò):
        theta_bar_k = sup { theta >= 0 : u_k + theta * p_k thuộc U }
        theta_star_k = d_k / (2 * L * ||p_k||^2)
        theta_hat_k = min(theta_bar_k, theta_star_k)
        v_k = u_k + theta_hat_k * p_k
        Dừng nếu G(v_k) = 0 (khi đó v_k là nghiệm).

    Bước 3 (Phép chiếu và cập nhật nghiệm):
        g_k = G(v_k)
        delta_k = <g_k, u_k - v_k> / ||g_k||^2
        u_{k+1} = P_U(u_k - gamma_k * delta_k * g_k)
"""

import time

import numpy as np


def thuat_toan_frank_wolfe_mot_huong(
    bai_toan,
    u0,
    gamma=1.0,
    so_buoc_toi_da=400,
    dung_sai=1e-9,
    u_star=None,
    nguong_khong=1e-15,
    luu_quy_dao=True,
):
    """Chạy Thuật toán 1 (Frank-Wolfe một hướng) cho bài toán VI(G, U).

    Tham số đầu vào:
        bai_toan: Từ điển (dict) chứa hằng số L và các hàm toán học của bài toán:
            - "L": hằng số Lipschitz L > 0 của toán tử G
            - "toan_tu_G": hàm tính G(u)
            - "lmo": hàm giải argmin_{z thuộc U} <G(u_k), z>
            - "tinh_theta_bar": hàm tính sup{theta >= 0 : u_k + theta * p_k thuộc U}
            - "phep_chieu_U": hàm tính phép chiếu Euclid P_U(x)
            - "kiem_tra_thuoc_U": hàm kiểm tra một điểm có thuộc U hay không
        u0: Điểm xuất phát thuộc U (mảng NumPy 1 chiều).
        gamma: Tham số nới lỏng gamma_k cố định trong khoảng (0, 2).
        so_buoc_toi_da: Số bước lặp tối đa cho phép.
        dung_sai: Dung sai cho tiêu chuẩn dừng tham chiếu ||u_k - u*||_2 <= dung_sai.
        u_star: Nghiệm chính xác đã biết (tùy chọn).
            Lưu ý quan trọng:
            - Nếu u_star khác None: dùng thêm tiêu chuẩn dừng tham chiếu
              ||u_k - u*||_2 <= dung_sai (chỉ dùng để tái lập các ví dụ
              kiểm thử biết trước nghiệm chính xác như Ví dụ 4.1).
            - Nếu u_star là None: thuật toán chỉ dùng tiêu chuẩn dừng tổng quát
              của bài báo (d_k = 0 ở Bước 1, G(v_k) = 0 ở Bước 2, hoặc đạt
              số bước lặp tối đa).
        nguong_khong: Ngưỡng số học nhỏ để nhận biết giá trị bằng 0 trong dấu phẩy động.
        luu_quy_dao: Nếu True thì lưu toàn bộ các điểm lặp u_0, ..., u_k vào mảng "quy_dao".
            Nếu False thì không lưu quỹ đạo và trả về "quy_dao": None để tiết kiệm bộ nhớ
            khi chạy bài toán nhiều chiều với nhiều bước lặp.

    Giá trị trả về:
        Từ điển (dict) gồm các khóa:
            - "nghiem": điểm xấp xỉ cuối cùng u_k
            - "so_buoc_lap": số bước lặp đã thực hiện
            - "hoi_tu": True nếu đạt điều kiện dừng hội tụ, False nếu hết bước lặp
            - "ly_do_dung": mô tả lý do dừng thuật toán bằng tiếng Việt
            - "loai_tieu_chuan_dung": cho biết dừng theo tiêu chuẩn tổng quát hay tham chiếu
            - "thoi_gian_cpu": thời gian thực thi CPU (giây)
            - "thoi_gian_lich_su": mảng NumPy lưu thời gian CPU tích lũy tại mỗi bước lặp
            - "quy_dao": mảng NumPy chứa các điểm lặp u_0, ..., u_k (hoặc None nếu luu_quy_dao=False)
            - "sai_so": mảng NumPy chứa ||u_j - u*||_2 (hoặc None nếu không truyền u_star)
            - "sai_so_cuoi": sai số cuối cùng (hoặc None nếu không truyền u_star)
    """
    # Lấy các hàm toán học và hằng số từ từ điển bai_toan
    L = float(bai_toan["L"])
    toan_tu_G = bai_toan["toan_tu_G"]
    lmo = bai_toan["lmo"]
    tinh_theta_bar = bai_toan["tinh_theta_bar"]
    phep_chieu_U = bai_toan["phep_chieu_U"]
    kiem_tra_thuoc_U = bai_toan["kiem_tra_thuoc_U"]

    # Sao chép điểm đầu thành mảng số thực để không làm thay đổi dữ liệu gốc
    u_k = np.array(u0, dtype=float, copy=True)

    # Kiểm tra tính hợp lệ của các tham số đầu vào
    if not kiem_tra_thuoc_U(u_k):
        raise ValueError("Điểm xuất phát u0 phải nằm trong tập chấp nhận được U.")
    if L <= 0.0:
        raise ValueError("Hằng số Lipschitz L phải lớn hơn 0.")
    if not (0.0 < gamma < 2.0):
        raise ValueError(f"Tham số nới lỏng gamma phải nằm trong (0, 2), nhận được {gamma}.")
    if so_buoc_toi_da < 0:
        raise ValueError("Số bước lặp tối đa phải lớn hơn hoặc bằng 0.")

    # Chuẩn bị nghiệm tham chiếu (nếu có) và các danh sách lưu lịch sử lặp
    co_nghiem_tham_chieu = u_star is not None
    u_tham_chieu = np.array(u_star, dtype=float, copy=True) if co_nghiem_tham_chieu else None

    if luu_quy_dao:
        quy_dao = [u_k.copy()]
    else:
        quy_dao = None

    danh_sach_sai_so = []
    if co_nghiem_tham_chieu:
        sai_so_ban_dau = float(np.linalg.norm(u_k - u_tham_chieu))
        danh_sach_sai_so.append(sai_so_ban_dau)

    # Danh sách lưu thời gian CPU tích lũy tại từng bước lặp (bắt đầu từ 0.0 giây ở k = 0)
    thoi_gian_lich_su = [0.0]

    # Các biến theo dõi trạng thái dừng của thuật toán
    so_buoc_lap = 0
    hoi_tu = False
    loai_tieu_chuan_dung = "Tổng quát (đạt số bước lặp tối đa)"
    ly_do_dung = f"Đã đạt số bước lặp tối đa ({so_buoc_toi_da}) nhưng chưa đạt dung sai."

    # Bắt đầu đo thời gian thực (perf_counter) của vòng lặp tối ưu
    thoi_diem_bat_dau = time.perf_counter()

    # Nếu điểm đầu u_0 đã thỏa mãn tiêu chuẩn dừng tham chiếu thì dừng ngay
    if co_nghiem_tham_chieu and danh_sach_sai_so[0] <= dung_sai:
        hoi_tu = True
        loai_tieu_chuan_dung = "Tham chiếu (biết trước u*)"
        ly_do_dung = f"Điểm xuất phát u0 đã thỏa mãn ||u_0 - u*||_2 <= {dung_sai:.1e}."
    else:
        for k in range(so_buoc_toi_da):
            # -----------------------------------------------------------------
            # BƯỚC 1: Tìm hướng Frank-Wolfe
            #   z_k thuộc argmin_{z thuộc U} <G(u_k), z>
            #   p_k = z_k - u_k
            #   d_k = <G(u_k), u_k - z_k>
            #   Dừng nếu d_k = 0.
            # -----------------------------------------------------------------
            G_uk = toan_tu_G(u_k)
            z_k = lmo(G_uk)
            p_k = z_k - u_k
            d_k = float(np.dot(G_uk, u_k - z_k))

            # Tiêu chuẩn dừng tổng quát ở Bước 1 (Bổ đề 3.2): d_k = 0 => u_k thuộc U*
            if d_k <= nguong_khong:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 1: d_k = 0)"
                ly_do_dung = "Dừng ở Bước 1 vì d_k = 0 (u_k là nghiệm chính xác của bài toán)."
                break

            # Bảo vệ số học tránh chia cho 0 khi tính ||p_k||^2
            binh_phuong_chuan_p = float(np.dot(p_k, p_k))
            if binh_phuong_chuan_p <= nguong_khong ** 2:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 1: ||p_k|| = 0)"
                ly_do_dung = "Dừng ở Bước 1 vì ||p_k|| xấp xỉ bằng 0."
                break

            # -----------------------------------------------------------------
            # BƯỚC 2: Tính cỡ bước và điểm thăm dò
            #   theta_bar_k = sup { theta >= 0 : u_k + theta * p_k thuộc U }
            #   theta_star_k = d_k / (2 * L * ||p_k||^2)
            #   theta_hat_k = min(theta_bar_k, theta_star_k)
            #   v_k = u_k + theta_hat_k * p_k
            #   Dừng nếu G(v_k) = 0.
            # -----------------------------------------------------------------
            theta_bar_k = tinh_theta_bar(u_k, p_k)
            theta_star_k = d_k / (2.0 * L * binh_phuong_chuan_p)
            theta_hat_k = min(theta_bar_k, theta_star_k)

            v_k = u_k + theta_hat_k * p_k
            g_k = toan_tu_G(v_k)

            # Tiêu chuẩn dừng tổng quát ở Bước 2 (Định lý 3.7): G(v_k) = 0 => v_k thuộc U*
            # Dùng chuẩn Euclid ||g_k|| (không dùng bình phương) để tránh dừng sớm sai lệch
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
                ly_do_dung = "Dừng ở Bước 2 vì G(v_k) = 0 (v_k là nghiệm chính xác của bài toán)."
                break

            # -----------------------------------------------------------------
            # BƯỚC 3: Phép chiếu và cập nhật nghiệm
            #   g_k = G(v_k)
            #   delta_k = <g_k, u_k - v_k> / ||g_k||^2
            #   u_{k+1} = P_U(u_k - gamma_k * delta_k * g_k)
            # -----------------------------------------------------------------
            binh_phuong_chuan_g = float(np.dot(g_k, g_k))
            delta_k = float(np.dot(g_k, u_k - v_k)) / binh_phuong_chuan_g
            u_tiep = phep_chieu_U(u_k - gamma * delta_k * g_k)

            # Bảo vệ số học: dừng nếu xuất hiện giá trị không hữu hạn (NaN hoặc Inf)
            if not np.all(np.isfinite(u_tiep)):
                loai_tieu_chuan_dung = "Lỗi số học"
                ly_do_dung = f"Phát hiện giá trị không hữu hạn (NaN/Inf) tại bước lặp {k + 1}."
                break

            # Cập nhật nghiệm mới và lưu lịch sử
            u_k = u_tiep
            so_buoc_lap = k + 1
            if luu_quy_dao:
                quy_dao.append(u_k.copy())
            thoi_gian_lich_su.append(time.perf_counter() - thoi_diem_bat_dau)

            # Tiêu chuẩn dừng tham chiếu cho Ví dụ 4.1 (chỉ dùng khi biết trước u*)
            if co_nghiem_tham_chieu:
                sai_so_k = float(np.linalg.norm(u_k - u_tham_chieu))
                danh_sach_sai_so.append(sai_so_k)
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
