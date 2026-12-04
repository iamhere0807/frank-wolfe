"""Thuật toán 2: Thuật toán Frank-Wolfe tăng cường hướng cho bất đẳng thức biến phân.

Cài đặt chính xác Mục 3.2.1 (Thuật toán 2) trong bài báo:
    Trịnh Ngọc Hải, Nguyễn Trọng Đoàn, Nguyễn Văn Mạnh,
    "Thuật toán Frank-Wolfe tăng cường hướng cho bất đẳng thức biến phân giả đơn điệu",
    Commun Nonlinear Sci Numer Simulat 163 (2026) 110854.

Tại mỗi bước lặp k với điểm hiện tại u_k^B thuộc U:
    Bước 1 (Thăm dò LMO & kiểm tra kích hoạt):
        z_k^B thuộc argmin_{z thuộc U} <G(u_k^B), z>
        p_k^FW = z_k^B - u_k^B
        d_k^FW = <G(u_k^B), -p_k^FW>
        Dừng nếu d_k^FW = 0.
        rho_k = d_k^FW / (||G(u_k^B)|| * ||p_k^FW||)

    Bước 2 (Chọn hướng):
        Nếu rho_k >= tau: đặt p_k^Boost = p_k^FW, d_k^Boost = d_k^FW, chuyển tới Bước 4.
        Ngược lại: chạy vòng lặp trong Truy đuổi hướng (tối đa K bước) để cải thiện
        độ thẳng hàng của hướng tìm kiếm với mục tiêu -G(u_k^B).

    Bước 3 (Xuất hướng):
        p_k^Boost = Delta_m, d_k^Boost = <-G(u_k^B), p_k^Boost>

    Bước 4 (Chọn cỡ bước và thăm dò):
        theta_bar_k = sup { theta >= 0 : u_k^B + theta * p_k^Boost thuộc U }
        theta_star_k = d_k^Boost / (2 * L * ||p_k^Boost||^2)
        theta_hat_k = min(theta_bar_k, theta_star_k)
        v_k^B = u_k^B + theta_hat_k * p_k^Boost
        Dừng nếu G(v_k^B) = 0 (theo Nhận xét 3.9(ii)).

    Bước 5 (Phép chiếu và cập nhật nghiệm):
        g_k^B = G(v_k^B)
        delta_k^B = <g_k^B, u_k^B - v_k^B> / ||g_k^B||^2
        u_{k+1}^B = P_U(u_k^B - gamma_k * delta_k^B * g_k^B)
"""

import time

import numpy as np


def truy_duoi_huong(u_k, G_uk, z_k, lmo, K=5, delta=1e-3, nguong_khong=1e-15):
    """Thực hiện thủ tục vòng lặp trong Truy đuổi hướng (Bước 2 của Thuật toán 2).

    Mục đích là tổng hợp tối đa K hướng từ bộ tiên tri LMO (kèm hướng lùi -Delta/||Delta||)
    để thu được hướng tìm kiếm Delta_m thẳng hàng hơn với hướng mục tiêu -G(u_k^B).

    Tham số đầu vào:
        u_k: Điểm lặp hiện tại u_k^B thuộc U.
        G_uk: Giá trị toán tử G(u_k^B).
        z_k: Đỉnh Frank-Wolfe z_k^B đã tìm ở Bước 1 (tái sử dụng cho m = 0).
        lmo: Hàm giải argmin_{z thuộc U} <huong, z>.
        K: Số bước lặp trong tối đa (số nguyên dương).
        delta: Ngưỡng cải thiện chỉ số thẳng hàng tối thiểu để tiếp tục vòng lặp.
        nguong_khong: Ngưỡng số học nhỏ để tránh chia cho 0 trong dấu phẩy động.

    Giá trị trả về:
        Từ điển (dict) gồm:
            - "Delta": vectơ hướng tổng hợp cuối cùng Delta_m
            - "so_buoc_trong": chỉ số kết thúc m của vòng lặp trong
            - "lich_su_chuan_phan_du": danh sách ||r_0||, ||r_1||, ..., ||r_m||
    """
    # Hướng mục tiêu lý tưởng là -G(u_k^B)
    muc_tieu = -G_uk
    chuan_muc_tieu = float(np.linalg.norm(muc_tieu))

    # Khởi tạo theo đúng Mục 3.2.1: Delta_0 = 0, r_0 = -G(u_k^B), m = 0
    Delta = np.zeros_like(u_k, dtype=float)
    r = muc_tieu.copy()
    m = 0

    # Lưu lại chuẩn phần dư ||r_m|| để phục vụ kiểm chứng Bổ đề 3.12(ii)
    lich_su_chuan_phan_du = [float(np.linalg.norm(r))]

    while m < K:
        # 1. Tìm nguyên tử v_m thuộc U:
        #    - Với m = 0: tái sử dụng v_0 = z_k^B đã tính ở Bước 1.
        #    - Với m >= 1: tìm v_m thuộc argmax_{v thuộc U} <r_m, v>
        #      tương đương argmin_{v thuộc U} <-r_m, v> bằng cách gọi lmo(-r).
        if m == 0:
            v_m = z_k
        else:
            v_m = lmo(-r)

        # 2. Chọn hướng truy đuổi c_m:
        #    - Khi m = 0 (hoặc Delta = 0): c_m = v_m - u_k^B.
        #    - Ngược lại: so sánh <r_m, v_m - u_k^B> với <r_m, -Delta_m / ||Delta_m||>
        #      để chọn hướng c_m cho tích vô hướng lớn hơn.
        huong_moi = v_m - u_k
        chuan_Delta = float(np.linalg.norm(Delta))

        if m == 0 or chuan_Delta <= nguong_khong:
            c_m = huong_moi
        else:
            huong_lui = -Delta / chuan_Delta
            tich_huong_moi = float(np.dot(r, huong_moi))
            tich_huong_lui = float(np.dot(r, huong_lui))
            if tich_huong_moi >= tich_huong_lui:
                c_m = huong_moi
            else:
                c_m = huong_lui

        # Bảo vệ số học: nếu <r_m, c_m> <= 0 hoặc ||c_m|| xấp xỉ 0 thì dừng, giữ Delta hiện tại
        tich_r_c = float(np.dot(r, c_m))
        chuan_c = float(np.linalg.norm(c_m))
        if tich_r_c <= nguong_khong or chuan_c <= nguong_khong:
            break

        # 3. Tính cỡ bước lambda_m và hướng ứng viên Delta_moi = Delta_m + lambda_m * c_m
        binh_phuong_chuan_c = float(np.dot(c_m, c_m))
        lambda_m = tich_r_c / binh_phuong_chuan_c
        Delta_moi = Delta + lambda_m * c_m

        # Bảo vệ số học: nếu ||Delta_moi|| xấp xỉ 0 thì dừng, giữ Delta hiện tại
        chuan_Delta_moi = float(np.linalg.norm(Delta_moi))
        if chuan_Delta_moi <= nguong_khong:
            break

        # 4. Kiểm tra điều kiện dừng sớm vòng lặp trong (chỉ khi m >= 1):
        #    Nếu h_k(Delta_{m+1}) - h_k(Delta_m) < delta thì thoát NGAY TRƯỚC KHI
        #    cập nhật Delta = Delta_moi, nhằm giữ đúng Delta_m (Bổ đề 3.10 và 3.11).
        if m >= 1:
            h_moi = float(np.dot(muc_tieu, Delta_moi)) / (chuan_muc_tieu * chuan_Delta_moi)
            h_cu = float(np.dot(muc_tieu, Delta)) / (chuan_muc_tieu * chuan_Delta)
            if (h_moi - h_cu) < delta:
                break

        # 5. Chấp nhận Delta_moi, cập nhật phần dư r_{m+1} = -G(u_k^B) - Delta_{m+1} và tăng m
        Delta = Delta_moi
        r = muc_tieu - Delta
        m = m + 1
        lich_su_chuan_phan_du.append(float(np.linalg.norm(r)))

    return {
        "Delta": Delta,
        "so_buoc_trong": m,
        "lich_su_chuan_phan_du": lich_su_chuan_phan_du,
    }


def thuat_toan_frank_wolfe_tang_cuong_huong(
    bai_toan,
    u0,
    gamma=1.0,
    K=5,
    tau=0.9,
    delta=1e-3,
    so_buoc_toi_da=400,
    dung_sai=1e-9,
    u_star=None,
    nguong_khong=1e-15,
    luu_quy_dao=True,
):
    """Chạy Thuật toán 2 (Frank-Wolfe tăng cường hướng) cho bài toán VI(G, U).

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
        K: Số bước tối đa của vòng lặp trong Truy đuổi hướng (mặc định 5).
        tau: Ngưỡng chỉ số thẳng hàng trong (0, 1) để kích hoạt tăng cường (mặc định 0.9).
        delta: Ngưỡng cải thiện chỉ số thẳng hàng > 0 trong vòng lặp trong (mặc định 1e-3).
        so_buoc_toi_da: Số bước lặp ngoài tối đa cho phép.
        dung_sai: Dung sai cho tiêu chuẩn dừng tham chiếu ||u_k - u*||_2 <= dung_sai.
        u_star: Nghiệm chính xác đã biết (tùy chọn).
            - Nếu u_star khác None: dùng thêm tiêu chuẩn dừng tham chiếu
              ||u_k - u*||_2 <= dung_sai cho bài toán kiểm thử.
            - Nếu u_star là None: chỉ dùng tiêu chuẩn dừng tổng quát của bài báo
              (d_k^FW = 0 ở Bước 1, G(v_k^B) = 0 ở Bước 4, hoặc hết bước lặp tối đa).
        nguong_khong: Ngưỡng số học nhỏ để nhận biết bằng 0 trong dấu phẩy động.
        luu_quy_dao: Nếu True thì lưu toàn bộ u_0, ..., u_k vào "quy_dao".
            Nếu False thì trả về "quy_dao": None để tiết kiệm bộ nhớ ở chiều lớn.

    Giá trị trả về:
        Từ điển (dict) cùng cấu trúc với Thuật toán 1, bổ sung thêm "so_lan_tang_cuong".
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
    if K < 1:
        raise ValueError(f"Số bước vòng lặp trong K phải lớn hơn hoặc bằng 1, nhận được {K}.")
    if not (0.0 < tau < 1.0):
        raise ValueError(f"Ngưỡng kích hoạt tau phải nằm trong (0, 1), nhận được {tau}.")
    if delta <= 0.0:
        raise ValueError(f"Ngưỡng cải thiện delta phải lớn hơn 0, nhận được {delta}.")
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

    # Các biến theo dõi trạng thái dừng và thống kê
    so_buoc_lap = 0
    so_lan_tang_cuong = 0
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
            # BƯỚC 1: Thăm dò LMO & kiểm tra kích hoạt
            #   z_k^B thuộc argmin_{z thuộc U} <G(u_k^B), z>
            #   p_k^FW = z_k^B - u_k^B
            #   d_k^FW = <G(u_k^B), -p_k^FW>
            #   Dừng nếu d_k^FW = 0.
            #   rho_k = d_k^FW / (||G(u_k^B)|| * ||p_k^FW||)
            # -----------------------------------------------------------------
            G_uk = toan_tu_G(u_k)
            z_k = lmo(G_uk)
            p_k_fw = z_k - u_k
            d_k_fw = float(np.dot(G_uk, -p_k_fw))

            # Tiêu chuẩn dừng tổng quát ở Bước 1 (Định lý 3.25(i)): d_k^FW = 0 => u_k^B thuộc U*
            if d_k_fw <= nguong_khong:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 1: d_k^FW = 0)"
                ly_do_dung = "Dừng ở Bước 1 vì d_k^FW = 0 (u_k^B là nghiệm chính xác của bài toán)."
                break

            # Bảo vệ số học tránh chia cho 0 khi tính rho_k
            chuan_G_uk = float(np.linalg.norm(G_uk))
            chuan_p_fw = float(np.linalg.norm(p_k_fw))
            if chuan_G_uk <= nguong_khong or chuan_p_fw <= nguong_khong:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 1: ||G(u_k^B)|| hoặc ||p_k^FW|| = 0)"
                ly_do_dung = "Dừng ở Bước 1 vì ||G(u_k^B)|| hoặc ||p_k^FW|| xấp xỉ bằng 0."
                break

            rho_k = d_k_fw / (chuan_G_uk * chuan_p_fw)

            # -----------------------------------------------------------------
            # BƯỚC 2 & BƯỚC 3: Chọn hướng và xuất hướng p_k^Boost, d_k^Boost
            #   - Nếu rho_k >= tau: dùng trực tiếp hướng Frank-Wolfe p_k^FW.
            #   - Ngược lại (rho_k < tau): kích hoạt vòng lặp Truy đuổi hướng.
            # -----------------------------------------------------------------
            if rho_k >= tau:
                p_k_boost = p_k_fw
                d_k_boost = d_k_fw
            else:
                so_lan_tang_cuong = so_lan_tang_cuong + 1
                ket_qua_trong = truy_duoi_huong(
                    u_k=u_k,
                    G_uk=G_uk,
                    z_k=z_k,
                    lmo=lmo,
                    K=K,
                    delta=delta,
                    nguong_khong=nguong_khong,
                )

                # Bước 3: Xuất hướng p_k^Boost = Delta_m và d_k^Boost = <-G(u_k^B), p_k^Boost>
                if ket_qua_trong["so_buoc_trong"] >= 1:
                    p_k_boost = ket_qua_trong["Delta"]
                    d_k_boost = float(np.dot(-G_uk, p_k_boost))
                else:
                    # Dự phòng an toàn số học nếu vòng lặp trong không chấp nhận bước nào
                    p_k_boost = p_k_fw
                    d_k_boost = d_k_fw

            # Bảo vệ số học cho ||p_k^Boost||^2 ở Bước 4
            binh_phuong_chuan_p = float(np.dot(p_k_boost, p_k_boost))
            if binh_phuong_chuan_p <= nguong_khong ** 2:
                hoi_tu = True
                loai_tieu_chuan_dung = "Tổng quát (Bước 3: ||p_k^Boost|| = 0)"
                ly_do_dung = "Dừng ở Bước 3 vì ||p_k^Boost|| xấp xỉ bằng 0."
                break

            # -----------------------------------------------------------------
            # BƯỚC 4: Chọn cỡ bước và thăm dò
            #   theta_bar_k = sup { theta >= 0 : u_k^B + theta * p_k^Boost thuộc U }
            #   theta_star_k = d_k^Boost / (2 * L * ||p_k^Boost||^2)
            #   theta_hat_k = min(theta_bar_k, theta_star_k)
            #   v_k^B = u_k^B + theta_hat_k * p_k^Boost
            #   Dừng nếu G(v_k^B) = 0 (Nhận xét 3.9(ii)).
            # -----------------------------------------------------------------
            theta_bar_k = tinh_theta_bar(u_k, p_k_boost)
            theta_star_k = d_k_boost / (2.0 * L * binh_phuong_chuan_p)
            theta_hat_k = min(theta_bar_k, theta_star_k)

            v_k = u_k + theta_hat_k * p_k_boost
            g_k = toan_tu_G(v_k)

            # Kiểm tra G(v_k^B) = 0 bằng chuẩn Euclid ||g_k|| (Nhận xét 3.9(ii))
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
                loai_tieu_chuan_dung = "Tổng quát (Bước 4: G(v_k^B) = 0)"
                ly_do_dung = "Dừng ở Bước 4 vì G(v_k^B) = 0 (v_k^B là nghiệm chính xác của bài toán)."
                break

            # -----------------------------------------------------------------
            # BƯỚC 5: Phép chiếu và cập nhật nghiệm
            #   g_k^B = G(v_k^B)
            #   delta_k^B = <g_k^B, u_k^B - v_k^B> / ||g_k^B||^2
            #   u_{k+1}^B = P_U(u_k^B - gamma_k * delta_k^B * g_k^B)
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

            # Tiêu chuẩn dừng tham chiếu (chỉ dùng cho bài toán kiểm thử biết trước u*)
            if co_nghiem_tham_chieu:
                sai_so_k = float(np.linalg.norm(u_k - u_tham_chieu))
                danh_sach_sai_so.append(sai_so_k)
                if sai_so_k <= dung_sai:
                    hoi_tu = True
                    loai_tieu_chuan_dung = "Tham chiếu (biết trước u*)"
                    ly_do_dung = (
                        f"Hội tụ: đạt ||u_k^B - u*||_2 <= {dung_sai:.1e} "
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
        "so_lan_tang_cuong": so_lan_tang_cuong,
        "hoi_tu": hoi_tu,
        "ly_do_dung": ly_do_dung,
        "loai_tieu_chuan_dung": loai_tieu_chuan_dung,
        "thoi_gian_cpu": thoi_gian_cpu,
        "thoi_gian_lich_su": np.array(thoi_gian_lich_su, dtype=float),
        "quy_dao": mang_quy_dao,
        "sai_so": mang_sai_so,
        "sai_so_cuoi": sai_so_cuoi,
    }
