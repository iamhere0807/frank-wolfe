"""Các hàm vẽ biểu đồ bằng Matplotlib cho thực nghiệm Thuật toán 1."""

from pathlib import Path

import matplotlib

# Dùng backend không cần giao diện cửa sổ để lưu ảnh ổn định trên mọi máy Linux
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

# Cấu hình font hỗ trợ hiển thị tiếng Việt có dấu rõ nét
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False


def ve_quy_dao_2d(
    quy_dao,
    can_duoi,
    can_tren,
    u0,
    u_star,
    duong_dan_luu,
    so_buoc_lap,
):
    """Vẽ quỹ đạo 2D của các điểm lặp trong tập chấp nhận được U và lưu thành ảnh.

    Tham số đầu vào:
        quy_dao: Mảng NumPy kích thước (so_diem, 2) chứa các điểm lặp u_0, ..., u_k.
        can_duoi: Cận dưới [l1, l2] của hình hộp U.
        can_tren: Cận trên [r1, r2] của hình hộp U.
        u0: Điểm xuất phát ban đầu.
        u_star: Nghiệm chính xác u*.
        duong_dan_luu: Đường dẫn file ảnh đầu ra.
        so_buoc_lap: Tổng số bước lặp đã thực hiện (hiển thị trên tiêu đề).

    Giá trị trả về:
        Đối tượng Path trỏ tới file ảnh đã lưu.
    """
    duong_dan_luu = Path(duong_dan_luu)
    duong_dan_luu.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 7.2))

    # Tạo nhãn toán học tự động cho hình hộp U từ cận dưới và cận trên
    if np.allclose(can_duoi[0], can_duoi[1]) and np.allclose(can_tren[0], can_tren[1]):
        nhan_tap_U = (
            rf"Tập chấp nhận được $U = [{can_duoi[0]:g}, {can_tren[0]:g}]^2$"
        )
    else:
        nhan_tap_U = (
            rf"Tập chấp nhận được "
            rf"$U = [{can_duoi[0]:g}, {can_tren[0]:g}] \times [{can_duoi[1]:g}, {can_tren[1]:g}]$"
        )

    # Vẽ đường biên của hình hộp chấp nhận được U
    chieu_rong = can_tren[0] - can_duoi[0]
    chieu_cao = can_tren[1] - can_duoi[1]
    hinh_hop = Rectangle(
        (can_duoi[0], can_duoi[1]),
        chieu_rong,
        chieu_cao,
        fill=False,
        edgecolor="black",
        linewidth=1.8,
        label=nhan_tap_U,
    )
    ax.add_patch(hinh_hop)

    # Vẽ đường nối toàn bộ các điểm lặp u_0, u_1, ..., u_k
    ax.plot(
        quy_dao[:, 0],
        quy_dao[:, 1],
        color="tab:blue",
        linewidth=1.5,
        marker="o",
        markersize=2.5,
        label=r"Các điểm lặp $u_k$",
    )

    # Đánh dấu điểm xuất phát u_0 và nghiệm chính xác u*
    ax.scatter(
        u0[0],
        u0[1],
        color="green",
        s=75,
        zorder=5,
        label=rf"Điểm xuất phát $u_0 = ({u0[0]:.2f}, {u0[1]:.2f})$",
    )
    ax.scatter(
        u_star[0],
        u_star[1],
        color="red",
        marker="*",
        s=145,
        zorder=6,
        label=rf"Nghiệm chính xác $u^* = ({u_star[0]:g}, {u_star[1]:g})$",
    )

    # Thêm lề nhẹ quanh hình hộp để nhìn rõ đường biên
    le_x = 0.08 * chieu_rong
    le_y = 0.08 * chieu_cao
    ax.set_xlim(can_duoi[0] - le_x, can_tren[0] + le_x)
    ax.set_ylim(can_duoi[1] - le_y, can_tren[1] + le_y)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(r"Tọa độ $u_1$", fontsize=12)
    ax.set_ylabel(r"Tọa độ $u_2$", fontsize=12)
    ax.set_title(
        f"Quỹ đạo của Thuật toán 1 trong Ví dụ 4.1 ({so_buoc_lap} bước lặp)",
        fontsize=12.5,
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.06, 0.94), framealpha=0.95)

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=200)
    plt.close(fig)

    return duong_dan_luu


def ve_sai_so_hoi_tu(sai_so, dung_sai, duong_dan_luu):
    """Vẽ đồ thị sai số ||u_k - u*||_2 theo số bước lặp k và lưu thành ảnh.

    Tham số đầu vào:
        sai_so: Mảng NumPy 1 chiều chứa sai số ở các bước k = 0, 1, ..., so_buoc_lap.
        dung_sai: Ngưỡng dung sai dừng (vẽ thành đường tham chiếu nằm ngang).
        duong_dan_luu: Đường dẫn file ảnh đầu ra.

    Giá trị trả về:
        Đối tượng Path trỏ tới file ảnh đã lưu.
    """
    duong_dan_luu = Path(duong_dan_luu)
    duong_dan_luu.parent.mkdir(parents=True, exist_ok=True)

    truc_buoc_lap = np.arange(len(sai_so))

    # Tránh cảnh báo log(0) nếu một điểm lặp trùng khớp chính xác tuyệt đối với u*
    sai_so_an_toan = np.maximum(sai_so, 1e-16)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(
        truc_buoc_lap,
        sai_so_an_toan,
        color="tab:blue",
        linewidth=1.8,
        label=r"Thuật toán 1 ($\|u_k - u^*\|_2$)",
    )
    ax.axhline(
        y=dung_sai,
        color="tab:red",
        linestyle="--",
        linewidth=1.2,
        label=f"Ngưỡng dung sai ({dung_sai:.0e})",
    )

    ax.set_xlabel(r"Số bước lặp $k$", fontsize=12)
    ax.set_ylabel(r"Sai số số học $\|u_k - u^*\|_2$", fontsize=12)
    ax.set_title(
        "Sự hội tụ sai số của Thuật toán 1 trong Ví dụ 4.1",
        fontsize=12.5,
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=200)
    plt.close(fig)

    return duong_dan_luu


def ve_so_sanh_theo_buoc_lap(
    danh_sach_ket_qua,
    dung_sai,
    tieu_de,
    duong_dan_luu,
    dung_log_tu_nhien=False,
    vi_tri_chu_giai="best",
):
    """Vẽ so sánh sai số ||u_k - u*||_2 theo số bước lặp k của nhiều thuật toán.

    Tham số đầu vào:
        danh_sach_ket_qua: Danh sách các từ điển, mỗi phần tử đại diện cho một đường vẽ:
            - "nhan": chuỗi chú giải hiển thị trong legend
            - "sai_so": mảng NumPy 1 chiều chứa ||u_k - u*||_2
            - "mau" (tùy chọn): màu đường vẽ
            - "kieu_duong" (tùy chọn): kiểu nét vẽ ("-", "--", "-.", ":")
        dung_sai: Ngưỡng dung sai dừng (vẽ thành đường nằm ngang tham chiếu).
        tieu_de: Tiêu đề tiếng Việt của biểu đồ.
        duong_dan_luu: Đường dẫn file ảnh đầu ra.
        dung_log_tu_nhien: Nếu True thì vẽ ln(||u_k - u*||_2) trên trục tuyến tính;
            nếu False thì vẽ ||u_k - u*||_2 trên trục log cơ số 10 (semilogy).

    Giá trị trả về:
        Đối tượng Path trỏ tới file ảnh đã lưu.
    """
    duong_dan_luu = Path(duong_dan_luu)
    duong_dan_luu.parent.mkdir(parents=True, exist_ok=True)

    mau_mac_dinh = ["tab:blue", "tab:red", "tab:green", "tab:purple"]
    kieu_mac_dinh = ["-", "--", "-.", ":"]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    for chi_so, muc in enumerate(danh_sach_ket_qua):
        sai_so = np.asarray(muc["sai_so"], dtype=float)
        sai_so_an_toan = np.maximum(sai_so, 1e-16)
        truc_buoc_lap = np.arange(len(sai_so_an_toan))

        mau = muc.get("mau", mau_mac_dinh[chi_so % len(mau_mac_dinh)])
        kieu_duong = muc.get("kieu_duong", kieu_mac_dinh[chi_so % len(kieu_mac_dinh)])

        if dung_log_tu_nhien:
            ax.plot(
                truc_buoc_lap,
                np.log(sai_so_an_toan),
                color=mau,
                linestyle=kieu_duong,
                linewidth=1.8,
                label=muc["nhan"],
            )
        else:
            ax.semilogy(
                truc_buoc_lap,
                sai_so_an_toan,
                color=mau,
                linestyle=kieu_duong,
                linewidth=1.8,
                label=muc["nhan"],
            )

    # Vẽ đường ngang biểu diễn ngưỡng dung sai dừng
    if dung_sai is not None and dung_sai > 0.0:
        if dung_log_tu_nhien:
            ax.axhline(
                y=float(np.log(dung_sai)),
                color="black",
                linestyle=":",
                linewidth=1.2,
                label=f"Ngưỡng dung sai ({dung_sai:.0e})",
            )
        else:
            ax.axhline(
                y=dung_sai,
                color="black",
                linestyle=":",
                linewidth=1.2,
                label=f"Ngưỡng dung sai ({dung_sai:.0e})",
            )

    ax.set_xlabel(r"Số bước lặp $k$", fontsize=12)
    if dung_log_tu_nhien:
        ax.set_ylabel(r"$\ln(\|u_k - u^*\|_2)$", fontsize=12)
    else:
        ax.set_ylabel(r"Sai số số học $\|u_k - u^*\|_2$", fontsize=12)

    ax.set_title(tieu_de, fontsize=12.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc=vi_tri_chu_giai, fontsize=9.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=200)
    plt.close(fig)

    return duong_dan_luu


def ve_so_sanh_theo_thoi_gian(
    danh_sach_ket_qua,
    dung_sai,
    tieu_de,
    duong_dan_luu,
    dung_log_tu_nhien=False,
    vi_tri_chu_giai="best",
):
    """Vẽ so sánh sai số ||u_k - u*||_2 theo thời gian CPU (giây) của nhiều thuật toán.

    Tham số đầu vào:
        danh_sach_ket_qua: Danh sách các từ điển, mỗi phần tử đại diện cho một đường vẽ:
            - "nhan": chuỗi chú giải hiển thị trong legend
            - "sai_so": mảng NumPy 1 chiều chứa ||u_k - u*||_2
            - "thoi_gian_lich_su": mảng NumPy 1 chiều lưu thời gian CPU (giây) tại mỗi bước
            - "mau" (tùy chọn): màu đường vẽ
            - "kieu_duong" (tùy chọn): kiểu nét vẽ ("-", "--", "-.", ":")
        dung_sai: Ngưỡng dung sai dừng (vẽ thành đường nằm ngang tham chiếu).
        tieu_de: Tiêu đề tiếng Việt của biểu đồ.
        duong_dan_luu: Đường dẫn file ảnh đầu ra.
        dung_log_tu_nhien: Nếu True thì vẽ ln(||u_k - u*||_2) trên trục tuyến tính;
            nếu False thì vẽ ||u_k - u*||_2 trên trục log cơ số 10 (semilogy).

    Giá trị trả về:
        Đối tượng Path trỏ tới file ảnh đã lưu.
    """
    duong_dan_luu = Path(duong_dan_luu)
    duong_dan_luu.parent.mkdir(parents=True, exist_ok=True)

    mau_mac_dinh = ["tab:blue", "tab:red", "tab:green", "tab:purple"]
    kieu_mac_dinh = ["-", "--", "-.", ":"]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    for chi_so, muc in enumerate(danh_sach_ket_qua):
        sai_so = np.asarray(muc["sai_so"], dtype=float)
        sai_so_an_toan = np.maximum(sai_so, 1e-16)
        thoi_gian = np.asarray(muc["thoi_gian_lich_su"], dtype=float)

        mau = muc.get("mau", mau_mac_dinh[chi_so % len(mau_mac_dinh)])
        kieu_duong = muc.get("kieu_duong", kieu_mac_dinh[chi_so % len(kieu_mac_dinh)])

        if dung_log_tu_nhien:
            ax.plot(
                thoi_gian,
                np.log(sai_so_an_toan),
                color=mau,
                linestyle=kieu_duong,
                linewidth=1.8,
                label=muc["nhan"],
            )
        else:
            ax.semilogy(
                thoi_gian,
                sai_so_an_toan,
                color=mau,
                linestyle=kieu_duong,
                linewidth=1.8,
                label=muc["nhan"],
            )

    # Vẽ đường ngang biểu diễn ngưỡng dung sai dừng
    if dung_sai is not None and dung_sai > 0.0:
        if dung_log_tu_nhien:
            ax.axhline(
                y=float(np.log(dung_sai)),
                color="black",
                linestyle=":",
                linewidth=1.2,
                label=f"Ngưỡng dung sai ({dung_sai:.0e})",
            )
        else:
            ax.axhline(
                y=dung_sai,
                color="black",
                linestyle=":",
                linewidth=1.2,
                label=f"Ngưỡng dung sai ({dung_sai:.0e})",
            )

    ax.set_xlabel("Thời gian thực (giây)", fontsize=12)
    if dung_log_tu_nhien:
        ax.set_ylabel(r"$\ln(\|u_k - u^*\|_2)$", fontsize=12)
    else:
        ax.set_ylabel(r"Sai số số học $\|u_k - u^*\|_2$", fontsize=12)

    ax.set_title(tieu_de, fontsize=12.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc=vi_tri_chu_giai, fontsize=9.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(duong_dan_luu, dpi=200)
    plt.close(fig)

    return duong_dan_luu
