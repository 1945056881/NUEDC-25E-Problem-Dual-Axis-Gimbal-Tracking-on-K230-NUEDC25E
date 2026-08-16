import time, os, gc, math
from media.sensor import *
from media.display import *
from media.media import *
import cv_lite
from machine import UART, FPIOA

##带工程修正
CENTER_CIRCLE_OFFSET_X = 0
CENTER_CIRCLE_OFFSET_Y = 0

btrial=8
##-向上   +向下
#指的是光点往哪里调

# ====== 描圆参数 ======
TRACE_RADIUS   = 0         # 描哪个圆: 20 / 40 / 60 / 80 (mm)
TRACE_LAP_TIME = 16        # 每圈时间（秒），0=暂停
TRACE_COLOR    = (255, 0, 0) # 描点颜色
TRACE_SIZE     = 6          # 描点十字大小
# 靶标尺寸 (mm) — 根据检测到内/外矩形自动选用
RECT_W_MM_INNER = 280.0   # 内矩形宽
RECT_H_MM_INNER = 193.0   # 内矩形高
RECT_W_MM_OUTER = 297.0   # 外矩形宽
RECT_H_MM_OUTER = 210.0   # 外矩形高
RECT_W_MM = 261.0         # 旧值，兼容保留（不再使用）
RECT_H_MM = 174.0
HOLD_MAX      = 12          # 丢帧保持帧数（~0.3s @90fps）
CIRCLE_COLORS = {           # 四层同心圆颜色
    20: (255, 255, 0),      # 黄色
    40: (255, 0, 255),      # 品红
    60: (0, 255, 255),      # 青色
    80: (255, 165, 0),      # 橙色
}




#screen to motor
k_motor_x = 0.095
k_motor_y = 0.065

# 启动与限位
START_DELAY_MS = 300   # 启动延迟，给复位留时间
PULSE_LIMIT = 400       # 脉冲限位，超过零点±400则停
PULSES_PER_REV = 3200   # 16细分 每圈脉冲


fpioa = FPIOA()
fpioa.set_function(5, fpioa.UART2_TXD)
fpioa.set_function(6, fpioa.UART2_RXD)
uart2 = UART(2, baudrate=115200)

cam_w = 640
cam_h = 480

ST7701_w = 800
ST7701_h = 480

display_x = (ST7701_w - cam_w) // 2
display_y = (ST7701_h - cam_h) // 2

screen_center_x = cam_w // 2
screen_center_y = (cam_h // 2)

# 中心点圆圈偏移（调节用）




sensor = None

# 新协议格式: [addr, 0xF6, dir, velH, velL, acc, snF, 0x6B]
def send_order(addr_, dir_, vel_):
    cmd = bytes([addr_ & 0xFF, 0xF6, dir_ & 0xFF,
                 (vel_ >> 8) & 0xFF, vel_ & 0xFF,
                 0,    # acc=0 直接启动不入斜坡
                 0,    # snF=0 直接执行
                 0x6B])
    uart2.write(cmd)

def send_stop(addr_):
    uart2.write(bytes([addr_ & 0xFF, 0xFE, 0x98, 0x00, 0x6B]))

# ====== 描圆辅助函数 ======
def sort_corners_tl_tr_br_bl(corners):
    """将4个角点排序为 [左上, 右上, 右下, 左下]"""
    # corners: [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
    sorted_y = sorted(corners, key=lambda p: p[1])
    top = sorted(sorted_y[:2], key=lambda p: p[0])      # 上面两个按x升序 → tl, tr
    bottom = sorted(sorted_y[2:], key=lambda p: p[0], reverse=True)  # 下面两个按x降序 → br, bl
    return [top[0], top[1], bottom[0], bottom[1]]  # [tl, tr, br, bl]

def compute_homography(src_pts, dst_pts):
    """DLT法计算3x3单应矩阵 H，src_pts→dst_pts（4对点）"""
    n = 8
    # 构造增广矩阵 M = [A | b]，8x9
    M = []
    for i in range(4):
        X, Y = src_pts[i][0], src_pts[i][1]
        x, y = dst_pts[i][0], dst_pts[i][1]
        M.append([X, Y, 1.0, 0, 0, 0, -x*X, -x*Y, x])
        M.append([0, 0, 0, X, Y, 1.0, -y*X, -y*Y, y])

    # 高斯消元（部分主元）
    for col in range(n):
        # 选主元
        pivot = col
        max_v = abs(M[col][col])
        for row in range(col+1, n):
            v = abs(M[row][col])
            if v > max_v:
                max_v = v
                pivot = row
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
        # 消元
        piv_val = M[col][col]
        if abs(piv_val) < 1e-12:
            piv_val = 1e-12
        for row in range(col+1, n):
            factor = M[row][col] / piv_val
            if factor != 0:
                for j in range(col, n+1):
                    M[row][j] -= factor * M[col][j]

    # 回代
    h = [0.0] * n
    for i in range(n-1, -1, -1):
        s = M[i][n]
        for j in range(i+1, n):
            s -= M[i][j] * h[j]
        h[i] = s / M[i][i]

    return [
        [h[0], h[1], h[2]],
        [h[3], h[4], h[5]],
        [h[6], h[7], 1.0],
    ]

def transform_point(H, wx, wy):
    """单应矩阵变换：(世界坐标) → (图像坐标)"""
    u = H[0][0]*wx + H[0][1]*wy + H[0][2]
    v = H[1][0]*wx + H[1][1]*wy + H[1][2]
    w = H[2][0]*wx + H[2][1]*wy + H[2][2]
    if abs(w) < 1e-6:
        w = 1e-6
    return (int(u/w + 0.5), int(v/w + 0.5))

def is_inner_rect(img_np, r, cam_w, cam_h):
    """
    判断矩形是否为环形靶标的内矩形。
    内矩形特征：每条边中点向内4像素→白色(>128)，向外4像素→黑色(<128)
    r = [x, y, w, h, c0x, c0y, c1x, c1y, c2x, c2y, c3x, c3y]
    返回: (bool, int) = (是内矩形, 匹配得分0-4)
    """
    # 四个角点按顺序: 0-1-2-3
    corners = [(r[4], r[5]), (r[6], r[7]), (r[8], r[9]), (r[10], r[11])]
    # 四条边: (0,1), (1,2), (2,3), (3,0)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]

    score = 0
    for i0, i1 in edges:
        # 边中点
        mx = (corners[i0][0] + corners[i1][0]) // 2
        my = (corners[i0][1] + corners[i1][1]) // 2
        # 边的方向向量
        ex = corners[i1][0] - corners[i0][0]
        ey = corners[i1][1] - corners[i0][1]
        # 法向量（指向外侧: 旋转 -90°，即 (ey, -ex) 然后归一方向指向远离中心）
        nx = ey
        ny = -ex
        # 归一化
        nlen = int((nx * nx + ny * ny) ** 0.5)
        if nlen < 1:
            continue
        # 确保法向量指向远离矩形中心的方向
        cx_all = (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]) // 4
        cy_all = (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) // 4
        to_center_x = cx_all - mx
        to_center_y = cy_all - my
        # 如果法向量指向中心，翻转
        if nx * to_center_x + ny * to_center_y > 0:
            nx = -nx
            ny = -ny
        # 向外采样4像素，向内采样4像素
        sx_out = mx + nx * 4 // nlen
        sy_out = my + ny * 4 // nlen
        sx_in = mx - nx * 4 // nlen
        sy_in = my - ny * 4 // nlen

        ok_in = False
        ok_out = False
        if 0 <= sx_in < cam_w and 0 <= sy_in < cam_h:
            if img_np[sy_in][sx_in] > 128:   # 向内→白（靶心）
                ok_in = True
        if 0 <= sx_out < cam_w and 0 <= sy_out < cam_h:
            if img_np[sy_out][sx_out] < 128:  # 向外→黑（环）
                ok_out = True
        if ok_in and ok_out:
            score += 1

    return (score >= 3, score)


# 预计算四个圆的世界坐标点（每10°一个，36段），避免每帧重复sin/cos
_CIRCLE_WORLD_PTS = {}
for _r in [20, 40, 60, 80]:
    _pts = []
    for _deg in range(0, 361, 10):
        _rad = math.radians(_deg)
        _pts.append((_r * math.cos(_rad), _r * math.sin(_rad)))
    _CIRCLE_WORLD_PTS[_r] = _pts

try:
    sensor = Sensor(id=2, fps=90)
    sensor.reset()
    sensor.set_hmirror(True)
    sensor.set_vflip(True)
    sensor.set_framesize(width=cam_w, height=cam_h)
    sensor.set_pixformat(Sensor.GRAYSCALE)

    Display.init(Display.ST7701, width=ST7701_w, height=ST7701_h, to_ide=True)
    MediaManager.init()
    sensor.run()

    # 使能两个电机 (addr=1 X轴, addr=2 Y轴)
    uart2.write(bytes([1, 0xF3, 0xAB, 0x01, 0x00, 0x6B]))  # enable X
    time.sleep_ms(10)
    uart2.write(bytes([2, 0xF3, 0xAB, 0x01, 0x00, 0x6B]))  # enable Y

    # 配置回零速度（慢速，保存到EEPROM，只需设一次）
    HOME_VEL = 30  # 回零转速 RPM
    home_cfg = bytes([0x4C, 0xAE, 0x01,               # cmd + svF=保存
                      0x00,                           # o_mode=0
                      0x00,                           # o_dir=0
                      0x00, (HOME_VEL & 0xFF),        # o_vel
                      0x00, 0x00, 0x13, 0x88,         # o_tm=5000ms
                      0x00, 0x32,                     # sl_vel=50
                      0x00, 0x64,                     # sl_ma=100
                      0x01, 0xF4,                     # sl_ms=500
                      0x00,                           # potF=0
                      0x6B])
    uart2.write(bytes([1]) + home_cfg)
    time.sleep_ms(10)
    uart2.write(bytes([2]) + home_cfg)
    time.sleep_ms(10)

    # 触发两个电机回零（上电不复位时手动复位）
    print("触发电机回零...")
    uart2.write(bytes([1, 0x9A, 0x00, 0x00, 0x6B]))  # X轴回零
    time.sleep_ms(10)
    uart2.write(bytes([2, 0x9A, 0x00, 0x00, 0x6B]))  # Y轴回零
    print(f"等待回零完成 {START_DELAY_MS}ms ...")
    time.sleep_ms(START_DELAY_MS)
    print("回零完成，零点已记录")

    # 估算位置跟踪（脉冲），零点=0
    est_pos_x = 0
    est_pos_y = 0

    clock = time.clock()

    # 停转标记：err归零时发一次停转指令，避免重复发送
    x_was_moving = False
    y_was_moving = False

    # 1阶低通滤波器EMA初始化（整数，alpha = ALPHA_NUM / ALPHA_DEN）
    filtered_err_x = 0
    filtered_err_y = 0
    ALPHA_NUM = 7   # 新值权重，调小→滤波更强/响应更慢，调大→滤波更弱/响应更快
    ALPHA_DEN = 10  # 分母，保持10

    canny_thresh1      = 50
    canny_thresh2      = 150
    approx_epsilon     = 0.04
    area_min_ratio     = 0.001
    max_angle_cos      = 0.3
    gaussian_blur_size = 5

    # 丢帧保持：没有有效目标时维持上一帧位置
    lost_frames = 0
    target_lost = False  # 锁存标记：丢帧超限后置True，仅valid_target可清除
    hold_geo_x = screen_center_x
    hold_geo_y = screen_center_y
    hold_target_x = screen_center_x + CENTER_CIRCLE_OFFSET_X
    hold_target_y = screen_center_y + CENTER_CIRCLE_OFFSET_Y
    hold_offset_y = 0
    hold_area = 0
    hold_midline_len = 0
    hold_corners = None   # 保存角点用于单应矩阵

    # 描圆状态初始化
    trace_angle = 0.0          # 描点当前角度（弧度），无限累加
    last_tick_ms = time.ticks_ms()
    H_matrix = None            # 当前单应矩阵

    while True:
        clock.tick()
        img = sensor.snapshot()
        img_np = img.to_numpy_ref()

        rects = cv_lite.grayscale_find_rectangles_with_corners(
            [cam_h, cam_w], img_np,
            canny_thresh1, canny_thresh2,
            approx_epsilon,
            area_min_ratio,
            max_angle_cos,
            gaussian_blur_size
        )

        # 1. 预设默认目标为屏幕中心
        geo_x = screen_center_x
        geo_y = screen_center_y

        # 瞄准点，不是屏幕中心
        target_x = screen_center_x + CENTER_CIRCLE_OFFSET_X
        target_y = screen_center_y + CENTER_CIRCLE_OFFSET_Y
        area = 0
        midline_len = 0
        offset_y = 0
        dir_x = 0
        dx = 0
        valid_target = False

        # 描点默认值（无H矩阵时，误差=0不驱动电机）
        tpx = target_x
        tpy = target_y

        # 矩形选择默认值
        best_r = None
        best_is_inner = False

        if rects:
            # 2. 优先选内矩形（环形靶标内部白底），否则选最大矩形
            best_r = None
            best_is_inner = False
            for rr in rects:
                rr_area = rr[2] * rr[3]
                if rr_area < 6000:
                    continue
                is_inner, score = is_inner_rect(img_np, rr, cam_w, cam_h)
                # 优先内矩形；同类型选面积大的
                if best_r is None:
                    best_r = rr
                    best_is_inner = is_inner
                elif is_inner and not best_is_inner:
                    best_r = rr
                    best_is_inner = True
                elif is_inner == best_is_inner and rr_area > best_r[2] * best_r[3]:
                    best_r = rr

            if best_r is not None:
                r = best_r
                area = r[2] * r[3]
                valid_target = True
                # 内矩形画绿框，外矩形画白框
                rect_color = (0, 255, 0) if best_is_inner else (255, 255, 255)
                img.draw_rectangle(r[0], r[1], r[2], r[3], color=rect_color, thickness=2)
                img.draw_cross(r[4],  r[5],  color=(255, 255, 255), size=5, thickness=2)
                img.draw_cross(r[6],  r[7],  color=(255, 255, 255), size=5, thickness=2)
                img.draw_cross(r[8],  r[9],  color=(255, 255, 255), size=5, thickness=2)
                img.draw_cross(r[10], r[11], color=(255, 255, 255), size=5, thickness=2)
                # 保存原始角点（用于单应矩阵计算）
                rect_corners = [(r[4], r[5]), (r[6], r[7]), (r[8], r[9]), (r[10], r[11])]
                # 两条对角线交点（真正的透视中心）
                x1, y1 = r[4], r[5]    # corner 0
                x2, y2 = r[8], r[9]    # corner 2 (对角)
                x3, y3 = r[6], r[7]    # corner 1
                x4, y4 = r[10], r[11]  # corner 3 (对角)
                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                if abs(denom) < 1e-6:
                    denom = 1e-6
                geo_x = int(((x1*y2 - y1*x2)*(x3 - x4) - (x1 - x2)*(x3*y4 - y3*x4)) / denom)
                geo_y = int(((x1*y2 - y1*x2)*(y3 - y4) - (y1 - y2)*(x3*y4 - y3*x4)) / denom)
                # 画出几何中心（红色十字）
                img.draw_cross(geo_x, geo_y, color=(255, 0, 0), size=6, thickness=2)
                # 画出两条对角线
                img.draw_line(r[4], r[5], r[8], r[9], color=(255, 255, 0), thickness=1)
                img.draw_line(r[6], r[7], r[10], r[11], color=(255, 255, 0), thickness=1)

                # 计算上下两条边中点连线的长度
                corners = [(r[4], r[5]), (r[6], r[7]), (r[8], r[9]), (r[10], r[11])]
                corners.sort(key=lambda c: c[1])  # 按 Y 排序
                # 上边中点（Y 最小的两个角的中点）
                top_mid_x = (corners[0][0] + corners[1][0]) // 2
                top_mid_y = (corners[0][1] + corners[1][1]) // 2
                # 下边中点（Y 最大的两个角的中点）
                bot_mid_x = (corners[2][0] + corners[3][0]) // 2
                bot_mid_y = (corners[2][1] + corners[3][1]) // 2
                # 连线长度
                dx_mid = top_mid_x - bot_mid_x
                dy_mid = top_mid_y - bot_mid_y
                midline_len = int((dx_mid * dx_mid + dy_mid * dy_mid) ** 0.5)
                offset_y = int(-0.05 * midline_len + 6)
                # 真实瞄准点 = 屏幕中心 + 视差修正
                midline_len = int((dx_mid * dx_mid + dy_mid * dy_mid) ** 0.5)

                offset_y = int(-0.05 * midline_len + btrial)

                # 真实瞄准点
                target_x = screen_center_x + CENTER_CIRCLE_OFFSET_X
                target_y = screen_center_y + offset_y



                # 保存有效值用于丢帧保持
                hold_geo_x = geo_x
                hold_geo_y = geo_y
                hold_target_x = target_x
                hold_target_y = target_y
                hold_offset_y = offset_y
                hold_area = area
                hold_midline_len = midline_len
                hold_corners = rect_corners

                # 画出上下中点连线
                img.draw_line(top_mid_x, top_mid_y, bot_mid_x, bot_mid_y,
                              color=(0, 255, 0), thickness=2)
                img.draw_cross(top_mid_x, top_mid_y, color=(0, 255, 0), size=4, thickness=1)
                img.draw_cross(bot_mid_x, bot_mid_y, color=(0, 255, 0), size=4, thickness=1)

        # 丢帧保持：无有效目标时沿用上一帧的值
        if valid_target:
            lost_frames = 0
            target_lost = False          # 重新捕获目标，解锁
        elif lost_frames < HOLD_MAX:
            lost_frames += 1
            geo_x = hold_geo_x
            geo_y = hold_geo_y
            target_x = hold_target_x
            target_y = hold_target_y
            offset_y = hold_offset_y
            area = hold_area
            midline_len = hold_midline_len
        else:
            # 超过保持帧数，锁存丢靶状态，清零所有追踪变量
            target_lost = True
            hold_corners = None
            H_matrix = None
            filtered_err_x = 0
            filtered_err_y = 0
            dx = 0
            dy = 0

        # 绘制瞄准点（黑色十字，固定在屏幕中轴线上，Y偏移）
        img.draw_cross(
             screen_center_x + CENTER_CIRCLE_OFFSET_X,
              screen_center_y + offset_y,
              color=(0,0,0),
               size=10,
              thickness=2
                 )

        # ====== 描圆：四层同心畸变圆 + 描点 ======
        if hold_corners is not None and not target_lost:
            # 排序角点并计算单应矩阵 H（世界→图像）
            sorted_corners = sort_corners_tl_tr_br_bl(hold_corners)
            # 根据内/外矩形选用正确的靶标尺寸
            if best_is_inner:
                hw = RECT_W_MM_INNER / 2.0
                hh = RECT_H_MM_INNER / 2.0
            else:
                hw = RECT_W_MM_OUTER / 2.0
                hh = RECT_H_MM_OUTER / 2.0
            world_corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]  # tl,tr,br,bl
            H_matrix = compute_homography(world_corners, sorted_corners)

            # 用H算出真正的对角线交点（透视投影下的精确中心），覆盖geo_x,geo_y使电机追踪正确
            geo_x, geo_y = transform_point(H_matrix, 0, 0)

            # 画四层同心圆
            for radius in [20, 40, 60, 80]:
                color = CIRCLE_COLORS[radius]
                pts = _CIRCLE_WORLD_PTS[radius]
                prev_px = None
                for (wx, wy) in pts:
                    px, py = transform_point(H_matrix, wx, wy)
                    if prev_px is not None:
                        img.draw_line(prev_px[0], prev_px[1], px, py, color=color, thickness=2)
                    prev_px = (px, py)

            # 描点：基于真实时间的角度累加
            if TRACE_LAP_TIME > 0:
                now = time.ticks_ms()
                dt = time.ticks_diff(now, last_tick_ms) / 1000.0  # 秒
                last_tick_ms = now
                trace_angle += dt / TRACE_LAP_TIME * 2.0 * math.pi
                # 防止浮点无限增长
                if trace_angle > 1e8:
                    trace_angle -= 2.0 * math.pi * int(trace_angle / (2.0 * math.pi))

            # 描点世界坐标 → 图像坐标
            twx = TRACE_RADIUS * math.cos(trace_angle)
            twy = TRACE_RADIUS * math.sin(trace_angle)
            tpx, tpy = transform_point(H_matrix, twx, twy)
            img.draw_cross(tpx, tpy, color=TRACE_COLOR, size=TRACE_SIZE, thickness=2)

        # X误差计算（瞄准点追踪描点，丢靶时强制清零）
        raw_err_x = tpx - target_x
        if not target_lost and abs(raw_err_x) >= 3:
            filtered_err_x = (ALPHA_NUM * raw_err_x + (ALPHA_DEN - ALPHA_NUM) * filtered_err_x) // ALPHA_DEN
            if filtered_err_x >= 0:
                dir_x = 1
                dx = filtered_err_x
            else:
                dir_x = 0
                dx = -filtered_err_x
            dx = dx * k_motor_x
        else:
            dx = 0

        # ====== X轴电机控制（唯一出口，任何X轴指令只从这里发出） ======
        if target_lost:
            # 丢靶：只发停转指令
            send_stop(1)
            x_was_moving = False
            est_pos_x = 0  # 重置位置估算
        elif dx != 0:
            try:
                rpm = max(1, int(dx))
                delta = rpm * PULSES_PER_REV // 5400
                if dir_x == 0:
                    if est_pos_x + delta > PULSE_LIMIT:
                        rpm = 0
                    else:
                        est_pos_x += delta
                else:
                    if est_pos_x - delta < -PULSE_LIMIT:
                        rpm = 0
                    else:
                        est_pos_x -= delta
                if rpm > 0:
                    send_order(1, dir_x, rpm)
                    x_was_moving = True
            except Exception as e:
                print("Xerr:", e)
        elif x_was_moving:
            # 正常追踪时误差归零，停转一次
            send_stop(1)
            x_was_moving = False

        # 画面绘制
        img.draw_circle(
                screen_center_x,
                screen_center_y,
               4,
               color=(0,0,0),
                thickness=2,
               fill=False
                )
        img.draw_string_advanced(0, 0, 30, f"FPS:{clock.fps():.3f}" , color=(0, 0, 0))
        img.draw_string_advanced(0, 40, 30,
            "inner" if best_is_inner else ("outer" if best_r is not None else "none"),
            color=(0, 180, 0) if best_is_inner else (0, 0, 0))
        img.draw_string_advanced(0, 80, 30, f"midline:{midline_len}" , color=(0, 0, 0))
        img.draw_string_advanced(0, 120, 30, f"offset_y:{offset_y}" , color=(0, 0, 0))
        img.draw_string_advanced(0, 160, 30,
             f"err_x:{tpx-target_x}  err_y:{-(tpy-target_y)}",
             color=(0, 0, 0))
        img.draw_string_advanced(0, 200, 30,
             f"lost:{lost_frames}/{HOLD_MAX}",
             color=(0, 0, 0))

        # 丢靶大字提示
        if target_lost:
            img.draw_string_advanced(
                screen_center_x - 60, screen_center_y - 15,
                40, "LOST", color=(255, 0, 0))

        Display.show_image(img, x=display_x, y=display_y)

        # Y误差计算：瞄准点 追踪 描点，丢靶时强制清零
        raw_err_y = target_y - tpy
        dir_y = 0
        dy = 0
        if not target_lost and abs(raw_err_y) >= 3:
            filtered_err_y = (ALPHA_NUM * raw_err_y + (ALPHA_DEN - ALPHA_NUM) * filtered_err_y) // ALPHA_DEN
            if filtered_err_y >= 0:
                dir_y = 0
                dy = filtered_err_y
            else:
                dir_y = 1
                dy = -filtered_err_y
            dy = dy * k_motor_y
        else:
            dy = 0

        # ====== Y轴电机控制（唯一出口，任何Y轴指令只从这里发出） ======
        if target_lost:
            # 丢靶：只发停转指令
            send_stop(2)
            y_was_moving = False
            est_pos_y = 0  # 重置位置估算
        elif dy != 0:
            try:
                rpm = max(1, int(dy))
                delta = rpm * PULSES_PER_REV // 5400
                if dir_y == 0:
                    if est_pos_y + delta > PULSE_LIMIT:
                        rpm = 0
                    else:
                        est_pos_y += delta
                else:
                    if est_pos_y - delta < -PULSE_LIMIT:
                        rpm = 0
                    else:
                        est_pos_y -= delta
                if rpm > 0:
                    send_order(2, dir_y, rpm)
                    y_was_moving = True
            except Exception as e:
                print("Yerr:", e)
        elif y_was_moving:
            # 正常追踪时误差归零，停转一次
            send_stop(2)
            y_was_moving = False

        gc.collect()

except KeyboardInterrupt:
    print("用户停止")
except Exception as e:
    print("程序异常：", e)
except:
    print("未知异常")
finally:
    if isinstance(sensor, Sensor):
        sensor.stop()
    Display.deinit()
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(100)
    MediaManager.deinit()
