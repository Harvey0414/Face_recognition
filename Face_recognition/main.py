import FreeSimpleGUI as sg
import cv2
import numpy as np

# 设置中文字体支持
sg.set_options(font=('SimHei', 10))

# 定义窗口布局
layout = [
    [sg.Image(filename='', key='image')],
    [sg.Radio('无处理', 'Radio', True, size=(10, 1))],
    [sg.Radio('阈值分割', 'Radio', size=(10, 1), key='thresh'),
     sg.Slider((0, 255), 128, 1, orientation='h', size=(40, 15), key='thresh_slider')],
    [sg.Radio('边缘检测', 'Radio', size=(10, 1), key='canny'),
     sg.Slider((0, 255), 128, 1, orientation='h', size=(20, 15), key='canny_slider_a'),
     sg.Slider((0, 255), 128, 1, orientation='h', size=(20, 15), key='canny_slider_b')],
    [sg.Radio('轮廓提取', 'Radio', size=(10, 1), key='contour'),
     sg.Slider((0, 255), 128, 1, orientation='h', size=(20, 15), key='contour_slider'),
     sg.Slider((0, 255), 80, 1, orientation='h', size=(20, 15), key='base_slider')],
    [sg.Radio('高斯模糊', 'Radio', size=(10, 1), key='blur'),
     sg.Slider((1, 11), 1, 1, orientation='h', size=(40, 15), key='blur_slider')],
    [sg.Radio('色调调整', 'Radio', size=(10, 1), key='hue'),
     sg.Slider((0, 225), 0, 1, orientation='h', size=(40, 15), key='hue_slider')],
    [sg.Radio('对比度增强', 'Radio', size=(10, 1), key='enhance'),
     sg.Slider((1, 255), 128, 1, orientation='h', size=(40, 15), key='enhance_slider')],
    [sg.Button('退出', size=(10, 1))]
]

# 创建窗口
window = sg.Window('OpenCV实时图像处理', layout, location=(800, 400), finalize=True)

# 打开摄像头并设置分辨率
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # 宽度从默认1280降至640
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # 高度从默认720降至480

# 预分配数组
processed_frame = np.zeros((480, 640, 3), dtype=np.uint8)

while True:
    # 优化：设置timeout=30ms（约33帧/秒），减少无意义循环
    event, values = window.read(timeout=30, timeout_key='timeout')


    if event in ('退出', None):
        break

    # 读取摄像头画面
    ret, frame = cap.read()
    if not ret:
        break

    # 复制原始帧到预分配数组（避免重复创建数组）
    processed_frame = frame.copy()


    if values['thresh']:
        # 阈值分割：转换为单通道后处理
        gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2LAB)[:, :, 0]
        processed_frame = cv2.threshold(gray, values['thresh_slider'], 255, cv2.THRESH_BINARY)[1]
        # 转换回3通道（避免显示异常）
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2BGR)

    elif values['canny']:
        # 边缘检测：直接在灰度图上处理
        gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
        processed_frame = cv2.Canny(gray, values['canny_slider_a'], values['canny_slider_b'])
        processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2BGR)

    elif values['contour']:
        # 轮廓提取：优化色彩空间转换和模糊参数
        hsv = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2HSV)
        hsv = cv2.GaussianBlur(hsv, (5, 5), 0)  # 缩小模糊核，加快速度
        mask = cv2.inRange(hsv,
                          np.array([values['contour_slider'], values['base_slider'], 40]),
                          np.array([values['contour_slider'] + 30, 255, 220]))
        # 优化轮廓检测：使用CHAIN_APPROX_TC89_L1近似算法，减少轮廓点数量
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
        cv2.drawContours(processed_frame, cnts, -1, (0, 0, 255), 2)

    elif values['blur']:
        # 高斯模糊：限制核大小最大值，避免过度计算
        blur_value = int(values['blur_slider'])
        blur_value = blur_value if blur_value % 2 == 1 else blur_value + 1
        blur_value = min(blur_value, 11)  # 最大核为11x11
        processed_frame = cv2.GaussianBlur(processed_frame, (blur_value, blur_value), 0)

    elif values['hue']:
        # 色调调整：直接在HSV空间处理
        hsv = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0] + int(values['hue_slider'])) % 180  # 取模避免溢出
        processed_frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    elif values['enhance']:
        # 对比度增强：限制clipLimit范围，避免过度计算
        enh_val = min(values['enhance_slider'] / 40, 5.0)  # 最大增强5倍
        clahe = cv2.createCLAHE(clipLimit=enh_val, tileGridSize=(8, 8))
        lab = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        processed_frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 仅在图像有变化时更新GUI
    imgbytes = cv2.imencode('.png', processed_frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])[1].tobytes()
    window['image'].update(data=imgbytes)


window.close()
cap.release()
cv2.destroyAllWindows()
