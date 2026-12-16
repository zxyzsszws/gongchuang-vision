"""二维码检出：``locate_qr`` 要同时给出文本与角点。

叠加图要把码框起来，只知道「解出了什么」不够，还得知道「码在哪」；而这两样必须
来自同一次检出——各取一次的话，框与文本会对不上（框画在这一帧、文本却是另一帧
的），调扫码时看到的就成了假象。
"""
import cv2
import numpy as np

from src.algorithms.qr_decode import decode_qr, locate_qr

TEXT = "123+456+789+123"


def _qr_canvas(text=TEXT, size=600, scale=8):
    """白底画布中间贴一个放大的二维码，返回 ``(画布, (x, y, w, h))``。"""
    code = cv2.QRCodeEncoder.create().encode(text)
    code = cv2.resize(code, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_NEAREST)
    canvas = np.full((size, size, 3), 255, np.uint8)
    y = (size - code.shape[0]) // 2
    x = (size - code.shape[1]) // 2
    canvas[y:y + code.shape[0], x:x + code.shape[1]] = cv2.cvtColor(
        code, cv2.COLOR_GRAY2BGR)
    return canvas, (x, y, code.shape[1], code.shape[0])


def test_locate_qr_gives_text_and_corners_of_the_same_frame():
    canvas, (x, y, w, h) = _qr_canvas()
    found = locate_qr(canvas)
    assert len(found) == 1
    text, pts = found[0]
    assert text == TEXT
    assert pts.shape == (4, 2)
    # 角点要落在码的范围内（留几像素余量）：框歪了等于把别的东西也框进来
    assert x - 4 <= pts[:, 0].min() and pts[:, 0].max() <= x + w + 4
    assert y - 4 <= pts[:, 1].min() and pts[:, 1].max() <= y + h + 4


def test_locate_qr_returns_nothing_on_a_blank_frame():
    assert locate_qr(np.full((300, 300, 3), 255, np.uint8)) == []


def test_decode_qr_still_returns_only_the_text():
    """只解码的那条路不能因为加了 locate_qr 而变样。"""
    canvas, _ = _qr_canvas()
    assert decode_qr(canvas) == TEXT
