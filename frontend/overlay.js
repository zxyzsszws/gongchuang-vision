// 在原始画面上按 frame 消息里的坐标画标记：
// 任务 3 的 ROI 橙色虚线框、圆靶青色细圈、主圆绿色粗圈、区域按认出的颜色、二维码黄框。

// 色号 → 画图颜色，与 hello.labels.colors 里的 hex 配色约定一致（视觉端定义是 BGR，
// 这里是 RGB）。这里另备一份作为 hello 尚未到达时的缺省；「没认出颜色」的区域画灰色，
// 而 0 号色恰好也是灰的。
const COLOR_RGB = { 1: "#f03c3c", 2: "#fac83c", 3: "#7878fa", 4: "#3cdc3c",
                    5: "#c8c8c8", 6: "#3ce6e6" };
const CYAN = "#3cc8e6";
const GREEN = "#3cdc3c";
const ORANGE = "#ff9f3c";
const YELLOW = "#ffdc3c";
const WHITE = "#f5f5f5";
const DIM = "#505050";

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

/** 画面显示的尺寸与「画面像素 → 画布像素」的换算。 */
export function fitRect(frameSize, w, h) {
  if (!frameSize || frameSize[0] <= 0 || frameSize[1] <= 0) {
    return { w, h, k: 1, empty: true };
  }
  return { w, h, k: w / frameSize[0], empty: false };
}

/** 把 frame 的标记画到 ctx 上。`rect` 来自 fitRect。 */
export function drawFrame(ctx, frame, rect, image) {
  const { k, w, h } = rect;
  ctx.save();
  if (image) {
    ctx.drawImage(image, 0, 0, w, h);
  } else {
    ctx.fillStyle = "#262626";
    ctx.fillRect(0, 0, w, h);
    // 没有画面时画网格，方便估像素距离
    ctx.strokeStyle = "rgba(80,80,80,0.8)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x < w; x += 50 * k) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
    for (let y = 0; y < h; y += 50 * k) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
    ctx.stroke();
  }
  if (!frame) return ctx.restore();

  const X = (x) => x * k;
  const Y = (y) => y * k;
  // 字号只看屏幕：画面缩放系数再小，字也要看得清；再大，字也不该跟着变成巨幅
  const font = 13;
  ctx.font = `${font}px ui-monospace, Consolas, monospace`;
  ctx.textBaseline = "alphabetic";

  // 标签的落点按「整段文字」夹在画面内：区域贴着画面边缘时，标签的左端点在
  // 画面里、右半截却伸到外面，看上去像被裁掉了
  const label = (text, x, y, color) => {
    if (!text) return;
    const pad = 3;
    const tw = ctx.measureText(text).width;
    const bx = Math.max(0, Math.min(w - tw - pad * 2, X(x)));
    const by = Math.max(font, Math.min(h - 4, Y(y)));
    ctx.fillStyle = "rgba(0,0,0,0.75)";
    ctx.fillRect(bx, by - font, tw + pad * 2, font + pad);
    ctx.fillStyle = color;
    ctx.fillText(text, bx + pad, by - pad + 1);
  };
  const circle = (c, r, color, width) => {
    if (!c || !isNum(c[0]) || !isNum(c[1]) || !isNum(r)) return;
    ctx.beginPath();
    ctx.arc(X(c[0]), Y(c[1]), Math.max(1, r * k), 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  };

  // 光轴：所有像素偏移都相对它
  ctx.strokeStyle = "rgba(245,245,245,0.9)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2 - 8, h / 2); ctx.lineTo(w / 2 + 8, h / 2);
  ctx.moveTo(w / 2, h / 2 - 8); ctx.lineTo(w / 2, h / 2 + 8);
  ctx.stroke();

  // 任务 3 的检测 ROI：配置了 target.roi 就画实际裁剪框；没配置时是整幅画面
  const roi = frame.roi;
  if (Array.isArray(roi) && roi.length === 4 && roi.every(isNum)
      && roi[2] > 0 && roi[3] > 0) {
    const [rx, ry, rw, rh] = roi;
    ctx.save();
    ctx.strokeStyle = ORANGE;
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 5]);
    ctx.strokeRect(X(rx), Y(ry), rw * k, rh * k);
    ctx.restore();
    const [fw, fh] = frame.frame_size || [];
    const full = rx <= 0 && ry <= 0 && rw >= fw && rh >= fh;
    label(full ? "ROI full" : `ROI ${fmt(rx, 0)},${fmt(ry, 0)} ${fmt(rw, 0)}x${fmt(rh, 0)}`,
          rx + 4, ry + 18, ORANGE);
  }

  // 同心圆靶
  for (const t of frame.targets || []) {
    if (t.main) continue;                       // 主圆下面粗画一次
    circle(t.center, t.radius_px, CYAN, 1);
    if (t.center) label(`T r=${fmt(t.radius_px, 0)} n=${t.rings ?? "-"}`,
                        t.center[0] + 5, t.center[1] - 5, CYAN);
  }
  const main = (frame.targets || []).find((t) => t.main);
  if (main) {
    circle(main.center, main.radius_px, GREEN, 2);
    if (main.center) {
      const cx = w / 2 / k, cy = h / 2 / k;     // 画面坐标里的光轴
      ctx.beginPath();
      ctx.moveTo(w / 2, h / 2);
      ctx.lineTo(X(main.center[0]), Y(main.center[1]));
      ctx.strokeStyle = GREEN;
      ctx.lineWidth = 1;
      ctx.stroke();
      label(`MAIN r=${fmt(main.radius_px, 1)} n=${main.rings ?? "-"}`,
            main.center[0] - main.radius_px, main.center[1] - main.radius_px - 8, GREEN);
    }
  }

  // 转盘三个区域：圆与读数；本帧参与 motion 计算的区域画出颜色掩膜轮廓
  const motionRegions = new Set((frame.motion_regions || []).filter(isNum));
  const motionContours = new Map();
  for (const item of frame.motion_contours || []) {
    if (!item || !isNum(item.index)) continue;
    motionRegions.add(item.index);
    motionContours.set(item.index, item.contours || []);
  }
  const polygon = (pts) => {
    const valid = (pts || []).filter((p) => p && isNum(p[0]) && isNum(p[1]));
    if (valid.length < 3) return;
    ctx.beginPath();
    ctx.moveTo(X(valid[0][0]), Y(valid[0][1]));
    for (const p of valid.slice(1)) ctx.lineTo(X(p[0]), Y(p[1]));
    ctx.closePath();
    ctx.strokeStyle = ORANGE;
    ctx.lineWidth = 2;
    ctx.stroke();
  };
  for (const r of frame.regions || []) {
    const known = r.color > 0;
    const inMotion = motionRegions.has(r.index);
    const regionColor = known ? COLOR_RGB[r.color] || WHITE : DIM;
    circle(r.center, r.radius, regionColor, 2);
    for (const pts of motionContours.get(r.index) || []) polygon(pts);
    if (!r.center) continue;
    const top = `R${r.index} ${known ? `c${r.color} ${fmt(r.fraction, 2)}` : "-"}` +
      (inMotion ? " · MOTION" : "");
    label(top, r.center[0] - r.radius, r.center[1] - r.radius - 6,
          inMotion ? ORANGE : regionColor);
  }

  // 位姿（最近一次解算）
  const pose = frame.pose;
  if (pose && pose.ok && pose.origin_px) {
    const [ox, oy] = pose.origin_px;
    const th = (pose.yaw_deg || 0) * Math.PI / 180;
    ctx.lineWidth = 2;
    for (const [ux, uy, name] of [[-Math.cos(th), Math.sin(th), "X"],
                                  [Math.sin(th), Math.cos(th), "Y"]]) {
      const tx = ox + ux * 70, ty = oy + uy * 70;
      ctx.beginPath();
      ctx.moveTo(X(ox), Y(oy)); ctx.lineTo(X(tx), Y(ty));
      ctx.strokeStyle = "#e63ce6";
      ctx.stroke();
      label(name, tx + 4, ty + 14, "#e63ce6");
    }
    ctx.beginPath();
    ctx.arc(X(ox), Y(oy), 5, 0, Math.PI * 2);
    ctx.strokeStyle = "#e63ce6";
    ctx.stroke();
    if (pose.body_px) {
      const [bx, by] = pose.body_px;
      ctx.beginPath();
      ctx.moveTo(X(bx) - 9, Y(by)); ctx.lineTo(X(bx) + 9, Y(by));
      ctx.moveTo(X(bx), Y(by) - 9); ctx.lineTo(X(bx), Y(by) + 9);
      ctx.strokeStyle = YELLOW;
      ctx.lineWidth = 2;
      ctx.stroke();
      label(`BODY (${fmt(pose.x_mm, 0)},${fmt(pose.y_mm, 0)})mm yaw=${fmt(pose.yaw_deg, 1)}`,
            bx + 8, by - 8, YELLOW);
    }
  }

  // 二维码：沿角点连线
  ctx.lineWidth = 2;
  ctx.strokeStyle = YELLOW;
  for (const [i, box] of (frame.qr?.boxes || []).entries()) {
    const pts = (box.points || []).filter((p) => p && isNum(p[0]) && isNum(p[1]));
    if (pts.length < 3) continue;
    ctx.beginPath();
    ctx.moveTo(X(pts[0][0]), Y(pts[0][1]));
    for (const p of pts.slice(1)) ctx.lineTo(X(p[0]), Y(p[1]));
    ctx.closePath();
    ctx.stroke();
    const minX = Math.min(...pts.map((p) => p[0]));
    const minY = Math.min(...pts.map((p) => p[1]));
    label(`QR${i + 1}${box.text ? " " + box.text : " (not decoded)"}`,
          minX, minY - 6, YELLOW);
  }

  ctx.restore();
}

function fmt(v, digits) {
  return isNum(v) ? v.toFixed(digits) : "-";
}

/** 没有 frame 也没连上时显示的一句话。 */
export function drawNotice(ctx, rect, text) {
  ctx.save();
  ctx.fillStyle = "#262626";
  ctx.fillRect(0, 0, rect.w, rect.h);
  ctx.fillStyle = "#f03c3c";
  ctx.font = "15px ui-monospace, Consolas, monospace";
  ctx.fillText(text, 16, 40);
  ctx.restore();
}
