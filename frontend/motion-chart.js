// 任务 2 的 motion（三区域主色块色号掩膜变化百分比）实时折线图。
// 数据来自 frame.motion（与任务 2 判据同源），门限来自 hello.config.turntable；
// 不依赖项目里任何其它文件。

export const MOTION_WINDOW_S = 12;

const BG = "#141414";
const GRID = "#303030";
const AXIS = "#505050";
const TEXT = "#9a9a9a";
const MOTION = "#3cc8e6";
const ON = "#ffdc3c";
const OFF = "#3cdc3c";
const FONT = '11px ui-monospace, Consolas, monospace';

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

function niceCeil(value) {
  if (!(value > 0)) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(value)));
  const steps = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
  for (const step of steps) {
    if (value <= step * exp) return step * exp;
  }
  return 10 * exp;
}

function tickText(value, maxValue) {
  const digits = maxValue >= 10 ? 1 : maxValue >= 1 ? 2 : 3;
  return value.toFixed(digits);
}

/** 把最近 windowS 秒的 motion 折线画到 canvas 上。 */
export function drawMotionChart(canvas, samples, opts = {}) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  const cssW = Math.max(1, Math.round(canvas.clientWidth || 340));
  const cssH = Math.max(1, Math.round(canvas.clientHeight || 140));
  const bw = Math.round(cssW * dpr), bh = Math.round(cssH * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = BG;
  ctx.fillRect(0, 0, cssW, cssH);

  const windowS = isNum(opts.windowS) && opts.windowS > 0 ? opts.windowS : MOTION_WINDOW_S;
  const thresholds = opts.thresholds || {};
  const on = isNum(thresholds.on) ? thresholds.on : null;
  const off = isNum(thresholds.off) ? thresholds.off : null;
  const fixedYMax = isNum(opts.yMax) && opts.yMax > 0 ? opts.yMax : null;

  const pad = { left: 38, right: 8, top: 9, bottom: 18 };
  const pw = Math.max(1, cssW - pad.left - pad.right);
  const ph = Math.max(1, cssH - pad.top - pad.bottom);
  const points = (samples || []).filter((p) => p && isNum(p.t) && isNum(p.motion));

  ctx.font = FONT;
  ctx.textBaseline = "middle";

  if (!points.length) {
    ctx.fillStyle = TEXT;
    ctx.textAlign = "center";
    ctx.fillText("等待任务 2 的帧", cssW / 2, cssH / 2);
    return;
  }

  const latestT = points[points.length - 1].t;
  const xMin = latestT - windowS;
  const xMax = latestT;
  const visible = points.filter((p) => p.t >= xMin - 1e-9 && p.t <= xMax + 1e-9);

  let rawMax = 0;
  for (const p of visible) rawMax = Math.max(rawMax, p.motion);
  if (on !== null) rawMax = Math.max(rawMax, on);
  if (off !== null) rawMax = Math.max(rawMax, off);
  const yMax = fixedYMax !== null
    ? fixedYMax
    : niceCeil(Math.max(0.5, rawMax * 1.15));

  const X = (t) => pad.left + ((t - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const Y = (v) => pad.top + ph - (Math.max(0, Math.min(v, yMax)) / yMax) * ph;

  // 横向网格与 y 轴刻度（0 / 1/4 / 1/2 / 3/4 / 顶）
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const value = yMax * i / 4;
    const y = Math.round(Y(value)) + 0.5;
    ctx.strokeStyle = i === 0 ? AXIS : GRID;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + pw, y);
    ctx.stroke();
    ctx.fillStyle = TEXT;
    ctx.fillText(tickText(value, yMax), pad.left - 5, y);
  }

  // 纵向时间网格：-12s / -6s / 现在
  ctx.textAlign = "center";
  const timeTicks = [xMin, (xMin + xMax) / 2, xMax];
  timeTicks.forEach((t, i) => {
    const x = Math.round(X(t)) + 0.5;
    ctx.strokeStyle = i === 0 ? AXIS : GRID;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + ph);
    ctx.stroke();
    ctx.fillStyle = TEXT;
    const label = i === 2 ? "0s" : `-${Math.round((latestT - t) * 10) / 10}s`;
    const align = i === 0 ? "left" : i === 1 ? "center" : "right";
    ctx.textAlign = align;
    ctx.fillText(label, align === "left" ? pad.left : align === "right" ? pad.left + pw : x,
                 cssH - 8);
  });

  // 门限线
  const thresholdLine = (value, color) => {
    if (value === null) return;
    const y = Math.round(Y(value)) + 0.5;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + pw, y);
    ctx.stroke();
    ctx.restore();
  };
  thresholdLine(on, ON);
  thresholdLine(off, OFF);

  // 折线与最新点
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, pw, ph);
  ctx.clip();
  ctx.strokeStyle = MOTION;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  visible.forEach((p, i) => {
    const x = X(p.t), y = Y(p.motion);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  const last = visible[visible.length - 1] || points[points.length - 1];
  if (last) {
    const x = X(last.t), y = Y(last.motion);
    ctx.fillStyle = MOTION;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}
