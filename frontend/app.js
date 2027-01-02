// 页面逻辑：连上视觉、收消息、把画面与各张表更新出来。
import { buildUrls, connect, mergeEvents, normalizeHost, probe } from "./stream.js?v=20270102a";
import { drawFrame, drawNotice, fitRect } from "./overlay.js?v=20270102a";
import { drawMotionChart, MOTION_WINDOW_S } from "./motion-chart.js?v=20270102a";

const $ = (id) => document.getElementById(id);
const canvas = $("scene");
const ctx = canvas.getContext("2d");

const state = {
  conn: null,
  hello: null,
  frame: null,
  image: null,          // 最近一张解好的图
  imageSeq: -1,
  events: [],
  motionSamples: [],    // 任务 2 的 {t, motion}，只保留最近一个时间窗口
  stateName: "idle",
  stateDetail: "",
  stale: false,
  staleTimer: null,
};
const STATE_LABELS = {
  idle: "未连接", connecting: "连接中…", open: "已连接",
  reconnecting: "连接断开，正在重试", error: "连不上",
};
// 文档约定：frame 的 JSON 与图片谁先谁后不保证。图片先到就先存着，等 frame 来配对
const pendingImages = new Map();
const COLOR_SWATCH = { 1: "#f03c3c", 2: "#fac83c", 3: "#7878fa", 4: "#3cdc3c",
                       5: "#c8c8c8", 6: "#3ce6e6" };
const BAD_KINDS = new Set(["BAD_REQUEST", "PROTOCOL_MISMATCH", "POSE_FAIL",
                           "POSE_NO_HEIGHT", "POSE_NO_FOCAL", "TURNTABLE_INCOMPLETE",
                           "TURNTABLE_NO_TARGETS"]);

// ---------- 小工具 ----------

const num = (v, digits = 2, unit = "") =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) + unit : "-";
const esc = (s) => String(s ?? "").replace(/[&<>"]/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function renderState() {
  const el = $("state");
  el.className = "state " + state.stateName;
  const detail = [
    state.stateDetail,
    state.stale ? "一段时间没有新画面：空闲时没有视觉请求就不推送" : "",
  ].filter(Boolean).join("；");
  el.textContent = (STATE_LABELS[state.stateName] || state.stateName) +
    (detail ? `（${detail}）` : "");
}
function setState(name, detail) {
  state.stateName = name;
  state.stateDetail = detail || "";
  state.stale = false;
  renderState();
}

function colorName(id) {
  return state.hello?.labels?.colors?.[String(id)]?.name || (id ? `色 ${id}` : "认不出");
}
function colorHex(id) {
  return state.hello?.labels?.colors?.[String(id)]?.hex || COLOR_SWATCH[id] || "#505050";
}
function statusName(code) {
  return state.hello?.labels?.statuses?.[String(code)] || (code === undefined ? "-" : `状态 ${code}`);
}

const na = (v, text = "-") => (v === null || v === undefined
  ? `<span class="na">${text}</span>` : String(v));

// ---------- 连接 ----------

async function doConnect() {
  const host = normalizeHost($("host").value);
  if (!host) return;
  if (state.conn) { state.conn.close(); state.conn = null; }
  localStorage.setItem("vision-host", host);
  setState("connecting");
  try {
    // 先问一句这个地址上是不是视觉：能区分「没有视觉」与「网络不通」
    await probe(host);
  } catch (err) {
    setState("error", `http://${host}/ 没有应答：${err.message}`);
    return;
  }
  state.hello = null;
  state.frame = null;
  state.image = null;
  state.events = [];
  state.motionSamples = [];
  state.conn = connect(buildUrls(host).ws, {
    onState: setState,
    onMessage: handleMessage,
    onImage: handleImage,
  });
}

$("connect").addEventListener("submit", (ev) => { ev.preventDefault(); doConnect(); });
$("stop").addEventListener("click", () => {
  if (state.conn) state.conn.close();
  state.conn = null;
  setState("idle");
});
for (const id of ["show-mark", "show-hud", "zoom"]) {
  $(id).addEventListener("change", render);
}
$("host").value = localStorage.getItem("vision-host") || "";
// 记住过地址就自动连上：调参时反复刷新页面，每次都要点一下「连接」很烦人
if ($("host").value) doConnect();

// ---------- 收消息 ----------

function handleMessage(msg) {
  switch (msg.type) {
    case "hello": {
      state.hello = msg;
      state.events = [];                 // 每次连接都是全新的开始
      state.motionSamples = [];
      $("event-count").textContent = "";
      if (msg.version > 1) {
        console.warn("视觉端的调试流版本更新，部分内容可能显示不全", msg.version);
      }
      break;
    }
    case "frame":
      recordMotion(msg);
      state.frame = msg;
      armStale();
      break;
    case "events": {
      // 历史补发（replay）与刚发生的（直播）可能重复：同一条以直播为准，
      // 因为「这是连上之前发生的」只对补发的那份成立
      const live = new Set((msg.events || []).filter((e) => !msg.replay).map((e) => e.id));
      state.events = mergeEvents(state.events.map((e) => live.has(e.id) ? { ...e, replay: false } : e),
                                 (msg.events || []).map((e) => ({ ...e, replay: !!msg.replay })));
      $("event-count").textContent = `${state.events.length} 条`;
      armStale();
      break;
    }
    default:
      break;                              // 不认识的消息：忽略
  }
  render();
}

/** 把任务 2 的 motion 样本收进滚动窗口；别的帧不混进来。 */
function recordMotion(frame) {
  if (!frame || frame.source !== "main") return;
  if (frame.task !== undefined && frame.task !== null && frame.task !== 2) return;
  if (!Number.isFinite(frame.motion) || !Number.isFinite(frame.t)) return;
  const samples = state.motionSamples;
  const last = samples[samples.length - 1];
  if (last && frame.t < last.t - 1e-6) samples.length = 0;   // 视觉时钟重置
  const minT = frame.t - MOTION_WINDOW_S;
  while (samples.length && samples[0].t < minT) samples.shift();
  samples.push({ t: frame.t, motion: frame.motion });
  if (samples.length > 2000) samples.splice(0, samples.length - 2000);
}

function motionThresholds() {
  const t = state.hello?.config?.turntable;
  const read = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  return { on: read(t?.motion_on), off: read(t?.motion_off) };
}

function motionChartYMax() {
  const v = state.hello?.config?.web?.motion_y_max;
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null;
}

function handleImage({ seq, blob }) {
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    state.image = img;
    state.imageSeq = seq;
    // 图片可能比它的 frame 晚到：收到图时按它自己的 seq 找对应的 frame
    if (state.frame && state.frame.seq !== seq) pendingImages.set(seq, img);
    else render();
  };
  img.src = url;
}

/** 一段时间没有任何消息就把连接标成「没有数据」，但不断开。 */
function armStale() {
  clearTimeout(state.staleTimer);
  if (state.stale) {
    state.stale = false;
    renderState();
  }
  const wait = Math.max(3000, 6 * (state.hello?.interval_ms || 100));
  state.staleTimer = setTimeout(() => {
    if (state.conn) {
      state.stale = true;
      renderState();
    }
  }, wait);
}

// ---------- 画面 ----------

function render() {
  const stage = document.querySelector(".stage").getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const zoomSel = $("zoom").value;
  const frame = state.frame;
  const size = frame?.frame_size || [640, 480];

  // 画布始终与画面同一个宽高比：适应窗口时按外框算，固定倍数时按倍数算。
  // 居中交给外层的 flex，这里只定尺寸
  let w, h;
  if (zoomSel === "fit") {
    const k = Math.min(stage.width / size[0], stage.height / size[1]);
    w = Math.max(1, Math.round(size[0] * k));
    h = Math.max(1, Math.round(size[1] * k));
  } else {
    w = Math.round(size[0] * Number(zoomSel));
    h = Math.round(size[1] * Number(zoomSel));
  }
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.width = w + "px";
  canvas.style.height = h + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);      // 高分屏上按设备像素画，字才不糊
  const rect = fitRect(size, w, h);

  if (!state.hello) {
    drawNotice(ctx, rect, state.conn ? "正在等待视觉发送第一帧…" : "在上方填视觉地址并点「连接」");
  } else if (!frame) {
    drawNotice(ctx, rect, "已连接；收到视觉请求并解算该帧后才会推送画面");
  } else if (!frame.has_image) {
    // 没有画面（相机还没给出帧）：画网格底图，标记照常画
    drawFrame(ctx, $("show-mark").checked ? frame : null, rect, null);
  } else {
    const img = state.imageSeq === frame.seq ? state.image : pendingImages.get(frame.seq);
    if (img) {
      state.image = img;
      state.imageSeq = frame.seq;
      pendingImages.clear();
    }
    drawFrame(ctx, $("show-mark").checked ? frame : null, rect, state.image);
  }
  if ($("show-hud").checked && frame) renderHud(frame.hud);
  else $("hud").innerHTML = "";

  renderTables(frame);
}

/** 左上角的面板：原样显示视觉端 `frame.hud` 的文字。做成浮层，可以随时关掉。 */
function renderHud(lines) {
  const el = $("hud");
  if (el.childElementCount !== (lines || []).length) {
    el.replaceChildren(...(lines || []).map(() => document.createElement("div")));
  }
  (lines || []).forEach((line, i) => { el.children[i].textContent = line; });
}

function renderTables(frame) {
  const sourceLabel = { main: "主摄", qr: "扫码" };
  const captureFps = !frame ? "-"
    : Number.isFinite(frame.capture_fps) ? num(frame.capture_fps, 1, " 帧/秒")
    : frame.capture_fps === null ? "文件源" : "-";
  const stats = [
    ["帧", frame ? `${frame.seq}` : "-"],
    ["画面来源", frame ? (sourceLabel[frame.source] || frame.source || "-") : "-"],
    ["推送速率", num(frame?.fps, 1, " 帧/秒")],
    ["采集帧率", captureFps],
    ["时钟", num(frame?.t, 2, " 秒")],
    ["画面尺寸", frame?.frame_size ? frame.frame_size.join(" × ") : "-"],
    ["焦距", frame ? na(frame.scale.focal_px === null ? null
      : num(frame.scale.focal_px, 1, " 像素"), "未配置") : "-"],
  ];
  $("status").innerHTML = stats.map(([k, v]) =>
    `<div class="stat"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");

  const regions = frame?.regions || [];
  const [fw, fh] = frame?.frame_size || [];
  $("regions").innerHTML = regions.length ? regions.map((r) => {
    const known = r.color > 0;
    // 认不出颜色时占比、第二名都没有意义：一律写 -，不写 0——「量到是 0」与
    // 「没认出来」是两回事
    const val = (v, digits, unit) => (known ? num(v, digits, unit) : "-");
    const color = known
      ? `<span class="swatch" style="background:${esc(colorHex(r.color))}"></span>${esc(colorName(r.color))}`
      : `<span class="na">认不出</span>`;
    // 区域是按某个画面尺寸量的。换了分辨率或镜头后它可能整个落在画面外：
    // 那时画面上什么也看不到，只说「认不出」会让人去调颜色
    const outside = fw && r.center && (r.center[0] + r.radius <= 0
      || r.center[0] - r.radius >= fw || r.center[1] + r.radius <= 0
      || r.center[1] - r.radius >= fh);
    const note = outside
      ? `<div class="region-note na">这个区域整个在画面外。区域坐标是按别的画面尺寸量的，要按现在 ${fw} × ${fh} 的画面重新量</div>`
      : "";
    const runner = known && r.runner_up
      ? `${esc(colorName(r.runner_up))} ${num(r.runner_up_fraction, 3)}`
      : "-";
    const inMotion = (frame?.motion_regions || []).includes(r.index) ||
      (frame?.motion_contours || []).some((item) => item?.index === r.index);
    return `<div class="region"><div class="region-main">` +
      `<span class="region-name">${r.index} 号区域</span>${color}</div>` +
      `<div class="region-sub">占比 ${val(r.fraction, 3)} · 第二名 ${runner}` +
      `${inMotion ? " · 参与 motion" : ""}</div>` +
      note + `</div>`;
  }).join("") : `<div class="na">${frame?.task === 3 ? "任务 3 不量转盘区域" : "当前没有在量转盘区域"}</div>`;

  const pose = frame?.pose;
  $("pose").className = "box" + (pose ? "" : " none");
  $("pose").textContent = !pose ? "还没有解算过"
    : pose.ok
      ? `x ${num(pose.x_mm, 1, " 毫米")} · y ${num(pose.y_mm, 1, " 毫米")} · ` +
        `yaw ${num(pose.yaw_deg, 1, "°")}\n` +
        `质量 ${pose.grade}/3 · 尺度 ${num(pose.mm_per_px, 4)} 毫米/像素 · 任务 3 最近结果`
      : `没有解出来：${esc(statusName(pose.status))}`;

  const parts = [];
  const targets = frame?.targets || [];
  if (targets.length) {
    parts.push(`圆靶 ${targets.length} 个：` + targets.map((t) =>
      `${t.main ? "主圆" : "圆靶"} r=${num(t.radius_px, 1)} n=${t.rings ?? "-"}`).join("，"));
  } else if (frame?.task === 3) {
    parts.push(`<span class="na">没有检出同心圆</span>`);
  } else {
    parts.push(`<span class="na">这一帧不做同心圆检测</span>`);
  }
  const boxes = frame?.qr?.boxes || [];
  if (boxes.length) {
    parts.push(`二维码 ${boxes.length} 个：` + boxes.map((b) =>
      b.text ? esc(b.text) : "（检出了，没解出来）").join("，"));
  }
  if (frame?.qr?.text) {
    const label = frame.source === "qr" ? "本帧解码" : "最近一次解码";
    parts.push(`${label}：${esc(frame.qr.text)}`);
  }
  $("targets").innerHTML = parts.join("<br>");

  const samples = state.motionSamples;
  const last = samples[samples.length - 1];
  const th = motionThresholds();
  $("motion-now").textContent = last
    ? `当前 ${num(last.motion, 3)} · 最近 ${MOTION_WINDOW_S} 秒`
    : "等待任务 2 的帧";
  $("motion-on").textContent = `motion_on ${num(th.on, 2)}`;
  $("motion-off").textContent = `motion_off ${num(th.off, 2)}`;
  drawMotionChart($("motion-chart"), samples, {
    thresholds: th, windowS: MOTION_WINDOW_S, yMax: motionChartYMax(),
  });

  const log = $("events");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  log.innerHTML = state.events.slice(-400).map((e) =>
    `<div class="ev ${e.replay ? "replay" : ""} ${BAD_KINDS.has(e.kind) ? "bad" : ""}">` +
    `<span class="id">#${e.id}</span><span class="t">${num(e.t, 2, "s")}</span>` +
    `<span class="kind">${esc(e.kind)}</span><span>${esc(e.text)}</span></div>`).join("");
  if (atBottom) log.scrollTop = log.scrollHeight;      // 本来就在底部才跟着滚
}

window.addEventListener("resize", render);
render();
