// 页面逻辑：连上视觉、收消息、把画面与各张表更新出来。
import { buildUrls, connect, mergeEvents, normalizeHost, probe } from "./stream.js";
import { drawFrame, drawNotice, fitRect } from "./overlay.js";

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
  staleTimer: null,
};
// 文档约定：frame 的 JSON 与图片谁先谁后不保证。图片先到就先存着，等 frame 来配对
const pendingImages = new Map();
const COLOR_SWATCH = { 1: "#f03c3c", 2: "#fac83c", 3: "#7878fa", 4: "#3cdc3c",
                       5: "#c8c8c8", 6: "#3ce6e6" };
const BAD_KINDS = new Set(["BAD_REQUEST", "PROTOCOL_MISMATCH", "POSE_FAIL",
                           "POSE_NO_HEIGHT", "POSE_NO_FOCAL", "TURNTABLE_INCOMPLETE"]);

// ---------- 小工具 ----------

const num = (v, digits = 2, unit = "") =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) + unit : "-";
const esc = (s) => String(s ?? "").replace(/[&<>"]/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function setState(name, detail) {
  const el = $("state");
  el.className = "state " + name;
  el.textContent = {
    idle: "未连接", connecting: "连接中…", open: "已连接",
    reconnecting: "连接断开，正在重试", error: "连不上",
  }[name] + (detail ? `（${detail}）` : "");
}

function colorName(id) {
  return state.hello?.labels?.colors?.[String(id)]?.name || (id ? `色 ${id}` : "认不出");
}
function colorHex(id) {
  return state.hello?.labels?.colors?.[String(id)]?.hex || COLOR_SWATCH[id] || "#505050";
}
function taskName(id) {
  return state.hello?.labels?.tasks?.[String(id)]?.name || (id ? `任务 ${id}` : "-");
}
function statusName(code) {
  return state.hello?.labels?.statuses?.[String(code)] || (code === undefined ? "-" : `状态 ${code}`);
}

function rows(...pairs) {
  return pairs.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join("");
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
      $("event-count").textContent = "";
      if (msg.version > 1) {
        console.warn("视觉端的调试流版本更新，部分内容可能显示不全", msg.version);
      }
      break;
    }
    case "frame":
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
    case "config":
      state.config = msg.config;
      break;
    default:
      break;                              // 不认识的消息：忽略
  }
  render();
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
  const wait = Math.max(3000, 6 * (state.hello?.interval_ms || 100));
  state.staleTimer = setTimeout(() => {
    if (state.conn) $("state").textContent += "（已经一段时间没有数据）";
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
  } else if (frame && !frame.has_image) {
    // 没有画面（sim 模式或相机没给帧）：画网格底图，标记照常画
    drawFrame(ctx, $("show-mark").checked ? frame : null, rect, null);
  } else if (frame) {
    const img = state.imageSeq === frame.seq ? state.image : pendingImages.get(frame.seq);
    if (img) {
      state.image = img;
      state.imageSeq = frame.seq;
      pendingImages.clear();
    }
    drawFrame(ctx, $("show-mark").checked ? frame : null, rect, state.image);
  } else {
    drawNotice(ctx, rect, "正在等待第一帧…");
  }
  if ($("show-hud").checked && frame) renderHud(frame.hud);
  else $("hud").innerHTML = "";

  renderTables(frame);
}

/** 左上角的面板：与 OpenCV 调试窗口左上角的内容相同。做成浮层，可以随时关掉。 */
function renderHud(lines) {
  const el = $("hud");
  if (el.childElementCount !== (lines || []).length) {
    el.replaceChildren(...(lines || []).map(() => document.createElement("div")));
  }
  (lines || []).forEach((line, i) => { el.children[i].textContent = line; });
}

function renderTables(frame) {
  const focus = state.hello?.focus;
  $("status").querySelector("tbody").innerHTML = rows(
    ["运行模式", esc(state.hello?.mode || "-")],
    ["只调的任务", focus ? `任务 ${focus} ${esc(taskName(focus))}` : "三条都调"],
    ["画面来自", { main: "主摄", qr: "扫码相机", sim: "合成场景（无画面）" }[frame?.source] || "-"],
    ["帧", frame ? `${frame.seq}` : "-"],
    ["推送速率", num(frame?.fps, 1, " 帧/秒")],
    ["时钟", num(frame?.t, 2, " 秒")],
    ["画面尺寸", frame?.frame_size ? frame.frame_size.join(" × ") : "-"],
    ["每像素", frame ? na(frame.scale.mm_per_px === null ? null
      : num(frame.scale.mm_per_px, 3, " 毫米"), "没有标定") : "-"],
  );

  const regions = frame?.regions || [];
  const [fw, fh] = frame?.frame_size || [];
  $("regions").querySelector("tbody").innerHTML = regions.length ? regions.map((r) => {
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
      ? `<tr><td></td><td class="na">这个区域整个在画面外。区域坐标是按别的画面尺寸量的，要按现在 ${fw} × ${fh} 的画面重新量</td></tr>`
      : "";
    return `<tr><td>${r.index} 号区域 颜色</td><td>${color}</td></tr>` + note +
      rows(
        ["　圆内占比", val(r.fraction, 3)],
        ["　第二名", known && r.runner_up ? `${esc(colorName(r.runner_up))} ${num(r.runner_up_fraction, 3)}` : "-"],
        ["　相对上一帧移动", num(r.move_px, 1, " 像素")],
        ["　已静止", num(r.still_s, 2, " 秒")],
      );
  }).join("") : `<tr><td colspan="2" class="na">当前没有在量转盘区域${
    focus === 1 || focus === 3 ? "（只调任务 " + focus + " 时不量）" : ""}</td></tr>`;

  const pose = frame?.pose;
  $("pose").className = "box" + (pose ? "" : " none");
  $("pose").textContent = !pose ? "还没有解算过"
    : pose.ok
      ? `x = ${num(pose.x_mm, 1, " 毫米")}\ny = ${num(pose.y_mm, 1, " 毫米")}\nyaw = ${num(pose.yaw_deg, 1, "°")}\n` +
        `质量 ${pose.grade} / 3　尺度 ${num(pose.mm_per_px, 4)} 毫米/像素\n` +
        `这是最近一次解算，不代表当前这一帧`
      : `没有解出来：${esc(statusName(pose.status))}`;

  const parts = [];
  const targets = frame?.targets || [];
  if (targets.length) {
    parts.push(`圆靶 ${targets.length} 个：` + targets.map((t) =>
      `${t.main ? "主圆" : "圆靶"} r=${num(t.radius_px, 1)} n=${t.rings ?? "-"}`).join("，"));
  } else if (focus === 1 || focus === 2) {
    parts.push(`<span class="na">只调任务 ${focus} 时不检出同心圆</span>`);
  } else {
    parts.push(`<span class="na">没有检出同心圆</span>`);
  }
  const boxes = frame?.qr?.boxes || [];
  if (boxes.length) {
    parts.push(`二维码 ${boxes.length} 个：` + boxes.map((b) =>
      b.text ? esc(b.text) : "（检出了，没解出来）").join("，"));
  }
  if (frame?.qr?.text) parts.push(`最近一次解码：${esc(frame.qr.text)}`);
  $("targets").innerHTML = parts.join("<br>");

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
