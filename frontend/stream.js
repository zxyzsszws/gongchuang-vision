// 视觉调试流 vision-debug-stream/v1 的客户端。
//
// 这个文件只依赖《docs/debug-stream.md》（仓库根目录下）描述的线上格式，
// 不引用项目的任何其它文件。视觉端按那份文档发送，网页按这份文档解读：
// 文档改了，两端一起改。
//
// 两条解读原则，贯穿整个文件：
//   1. 量不出来就是 null。null 与 0 是两回事，界面上必须区分开。
//   2. 不认识的东西一律忽略：未知的消息类型、未知的字段、未知的 kind。
//      视觉端升级后旧网页还能用，只是少显示新东西，不能白屏或断开。

export const PROTOCOL = "vision-debug-stream";
export const SUPPORTED_VERSION = 1;

const IMG_MAGIC0 = 0x47;   // 'G'
const IMG_MAGIC1 = 0x56;   // 'V'
const IMG_HEADER = 10;     // magic(2) version(1) kind(1) stream(1) reserved(1) seq(4)
const IMG_KIND_JPEG = 1;

/** 解析二进制帧。不是图片帧就返回 null（调用方忽略）。 */
export function parseImage(bytes) {
  if (!(bytes instanceof ArrayBuffer) || bytes.byteLength < IMG_HEADER) return null;
  const h = new Uint8Array(bytes, 0, IMG_HEADER);
  if (h[0] !== IMG_MAGIC0 || h[1] !== IMG_MAGIC1) return null;
  if (h[2] > SUPPORTED_VERSION) return null;        // 比自己新的格式：不猜
  if (h[3] !== IMG_KIND_JPEG) return null;          // 其它编码：本版本不认识
  const stream = h[4];
  const seq = new DataView(bytes).getUint32(6, true); // 小端
  return { seq, stream, blob: new Blob([bytes.slice(IMG_HEADER)], { type: "image/jpeg" }) };
}

/**
 * 连接视觉。`onMessage(msg)` 收每条文本消息，`onImage({seq, stream, blob})` 收每张图片。
 * 返回 { close }。断线后会自动重连（最长 5 秒一次），重新连上会收到新的 hello，
 * 所以调用方要把每次 hello 当作一次全新的开始。
 */
export function connect(url, { onMessage, onImage, onState, onLog }) {
  let socket = null;
  let closed = false;
  let retry = 0;
  let timer = null;

  const state = (name, detail) => onState && onState(name, detail);

  function open() {
    if (closed) return;
    state("connecting");
    try {
      socket = new WebSocket(url);
    } catch (err) {
      state("error", "地址不合法：" + url);
      return;
    }
    socket.binaryType = "arraybuffer";
    socket.onopen = () => {
      retry = 0;
      state("open");
    };
    socket.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch (err) {
          return;                                  // 坏消息：忽略，不断开
        }
        if (!msg || typeof msg.type !== "string") return;
        onMessage(msg);
      } else {
        const img = parseImage(ev.data);
        if (img) onImage(img);
      }
    };
    socket.onerror = () => { /* onclose 紧接着会来，这里不用做事 */ };
    socket.onclose = (ev) => {
      if (closed) return;
      const wait = Math.min(5000, 500 * Math.pow(2, retry));
      retry += 1;
      state("reconnecting", `${ev.code}${ev.reason ? " " + ev.reason : ""}，${Math.round(wait / 1000)} 秒后重试`);
      timer = setTimeout(open, wait);
    };
  }

  open();
  return {
    close() {
      closed = true;
      if (timer) clearTimeout(timer);
      if (socket) socket.close();
    },
  };
}

/** 连之前先问一句：这个地址上是不是视觉。区分「没有视觉」与「连不上」。 */
export async function probe(host) {
  const res = await fetch(`http://${host}/`, { mode: "cors" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const body = await res.json();
  if (body.protocol !== PROTOCOL) throw new Error("不是 gongchuang-vision 的调试流");
  return body;
}

/** 事件编号去重后按时间顺序合并。历史补发与直播之间可能重复，靠 id 去重。 */
export function mergeEvents(known, incoming) {
  const byId = new Map(known.map((e) => [e.id, e]));
  for (const e of incoming) {
    if (e && Number.isInteger(e.id)) byId.set(e.id, e);
  }
  return [...byId.values()].sort((a, b) => a.id - b.id);
}

/** 把 `host:port` 规整成可显示的文本。 */
export function normalizeHost(text) {
  const t = String(text || "").trim();
  if (!t) return "";
  return t.replace(/^wss?:\/\//, "").replace(/^https?:\/\//, "").replace(/\/.*$/, "");
}

export function buildUrls(host) {
  const h = normalizeHost(host);
  return { probe: `http://${h}/`, ws: `ws://${h}/ws` };
}
