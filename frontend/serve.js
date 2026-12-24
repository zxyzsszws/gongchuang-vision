// gongchuang-vision 的网页调试界面：零构建、零依赖。
// 双击 index.html 即可用；要给局域网里别的电脑看，用任意静态服务器托管本目录，
// 例如 `python frontend/serve.py 8080` 或 `npx serve frontend`。
//
// 本文件只做一件事：把本目录的静态文件原样交给浏览器。
const http = require("http");
const fs = require("fs");
const path = require("path");

const ROOT = __dirname;
const PORT = Number(process.argv[2] || process.env.PORT || 8080);
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
};

http.createServer((req, res) => {
  let file = decodeURIComponent((req.url || "/").split("?")[0]);
  if (file === "/" || file.endsWith("/")) file += "index.html";
  const target = path.normalize(path.join(ROOT, file));
  if (!target.startsWith(ROOT)) {           // 不许目录穿越
    res.writeHead(403).end();
    return;
  }
  fs.readFile(target, (err, data) => {
    if (err) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }).end("not found");
      return;
    }
    res.writeHead(200, {
      "Content-Type": TYPES[path.extname(target)] || "application/octet-stream",
      "Cache-Control": "no-store, no-cache, must-revalidate",
      "Pragma": "no-cache",
      "Expires": "0",
    });
    res.end(data);
  });
}).listen(PORT, "0.0.0.0", () => {
  console.log(`frontend: http://0.0.0.0:${PORT}/  (Ctrl-C 停止)`);
});
