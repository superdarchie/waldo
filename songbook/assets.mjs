// The page files the worker serves before its gate: the Python application's actual web
// assets plus the hosted-only scripts. Shared by build.mjs and the tests.
import {readFile} from "node:fs/promises";
import {existsSync} from "node:fs";
const read = path => readFile(path,"utf8");
export async function assets() {
  const web = existsSync("web/index.html") ? "web" : "../rb3f/web";
  return {
    "/":["text/html",(await read(web+"/index.html")).replace('<script defer','<script defer src="/assets/link.js"></script>\n  '+
      '<script defer src="/assets/people.js"></script>\n  <script defer')],
    "/assets/app.js":["text/javascript",await read(web+"/app.js")],
    "/assets/link.js":["text/javascript",await read("link.js")],
    "/assets/people.js":["text/javascript",await read("people.js")],
    "/assets/style.css":["text/css",await read(web+"/style.css")]
  };
}
