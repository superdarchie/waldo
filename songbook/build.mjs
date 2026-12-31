// Reuse the Python application's actual web assets, with one hosted bootstrap.
import {readFile, mkdir, cp, writeFile} from "node:fs/promises";
import {existsSync} from "node:fs";
const read = path => readFile(path,"utf8");
const web = existsSync("web/index.html") ? "web" : "../rb3f/web";
const assets = {
  "/":["text/html",(await read(web+"/index.html")).replace('<script defer','<script defer src="/assets/link.js"></script>\n  '+
    '<script defer src="/assets/people.js"></script>\n  <script defer')],
  "/assets/app.js":["text/javascript",await read(web+"/app.js")],
  "/assets/link.js":["text/javascript",await read("link.js")],
  "/assets/people.js":["text/javascript",await read("people.js")],
  "/assets/style.css":["text/css",await read(web+"/style.css")]
};
await mkdir("dist/server",{recursive:true});
await cp("drizzle","dist/drizzle",{recursive:true});
if(existsSync(".openai/hosting.json")) await cp(".openai","dist/.openai",{recursive:true});
await writeFile("dist/server/index.js", await read("worker.mjs")+
  "\nconst assets="+JSON.stringify(assets)+";\nexport default {fetch(req,env){return serve(req,env,assets)}};\n");
