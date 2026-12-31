// Reuse the Python application's actual web assets, with one hosted bootstrap.
import {readFile, mkdir, cp, writeFile} from "node:fs/promises";
import {existsSync} from "node:fs";
import {assets} from "./assets.mjs";
await mkdir("dist/server",{recursive:true});
await cp("drizzle","dist/drizzle",{recursive:true});
if(existsSync(".openai/hosting.json")) await cp(".openai","dist/.openai",{recursive:true});
await writeFile("dist/server/index.js", await readFile("worker.mjs","utf8")+
  "\nconst assets="+JSON.stringify(await assets())+";\nexport default {fetch(req,env){return serve(req,env,assets)}};\n");
