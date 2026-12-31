import {createServer} from "node:http";
import {local} from "./local.mjs";
import worker from "./dist/server/index.js";
const env = local();
const opt = k => process.argv.includes(k) ? process.argv[process.argv.indexOf(k)+1] : null;
createServer(async (req,res)=>{
  const {method,headers} = req;
  headers["oai-authenticated-user-id"]="local";
  headers["oai-authenticated-user-email"]=env.FACTORY_OWNER;
  const call = new Request(new URL(req.url,"http://localhost"),{method,headers,
    body:method==="POST"?req:undefined,duplex:"half"});
  const r=await worker.fetch(call,env);
  res.writeHead(r.status,Object.fromEntries(r.headers));
  res.end(Buffer.from(await r.arrayBuffer()));
}).listen(Number(opt("--port")||process.env.PORT||5173),opt("--host")||"127.0.0.1");
