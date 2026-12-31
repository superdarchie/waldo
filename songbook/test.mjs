import {test} from "node:test";
import assert from "node:assert/strict";
import {handle} from "./worker.mjs";
import {local} from "./local.mjs";
const env = local();
const call = (path,body,role="owner") => {
  const headers = {"X-Songbook":"1"};
  if(role) {
    headers["oai-authenticated-user-id"]=role;
    headers["oai-authenticated-user-email"]=role+"@example.test";
  }
  return handle(new Request("https://waldo.example/api/"+path,{headers,method:body?"POST":"GET",body}),env,{});
};
function submission(rows) {
  const form = new FormData();
  form.set("items",JSON.stringify(rows));
  return form;
}
const report = async (job, status, installs=false) => {
  const r = await call("report", JSON.stringify({rows:[{cloud_id:job.attempt,status,reference:"",
    shortname:"letitgrow",qa_summary:""}],console:"At XMB",allow_install:installs,songs:[]}));
  assert.equal(r.status,200);
};
test("private queue, offline request, delivery, attachment, QA and explicit owner install",async()=>{
  const rows=[{title:"Let It Grow"}];
  assert.equal((await call("library",null,"")).status,401);
  assert.equal((await call("queue",submission(rows),"guest")).status,201);
  assert.equal((await call("factory",null,"guest")).status,403);
  assert.equal((await (await call("library")).json()).worker,false);
  const [job]=await (await call("factory")).json();
  assert.equal(job.item.title,"Let It Grow");
  assert.equal(job.upload,false);
  await report(job,"Needs audio");
  assert.equal((await (await call("factory")).json()).length,0);
  const [row]=await (await call("queue",null,"guest")).json();
  assert.equal(row.status,"Needs audio");
  const form=submission(rows);
  form.set("attempt",job.attempt);
  form.set("audio",new Blob(["sample"]),"recording.wav");
  assert.equal((await call("queue/1/retry",form)).status,201);
  assert.equal((await call("queue/1/retry",form)).status,409);
  const [second]=await (await call("factory")).json();
  assert.notEqual(second.attempt,job.attempt);
  const upload = await (await call("upload/"+second.attempt)).formData();
  assert.equal(await upload.get("audio").text(),"sample");
  const path = "install/"+second.attempt;
  await report(second,"QA Failed",true);
  assert.equal((await call("upload/"+second.attempt)).status,404);
  assert.equal((await call(path,"{}")).status,409);
  await report(second,"Built");
  assert.equal((await call(path,"{}")).status,409);
  await report(second,"Built",true);
  assert.equal((await call(path,"{}","guest")).status,403);
  assert.equal((await call(path,"{}")).status,200);
  assert.equal((await (await call("factory")).json())[0].install,true);
  await report(second,"Deploying",true);
  await report(second,"Installed",true);
  await report(job,"Needs audio");
  assert.equal((await (await call("queue")).json())[0].status,"Installed");
  assert.equal((await (await call("factory")).json()).length,0);
});

test("keep a synced library through an empty snapshot and report the scan state",async()=>{
  const songs=[{title:"Song A",state:"Installed"},{title:"Song B",state:"Installed"}];
  const send = data=>call("report",JSON.stringify({rows:[],console:"At XMB",allow_install:true,...data}));
  assert.equal((await send({songs})).status,200);
  assert.equal((await send({songs:[],inventory:"Reading PS3 song metadata…"})).status,200);
  const info = await (await call("library",null,"guest")).json();
  assert.deepEqual(info.songs,songs);
  assert.equal(info.canApprove,false);
  assert.match(info.inventory,/Reading PS3/);
});

test("single-song approval is owner-only, expires and is consumed just once",async()=>{
  const rows=[{title:"New title",mode:"Song"}];
  function approve(items=rows) {
    const f=submission(items);
    f.set("install","yes");
    return f;
  }
  async function request() {
    assert.equal((await call("queue",approve())).status,201);
    const queue=await (await call("queue")).json();
    const job=queue.at(-1);
    assert.ok(job.approvedUntil>Date.now());
    return job;
  }
  const pending=async job=>(await (await call("factory")).json()).find(r=>r.attempt===job.attempt);
  const heartbeat = async (installs=true) => call("report",JSON.stringify({rows:[],console:"At XMB",allow_install:installs}));
  await heartbeat(false);
  assert.equal((await call("queue",approve())).status,409);
  await heartbeat();
  assert.equal((await call("queue",approve(),"guest")).status,403);
  assert.equal((await call("queue",approve([...rows,...rows]))).status,400);
  assert.equal((await call("queue",approve([{title:"Video",mode:"Media"}]))).status,400);
  const job=await request();
  assert.equal((await pending(job)).install,false);
  await report(job,"Building",true);
  assert.equal(await pending(job),undefined);
  await report(job,"Built",false);
  assert.equal(await pending(job),undefined);
  await report(job,"Built",true);
  assert.equal((await pending(job)).install,true);
  await report(job,"Install failed",true);
  await report(job,"Built",true);
  assert.equal(await pending(job),undefined);
  for (const state of ["Needs audio","QA Failed","Error"]) {
    const blocked=await request();
    await report(blocked,state,true);
    await report(blocked,"Built",true);
    assert.equal(await pending(blocked),undefined);
  }
  const cancelled=await request();
  const cancel="cancel-install/"+cancelled.attempt;
  assert.equal((await call(cancel,"{}","guest")).status,403);
  assert.equal((await call(cancel,"{}")).status,200);
  await report(cancelled,"Built",true);
  assert.equal(await pending(cancelled),undefined);
  const expired=await request();
  env.DB.prepare("UPDATE requests SET approved_until=1 WHERE attempt=?").bind(expired.attempt).run();
  await report(expired,"Built",true);
  assert.equal(await pending(expired),undefined);
});

test("household playtests link to the local chart and only the owner can sync", async () => {
  const song="a".repeat(24), revision="b".repeat(16);
  const snapshot={console:"Offline",songs:[{play_id:song,revision,seconds:202}],rows:[]};
  const path="playtests/"+song;
  const flag={song,at_s:83,revision,part:"harm2",issue:"handoff"};
  const post=(overrides={},role="guest")=>call(path,JSON.stringify({...flag,...overrides}),role);
  assert.equal((await call("report", JSON.stringify(snapshot))).status,200);
  assert.equal((await post({},null)).status,401);
  assert.equal((await post({revision:""})).status,409);
  for (const fields of [{at_s:203},{at_s:-1},{at_s:5.2},{part:"other"},{issue:"text"},{lyrics:"private"}])
    assert.equal((await post(fields)).status,400);
  assert.equal((await post()).status,200);
  assert.deepEqual(await (await call(path)).json(),[{at_s:83,revision,part:"harm2",issue:"handoff"}]);
  const pull=(cursor, role)=>call("report", JSON.stringify({...snapshot,playtest_cursor:cursor}),role);
  assert.equal((await pull(0,"guest")).status,403);
  const result=await (await pull(0,"owner")).json();
  assert.deepEqual(result.playtests,[{...flag,id:1}]);
  assert.deepEqual((await (await pull(1,"owner")).json()).playtests,[]);
});

test("ignore installed copies, repeated requests and repeated batch lines without losing new songs", async()=>{
  const installed={title:"Sea & Sun",artist:"André",state:"Installed"};
  const sync=await call("report",JSON.stringify({rows:[],console:"At XMB",songs:[installed]}));
  assert.equal(sync.status,200);
  const old={title:"SEA and sun!",artist:"Andre"}, fresh={title:"Sea and Sun",artist:"Other Artist"};
  assert.equal((await call("queue",submission([old]))).status,409);
  assert.equal((await call("queue",submission([{title:old.title}]))).status,409);
  const mixed=await call("queue",submission([old,fresh,fresh]));
  const {added,skipped}=await mixed.json();
  assert.equal(added,1);
  assert.equal(skipped.length,2);
  assert.equal((await call("queue",submission([fresh]),"guest")).status,409);
  assert.equal((await call("queue",submission([{...old,mode:"Media"}]))).status,201);
  const queue=await (await call("queue")).json();
  assert.equal(queue.filter(r=>r.artist==="Other Artist").length,1);
});

test("authenticated on-demand media, fixed selectors, owner relay, expiry and cache",async()=>{
  const cover="3".repeat(24),preview="4".repeat(24);
  const data={rows:[],console:"At XMB",songs:[{cover,preview,play_id:"5".repeat(24)}]};
  await call("report",JSON.stringify(data));
  const request="media/preview/"+preview, pending="media-pending", ready="media-ready/preview/"+preview;
  const audio=new Blob(["mock"],{type:"audio/mpeg"});
  assert.equal((await call(request,"{}","")).status,401);
  assert.equal((await call("media/preview/"+cover,"{}","guest")).status,404);
  assert.equal((await call(ready,audio)).status,409);
  assert.equal((await call(request,"{}","guest")).status,202);
  assert.equal((await call(request)).status,202);
  assert.equal((await call(pending,null,"guest")).status,403);
  assert.deepEqual(await (await call(pending)).json(),[{kind:"preview",token:preview}]);
  assert.equal((await call(ready,audio,"guest")).status,403);
  assert.equal((await call(ready,"oops")).status,400);
  assert.equal((await call(ready,new Blob([new Uint8Array(300001)],{type:"audio/mpeg"}))).status,413);
  assert.equal((await call(ready,audio)).status,200);
  assert.deepEqual(await (await call(pending)).json(),[]);
  const reply=await call(request,null,"guest");
  assert.equal(reply.headers.get("Content-Type"),"audio/mpeg");
  assert.equal(await reply.text(),"mock");
  assert.equal((await call("media/cover/"+cover,"{}","guest")).status,202);
  assert.equal((await call("media-ready/cover/"+cover,new Blob(["image"],{type:"image/jpeg"}))).status,200);
  env.DB.prepare("UPDATE song_media SET requested=0").run();
  assert.equal((await call(request)).status,404);
  await call(pending);
  assert.equal(env.BUCKET.get(request),undefined);
  assert.equal(await (await call("media/cover/"+cover)).text(),"image");
});

test("cover lookup needs an exact album and artist, accepts only image hosts, and supports restore",async t=>{
  const play_id="7".repeat(24), path="album/"+play_id;
  const sync=()=>call("report",JSON.stringify({rows:[],console:"At XMB",songs:[{play_id,album:"Sample",artist:"Test Band"}]}));
  let name="Other", redirect="https://example.test/download/mbid-1/cover.jpg", calls=0;
  t.mock.method(globalThis,"fetch",async url=>{
    calls++;
    if (String(url).startsWith("https://musicbrainz.org/")) return Response.json({"release-groups":[{
      id:"01234567-0123-0123-0123-0123456789ab",title:"Sample","artist-credit":[{artist:{name}}]}]});
    if (String(url).startsWith("https://coverartarchive.org/")) return Response.redirect(redirect,307);
    assert.equal(String(url),"https://archive.org/download/mbid-1/cover.jpg");
    return new Response("mock JPEG",{headers:{"Content-Type":"image/jpeg"}});
  });
  await sync();
  assert.equal(calls,0);
  assert.equal((await call(path,"{}","")).status,401);
  assert.equal((await call(path,"{}")).status,404);
  assert.equal(calls,1);
  name="Test Band";
  assert.equal((await call(path,"{}")).status,404);
  assert.equal(calls,3);
  redirect="https://archive.org/download/mbid-1/cover.jpg";
  assert.equal((await call(path,"{}")).status,200);
  await sync();
  const album=async ()=>(await (await call("library")).json()).songs[0].albumArt;
  assert.equal(await album(),play_id);
  const image="media/album/"+play_id;
  assert.equal(await (await call(image,null,"guest")).text(),"mock JPEG");
  assert.equal((await call(path+"/choose","not a thumbnail")).status,400);
  const jpeg=new Blob([new Uint8Array([255,216,255,224,255,217])],{type:"image/jpeg"});
  assert.equal((await call(path+"/choose",jpeg,"guest")).status,200);
  assert.equal((await (await call(image)).arrayBuffer()).byteLength,6);
  assert.equal((await call(path+"/reset","{}")).status,200);
  assert.equal(await album(),undefined);
  assert.equal((await call(image)).status,404);
});

test("paired tab sends a requested preview to the signed-in household without forwarding the local key",async()=>{
  const {runInNewContext}=await import("node:vm");
  const {readFileSync}=await import("node:fs");
  const token="9".repeat(24), paired="w".repeat(32), path="media/preview/"+token;
  const snapshot={console:"At XMB",rows:[],songs:[{preview:token}]};
  await call("report",JSON.stringify(snapshot));
  assert.equal((await call(path,"{}","guest")).status,202);
  const complete=Promise.withResolvers(), element={replaceChildren(){},append(){}};
  const window={};
  const fetch=async (url,opts={})=>{
    try {
      if (url.startsWith("http://127.0.0.1:5678/api/link")) {
        assert.equal(opts.headers.Authorization,"Bearer "+paired);
        assert.equal(opts.redirect,"error");
        if (url.endsWith("/"+path)) return new Response("short sample",{headers:{"Content-Type":"audio/mpeg"}});
        return Response.json(snapshot);
      }
      assert.ok(!JSON.stringify(opts).includes(paired));
      assert.ok(url.startsWith("/api/"));
      const result=await call(url.slice(5),opts.body);
      if (url==="/api/media-ready/preview/"+token) complete.resolve(result.status);
      return result;
    } catch(e) {complete.reject(e);throw e;}
  };
  runInNewContext(readFileSync("link.js","utf8"),{window,fetch,location:{hash:""},sessionStorage:{getItem:()=>"5678."+paired},
    document:{getElementById:()=>element,createElement:()=>({})},setTimeout(){},FormData,Blob});
  window.songbook.status({owner:true,worker:true});
  assert.equal(await complete.promise,200);
  assert.equal(await (await call(path,null,"guest")).text(),"short sample");
});
