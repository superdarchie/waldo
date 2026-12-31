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
