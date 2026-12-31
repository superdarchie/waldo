import {test, before} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {handle} from "./worker.mjs";
import {local} from "./local.mjs";
import {assets as pageAssets} from "./assets.mjs";
const env = local();
const caller = (env, assets={}) => (path,body,role="owner",method,extra={}) => {
  const headers = {"X-Songbook":"1"};
  if(role) {
    headers["oai-authenticated-user-id"]=role;
    headers["oai-authenticated-user-email"]=role+"@example.test";
  }
  return handle(new Request("https://waldo.example"+(path.startsWith("/")?path:"/api/"+path),
    {headers:{...headers,...extra},method:method||(body?"POST":"GET"),body}),env,assets);
};
const call = caller(env);
const gate = {error:"Songbook is private. Ask the owner for an invitation link.",invite:true};
const token = link => link.match(/#join=([\w-]+)$/)[1];
async function invite(call, label) {
  const r = await call("invites",JSON.stringify(label===undefined?{}:{label}));
  assert.equal(r.status,201);
  return r.json();
}
async function admit(call, role, label=role) {
  const {link} = await invite(call,label);
  const r = await call("join",JSON.stringify({token:token(link)}),role);
  assert.equal(r.status,200);
}
before(()=>admit(call,"guest"));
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

// Everything stored, as one string: used to prove what is and is not kept.
const dump = env => JSON.stringify(env.DB.prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").all()
  .results.map(({name})=>[name,env.DB.prepare(`SELECT * FROM "${name}"`).all().results]));
const reply = async r => ({status:r.status,body:await r.json()});
const count = (env, sql, ...values) => env.DB.prepare(sql).bind(...values).first().n;
const badInvite = {error:"This invitation link does not work. Ask the owner for a new one."};
const open = {status:429,body:{error:"Members can have 3 songs in progress. Add more when one finishes."}};
const daily = {status:429,body:{error:"Members can add or retry 5 songs a day. Try again tomorrow."}};
const full = {status:429,body:{error:"The request queue is full right now. Try again later."}};
const retries = {status:429,body:{error:"Members can retry a request 3 times. Ask the owner to look at this one."}};
const flood = {status:429,body:{error:"Members can save 20 moments per song and 60 a day. Try again tomorrow."}};
// Every call asks for new titles, so the duplicate rule never refuses them.
let serial = 0;
const add = (call,role,n=1,title="Song") =>
  call("queue",submission(Array.from({length:n},()=>({title:title+" "+(serial++)}))),role);
const withAudio = (rows) => {
  const form=submission(rows);
  form.set("audio",new Blob(["sample"]),"recording.wav");
  return form;
};
// The factory answers every request it lists with one status.
async function settle(call, status) {
  const jobs=await (await call("factory")).json();
  const r=await call("report",JSON.stringify({rows:jobs.map(j=>({cloud_id:j.attempt,status,reference:"",shortname:"",
    qa_summary:""})),console:"At XMB",allow_install:false,songs:[]}));
  assert.equal(r.status,200);
  return jobs;
}
// A storage binding that counts what was written.
function counted(env) {
  const put=env.BUCKET.put, keys=new Set();
  env.BUCKET.put=(k,...rest)=>{ keys.add(k); return put(k,...rest); };
  return keys;
}
const library = (call,song,seconds=200) => call("report",JSON.stringify({rows:[],console:"At XMB",allow_install:true,
  songs:[{title:"S",play_id:song,revision:"",seconds}]}));
const moment = (call,song,role,at_s=5) =>
  call("playtests/"+song,JSON.stringify({song,at_s,revision:"",part:"vocals",issue:"late"}),role);

test("only the owner creates, lists, revokes and removes; invite tokens are stored only as hashes",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"member","Pal");
  const {id,link,expires}=await invite(call,"Sam");
  assert.match(link,/^https:\/\/waldo\.example\/#join=[\w-]{43}$/);
  assert.ok(Math.abs(expires-Date.now()-7*86400000)<5000);
  assert.ok(!dump(env).includes(token(link)));
  const row=env.DB.prepare("SELECT * FROM invites WHERE id=?").bind(id).first();
  assert.equal(row.token_hash,createHash("sha256").update(token(link)).digest("hex"));
  const list=await (await call("members")).json();
  assert.deepEqual(list.invites,[{id,label:"Sam",created:row.created,expires}]);
  assert.deepEqual(list.members.map(m=>[m.email,m.label]),[["member@example.test","Pal"]]);
  assert.ok(!JSON.stringify(list).includes(token(link)));
  const member=list.members[0].id;
  const owned=["members",null,"invites","{}","invites/"+id+"/revoke","{}","members/"+member+"/remove","{}","queue/1/cancel","{}"];
  for (let n=0;n<owned.length;n+=2) {
    const r=await reply(await call(owned[n],owned[n+1],"member"));
    assert.equal(r.status,403);
    assert.match(r.body.error,/^Only the owner can/);
    assert.deepEqual(await reply(await call(owned[n],owned[n+1],"stranger")),{status:403,body:gate});
  }
  for (const body of ['{"label":"'+"x".repeat(41)+'"}','{"label":"a\\u0007"}','{"other":1}',"[]","null","{",'{"label":3}'])
    assert.equal((await call("invites",body)).status,400);
  assert.equal((await call("invites/"+id+"/revoke","{}")).status,200);
  assert.equal((await call("invites/"+id+"/revoke","{}")).status,409);
  assert.deepEqual((await (await call("members")).json()).invites,[]);
  assert.equal((await call("members/"+member+"/remove","{}")).status,200);
  assert.equal((await call("members/"+member+"/remove","{}")).status,409);
  assert.ok(!dump(env).includes("member@example.test"));
});

test("an invite admits exactly one person once; expired, revoked and malformed links fail alike",async()=>{
  const env=local(), call=caller(env);
  const join=(link,role)=>call("join",JSON.stringify({token:token(link)}),role);
  const {link}=await invite(call);
  assert.equal((await call("library",null,"alice")).status,403);
  // A member or the owner opening a link does not use it up.
  assert.deepEqual(await reply(await join(link,"owner")),{status:200,body:{joined:true}});
  const race=await Promise.all([join(link,"alice"),join(link,"bob")]);
  assert.deepEqual(race.map(r=>r.status).sort(),[200,403]);
  const winner=race[0].status===200?"alice":"bob", loser=winner==="alice"?"bob":"alice";
  assert.equal((await call("library",null,winner)).status,200);
  assert.deepEqual(await reply(await call("library",null,loser)),{status:403,body:gate});
  assert.deepEqual(await reply(await join(link,"carol")),{status:403,body:badInvite});
  const spare=await invite(call);
  assert.equal((await join(spare.link,winner)).status,200);
  assert.equal((await join(spare.link,"carol")).status,200);
  const expired=await invite(call);
  env.DB.prepare("UPDATE invites SET expires=1 WHERE id=?").bind(expired.id).run();
  assert.deepEqual(await reply(await join(expired.link,"dave")),{status:403,body:badInvite});
  const revoked=await invite(call);
  assert.equal((await call("invites/"+revoked.id+"/revoke","{}")).status,200);
  assert.deepEqual(await reply(await join(revoked.link,"dave")),{status:403,body:badInvite});
  for (const body of ['{"token":"short"}','{"token":"'+"a".repeat(43)+'"}','{"token":"'+token(revoked.link)+'","x":1}',"[]","{"])
    assert.deepEqual(await reply(await call("join",body,"dave")),{status:403,body:badInvite});
  assert.deepEqual(await reply(await call("join",null,"dave")),{status:403,body:gate});
  assert.equal((await call("library",null,"dave")).status,403);
});

test("one person redeeming two links at once uses only one of them",async()=>{
  const env=local(), call=caller(env);
  const a=await invite(call), b=await invite(call);
  const both=await Promise.all([a,b].map(i=>call("join",JSON.stringify({token:token(i.link)}),"xavier")));
  assert.deepEqual(both.map(r=>r.status),[200,200]);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM invites WHERE used_by='xavier'"),1);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM members"),1);
  const unused=(await (await call("members")).json()).invites;
  assert.equal(unused.length,1);
  assert.equal((await call("join",JSON.stringify({token:token([a,b].find(i=>i.id===unused[0].id).link)}),"yara")).status,200);
});

test("the owner is the owner e-mail on one pinned account id",async()=>{
  const owner=(env,id,email)=>caller(env)("members",null,id,"GET",{"oai-authenticated-user-email":email});
  // FACTORY_OWNER_ID set: it decides, and nothing is pinned.
  let env=local();
  env.FACTORY_OWNER_ID="owner-id-1";
  assert.equal((await owner(env,"owner-id-1","owner@example.test")).status,200);
  assert.deepEqual(await reply(await owner(env,"other-id","Owner@Example.TEST")),{status:403,body:gate});
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM owner_account"),0);
  // Not set: the first owner-e-mail sign-in pins its id; another id with that e-mail is an ordinary visitor.
  env=local();
  assert.equal((await owner(env,"first-id","owner@example.test")).status,200);
  assert.equal(env.DB.prepare("SELECT user_id FROM owner_account").first().user_id,"first-id");
  assert.deepEqual(await reply(await owner(env,"second-id","OWNER@example.test")),{status:403,body:gate});
  assert.equal((await owner(env,"first-id","OWNER@EXAMPLE.TEST")).status,200);
  const {link}=await (await caller(env)("invites","{}","first-id","POST",{"oai-authenticated-user-email":"owner@example.test"})).json();
  assert.equal((await caller(env)("join",JSON.stringify({token:token(link)}),"second-id","POST",
    {"oai-authenticated-user-email":"owner@example.test"})).status,200);
  const asMember=await reply(await owner(env,"second-id","owner@example.test"));
  assert.deepEqual(asMember,{status:403,body:{error:"Only the owner can invite people."}});
  assert.equal((await caller(env)("factory",null,"second-id","GET",{"oai-authenticated-user-email":"owner@example.test"})).status,403);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM owner_account"),1);
  // Reset: deleting the row lets the next owner-e-mail sign-in pin again.
  env.DB.prepare("DELETE FROM owner_account").run();
  assert.equal((await owner(env,"new-id","owner@example.test")).status,200);
  assert.equal((await owner(env,"first-id","owner@example.test")).status,403);
});

test("removing a member locks them out, ends their unreceived requests and deletes those uploads",async()=>{
  const env=local(), call=caller(env), song="d".repeat(24);
  await admit(call,"erin","Pal");
  assert.equal((await call("queue",submission([{title:"Received"}]),"erin")).status,201);
  await settle(call,"Charting");
  assert.equal((await call("queue",withAudio([{title:"Waiting"}]),"erin")).status,201);
  const [waiting]=await (await call("factory")).json();
  assert.ok(env.BUCKET.get("upload/"+waiting.attempt));
  assert.equal((await library(call,song)).status,200);
  assert.equal((await moment(call,song,"erin")).status,200);
  const [mine]=(await (await call("queue",null,"erin")).json());
  assert.equal(mine.mine,true);
  assert.equal((await (await call("queue")).json())[0].by,"Pal");
  const {members:[member]}=await (await call("members")).json();
  assert.equal((await call("members/"+member.id+"/remove","{}")).status,200);
  for (const path of ["library","queue","playtests/"+song])
    assert.deepEqual(await reply(await call(path,null,"erin")),{status:403,body:gate});
  const rows=await (await call("queue")).json();
  assert.deepEqual(rows.map(r=>[r.title,r.status,r.qa_summary,r.by]),
    [["Received","Charting","",undefined],["Waiting","Error","Removed by the owner.",undefined]]);
  assert.equal(env.BUCKET.get("upload/"+waiting.attempt),undefined);
  assert.deepEqual(await (await call("factory")).json(),[]);
  assert.deepEqual((await (await call(path(song))).json()).length,1);
  assert.ok(!dump(env).includes("erin"));
  await admit(call,"erin","Pal");
  assert.equal((await call("library",null,"erin")).status,200);
  function path(song) { return "playtests/"+song; }
});

test("the owner can cancel a request the factory has not picked up",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  assert.equal((await call("queue",withAudio([{title:"Cancel me"}]),"m")).status,201);
  const [row]=await (await call("queue")).json();
  assert.equal(row.cancellable,true);
  assert.equal((await (await call("queue",null,"m")).json())[0].cancellable,undefined);
  assert.equal((await call("queue/"+row.row_id+"/cancel","{}","m")).status,403);
  assert.equal((await call("queue/"+row.row_id+"/cancel","{}")).status,200);
  assert.equal((await call("queue/"+row.row_id+"/cancel","{}")).status,409);
  const [ended]=await (await call("queue")).json();
  assert.deepEqual([ended.status,ended.qa_summary,ended.cancellable],["Error","Cancelled by the owner.",undefined]);
  assert.equal(env.BUCKET.get("upload/"+row.attempt),undefined);
  assert.deepEqual(await (await call("factory")).json(),[]);
  assert.equal((await add(call,"m")).status,201);
  await settle(call,"Separating");
  assert.equal((await call("queue/2/cancel","{}")).status,409);
});

test("default deny: a signed-in non-member reaches no route except join; only page files come before the gate",async()=>{
  const page=await pageAssets();
  const env=local(), call=caller(env,page);
  await admit(call,"member");
  assert.equal((await call("queue",withAudio([{title:"Private"}]),"member")).status,201);
  const [job]=await (await call("factory")).json();
  const {id:pending}=await invite(call);
  const {members:[member]}=await (await call("members")).json();
  const song="a".repeat(24);
  assert.equal((await library(call,song)).status,200);
  const samples=["/api/playtests/"+song,"/api/queue/1/retry","/api/queue/1/cancel","/api/cancel-install/"+job.attempt,
    "/api/upload/"+job.attempt,"/api/install/"+job.attempt,"/api/invites/"+pending+"/revoke","/api/members/"+member.id+"/remove",
    ...["cover","preview","album"].map(kind=>"/api/media/"+kind+"/"+song),"/api/album/"+song,"/api/album/"+song+"/choose",
    "/api/album/"+song+"/reset","/api/media-ready/cover/"+song,"/api/media-ready/preview/"+song];
  const source=readFileSync("worker.mjs","utf8");
  const handler=source.slice(source.indexOf("export async function handle"),source.indexOf("export async function serve"));
  const [before]=handler.split("// The gate.");
  // Before the gate: page files, the sign-in and origin checks, and join. Nothing else may use the path.
  assert.deepEqual(before.split(/\r?\n/).filter(line=>/\bpath\b/.test(line)).map(line=>line.trim()),
    ["const path = new URL(req.url).pathname;","if (get && Object.hasOwn(assets,path)) {","const [type,body] = assets[path];"]);
  assert.equal(before.match(/\breturn\b/g).length,3);
  const literal=[...handler.matchAll(/path\s*===\s*"([^"]+)"/g)].map(m=>m[1]);
  const starts=[...handler.matchAll(/path\.startsWith\("([^"]+)"\)/g)].map(m=>m[1]);
  const patterns=[...handler.matchAll(/path\.match\(\/(.+?)\/\)/g),...handler.matchAll(/\/(\^[^\n]+?)\/\.test\(path\)/g)]
    .map(m=>new RegExp(m[1]));
  assert.ok(literal.length>=7 && patterns.length>=8,"route scan found too few routes");
  for (const pattern of patterns)
    assert.ok(samples.some(s=>pattern.test(s)),"add a sample path for the new route "+pattern);
  const stored=dump(env), snapshot=env.BUCKET.get("library").body;
  const paths=[...new Set([...literal,...starts,...samples,...Object.keys(page),"/api/","/api/unknown","/api/library?x=1"])];
  for (const path of paths) for (const method of ["GET","POST","PUT","DELETE","HEAD","OPTIONS","PATCH"]) {
    const body=["GET","HEAD"].includes(method)?undefined:path==="/api/queue"?submission([{title:"Sneak"}]):"{}";
    const r=await call(path,body,"stranger",method);
    if (method==="GET" && Object.hasOwn(page,path)) {
      assert.equal(r.status,200);
      assert.equal(await r.text(),page[path][1]);
    } else if (method==="POST" && path==="/api/join") assert.deepEqual(await reply(r),{status:403,body:badInvite});
    else assert.deepEqual(await reply(r),{status:403,body:gate},method+" "+path);
  }
  assert.equal(dump(env),stored);
  assert.equal(env.BUCKET.get("library").body,snapshot);
  assert.ok(env.BUCKET.get("upload/"+job.attempt));
  // A member is still refused the owner's routes, stored uploads included.
  for (const path of ["factory","upload/"+job.attempt])
    assert.deepEqual(await reply(await call(path,null,"member")),
      {status:403,body:{error:"Only the owner can connect the factory or install."}});
});

test("member limits, one request at a time; the owner is exempt",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m1");
  await admit(call,"m2");
  assert.deepEqual(await reply(await add(call,"m1",4)),open);
  for (let n=0;n<3;n++) assert.equal((await add(call,"m1",1,"First"+n)).status,201);
  assert.deepEqual(await reply(await add(call,"m1")),open);
  await settle(call,"Built");
  assert.equal((await add(call,"m1",2)).status,201);
  assert.deepEqual(await reply(await add(call,"m1")),daily);
  const queue=await (await call("queue",null,"m2")).json();
  assert.ok(queue.every(r=>r.mine===false && !("by" in r) && !("cancellable" in r)));
  const retry=submission([{title:"First0 0"}]);
  retry.set("attempt",queue[0].attempt);
  await settle(call,"Error");
  assert.equal((await call("queue/"+queue[0].row_id+"/retry",retry,"m2")).status,403);
  assert.equal((await add(call,"owner",15)).status,201);
  assert.equal((await add(call,"m2",3)).status,201);
  assert.deepEqual(await reply(await add(call,"m2")),open);
  assert.equal((await add(call,"owner",30)).status,201);
  env.DB.prepare("UPDATE requests SET status='Built' WHERE requester='m2'").run();
  assert.deepEqual(await reply(await add(call,"m2")),full);
  const owners=await (await call("queue")).json();
  assert.deepEqual([...new Set(owners.map(r=>r.by))].sort(),["m1","m2",undefined].sort());
});

test("retries count toward the daily limit and each request has a retry cap",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  assert.equal((await add(call,"m",1,"Loop")).status,201);
  const again=async()=>{
    await settle(call,"Error");
    const [row]=await (await call("queue",null,"m")).json();
    const form=withAudio([{title:"Loop 0"}]);
    form.set("attempt",row.attempt);
    return reply(await call("queue/"+row.row_id+"/retry",form,"m"));
  };
  for (let n=0;n<3;n++) assert.equal((await again()).status,201);
  assert.deepEqual(await again(),retries);
  // The owner may still retry it; it does not count against the member.
  const [row]=await (await call("queue")).json();
  const form=submission([{title:"Loop 0"}]);
  form.set("attempt",row.attempt);
  assert.equal((await call("queue/"+row.row_id+"/retry",form)).status,201);
  // 1 request + 3 retries = 4 filings today: one more request, then the daily limit.
  await settle(call,"Built");
  assert.equal((await add(call,"m")).status,201);
  await settle(call,"Error");
  assert.deepEqual(await reply(await add(call,"m")),daily);
  const [fresh]=(await (await call("queue",null,"m")).json()).slice(-1);
  const blocked=submission([{title:"Song 0"}]);
  blocked.set("attempt",fresh.attempt);
  assert.deepEqual(await reply(await call("queue/"+fresh.row_id+"/retry",blocked,"m")),daily);
});

test("parallel requests from members cannot pass any limit (CONFIRMED race closed)",async()=>{
  // Per-member open limit: ten three-row submissions at once, one fits.
  let env=local(), call=caller(env);
  await admit(call,"m");
  let rs=await Promise.all(Array.from({length:10},(_,i)=>add(call,"m",3,"T"+i)));
  assert.deepEqual(rs.map(r=>r.status).sort(),[201,...Array(9).fill(429)]);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests WHERE requester='m'"),3);
  // With uploads: three fit and only those three recordings are stored.
  env=local(); call=caller(env);
  const keys=counted(env);
  await admit(call,"m");
  rs=await Promise.all(Array.from({length:10},(_,i)=>call("queue",withAudio([{title:"U"+i}]),"m")));
  assert.equal(rs.filter(r=>r.status===201).length,3);
  assert.equal(keys.size,3);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests WHERE attachment=1"),3);
  // Daily limit: three filings used and finished, then ten at once: two fit.
  env=local(); call=caller(env);
  await admit(call,"m");
  assert.equal((await add(call,"m",3)).status,201);
  await settle(call,"Built");
  rs=await Promise.all(Array.from({length:10},(_,i)=>add(call,"m",1,"D"+i)));
  assert.equal(rs.filter(r=>r.status===201).length,2);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests WHERE requester='m'"),5);
  // Shared queue: 19 in progress, five members at once: one fits.
  env=local(); call=caller(env);
  for (const m of ["a","b","c","d","e"]) await admit(call,m);
  assert.equal((await add(call,"owner",19)).status,201);
  rs=await Promise.all(["a","b","c","d","e"].map(m=>add(call,m)));
  assert.equal(rs.filter(r=>r.status===201).length,1);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests"),20);
  // Retries: five at once on one failed request: one wins, and it is filed once.
  env=local(); call=caller(env);
  await admit(call,"m");
  assert.equal((await add(call,"m")).status,201);
  await settle(call,"Error");
  const [row]=await (await call("queue",null,"m")).json();
  rs=await Promise.all(Array.from({length:5},()=>{
    const form=withAudio([{title:"Song 0"}]);
    form.set("attempt",row.attempt);
    return call("queue/"+row.row_id+"/retry",form,"m");
  }));
  assert.equal(rs.filter(r=>r.status===201).length,1);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM filings WHERE requester='m'"),2);
  assert.equal(count(env,"SELECT retries AS n FROM requests"),1);
});

test("an upload stays hidden from the factory until stored, and a failed store ends the request",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  env.BUCKET.put=()=>{ throw Error("storage down"); };
  const r=await reply(await call("queue",withAudio([{title:"Lost"}]),"m"));
  assert.deepEqual(r,{status:500,body:{error:"The upload did not finish. Attach the file again."}});
  assert.deepEqual(await (await call("factory")).json(),[]);
  const [row]=await (await call("queue",null,"m")).json();
  assert.deepEqual([row.status,row.qa_summary],["Error","The upload did not finish. Attach the file again."]);
});

test("playtests: per-member caps per song and per day, also in parallel; the owner is exempt",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  const songs=["1","2","3","4"].map(c=>c.repeat(24));
  env.BUCKET.put("library",JSON.stringify(songs.map(play_id=>({title:"S",play_id,revision:"",seconds:200}))));
  const rs=await Promise.all(Array.from({length:30},(_,i)=>moment(call,songs[0],"m",i)));
  assert.equal(rs.filter(r=>r.status===200).length,20);
  assert.deepEqual(await reply(await moment(call,songs[0],"m")),flood);
  for (const song of songs.slice(1,3)) for (let n=0;n<20;n++) assert.equal((await moment(call,song,"m",n)).status,200);
  assert.deepEqual(await reply(await moment(call,songs[3],"m")),flood);
  for (let n=0;n<25;n++) assert.equal((await moment(call,songs[0],"owner",n)).status,200);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM playtests WHERE filer='m'"),60);
  const pulled=await (await call("report",JSON.stringify({rows:[],console:"At XMB",playtest_cursor:0}))).text();
  assert.ok(!pulled.includes('"m"') && !pulled.includes("filer"));
});

test("migration 0004 (members) upgrades a database that already has requests and playtests",async()=>{
  const song="e".repeat(24);
  const env=local((db,file)=>{
    if (!file.startsWith("0004")) return;
    db.prepare("INSERT INTO requests(attempt,payload,updated,status,received) VALUES(?,?,?,?,1)")
      .run("11111111-1111-1111-1111-111111111111",'{"title":"Old","artist":"","mode":"Song"}',"2026-01-01 00:00 UTC","Error");
    db.prepare("INSERT INTO requests(attempt,payload,updated,status) VALUES(?,?,?,?)")
      .run("22222222-2222-2222-2222-222222222222",'{"title":"Old queued","artist":"","mode":"Song"}',"2026-01-01 00:00 UTC","Queued");
    db.prepare("INSERT INTO playtests(song,at_s,part,issue,revision) VALUES(?,?,?,?,?)").run(song,12,"vocals","late","");
    db.prepare("INSERT INTO song_media(token,kind,requested,ready) VALUES(?,?,?,1)").run(song,"album",Date.now());
  });
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM song_media"),1);
  const call=caller(env);
  await admit(call,"m");
  const rows=await (await call("queue")).json();
  assert.deepEqual(rows.map(r=>[r.title,r.by,r.mine]),[["Old",undefined,false],["Old queued",undefined,false]]);
  const legacy=submission([{title:"Old"}]);
  legacy.set("attempt",rows[0].attempt);
  assert.equal((await call("queue/1/retry",legacy,"m")).status,403);
  assert.equal((await add(call,"m",3)).status,201);
  assert.deepEqual((await (await call("report",JSON.stringify({rows:[],console:"Off",playtest_cursor:0}))).json()).playtests,
    [{id:1,song,at_s:12,part:"vocals",issue:"late",revision:""}]);
  assert.equal((await call("queue/1/retry",legacy)).status,201);
  assert.equal((await call("queue/2/cancel","{}")).status,200);
});

test("requester identity never reaches the factory-facing routes",async()=>{
  const env=local(), call=caller(env);
  const {link}=await invite(call,"Quinn");
  assert.equal((await call("join",JSON.stringify({token:token(link)}),"member-7f3a")).status,200);
  const form=withAudio([{title:"Upload"}]);
  form.set("lyrics",new Blob(["text"]),"lyrics.txt");
  assert.equal((await call("queue",form,"member-7f3a")).status,201);
  assert.equal((await call("queue",submission([{title:"Plain",artist:"Band"}]),"member-7f3a")).status,201);
  const song="c".repeat(24);
  const snapshot={rows:[],console:"At XMB",allow_install:true,songs:[{title:"S",play_id:song,revision:"",seconds:90}]};
  assert.equal((await call("report",JSON.stringify(snapshot))).status,200);
  assert.equal((await moment(call,song,"member-7f3a")).status,200);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM playtests WHERE filer='member-7f3a'"),1);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests WHERE requester='member-7f3a'"),2);
  const factory=await call("factory"), jobs=await factory.clone().json();
  const seen=[await factory.text()];
  for (const job of jobs) {
    assert.deepEqual(Object.keys(job).sort(),["attempt","install","item","previous","upload"]);
    if (job.upload) seen.push(await (await call("upload/"+job.attempt)).text());
  }
  assert.equal(seen.length,2);
  const pulled=await (await call("report",JSON.stringify({...snapshot,playtest_cursor:0}))).json();
  assert.equal(pulled.playtests.length,1);
  seen.push(JSON.stringify(pulled));
  seen.push(await (await call("library")).text(), await (await call("library",null,"member-7f3a")).text());
  seen.push(await (await call("playtests/"+song)).text());
  for (const text of seen) for (const secret of ["member-7f3a","example.test","Quinn","filer"])
    assert.ok(!text.includes(secret),secret);
});

const tell = (call, jobs, status) => call("report",JSON.stringify({rows:jobs.map(j=>({cloud_id:j.attempt,status,reference:"",
  shortname:"",qa_summary:""})),console:"At XMB",allow_install:true,songs:[]}));

test("an owner's cancel or removal is final: later factory reports and member retries do not undo it",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  await admit(call,"keep");
  assert.equal((await call("queue",withAudio([{title:"Cancelled"}]),"keep")).status,201);
  assert.equal((await add(call,"m",1,"Removed")).status,201);
  // The factory tab lists (and would download) both jobs before the owner acts.
  const taken=await (await call("factory")).json();
  assert.equal(taken.length,2);
  const [first]=await (await call("queue")).json();
  assert.equal((await call("queue/"+first.row_id+"/cancel","{}")).status,200);
  const {members}=await (await call("members")).json();
  assert.equal((await call("members/"+members.find(x=>x.label==="m").id+"/remove","{}")).status,200);
  for (const status of ["Separating","Built"]) assert.equal((await tell(call,taken,status)).status,200);
  const ended=[["Error","Cancelled by the owner."],["Error","Removed by the owner."]];
  assert.deepEqual((await (await call("queue")).json()).map(r=>[r.status,r.qa_summary]),ended);
  assert.deepEqual(await (await call("factory")).json(),[]);
  assert.equal((await call("install/"+taken[0].attempt,"{}")).status,409);
  // The member cannot bring a cancelled request back; the owner can, and then it is ordinary again.
  const [row]=await (await call("queue",null,"keep")).json();
  const retry=withAudio([{title:"Cancelled"}]);
  retry.set("attempt",row.attempt);
  assert.deepEqual(await reply(await call("queue/"+row.row_id+"/retry",retry,"keep")),
    {status:403,body:{error:"The owner ended this request. Ask the owner to retry it."}});
  assert.equal(env.DB.prepare("SELECT status FROM requests WHERE id=?").bind(row.row_id).first().status,"Error");
  assert.equal((await call("queue/"+row.row_id+"/retry",retry)).status,201);
  const [again]=await (await call("factory")).json();
  assert.equal((await tell(call,[again],"Separating")).status,200);
  assert.equal((await (await call("queue")).json())[0].status,"Separating");
});

test("an upload that never finished is ended after 10 minutes and stops counting toward the limits",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  const put=env.BUCKET.put;
  env.BUCKET.put=()=>new Promise(()=>{});      // the worker "dies" after the insert, before the upload is stored
  for (let n=0;n<3;n++) call("queue",withAudio([{title:"Stuck "+n}]),"m");
  for (let n=0;n<100 && count(env,"SELECT COUNT(*) AS n FROM requests")<3;n++) await new Promise(r=>setTimeout(r,5));
  env.BUCKET.put=put;
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests WHERE attachment=2 AND status='Queued'"),3);
  assert.deepEqual(await (await call("factory")).json(),[]);
  assert.deepEqual(await reply(await add(call,"m")),open);
  const age=title=>env.DB.prepare("UPDATE requests SET upload_started=upload_started-11*60000 WHERE payload LIKE ?")
    .bind('%"'+title+'"%').run();
  age("Stuck 0");
  age("Stuck 1");
  assert.equal((await add(call,"m")).status,201);   // the two old rows are ended first
  const note="The upload did not finish. Attach the file again.";
  const rows=await (await call("queue",null,"m")).json();
  assert.deepEqual(rows.map(r=>[r.title,r.status,r.qa_summary]).slice(0,3),
    [["Stuck 0","Error",note],["Stuck 1","Error",note],["Stuck 2","Queued","Waiting for the factory computer to pick up this request."]]);
  // The factory's regular report also ends old ones.
  age("Stuck 2");
  assert.equal((await tell(call,[],"Queued")).status,200);
  assert.equal(env.DB.prepare("SELECT status FROM requests WHERE id=3").first().status,"Error");
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM requests WHERE attachment=2"),0);
  // Not a final ending: the member may attach the file again.
  await settle(call,"Built");
  const retry=withAudio([{title:"Stuck 0"}]);
  retry.set("attempt",rows[0].attempt);
  env.DB.prepare("DELETE FROM filings").run();
  assert.equal((await call("queue/"+rows[0].row_id+"/retry",retry,"m")).status,201);
});

test("the owner's retries do not count toward a member's retry cap",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  assert.equal((await add(call,"m")).status,201);
  const retry=async role=>{
    await settle(call,"Error");
    const [row]=await (await call("queue",null,role)).json();
    const form=submission([{title:"Song 0"}]);
    form.set("attempt",row.attempt);
    return (await call("queue/"+row.row_id+"/retry",form,role)).status;
  };
  for (let n=0;n<4;n++) assert.equal(await retry("owner"),201);
  assert.equal(count(env,"SELECT retries AS n FROM requests"),0);
  for (let n=0;n<3;n++) assert.equal(await retry("m"),201);
  assert.equal(await retry("m"),429);
});

test("the pinned owner account id is shown to the owner only",async()=>{
  const env=local(), call=caller(env);
  const own=(path,body)=>call(path,body,"acct-owner-77",undefined,{"oai-authenticated-user-email":"owner@example.test"});
  assert.deepEqual((await (await own("members")).json()).owner,{id:"acct-owner-77",fixed:false});
  const {link}=await (await own("invites","{}")).json();
  assert.equal((await call("join",JSON.stringify({token:token(link)}),"m")).status,200);
  const song="f".repeat(24);
  assert.equal((await own("report",JSON.stringify({rows:[],console:"At XMB",songs:[{title:"S",play_id:song,revision:"",seconds:60}]}))).status,200);
  assert.equal((await call("queue",submission([{title:"Song"}]),"m")).status,201);
  const seen=[];
  for (const path of ["library","queue","playtests/"+song,"members","factory"]) seen.push(await (await call(path,null,"m")).text());
  for (const path of ["factory","library","queue"]) seen.push(await (await own(path)).text());
  seen.push(await (await own("report",JSON.stringify({rows:[],console:"At XMB",playtest_cursor:0}))).text());
  for (const text of seen) assert.ok(!text.includes("acct-owner-77"));
  env.FACTORY_OWNER_ID="acct-owner-77";
  assert.deepEqual((await (await own("members")).json()).owner,{id:"acct-owner-77",fixed:true});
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

test("duplicates sent at the same moment as other requests: one copy goes in and duplicates never use a limit",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  const one=title=>call("queue",submission([{title,artist:"Band"}]),"m");
  const rs=await Promise.all([one("Same"),one("same!"),one("SAME"),one("Other A"),one("Other B"),one("Same")]);
  const statuses=rs.map(r=>r.status);
  assert.equal(statuses.filter(s=>s===201).length,3);
  assert.equal(statuses.filter(s=>s===409).length,3);
  const titles=(await (await call("queue",null,"m")).json()).map(r=>r.title.toLowerCase().replace(/!/,"")).sort();
  assert.deepEqual(titles,["other a","other b","same"]);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM filings WHERE requester='m'"),3);
  // The member is now exactly at the open limit: a new title is refused by the limit, a repeat by the duplicate rule.
  assert.deepEqual(await reply(await one("Third")),open);
  assert.equal((await one("Same")).status,409);
  // A batch with an internal repeat and a repeat of a queued song adds only its new rows.
  env.DB.prepare("UPDATE requests SET status='Built'").run();
  const batch=await call("queue",submission([{title:"New",artist:"Band"},{title:"New",artist:"Band"},{title:"Gone",artist:"Band"}]),"m");
  assert.deepEqual([batch.status,(await batch.json()).added],[201,2]);
  assert.equal(count(env,"SELECT COUNT(*) AS n FROM filings WHERE requester='m'"),5);
});

test("media routes: members view covers and previews by exact selector only; the factory relay is owner-only",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m");
  const cover="6".repeat(24), preview="7".repeat(24), play="8".repeat(24), stray="9".repeat(24);
  assert.equal((await call("report",JSON.stringify({rows:[],console:"At XMB",songs:[{cover,preview,play_id:play}]}))).status,200);
  assert.equal((await call("queue",withAudio([{title:"Private upload"}]),"m")).status,201);
  const [job]=await (await call("factory")).json();
  // Objects that exist in storage but are not ready media for that selector are never served.
  env.BUCKET.put("media/cover/"+stray,"stray",{httpMetadata:{contentType:"image/jpeg"}});
  for (const path of ["media/cover/"+stray,"media/album/"+play,"media/preview/"+cover,"media/cover/"+job.attempt.replace(/-/g,"").slice(0,24)])
    assert.equal((await call(path,null,"m")).status,404,path);
  for (const path of ["/api/media/upload/"+job.attempt,"/api/media/cover/../../upload/"+job.attempt,"/api/media/library/"+play,
    "/api/media/cover/"+cover+"/x","/api/media/COVER/"+cover])
    assert.notEqual((await call(path,null,"m")).status,200,path);
  for (const path of ["media-pending","media-ready/cover/"+cover]) {
    const r=await reply(await call(path,path.startsWith("media-ready")?"x":null,"m"));
    assert.deepEqual(r,{status:403,body:{error:"Only the owner can connect the factory or install."}});
  }
  // The intended flow still works for a member: ask, the owner's tab relays, the member views.
  assert.equal((await call("media/cover/"+cover,"{}","m")).status,202);
  assert.deepEqual(await (await call("media-pending")).json(),[{kind:"cover",token:cover}]);
  const jpeg=new Blob(["image"],{type:"image/jpeg"});
  assert.equal((await call("media-ready/cover/"+cover,jpeg)).status,200);
  assert.equal(await (await call("media/cover/"+cover,null,"m")).text(),"image");
  assert.deepEqual(await reply(await call("media/cover/"+cover,null,"stranger")),{status:403,body:gate});
});
