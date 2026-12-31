import {test, before} from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {handle} from "./worker.mjs";
import {local} from "./local.mjs";
const env = local();
const caller = env => (path,body,role="owner",method) => {
  const headers = {"X-Songbook":"1"};
  if(role) {
    headers["oai-authenticated-user-id"]=role;
    headers["oai-authenticated-user-email"]=role+"@example.test";
  }
  return handle(new Request("https://waldo.example"+(path.startsWith("/")?path:"/api/"+path),
    {headers,method:method||(body?"POST":"GET"),body}),env,{});
};
const call = caller(env);
const gate = {error:"Songbook is private. Ask the owner for an invitation link.",invite:true};
const token = link => link.match(/#join=([\w-]+)$/)[1];
async function invite(call, label) {
  const r = await call("invites",JSON.stringify(label===undefined?{}:{label}));
  assert.equal(r.status,201);
  return r.json();
}
async function admit(call, role) {
  const {link} = await invite(call,role);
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
const badInvite = {error:"This invitation link does not work. Ask the owner for a new one."};

test("only the owner creates, lists, revokes and removes; invite tokens are stored only as hashes",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"member");
  const {id,link,expires}=await invite(call,"Sam");
  assert.match(link,/^https:\/\/waldo\.example\/#join=[\w-]{43}$/);
  assert.ok(Math.abs(expires-Date.now()-7*86400000)<5000);
  const stored=dump(env);
  assert.ok(!stored.includes(token(link)));
  const row=env.DB.prepare("SELECT * FROM invites WHERE id=?").bind(id).first();
  assert.equal(row.token_hash,createHash("sha256").update(token(link)).digest("hex"));
  const list=await (await call("members")).json();
  assert.deepEqual(list.invites,[{id,label:"Sam",created:row.created,expires}]);
  assert.deepEqual(list.members.map(m=>[m.email,m.label]),[["member@example.test","member"]]);
  assert.ok(!JSON.stringify(list).includes(token(link)));
  const member=list.members[0].id;
  const owned=["members",null,"invites","{}","invites/"+id+"/revoke","{}","members/"+member+"/remove","{}"];
  for (let n=0;n<owned.length;n+=2) {
    assert.deepEqual(await reply(await call(owned[n],owned[n+1],"member")),
      {status:403,body:{error:"Only the owner can invite people."}});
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

test("a removed member is locked out and their requests stay without their id",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"erin");
  assert.equal((await call("queue",submission([{title:"Kept"}]),"erin")).status,201);
  const [mine]=await (await call("queue",null,"erin")).json();
  assert.equal(mine.mine,true);
  const [seen]=await (await call("queue")).json();
  assert.equal(seen.by,"erin");
  const {members:[member]}=await (await call("members")).json();
  assert.equal((await call("members/"+member.id+"/remove","{}")).status,200);
  for (const path of ["library","queue","playtests/"+"a".repeat(24)])
    assert.deepEqual(await reply(await call(path,null,"erin")),{status:403,body:gate});
  const [kept]=await (await call("queue")).json();
  assert.equal(kept.title,"Kept");
  assert.equal(kept.by,undefined);
  assert.ok(!dump(env).includes("erin@example.test"));
  assert.equal(env.DB.prepare("SELECT COUNT(*) AS n FROM requests WHERE requester IS NOT NULL").first().n,0);
  assert.equal(env.DB.prepare("SELECT COUNT(*) AS n FROM invites WHERE used_by='erin'").first().n,0);
  await admit(call,"erin");
  assert.equal((await call("library",null,"erin")).status,200);
});

test("default deny: a signed-in non-member reaches no route except join",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"member");
  const form=submission([{title:"Private"}]);
  form.set("audio",new Blob(["sample"]),"recording.wav");
  assert.equal((await call("queue",form,"member")).status,201);
  const [job]=await (await call("factory")).json();
  const {id:pending}=await invite(call);
  const {members:[member]}=await (await call("members")).json();
  const song="a".repeat(24);
  assert.equal((await call("report",JSON.stringify({rows:[],console:"At XMB",allow_install:true,
    songs:[{title:"Library song",play_id:song,revision:"",seconds:100}]}))).status,200);
  const samples=["/api/playtests/"+song,"/api/queue/1/retry","/api/cancel-install/"+job.attempt,"/api/upload/"+job.attempt,
    "/api/install/"+job.attempt,"/api/invites/"+pending+"/revoke","/api/members/"+member.id+"/remove"];
  const source=readFileSync("worker.mjs","utf8");
  const literal=[...source.matchAll(/path\s*===\s*"([^"]+)"/g)].map(m=>m[1]);
  const patterns=[...source.matchAll(/path\.match\(\/(.+?)\/\)/g)].map(m=>new RegExp(m[1]));
  assert.ok(literal.length>=7 && patterns.length>=7,"route scan found too few routes");
  for (const pattern of patterns)
    assert.ok(samples.some(s=>pattern.test(s)),"add a sample path for the new route "+pattern);
  const before=dump(env), library=env.BUCKET.get("library").body;
  const paths=[...new Set([...literal,...samples,"/","/api/","/api/unknown","/assets/app.js","/api/library?x=1"])];
  for (const path of paths) for (const method of ["GET","POST","PUT","DELETE"]) {
    const body=method==="GET"?undefined:path==="/api/queue"?submission([{title:"Sneak"}]):"{}";
    const r=await reply(await call(path,body,"stranger",method));
    if (method==="POST" && path==="/api/join") assert.deepEqual(r,{status:403,body:badInvite});
    else assert.deepEqual(r,{status:403,body:gate},method+" "+path);
  }
  assert.equal(dump(env),before);
  assert.equal(env.BUCKET.get("library").body,library);
  assert.ok(env.BUCKET.get("upload/"+job.attempt));
});

test("member limits: open requests, requests per day and the shared queue; the owner is exempt",async()=>{
  const env=local(), call=caller(env);
  await admit(call,"m1");
  await admit(call,"m2");
  const add=(role,n=1,title="Song")=>call("queue",submission(Array.from({length:n},(_,i)=>({title:title+" "+i}))),role);
  const open={status:429,body:{error:"Members can have 3 songs in progress. Add more when one finishes."}};
  const daily={status:429,body:{error:"Members can add 5 songs a day. Try again tomorrow."}};
  const full={status:429,body:{error:"The request queue is full right now. Try again later."}};
  assert.deepEqual(await reply(await add("m1",4)),open);
  for (let n=0;n<3;n++) assert.equal((await add("m1",1,"First"+n)).status,201);
  assert.deepEqual(await reply(await add("m1")),open);
  const jobs=await (await call("factory")).json();
  assert.equal((await call("report",JSON.stringify({rows:jobs.map(j=>({cloud_id:j.attempt,status:"Built",reference:"",
    shortname:"",qa_summary:""})),console:"At XMB",allow_install:false,songs:[]}))).status,200);
  assert.equal((await add("m1",2)).status,201);
  assert.deepEqual(await reply(await add("m1")),daily);
  // Someone else's request cannot be retried by another member.
  const queue=await (await call("queue",null,"m2")).json();
  assert.ok(queue.every(r=>r.mine===false && !("by" in r)));
  const retry=submission([{title:"First0 0"}]);
  retry.set("attempt",queue[0].attempt);
  assert.equal((await call("queue/"+queue[0].row_id+"/retry",retry,"m2")).status,403);
  assert.equal((await add("owner",15)).status,201);
  assert.equal((await add("m2",3)).status,201);
  assert.deepEqual(await reply(await add("m2")),open);
  assert.equal((await add("owner",30)).status,201);
  env.DB.prepare("UPDATE requests SET status='Built' WHERE requester='m2'").run();
  assert.deepEqual(await reply(await add("m2")),full);
  const owners=(await (await call("queue")).json());
  assert.deepEqual([...new Set(owners.map(r=>r.by))].sort(),["m1","m2",undefined].sort());
});

test("requester identity never reaches the factory-facing routes",async()=>{
  const env=local(), call=caller(env);
  const {link}=await invite(call,"Quinn");
  assert.equal((await call("join",JSON.stringify({token:token(link)}),"member-7f3a")).status,200);
  const form=submission([{title:"Upload"}]);
  form.set("audio",new Blob(["sample"]),"recording.wav");
  form.set("lyrics",new Blob(["text"]),"lyrics.txt");
  assert.equal((await call("queue",form,"member-7f3a")).status,201);
  assert.equal((await call("queue",submission([{title:"Plain",artist:"Band"}]),"member-7f3a")).status,201);
  const song="c".repeat(24);
  const snapshot={rows:[],console:"At XMB",allow_install:true,songs:[{title:"S",play_id:song,revision:"",seconds:90}]};
  assert.equal((await call("report",JSON.stringify(snapshot))).status,200);
  assert.equal((await call("playtests/"+song,JSON.stringify({song,at_s:5,revision:"",part:"vocals",issue:"late"}),
    "member-7f3a")).status,200);
  const factory=await call("factory"), jobs=await factory.clone().json();
  const seen=[await factory.text()];
  for (const job of jobs) {
    assert.deepEqual(Object.keys(job).sort(),["attempt","install","item","previous","upload"]);
    if (job.upload) seen.push(await (await call("upload/"+job.attempt)).text());
  }
  assert.equal(seen.length,2);
  seen.push(await (await call("report",JSON.stringify({...snapshot,playtest_cursor:0}))).text());
  seen.push(await (await call("library")).text(), await (await call("library",null,"member-7f3a")).text());
  seen.push(await (await call("playtests/"+song)).text());
  for (const text of seen) for (const secret of ["member-7f3a","example.test","Quinn"])
    assert.ok(!text.includes(secret),secret);
});
