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
