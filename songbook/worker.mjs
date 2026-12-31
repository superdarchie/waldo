// The private Sites sign-in policy admits household members. Only the owner can
// synchronize the home factory or approve an install. No public write routes.
const json = (value, status=200) => Response.json(value, {status});
const fail = (message, status=400) => json({error:message}, status);
const stamp = () => new Date().toISOString().slice(0,16).replace("T"," ") + " UTC";
const maxUpload = 24 * 1024 * 1024;
const states = new Set(["Queued","Needs audio","Separating","Analyzing","Charting","QA Failed","Building",
  "Built","Deploying","Installed","Error","Exported","Install failed"]);

function valid(row) {
  const fields = ["title","artist","mode","genre","target_vocals","vocal_gender"];
  return row && typeof row === "object" && Object.keys(row).every(k => fields.includes(k) &&
    typeof row[k] === "string" && row[k].length <= 180 && !/[\p{C}]/u.test(row[k]) && !/^[=+@-]/.test(row[k].trim())) &&
    row.title?.trim() && ["Song","Song + MP3","Media"].includes(row.mode || "Song") &&
    ["Auto","1","2","3"].includes(row.target_vocals ?? "Auto") && ["","male","female"].includes(row.vocal_gender ?? "");
}

async function enqueue(req, env, id, owner, online) {
  if (Number(req.headers.get("content-length")) > maxUpload) return fail("Upload limit is 24 MB.",413);
  const data = await req.arrayBuffer();
  if (data.byteLength > maxUpload) return fail("Upload limit is 24 MB.",413);
  const type = req.headers.get("content-type");
  let form, rows;
  try {
    form = await new Response(data,{headers:{"Content-Type":type}}).formData();
    rows = JSON.parse(form.get("items"));
  } catch { return fail("Invalid request."); }
  if (!Array.isArray(rows) || !rows.length || rows.length > 50 || !rows.every(valid))
    return fail("Enter 1–50 titles and check your request fields.");
  rows = rows.map(r => ({artist:"",mode:"Song",...Object.fromEntries(Object.entries(r).map(([k,v])=>[k,v.trim()]))}));
  const audio = form.get("audio");
  let approvedUntil = 0;
  if (form.get("install") === "yes") {
    if (!owner) return fail("Only the owner can approve installation.",403);
    if (id || rows.length !== 1 || rows[0].mode === "Media")
      return fail("Approve a single new song at a time.");
    if (!(await online())?.installs) return fail("Connect the factory with installation enabled.",409);
    approvedUntil = Date.now() + 2 * 60 * 60 * 1000;
  }
  if ((id || audio) && rows.length !== 1) return fail("Attach files to one request at a time.");
  if (audio && (!audio.size || !/\.(wav|flac|mp3|m4a|aac|ogg|opus|wma|aiff|mp4|mkv|mov|webm)$/i.test(audio.name)))
    return fail("Choose a supported audio or video file.");
  if ((form.has("lyrics") || form.has("cover")) && (!audio || rows[0].mode === "Media"))
    return fail("Attach the recording with your lyrics and art.");
  const attempt = crypto.randomUUID();
  let previous;
  if (id) {
    previous = await env.DB.prepare("SELECT * FROM requests WHERE id=?").bind(id).first();
    if (!previous || !["Error","Needs audio","QA Failed"].includes(previous.status) ||
        form.get("attempt") !== previous.attempt) return fail("Request changed. Refresh the queue.",409);
    if (!audio && previous.status === "Needs audio") return fail("Attach your recording first.");
  }
  if (audio) await env.BUCKET.put("upload/"+attempt,data,{httpMetadata:{contentType:type}});
  if (id) {
    const result = await env.DB.prepare(`UPDATE requests SET previous=attempt,attempt=?,updated=?,status='Queued',
      attachment=?,received=0,qa_summary='',shortname='',install_until=0,approved_until=0 WHERE id=? AND attempt=? AND status=?`)
      .bind(attempt,stamp(),audio?1:0,id,previous.attempt,previous.status).run();
    if (!result.meta.changes) {
      if (audio) await env.BUCKET.delete("upload/"+attempt);
      return fail("Request changed. Refresh the queue.",409);
    }
  } else {
    await env.DB.batch(rows.map((row,i)=>env.DB.prepare(
      "INSERT INTO requests(attempt,payload,updated,attachment,approved_until) VALUES(?,?,?,?,?)")
      .bind(i?crypto.randomUUID():attempt,JSON.stringify(row),stamp(),audio?1:0,approvedUntil)));
  }
  return json({added:rows.length},201);
}

async function playtest(req, env, key) {
  if (req.method==="POST") {
    const flag=await req.json().catch(()=>null);
    const parts=["vocals","harm1","harm2","harm3"];
    const issues=["great","early","late","pitch","missing","talky","handoff","harmony","breath"];
    if (!flag || Object.keys(flag).length!==5 || flag.song!==key ||
        !Number.isInteger(flag.at_s) || flag.at_s<0 || flag.at_s>86400 ||
        !parts.includes(flag.part) || !issues.includes(flag.issue) ||
        typeof flag.revision!=="string" || !/^(?:[0-9a-f]{16})?$/.test(flag.revision))
      return fail("Check the time and vocal part.");
    const snapshot=await env.BUCKET.get("library");
    const song=snapshot && (await snapshot.json()).find(s=>s.play_id===key);
    if (!song || flag.at_s>(song.seconds || 86400)) return fail("Check the song and time.");
    if (flag.revision!==(song.revision||"")) return fail("Chart changed. Refresh the library.",409);
    await env.DB.prepare("INSERT INTO playtests(song,at_s,part,issue,revision) VALUES(?,?,?,?,?)")
      .bind(key,flag.at_s,flag.part,flag.issue,flag.revision).run();
  }
  const {results}=await env.DB.prepare(
    "SELECT at_s,part,issue,revision FROM playtests WHERE song=? ORDER BY id DESC LIMIT 100").bind(key).all();
  return json(results);
}

async function report(req, env) {
  const {rows,console:state,allow_install,songs,inventory="",busy=false,playtest_cursor} = await req.json();
  if (!Array.isArray(rows) || rows.length > 500 || typeof state !== "string") return fail("Invalid factory snapshot.");
  if (Array.isArray(songs) && songs.length) await env.BUCKET.put("library",JSON.stringify(songs));
  const statements = [env.DB.prepare("INSERT OR REPLACE INTO factory(id,seen,console,installs,inventory) VALUES(1,?,?,?,?)")
    .bind(Date.now(),state.slice(0,80),allow_install?1:0,String(inventory).slice(0,160))];
  for (const r of rows) {
    if (!states.has(r.status)) continue;
    // Ignore late replies to earlier attempts. A status update acknowledges the import.
    statements.push(env.DB.prepare(`UPDATE requests SET received=1,status=?,updated=?,qa_summary=?,shortname=?,
      reference=?,install_until=CASE WHEN ? IN ('Deploying','Installed','Install failed') THEN 0 ELSE install_until END,
      approved_until=CASE WHEN ? IN ('Needs audio','Error','QA Failed','Deploying','Installed','Install failed')
        THEN 0 ELSE approved_until END
      WHERE attempt=? AND (received=0 OR status!=? OR qa_summary!=? OR shortname!=? OR reference!=?)
      AND (status!='Installed' OR ?='Installed')`).bind(r.status,stamp(),r.qa_summary,r.shortname,r.reference,
        r.status,r.status,r.cloud_id,r.status,r.qa_summary,r.shortname,r.reference,r.status));
    // Consume this attempt's approval once. A late status or failed install cannot re-arm it.
    if (r.status === "Built" && allow_install && !busy && state === "At XMB") {
      const now = Date.now();
      statements.push(env.DB.prepare(`UPDATE requests SET install_until=MIN(approved_until,?),approved_until=0
        WHERE attempt=? AND status='Built' AND approved_until>?`).bind(now+120000,r.cloud_id,now));
    }
  }
  for (let n=0; n<statements.length; n+=80) await env.DB.batch(statements.slice(n,n+80));
  const consumed = await env.DB.prepare("SELECT attempt FROM requests WHERE received=1 AND attachment=1 LIMIT 50").all();
  if (consumed.results.length) {
    await env.BUCKET.delete(consumed.results.map(r=>"upload/"+r.attempt));
    await env.DB.batch(consumed.results.map(r=>env.DB.prepare("UPDATE requests SET attachment=0 WHERE attempt=?").bind(r.attempt)));
  }
  if (Number.isSafeInteger(playtest_cursor) && playtest_cursor>=0) {
    const {results}=await env.DB.prepare(
      "SELECT id,song,at_s,part,issue,revision FROM playtests WHERE id>? ORDER BY id LIMIT 100")
      .bind(playtest_cursor).all();
    return json({ok:true,playtests:results});
  }
  return json({ok:true});
}

export async function handle(req, env, assets) {
  const path = new URL(req.url).pathname;
  const get = req.method === "GET", post = req.method === "POST";
  if (get && Object.hasOwn(assets,path)) {
    const [type,body] = assets[path];
    return new Response(body,{headers:{"Content-Type":type+"; charset=utf-8"}});
  }
  const identity = req.headers.get("oai-authenticated-user-id");
  const email = req.headers.get("oai-authenticated-user-email");
  const owner = Boolean(email && env.FACTORY_OWNER && email.toLowerCase()===env.FACTORY_OWNER.toLowerCase());
  if (!identity) return fail("Sign in to Songbook first.",401);
  if (post && req.headers.get("X-Songbook") !== "1") return fail("Invalid origin",403);
  const online = async () => {
    const info = await env.DB.prepare("SELECT * FROM factory WHERE id=1").first();
    return info && Date.now()-info.seen < 150000 ? info : null;
  };
  if (get && path==="/api/library") {
    const snapshot = await env.BUCKET.get("library"), live=await online();
    return json({songs:snapshot?await snapshot.json():[],mode:"hosted",owner,worker:Boolean(live),
      console:live?.console,inventory:live?.inventory,canApprove:Boolean(owner && live?.installs),
      canInstall:Boolean(owner && live?.installs && live.console==="At XMB")});
  }
  if (get && path==="/api/queue") {
    const {results}=await env.DB.prepare("SELECT * FROM requests ORDER BY id").all();
    return json(results.map(({id,payload,attempt,updated,status,qa_summary,shortname,reference,install_until,approved_until,received})=>
      ({...JSON.parse(payload),row_id:id,attempt,updated,status:install_until>Date.now()?"Install requested":status,
        approvedUntil:approved_until>Date.now()?approved_until:0,
        qa_summary:received?qa_summary:"Waiting for the factory computer to pick up this request.",shortname,reference})));
  }
  if (post && path==="/api/queue") return enqueue(req,env,null,owner,online);
  const marker = path.match(/^\/api\/playtests\/([a-f0-9]{24})$/);
  if ((get || post) && marker) return playtest(req,env,marker[1]);
  const retry = path.match(/^\/api\/queue\/(\d+)\/retry$/);
  if (post && retry) return enqueue(req,env,Number(retry[1]),owner,online);
  if (!owner) return fail("Only the owner can connect the factory or install.",403);
  const cancel = path.match(/^\/api\/cancel-install\/([0-9a-f-]{36})$/);
  if (post && cancel) {
    const result = await env.DB.prepare("UPDATE requests SET approved_until=0 WHERE attempt=? AND approved_until>?")
      .bind(cancel[1],Date.now()).run();
    return result.meta.changes ? json({ok:true}) : fail("Approval has expired or installation was already requested.",409);
  }
  if (get && path==="/api/factory") {
    const {results}=await env.DB.prepare("SELECT * FROM requests WHERE received=0 OR install_until>? ORDER BY id LIMIT 50")
      .bind(Date.now()).all();
    return json(results.map(r=>({attempt:r.attempt,previous:r.previous,upload:Boolean(r.attachment),
      item:JSON.parse(r.payload),install:r.install_until>Date.now()})));
  }
  const file = path.match(/^\/api\/upload\/([0-9a-f-]{36})$/);
  if (get && file) {
    const value = await env.BUCKET.get("upload/"+file[1]);
    if (!value) return fail("Upload unavailable",404);
    return new Response(value.body,{headers:{"Content-Type":value.httpMetadata.contentType}});
  }
  if (post && path==="/api/report") return report(req,env);
  const install = path.match(/^\/api\/install\/([0-9a-f-]{36})$/);
  if (post && install) {
    const live = await online();
    if (!live?.installs || live.console!=="At XMB") return fail("Check the factory and quit to the PS3 home screen.",409);
    const result = await env.DB.prepare(`UPDATE requests SET install_until=?,approved_until=0 WHERE attempt=? AND
      status IN ('Built','Install failed') AND install_until<=?`).bind(Date.now()+120000,install[1],Date.now()).run();
    return result.meta.changes ? json({ok:true}) : fail("Refresh the queue and check this package.",409);
  }
  return fail("Unknown request",404);
}

export async function serve(req,env,assets) {
  let response;
  try { response=await handle(req,env,assets); }
  catch { response=fail("Songbook could not complete that request. Refresh to check the queue.",500); }
  response.headers.set("Cache-Control","no-store");
  response.headers.set("X-Content-Type-Options","nosniff");
  response.headers.set("Referrer-Policy","no-referrer");
  response.headers.set("Content-Security-Policy","default-src 'self'; connect-src 'self' http://127.0.0.1:*; img-src 'self' blob:; base-uri 'none'; form-action 'self'");
  return response;
}
