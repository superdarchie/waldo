// Default deny: only the owner (FACTORY_OWNER) and members admitted by an in-app invite get
// past the gate in handle(); anyone else who signs in can only redeem an invite. Only the owner
// can synchronize the home factory, approve an install or manage people. No public write routes.
const json = (value, status=200) => Response.json(value, {status});
const fail = (message, status=400) => json({error:message}, status);
const stamp = () => new Date().toISOString().slice(0,16).replace("T"," ") + " UTC";
const maxUpload = 24 * 1024 * 1024;
// Member limits (the owner is exempt). "Open" means the factory still has work to do on it.
const memberOpen = 3, memberDaily = 5, pendingTotal = 20;
const inviteDays = 7, invitesOpen = 20;
const active = "('Queued','Separating','Analyzing','Charting','Building','Deploying')";
const notInvited = {error:"Songbook is private. Ask the owner for an invitation link.",invite:true};
const badInvite = "This invitation link does not work. Ask the owner for a new one.";
const digest = async text => [...new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(text)))]
  .map(b=>b.toString(16).padStart(2,"0")).join("");
const states = new Set(["Queued","Needs audio","Separating","Analyzing","Charting","QA Failed","Building",
  "Built","Deploying","Installed","Error","Exported","Install failed"]);

function valid(row) {
  const fields = ["title","artist","mode","genre","target_vocals","vocal_gender"];
  return row && typeof row === "object" && Object.keys(row).every(k => fields.includes(k) &&
    typeof row[k] === "string" && row[k].length <= 180 && !/[\p{C}]/u.test(row[k]) && !/^[=+@-]/.test(row[k].trim())) &&
    row.title?.trim() && ["Song","Song + MP3","Media"].includes(row.mode || "Song") &&
    ["Auto","1","2","3"].includes(row.target_vocals ?? "Auto") && ["","male","female"].includes(row.vocal_gender ?? "");
}

async function limit(env, who, adding, fresh) {
  const count = async (where, ...values) =>
    (await env.DB.prepare("SELECT COUNT(*) AS n FROM requests WHERE "+where).bind(...values).first()).n;
  if (await count("requester=? AND status IN "+active,who) + adding > memberOpen)
    return `Members can have ${memberOpen} songs in progress. Add more when one finishes.`;
  if (fresh && await count("requester=? AND filed>?",who,Date.now()-86400000) + adding > memberDaily)
    return `Members can add ${memberDaily} songs a day. Try again tomorrow.`;
  if (await count("status IN "+active) + adding > pendingTotal)
    return "The request queue is full right now. Try again later.";
  return "";
}

async function enqueue(req, env, id, owner, online, who) {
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
    if (previous && !owner && previous.requester !== who) return fail("Only the person who asked can update this request.",403);
    if (!previous || !["Error","Needs audio","QA Failed"].includes(previous.status) ||
        form.get("attempt") !== previous.attempt) return fail("Request changed. Refresh the queue.",409);
    if (!audio && previous.status === "Needs audio") return fail("Attach your recording first.");
  }
  const busy = !owner && await limit(env,who,rows.length,!id);
  if (busy) return fail(busy,429);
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
      "INSERT INTO requests(attempt,payload,updated,attachment,approved_until,requester,filed) VALUES(?,?,?,?,?,?,?)")
      .bind(i?crypto.randomUUID():attempt,JSON.stringify(row),stamp(),audio?1:0,approvedUntil,who,Date.now())));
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

// The link carries the token in its fragment, so it never appears in a request line or log.
// Only a SHA-256 of the 256-bit token is stored; a join looks the invite up by that hash.
async function invite(req, env) {
  const body = await req.json().catch(()=>null);
  if (!body || typeof body!=="object" || Array.isArray(body) || Object.keys(body).some(k=>k!=="label") ||
      (body.label!==undefined && (typeof body.label!=="string" || body.label.length>40 || /[\p{C}]/u.test(body.label))))
    return fail("Use a short name, up to 40 characters.");
  const now = Date.now();
  const open = await env.DB.prepare("SELECT COUNT(*) AS n FROM invites WHERE used_by IS NULL AND revoked=0 AND expires>?")
    .bind(now).first();
  if (open.n >= invitesOpen) return fail("Revoke an unused invite first.",409);
  const token = btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(32))))
    .replace(/\+/g,"-").replace(/\//g,"_").replace(/=+$/,"");
  const id = crypto.randomUUID(), expires = now + inviteDays*86400000;
  await env.DB.prepare("INSERT INTO invites(id,token_hash,label,created,expires) VALUES(?,?,?,?,?)")
    .bind(id,await digest(token),(body.label||"").trim(),now,expires).run();
  return json({id,expires,link:new URL(req.url).origin+"/#join="+token},201);
}

async function people(env) {
  const {results:members} = await env.DB.prepare(`SELECT members.invite AS id,members.email,members.joined,invites.label
    FROM members LEFT JOIN invites ON invites.id=members.invite ORDER BY members.joined`).all();
  const {results:invites} = await env.DB.prepare(`SELECT id,label,created,expires FROM invites
    WHERE used_by IS NULL AND revoked=0 AND expires>? ORDER BY created`).bind(Date.now()).all();
  return json({members:members.map(m=>({...m,label:m.label||""})),invites});
}

// Removing a member keeps their requests but forgets who filed them.
async function remove(env, id) {
  const member = await env.DB.prepare("SELECT user_id FROM members WHERE invite=?").bind(id).first();
  if (!member) return fail("This person was already removed.",409);
  await env.DB.batch([
    env.DB.prepare("DELETE FROM members WHERE user_id=?").bind(member.user_id),
    env.DB.prepare("UPDATE requests SET requester=NULL WHERE requester=?").bind(member.user_id),
    env.DB.prepare("UPDATE invites SET used_by='' WHERE used_by=?").bind(member.user_id)]);
  return json({ok:true});
}

// One conditional UPDATE consumes the invite, so of two visitors racing for a link exactly one
// wins. Every failure (malformed, unknown, used, revoked, expired) gets the same answer.
async function join(req, env, identity, email) {
  const body = await req.json().catch(()=>null);
  const token = body && typeof body==="object" && Object.keys(body).length===1 && body.token;
  if (typeof token!=="string" || !/^[\w-]{43}$/.test(token)) return fail(badInvite,403);
  const hash = await digest(token), now = Date.now();
  const [used] = await env.DB.batch([
    env.DB.prepare("UPDATE invites SET used_by=?,used_at=? WHERE token_hash=? AND used_by IS NULL AND revoked=0 AND expires>?")
      .bind(identity,now,hash,now),
    env.DB.prepare(`INSERT OR IGNORE INTO members(user_id,email,joined,invite)
      SELECT ?,?,?,id FROM invites WHERE token_hash=? AND used_by=?`)
      .bind(identity,String(email||"").slice(0,254),now,hash,identity)]);
  return used.meta.changes ? json({joined:true}) : fail(badInvite,403);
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
  // The gate. Nothing below this line is reachable without owner or member standing.
  if (!owner && !(await env.DB.prepare("SELECT 1 AS ok FROM members WHERE user_id=?").bind(identity).first())) {
    if (post && path==="/api/join") return join(req,env,identity,email);
    return json(notInvited,403);
  }
  if (post && path==="/api/join") return json({joined:true});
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
    // Members see every request but only learn which are their own; the owner also sees who asked.
    const {results}=await env.DB.prepare(`SELECT requests.*,members.email AS by_email,invites.label AS by_label
      FROM requests LEFT JOIN members ON members.user_id=requests.requester
      LEFT JOIN invites ON invites.id=members.invite ORDER BY requests.id`).all();
    return json(results.map(({id,payload,attempt,updated,status,qa_summary,shortname,reference,install_until,approved_until,received,
      requester,by_email,by_label})=>
      ({...JSON.parse(payload),row_id:id,attempt,updated,status:install_until>Date.now()?"Install requested":status,
        approvedUntil:approved_until>Date.now()?approved_until:0,
        qa_summary:received?qa_summary:"Waiting for the factory computer to pick up this request.",shortname,reference,
        mine:requester===identity,...(owner && by_email ? {by:by_label||by_email} : {})})));
  }
  if (post && path==="/api/queue") return enqueue(req,env,null,owner,online,identity);
  const marker = path.match(/^\/api\/playtests\/([a-f0-9]{24})$/);
  if ((get || post) && marker) return playtest(req,env,marker[1]);
  const retry = path.match(/^\/api\/queue\/(\d+)\/retry$/);
  if (post && retry) return enqueue(req,env,Number(retry[1]),owner,online,identity);
  if (/^\/api\/(invites|members)(\/|$)/.test(path) && !owner) return fail("Only the owner can invite people.",403);
  if (get && path==="/api/members") return people(env);
  if (post && path==="/api/invites") return invite(req,env);
  const revoke = path.match(/^\/api\/invites\/([0-9a-f-]{36})\/revoke$/);
  if (post && revoke) {
    const result = await env.DB.prepare("UPDATE invites SET revoked=1 WHERE id=? AND used_by IS NULL AND revoked=0")
      .bind(revoke[1]).run();
    return result.meta.changes ? json({ok:true}) : fail("This invite was already used or revoked.",409);
  }
  const removal = path.match(/^\/api\/members\/([0-9a-f-]{36})\/remove$/);
  if (post && removal) return remove(env,removal[1]);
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
