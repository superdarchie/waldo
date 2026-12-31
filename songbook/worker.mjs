// Default deny: only the owner (FACTORY_OWNER) and members admitted by an in-app invite get
// past the gate in handle(); anyone else who signs in can only redeem an invite. Only the owner
// can synchronize the home factory, approve an install or manage people. No public write routes.
const json = (value, status=200) => Response.json(value, {status});
const fail = (message, status=400) => json({error:message}, status);
const stamp = () => new Date().toISOString().slice(0,16).replace("T"," ") + " UTC";
const maxUpload = 24 * 1024 * 1024;
// Member limits (the owner is exempt). "Open" means the factory still has work to do on it.
// A filing is a new request or a retry; the daily cap counts both.
const memberOpen = 3, memberDaily = 5, memberRetries = 3, pendingTotal = 20;
const playtestsPerSong = 20, playtestsDaily = 60;
const inviteDays = 7, invitesOpen = 20;
const day = 86400000, staleUpload = 10 * 60000;  // an unfinished upload older than this is ended
const active = "('Queued','Separating','Analyzing','Charting','Building','Deploying')";
// Statuses the duplicate check treats as finished (the same set dedupe() uses).
const settled = "('Error','QA Failed','Installed','Exported','Built','Install failed')";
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

// The member limits as one SQL condition, so a request is written only by the same statement
// that checks it still fits: parallel requests cannot all pass a count taken before any insert.
function fits(owner, who, adding) {
  return {sql:`(? OR ((SELECT COUNT(*) FROM requests WHERE requester=? AND status IN ${active})+?<=${memberOpen}
    AND (SELECT COUNT(*) FROM filings WHERE requester=? AND at>?)+?<=${memberDaily}
    AND (SELECT COUNT(*) FROM requests WHERE status IN ${active})+?<=${pendingTotal}))`,
    values:[owner?1:0,who,adding,who,Date.now()-day,adding,adding]};
}

// Only explains a refusal that fits() already made.
async function refusal(env, who, adding) {
  const count = async (sql, ...values) => (await env.DB.prepare(sql).bind(...values).first()).n;
  if (await count("SELECT COUNT(*) AS n FROM requests WHERE requester=? AND status IN "+active,who) + adding > memberOpen)
    return fail(`Members can have ${memberOpen} songs in progress. Add more when one finishes.`,429);
  if (await count("SELECT COUNT(*) AS n FROM filings WHERE requester=? AND at>?",who,Date.now()-day) + adding > memberDaily)
    return fail(`Members can add or retry ${memberDaily} songs a day. Try again tomorrow.`,429);
  return fail("The request queue is full right now. Try again later.",429);
}

// Requests ended here are ones the factory has not reported on; their uploads are deleted. An
// owner's ending is final: later factory reports leave the row alone and members cannot retry it
// (a factory tab that already took the job may still build it on the PC).
async function end(env, where, values, note, final=false) {
  const {results} = await env.DB.prepare(`SELECT attempt FROM requests WHERE received=0 AND attachment>0 AND ${where}`)
    .bind(...values).all();
  const result = await env.DB.prepare(`UPDATE requests SET status='Error',qa_summary=?,updated=?,received=1,attachment=0,
    approved_until=0,install_until=0,cancelled=? WHERE received=0 AND ${where}`).bind(note,stamp(),final?1:0,...values).run();
  if (results.length) await env.BUCKET.delete(results.map(r=>"upload/"+r.attempt));
  return result.meta.changes;
}

// A worker that died mid-upload leaves its row waiting (attachment=2): end it so it stops counting.
const sweep = env => end(env,"attachment=2 AND upload_started<?",[Date.now()-staleUpload],
  "The upload did not finish. Attach the file again.");

// Store a recording only once its row is in. Until then (attachment=2) the factory does not list it.
async function store(env, attempt, data, type) {
  try {
    await env.BUCKET.put("upload/"+attempt,data,{httpMetadata:{contentType:type}});
    const done = await env.DB.prepare("UPDATE requests SET attachment=1 WHERE attempt=? AND attachment=2").bind(attempt).run();
    if (done.meta.changes) return null;
    await env.BUCKET.delete(["upload/"+attempt]);
    return fail("Request changed. Refresh the queue.",409);
  } catch {
    await end(env,"attempt=?",[attempt],"The upload did not finish. Attach the file again.");
    return fail("The upload did not finish. Attach the file again.",500);
  }
}

// Phone reads and the factory's responses share only opaque, versioned selectors.
// Previews are generated on demand. The phone cannot specify a path or a clip offset.
const ttl = 30 * 60 * 1000;
const mediaType = {cover:"image/jpeg",preview:"audio/mpeg",album:"image/jpeg"};
const mediaKey = (kind, token) => "media/"+kind+"/"+token;
async function snapshotSong(env, field, token) {
  const snapshot = await env.BUCKET.get("library");
  return snapshot && (await snapshot.json()).find(s=>s[field]===token);
}

async function media(req, env, kind, token, online) {
  const now = Date.now();
  const row = await env.DB.prepare("SELECT * FROM song_media WHERE token=? AND kind=?").bind(token,kind).first();
  if (row?.ready===1 && (kind!=="preview" || row.requested > now-ttl)) {
    const item = await env.BUCKET.get(mediaKey(kind,token));
    if (item) return new Response(item.body,{headers:{"Content-Type":item.httpMetadata.contentType}});
  }
  if (kind==="album") return fail("Artwork unavailable.",404);
  if (row?.ready===-1 && row.requested>now-60000) return fail("The factory could not prepare this file.",404);
  if (row?.ready===0 && row.requested>now-60000) return json({waiting:true},202);
  if (req.method!=="POST") return fail("Not ready.",404);
  if (!await online()) return fail("Connect the home factory for this preview.",409);
  if (!await snapshotSong(env,kind,token)) return fail("Refresh the library and try again.",404);
  await env.DB.prepare("INSERT OR REPLACE INTO song_media(token,kind,requested) VALUES(?,?,?)")
    .bind(token,kind,now).run();
  return json({waiting:true},202);
}

async function mediaJobs(env) {
  const now=Date.now();
  const expired=await env.DB.prepare("SELECT token FROM song_media WHERE kind='preview' AND requested<=? LIMIT 25")
    .bind(now-ttl).all();
  if (expired.results.length) {
    await env.BUCKET.delete(expired.results.map(r=>mediaKey("preview",r.token)));
    await env.DB.batch(expired.results.map(r=>env.DB.prepare("DELETE FROM song_media WHERE token=? AND requested<=?")
      .bind(r.token,now-ttl)));
  }
  const {results}=await env.DB.prepare(`SELECT kind,token FROM song_media WHERE ready=0 AND requested>?
    ORDER BY kind DESC,requested LIMIT 10`).bind(now-60000).all();
  return json(results);
}

async function receiveMedia(req, env, kind, token) {
  const row = await env.DB.prepare("SELECT * FROM song_media WHERE token=? AND kind=? AND ready=0").bind(token,kind).first();
  if (!row || row.requested<=Date.now()-60000) return fail("Expired media request.",409);
  const max = 300000;
  if (Number(req.headers.get("Content-Length"))>max) return fail("File too large.",413);
  const data=await req.arrayBuffer();
  if (data.byteLength>max) return fail("File too large.",413);
  if (data.byteLength) {
    if (req.headers.get("Content-Type")!==mediaType[kind]) return fail("Invalid format.");
    await env.BUCKET.put(mediaKey(kind,token),data,{httpMetadata:{contentType:mediaType[kind]}});
  }
  await env.DB.prepare("UPDATE song_media SET ready=? WHERE token=? AND requested=?")
    .bind(data.byteLength?1:-1,token,row.requested).run();
  return json({ok:true});
}

async function putArtwork(env, token, data, contentType) {
  const rev=Date.now();
  await env.BUCKET.put(mediaKey("album",token),data,{httpMetadata:{contentType}});
  await env.DB.prepare("INSERT OR REPLACE INTO song_media(token,kind,requested,ready) VALUES(?,'album',?,1)")
    .bind(token,rev).run();
  return json({rev});
}

async function editArtwork(req, env, token, action) {
  if (!await snapshotSong(env,"play_id",token)) return fail("Refresh the library first.",404);
  if (action==="reset") {
    await env.DB.prepare("DELETE FROM song_media WHERE token=? AND kind='album'").bind(token).run();
    await env.BUCKET.delete(mediaKey("album",token));
    return json({rev:0});
  }
  if (req.headers.get("Content-Type")!=="image/jpeg" || Number(req.headers.get("Content-Length"))>300000)
    return fail("Use a small JPEG image.");
  const data=new Uint8Array(await req.arrayBuffer());
  if (data.length>300000 || data[0]!==255 || data[1]!==216 || data[2]!==255 ||
      data.at(-2)!==255 || data.at(-1)!==217) return fail("Invalid JPEG.");
  return putArtwork(env,token,data,"image/jpeg");
}

// Explicit album lookup only. No automatic disclosure of the household catalog.
// Fetch a small front image from a matched release group, never track media.
async function albumArt(env, token) {
  const song = await snapshotSong(env,"play_id",token);
  if (!song?.artist || !song.album) return fail("Album and artist needed.",404);
  const clean = s => String(s).replace(/[^\p{L}\p{N} ]/gu," ").slice(0,160);
  const query = 'artist:"'+clean(song.artist)+'" AND releasegroup:"'+clean(song.album)+'"';
  const headers = {"User-Agent":"WaldoSongbook/1.0 (https://github.com/superdarchie/waldo)"};
  const missing = () => fail("No matching front cover was available.",404);
  try {
    const response = await fetch("https://musicbrainz.org/ws/2/release-group/?fmt=json&limit=8&query="+encodeURIComponent(query),
      {headers,redirect:"error",signal:AbortSignal.timeout(7000)});
    if (!response.ok) return fail("MusicBrainz is busy. Try later.",503);
    const groups = (await response.json())["release-groups"];
    const match = groups?.find(g=>normalize(g.title)===normalize(song.album) &&
      g["artist-credit"]?.some(a=>normalize(a.artist?.name)===normalize(song.artist)));
    if (!/^[a-f0-9-]{36}$/.test(match?.id)) return missing();
    let url=new URL("https://coverartarchive.org/release-group/"+match.id+"/front-250");
    for (let i=0;i<5;i++) {
      const art=await fetch(url,{headers,redirect:"manual",signal:AbortSignal.timeout(6500)});
      if (art.status>=300 && art.status<400 && art.headers.has("Location")) {
        url=new URL(art.headers.get("Location"),url);
        const allowed = (url.hostname==="coverartarchive.org" && url.pathname.startsWith("/release/")) ||
          (/(^|\.)archive\.org$/.test(url.hostname) && url.pathname.includes("mbid-"));
        if (!allowed || url.protocol!=="https:" || url.port || url.username || url.password) return missing();
        continue;
      }
      const contentType = art.headers.get("Content-Type")?.split(";")[0];
      if (!art.ok || !["image/jpeg","image/png","image/webp"].includes(contentType)
          || Number(art.headers.get("Content-Length"))>524288) return missing();
      const data=await art.arrayBuffer();
      if (!data.byteLength || data.byteLength>524288) return missing();
      return putArtwork(env,token,data,contentType);
    }
    return missing();
  } catch { return fail("Cover lookup unavailable. Try later.",503); }
}

const normalize = s => String(s||"").normalize("NFKD").toLowerCase().replace(/\p{M}/gu,"")
  .replaceAll("&"," and ").replace(/[^\p{L}\p{N}]+/gu," ").trim();

// The key dedupe() compares a queued request by: same title, artist and output.
const dupkey = row => row.mode==="Media" ? null : normalize(row.title)+"|"+normalize(row.artist)+"|"+row.mode;

async function dedupe(rows, env) {
  const snapshot=await env.BUCKET.get("library");
  const installed=snapshot ? (await snapshot.json()).filter(r=>r.state==="Installed") : [];
  const active=await env.DB.prepare("SELECT payload FROM requests WHERE status NOT IN ('Error','QA Failed','Installed','Exported','Built','Install failed')").all();
  const pending=active.results.map(r=>JSON.parse(r.payload));
  const fresh=[], skipped=[];
  for (const row of rows) {
    const title=normalize(row.title), artist=normalize(row.artist);
    const match=r=>title && normalize(r.title)===title && (!artist || normalize(r.artist)===artist);
    const hits=installed.filter(match);
    const exists=hits.length && (artist || new Set(hits.map(r=>normalize(r.artist))).size===1);
    const queued=pending.some(r=>match(r) && normalize(r.artist)===artist && r.mode===row.mode);
    if (row.mode!=="Media" && (exists || queued)) {
      skipped.push(row.title+(exists?" · already on PS3":" · already requested"));
    } else {
      fresh.push(row);
      pending.push(row);
    }
  }
  return {fresh,skipped};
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
  let skipped=[];
  if (!id && rows.some(r=>r.mode!=="Media")) {
    const unique=await dedupe(rows,env);
    rows=unique.fresh;
    skipped=unique.skipped;
    if (!rows.length) return fail(skipped.slice(0,3).join(" • ")+". Check Library or Requests.",409);
  }
  const attempt = crypto.randomUUID();
  let previous;
  if (id) {
    previous = await env.DB.prepare("SELECT * FROM requests WHERE id=?").bind(id).first();
    if (previous && !owner && previous.requester !== who) return fail("Only the person who asked can update this request.",403);
    if (!previous || !["Error","Needs audio","QA Failed"].includes(previous.status) ||
        form.get("attempt") !== previous.attempt) return fail("Request changed. Refresh the queue.",409);
    if (!audio && previous.status === "Needs audio") return fail("Attach your recording first.");
    if (previous.cancelled && !owner) return fail("The owner ended this request. Ask the owner to retry it.",403);
  }
  await sweep(env);
  if (id && !owner && previous.retries >= memberRetries)
    return fail(`Members can retry a request ${memberRetries} times. Ask the owner to look at this one.`,429);
  const now = Date.now(), limits = fits(owner,who,rows.length);
  const log = env.DB.prepare("DELETE FROM filings WHERE at<?").bind(now-day);
  if (id) {
    const [result] = await env.DB.batch([
      env.DB.prepare(`UPDATE requests SET previous=attempt,attempt=?,updated=?,status='Queued',attachment=?,received=0,
        qa_summary='',shortname='',install_until=0,approved_until=0,retries=retries+?,cancelled=0,upload_started=?
        WHERE id=? AND attempt=? AND status=? AND (? OR (retries<${memberRetries} AND cancelled=0)) AND ${limits.sql}`)
        .bind(attempt,stamp(),audio?2:0,owner?0:1,audio?now:0,id,previous.attempt,previous.status,owner?1:0,...limits.values),
      env.DB.prepare("INSERT INTO filings(requester,at) SELECT ?,? FROM requests WHERE attempt=?").bind(who,now,attempt),log]);
    if (!result.meta.changes) {
      const still = await env.DB.prepare("SELECT retries,cancelled FROM requests WHERE id=? AND attempt=? AND status=?")
        .bind(id,previous.attempt,previous.status).first();
      if (!still) return fail("Request changed. Refresh the queue.",409);
      if (still.cancelled && !owner) return fail("The owner ended this request. Ask the owner to retry it.",403);
      if (still.retries >= memberRetries && !owner)
        return fail(`Members can retry a request ${memberRetries} times. Ask the owner to look at this one.`,429);
      return refusal(env,who,1);
    }
  } else {
    // One statement adds every row of the submission or none of them, while the limits hold and no
    // pending request has the same key (a duplicate sent at the same moment). Duplicates never count.
    for (let pass=0;;pass++) {
      const items = JSON.stringify(rows.map((row,i)=>({a:i?crypto.randomUUID():attempt,p:JSON.stringify(row),k:dupkey(row)})));
      const limits = fits(owner,who,rows.length);
      const [result] = await env.DB.batch([
        env.DB.prepare(`INSERT INTO requests(attempt,payload,updated,attachment,approved_until,requester,upload_started,dupkey)
          SELECT json_extract(value,'$.a'),json_extract(value,'$.p'),?,?,?,?,?,json_extract(value,'$.k') FROM json_each(?)
          WHERE ${limits.sql} AND NOT EXISTS (SELECT 1 FROM requests WHERE status NOT IN ${settled}
            AND dupkey IN (SELECT json_extract(value,'$.k') FROM json_each(?))) ORDER BY key`)
          .bind(stamp(),audio?2:0,approvedUntil,who,audio?now:0,items,...limits.values,items),
        env.DB.prepare(`INSERT INTO filings(requester,at) SELECT ?,? FROM requests
          WHERE attempt IN (SELECT json_extract(value,'$.a') FROM json_each(?))`).bind(who,now,items),log]);
      if (result.meta.changes === rows.length) break;
      const unique = pass ? {fresh:rows} : await dedupe(rows,env);
      if (unique.fresh.length === rows.length) return refusal(env,who,rows.length);
      skipped.push(...unique.skipped);
      if (!unique.fresh.length) return fail(skipped.slice(0,3).join(" • ")+". Check Library or Requests.",409);
      rows = unique.fresh;
    }
  }
  if (audio) {
    const problem = await store(env,attempt,data,type);
    if (problem) return problem;
  }
  return json({added:rows.length,skipped},201);
}

// The filer is kept on the site only to cap members; the factory's pull never includes it.
async function playtest(req, env, key, owner, who) {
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
    const since = Date.now()-day;
    const added = await env.DB.prepare(`INSERT INTO playtests(song,at_s,part,issue,revision,filer,at) SELECT ?,?,?,?,?,?,?
      WHERE ? OR ((SELECT COUNT(*) FROM playtests WHERE filer=? AND at>?)<${playtestsDaily}
        AND (SELECT COUNT(*) FROM playtests WHERE filer=? AND song=? AND at>?)<${playtestsPerSong})`)
      .bind(key,flag.at_s,flag.part,flag.issue,flag.revision,who,Date.now(),owner?1:0,who,since,who,key,since).run();
    if (!added.meta.changes)
      return fail(`Members can save ${playtestsPerSong} moments per song and ${playtestsDaily} a day. Try again tomorrow.`,429);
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
      AND (status!='Installed' OR ?='Installed') AND cancelled=0`).bind(r.status,stamp(),r.qa_summary,r.shortname,r.reference,
        r.status,r.status,r.cloud_id,r.status,r.qa_summary,r.shortname,r.reference,r.status));
    // Consume this attempt's approval once. A late status or failed install cannot re-arm it.
    if (r.status === "Built" && allow_install && !busy && state === "At XMB") {
      const now = Date.now();
      statements.push(env.DB.prepare(`UPDATE requests SET install_until=MIN(approved_until,?),approved_until=0
        WHERE attempt=? AND status='Built' AND approved_until>? AND cancelled=0`).bind(now+120000,r.cloud_id,now));
    }
  }
  for (let n=0; n<statements.length; n+=80) await env.DB.batch(statements.slice(n,n+80));
  await sweep(env);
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

async function people(env, account) {
  const {results:members} = await env.DB.prepare(`SELECT members.invite AS id,members.email,members.joined,invites.label
    FROM members LEFT JOIN invites ON invites.id=members.invite ORDER BY members.joined`).all();
  const {results:invites} = await env.DB.prepare(`SELECT id,label,created,expires FROM invites
    WHERE used_by IS NULL AND revoked=0 AND expires>? ORDER BY created`).bind(Date.now()).all();
  return json({members:members.map(m=>({...m,label:m.label||""})),invites,owner:account});
}

// Removing a member ends their requests the factory has not received yet (and deletes those
// uploads), keeps the rest and their playtests, and forgets who filed any of them.
async function remove(env, id) {
  const member = await env.DB.prepare("SELECT user_id FROM members WHERE invite=?").bind(id).first();
  if (!member) return fail("This person was already removed.",409);
  const user = member.user_id;
  await env.DB.prepare("DELETE FROM members WHERE user_id=?").bind(user).run();
  await end(env,"requester=?",[user],"Removed by the owner.",true);
  await env.DB.batch([
    env.DB.prepare("UPDATE requests SET requester=NULL WHERE requester=?").bind(user),
    env.DB.prepare("UPDATE playtests SET filer=NULL WHERE filer=?").bind(user),
    env.DB.prepare("DELETE FROM filings WHERE requester=?").bind(user),
    env.DB.prepare("UPDATE invites SET used_by='' WHERE used_by=?").bind(user)]);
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
    env.DB.prepare(`UPDATE invites SET used_by=?,used_at=? WHERE token_hash=? AND used_by IS NULL AND revoked=0 AND expires>?
      AND NOT EXISTS (SELECT 1 FROM members WHERE user_id=?)`).bind(identity,now,hash,now,identity),
    env.DB.prepare(`INSERT OR IGNORE INTO members(user_id,email,joined,invite)
      SELECT ?,?,?,id FROM invites WHERE token_hash=? AND used_by=?`)
      .bind(identity,String(email||"").slice(0,254),now,hash,identity)]);
  if (used.meta.changes) return json({joined:true});
  // The same person redeeming two links at once: the other link stays unused.
  const member = await env.DB.prepare("SELECT 1 AS ok FROM members WHERE user_id=?").bind(identity).first();
  return member ? json({joined:true}) : fail(badInvite,403);
}

// The owner is FACTORY_OWNER's e-mail AND one account id: FACTORY_OWNER_ID when set, otherwise
// the id of the first owner-e-mail sign-in, pinned in owner_account. Another account carrying
// the owner's e-mail is an ordinary visitor. Deleting the owner_account row resets the pin.
async function isOwner(env, identity, email) {
  if (!email || !env.FACTORY_OWNER || email.toLowerCase()!==env.FACTORY_OWNER.toLowerCase()) return false;
  if (env.FACTORY_OWNER_ID) return identity===env.FACTORY_OWNER_ID;
  const pinned = () => env.DB.prepare("SELECT user_id FROM owner_account WHERE id=1").first();
  let pin = await pinned();
  if (!pin) {
    await env.DB.prepare("INSERT OR IGNORE INTO owner_account(id,user_id) VALUES(1,?)").bind(identity).run();
    pin = await pinned();
  }
  return pin?.user_id===identity;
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
  if (!identity) return fail("Sign in to Songbook first.",401);
  if (post && req.headers.get("X-Songbook") !== "1") return fail("Invalid origin",403);
  const owner = await isOwner(env,identity,email);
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
    const songs = snapshot?await snapshot.json():[];
    const albums=await env.DB.prepare("SELECT token,requested FROM song_media WHERE kind='album' AND ready=1").all();
    const art=new Map(albums.results.map(r=>[r.token,r.requested]));
    for (const song of songs) if (art.has(song.play_id)) {
      song.albumArt=song.play_id;
      song.albumRev=art.get(song.play_id);
    }
    return json({songs,mode:"hosted",owner,worker:Boolean(live),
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
        mine:requester===identity,...(owner && by_email ? {by:by_label||by_email} : {}),
        ...(owner && !received ? {cancellable:true} : {})})));
  }
  if (post && path==="/api/queue") return enqueue(req,env,null,owner,online,identity);
  const marker = path.match(/^\/api\/playtests\/([a-f0-9]{24})$/);
  if ((get || post) && marker) return playtest(req,env,marker[1],owner,identity);
  const retry = path.match(/^\/api\/queue\/(\d+)\/retry$/);
  if (post && retry) return enqueue(req,env,Number(retry[1]),owner,online,identity);
  if (/^\/api\/(invites|members)(\/|$)/.test(path) && !owner) return fail("Only the owner can invite people.",403);
  // The owner's own account id, for pinning it as FACTORY_OWNER_ID. Owner-only, like the rest of People.
  if (get && path==="/api/members") return people(env,{id:identity,fixed:Boolean(env.FACTORY_OWNER_ID)});
  if (post && path==="/api/invites") return invite(req,env);
  const revoke = path.match(/^\/api\/invites\/([0-9a-f-]{36})\/revoke$/);
  if (post && revoke) {
    const result = await env.DB.prepare("UPDATE invites SET revoked=1 WHERE id=? AND used_by IS NULL AND revoked=0")
      .bind(revoke[1]).run();
    return result.meta.changes ? json({ok:true}) : fail("This invite was already used or revoked.",409);
  }
  const removal = path.match(/^\/api\/members\/([0-9a-f-]{36})\/remove$/);
  if (post && removal) return remove(env,removal[1]);
  const asset = path.match(/^\/api\/media\/(cover|preview|album)\/([a-f0-9]{24})$/);
  if ((get || post) && asset) return media(req,env,asset[1],asset[2],online);
  const edit = path.match(/^\/api\/album\/([a-f0-9]{24})\/(choose|reset)$/);
  if (post && edit) return editArtwork(req,env,edit[1],edit[2]);
  const album = path.match(/^\/api\/album\/([a-f0-9]{24})$/);
  if (post && album) return albumArt(env,album[1]);
  if (!owner) return fail("Only the owner can connect the factory or install.",403);
  if (get && path==="/api/media-pending") return mediaJobs(env);
  const incoming = path.match(/^\/api\/media-ready\/(cover|preview)\/([a-f0-9]{24})$/);
  if (post && incoming) return receiveMedia(req,env,incoming[1],incoming[2]);
  const stop = path.match(/^\/api\/queue\/(\d+)\/cancel$/);
  if (post && stop) return await end(env,"id=?",[Number(stop[1])],"Cancelled by the owner.",true) ? json({ok:true}) :
    fail("The factory already has this request.",409);
  const cancel = path.match(/^\/api\/cancel-install\/([0-9a-f-]{36})$/);
  if (post && cancel) {
    const result = await env.DB.prepare("UPDATE requests SET approved_until=0 WHERE attempt=? AND approved_until>?")
      .bind(cancel[1],Date.now()).run();
    return result.meta.changes ? json({ok:true}) : fail("Approval has expired or installation was already requested.",409);
  }
  if (get && path==="/api/factory") {
    const {results}=await env.DB.prepare(`SELECT * FROM requests WHERE cancelled=0 AND ((received=0 AND attachment!=2) OR install_until>?)
      ORDER BY id LIMIT 50`)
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
  response.headers.set("Content-Security-Policy","default-src 'self'; connect-src 'self' http://127.0.0.1:*; img-src 'self' blob:; media-src 'self' blob:; base-uri 'none'; form-action 'self'");
  return response;
}
