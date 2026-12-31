"use strict";
const $ = id => document.getElementById(id);
const parts = ["guitar", "bass", "drums", "keys", "vocals"];
const filters = ["genre", "part", "focus", "vocals", "state"];
const form = $("form"), fields = form.elements;
const hosted = Boolean(window.songbook);
const key = !hosted && (location.hash.slice(1) || sessionStorage.getItem("waldo"));
if (key) {
  sessionStorage.setItem("waldo", key);
  history.replaceState(null, "", location.pathname);
}
let songs = [], queue = [], retry = null, showingQueue = false, locked = false;
let factory = {};
const covers = new Map();
const escapeHTML = s => String(s ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const icon = name => `<svg aria-hidden="true"><use href="#${name}"/></svg>`;
const join = (...items) => items.filter(Boolean).map(escapeHTML).join(" · ");
const duration = s => s ? `${Math.floor(s/60)}:${String(s%60).padStart(2,"0")}` : "";
const label = s => s[0].toUpperCase() + s.slice(1);
const count = (n, word) => n + " " + word + (n === 1 ? "" : "s");

async function api(path, body, blob = false) {
  const r = await fetch("/api/" + path, {headers:hosted ? {"X-Songbook":"1"} : {Authorization:"Bearer " + key}, body, method:body ? "POST" : "GET"});
  if (!r.ok) {
    const problem = await r.json().catch(() => ({}));
    const error = Error(problem.error || "Waldo could not finish this request. Refresh to check the queue.");
    error.invite = problem.invite === true;
    throw error;
  }
  return blob ? r.blob() : r.json();
}

async function refresh() {
  if ($("reload").disabled || locked) return;
  $("reload").disabled = true;
  try {
    const [library, requests] = await Promise.all([api("library"), api("queue")]);
    songs = library.songs;
    factory = library;
    queue = requests;
    $("source").textContent = (library.mode === "google" ? "Google Sheets" : "Local queue") +
      (library.worker ? " · Auto-processing on" : " · Worker paused");
    if (hosted) {
      window.songbook.status(library);
      window.people?.status(library);
    }
    $("waiting").textContent = queue.filter(r => !["Installed","Built","Exported"].includes(r.status)).length || "";
    const genre = $("genre").value;
    $("genre").length = 1;
    for (const name of [...new Set(songs.map(s => s.genre).filter(Boolean))].sort()) {
      $("genre").add(new Option(name, name));
    }
    $("genre").value = genre;
    $("alert").hidden = true;
    renderSongs();
    renderQueue();
  } catch (e) {
    if (hosted && e.invite && window.people) {
      // Not a member: show only the invitation screen.
      locked = true;
      window.people.locked();
      return;
    }
    $("alert").hidden = false;
    $("alert").textContent = e.message;
  } finally {
    $("reload").disabled = false;
  }
}

function go(requests) {
  showingQueue = requests;
  $("library").setAttribute("aria-pressed", !requests);
  $("requests").setAttribute("aria-pressed", requests);
  $("browse").hidden = requests;
  $("jobs").hidden = !requests;
}
function toggle(id) {
  const active = $(id).getAttribute("aria-pressed") !== "true";
  $(id).setAttribute("aria-pressed", active);
  return active;
}
function clearFilters() {
  for (const id of filters.concat("search")) $(id).value = "";
  $("harmony").setAttribute("aria-pressed", false);
  renderSongs();
}
const mediaToken = value => typeof value==="string" && /^[a-f0-9]{24}$/.test(value);

async function readAsset(path, signal) {
  // First request queues a missing asset. Later polls only read the result.
  for (let i=0;i<28;i++) {
    const response=await fetch("/api/media/"+path,{
      method:hosted && !i && !path.startsWith("album/") ? "POST":"GET",
      headers:hosted ? {"X-Songbook":"1"} : {Authorization:"Bearer "+key}, signal});
    if (response.status===202) {
      await new Promise(resolve=>setTimeout(resolve,1100));
      continue;
    }
    if (!response.ok) throw Error((await response.json()).error || "Media unavailable.");
    return URL.createObjectURL(await response.blob());
  }
  throw Error("The factory hasn’t responded yet. Try again with the pairing tab open.");
}
function art(song) {
  const hue = [...(song.title || "")].reduce((n,c) => n + c.codePointAt(0), 0) % 5;
  const path = mediaToken(song.albumArt) ? "album/"+song.albumArt+"?v="+Number(song.albumRev) :
    mediaToken(song.cover) ? "cover/"+song.cover : null;
  return `<div class="art t${hue}">${path ? `<img data-cover="${path}" alt="">` : ""}</div>`;
}
const lazyArt = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const img = entry.target, path = img.dataset.cover;
    lazyArt.unobserve(img);
    if (!covers.has(path)) covers.set(path,readAsset(path));
    const task=covers.get(path);
    task.then(src => {
      if (img.isConnected) img.src = src;
    }).catch(() => {
      img.remove();
      if (covers.get(path)===task) covers.delete(path);
    });
    if (covers.size>160) {
      const oldest=covers.keys().next().value;
      covers.get(oldest).then(url=>URL.revokeObjectURL(url)).catch(()=>{});
      covers.delete(oldest);
    }
  }
});
function player(s) {
  const player=$("listen"), status=$("mediaStatus");
  if (mediaToken(s.preview)) {
    const button=document.createElement("button");
    button.textContent="▶  Play preview";
    button.className="primary";
    player.append(button);
    button.onclick=async ()=>{
      const stop=new AbortController();
      const audio=document.createElement("audio");
      audio.controls=true;
      audio.setAttribute("aria-label","Song preview");
      button.disabled=true;
      button.textContent="Loading preview…";
      let url;
      $("details").addEventListener("close",()=>{
        stop.abort();
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
        if (url) URL.revokeObjectURL(url);
      },{once:true});
      try {
        url=await readAsset("preview/"+s.preview, stop.signal);
        if (stop.signal.aborted) { URL.revokeObjectURL(url); return; }
        audio.src=url;
        player.replaceChildren(audio);
        await audio.play().catch(()=>{}); // iOS may require a tap on the native controls.
      } catch (err) {
        if (!stop.signal.aborted) {
          button.disabled=false;
          button.textContent="Retry preview";
          status.textContent=err.message;
        }
      }
    };
  } else {
    player.textContent="Preview needs a recording in the Waldo project.";
  }
}
function artworkControls(s) {
  if (!hosted || !mediaToken(s.play_id)) return;
  const panel=$("artwork"), status=$("artStatus"), lookup=$("lookup"), file=$("choose"), reset=$("revert");
  const show=()=>{
    panel.hidden=false;
    lookup.hidden=Boolean(s.albumArt || !s.artist || !s.album);
    reset.hidden=!s.albumArt;
  };
  show();
  async function save(action,body) {
    lookup.disabled=reset.disabled=file.disabled=true;
    status.textContent=action ? "Saving…" : "Checking MusicBrainz…";
    try {
      const {rev}=await api("album/"+s.play_id+action,body);
      s.albumArt=rev?s.play_id:null;
      s.albumRev=rev;
      if (panel.isConnected) {
        const old=panel.closest("#info").querySelector(".art");
        old.outerHTML=art(s);
        const img=$("info").querySelector(".art img");
        if (img) lazyArt.observe(img);
        status.textContent=action ? "Songbook artwork updated." : "Front cover from Cover Art Archive";
        show();
      }
      await refresh();
    } catch (e) { status.textContent=e.message; }
    finally { lookup.disabled=reset.disabled=file.disabled=false; }
  }
  lookup.onclick=()=>save("",new FormData());
  reset.onclick=()=>save("/reset",new FormData());
  file.onchange=async ()=>{
    const source=file.files[0];
    if (!source) return;
    file.value="";
    const url=URL.createObjectURL(source);
    try {
      if (!["image/png","image/jpeg","image/webp"].includes(source.type) || source.size>12000000) throw Error();
      const im=new Image();
      im.src=url;
      await im.decode();
      // Send only a small square JPEG, dropping the original and any EXIF location.
      const canvas=document.createElement("canvas"), side=Math.min(im.width,im.height);
      canvas.width=canvas.height=320;
      canvas.getContext("2d").drawImage(im,(im.width-side)/2,(im.height-side)/2,side,side,0,0,320,320);
      const blob=await new Promise(resolve=>canvas.toBlob(resolve,"image/jpeg",0.86));
      if (!blob) throw Error();
      await save("/choose",blob);
    } catch { status.textContent="Choose a JPEG, PNG or WebP up to 12 MB."; }
    finally { URL.revokeObjectURL(url); }
  };
}
function fastest(song, chosen) {
  const candidates=chosen ? [chosen] : parts;
  return candidates.filter(p=>song.pace?.[p]?.X).sort((a,b)=>song.pace[b].X.run_nps-song.pace[a].X.run_nps)[0];
}
function speedLine(song, part) {
  const p=fastest(song,part);
  return p ? `<span class="speed">${label(p)} · ${Number(song.pace[p].X.run_nps).toFixed(1)}/s over 5s</span>` : "";
}
function comparePace(s) {
  const panel=$("pace"), available=parts.filter(p=>s.pace?.[p]?.X || s.pace?.[p]?.H);
  if (!available.length) {
    panel.innerHTML="<p>Note speed and rests need a local chart. PS3 ranks alone don’t show note timing.</p>";
    return;
  }
  panel.innerHTML=`<div class="bar"><h3>Note speed</h3><select aria-label="Compare instrument">${available.map(p=>
    `<option value="${p}">${label(p)}</option>`).join("")}</select></div><div class="comparison"></div>`;
  const select=panel.querySelector("select");
  select.value=fastest(s,$("part").value)||fastest(s)||available[0];
  select.onchange=()=>{
    const p=select.value, vocal=p==="vocals", {X,H}=s.pace[p];
    const fmt=(n,suffix="")=>Number.isFinite(n)?n+suffix:"—";
    const expert=X?.run_nps, hard=H?.run_nps;
    const advice=vocal ? "Solo uses the same notes on Expert and Hard." :
      !X || !H ? "Only one difficulty has chart data." :
      expert>hard ? `Hard’s fastest run is ${Math.round(100*(expert-hard)/expert)}% slower.` :
      expert===hard ? "The fastest runs have the same speed." : "Hard has a faster peak in this chart.";
    const line=(title,fn)=>`<tr><th scope="row">${title}</th>${(vocal?[X]:[X,H]).map(m=>
      `<td>${m ? fn(m) : "—"}</td>`).join("")}</tr>`;
    panel.querySelector(".comparison").innerHTML=`
      <table><thead><tr><th scope="col">Notes per second</th>${vocal?"<th>Solo</th>":"<th>Expert</th><th>Hard</th>"}</tr></thead>
      <tbody>${line("Fastest 5s",m=>`<strong>${Number(m.run_nps).toFixed(1)}/s</strong><small>at ${clock(Math.floor(m.at_s))}</small>`)}
      ${line("Quickest 1s",m=>fmt(m.burst,"/s"))}
      ${line("Song average",m=>fmt(m.nps,"/s"))}
      ${line("Avg. rest",m=>fmt(m.idle_ms," ms"))}</tbody></table>
      <p class="advice">${advice}</p>
      <details><summary>How to read this</summary><p>Each chord counts as one hit. The fastest five seconds show sustained speed. The quickest second catches short bursts. Average rest runs from release to the next hit, including breaks. Overlaps count as zero. Speed alone can’t tell you how tricky a pattern feels.</p></details>`;
  };
  select.onchange();
}
function meters(song) {
  return parts.map((part,i) => {
    const tier = song.difficulty[part];
    const bars = Array.from({length:7}, (_,k) => `<i class="${tier != null && k <= tier ? "on" : ""}"></i>`);
    return `<span class="meter t${i}" title="${label(part)} · ${tier ?? 'unranked'}">
      <span class="segments">${bars.join("")}</span>${label(part)[0]}</span>`;
  }).join("");
}
function empty(title, description, button, action) {
  return `<div class="empty"><div class="record"></div><h3>${title}</h3><p>${description}</p>
    <button type="button" data-action="${action}">${button}</button></div>`;
}
function renderSongs() {
  const query = $("search").value.trim().toLowerCase(), part = $("part").value;
  const focus = $("focus").value, order = $("sort").value;
  const harmony = $("harmony").getAttribute("aria-pressed") === "true";
  const selected = songs.filter(s =>
    [s.title,s.artist,s.album,s.genre].join(" ").toLowerCase().includes(query) &&
    (!harmony || s.harmony) && (!$("genre").value || s.genre === $("genre").value) &&
    (!$("vocals").value || String(s.vocal_parts) === $("vocals").value) &&
    (!$("state").value || s.state === $("state").value) &&
    (!part || s.difficulty[part] != null || s.stats?.[part]) &&
    (!focus || (part ? s[focus].includes(part) : s[focus].length))
  );
  const tier = s => part ? s.difficulty[part] ?? -1 : Math.max(-1, ...Object.values(s.difficulty).filter(v => v != null));
  const speed = s => s.pace?.[fastest(s,part)]?.X?.run_nps ?? -1;
  selected.sort((a,b) => {
    if (order === "pace") return speed(b) - speed(a);
    if (order === "difficulty") return tier(b) - tier(a);
    if (["seconds","vocal_parts"].includes(order)) return b[order] - a[order];
    return (a[order] || "").localeCompare(b[order] || "", undefined, {sensitivity:"base",numeric:true});
  });
  $("summary").textContent = selected.length === songs.length ?
    `${count(songs.length,"song")} · ${count(new Set(songs.map(s=>s.artist).filter(Boolean)).size,"artist")} · ${songs.filter(s=>s.harmony).length} with harmony` :
    `${selected.length} of ${count(songs.length, "song")} match`;
  lazyArt.disconnect();
  if (hosted && !songs.length) {
    $("summary").textContent = "Waiting for the first library sync";
    // Setup steps are for the owner; members only learn whether the factory is reachable.
    const help = !factory.owner ? (factory.worker ?
      "The library appears after the home factory's first sync. You can already request songs." :
      "The home factory is offline. Requests are saved until it reconnects.") :
      !factory.worker ?
      "Run Start Songbook.cmd on the home computer. Sign in as the site owner, allow local network access and leave the pairing tab open." :
      factory.console !== "At XMB" ?
        "Turn on the PS3, check webMAN and return to the home screen. Waldo will check again automatically." :
        "Keep the paired tab open. Waldo reads installed song metadata from webMAN. If the scan does not start, update the home factory and restart Songbook.";
    const title = factory.worker ? "Syncing your PS3 library" : factory.owner ? "Connect your home factory" : "Factory offline";
    $("songs").innerHTML = empty(title,help,"Request a song","new");
    return;
  }
  if (!selected.length) {
    $("songs").innerHTML = songs.length ?
      empty("No matches", "Try a different title or clear your filters.", "Clear filters", "reset") :
      empty("Your first track starts here", "Add a title to the queue or upload a recording to start a new chart.", "Request a song", "new");
    return;
  }
  $("songs").innerHTML = '<div class="head row"><span>Song / Artist</span><span>Genre</span><span>Difficulty</span><span>Vocals</span></div>' +
    selected.map(s => `<button class="row" data-index="${songs.indexOf(s)}">
      <div class="track">${art(s)}<div><strong>${escapeHTML(s.title)}</strong>
        <span class="meta">${join(s.artist, duration(s.seconds))}</span>
        ${part || order==="pace" ? speedLine(s,part) : ""}
        <span class="meta phone">${join(s.genre, s.state === "Built" ? s.state : "")}</span>
      </div></div>
      <div class="meta wide truncate">${join(s.genre || "—", s.state === "Built" ? s.state : "")}</div>
      <div class="meters wide">${meters(s)}</div>
      ${s.harmony ? `<span class="harm">${icon("voices")}${s.vocal_parts} voices</span>` :
        `<span class="meta">${s.vocal_parts ? "Solo" : "—"}</span>`}
      <span class="next">${icon("next")}</span>
    </button>`).join("");
  $("songs").querySelectorAll("[data-cover]").forEach(img => lazyArt.observe(img));
}
const vocalParts = {vocals:"Solo", harm1:"Harmony 1", harm2:"Harmony 2", harm3:"Harmony 3"};
const issues = {pitch:"Wrong pitch", early:"Notes early", late:"Notes late", missing:"Missing line",
  talky:"Speech or singing", handoff:"Singer handoff", harmony:"Harmony clash", breath:"No breath", great:"Felt right"};
const clock = t => duration(t) || "0:00";

function addPlaytest(s) {
  if (!s.vocal_parts && !s.quality && !s.stats?.vocals) return;
  const panel = document.createElement("section");
  panel.className = "playtest";
  $("vocalReview").append(panel);
  panel.innerHTML = "<h3>Vocal playtest</h3>";
  if (!/^[0-9a-f]{24}$/.test(s.play_id)) {
    panel.insertAdjacentHTML("beforeend","<p>Reconnect the updated factory to enable shared playtests.</p>");
    return;
  }
  const q = s.quality;
  const options = items => Object.entries(items).map(([k,v])=>`<option value="${k}">${v}</option>`).join("");
  const recall = q?.octave_folded_voiced_recall;
  const parts = Object.fromEntries(Object.entries(vocalParts).slice(0, s.vocal_parts>1 ? s.vocal_parts+1 : 1));
  const moments = q?.review_times?.filter(t=>Number.isInteger(t) && t>=0 && t<=(s.seconds||86400)) || [];
  panel.insertAdjacentHTML("beforeend", `
    ${q ? `<div class="quality">
      <div><strong>${recall==null?"—":Math.round(recall*100)+"%"}</strong>Pitch match</div>
      <div><strong>${Number(q.voiced_without_note_s).toFixed(1)}s</strong>Missing</div>
      <div><strong>${Number(q.talky_s).toFixed(1)}s</strong>Talkies</div></div>
      <p>Local chart estimate. Pitch match credits octaves across all sung time. Missing means singing with no note.</p>`
      : "<p>No current audio check. You can still mark a moment to revisit.</p>"}
    <form>
      ${moments.length ? `<div class="moments">Check near ${moments.map(t=>`<button type="button" data-at="${t}">${clock(t)}</button>`).join("")}</div>` : ""}
      <div class="pair">
        <label>Part<select name="part">${options(parts)}</select></label>
        <label>Song time<input name="at" placeholder="1:23" required autocomplete="off" maxlength="7" aria-label="Song time in minutes and seconds"></label>
      </div>
      <label>What happened?<select name="issue">${options(issues)}</select></label>
      <button class="primary" type="submit">Save moment</button>
    </form>
    <p role="status"></p><ul aria-label="Recent playtests"></ul>`);
  const form = panel.querySelector("form"), fields = form.elements;
  const button = form.querySelector("[type=submit]"), status = panel.querySelector("[role=status]");
  const history = panel.querySelector("ul"), path = "playtests/"+s.play_id;
  let submitted = false;
  function show(rows) {
    history.replaceChildren();
    for (const row of rows) {
      const li=document.createElement("li");
      const old = row.revision && row.revision!==s.revision ? " · Other chart" : "";
      li.textContent = [clock(row.at_s),vocalParts[row.part],issues[row.issue]].join(" · ")+old;
      history.append(li);
    }
  }
  for (const chip of panel.querySelectorAll("[data-at]")) chip.onclick=()=>{
    fields.at.value=clock(Number(chip.dataset.at));
    fields.issue.focus();
  };
  form.onsubmit=async e=>{
    e.preventDefault();
    const match=fields.at.value.trim().match(/^(\d{1,4}):([0-5]\d)$/);
    const time=match ? 60*Number(match[1])+Number(match[2]) : -1;
    if (time<0 || time>Math.min(s.seconds||86400,86400)) {
      status.textContent="Use minutes and seconds within this song, like 1:23.";
      fields.at.focus();
      return;
    }
    const data = {at_s:time,song:s.play_id,revision:s.revision||"",part:fields.part.value,issue:fields.issue.value};
    submitted=true;
    button.disabled=true;
    try {
      show(await api(path,JSON.stringify(data)));
      status.textContent="Saved at "+clock(time)+".";
      fields.at.value="";
    } catch (e) { status.textContent=e.message; }
    finally { button.disabled=false; }
  };
  api(path).then(rows=>{if (!submitted) show(rows);})
    .catch(e=>{if (!submitted) status.textContent=e.message;});
}

function detail(s) {
  const rows = parts.map((p,i) => {
    const stat = s.stats?.[p];
    return `<tr><td class="t${i}">${p}</td><td>${s.difficulty[p] ?? "—"}</td>
      <td>${stat?.notes ?? "—"}</td><td>${stat?.unique ?? "—"}</td><td>${stat?.nps ?? "—"}</td></tr>`;
  });
  $("info").innerHTML = `${art(s)}<h2>${escapeHTML(s.title)}</h2><div class="meta">${join(s.artist,s.album,s.year)}</div>
    <p>${join(s.state,s.genre,duration(s.seconds),count(s.vocal_parts,"voice"), s.sections && count(s.sections,"section"))}</p>
    ${s.busiest.length ? `<p>Busiest · ${s.busiest.map(label).join(", ")}</p>` : ""}
    ${s.solo_parts.length ? `<p>Solos · ${s.solo_parts.map(label).join(", ")}</p>` : ""}
    <div id="listen"></div>
    <p id="mediaStatus" role="status"></p>
    <details id="artwork" hidden><summary>Album artwork</summary>
      <p>Changes the shared Songbook image only. Lookup sends the artist and album to MusicBrainz.</p>
      <button id="lookup" hidden>Find album art</button>
      <label>Choose a cover<input id="choose" type="file" accept="image/jpeg,image/png,image/webp"></label>
      <button id="revert" hidden>Restore default artwork</button><p id="artStatus" role="status"></p>
    </details>
    <section id="pace"></section>
    <table><thead><tr><th>Part</th><th>Tier</th><th>Notes</th><th>Distinct</th><th>Notes/s</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    <p>Tiers run from 0 to 6. ${s.stats ? "Expert counts use one note per chord. Distinct counts lane combinations or sung pitches. Busiest means most notes." : "Note counts need a local chart."}</p>
    <div id="vocalReview"></div>
    <p>${join(s.author,s.lyrics_source && "Lyrics · " + s.lyrics_source)}</p>`;
  player(s);
  artworkControls(s);
  comparePace(s);
  addPlaytest(s);
  $("details").showModal();
  $("details").scrollTop = 0;
  const img = $("info").querySelector("img");
  if (img) lazyArt.observe(img);
}

function renderQueue() {
  $("queue").innerHTML = queue.slice().reverse().map((r,i) => {
    const needs = r.status === "Needs audio", failed = ["Error","QA Failed"].includes(r.status);
    const complete = ["Built","Exported","Installed"].includes(r.status);
    return `<article class="job"><div class="bar"><div class="name">${escapeHTML(r.title)}</div>
      <span class="badge ${needs || failed ? "warn" : complete ? "good" : ""}">${escapeHTML(r.status || "Queued")}</span></div>
      <p>${join(r.artist,r.mode,r.updated,r.by && "Asked by " + r.by)}</p><p>${escapeHTML(r.qa_summary)}</p>
      ${hosted ? window.songbook.actions(r) : ""}
      ${(needs || failed) && (!hosted || factory.owner || r.mine) ? `<button data-retry="${queue.length-1-i}">${needs ? "Attach file" : "Retry request"}</button>` : ""}</article>`;
  }).join("") || empty("The queue is empty", "Add a song here or paste a list of requests.", "New request", "new");
}

function formState() {
  const batch = $("batch").checked, media = fields.mode.value === "Media";
  $("many").hidden = $("settings").hidden = Boolean(retry);
  $("lines").hidden = !batch;
  $("single").hidden = batch;
  fields.title.readOnly = fields.artist.readOnly = Boolean(retry);
  fields.title.required = !batch;
  fields.artist.required = false;
  fields.lines.required = batch;
  $("extras").hidden = media;
  $("files").hidden = batch || (retry && retry.status !== "Needs audio");
  $("approve").hidden = !factory.canApprove || batch || media || Boolean(retry);
  if ($("approve").hidden) fields.install.checked = false;
  $("approval-note").hidden = !fields.install.checked;
  fields.audio.required = retry?.status === "Needs audio";
  $("sidecars").hidden = media || !fields.audio.files.length;
  $("hint").textContent = batch ? "Up to 50 songs. New songs need recordings in your music folders or connected Drive." :
    retry && !fields.audio.required ? "Resume from the first unfinished factory stage." :
    fields.audio.required || fields.audio.files.length ?
      (hosted ? "Up to 24 MB. Uploads stay private until the factory receives them." : "Upload files you own, up to 300 MB total.") :
    "Waldo searches your music folders and connected Drive for the recording. Attach a file to choose a specific version.";
}
function openEntry(row = null) {
  form.reset();
  retry = row;
  $("problem").hidden = true;
  $("entry-title").textContent = row ? "Update request" : "New request";
  $("submit").textContent = row ? "Requeue" : "Add to queue";
  if (row) {
    fields.title.value = row.title;
    fields.artist.value = row.artist;
    fields.mode.value = row.mode;
  }
  formState();
  $("entry").showModal();
}
form.addEventListener("change", formState);
form.addEventListener("submit", async event => {
  event.preventDefault();
  const submit = $("submit"), text = submit.textContent;
  submit.disabled = true;
  $("problem").hidden = true;
  submit.textContent = "Sending…";
  try {
    const batch = $("batch").checked;
    const rows = batch ? fields.lines.value.split(/\r?\n/).filter(line => line.trim()).map(line => {
      const match = line.match(/^(.+?)(?:\s+[-–—]\s+|\t)(.+)$/);
      if (!match) throw Error("Use Artist - Title on each line.");
      return {artist:match[1],title:match[2]};
    }) : [{title:fields.title.value,artist:fields.artist.value}];
    for (const row of rows) {
      row.mode = fields.mode.value;
      if (row.mode !== "Media") {
        for (const k of ["genre","target_vocals","vocal_gender"]) row[k] = fields[k].value;
      }
    }
    const data = new FormData();
    data.set("items", JSON.stringify(rows));
    if (!$("approve").hidden && fields.install.checked) {
      if (!confirm("Ask the factory to install “"+rows[0].title+"” on the home PS3 once it passes validation? The owner approves each install on the factory computer.")) return;
      data.set("install","yes");
    }
    if (!batch && fields.audio.files.length) {
      data.set("audio", fields.audio.files[0]);
      for (const name of ["lyrics","cover"]) {
        if (!$("sidecars").hidden && fields[name].files[0]) data.set(name, fields[name].files[0]);
      }
    }
    if (retry && hosted) data.set("attempt",retry.attempt);
    const result=await api(retry ? "queue/" + retry.row_id + "/retry" : "queue", data);
    $("skipped").hidden=!result.skipped?.length;
    $("skipped").textContent=result.skipped?.length ? "Added "+result.added+". Skipped "+result.skipped.join(" • ")+"." : "";
    $("entry").close();
    go(true);
    await refresh();
  } catch (e) {
    $("problem").textContent = e.message;
    $("problem").hidden = false;
  } finally {
    submit.disabled = false;
    submit.textContent = text;
  }
});
$("new").onclick = () => openEntry();
$("reload").onclick = refresh;
$("library").onclick = () => go(false);
$("requests").onclick = () => go(true);
$("harmony").onclick = () => { toggle("harmony"); renderSongs(); };
$("filters").onclick = () => { $("options").hidden = !toggle("filters"); };
$("clear").onclick = clearFilters;
$("search").oninput = renderSongs;
for (const p of parts) $("part").add(new Option(label(p), p));
for (const id of filters.concat("sort")) $(id).onchange = renderSongs;
document.addEventListener("click", e => {
  const btn = e.target.closest("button");
  if (!btn) return;
  if (btn.classList.contains("dismiss")) btn.closest("dialog").close();
  if (btn.dataset.action === "new") openEntry();
  if (btn.dataset.action === "reset") clearFilters();
  if (btn.dataset.index != null) detail(songs[btn.dataset.index]);
  if (btn.dataset.install && hosted) window.songbook.install(btn.dataset.install, refresh);
  if (btn.dataset.cancelInstall && hosted) window.songbook.cancel(btn.dataset.cancelInstall, refresh);
  if (btn.dataset.cancelRequest && hosted) window.songbook.cancelRequest(btn.dataset.cancelRequest, refresh);
  if (btn.dataset.retry != null) openEntry(queue[btn.dataset.retry]);
});
refresh();
setInterval(() => {
  if ((hosted || showingQueue) && !document.hidden && !$("entry").open) refresh();
}, 20000);
