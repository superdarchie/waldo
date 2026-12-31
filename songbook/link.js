// Run only in a signed-in desktop tab paired to the local factory. The private
// loopback credential stays in this tab and never travels to the hosted API.
window.songbook = (() => {
  const marker = location.hash.match(/^#factory=(\d{1,5})\.([\w-]{32})$/);
  if (marker) {
    sessionStorage.setItem("pairedFactory",marker[1]+"."+marker[2]);
    history.replaceState(null,"",location.pathname);
  }
  const pairing = sessionStorage.getItem("pairedFactory");
  let linked = false, owner = false, canInstall = false, lastLibrary = 0;
  const headers = {"X-Songbook":"1"};
  async function bridge(path, body, binary=false) {
    const [port,token] = pairing.split(".");
    const r = await fetch("http://127.0.0.1:"+Number(port)+"/api/link"+path, {
      method:body?"POST":"GET",body,headers:{Authorization:"Bearer "+token},redirect:"error"});
    if (binary) return r;
    if (!r.ok) throw Error((await r.json()).error || "Local request failed.");
    return r.json();
  }
  // Keep media generation separate from queue imports, status and install requests.
  async function relayMedia() {
    try {
      const pending=await fetch("/api/media-pending");
      if (!pending.ok) return;
      const jobs=await pending.json();
      const send=async ({kind,token})=>{
        if (!["cover","preview"].includes(kind) || !/^[0-9a-f]{24}$/.test(token)) return;
        const path="/"+kind+"/"+token;
        const r=await bridge("/media"+path,null,true);
        if (r.status!==404 && !r.ok) return;
        const body=r.ok ? await r.blob() : new Blob();
        if (body.size>300000) return;
        await fetch("/api/media-ready"+path,{method:"POST",headers,body});
      };
      for (let i=0;i<jobs.length;i+=3) await Promise.allSettled(jobs.slice(i,i+3).map(send));
    } catch { /* A temporary disconnect is already reported by exchange(). */ }
    finally { setTimeout(relayMedia,4000); }
  }
  async function exchange() {
    const el = document.getElementById("paired");
    el.hidden = false;
    try {
      const pending = await fetch("/api/factory");
      if (!pending.ok) throw Error("Sign in as the Songbook owner.");
      let problem = "";
      for (const job of await pending.json()) {
        try {
          if (job.install) {
            await bridge("/install/"+job.attempt, new FormData());
            continue;
          }
          const form = new FormData();
          if (job.upload) {
            const r = await fetch("/api/upload/"+job.attempt);
            if (!r.ok) throw Error("Cannot retrieve this upload.");
            for (const [k,v] of await r.formData()) if (["audio","lyrics","cover"].includes(k)) form.set(k,v);
          }
          form.set("items",JSON.stringify([job.item]));
          form.set("cloud_id",job.attempt);
          if (job.previous) form.set("previous",job.previous);
          await bridge("/import",form);
        } catch (e) { problem = e.message; }
      }
      const full = Date.now()-lastLibrary > 120000;
      const snapshot = await bridge(full?"?library=1":"");
      const report = await fetch("/api/report",{method:"POST",headers:{...headers,"Content-Type":"application/json"},
        body:JSON.stringify(snapshot)});
      if (!report.ok) throw Error("Cannot send status updates.");
      const flags=(await report.json()).playtests;
      if (flags?.length) await bridge("/playtests",JSON.stringify(flags));
      if (full) lastLibrary = Date.now();
      el.textContent = problem || "This tab connects the factory. Leave it open while processing songs.";
    } catch (e) {
      el.textContent = "Factory sync paused. Open the current pairing link on the home computer and allow local network access. " + e.message;
    } finally { setTimeout(exchange,15000); }
  }
  return {
    status(info) {
      owner = info.owner;
      canInstall = info.canInstall;
      const el = document.getElementById("connection");
      el.hidden = false;
      el.replaceChildren();
      const strong=document.createElement("strong"), text=document.createElement("small");
      strong.textContent = info.worker ? "Factory online" : "Factory offline";
      text.textContent = info.worker ? "PS3 · "+info.console+(info.console==="At XMB" && info.inventory ? " · "+info.inventory : "") :
        "You can still add songs. Processing starts when the home computer connects.";
      el.append(strong,text);
      document.getElementById("source").textContent = info.worker?"Shared queue · Factory connected":"Shared queue · Saved until the factory reconnects";
      if (pairing && info.owner && !linked) { linked=true; exchange(); relayMedia(); }
    },
    actions(row) {
      if (!/^[0-9a-f-]{36}$/.test(row.attempt)) return "";
      // Only the owner, and only before the factory has picked the request up.
      const stop = owner && row.cancellable && Number.isInteger(row.row_id) ?
        '<button data-cancel-request="'+row.row_id+'">Cancel song request</button>' : "";
      if (row.approvedUntil) {
        const time = new Date(row.approvedUntil).toLocaleTimeString([], {hour:"numeric",minute:"2-digit"});
        return stop + "<p>Install request valid until "+time+"</p>" +
          (owner ? '<button data-cancel-install="'+row.attempt+'">Cancel request</button>' : "");
      }
      if (!canInstall || !["Built","Install failed"].includes(row.status)) return stop;
      return stop + '<button data-install="'+row.attempt+'">Install on PS3</button>';
    },
    async cancel(id,refresh) {
      const r = await fetch("/api/cancel-install/"+id,{method:"POST",headers});
      if (!r.ok) alert((await r.json()).error);
      await refresh();
    },
    async cancelRequest(id,refresh) {
      if (!confirm("Cancel this request? Any attached recording is deleted here and the request stays ended. "+
        "If the factory computer already took the job, it may still be built there.")) return;
      const r = await fetch("/api/queue/"+Number(id)+"/cancel",{method:"POST",headers});
      if (!r.ok) alert((await r.json()).error);
      await refresh();
    },
    async install(id,refresh) {
      if (!confirm("Ask the factory to install this validated package on the home PS3? The owner approves it on the factory computer.")) return;
      const r = await fetch("/api/install/"+id,{method:"POST",headers});
      if (!r.ok) alert((await r.json()).error);
      await refresh();
    }
  };
})();
