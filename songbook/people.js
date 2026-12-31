// Hosted only: in-app invitations. A #join= token is read once, removed from the address bar
// and sent only in the body of POST /api/join. Member e-mails reach the owner's tab only.
window.people = (() => {
  const $ = id => document.getElementById(id);
  const headers = {"X-Songbook":"1"};
  let shut = false, admitted = false;
  // Read a #join= link at load and whenever the fragment changes in an open tab.
  function readLink() {
    if (!location.hash.startsWith("#join=")) return;
    const found = location.hash.match(/^#join=([\w-]{43})$/);
    history.replaceState(null, "", location.pathname);
    if (!found || admitted) return;
    sessionStorage.setItem("joinToken", found[1]);
    if (shut) {
      $("join-status").textContent = "";
      show();
    }
  }
  readLink();
  addEventListener("hashchange", readLink);
  function show() {
    const token = sessionStorage.getItem("joinToken");
    $("gate-title").textContent = token ? "You've been invited" : "Invitation needed";
    $("gate-text").textContent = token ?
      "Tap Join to add the account you are signed in with to Waldo Songbook. You can then browse the library, request songs and save playtests." :
      "Songbook is private. Ask the owner for an invitation link, then open it on this device while signed in.";
    $("join").hidden = !token;
    $("paste-form").hidden = Boolean(token);
  }
  const day = ms => new Date(ms).toLocaleDateString([], {month:"short", day:"numeric"});
  async function send(path, body) {
    const r = await fetch("/api/" + path, {method:body ? "POST" : "GET", body,
      headers:body ? {...headers, "Content-Type":"application/json"} : headers});
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw Error(data.error || "Songbook could not finish this request.");
    return data;
  }
  function entry(text, detail, button, data) {
    const li = document.createElement("li"), info = document.createElement("div");
    const strong = document.createElement("strong"), small = document.createElement("span");
    strong.textContent = text;
    small.textContent = detail;
    info.append(strong, small);
    const action = document.createElement("button");
    action.type = "button";
    action.textContent = button;
    Object.assign(action.dataset, data);
    li.append(info, action);
    return li;
  }
  function placeholder(list, text) {
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = text;
    list.append(li);
  }
  async function load() {
    const {members, invites, owner} = await send("members");
    $("owner-id").value = owner.id;
    $("owner-note").textContent = owner.fixed ?
      "This account id is set as FACTORY_OWNER_ID in the hosting settings, so only this account is the owner." :
      "Songbook pinned this account id as the owner. Set it as FACTORY_OWNER_ID in the hosting settings to make that permanent. Do this before opening sign-in to people outside the hosting platform's list.";
    const ml = $("member-list"), il = $("invite-list");
    ml.replaceChildren();
    il.replaceChildren();
    for (const m of members)
      ml.append(entry(m.label || m.email, (m.label ? m.email + " · " : "") + "Joined " + day(m.joined), "Remove",
        {remove:m.id, name:m.label || m.email}));
    for (const i of invites)
      il.append(entry(i.label || "Unnamed invite", "Expires " + day(i.expires), "Revoke", {revoke:i.id}));
    if (!members.length) placeholder(ml, "No members yet.");
    if (!invites.length) placeholder(il, "No pending invites.");
  }
  async function act(task) {
    const status = $("people-status");
    status.textContent = "";
    try { await task(); await load(); } catch (e) { status.textContent = e.message; }
  }
  $("people-open").onclick = () => {
    $("invite-result").hidden = true;
    $("people-status").textContent = "";
    $("people").showModal();
    act(async () => {});
  };
  $("invite-form").onsubmit = e => {
    e.preventDefault();
    const field = $("invite-form").elements.label, button = $("invite-form").querySelector("[type=submit]");
    button.disabled = true;
    act(async () => {
      const label = field.value.trim();
      const made = await send("invites", JSON.stringify(label ? {label} : {}));
      field.value = "";
      $("invite-link").value = made.link;
      $("invite-note").textContent = "Send this link" + (label ? " to " + label : "") + ". It works once and expires " +
        day(made.expires) + ". It is shown only now.";
      $("invite-share").hidden = !navigator.share;
      $("invite-result").hidden = false;
    }).finally(() => { button.disabled = false; });
  };
  const copy = (field, done) => async () => {
    try {
      await navigator.clipboard.writeText($(field).value);
      $("people-status").textContent = done;
    } catch {
      $(field).select();
      $("people-status").textContent = "Select the text and copy it.";
    }
  };
  $("invite-copy").onclick = copy("invite-link", "Link copied.");
  $("owner-copy").onclick = copy("owner-id", "Account id copied.");
  $("invite-share").onclick = () =>
    navigator.share({title:"Waldo Songbook", text:"Join Waldo Songbook", url:$("invite-link").value}).catch(() => {});
  $("people").addEventListener("click", e => {
    const btn = e.target.closest("button");
    if (btn?.dataset.revoke) act(() => send("invites/" + btn.dataset.revoke + "/revoke", "{}"));
    if (btn?.dataset.remove && confirm("Remove " + btn.dataset.name + "? They lose access right away. Their past requests stay."))
      act(() => send("members/" + btn.dataset.remove + "/remove", "{}"));
  });
  async function redeem(token, button) {
    const status = $("join-status");
    button.disabled = true;
    try {
      await send("join", JSON.stringify({token}));
      status.textContent = "You're in. Opening Songbook…";
      location.reload();
    } catch (e) {
      status.textContent = e.message;
    } finally {
      sessionStorage.removeItem("joinToken");
      button.disabled = false;
      show();
    }
  }
  $("join").onclick = () => redeem(sessionStorage.getItem("joinToken"), $("join"));
  // For a link that sign-in dropped: accept the whole link or just the code after #join=.
  $("paste-form").onsubmit = e => {
    e.preventDefault();
    const field = $("paste-form").elements.link, text = field.value.trim();
    const found = text.match(/^(?:\S*#join=)?([\w-]{43})$/);
    field.value = "";
    if (!found) {
      $("join-status").textContent = "Paste the whole invitation link the owner sent you.";
      return;
    }
    redeem(found[1], $("paste-form").querySelector("button"));
  };
  return {
    status(info) {
      // A member or the owner opening a link leaves it unused for the person it was meant for.
      admitted = true;
      sessionStorage.removeItem("joinToken");
      $("people-open").hidden = !info.owner;
    },
    locked() {
      shut = true;
      document.body.classList.add("locked");
      $("gate").hidden = false;
      show();
    }
  };
})();
