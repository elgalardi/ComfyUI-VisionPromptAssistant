import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

// H3 Prompt Chat: the chat that lives inside the node. While the workflow waits at the node, messages go to the
// server and the LLM answers; prompt cards have a Use button that sends that prompt down the workflow. While
// nothing runs, Send and Use queue the workflow. The conversation is kept in the hidden chat_state widget.
// H3PromptChat keeps previous chats; H3PromptChatSimple has one conversation that New chat erases.
const NODES = {H3PromptChat: {keepChats: true}, H3PromptChatSimple: {keepChats: false}};
const EVENT = "h3chat.state";
const nodes = new Set();

const STYLE = `
.h3chat{display:flex;flex-direction:column;gap:6px;height:100%;box-sizing:border-box;font:12px/1.45 sans-serif;
  color:var(--input-text,#ddd)}
.h3chat-status{font-size:11px;opacity:.75;padding:0 2px}
.h3chat-status.live{color:#7fd38f;opacity:1}
.h3chat-status.busy{color:#e6c25a;opacity:1}
.h3chat-log{flex:1;min-height:80px;overflow-y:auto;display:flex;flex-direction:column;gap:6px;padding:6px;
  border-radius:6px;background:var(--comfy-input-bg,#222);border:1px solid var(--border-color,#444)}
.h3chat-msg{max-width:92%;padding:6px 8px;border-radius:8px;white-space:pre-wrap;word-break:break-word}
.h3chat-msg.user{align-self:flex-end;background:#2f4f7a}
.h3chat-msg.assistant{align-self:flex-start;background:var(--comfy-menu-bg,#333)}
.h3chat-msg.error{background:#6b2a2a}
.h3chat-card{margin-top:6px;border:1px solid #5a7;border-radius:6px;overflow:hidden}
.h3chat-card.chosen{border-color:#7fd38f;box-shadow:0 0 0 1px #7fd38f}
.h3chat-card-text{padding:6px 8px;white-space:pre-wrap;outline:none;max-height:220px;overflow-y:auto;
  background:rgba(0,0,0,.18)}
.h3chat-card-bar{display:flex;justify-content:space-between;align-items:center;gap:6px;padding:4px 6px;
  background:rgba(90,170,119,.18);font-size:11px}
.h3chat-row{display:flex;gap:6px}
.h3chat-input{flex:1;resize:none;height:54px;box-sizing:border-box;padding:6px;border-radius:6px;font:inherit;
  color:inherit;background:var(--comfy-input-bg,#222);border:1px solid var(--border-color,#444)}
.h3chat button{cursor:pointer;border:none;border-radius:6px;padding:5px 10px;font:inherit;color:#fff;background:#3b6ea8}
.h3chat button.use{background:#2e8b57}
.h3chat button.quiet{background:var(--comfy-menu-bg,#444)}
.h3chat button:disabled{opacity:.45;cursor:default}
.h3chat-saved{flex:1;min-width:0;padding:4px;border-radius:6px;font:inherit;color:inherit;
  background:var(--comfy-input-bg,#222);border:1px solid var(--border-color,#444)}
.h3chat-empty{opacity:.55;text-align:center;margin:auto;padding:10px}
`;

function addStyle() {
    if (document.getElementById("h3chat-style")) return;
    const style = document.createElement("style");
    style.id = "h3chat-style";
    style.textContent = STYLE;
    document.head.appendChild(style);
}

function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
}

function readState(node) {
    try {
        const data = JSON.parse(node.h3chat.stateWidget?.value || "{}");
        return {messages: Array.isArray(data.messages) ? data.messages : [], chosen: data.chosen || "", go: !!data.go,
                archive: Array.isArray(data.archive) ? data.archive : []};
    } catch {
        return {messages: [], chosen: "", go: false, archive: []};
    }
}

function writeState(node, state) {
    const w = node.h3chat.stateWidget;
    if (!w) return;
    w.value = JSON.stringify({messages: state.messages || [], chosen: state.chosen || "", go: !!state.go,
                              archive: state.archive || []});
    w.callback?.(w.value);
    node.graph?.setDirtyCanvas?.(true, false);
}

function widget(node, name) {
    return node.widgets?.find(w => w.name === name);
}

function hideWidget(w) {
    if (!w) return;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    if (w.element) w.element.style.display = "none";
    if (w.inputEl) w.inputEl.style.display = "none";
    w.options = {...(w.options || {}), hidden: true};
}

async function post(node, action, text = "") {
    const system = widget(node, "system_prompt")?.value;
    const reasoning = widget(node, "reasoning")?.value;
    try {
        const r = await api.fetchApi("/h3chat/action", {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({node: node.h3chat.execId, action, text, system, reasoning}),
        });
        const data = await r.json();
        if (!data.ok) setStatus(node, "idle", data.error || "the chat is not running");
        return !!data.ok;
    } catch (error) {
        setStatus(node, "idle", String(error));
        return false;
    }
}

async function queueRun() {
    try {
        await app.queuePrompt(0, 1);
    } catch (error) {
        console.error("[H3 Prompt Chat] could not queue the workflow", error);
    }
}

function setStatus(node, status, note = "") {
    const ui = node.h3chat;
    ui.status = status;
    const text = {
        waiting: "● Live: the workflow is waiting for you. Write, or press Use on a prompt.",
        thinking: "● The LLM is writing…",
        done: "✓ Prompt sent. The workflow continues.",
        stopped: "Chat stopped.",
        idle: "Not running. Send or Use will start the workflow.",
        queued: "▶ Workflow queued.",
    }[status] || status;
    const live = status === "waiting" || status === "thinking";
    const pictures = live && ui.pictures != null
        ? ` · 📷 ${ui.pictures} picture(s) in this run (to change them: Stop, then send again)` : "";
    ui.statusEl.textContent = (note ? `${text} (${note})` : text) + pictures;
    ui.statusEl.className = "h3chat-status" + (status === "waiting" ? " live" : status === "thinking" ? " busy" : "");
    const busy = status === "thinking";
    ui.send.disabled = busy;
    ui.fresh.disabled = busy;
    ui.saved.disabled = busy || ui.saved.options.length < 2;
    if (ui.purge.dataset.armed !== "1") ui.purge.disabled = ui.saved.options.length < 2;
    ui.stop.style.display = status === "waiting" || status === "thinking" ? "" : "none";
    for (const b of ui.log.querySelectorAll("button.use")) b.disabled = busy;
}

function render(node) {
    const ui = node.h3chat;
    const state = readState(node);
    ui.saved.replaceChildren(el("option", "", state.archive.length ? `Previous chats (${state.archive.length})` : "No previous chats"));
    ui.saved.options[0].value = "";
    state.archive.forEach((chat, index) => {
        const option = el("option", "", `${chat.title || "(empty)"} · ${(chat.messages || []).length} msg`);
        option.value = String(index);
        ui.saved.appendChild(option);
    });
    ui.saved.value = "";
    ui.saved.disabled = !state.archive.length;
    const atBottom = ui.log.scrollHeight - ui.log.scrollTop - ui.log.clientHeight < 40;
    ui.log.replaceChildren();
    if (!state.messages.length) {
        ui.log.appendChild(el("div", "h3chat-empty", "Write your idea below. Ask for the prompt when it is ready."));
    }
    state.messages.forEach(message => {
        const bubble = el("div", `h3chat-msg ${message.role}${message.error ? " error" : ""}`);
        if (message.text) bubble.appendChild(el("div", "", message.error ? `⚠ ${message.text}` : message.text));
        (message.prompts || []).forEach((prompt, index) => {
            const card = el("div", "h3chat-card" + (prompt === state.chosen ? " chosen" : ""));
            const body = el("div", "h3chat-card-text", prompt);
            body.contentEditable = "true";
            body.title = "You can edit the prompt before using it.";
            const bar = el("div", "h3chat-card-bar");
            bar.appendChild(el("span", "", `Prompt ${index + 1}` + (prompt === state.chosen ? " · chosen" : "")));
            const use = el("button", "use", "Use ▶");
            use.title = "Send this prompt down the workflow.";
            use.onclick = () => usePrompt(node, body.innerText.trim());
            bar.appendChild(use);
            card.append(body, bar);
            bubble.appendChild(card);
        });
        ui.log.appendChild(bubble);
    });
    if (atBottom || ui.forceBottom) ui.log.scrollTop = ui.log.scrollHeight;
    ui.forceBottom = false;
    setStatus(node, ui.status, ui.note);
}

async function sendMessage(node) {
    const ui = node.h3chat;
    const text = ui.input.value.trim();
    if (!text || ui.status === "thinking") return;
    ui.forceBottom = true;
    if (ui.status === "waiting") {
        if (await post(node, "send", text)) ui.input.value = "";
        return;
    }
    const state = readState(node);
    state.messages.push({role: "user", text});
    state.go = false;
    writeState(node, state);
    ui.input.value = "";
    ui.status = "queued";
    ui.note = "";
    render(node);
    await queueRun();
}

async function usePrompt(node, text) {
    if (!text) return;
    const ui = node.h3chat;
    if (ui.status === "waiting") {
        await post(node, "use", text);
        return;
    }
    const state = readState(node);
    state.chosen = text;
    state.go = true;
    writeState(node, state);
    ui.status = "queued";
    ui.note = "with the chosen prompt";
    render(node);
    await queueRun();
    state.go = false;  // the queued run already carries the flag
    writeState(node, state);
}

const MAX_SAVED = 20;

function title(messages) {
    const first = messages.find(m => m.role === "user")?.text || "(empty)";
    const short = first.replace(/\s+/g, " ").trim();
    return short.length > 48 ? short.slice(0, 47) + "…" : short;
}

// Puts `next` in place of the current chat; the current one (if it has messages) is saved at the top of the list.
async function swapChat(node, next, archive) {
    const state = readState(node);
    if (state.messages.length && node.h3chat.keepChats) {
        archive.unshift({title: title(state.messages), messages: state.messages, chosen: state.chosen});
    }
    const waiting = node.h3chat.status === "waiting";
    writeState(node, {messages: next.messages, chosen: next.chosen || "", go: false, archive: archive.slice(0, MAX_SAVED)});
    render(node);
    if (waiting) await post(node, "replace", JSON.stringify({messages: next.messages, chosen: next.chosen || ""}));
}

function newChat(node) {
    const ui = node.h3chat;
    if (ui.status === "thinking") return;
    if (!readState(node).messages.length) return;
    if (!ui.keepChats && ui.fresh.dataset.armed !== "1") {  // Simple: New chat erases, so it asks once
        ui.fresh.dataset.armed = "1";
        ui.fresh.textContent = "Erase chat?";
        setTimeout(() => { ui.fresh.dataset.armed = ""; ui.fresh.textContent = "New chat"; }, 3000);
        return;
    }
    ui.fresh.dataset.armed = "";
    ui.fresh.textContent = "New chat";
    swapChat(node, {messages: [], chosen: ""}, ui.keepChats ? readState(node).archive : []);
}

function openSaved(node, index) {
    if (node.h3chat.status === "thinking") return;
    const archive = readState(node).archive;
    const [saved] = archive.splice(index, 1);
    if (saved) swapChat(node, {messages: saved.messages || [], chosen: saved.chosen || ""}, archive);
}

function build(node, keepChats) {
    addStyle();
    const root = el("div", "h3chat");
    const statusEl = el("div", "h3chat-status");
    const top = el("div", "h3chat-row");
    const saved = el("select", "h3chat-saved");
    saved.title = "Open a previous chat (the current one is kept in this list).";
    const fresh = el("button", "quiet", "New chat");
    fresh.title = "Start an empty chat. The current one is kept in Previous chats.";
    const purge = el("button", "quiet", "🗑");
    purge.title = "Delete all previous chats (the current chat stays).";
    purge.onclick = () => {
        const count = readState(node).archive.length;
        if (!count) return;
        if (purge.dataset.armed !== "1") {
            purge.dataset.armed = "1";
            purge.textContent = `Delete ${count}?`;
            setTimeout(() => { purge.dataset.armed = ""; purge.textContent = "🗑"; }, 3000);
            return;
        }
        purge.dataset.armed = "";
        purge.textContent = "🗑";
        const state = readState(node);
        state.archive = [];
        writeState(node, state);
        render(node);
    };
    if (keepChats) {
        top.append(saved, fresh, purge);
    } else {
        fresh.title = "Erase this chat and start an empty one (asks once).";
        fresh.style.flex = "1";
        top.append(fresh);
    }
    const log = el("div", "h3chat-log");
    const input = el("textarea", "h3chat-input");
    input.placeholder = "Message… (Enter sends, Shift+Enter for a new line)";
    const send = el("button", "", "Send");
    const stop = el("button", "quiet", "Stop");
    stop.title = "Stop the waiting workflow.";
    const buttons = el("div", "h3chat-row");
    buttons.style.flexDirection = "column";
    buttons.append(send, stop);
    const row = el("div", "h3chat-row");
    row.append(input, buttons);
    root.append(top, statusEl, log, row);
    for (const type of ["keydown", "keyup", "keypress"]) {
        root.addEventListener(type, e => e.stopPropagation());
    }
    log.addEventListener("wheel", e => e.stopPropagation(), {passive: true});
    input.addEventListener("keydown", e => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage(node);
        }
    });
    send.onclick = () => sendMessage(node);
    fresh.onclick = () => newChat(node);
    saved.onchange = () => { if (saved.value !== "") openSaved(node, Number(saved.value)); };
    stop.onclick = () => post(node, "stop");
    node.h3chat = {root, statusEl, log, input, send, stop, saved, fresh, purge, keepChats, status: "idle", note: "", execId: String(node.id)};
    node.h3chat.stateWidget = widget(node, "chat_state");
    hideWidget(node.h3chat.stateWidget);
    node.addDOMWidget("chat", "h3chat", root, {serialize: false, getMinHeight: () => 320});
    render(node);
}

function matches(node, id) {
    const parts = String(id).split(":");
    return String(node.id) === String(id) || String(node.id) === parts[parts.length - 1];
}

function onState(detail) {
    for (const node of nodes) {
        if (!node.h3chat || !matches(node, detail.node)) continue;
        node.h3chat.execId = String(detail.node);
        node.h3chat.status = detail.status === "done" ? "done" : detail.status;
        node.h3chat.note = detail.note || "";
        node.h3chat.pictures = detail.pictures ?? null;
        const state = readState(node);
        writeState(node, {messages: detail.messages || [], chosen: detail.chosen || "", go: state.go,
                          archive: state.archive});
        render(node);
    }
}

async function refresh(node) {
    try {
        const r = await api.fetchApi(`/h3chat/state?node=${encodeURIComponent(String(node.id))}`);
        const data = await r.json();
        if (data.status && data.status !== "idle") onState(data);
    } catch {
        // the server answers when the node is waiting; nothing to do otherwise
    }
}

app.registerExtension({
    name: "VisionPromptAssistant.H3PromptChat",
    setup() {
        api.addEventListener(EVENT, e => onState(e.detail || {}));
        api.addEventListener("execution_interrupted", () => {
            for (const node of nodes) {
                if (node.h3chat && ["waiting", "thinking"].includes(node.h3chat.status)) setStatus(node, "stopped");
            }
        });
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const kind = NODES[nodeData?.name];
        if (!kind) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            nodes.add(this);
            build(this, kind.keepChats);
            if (this.size[0] < 460 || this.size[1] < 620) this.setSize([Math.max(460, this.size[0]), Math.max(620, this.size[1])]);
            setTimeout(() => refresh(this), 0);
            return r;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = configured?.apply(this, arguments);
            if (this.h3chat) {
                hideWidget(this.h3chat.stateWidget);
                this.h3chat.execId = String(this.id);
                render(this);
                setTimeout(() => refresh(this), 0);
            }
            return r;
        };
        const removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            nodes.delete(this);
            return removed?.apply(this, arguments);
        };
    },
});
