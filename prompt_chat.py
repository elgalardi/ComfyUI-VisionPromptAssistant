"""H3 Prompt Chat: talk with the LLM inside the node, then pick the prompt that goes on.

The node pauses the workflow (like Easy-Use's PromptAwait): while it waits, the chat in the node is live. Every
message is answered by the connected LLM, with the reference pictures in view. Finished prompts come back as cards
with a Use button; Use sends that prompt, and only that prompt, down the workflow, which then continues.

The conversation is kept in the node (saved with the workflow); New chat starts an empty one and keeps the old
one in Previous chats, where it can be opened again. Seconds per Scene sets the length the prompts are written for;
reasoning lets the LLM think first. Direction Controls are not used here: the conversation decides everything. Use on a card while nothing runs queues the
workflow with that prompt and no waiting. With wait_for_chat off the node never waits: it passes the last chosen
prompt on, which suits queuing several runs. ComfyUI's Cancel (or the node's Stop) ends a waiting chat."""
import json
import queue
import re
import threading
import time

from comfy_api.latest import io

MAX_PICTURES = 9
REASONING_TOKENS = 8000
EVENT = "h3chat.state"

DEFAULT_SYSTEM_PROMPT = ("You are a film director helping the user develop ideas for MiniMax H3 videos. Talk the "
                         "ideas through, ask what is missing, suggest improvements, and when the user asks for the "
                         "prompt, write vivid, specific, cinematic prompts in English.")

_JSON_RULE = ("\n\nCHAT FORMAT: this is a conversation. Return JSON {\"reply\": \"...\", \"prompts\": [...]}. "
              "\"reply\" is what you say to the user, in the user's language. \"prompts\" holds the finished video "
              "prompts you write in this turn, each one complete and ready to use on its own, written as your "
              "instructions above say; leave it empty when you are only talking. Never put a prompt inside "
              "\"reply\".")
_PLAIN_RULE = ("\n\nCHAT FORMAT: this is a conversation. Answer the user in the user's language. When you write a "
               "finished video prompt, write it on its own between a line [PROMPT] and a line [/PROMPT], complete "
               "and ready to use on its own, written as your instructions above say. Write several blocks for "
               "several prompts. Never use the markers for anything else.")
_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reply", "prompts"],
           "properties": {"reply": {"type": "string"}, "prompts": {"type": "array", "items": {"type": "string"}}}}
_BLOCK = re.compile(r"\[PROMPT\]\s*(.*?)\s*(?:\[/PROMPT\]|$)", re.S | re.I)

_sessions = {}
_lock = threading.Lock()


def _state(text):
    """The chat saved in the node: messages, the chosen prompt and the one-shot 'go' flag."""
    try:
        data = json.loads(text) if str(text or "").strip() else {}
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    messages = []
    for item in data.get("messages") or []:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            message = {"role": item["role"], "text": str(item.get("text") or "")}
            if item["role"] == "assistant":
                message["prompts"] = [str(p) for p in item.get("prompts") or [] if str(p).strip()]
                if item.get("error"):
                    message["error"] = True
            messages.append(message)
    return {"messages": messages, "chosen": str(data.get("chosen") or ""), "go": bool(data.get("go"))}


def parse_reply(content):
    """(reply, prompts) from what the LLM wrote: the chat JSON, or plain text with [PROMPT] blocks."""
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    text = str(content or "").strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    bare = re.sub(r"^```[\w-]*\s*\n?|\n?\s*```$", "", text).strip()
    if bare[:1] == "{":
        try:
            data = json.loads(bare[:bare.rfind("}") + 1])
            if isinstance(data, dict) and ("reply" in data or "prompts" in data):
                prompts = data.get("prompts") or []
                prompts = [prompts] if isinstance(prompts, str) else prompts
                return str(data.get("reply") or "").strip(), [str(p).strip() for p in prompts if str(p).strip()]
        except ValueError:
            pass
    prompts = [block.strip() for block in _BLOCK.findall(text) if block.strip()]
    reply = _BLOCK.sub("", text).strip() if prompts else text
    return reply, prompts


def transcript(messages):
    lines = []
    for message in messages:
        who = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{who}: {message['text']}".rstrip())
        for number, prompt in enumerate(message.get("prompts") or [], 1):
            lines.append(f"[Prompt {number}]\n{prompt}")
    return "\n\n".join(lines)


def _send(node, status, session, note=""):
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(EVENT, {"node": str(node), "status": status, "note": note,
                                                "messages": session["messages"], "chosen": session["chosen"],
                                                "pictures": session.get("pictures", 0)})
    except Exception:  # noqa: BLE001 - no server (tests) or no browser: the chat still works
        pass


def _plain_mode(llm):
    """Local CLIP models cannot be forced into JSON: they write plain text with [PROMPT] blocks."""
    return type(llm).__name__ == "ClipLLMConnection"


def _picture_content(pictures):
    from . import story_director as sd
    content = []
    for number, image in enumerate(pictures, 1):
        content.append({"type": "text", "text": f"<Picture {number}>:"})
        content.append({"type": "image_url", "image_url": {"url": sd._image_data_url(image[:1], 1024)}})
    return content


def answer(llm, system, messages, pictures_content, max_tokens, temperature=0.7, seconds=10.0, reasoning=False):
    """One LLM turn over the whole conversation. Returns (reply, prompts)."""
    from . import story_director as sd
    plain = _plain_mode(llm)
    length = f"\n\nLENGTH: every video prompt is for one {float(seconds):g}-second scene."
    count = sum(1 for part in pictures_content or [] if part.get("type") == "image_url")
    if count:
        length += (f"\n\nREFERENCE PICTURES: you can see exactly {count} picture(s), labelled "
                   + ", ".join(f"<Picture {n}>" for n in range(1, count + 1))
                   + ". Describe only what is really in them. If the user mentions another picture, say you cannot "
                   "see it: pictures connected while the chat is waiting reach you only after the user presses Stop "
                   "and sends again. Never invent a picture.")
    else:
        length += ("\n\nREFERENCE PICTURES: you cannot see any picture. If the user mentions one, say you cannot see "
                   "it: pictures connected while the chat is waiting reach you only after the user presses Stop and "
                   "sends again. Never invent a picture.")
    chat = [{"role": "system", "content": (str(system or "").strip() or DEFAULT_SYSTEM_PROMPT) + length
             + (_PLAIN_RULE if plain else _JSON_RULE)}]
    first_user = True
    for message in messages:
        if message.get("error"):
            continue
        if message["role"] == "user":
            if first_user and pictures_content:
                chat.append({"role": "user", "content": list(pictures_content) + [
                    {"type": "text", "text": message["text"]}]})
            else:
                chat.append({"role": "user", "content": message["text"]})
            first_user = False
        else:
            prompts = message.get("prompts") or []
            if plain:
                said = message["text"] + "".join(f"\n[PROMPT]\n{p}\n[/PROMPT]" for p in prompts)
            else:  # earlier turns in the same JSON shape, so the model keeps it
                said = json.dumps({"reply": message["text"], "prompts": prompts}, ensure_ascii=False)
            chat.append({"role": "assistant", "content": said})
    tokens = max(int(max_tokens), REASONING_TOKENS) if reasoning else int(max_tokens)  # thinking needs room
    payload = {"messages": chat, "max_tokens": tokens, "temperature": float(temperature),
               "seed": len(messages), "reasoning": {"enabled": bool(reasoning)}}
    if not plain:
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "h3_prompt_chat", "strict": True, "schema": _SCHEMA}}
    result = sd._external_llm_request(llm, payload)
    reply, prompts = parse_reply(sd._completion_content(result, payload, llm, "H3 Prompt Chat"))
    if not reply and not prompts:
        raise RuntimeError("the LLM answered with nothing")
    return reply, prompts


def post_action(node, action, text="", settings=None):
    """Called by the browser (route) while the node waits. Returns an error text, or '' when accepted.
    settings: the node's current system prompt and reasoning switch, applied from this action on."""
    with _lock:
        session = _sessions.get(str(node))
    if session is None:
        return "the chat is not running"
    if action not in ("send", "use", "replace", "stop"):
        return "unknown action"
    if action == "send" and not str(text or "").strip():
        return "empty message"
    if action == "use" and not str(text or "").strip():
        return "empty prompt"
    if action == "replace":
        try:
            json.loads(text)
        except (TypeError, ValueError):
            return "bad chat"
    session["inbox"].put((action, str(text or ""), settings or {}))
    return ""


def session_state(node):
    with _lock:
        session = _sessions.get(str(node))
    if session is None:
        return {"node": str(node), "status": "idle"}
    return {"node": str(node), "status": session["status"], "messages": session["messages"],
            "chosen": session["chosen"], "note": "", "pictures": session.get("pictures", 0)}


def run_chat(node, state, llm, settings, pictures_content, max_tokens, interrupted=None, poll=0.2):
    """Wait for the user's messages and answer them until a prompt is chosen. Returns (prompt, messages, calls)."""
    session = {"inbox": queue.Queue(), "messages": state["messages"], "chosen": state["chosen"], "status": "waiting",
               "pictures": sum(1 for part in pictures_content or [] if part.get("type") == "image_url"),
               "calls": 0}
    node = str(node)
    with _lock:
        _sessions[node] = session

    settings = dict(settings)

    def reply():
        session["status"] = "thinking"
        _send(node, "thinking", session)
        session["calls"] += 1
        try:
            said, prompts = answer(llm, settings.get("system"), session["messages"], pictures_content, max_tokens,
                                   seconds=settings.get("seconds", 10.0), reasoning=settings.get("reasoning", False))
            session["messages"].append({"role": "assistant", "text": said, "prompts": prompts})
        except Exception as error:  # noqa: BLE001 - the chat stays open: the user can write again
            session["messages"].append({"role": "assistant", "error": True, "prompts": [],
                                        "text": f"{type(error).__name__}: {str(error)[:400]}"})
        session["status"] = "waiting"
        _send(node, "waiting", session)

    try:
        _send(node, "waiting", session)
        if session["messages"] and session["messages"][-1]["role"] == "user":
            reply()  # a message written while nothing was running
        while True:
            if interrupted is not None:
                interrupted()
            try:
                action, text, changes = session["inbox"].get(timeout=poll)
            except queue.Empty:
                continue
            settings.update({key: changes[key] for key in ("system", "reasoning") if changes.get(key) is not None})
            if action == "send":
                session["messages"].append({"role": "user", "text": text.strip()})
                reply()
            elif action == "replace":  # New chat, or another saved chat opened
                loaded = _state(text)
                session["messages"][:] = loaded["messages"]
                session["chosen"] = loaded["chosen"]
                _send(node, "waiting", session)
            elif action == "stop":
                raise InterruptedError("chat stopped")
            elif action == "use":
                session["chosen"] = text.strip()
                session["status"] = "done"
                _send(node, "done", session)
                return session["chosen"], session["messages"], session["calls"]
    except BaseException:
        session["status"] = "stopped"
        _send(node, "stopped", session)
        raise
    finally:
        with _lock:
            if _sessions.get(node) is session:
                del _sessions[node]


def _interrupt_check():
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()


class H3PromptChat(io.ComfyNode):
    """Chat with the LLM to shape the idea, then send one of its prompts down the workflow."""

    NODE_ID = "H3PromptChat"
    DISPLAY_NAME = "H3 Prompt Chat"
    DESCRIPTION = ("Pauses the workflow and opens a chat with the LLM inside the node. Shape the idea, ask for prompts, "
                   "and press Use on the one you want: only that prompt goes on and the workflow continues. Up to 9 "
                   "reference pictures. Keeps previous chats.")

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.NODE_ID,
            display_name=cls.DISPLAY_NAME,
            category="text/minimax_h3",
            search_aliases=["prompt chat", "chat director", "h3 chat", "talk to llm"],
            description=cls.DESCRIPTION,
            inputs=[
                io.Custom("LLMMODEL").Input("llm"),
                io.Autogrow.Input("reference_images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("reference_image", tooltip="Reference picture the LLM sees. Connecting one "
                                                                    "adds the next slot (up to 9); they become "
                                                                    "<Picture 1>, <Picture 2>..."),
                    prefix="reference_image_", min=0, max=MAX_PICTURES)),
                io.Float.Input("seconds_per_scene", display_name="Seconds per Scene", default=10.0, min=1.0,
                               max=60.0, step=0.5, force_input=True, optional=True,
                               tooltip="Length of the scene the prompts are written for (10 when nothing is "
                                       "connected)."),
                io.String.Input("system_prompt", multiline=True, dynamic_prompts=False, default=DEFAULT_SYSTEM_PROMPT,
                                tooltip="Your instructions for the LLM. Edits apply from the next message."),
                io.Boolean.Input("wait_for_chat", default=True,
                                 tooltip="On: the workflow waits here for the chat. Off: the last chosen prompt goes "
                                         "on without waiting (for queuing several runs)."),
                io.Int.Input("max_tokens", default=2000, min=256, max=16000, advanced=True),
                io.String.Input("chat_state", multiline=True, dynamic_prompts=False, default="", advanced=True,
                                tooltip="The saved conversation (managed by the chat)."),
                # New inputs go last: saved workflows keep their values in order.
                io.Boolean.Input("reasoning", default=False,
                                 tooltip="Let the LLM think before answering: slower and more tokens, often a better "
                                         "final prompt. Applies from the next message."),
            ],
            # The same outputs as H3 Open Director, in the same order, so it drops into the same workflows.
            outputs=[io.String.Output("edit_prompt"), io.String.Output("validation"), io.String.Output("usage_stats"),
                     io.Int.Output("continuous_scene_count"), io.String.Output("debug_request"),
                     io.String.Output("raw_response", tooltip="The whole conversation as text.")],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, wait_for_chat=True, chat_state="", **_):
        state = _state(chat_state)
        if wait_for_chat and not state["go"]:
            return time.time()  # a waiting chat always opens again
        return chat_state

    @classmethod
    def execute(cls, llm=None, reference_images=None, seconds_per_scene=10.0, system_prompt=DEFAULT_SYSTEM_PROMPT,
                wait_for_chat=True, reasoning=False, max_tokens=2000, chat_state="", unique_id=None, **_ignored):
        state = _state(chat_state)
        if unique_id is None:
            unique_id = getattr(getattr(cls, "hidden", None), "unique_id", None)
        if state["go"] and state["chosen"]:
            return cls._out(state["chosen"], "Use pressed on a saved prompt, no waiting", 0, state["messages"])
        if not wait_for_chat:
            if not state["chosen"]:
                raise RuntimeError("H3 Prompt Chat: no prompt has been chosen yet. Turn on wait_for_chat, talk with "
                                   "the LLM and press Use on a prompt.")
            return cls._out(state["chosen"], "wait_for_chat off: last chosen prompt passed on", 0, state["messages"])
        if llm is None:
            raise RuntimeError("H3 Prompt Chat: connect an LLM model.")
        from .open_director import _connected_pictures
        pictures = _connected_pictures(reference_images, _ignored)
        try:
            settings = {"system": system_prompt, "reasoning": bool(reasoning),
                        "seconds": max(1.0, float(seconds_per_scene or 10.0))}
            prompt, messages, calls = run_chat(unique_id if unique_id is not None else "0", state, llm, settings,
                                               _picture_content(pictures), max_tokens, interrupted=_interrupt_check)
        except InterruptedError:  # Stop in the chat: a normal cancel, not an error
            import comfy.model_management as mm
            raise mm.InterruptProcessingException()
        return cls._out(prompt, "chosen in the chat", calls, messages, len(pictures))

    @staticmethod
    def _out(prompt, how, calls, messages, pictures=None):
        validation = f"H3 Prompt Chat · {how} · {len(messages)} message(s)" + (
            f" · {pictures} picture(s)" if pictures is not None else "")
        return io.NodeOutput(prompt, validation, f"{calls} call(s) this run", 1, "", transcript(messages))


class H3PromptChatSimple(H3PromptChat):
    """The stable chat: one conversation, New chat erases it, no previous chats kept."""
    NODE_ID = "H3PromptChatSimple"
    DISPLAY_NAME = "H3 Prompt Chat (Simple)"
    DESCRIPTION = ("Pauses the workflow and opens a chat with the LLM inside the node. Shape the idea, ask for prompts, "
                   "and press Use on the one you want: only that prompt goes on and the workflow continues. Up to 9 "
                   "reference pictures. One conversation: New chat erases it, nothing else is kept.")


def _register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
        routes = PromptServer.instance.routes
    except Exception:  # noqa: BLE001 - imported outside ComfyUI (tests)
        return

    @routes.post("/h3chat/action")
    async def _action(request):
        try:
            data = await request.json()
        except Exception:  # noqa: BLE001
            return web.json_response({"ok": False, "error": "bad request"}, status=400)
        settings = {}
        if data.get("system") is not None:
            settings["system"] = str(data["system"])
        if data.get("reasoning") is not None:
            settings["reasoning"] = bool(data["reasoning"])
        error = post_action(data.get("node"), data.get("action"), data.get("text", ""), settings)
        return web.json_response({"ok": not error, "error": error})

    @routes.get("/h3chat/state")
    async def _get_state(request):
        return web.json_response(session_state(request.query.get("node", "")))


_register_routes()
