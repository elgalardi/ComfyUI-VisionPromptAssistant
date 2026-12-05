"""Offline checks for H3 Prompt Chat with a fake LLM. Needs ComfyUI on the path (comfy_api); skipped otherwise."""
import importlib
import json
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    _argv, sys.argv = sys.argv[:], ["test", "--cpu"]
    try:
        import comfy.options
        comfy.options.enable_args_parsing()
        import comfy.cli_args  # noqa: F401
    finally:
        sys.argv = _argv
    import comfy_api.latest  # noqa: F401
    sys.path.insert(0, str(ROOT.parent))
    chat = importlib.import_module(ROOT.name + ".prompt_chat")
except Exception as error:  # noqa: BLE001
    chat = None
    REASON = f"ComfyUI not importable: {error}"


class FakeLLM:
    def __init__(self, replies):
        self.replies, self.payloads = list(replies), []

    def h3_chat_completion(self, payload):
        self.payloads.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"choices": [{"message": {"content": reply}}], "usage": {}}


class ClipLLMConnection(FakeLLM):  # same class name as the local CLIP connection: plain-text mode
    pass


@unittest.skipIf(chat is None, "ComfyUI not importable")
class PromptChatTests(unittest.TestCase):
    def drive(self, node, actions, state=None, llm=None, settings=None):
        result = {}

        def worker():
            try:
                result["out"] = chat.run_chat(node, chat._state(json.dumps(state or {})), llm,
                                              settings or {"system": "SYS", "seconds": 10.0}, [], 500,
                                              poll=0.02)
            except BaseException as error:  # noqa: BLE001
                result["error"] = error
        thread = threading.Thread(target=worker)
        thread.start()
        for action in actions:
            for _ in range(200):
                status = chat.session_state(node)["status"]
                if status == "waiting":
                    break
                time.sleep(0.01)
            self.assertEqual(chat.post_action(node, *action), "")
        thread.join(5)
        self.assertFalse(thread.is_alive())
        return result

    def test_conversation_then_use(self):
        llm = FakeLLM([json.dumps({"reply": "What mood?", "prompts": []}),
                       json.dumps({"reply": "Here it is.", "prompts": ["A rainy neon street at night."]})])
        result = self.drive("7", [("send", "a city at night"), ("send", "moody, write it"),
                                  ("use", "A rainy neon street at night, edited.")], llm=llm)
        prompt, messages, calls = result["out"]
        self.assertEqual(calls, 2)
        self.assertEqual(prompt, "A rainy neon street at night, edited.")
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(messages[3]["prompts"], ["A rainy neon street at night."])
        second = llm.payloads[1]["messages"]
        self.assertIn("CHAT FORMAT", second[0]["content"])
        self.assertEqual(json.loads(second[2]["content"])["reply"], "What mood?")
        self.assertIn("response_format", llm.payloads[0])
        self.assertEqual(chat.session_state("7")["status"], "idle")

    def test_pending_message_answered_first_and_errors_keep_chat_open(self):
        llm = FakeLLM([RuntimeError("provider down"), json.dumps({"reply": "ok", "prompts": ["P"]})])
        state = {"messages": [{"role": "user", "text": "hi"}]}
        result = self.drive("8", [("send", "again"), ("use", "P")], state=state, llm=llm)
        _, messages, _calls = result["out"]
        self.assertTrue(messages[1]["error"])
        sent = [m["role"] for m in llm.payloads[1]["messages"]]
        self.assertEqual(sent, ["system", "user", "user"])  # the error message is not sent back to the LLM

    def test_plain_mode_for_local_clip(self):
        llm = ClipLLMConnection(["Sure.\n[PROMPT]\nShot one.\n[/PROMPT]\n[PROMPT]\nShot two.\n[/PROMPT]"])
        result = self.drive("9", [("send", "two prompts"), ("use", "Shot two.")], llm=llm)
        _, messages, _calls = result["out"]
        self.assertEqual(messages[1]["prompts"], ["Shot one.", "Shot two."])
        self.assertEqual(messages[1]["text"], "Sure.")
        self.assertNotIn("response_format", llm.payloads[0])
        self.assertIn("[PROMPT]", llm.payloads[0]["messages"][0]["content"])

    def test_stop_and_clear(self):
        llm = FakeLLM([])
        result = self.drive("10", [("replace", '{"messages": []}'), ("stop",)],
                            state={"messages": [{"role": "assistant", "text": "x"}]}, llm=llm)
        self.assertIsInstance(result["error"], InterruptedError)

    def test_new_chat_length_and_reasoning(self):
        llm = FakeLLM([json.dumps({"reply": "a", "prompts": []}), json.dumps({"reply": "b", "prompts": ["P"]})])
        saved = json.dumps({"messages": [{"role": "user", "text": "old idea"},
                                         {"role": "assistant", "text": "old", "prompts": ["OLD"]}], "chosen": "OLD"})
        result = self.drive("11", [("send", "first"), ("replace", saved),
                                   ("send", "second", {"reasoning": True, "system": "NEW SYS"}), ("use", "P")],
                            llm=llm, settings={"system": "SYS", "seconds": 6.0, "reasoning": False})
        _, messages, _ = result["out"]
        self.assertEqual([m["text"] for m in messages], ["old idea", "old", "second", "b"])
        first, second = llm.payloads
        self.assertIn("one 6-second scene", first["messages"][0]["content"])
        self.assertIn("you cannot see any picture", first["messages"][0]["content"])
        self.assertFalse(first["reasoning"]["enabled"])
        self.assertEqual(first["max_tokens"], 500)
        self.assertTrue(second["reasoning"]["enabled"])
        self.assertEqual(second["max_tokens"], chat.REASONING_TOKENS)
        self.assertTrue(second["messages"][0]["content"].startswith("NEW SYS"))
        self.assertEqual([m["role"] for m in second["messages"]], ["system", "user", "assistant", "user"])
        self.assertTrue(chat.post_action("x", "replace", "not json"))

    def test_pictures_are_counted_for_the_llm(self):
        llm = FakeLLM([json.dumps({"reply": "ok", "prompts": []})])
        pictures = [{"type": "text", "text": "<Picture 1>:"}, {"type": "image_url", "image_url": {"url": "x"}},
                    {"type": "text", "text": "<Picture 2>:"}, {"type": "image_url", "image_url": {"url": "y"}}]
        result = {}

        def worker():
            result["out"] = chat.run_chat("12", chat._state("{}"), llm, {"system": "S"}, pictures, 500, poll=0.02)
        thread = threading.Thread(target=worker)
        thread.start()
        for _ in range(200):
            if chat.session_state("12")["status"] == "waiting":
                break
            time.sleep(0.01)
        self.assertEqual(chat.session_state("12")["pictures"], 2)
        chat.post_action("12", "send", "hi")
        for _ in range(200):
            if len(llm.payloads) and chat.session_state("12")["status"] == "waiting":
                break
            time.sleep(0.01)
        chat.post_action("12", "use", "P")
        thread.join(5)
        system = llm.payloads[0]["messages"][0]["content"]
        self.assertIn("exactly 2 picture(s), labelled <Picture 1>, <Picture 2>", system)
        self.assertIn("Never invent a picture", system)

    def test_post_when_not_running(self):
        self.assertTrue(chat.post_action("nope", "send", "hi"))

    def test_parse_reply(self):
        self.assertEqual(chat.parse_reply('```json\n{"reply":"a","prompts":["b"]}\n```'), ("a", ["b"]))
        self.assertEqual(chat.parse_reply("<think>x</think>just talk"), ("just talk", []))
        self.assertEqual(chat.parse_reply("[PROMPT]\ncut off"), ("", ["cut off"]))

    def test_execute_without_waiting(self):
        saved = json.dumps({"messages": [{"role": "user", "text": "hi"}], "chosen": "Chosen prompt"})
        out = chat.H3PromptChat.execute(llm=None, wait_for_chat=False, chat_state=saved)
        self.assertEqual(out.result[0], "Chosen prompt")
        go = json.dumps({"chosen": "Go prompt", "go": True})
        self.assertEqual(chat.H3PromptChat.execute(llm=None, wait_for_chat=True, chat_state=go).result[0], "Go prompt")
        with self.assertRaisesRegex(RuntimeError, "no prompt has been chosen"):
            chat.H3PromptChat.execute(llm=None, wait_for_chat=False, chat_state="")
        self.assertEqual(len(out.result), 6)
        self.assertEqual(out.result[3], 1)
        self.assertIn("User: hi", out.result[5])
        self.assertEqual(chat.H3PromptChat.fingerprint_inputs(wait_for_chat=True, chat_state=go), go)


if __name__ == "__main__":
    unittest.main()
