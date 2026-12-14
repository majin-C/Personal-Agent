"""The agent loop: think (LLM) → act (tools through the Sentinel) → repeat."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from nanomuse import prompts
from nanomuse.agent.loops import LoopDetected, LoopGuard
from nanomuse.calendar import CalendarFeeds
from nanomuse.config import Settings
from nanomuse.goals import GoalStore
from nanomuse.llm.base import BaseLLM
from nanomuse.llm.budget import BudgetExceeded, check_budget, task_budget
from nanomuse.llm.vision import keep_newest_images
from nanomuse.logger import logger
from nanomuse.memory import MemoryItem, MemoryStore
from nanomuse.runtime import device
from nanomuse.schema import AgentState, Attachment, Message, Role, ToolCall, ToolResult
from nanomuse.sentinel import AuditLog, Sentinel
from nanomuse.skills import SkillLibrary
from nanomuse.tools.base import ToolCollection
from nanomuse.tracing import TaskTrace, current_trace, new_trace_id, traced_ask
from nanomuse.ui import UI


class Incoming:
    """A user message on its way to the agent: the text, what was attached to it, the
    language of the client's screens (a BCP-47 tag, "" when the client did not say), and,
    for *Use nanoMuse Cloud this time*, the model client this one turn runs on (``llm``)
    and its id (``model``); None and "" for a turn on the configured model."""

    __slots__ = ("delivery", "files", "language", "llm", "model", "text")

    def __init__(
        self,
        text: str,
        files: list[Attachment] | None = None,
        language: str = "",
        llm: BaseLLM | None = None,
        model: str = "",
        delivery: str = "",
    ):
        self.text = text
        self.files = files or []
        self.language = language
        self.llm = llm
        self.model = model
        self.delivery = delivery


class MuseAgent:
    def __init__(
        self,
        settings: Settings,
        llm: BaseLLM,
        tools: ToolCollection,
        sentinel: Sentinel,
        ui: UI,
        audit: AuditLog,
        memory: MemoryStore | None = None,
        goals: GoalStore | None = None,
        calendar: CalendarFeeds | None = None,
        skills: SkillLibrary | None = None,
        session_file: Path | None = None,
        conversation_id: str | None = None,
    ):
        self.settings = settings
        self.llm = llm
        self.tools = tools
        self.sentinel = sentinel
        self.ui = ui
        self.audit = audit
        self.memory = memory
        self.goals = goals
        self.calendar = calendar
        self.skills = skills
        self.session_file = session_file
        # The conversation (thread) this agent is; approvals "for this conversation" are
        # bound to it and last as long as it does. Without one, each run stands alone.
        self.conversation_id = conversation_id
        self.messages: list[Message] = []
        self.state = AgentState.IDLE
        self.turns = 0
        # 服务端在提交任务时分配标识，CLI 直接运行时由 Agent 自行分配。
        self.last_trace_id = ""
        # Optional queue of user messages that arrive *while* a run is in progress (the app
        # lets you interrupt or pile on requests). They are folded into the conversation
        # before the next model call instead of waiting for the current run to finish.
        self.inbox: asyncio.Queue[str | Incoming] | None = None
        # The language of the screens the person reads this conversation on, from the latest
        # message that said (a BCP-47 tag); the language rule names it ahead of the script
        # of one message. "" means no client has said, and the script decides.
        self.ui_language = ""
        # Words for this conversation alone, read when the system prompt is built (the first
        # conversation's phase, nanomuse/server/firstrun.py); None or "" adds nothing.
        self.prompt_addendum: Callable[[], str] | None = None
        # 仅保存本轮真正注入或由recall返回的记忆正文快照；不同会话/轮次不得串用。
        self._available_memory_sources: dict[str, str] = {}
        # 保留最近一轮的真实预算计数，供评测与诊断读取，不跨轮累计。
        self.last_budget: dict[str, Any] = {}
        self.last_status = "idle"

    def _drain_inbox(self) -> int:
        if self.inbox is None:
            return 0
        count = 0
        while not self.inbox.empty():
            # a look at the head before taking it: what must run as a turn of its own stays
            item = self.inbox._queue[0]  # type: ignore[attr-defined]
            incoming = item if isinstance(item, Incoming) else Incoming(item)
            if incoming.llm is not None or incoming.model or incoming.delivery:
                # A one-turn client belongs to the queued turn, not to the run that happens
                # to be in progress, and scheduled work (a reminder, a routine, a trigger)
                # is a background run with a purpose of its own that acknowledges its
                # source when it ends. Both wait for the worker to run them alone.
                break
            try:
                self.inbox.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                break
            if incoming.language:
                self.ui_language = incoming.language
            self.messages.append(self.user_message(incoming.text, incoming.files))
            self.audit.record("user_message", content=incoming.text, interjected=True)
            count += 1
        return count

    def user_message(self, text: str, files: list[Attachment] | None = None) -> Message:
        """The user's message as the model gets it: the text, a line per attached file
        (path and what it is), and the pictures as images when the model takes them."""
        if not files:
            return Message.user(text)
        lines = [f"- {a.path} ({a.describe()})" for a in files]
        note = "[Attached files]\n" + "\n".join(lines)
        if any(a.kind != "image" for a in files):
            note += "\nRead them with `files` action=read."
        content = f"{text}\n\n{note}" if text.strip() else note
        workspace = Path(self.settings.agent.workspace).expanduser()
        images = [str(workspace / a.path) for a in files if a.kind == "image"]
        return Message.user(content, images=images or None)

    # ------------------------------------------------------------------ prompt
    def sandbox_note(self) -> str:
        """How commands run, from the shell tool's sandbox (the tools own it)."""
        shell = self.tools.get("shell")
        box = getattr(shell, "sandbox", None)
        if box is not None and box.active:
            note = box.describe().replace("Commands run", "Commands (shell, python_execute) run")
            if box.blocks_network:
                note += (
                    " Commands that need the network say so by what they run (curl, pip, git, a "
                    "URL, a script that imports requests …); otherwise pass network=true."
                )
            return note
        return "Commands (shell, python_execute) run in the workspace with a scrubbed environment."

    def skills_section(self) -> str:
        """The index of skills — names and descriptions; the tool has the instructions."""
        lib = self.skills
        if lib is None or "skills" not in self.tools:
            return ""
        index = lib.index()
        if not index:
            return ""
        return prompts.SKILLS_SECTION.format(items=index)

    def phone_section(self) -> str:
        """The phone, when GUI operation is on: connected or not, and what is on it."""
        task = self.tools.get("phone_task")
        link = getattr(task, "link", None)
        if task is None or link is None:
            return ""
        device = link.device
        if device is None:
            status = (
                "- GUI operation is on, but no phone is connected right now: the `phone_*` tools "
                "will fail until the user opens the nanoMuse app on the phone (or the MobileGym "
                "module). Say so if a step needs the phone."
            )
        else:
            apps = device.app_list()
            status = f"- The user's phone is connected: {device.name} ({device.platform})."
            if apps:
                status += f" Apps on it: {apps}."
        return prompts.PHONE_SECTION.format(status=status)

    def device_section(self) -> str:
        """The phone this runs on, when its capabilities are there as `device__*` tools."""
        from nanomuse.runtime import DEVICE_PREFIX

        names = sorted(
            t.name[len(DEVICE_PREFIX) :] for t in self.tools if t.name.startswith(DEVICE_PREFIX)
        )
        if not names:
            return ""
        return prompts.DEVICE_SECTION.format(tools=", ".join(names))

    def computer_section(self) -> str:
        """This computer's screen, when the hands are on: available or not, and what is in front.
        On a computer with the hands off, one line saying where the switch is — so a request
        for a desktop application gets the way to it, not a shrug."""
        task = self.tools.get("computer_task")
        link = getattr(task, "link", None)
        if task is None or link is None:
            if device() is None and not self.settings.hands.enabled:
                return prompts.COMPUTER_OFF_SECTION
            return ""
        status = link.status() if hasattr(link, "status") else {}
        if not status.get("available", True):
            reason = status.get("reason") or "no backend"
            status_line = (
                "- The hands are turned on, but they cannot drive this computer right now "
                f"({reason}): the `computer_*` tools will fail. Say so if a step needs the screen."
            )
        else:
            last = link.last_screen
            status_line = (
                f"- The hands can drive this computer ({status.get('backend') or 'hands'} on "
                f"{link.device.platform}, screen {link.device.width}×{link.device.height})."
            )
            if last is not None and last.title:
                status_line += f" In front last time: {last.title}."
        return prompts.COMPUTER_SECTION.format(status=status_line)

    def devices_section(self) -> str:
        """The user's other devices, when this computer is on the hub (the `devices` tool)."""
        tool = self.tools.get("devices")
        hub = getattr(tool, "hub", None)
        if tool is None or hub is None:
            return ""
        others = hub.others()
        if not getattr(hub, "client", None) or not hub.client.connected.is_set():
            status = (
                "- This computer is not connected to the nanoMuse hub right now, so the other "
                "devices cannot be reached; say so if a step needs one."
            )
        elif not others:
            status = (
                f"- This computer is on the hub as “{hub.device_name}”; no other device of the "
                "user's has joined yet."
            )
        else:
            listed = ", ".join(
                f"{d.get('name')} ({d.get('kind') or 'device'}, "
                f"{'online' if d.get('online') else 'offline'})"
                for d in others
            )
            status = f"- This computer is “{hub.device_name}”. Other devices: {listed}."
        return prompts.DEVICES_SECTION.format(status=status)

    async def recall_for(self, user_input: str) -> list[MemoryItem] | None:
        """本地关键词检索，不发起额外的嵌入请求。"""
        if self.memory is None or not self.settings.memory.enabled:
            return None
        trace = current_trace()
        if trace is None:
            return self.memory.relevant(user_input, limit=self.settings.memory.max_inject)
        # 记录真正进入提示词的检索结果，不能把网页搜索或全部记忆伪装成召回结果。
        with trace.span("retrieval", "memory", {"query": user_input}) as span:
            items = self.memory.relevant(user_input, limit=self.settings.memory.max_inject)
            span["output"] = {
                "documents": [{"id": item.id, "content": item.content} for item in items]
            }
            return items

    async def _prepare_prompt(self, user_input: str) -> str:
        """把实际构建的系统提示词和记忆召回分别记录，避免重复检索。"""
        memories = await self.recall_for(user_input)
        if memories:
            self._available_memory_sources.update({item.id: item.content for item in memories})
            # 自动注入与显式 recall 一样暴露私人信息，必须标记到当前会话。
            if self.settings.sentinel.taint_tracking:
                self.sentinel.taint()
        trace = current_trace()
        assert trace is not None
        with trace.span("prompt", "system-prompt", {}) as span:
            prompt = self.build_system_prompt(user_input, memories)
            span["input"] = {"prompt": prompt}
            return prompt

    def language_rule(self, user_input: str) -> str:
        """The `## Language` paragraph of the system prompt. A reply language set under
        Settings wins; else the language of the client's screens when a client has said
        (``ui_language``); else the script of the message."""
        fixed = self.settings.agent.language
        if fixed not in ("", "auto"):
            return prompts.LANGUAGE_FIXED.format(language=fixed)
        detected = prompts.detect_language(user_input)
        ui = prompts.language_name(self.ui_language)
        if ui:
            return prompts.LANGUAGE_UI.format(language=ui, detected=detected)
        return prompts.LANGUAGE_AUTO.format(detected=detected)

    def build_system_prompt(
        self, user_input: str, memories_: list[MemoryItem] | None = None
    ) -> str:
        """``memories_`` is what ``recall_for`` returned; without it the keyword ranking is
        used on the spot."""
        a = self.settings.agent
        language_rule = self.language_rule(user_input)
        memories = ""
        if self.memory is not None and self.settings.memory.enabled:
            items = (
                memories_
                if memories_ is not None
                else self.memory.relevant(user_input, limit=self.settings.memory.max_inject)
            )
            if items:
                memories = prompts.MEMORY_SECTION.format(
                    items="\n".join(f"- {m.render()}" for m in items)
                )
                if self.turns <= 1:
                    memories += prompts.MEMORY_OPENING_NOTE
        goals = ""
        if self.goals is not None:
            active = self.goals.list("active")[:5]
            if active:
                lines = []
                for g in active:
                    nxt = g.next_step
                    bits = [f"progress {g.progress}"]
                    if g.category:
                        bits.append(g.category)
                    if g.due:
                        bits.append(f"due {g.due}" + (", overdue" if g.overdue else ""))
                    if nxt:
                        bits.append(f"next: {nxt.idx}. {nxt.title}")
                    if g.proposal:
                        bits.append("a plan change is awaiting the user's answer")
                    lines.append(f"- {g.id}: {g.title} ({', '.join(bits)})")
                goals = prompts.GOALS_SECTION.format(items="\n".join(lines))
        calendar = ""
        if self.calendar is not None and self.calendar.configured:
            # today and tomorrow, from the cache — the tool fetches when more is needed
            today = datetime.now(self.calendar.tz).date()
            events = self.calendar.agenda(today, 2)
            calendar = prompts.CALENDAR_SECTION.format(
                items=self.calendar.render(events, today)
                if events
                else "(nothing on the calendar today or tomorrow)"
            )
        profile = (
            prompts.USER_PROFILE_SECTION.format(profile=a.user_profile.strip())
            if a.user_profile.strip()
            else ""
        )
        extra = (
            f"\n## Additional instructions\n{a.instructions.strip()}\n"
            if a.instructions.strip()
            else ""
        )
        addendum = (self.prompt_addendum() if self.prompt_addendum is not None else "").strip()
        if addendum:
            extra += f"\n## This conversation\n{addendum}\n"
        return prompts.SYSTEM_PROMPT.format(
            name=a.name,
            language_rule=language_rule,
            now=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M (%A, UTC%z)"),
            workspace=str(a.workspace.resolve()),
            sentinel_mode=self.settings.sentinel.mode,
            sandbox=self.sandbox_note(),
            tool_names=", ".join(t.name for t in self.tools),
            user_profile=profile,
            memories=memories,
            goals=goals
            + calendar
            + self.device_section()
            + self.phone_section()
            + self.computer_section()
            + self.devices_section()
            + self.skills_section(),
            extra=extra,
        )

    # ------------------------------------------------------------------ context window
    def context_messages(self) -> list[Message]:
        """The window the model sees: the newest ``max_context_messages`` (never starting
        inside a tool exchange), with pictures only on the newest ``max_context_images``
        image-bearing messages — a hands session would otherwise send every screenshot of
        the run on every step (C9). Copies where a picture was dropped; the history itself
        keeps them."""
        limit = self.settings.agent.max_context_messages
        msgs = self.messages
        if len(msgs) <= limit:
            window = list(msgs)
        else:
            cutoff = len(msgs) - limit
            # Never start in the middle of a tool exchange: advance to the next user message.
            while cutoff < len(msgs) and msgs[cutoff].role != Role.USER:
                cutoff += 1
            if cutoff >= len(msgs):
                # A single long turn can fill the window. Keep the leading tool
                # exchange whole, even if that takes a few messages over the limit.
                cutoff = slice(-limit, None).indices(len(msgs))[0]
                while 0 < cutoff < len(msgs) and msgs[cutoff].role == Role.TOOL:
                    cutoff -= 1
            window = list(msgs[cutoff:])
        return keep_newest_images(window, self.settings.agent.max_context_images)

    # ------------------------------------------------------------------ main loop
    def _memory_final_result(self, call: ToolCall, result: ToolResult) -> ToolResult:
        """校验模型声明的引用编号，再用真实正文渲染最终来源，不把全部召回当作使用。"""
        if not result.ok:
            return result
        ids = call.arguments.get("memory_ids")
        if ids is None and not self._available_memory_sources:
            ids = []
        if (
            not isinstance(ids, list)
            or any(not isinstance(item, str) for item in ids)
            or any(item not in self._available_memory_sources for item in ids)
        ):
            return ToolResult.fail(
                "请用terminate的memory_ids明确列出本轮实际用于回答的记忆编号；"
                "只能引用本轮提供的编号，未使用任何记忆则传[]。"
            )
        if any(item in result.output for item in self._available_memory_sources):
            return ToolResult.fail(
                "最终summary不得显示内部记忆编号；请保留回答正文，来源全文由系统附加。"
            )
        ids = list(dict.fromkeys(ids))
        sources = [{"id": item, "content": self._available_memory_sources[item]} for item in ids]
        if sources:
            # 引用全文由程序从实际记录生成，模型无法自行改写、截短或编造记忆正文。
            section = "\n\n本次使用的长期记忆：\n\n"
            section += "\n\n".join(
                "\n".join("> " + line for line in source["content"].splitlines())
                for source in sources
            )
            result.output += section
        result.metadata.update(used_memory_ids=ids, used_memories=sources)
        trace = current_trace()
        if trace is not None:
            trace.metadata.update(used_memory_ids=ids, used_memories=sources)
        return result

    def _record_memory_result(self, call: ToolCall, result: ToolResult) -> None:
        """只接收原生工具真实返回的记忆集合；删除和替换后移除失效的引用。"""
        if not result.ok:
            return
        for item in result.metadata.get("forgotten_memory_ids", []):
            self._available_memory_sources.pop(item, None)
        if call.name in {"recall", "remember"}:
            for item in result.metadata.get("memory_items", []):
                self._available_memory_sources[item["id"]] = item["content"]

    async def run(
        self,
        user_input: str,
        purpose: str | None = None,
        files: list[Attachment] | None = None,
        language: str = "",
        *,
        trace_id: str | None = None,
    ) -> str:
        """任务边界统一采集；取消、异常和空回答也保存真实记录，不合成成功回答。"""
        if self.state == AgentState.RUNNING:
            raise RuntimeError("agent is already running")
        self.last_trace_id = trace_id or new_trace_id()
        vault = self.sentinel.vault
        trace = TaskTrace(
            id=self.last_trace_id,
            query=user_input,
            model=self.settings.llm.model,
            directory=self.settings.data_dir / "evaluation-traces",
            redact=vault.redact if vault is not None else str,
            thread_id=self.conversation_id or "",
        )
        response, status, error = "", "failed", ""
        budget = None
        with trace.activate():
            try:
                async with task_budget(self.settings.agent.budget) as budget:
                    response = await self._run_task(user_input, purpose, files, language)
                status = "completed" if response else "failed"
                if trace.metadata.get("termination_status") == "failure":
                    status = "failed"
                if trace.metadata.get("step_limit_reached"):
                    status = "max_steps"
                return response
            except (BudgetExceeded, LoopDetected) as exc:
                # 硬停止不再调用模型生成收尾，防止超额付费；修复未执行调用的消息配对。
                status = "budget_exceeded" if isinstance(exc, BudgetExceeded) else "loop_detected"
                response, error = str(exc), str(exc)
                self.state = AgentState.FINISHED
                self._repair_dangling_tool_calls()
                self.messages.append(Message.assistant(response))
                self._save_session()
                return response
            except asyncio.CancelledError:
                status, error = "cancelled", "任务被停止"
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                # 服务和日程必须区分正常完成与预算/循环中止，不能把停止说明当成功结果。
                self.last_status = status
                if budget is not None:
                    self.last_budget = budget.snapshot()
                    trace.metadata["task_budget"] = self.last_budget
                    self.audit.record("task_budget", **self.last_budget)
                # 主循环的 step 不与电脑操作器内部步数混算；嵌套模型调用由 parent_id 区分。
                iterations = sum(
                    span["name"] == "llm.ask" and not span["attributes"].get("parent_id")
                    for span in trace.spans
                )
                trace.finish(
                    status,
                    response,
                    error=error,
                    iterations=iterations,
                    max_steps=self.settings.agent.max_steps,
                )

    async def _run_task(
        self,
        user_input: str,
        purpose: str | None = None,
        files: list[Attachment] | None = None,
        language: str = "",
    ) -> str:
        """One task: a user message (or a background prompt) worked to completion.

        ``purpose`` is what approval cards show as the reason for an action; it defaults
        to the message itself. ``files`` are the attachments that came with the message.
        ``language`` is the BCP-47 tag of the client's screens when the client sent one;
        it is remembered for the conversation and names the reply language ahead of the
        script of the message. Task-scoped approvals end when this call returns.
        """
        if self.state == AgentState.RUNNING:
            raise RuntimeError("agent is already running")
        self.state = AgentState.RUNNING
        self._available_memory_sources.clear()
        # 初始化阶段的记忆检索也会等待；从设置 RUNNING 起就覆盖取消和异常处理。
        # 上下文尚未建立时令牌为 None，退出时只释放已经取得的上下文。
        task_token = None
        try:
            # 自动召回发生前建立任务上下文，避免私人数据标记落到空会话上。
            task_token = self.sentinel.begin_task(
                purpose or user_input, conversation=self.conversation_id
            )
            self.turns += 1
            if language:
                self.ui_language = language
            if self.skills is not None and "skills" in self.tools:
                # "/weekly-review …" — the skill's instructions ride along with the message
                expanded = self.skills.expand(user_input)
                if expanded != user_input:
                    trace = current_trace()
                    assert trace is not None
                    with trace.span(
                        "skill", user_input.split()[0][1:], {"query": user_input}
                    ) as span:
                        span["output"] = {"matched": True, "instructions": expanded}
                user_input = expanded
            self.messages.append(self.user_message(user_input, files))
            attached = {"files": [a.path for a in files]} if files else {}
            self.audit.record("user_message", content=user_input, **attached)
            system_prompt = await self._prepare_prompt(user_input)
            tool_params = self.tools.to_params()
            final: str | None = None
            step = 0
            empty_replies = 0
            loop_guard = LoopGuard()
            while step < self.settings.agent.max_steps:
                check_budget()
                step += 1
                if self._drain_inbox():
                    logger.debug("folded queued user message(s) into the running turn")
                    # the language rule and the memory section follow the latest message
                    latest = self.messages[-1].content or ""
                    system_prompt = await self._prepare_prompt(latest)
                context = [Message.system(system_prompt), *self.context_messages()]
                response = await traced_ask(
                    self.llm,
                    context,
                    tools=tool_params,
                    on_delta=self.ui.on_text_delta,
                    on_reasoning_delta=self.ui.on_reasoning_delta,
                )
                if (
                    response.finish_reason == "length"
                    and not response.content
                    and not response.tool_calls
                ):
                    # the model thought until the budget ran out (reasoning models do on a
                    # hard step): the same call once more, with room to think and answer
                    logger.info("reply cut off before it began; asking again with more room")
                    response = await traced_ask(
                        self.llm,
                        context,
                        tools=tool_params,
                        on_delta=self.ui.on_text_delta,
                        on_reasoning_delta=self.ui.on_reasoning_delta,
                        max_tokens=self.llm.roomier_max_tokens(),
                    )
                assistant = response.to_message()
                assistant.meta.update({"step": step, "usage": response.usage})
                self.messages.append(assistant)
                self.ui.on_assistant_message(response.content, response.reasoning)
                self.audit.record(
                    "assistant_message",
                    step=step,
                    content=response.content or "",
                    tool_calls=[tc.function.name for tc in response.tool_calls],
                    usage=response.usage,
                )

                if not response.tool_calls:
                    if response.content:
                        if self._available_memory_sources:
                            # 有记忆上下文时，结束必须显式声明实际引用项；允许声明[]。
                            # 这样不会把“检索到”误当作“用于回答”，也不用额外裁判猜测用途。
                            self.messages.append(
                                Message.user(
                                    "结束本轮请调用terminate，summary给出最终答复；"
                                    "memory_ids列出实际采用的本轮记忆编号，没有采用则传[]。"
                                    "记忆来源完整正文由系统附加，请勿在summary重复列出来源或编号。"
                                )
                            )
                            continue
                        final = response.content
                        break
                    empty_replies += 1
                    if empty_replies >= 2:
                        final = ""
                        break
                    self.messages.append(
                        Message.user(
                            "(Your reply was empty. Continue the task, or call `terminate` if it is done.)"
                        )
                    )
                    continue

                stop = False
                nudge = False
                pictures: list[str] = []
                for call in response.tool_calls:
                    tool = self.tools.get(call.name)
                    if tool is None:
                        summary = f"{call.name}(?)"
                    elif "__raw__" in call.arguments:
                        raw = str(call.arguments["__raw__"])
                        summary = f"{call.name}: arguments cut off ({len(raw)} chars)"
                    else:
                        try:
                            summary = tool.assess(call.arguments).summary
                        except Exception as exc:  # noqa: BLE001
                            # the gate's assess will fail the same way, as a tool result
                            summary = f"{call.name}: bad arguments ({type(exc).__name__})"
                    self.ui.on_tool_call(call, summary)
                    trace = current_trace()
                    assert trace is not None
                    # 包围 Sentinel 而非直接执行工具，原有审批、脱敏和停止链路保持完整。
                    with trace.span("tool", call.name, call.arguments, call_id=call.id) as span:
                        if tool is None:
                            result = ToolResult.fail(
                                f"unknown tool '{call.name}'. Available tools: {', '.join(t.name for t in self.tools)}"
                            )
                        else:
                            result = await self.sentinel.guard(call, tool)
                        self._record_memory_result(call, result)
                        if (
                            call.name in {"remember", "forget"}
                            and result.ok
                            and (
                                result.metadata.get("memory_confirmation") == "approved"
                                or result.metadata.get("forgotten_memory_ids")
                            )
                        ):
                            # 确认更新/删除后同步提示词，后续回复不能继续依赖已失效正文。
                            system_prompt = await self._prepare_prompt(user_input)
                        if call.name == "terminate" and result.ok:
                            result = self._memory_final_result(call, result)
                        span["output"] = {
                            "output": result.output,
                            "images": result.images or [],
                            **result.metadata,
                        }
                        span["attributes"].update(
                            status="completed" if result.ok else "failed", error=result.error
                        )
                        if call.name == "terminate":
                            trace.metadata["termination_status"] = call.arguments.get("status")
                        if call.name == "skills" and call.arguments.get("action") == "use":
                            with trace.span(
                                "skill", str(call.arguments.get("name", "")), {}
                            ) as skill:
                                skill["output"] = {
                                    "matched": result.ok,
                                    "instructions": result.output,
                                }
                    self.ui.on_tool_result(call, result)
                    self.messages.append(Message.tool(result.for_model(), call.id, call.name))
                    nudge = loop_guard.observe(call, result) or nudge
                    if result.images:
                        pictures.extend(result.images)
                    if result.stop:
                        final = result.output
                        stop = True
                if stop:
                    break
                if nudge:
                    # 等同批工具结果全部写入再插入提示，保持 tool-call/result 配对。
                    self.messages.append(Message.user(prompts.STUCK_PROMPT))
                if pictures:
                    # 工具结果紧跟截图消息，交给用户配置的同一模型处理；电脑操作需要图片能力。
                    self.messages.append(
                        Message.user(
                            "[The screenshot that goes with the tool result above.]",
                            images=pictures[-2:],
                        )
                    )
            else:
                check_budget()
                # Step budget exhausted: ask for a wrap-up without tools.
                trace = current_trace()
                assert trace is not None
                trace.metadata["step_limit_reached"] = True
                self.messages.append(Message.user(prompts.MAX_STEPS_PROMPT))
                context = [Message.system(system_prompt), *self.context_messages()]
                final_tools = None
                terminate_tool = self.tools.get("terminate")
                if self._available_memory_sources and terminate_tool is not None:
                    # 预算用尽也使用同一种终止协议，不能在这条路径悄悄丢失来源说明。
                    context.append(
                        Message.user(
                            "请立即调用terminate结束，summary给出最终答复，"
                            "memory_ids仅列实际采用的记忆编号；未采用则传[]。"
                        )
                    )
                    final_tools = [terminate_tool.to_param()]
                response = await traced_ask(
                    self.llm,
                    context,
                    tools=final_tools,
                    on_delta=self.ui.on_text_delta,
                    on_reasoning_delta=self.ui.on_reasoning_delta,
                )
                self.messages.append(response.to_message())
                self.ui.on_assistant_message(response.content, response.reasoning)
                if final_tools:
                    final = "本轮已达到步骤上限，未完成记忆来源确认。"
                    for call in response.tool_calls:
                        if call.name != "terminate":
                            self.messages.append(
                                Message.tool("步骤已用尽，只允许terminate。", call.id, call.name)
                            )
                            continue
                        tool = self.tools.get("terminate")
                        assert tool is not None
                        result = self._memory_final_result(
                            call, await self.sentinel.guard(call, tool)
                        )
                        self.ui.on_tool_result(call, result)
                        self.messages.append(Message.tool(result.for_model(), call.id, call.name))
                        if result.ok:
                            final = result.output
                else:
                    final = response.content or "(step limit reached)"
            self.state = AgentState.FINISHED
        except asyncio.CancelledError:
            # CancelledError 不属于 Exception：明确复位后继续抛出，让后台完成取消清理。
            # 保留会话历史，并补齐中断工具的结果，避免下一次模型请求含有未配对调用。
            self.state = AgentState.IDLE
            self._repair_dangling_tool_calls()
            raise
        except Exception:
            self.state = AgentState.ERROR
            raise
        finally:
            if task_token is not None:
                self.sentinel.end_task(task_token)
            self._save_session()
        return final or ""

    # ------------------------------------------------------------------ session persistence
    def reset(self) -> None:
        self.messages.clear()
        # only this conversation: the taint of the chats running beside this one is theirs
        self.sentinel.untaint(self.conversation_id or "")
        self.state = AgentState.IDLE

    def _save_session(self) -> None:
        if not self.session_file:
            return
        temporary: Path | None = None
        try:
            self.session_file.parent.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "turns": self.turns,
                "messages": [m.model_dump(mode="json") for m in self.messages],
            }
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.session_file.parent,
                prefix=f".{self.session_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(data, handle, ensure_ascii=False, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.session_file)
            temporary = None
        except OSError as exc:  # pragma: no cover
            logger.warning("could not save session: {}", exc)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load_session(self, path: Path) -> int:
        data = json.loads(Path(path).read_text("utf-8"))
        self.messages = [Message.model_validate(m) for m in data.get("messages", [])]
        self.turns = int(data.get("turns", 0))
        self._repair_dangling_tool_calls()
        return len(self.messages)

    def _repair_dangling_tool_calls(self) -> None:
        """重启或取消可能留下没有结果的工具调用；补齐中断说明，保持模型对话协议完整。

        已有结果保留原顺序，只为缺少结果的调用添加记录，不会重新执行被中断的工具。
        """
        repaired: list[Message] = []
        i = 0
        while i < len(self.messages):
            msg = self.messages[i]
            repaired.append(msg)
            i += 1
            if msg.role != Role.ASSISTANT or not msg.tool_calls:
                continue
            answered: set[str] = set()
            while i < len(self.messages) and self.messages[i].role == Role.TOOL:
                repaired.append(self.messages[i])
                answered.add(self.messages[i].tool_call_id or "")
                i += 1
            for call in msg.tool_calls:
                if call.id not in answered:
                    repaired.append(
                        Message.tool(
                            "(no result: this call was interrupted before it finished)",
                            call.id,
                            call.function.name,
                        )
                    )
        if len(repaired) != len(self.messages):
            logger.info("repaired {} unanswered tool call(s)", len(repaired) - len(self.messages))
            self.messages = repaired


__all__ = ["MuseAgent"]
