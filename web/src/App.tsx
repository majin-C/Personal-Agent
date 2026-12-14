import { useEffect, useRef, useState, type FormEvent } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import ComputerScreenshot from "./ComputerScreenshot";
import ModelSettings from "./ModelSettings";
import WeComSettings from "./WeComSettings";
import Schedules from "./Schedules";
import { download, request, setToken } from "./api";
import { emptyState, receive, type ChatEvent, type Frame, type State } from "./state";

/** 令牌先从启动链接取出再清除片段，之后只保存在此站点的浏览器存储中。 */
function initialToken(): string {
  const value = new URLSearchParams(location.hash.slice(1)).get("token");
  if (value) {
    localStorage.setItem("nanomuse-lan-token", value);
    history.replaceState(null, "", location.pathname + location.search);
  }
  return value ?? localStorage.getItem("nanomuse-lan-token") ?? "";
}

export default function App() {
  const [token, saveToken] = useState(initialToken);
  const [state, update] = useState<State>(emptyState);
  const [connected, setConnected] = useState(false);
  const [unauthorized, setUnauthorized] = useState(false);
  const [error, setError] = useState("");
  const [threadId, selectThread] = useState("main");
  const [draft, setDraft] = useState("");
  const [modelOpen, setModelOpen] = useState(false);
  const [wecomOpen, setWecomOpen] = useState(false);
  const [schedulesOpen, setSchedulesOpen] = useState(false);
  const [sending, setSending] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);
  const thread = state.threads.find((t) => t.id === threadId);
  const settings = state.settings;
  const waiting = thread?.events.some((e) => e.type === "question" && e.status === "pending");

  useEffect(() => {
    setToken(token);
    let disposed = false;
    let socket: WebSocket;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const connect = () => {
      socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
      socket.onopen = () => socket.send(JSON.stringify({ type: "auth", token }));
      socket.onmessage = (message) => {
        if (disposed) return;
        const frame = JSON.parse(message.data) as Frame;
        if (frame.kind === "hello") { setConnected(true); setUnauthorized(false); setError(""); }
        update((current) => receive(current, frame));
      };
      socket.onclose = (event) => {
        if (disposed) return;
        setConnected(false);
        if (event.code === 4401) { setUnauthorized(true); return; }
        // 断网期间不提交任务；重连成功后服务端会补发权威快照。
        timer = setTimeout(connect, 2000);
      };
    };
    connect();
    return () => { disposed = true; clearTimeout(timer); socket?.close(); };
  }, [token]);

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [thread?.events]);

  const perform = async (action: () => Promise<unknown>) => {
    try { await action(); setError(""); } catch (cause) { setError(String(cause instanceof Error ? cause.message : cause)); }
  };
  const send = async (event: FormEvent) => {
    event.preventDefault();
    if (!draft.trim() || sending) return;
    setSending(true);
    try {
      await request(`/api/threads/${threadId}/send`, "POST", { text: draft, language: "zh" });
      setDraft(""); setError("");
    } catch (cause) { setError(String(cause instanceof Error ? cause.message : cause)); }
    finally { setSending(false); }
  };

  if (unauthorized) return <div className="token-gate"><h1>连接电脑后台</h1>
    <p>粘贴后台启动时显示的访问令牌，或直接打开包含令牌的完整链接。</p>
    <form onSubmit={(e) => { e.preventDefault(); const value = String(new FormData(e.currentTarget).get("token") ?? "").trim(); localStorage.setItem("nanomuse-lan-token", value); saveToken(value); }}>
      <input name="token" type="password" aria-label="访问令牌" required /><button>连接</button>
    </form></div>;

  return <div className="app">
    <aside><h1>nanoMuse <small>局域网</small></h1>
      <button disabled={!connected} onClick={() => void perform(async () => {
        const created = await request<{ id: string }>("/api/threads", "POST", {}); selectThread(created.id);
      })}>＋ 新会话</button>
      <nav>{state.threads.map((t) => <button className={t.id === threadId ? "selected" : ""} key={t.id} onClick={() => selectThread(t.id)}>{t.title}{t.busy ? " · 执行中" : ""}</button>)}</nav>
      <button disabled={!settings} onClick={() => setModelOpen(true)}>模型设置</button>
      <button disabled={!state.wecom} onClick={() => setWecomOpen(true)}>企业微信</button>
      <button disabled={!state.schedules} onClick={() => setSchedulesOpen(true)}>日程表</button>
      <label className="hands"><input type="checkbox" checked={settings?.hands ?? false} disabled={!connected || state.threads.some((t) => t.busy)} onChange={(e) => void perform(() => request("/api/hands", "PUT", { enabled: e.target.checked }))} />允许电脑操作</label>
      <small className="muted">{settings?.model || "等待后台"}<br />{connected ? "● 已连接" : "○ 连接中…"}</small>
    </aside>
    <main>
      <header><strong>{thread?.title ?? "正在连接"}</strong><span className="muted">{thread?.busy ? (waiting ? "等待你的回答" : "正在执行") : "就绪"}</span>
        <button className="stop" disabled={!connected || !thread?.busy} onClick={() => void perform(() => request(`/api/threads/${threadId}/stop`, "POST"))}>停止任务</button></header>
      {error && <div role="alert" className="error">{error}</div>}
      {settings && !settings.ready && <div className="hint">请先在“模型设置”中填写模型名称、API 地址和 API Key。<button onClick={() => setModelOpen(true)}>配置模型</button></div>}
      <section className="messages" aria-live="polite">
        {!thread?.events.length && <div className="empty"><h2>让这台电脑帮你完成任务</h2><p>任务在电脑上执行，过程、审批和结果会显示在这里。</p></div>}
        {thread?.events.map((event) => <EventCard key={event.id} event={event} disabled={!connected} perform={perform} />)}
        <div ref={bottom} />
      </section>
      <form className="composer" onSubmit={(event) => void send(event)}>
        <textarea aria-label="任务内容" placeholder={waiting ? "回答 Agent 的问题…" : "输入要这台电脑完成的任务…"} value={draft} onChange={(e) => setDraft(e.target.value)} rows={3} />
        <button disabled={!connected || !draft.trim() || sending || (!!thread?.busy && !waiting)}>{waiting ? "回答" : "发送任务"}</button>
      </form>
    </main>
    {modelOpen && settings && <ModelSettings settings={settings} busy={state.threads.some((item) => item.busy)} close={() => setModelOpen(false)} />}
    {wecomOpen && state.wecom && <WeComSettings state={state.wecom} busy={state.threads.some((item) => item.busy)} close={() => setWecomOpen(false)} />}
    {schedulesOpen && state.schedules && <Schedules state={state.schedules} close={() => setSchedulesOpen(false)} />}
  </div>;
}

function EventCard({ event, disabled, perform }: { event: ChatEvent; disabled: boolean; perform: (action: () => Promise<unknown>) => Promise<void> }) {
  // 内部状态保持协议值，界面使用可理解的中文，避免展示后端配置项名称。
  const statusText: Record<string, string> = { pending: "等待确认", approved: "已允许", denied: "已拒绝", cancelled: "已取消", interrupted: "已中断", expired: "已超时", running: "执行中", ok: "已完成", error: "失败", done: "已完成", stopped: "已停止" };
  const status = statusText[event.status ?? ""] ?? event.status;
  const pending = event.status === "pending";
  // 电脑截图只作为任务结束后的结果卡片出现，手机与电脑共用这个组件。
  if (event.type === "computer_screenshot" && event.path) return <ComputerScreenshot event={event} disabled={disabled} perform={perform} />;
  if (event.type === "approval") return <article className="card approval">
    <strong>需要确认：{event.summary || event.tool}</strong>
    {event.reasons?.length ? <p>{event.reasons.map((reason) => reason.includes("always_ask_tools") ? "此类操作已设置为每次询问。" : reason).join("；")}</p> : null}
    {event.warnings?.map((warning) => <p key={warning}>{warning}</p>)}
    {pending ? <div className="actions">{[true, false].map((allow) => <button key={String(allow)} disabled={disabled} onClick={() => void perform(() => request(`/api/approvals/${event.id}`, "POST", { approved: allow, scope: "once" }))}>{allow ? "允许这一次" : "拒绝"}</button>)}</div> : <small>{status}</small>}
  </article>;
  if (event.type === "artifact" && event.path) return <article className="card"><button disabled={disabled} onClick={() => void perform(() => download(event.path!))}>下载：{event.name || event.path}</button></article>;
  if (event.type === "hold") return <article className="card"><p>{event.text || "请在电脑上完成登录或接管操作。"}</p>{event.status === "on" && <button disabled={disabled} onClick={() => void perform(() => request(`/api/holds/${event.id}/done`, "POST"))}>已完成，继续</button>}</article>;
  if (event.type === "tool") return <details className="card tool"><summary>{event.title || event.summary || event.tool} · {status}</summary><pre>{event.output || "暂无输出"}</pre></details>;
  return <article className={`card ${event.type}`}><small className="muted">{event.type === "user" ? "你" : event.type === "assistant" ? "Agent" : event.type === "question" ? "需要你的回答" : "执行记录"}</small><ReactMarkdown remarkPlugins={[remarkGfm]}>{event.text || event.summary || event.title || ""}</ReactMarkdown></article>;
}

