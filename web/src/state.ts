/** 局域网页面状态：服务端快照是会话事实来源，增量事件只更新对应会话。 */
export interface ChatEvent {
  id: string; thread: string; type: string; text?: string; status?: string;
  summary?: string; tool?: string; output?: string; path?: string; name?: string;
  reasons?: string[]; warnings?: string[]; risk?: string; title?: string;
  // 截图尺寸用于手机端预留图片高度，减少图片加载完成后的页面跳动。
  width?: number; height?: number;
}
export interface Thread { id: string; title: string; busy: boolean; background: string; events: ChatEvent[] }
export interface ScheduleRun { id: string; state: string; started_at: string; finished_at: string; summary: string }
export interface ScheduleItem {
  id: string; text: string; kind: "remind" | "task" | "watch"; thread: string;
  status: string; next_at: string; repeat: string; fired: number; last_run: ScheduleRun | null;
}
export interface SchedulesState {
  items: ScheduleItem[]; scan_seconds: number; last_scan: string;
  pending_notifications: number; delivery_error: string;
}
export interface Settings {
  name: string; model: string; base_url: string;
  ready: boolean; hands: boolean; workspace: string; version: string;
}
export interface State {
  settings: Settings | null; threads: Thread[];
  status: Record<string, { state: string; detail: string }>;
  wecom: WeComState | null;
  schedules: SchedulesState | null;
}
export interface WeComBinding { id: string; chat_id: string; sender_id: string; thread_id: string }
export interface WeComState {
  enabled: boolean; bot_id: string; secret_set: boolean; state: string; detail: string;
  bindings: WeComBinding[]; notify_id: string;
}
export interface Frame {
  wecom?: WeComState;
  schedules?: SchedulesState;
  kind: string; settings?: Settings; threads?: Thread[];
  status?: State["status"] | { thread: string; state: string; detail: string };
  thread?: string | Omit<Thread, "events">; event?: ChatEvent;
  id?: string; text?: string; discard?: boolean;
}
export const emptyState: State = { settings: null, threads: [], status: {}, wecom: null, schedules: null };

export function receive(state: State, frame: Frame): State {
  // 重连时直接采用完整快照，避免断线期间的审批结果和流式文字滞留在旧状态中。
  if (frame.kind === "hello") return {
    wecom: frame.wecom!,
    schedules: frame.schedules!,
    settings: frame.settings!, threads: frame.threads!, status: frame.status as State["status"],
  };
  if (frame.kind === "settings") return { ...state, settings: frame.settings! };
  if (frame.kind === "wecom") return { ...state, wecom: frame.wecom! };
  if (frame.kind === "schedules") return { ...state, schedules: frame.schedules! };
  if (frame.kind === "thread" && typeof frame.thread === "object") {
    const meta = frame.thread;
    const found = state.threads.some((t) => t.id === meta.id);
    return { ...state, threads: found
      ? state.threads.map((t) => t.id === meta.id ? { ...t, ...meta } : t)
      : [...state.threads, { ...meta, events: [] }] };
  }
  if (frame.kind === "status") {
    const status = frame.status as { thread: string; state: string; detail: string };
    return { ...state, status: { ...state.status, [status.thread]: status } };
  }
  const event = frame.event;
  const threadId = event?.thread ?? (typeof frame.thread === "string" ? frame.thread : "");
  return { ...state, threads: state.threads.map((t) => {
    if (t.id !== threadId) return t;
    if (event && (frame.kind === "event" || frame.kind === "update")) {
      const exists = t.events.some((e) => e.id === event.id);
      return { ...t, events: exists ? t.events.map((e) => e.id === event.id ? event : e) : [...t.events, event] };
    }
    if (frame.kind === "stream_start") return { ...t, events: [...t.events, {
      id: frame.id!, thread: t.id, type: "assistant", text: "", status: "streaming",
    }] };
    if (frame.kind === "delta") return { ...t, events: t.events.map((e) =>
      e.id === frame.id ? { ...e, text: (e.text ?? "") + (frame.text ?? "") } : e) };
    if (frame.kind === "stream_end" && frame.discard) return { ...t, events: t.events.filter((e) => e.id !== frame.id) };
    return t;
  }) };
}
