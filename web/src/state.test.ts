import { describe, expect, it } from "vitest";
import { emptyState, receive, type Frame, type State, type WeComState } from "./state";

const state: State = { ...emptyState, threads: [
  { id: "main", title: "主会话", busy: true, background: "", events: [] },
  { id: "other", title: "其他会话", busy: false, background: "", events: [] },
] };

describe("局域网实时事件", () => {
  it("连接状态和撤销绑定通过实时事件同步到网页", () => {
    const wecom: WeComState = { enabled: true, bot_id: "bot", secret_set: true, state: "connected", detail: "", bindings: [], notify_id: "" };
    expect(receive(state, { kind: "wecom", wecom }).wecom).toEqual(wecom);
  });
  it("流式回复结束后采用最终事件，同一回复不会显示两遍", () => {
    const frames: Frame[] = [
      { kind: "stream_start", thread: "main", id: "answer" },
      { kind: "delta", thread: "main", id: "answer", text: "执行中" },
      { kind: "event", event: { id: "answer", thread: "main", type: "assistant", text: "已完成" } },
    ];
    const result = frames.reduce(receive, state);
    expect(result.threads[0].events).toHaveLength(1);
    expect(result.threads[0].events[0].text).toBe("已完成");
    expect(result.threads[1].events).toEqual([]);
  });
  it("另一浏览器确认审批后，会更新已有卡片", () => {
    const pending = receive(state, { kind: "event", event: { id: "approval", thread: "main", type: "approval", status: "pending" } });
    const approved = receive(pending, { kind: "update", event: { id: "approval", thread: "main", type: "approval", status: "approved" } });
    expect(approved.threads[0].events).toHaveLength(1);
    expect(approved.threads[0].events[0].status).toBe("approved");
  });
  it("重连快照清除断线前的执行状态和未完成流", () => {
    const streaming = receive(state, { kind: "stream_start", thread: "main", id: "old" });
    const snapshot: Frame = { kind: "hello", threads: [{ ...state.threads[0], busy: false, events: [] }], settings: null as never, status: {} };
    expect(receive(streaming, snapshot).threads[0]).toEqual({ ...state.threads[0], busy: false });
  });
});
