import { afterEach, describe, expect, it, vi } from "vitest";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import Schedules from "./Schedules";
import { request } from "./api";
import type { SchedulesState } from "./state";

vi.mock("./api", () => ({ request: vi.fn().mockResolvedValue({}) }));
let renderer: ReactTestRenderer | undefined;
afterEach(() => { if (renderer) act(() => renderer!.unmount()); renderer = undefined; vi.mocked(request).mockClear(); });
const state: SchedulesState = { scan_seconds: 60, last_scan: "", pending_notifications: 1, delivery_error: "等待企业微信连接", items: [{ id: "r_watch", text: "每五分钟检查某个网页的新消息", kind: "watch", thread: "main", status: "active", next_at: "2026-10-27T10:00:00Z", repeat: "every 5m", fired: 2, last_run: { id: "run", state: "running", started_at: "2026-10-27T09:55:00Z", finished_at: "", summary: "" } }] };

describe("通用后台日程表", () => {
  it("显示持久日程、下次执行和待发通知，可以停止本轮和取消后续安排", async () => {
    act(() => { renderer = create(<Schedules state={state} close={() => {}} />); });
    expect(JSON.stringify(renderer!.toJSON())).toContain("条件监听");
    expect(JSON.stringify(renderer!.toJSON())).toContain("每 5 分钟");
    expect(JSON.stringify(renderer!.toJSON())).toContain("等待企业微信连接");
    const buttons = renderer!.root.findAllByType("button");
    await act(async () => { buttons.find((button) => button.children.includes("停止本轮"))!.props.onClick(); });
    expect(request).toHaveBeenCalledWith("/api/threads/main/stop", "POST");
    await act(async () => { buttons.find((button) => button.children.includes("取消日程"))!.props.onClick(); });
    expect(request).toHaveBeenCalledWith("/api/schedules/r_watch/cancel", "POST");
  });
});
