import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import WeComSettings from "./WeComSettings";
import { request } from "./api";
import type { WeComState } from "./state";

vi.mock("./api", () => ({ request: vi.fn() }));
const state: WeComState = { enabled: true, bot_id: "bot", secret_set: true, state: "connected", detail: "", bindings: [{ id: "binding", chat_id: "chat", sender_id: "alice", thread_id: "thread" }], notify_id: "binding" };
let renderer: ReactTestRenderer | undefined;

beforeEach(() => { vi.mocked(request).mockReset().mockResolvedValue({}); });
afterEach(() => { if (renderer) act(() => renderer!.unmount()); renderer = undefined; vi.unstubAllGlobals(); });

describe("企业微信配置与配对", () => {
  it("忙碌时仍能确认配对，提交通知接收选项，密钥不回显", async () => {
    act(() => { renderer = create(<WeComSettings state={state} busy={true} close={() => {}} />); });
    const root = renderer!.root;
    expect(root.findByProps({ name: "secret" }).props.type).toBe("password");
    expect(root.findByProps({ name: "secret" }).props.value).toBeUndefined();
    expect(root.findAllByType("button").find((button) => button.children.includes("保存机器人设置"))!.props.disabled).toBe(true);
    act(() => { root.findByProps({ "aria-label": "企业微信配对码" }).props.onChange({ target: { value: "123456" } }); });
    expect(root.findAllByType("button").find((button) => button.children.includes("确认配对"))!.props.disabled).toBe(false);
    await act(async () => { await root.findAllByType("form")[1].props.onSubmit({ preventDefault() {} }); });
    expect(request).toHaveBeenCalledWith("/api/wecom/pair", "POST", { code: "123456", notify: true });
    expect(root.findByProps({ "aria-label": "企业微信配对码" }).props.value).toBe("");
  });
  it("空白 Secret 提交 null 保留已有密钥，撤销绑定使用受保护接口", async () => {
    // FormData 仅替换浏览器表单读取边界，验证实际传给 HTTP 客户端的配置。
    vi.stubGlobal("FormData", class { get(key: string) { return ({ enabled: "on", bot_id: "bot", secret: "" } as Record<string, string>)[key] ?? null; } });
    act(() => { renderer = create(<WeComSettings state={state} busy={false} close={() => {}} />); });
    await act(async () => { await renderer!.root.findAllByType("form")[0].props.onSubmit({ preventDefault() {}, currentTarget: {} }); });
    expect(request).toHaveBeenCalledWith("/api/wecom", "PUT", { enabled: true, bot_id: "bot", secret: null });
    const remove = renderer!.root.findAllByType("button").find((button) => button.children.includes("解除绑定"))!;
    await act(async () => { await remove.props.onClick(); });
    expect(request).toHaveBeenCalledWith("/api/wecom/bindings/binding", "DELETE");
  });
});
