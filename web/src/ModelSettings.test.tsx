import { afterEach, describe, expect, it, vi } from "vitest";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import ModelSettings from "./ModelSettings";
import { request } from "./api";
import type { Settings } from "./state";

vi.mock("./api", () => ({ request: vi.fn() }));
const settings: Settings = { name: "nanoMuse", model: "custom-chat", base_url: "https://model.example/v1", ready: true, hands: false, workspace: "workspace", version: "1" };
let renderer: ReactTestRenderer | undefined;
afterEach(() => { if (renderer) act(() => renderer!.unmount()); renderer = undefined; vi.unstubAllGlobals(); vi.mocked(request).mockReset(); });

describe("可编辑模型接入配置", () => {
  it("提交填写的模型和地址，空白密钥保留后台值且不回显", async () => {
    // 替换表单读取边界，检查实际 HTTP 参数，避免测试只验证输入框是否出现。
    vi.stubGlobal("FormData", class { get(key: string) { return ({ model: " other-chat ", base_url: " http://localhost:8000/v1 ", api_key: "" } as Record<string, string>)[key] ?? null; } });
    vi.mocked(request).mockResolvedValue({});
    const close = vi.fn();
    act(() => { renderer = create(<ModelSettings settings={settings} busy={false} close={close} />); });
    expect(renderer!.root.findByProps({ name: "model" }).props.readOnly).toBeUndefined();
    expect(renderer!.root.findByProps({ name: "base_url" }).props.defaultValue).toBe(settings.base_url);
    expect(renderer!.root.findByProps({ name: "api_key" }).props.value).toBeUndefined();
    await act(async () => { await renderer!.root.findByType("form").props.onSubmit({ preventDefault() {}, currentTarget: {} }); });
    expect(request).toHaveBeenCalledWith("/api/model", "PUT", { model: "other-chat", base_url: "http://localhost:8000/v1", api_key: null });
    expect(close).toHaveBeenCalledOnce();
  });

  it("更换密钥或明确清除，并在忙碌时禁止保存", async () => {
    // 密钥清除必须由复选框显式触发，不能把“未填写”误当成删除。
    vi.stubGlobal("FormData", class { get(key: string) { return ({ model: "other", base_url: settings.base_url, api_key: "new-key", clear_key: "on" } as Record<string, string>)[key] ?? null; } });
    vi.mocked(request).mockResolvedValue({});
    act(() => { renderer = create(<ModelSettings settings={settings} busy={false} close={() => {}} />); });
    await act(async () => { await renderer!.root.findByType("form").props.onSubmit({ preventDefault() {}, currentTarget: {} }); });
    expect(request).toHaveBeenCalledWith("/api/model", "PUT", { model: "other", base_url: settings.base_url, api_key: "" });
    act(() => { renderer!.update(<ModelSettings settings={settings} busy={true} close={() => {}} />); });
    expect(renderer!.root.findByProps({ name: "model" }).props.disabled).toBe(true);
    expect(renderer!.root.findAllByType("button").find((button) => button.children.includes("保存"))!.props.disabled).toBe(true);
  });
});
