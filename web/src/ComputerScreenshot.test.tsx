import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, create, type ReactTestRenderer } from "react-test-renderer";
import ComputerScreenshot from "./ComputerScreenshot";
import { fetchFile } from "./api";

vi.mock("./api", () => ({ fetchFile: vi.fn(), download: vi.fn() }));
const event = { id: "screen", thread: "main", type: "computer_screenshot", path: "computer-results/final.png", width: 96, height: 54 };
const perform = async (action: () => Promise<unknown>) => { await action(); };
let renderer: ReactTestRenderer | undefined;

beforeEach(() => {
  vi.mocked(fetchFile).mockReset();
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:final-screen");
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
});
afterEach(() => {
  if (renderer) act(() => renderer!.unmount());
  renderer = undefined;
  vi.restoreAllMocks();
});

describe("电脑操作最终截图", () => {
  it("加载认证图片并展示可打开的大图，卸载后释放图片", async () => {
    vi.mocked(fetchFile).mockResolvedValue(new Blob(["image"], { type: "image/png" }));
    await act(async () => { renderer = create(<ComputerScreenshot event={event} disabled={false} perform={perform} />); });
    const picture = renderer!.root.findByType("img");
    expect(picture.props.src).toBe("blob:final-screen");
    expect(picture.props.width).toBe(96);
    expect(renderer!.root.findAllByType("a").every((link) => link.props.href === "blob:final-screen")).toBe(true);
    act(() => renderer!.unmount());
    renderer = undefined;
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:final-screen");
  });
  it("加载失败后可以重试", async () => {
    vi.mocked(fetchFile).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(new Blob(["image"]));
    await act(async () => { renderer = create(<ComputerScreenshot event={event} disabled={false} perform={perform} />); });
    const retry = renderer!.root.findAllByType("button").find((button) => button.children.includes("重新加载截图"))!;
    await act(async () => { retry.props.onClick(); });
    expect(fetchFile).toHaveBeenCalledTimes(2);
    expect(renderer!.root.findByType("img").props.src).toBe("blob:final-screen");
  });
  it("切换会话时取消图片请求，迟到的结果不会创建图片地址", async () => {
    let resolve!: (blob: Blob) => void;
    vi.mocked(fetchFile).mockReturnValue(new Promise<Blob>((done) => { resolve = done; }));
    await act(async () => { renderer = create(<ComputerScreenshot event={event} disabled={false} perform={perform} />); });
    const signal = vi.mocked(fetchFile).mock.calls[0][1]!;
    act(() => renderer!.unmount());
    renderer = undefined;
    await act(async () => { resolve(new Blob(["late image"])); });
    expect(signal.aborted).toBe(true);
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });
});
