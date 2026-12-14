import { afterEach, expect, it, vi } from "vitest";
import { fetchFile, setToken } from "./api";

afterEach(() => vi.unstubAllGlobals());

it("截图请求在请求头携带令牌，文件地址只包含编码后的工作区路径", async () => {
  const blob = new Blob(["image"], { type: "image/png" });
  const fetch = vi.fn().mockResolvedValue({ ok: true, blob: async () => blob });
  vi.stubGlobal("fetch", fetch);
  setToken("test-access-token");
  const controller = new AbortController();
  expect(await fetchFile("computer-results/最后截图.png", controller.signal)).toBe(blob);
  expect(fetch).toHaveBeenCalledWith(`/api/files/computer-results/${encodeURIComponent("最后截图.png")}`, {
    headers: { Authorization: "Bearer test-access-token" }, signal: controller.signal,
  });
});
