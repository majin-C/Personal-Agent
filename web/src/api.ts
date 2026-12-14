/** HTTP 请求统一使用 Bearer 令牌；下载也通过 fetch，令牌不出现在文件 URL 中。 */
let token = "";
export function setToken(value: string) { token = value; }
export async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method, headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : `请求失败：${response.status}`);
  }
  return response.json() as Promise<T>;
}
/** 图片预览和下载共用认证读取；页面切换后可用 AbortSignal 取消图片请求。 */
export async function fetchFile(path: string, signal?: AbortSignal): Promise<Blob> {
  const response = await fetch(`/api/files/${path.split("/").map(encodeURIComponent).join("/")}`, {
    headers: { Authorization: `Bearer ${token}` }, signal,
  });
  if (!response.ok) throw new Error("文件读取失败");
  return response.blob();
}
export async function download(path: string) {
  const url = URL.createObjectURL(await fetchFile(path));
  const anchor = document.createElement("a");
  anchor.href = url; anchor.download = path.split("/").pop() || "file"; anchor.click();
  // 浏览器接管下载后再释放对象 URL，避免立即释放导致下载中断。
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
