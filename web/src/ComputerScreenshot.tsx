import { useEffect, useState } from "react";
import { download, fetchFile } from "./api";
import type { ChatEvent } from "./state";

interface Props {
  event: ChatEvent;
  disabled: boolean;
  perform: (action: () => Promise<unknown>) => Promise<void>;
}

/** 用认证请求读取最终截图，再展示 Blob URL，访问令牌不会进入图片地址。 */
export default function ComputerScreenshot({ event, disabled, perform }: Props) {
  const [source, setSource] = useState("");
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  const path = event.path!;

  useEffect(() => {
    const controller = new AbortController();
    let disposed = false;
    let objectUrl = "";
    setSource(""); setFailed(false);
    void fetchFile(path, controller.signal).then((blob) => {
      if (disposed) return;
      objectUrl = URL.createObjectURL(blob);
      setSource(objectUrl);
    }).catch(() => { if (!disposed) setFailed(true); });
    return () => {
      // 切换会话后取消请求并释放图片，避免旧图片覆盖新会话或持续占用手机内存。
      disposed = true;
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [path, attempt]);

  return <article className="card computer-result">
    <div className="screenshot-heading"><strong>电脑操作结果</strong><span className="muted">最终截图</span></div>
    <p className="muted">本次任务完成后的最后一张电脑截图，点击图片可查看大图。</p>
    {failed ? <div className="screenshot-placeholder" role="status">
      <p>截图加载失败，请检查连接后重试。</p>
      <button disabled={disabled} onClick={() => retry((value) => value + 1)}>重新加载截图</button>
    </div> : source ? <a className="screenshot-preview" href={source} target="_blank" rel="noopener noreferrer" aria-label="查看电脑操作结果大图">
      <img src={source} alt="电脑操作完成后的最终截图" width={event.width} height={event.height} onError={() => setFailed(true)} />
    </a> : <div className="screenshot-placeholder" role="status" style={event.width && event.height ? { aspectRatio: `${event.width} / ${event.height}` } : undefined}>正在加载电脑截图…</div>}
    <div className="actions">
      {source && !failed && <a className="screenshot-open" href={source} target="_blank" rel="noopener noreferrer">查看大图</a>}
      <button disabled={disabled} onClick={() => void perform(() => download(path))}>下载截图</button>
    </div>
  </article>;
}
