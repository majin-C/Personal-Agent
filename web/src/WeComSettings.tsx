import { useState, type FormEvent } from "react";
import { request } from "./api";
import type { WeComState } from "./state";

interface Props { state: WeComState; busy: boolean; close: () => void }

/** 配置凭据与确认配对分开操作；所有请求沿用网页 Bearer 认证，Secret 只提交不回显。 */
export default function WeComSettings({ state, busy, close }: Props) {
  const [saving, setSaving] = useState(false);
  const [pairing, setPairing] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [code, setCode] = useState("");
  const [notify, setNotify] = useState(true);
  const states: Record<string, string> = { off: "未启用", unconfigured: "未配置", connecting: "连接中", connected: "已连接", error: "连接失败" };

  const save = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault(); const data = new FormData(event.currentTarget); setSaving(true);
    try {
      await request("/api/wecom", "PUT", {
        enabled: data.get("enabled") === "on", bot_id: String(data.get("bot_id") || "").trim(),
        secret: data.get("clear_secret") ? "" : String(data.get("secret") || "").trim() || null,
      });
      setError(""); setMessage("配置已保存，请查看连接状态。");
    } catch (cause) { setError(String(cause instanceof Error ? cause.message : cause)); }
    finally { setSaving(false); }
  };
  const pair = async (event: FormEvent) => {
    event.preventDefault(); setPairing(true);
    try {
      await request("/api/wecom/pair", "POST", { code, notify });
      setCode(""); setError(""); setMessage("配对成功，请回企业微信重新发送任务。");
    } catch (cause) { setError(String(cause instanceof Error ? cause.message : cause)); }
    finally { setPairing(false); }
  };
  const remove = async (id: string) => {
    try {
      await request(`/api/wecom/bindings/${id}`, "DELETE");
      setError(""); setMessage("绑定已解除。");
    } catch (cause) { setError(String(cause instanceof Error ? cause.message : cause)); }
  };

  return <div className="backdrop"><section className="dialog wecom-dialog" role="dialog" aria-modal="true" aria-labelledby="wecom-title">
    <div className="screenshot-heading"><h2 id="wecom-title">企业微信</h2><button onClick={close}>关闭</button></div>
    <p role="status">连接状态：{states[state.state] || state.state}</p>
    {state.detail && <p className="muted">{state.detail}</p>}
    <p className="muted">在<a href="https://work.weixin.qq.com/wework_admin/frame#/aibot" target="_blank" rel="noopener noreferrer">企业微信管理后台</a>创建智能机器人，选择 API 模式和长连接，填写其 Bot ID 与 Secret。</p>
    <form onSubmit={(event) => void save(event)}>
      <label className="hands"><input name="enabled" type="checkbox" defaultChecked={state.enabled} />启用企业微信</label>
      <label>Bot ID<input name="bot_id" defaultValue={state.bot_id} autoComplete="off" /></label>
      <label>Secret<input name="secret" type="password" autoComplete="new-password" placeholder={state.secret_set ? "已保存，留空保持当前密钥" : "填写机器人 Secret"} /></label>
      <label className="hands"><input name="clear_secret" type="checkbox" />清除已保存的 Secret</label>
      <p className="muted">Secret 加密保存在电脑后台。更换机器人后需要重新配对。</p>
      {busy && <p className="muted">请先停止正在执行的任务，再保存机器人设置；配对仍可操作。</p>}
      <div className="actions"><button disabled={saving || busy}>{saving ? "保存中…" : "保存机器人设置"}</button></div>
    </form>
    <hr />
    <h3>配对手机会话</h3>
    <p className="muted">先在企业微信向机器人发一条消息，把收到的六位配对码填在这里。确认配对后，该发送者才可以控制电脑。</p>
    <form onSubmit={(event) => void pair(event)}>
      <label>配对码<input aria-label="企业微信配对码" inputMode="numeric" pattern="[0-9]{6}" maxLength={6} value={code} onChange={(event) => setCode(event.target.value)} placeholder="六位数字，有效期 10 分钟" required /></label>
      <label className="hands"><input type="checkbox" checked={notify} onChange={(event) => setNotify(event.target.checked)} />同时接收网页任务通知</label>
      <div className="actions"><button disabled={pairing || state.state !== "connected" || !/^[0-9]{6}$/.test(code)}>{pairing ? "配对中…" : "确认配对"}</button></div>
    </form>
    {state.bindings.length > 0 && <ul className="wecom-bindings">{state.bindings.map((binding) => <li key={binding.id}>
      <div><strong>用户：{binding.sender_id}</strong><p className="muted">会话：{binding.chat_id}</p>{state.notify_id === binding.id && <small>接收网页任务通知</small>}</div>
      <button onClick={() => void remove(binding.id)}>解除绑定</button>
    </li>)}</ul>}
    <p className="muted">直接发文字任务；回复“停止”取消任务，按审批通知回复“允许 编号”或“拒绝 编号”。回复“接收通知”可将当前会话设为通知接收处。解除绑定会停止该会话发起的任务，历史记录仍保留。</p>
    {message && <p role="status">{message}</p>}
    {error && <p role="alert" className="error">{error}</p>}
  </section></div>;
}
