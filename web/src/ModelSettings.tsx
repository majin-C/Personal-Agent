import { useState, type FormEvent } from "react";
import { request } from "./api";
import type { Settings } from "./state";

/** 模型接入表单：三项参数一起保存，聊天和电脑操作使用后台返回的同一份配置。 */
export default function ModelSettings({ settings, busy, close }: { settings: Settings; busy: boolean; close: () => void }) {
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const save = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    setSaving(true);
    try {
      // 密钥不回填浏览器；留空传 null 保留后台密钥，勾选清除才提交空字符串。
      await request("/api/model", "PUT", {
        model: String(data.get("model") || "").trim(),
        base_url: String(data.get("base_url") || "").trim(),
        api_key: data.get("clear_key") ? "" : String(data.get("api_key") || "").trim() || null,
      });
      close();
    } catch (cause) { setError(String(cause instanceof Error ? cause.message : cause)); }
    finally { setSaving(false); }
  };

  return <div className="backdrop"><section className="dialog" role="dialog" aria-modal="true" aria-labelledby="model-title"><h2 id="model-title">模型设置</h2><form onSubmit={(event) => void save(event)}>
    {/* 表单可编辑模型与基础地址；不拼接服务商地址，不对失败请求切换模型。 */}
    <label>API 地址<input name="base_url" type="url" defaultValue={settings.base_url} placeholder="https://服务地址/v1" maxLength={2048} required disabled={busy || saving} /></label>
    <label>模型名称<input name="model" defaultValue={settings.model} placeholder="服务商提供的模型名称" maxLength={256} required disabled={busy || saving} /></label>
    <label>API Key<input name="api_key" type="password" autoComplete="new-password" placeholder="留空保持当前密钥" maxLength={4096} disabled={busy || saving} /></label>
    <label className="hands"><input name="clear_key" type="checkbox" disabled={busy || saving} />清除已保存的密钥</label>
    <p className="muted">填写 OpenAI 兼容接口的基础地址。执行任务需要模型支持工具调用，电脑操作还需要支持图片。密钥加密保存在电脑后台，不会返回网页。</p>
    {busy && <p className="muted">请先停止正在执行的任务，再修改模型设置。</p>}
    {error && <p role="alert" className="error">{error}</p>}
    <div className="actions"><button type="button" onClick={close}>取消</button><button disabled={busy || saving}>{saving ? "保存中…" : "保存"}</button></div>
  </form></section></div>;
}
