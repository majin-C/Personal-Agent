import { useState } from "react";
import { request } from "./api";
import type { SchedulesState } from "./state";

const time = (value: string) => value ? new Date(value).toLocaleString("zh-CN", { hour12: false }) : "—";
const kindNames = { remind: "提醒", task: "定时执行", watch: "条件监听" };
const runNames: Record<string, string> = { running: "执行中", done: "已完成", baseline: "已建立基线", unchanged: "没有新变化", changed: "发现变化", blocked: "需要处理", failed: "执行失败", stopped: "已停止", interrupted: "执行中断" };

/** 日程统一由聊天创建；展示实际规则和记录。扫描周期由后台按秒传入，界面以分钟展示。 */
export default function Schedules({ state, close }: { state: SchedulesState; close: () => void }) {
  const [error, setError] = useState("");
  const [saving, setSaving] = useState("");
  const perform = async (id: string, path: string) => {
    setSaving(id);
    try { await request(path, "POST"); setError(""); }
    catch (cause) { setError(cause instanceof Error ? cause.message : String(cause)); }
    finally { setSaving(""); }
  };
  const repeat = (value: string) => {
    const interval = /^every ([0-9]+)(s|m|h|d)$/.exec(value);
    if (interval) return `每 ${interval[1]} ${({ s: "秒", m: "分钟", h: "小时", d: "天" } as Record<string, string>)[interval[2]]}`;
    return value.replace(/^daily /, "每天 ").replace(/^weekdays /, "工作日 ").replace(/^weekly /, "每周 ").replace(/^monthly /, "每月 ").replace(/\b(mon|tue|wed|thu|fri|sat|sun)\b/, (day) => ({ mon: "周一", tue: "周二", wed: "周三", thu: "周四", fri: "周五", sat: "周六", sun: "周日" } as Record<string, string>)[day]);
  };
  return <div className="backdrop"><section className="dialog schedules-dialog" role="dialog" aria-modal="true" aria-labelledby="schedules-title">
    <div className="screenshot-heading"><h2 id="schedules-title">后台日程表</h2><button onClick={close}>关闭</button></div>
    <p className="muted">在手机聊天中说清楚目标、检查频率或执行时间，Agent 会将任务加入这里。电脑后台每 {state.scan_seconds / 60} 分钟检查到期安排，浏览器可以关闭。</p>
    <p className="muted">例如：“每 5 分钟检查这个仓库的新 Issue、PR 和版本，有新增才把标题与链接发给我。”</p>
    <p className="muted">任务执行和条件检查会调用模型及工具；电脑忙时等待，不并行操作。监听状态会保存，首次新增类检查建立基线，无变化时不通知。</p>
    <p>待发送通知：{state.pending_notifications} 条</p>
    {state.delivery_error && <p className="error" role="status">{state.delivery_error}</p>}
    {!state.items.length && <p>暂无日程。请在聊天中安排任务，工具保存成功后会显示在这里。</p>}
    <ul className="schedule-list">{state.items.map((item) => <li key={item.id}>
      <div className="schedule-title"><strong>{kindNames[item.kind]}</strong><span>{item.status === "active" ? "已安排" : item.status === "cancelled" ? "已取消" : "已结束"}</span></div>
      <p>{item.text}</p>
      <p className="muted">{item.repeat ? repeat(item.repeat) : "一次执行"} · 已执行 {item.fired} 次<br />下次执行：{time(item.next_at)}</p>
      {item.last_run && <details><summary>最近一次：{runNames[item.last_run.state] || item.last_run.state} · {time(item.last_run.started_at)}</summary><p>{item.last_run.summary || "正在执行，请在对应会话查看过程。"}</p></details>}
      <div className="actions">
        {item.last_run?.state === "running" && <button disabled={saving === item.id} onClick={() => void perform(item.id, `/api/threads/${item.thread}/stop`)}>停止本轮</button>}
        {item.status === "active" && <button disabled={saving === item.id} onClick={() => void perform(item.id, `/api/schedules/${item.id}/cancel`)}>取消日程</button>}
      </div>
    </li>)}</ul>
    <p className="muted">停止本轮不会取消后续安排；取消日程会停止该日程正在执行的一轮。关机期间错过的重复轮次合并处理，不逐次补跑。</p>
    {error && <p className="error" role="alert">{error}</p>}
  </section></div>;
}
