# 局域网接口

启动时分别展示“本机访问链接”和“局域网访问链接”。默认 `0.0.0.0` 监听下，本机链接
固定使用 `127.0.0.1`；Windows 局域网地址来自已连接物理网卡的 Preferred 地址，排除
虚拟网卡及链路本地地址。IPv6 通配监听使用 `::1` 和同族网卡地址。指定监听地址时只
展示该地址；二维码仅编码网络入口，不能编码回环地址。令牌继续放在 URL 片段中。

除 `/api/health` 与网页静态资源外，HTTP 请求使用 `Authorization: Bearer <token>`。令牌从后台启动链接取得，不能放入 API 查询参数。

| 接口 | 用途 |
|---|---|
| `GET /api/health` | 后台是否已启动 |
| `GET /api/state` | 模型状态、会话和事件快照，不包含密钥 |
| `POST /api/threads` | 新建会话，正文 `{title}` |
| `POST /api/threads/{id}/send` | 提交任务或回答追问，正文 `{text, language}` |
| `POST /api/threads/{id}/stop` | 停止会话任务 |
| `GET /api/traces/{trace_id}` | 获取完整脱敏评测记录，执行中返回 202 |
| `POST /api/approvals/{id}` | 审批，正文 `{approved, scope}` |
| `POST /api/holds/{id}/done` | 完成用户接管并继续 |
| `PUT /api/model` | 保存 `{model, base_url, api_key}`；模型与地址必填，密钥可省略或传 null 保留 |
| `PUT /api/hands` | 开关电脑操作，正文 `{enabled}` |
| `GET /api/schedules` | 后台日程、最近执行记录、扫描周期和待发送通知 |
| `POST /api/schedules/{id}/cancel` | 取消后续安排，并停止该日程正在执行的轮次 |
| `GET /api/wecom` | 机器人连接状态与绑定列表，不含 Secret |
| `PUT /api/wecom` | 保存 `{enabled, bot_id, secret}`；null 保留密钥，空字符串清除 |
| `POST /api/wecom/pair` | 确认 `{code, notify}` 配对，notify 决定是否接收网页任务通知 |
| `DELETE /api/wecom/bindings/{id}` | 撤销绑定，停止该绑定发起的任务，保留历史 |
| `GET /api/files/{path}` | 下载工作区内文件，越界路径和数据目录不可下载 |

普通任务的 send 响应包含本轮 trace_id；回答当前追问继续属于原任务。Trace 导出接口沿用
Bearer 鉴权，只接受合法任务标识：200 为已结束快照，202 为执行中，404 为不存在。
快照记录真实执行状态，取消或失败可以没有回答；不会为了满足评测格式生成占位回答。

任务预算或循环中止会在最终消息说明原因，关闭未决审批和追问，保留会话以便继续。
Trace 分别记录 budget_exceeded 和 loop_detected，不将中止解释为任务完成；额度明细见
metadata.task_budget。审批的显式 ask 在 auto 下仍生效，未知外发目的地及危险警告仅支持 once。
详细阈值和配置见 [runtime-safety.md](runtime-safety.md)。

`WS /ws` 建立后十秒内发送 `{type:"auth", token:"..."}`。鉴权成功才发送 `hello` 快照，之后接收 `event`、`update`、`status`、`thread`、`stream_start`、`delta` 和 `stream_end`。断线重连重新鉴权并获取完整快照。若客户端积压超过队列容量，服务端以 1013 关闭该连接，网页重连后用新快照恢复状态。

模型设置的 `api_key: null` 保留原密钥，空字符串清除密钥。模型名称和 HTTP(S) 基础地址可编辑，地址不接受内嵌账号、密码或查询参数。三项配置共同决定 ready；保存后聊天与电脑操作一起切换，重启后保留。执行任务期间拒绝替换模型；同一电脑存在任务时拒绝启动另一个任务。

文件下载始终鉴权并限制在工作区内；网页通过 fetch 下载，不生成带令牌的文件 URL。

电脑工具任务正常结束后，WebSocket 广播 `event`，其中事件 `type` 为 `computer_screenshot`，包含工作区相对 `path`、图片 `width` 和 `height`。仅发送最后一张电脑截图；图片复制到 `workspace/computer-results/` 独立保存，事件随会话持久化。网页通过已有 `GET /api/files/{path}` 携带 Bearer 令牌获取图片 Blob，预览和大图地址不包含令牌。

模型名称与地址由后台固定。`api_key: null` 保持当前密钥，空字符串清除，清除后 `ready` 为 false。修改密钥会关闭聊天与电脑操作器的旧客户端；任务执行期间拒绝修改。

`hello` 快照带 `wecom` 对象；连接状态和绑定变化广播 `{kind:"wecom", wecom:{...}}`。其中包含 enabled、bot_id、secret_set、state、detail、bindings、notify_id，不含 Secret。连接在后台建立，保存接口成功不代表平台认证成功，以后续状态为准。任务执行时拒绝修改机器人配置。

配对码只能通过企业微信取得，有效期 10 分钟，由持有网页令牌的用户确认。平台任务和网页任务走同一个 MuseService；审批按编号路由到曾收到该审批的已绑定会话，回复只允许 once 范围。网页追问可在已选企业微信通知会话回答。停止命令只取消发往该绑定的当前任务。通知异常通过连接状态展示，不覆盖会话中的真实执行结果。

`hello` 快照包含 `schedules`，之后日程变化广播 `{kind:"schedules", schedules:{items, scan_seconds, last_scan, pending_notifications, delivery_error}}`。items 包含原提醒字段及最近的 last_run；kind 为 remind/task/watch。日程由聊天中原生 reminders 工具创建，HTTP 不另设与模型并行的创建规则。线程元数据的 background 为当前执行的日程编号，空字符串表示普通任务。

后台每分钟扫描日程，到期后使用同一会话和权限链执行；停止本轮仍使用原有线程 stop 接口。条件监听必须提交 finish_check 结构化结果及下一轮检查点，baseline/unchanged 不通知，changed/blocked 通知。普通任务即时通知与日程持久通知分开处理，避免一次结果发送两次。


## 长期记忆的逐条确认

Agent调用remember时，现有question事件展示完整待写入正文；替换时同时展示旧正文。客户端仍通过原有`/api/threads/{thread_id}/send`提交回答，不增加HTTP接口。

只有对当前草稿的明确同意才能执行写入。修改意见本身不会写入原草稿；Agent据此生成新稿后再次触发question。拒绝、过期或停止不会新增/改写记忆；停止仍由原服务关闭未决追问卡片。

当最终回答采用本轮提供的长期记忆时，最终assistant正文会附上对应记忆的完整正文，不显示内部编号。编号和真实正文只在Trace的used_memory_ids/used_memories中保留，便于核验。模型明确声明未使用记忆时不附加来源，不把全部召回项自动展示为使用项。
