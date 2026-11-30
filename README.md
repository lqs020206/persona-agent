# Persona Agent · 本地常驻个人军师

基于 **Anthropic《Building Always-On Agents》**、***Always-On Agents Survey*** 与 ***PGMem***（Tightly Coupled Persona-Memory Graph）设计的**零第三方依赖、纯本地运行**的个人常驻军师系统。

## 核心特性

- **Always-On 五大原语（SQLite 持久化）**
  - **Event Inbox**：幂等去重、按 scope 加锁的事件队列（`pending → leased → done`）。
  - **Timers**：Agent 自唤醒定时器，到期自动回流 Inbox。
  - **PGMem 数字化档案**：按 `habit（生活习惯）`、`knowledge（知识方法）`、`honor（荣誉里程碑）`、`goal（目标愿景）` 沉淀个人画像，记录 `SUPPORT` / `SHIFT_TO` 证据边，支持**版本演化与一键回滚**。
  - **Permissions（L3 延迟审批）**：高风险操作自动挂起，用户在本地审批中心批准后恢复执行。
  - **Outbox（克制输出）**：支持静默、免打扰时段降级为摘要（digest）以及高优即时通知。
- **身份锚点（`soul/SOUL.md`）**：核心人格与底层模型解耦，换模型不丢人设。
- **多模型后端**：支持 **`qodercli`（复用 Qoder 会员额度）**、**OpenAI 兼容 API** 与 **Mock 离线演示模式**。

---

## 快速启动（无需安装任何 Python 第三方包）

```powershell
cd C:\Users\user\.gemini\antigravity\scratch\persona-agent

# 1. 导入初始个人档案种子（可先编辑 soul/PROFILE_SEED.md）
python run.py ingest

# 2. 启动本地常驻后台 + Web 控制台
python run.py serve
```

浏览器打开 `http://127.0.0.1:8787` 即可使用。

---

## 如何接入你的 Qoder 一年会员？

Qoder 个人会员不提供通用 `/v1/chat/completions` REST API，但官方提供了 **`qodercli`** 命令行工具，登录会员账号后可直接共享你的会员算力，并通过 Headless 模式（`qodercli -p ... --output-format json`）被本系统自动调用。

### 配置步骤（Windows PowerShell）

```powershell
# 1. 全局安装 qodercli（使用 npm.cmd 可避开 PowerShell 脚本执行策略限制）
npm.cmd install -g @qoder-ai/qodercli

# 2. 浏览器登录你的 Qoder 会员账号
qodercli login

# 3. 复制配置模板并切换 provider 为 qodercli
Copy-Item config.example.json config.json
```

编辑 `config.json`，将 `"provider"` 改为 `"qodercli"`：

```json
{
  "provider": "qodercli"
}
```

重新运行 `python run.py serve` 即可由你的 Qoder 会员算力驱动整套常驻军师！

> 如果后续想切换为 DeepSeek / 通义千问 / OpenAI / 本地 Ollama，只需将 `"provider"` 改为 `"openai_compat"` 并配置 `base_url`、`model` 和对应的 API Key 环境变量。

---

## 运行测试

```powershell
python -m unittest discover -s tests -v
```
