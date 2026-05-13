# FDA Safety Lens — Quick Start

> 接收者从 zip 解压后的最快上手路径。**Linux / macOS / Windows 都覆盖**。

---

## 一句话定位

> FDA Safety Lens 是一个面向药品 / 食品 / 医疗器械公共安全数据的 multi-agent 系统：基于 LangGraph + reflection 自动检索 openFDA / PubMed / 临床试验登记，运行 PRR / ROR / IC 信号检测算法，由 writer + critic + fact-checker 三 agent 互相审查输出，最终生成可追溯的中英文调研报告。

---

## 总览

```text
解压 → 建虚拟环境 → 装依赖 → 编辑 .env 填 LLM API → 启动 → 浏览器打开 http://127.0.0.1:8000/
```

首次部署约 **5-8 分钟**（取决于 PyPI 下载速度），之后启动只要几秒。

---

## 1. Prerequisites

- **Python 3.12+** 已安装
  - 检查：命令行执行 `python --version`（macOS/Windows）或 `python3 --version`（Linux）
- **稳定的互联网**
  - 装包要从 PyPI 下载
  - 运行时要调 openFDA / PubMed / 你的 LLM provider
- **一个 OpenAI 兼容的 LLM API key**：Kimi、DeepSeek、SiliconFlow、智谱 GLM、阿里 Qwen、OpenAI 都行

如果系统没装 Python：

| 平台 | 安装命令 |
|---|---|
| Ubuntu / Debian | `sudo apt install python3 python3-venv python3-pip` |
| macOS | `brew install python@3.12` |
| Windows | [python.org](https://www.python.org/downloads/) 下载安装包，**务必勾选 "Add Python to PATH"** |

---

## 2. 解压

```bash
unzip FDA-Safety-Lens-release-*.zip
cd FDA-Safety-Lens
```

Windows 用资源管理器右键 "全部解压" 也行。解压后必须 `cd` 进入 `FDA-Safety-Lens/` 目录。

---

## 3. 建虚拟环境

`venv`（virtual environment）是 Python 的标准做法：在项目目录里创建一个独立的 Python 解释器副本 + 独立的包目录。这样装的 65 个包都放在 `.agent-env/` 里，**不会污染系统 Python**，删除整个目录就彻底卸载。

### Linux / macOS

```bash
python3 -m venv .agent-env
```

### Windows（cmd 或 PowerShell）

```cmd
python -m venv .agent-env
```

执行完会看到一个新的 `.agent-env/` 目录。

---

## 4. 装依赖

`backend/requirements.txt` 列了 11 个直接依赖，含间接依赖共约 65 个包、600MB。**装的具体是什么**：

| 包 | 用途 |
|---|---|
| `fastapi` + `uvicorn` | Web API 框架 + ASGI 启动器 |
| `pandas` + `matplotlib` | 数据清洗 + 服务端生成 PNG 图 |
| `pydantic` | 请求/响应校验 |
| `langgraph` | Agent 状态机框架（驱动 reflection 节点） |
| `langchain-openai` | 调用 LLM（Kimi / GLM / DeepSeek 都走这个） |
| `requests` + `ddgs` | HTTP 客户端 + DuckDuckGo 搜索 |
| `pytest` | 跑单元测试 |

### Linux / macOS

```bash
.agent-env/bin/python -m pip install --upgrade pip
.agent-env/bin/python -m pip install -r backend/requirements.txt
```

### Windows

```cmd
.agent-env\Scripts\python.exe -m pip install --upgrade pip
.agent-env\Scripts\python.exe -m pip install -r backend\requirements.txt
```

首次装包约 **2-5 分钟**。装完不会有显眼的"成功"提示，只要没看到红色 ERROR 就 OK，可以下一步。

国内网络慢可以加镜像（任选一项）：

```bash
# 清华
.agent-env/bin/python -m pip install -r backend/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 阿里
.agent-env/bin/python -m pip install -r backend/requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

---

## 5. 配置 LLM API key

复制模板：

```bash
# Linux / macOS
cp .env.example .env

# Windows
copy .env.example .env
```

用任意编辑器打开 `.env`：

```bash
# Linux / macOS
nano .env       # 或 vim / code

# Windows
notepad .env    # 或 VS Code
```

⚠️ **Windows 编辑 .env 注意编码**：记事本默认存 UTF-8 with BOM 会让 dotenv 解析失败。请用 **VS Code / Notepad++**，编码选 "UTF-8（不带 BOM）"。或用命令转换：

```cmd
powershell -Command "(Get-Content .env) | Set-Content -Encoding UTF8 .env"
```

### 最小可用配置（任选一家 LLM provider）

#### 选项 A：Kimi（月之暗面，国内稳）

```bash
OPENAI_API_KEY=sk-你的Kimi-key
OPENAI_BASE_URL=https://api.moonshot.cn/v1
OPENAI_MODEL=moonshot-v1-32k
```

#### 选项 B：DeepSeek 官方（便宜，国内直连）

```bash
OPENAI_API_KEY=sk-你的DeepSeek-key
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-chat
```

#### 选项 C：智谱 GLM

```bash
OPENAI_API_KEY=你的id.你的secret      # 注意智谱 key 是 id.secret 格式，整段都要复制
OPENAI_BASE_URL=https://open.bigmodel.cn/api/paas/v4
OPENAI_MODEL=glm-4-plus
```

#### 选项 D：硅基流动

```bash
OPENAI_API_KEY=sk-你的key
OPENAI_BASE_URL=https://api.siliconflow.cn/v1
OPENAI_MODEL=deepseek-ai/DeepSeek-V3
```

#### 选项 E：阿里云百炼（Qwen）

```bash
OPENAI_API_KEY=sk-你的key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_MODEL=qwen-plus
```

#### 选项 F：OpenAI 官方（境外，需代理）

```bash
OPENAI_API_KEY=sk-你的key
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4o-mini
```

### 可选但推荐

```bash
OPENFDA_API_KEY=             # https://open.fda.gov/apis/authentication/ 免费申请，提高 openFDA 速率上限
NCBI_EMAIL=you@example.com   # 让 PubMed 知道是谁在调，避免被限流
```

### 想跑 eval 对比？再加 3 行

```bash
EVAL_BASELINE_API_KEY=        # 第二个 LLM 的 key（可以和主 LLM 不同家，做 baseline 对比）
EVAL_BASELINE_BASE_URL=
EVAL_BASELINE_MODEL=
```

---

## 6. 启动

### Linux / macOS

```bash
cd backend
../.agent-env/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Windows

```cmd
cd backend
..\.agent-env\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

启动成功会看到：

```text
INFO:     Started server process [...]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

**浏览器打开 http://127.0.0.1:8000/**

按 `Ctrl+C` 停止服务。

### 验证 LLM 接通

新开一个终端：

```bash
# Linux / macOS
curl http://127.0.0.1:8000/api/health

# Windows (cmd)
curl http://127.0.0.1:8000/api/health
```

返回里看 `"llm_enabled": true` 即说明 .env 配的 LLM 接通正常。

---

## 7. 跑测试（可选，验证安装无问题）

### Linux / macOS

```bash
cd backend
../.agent-env/bin/python -m pytest -q
```

### Windows

```cmd
cd backend
..\.agent-env\Scripts\python.exe -m pytest -q
```

预期 **42 passed**。

---

## 8. 跑 eval（可选，需要第二个 LLM key）

### Linux / macOS

```bash
cd backend
# 先 smoke test 验证 EVAL_BASELINE_* 配置（约 30 秒）
../.agent-env/bin/python -m eval.run_eval --smoke --baselines plain_llm

# 全量跑（约 15-25 分钟）
../.agent-env/bin/python -m eval.run_eval
```

### Windows

```cmd
cd backend
..\.agent-env\Scripts\python.exe -m eval.run_eval --smoke --baselines plain_llm
..\.agent-env\Scripts\python.exe -m eval.run_eval
```

输出落在 `backend/eval/reports/eval_<timestamp>.{md,json}`，markdown 文件就是论文 / 答辩用的对比表。

---

## 9. 远程访问（SSH 转发）

如果服务跑在远程服务器，本地浏览器要看的话用端口转发：

```bash
# 本地终端，单跳
ssh -L 8000:127.0.0.1:8000 user@remote-host

# 多跳（先跳板再目标）
ssh -L 8000:127.0.0.1:8000 -J jumpuser@jump-host:port user@final-host
```

然后本地浏览器开 `http://127.0.0.1:8000/`。

---

## 10. 常见问题

### 10.1 `python3: command not found` (Linux)

系统没装 Python 3 或者 python3 不在 PATH 里：

```bash
sudo apt install python3 python3-venv python3-pip   # Ubuntu/Debian
sudo yum install python3 python3-pip                # CentOS/RHEL
```

### 10.2 `python: command not found` (macOS / Windows)

试 `python3` 替代 `python`，或检查安装时是否勾选了 "Add Python to PATH"（Windows 安装包选项）。

### 10.3 装包失败 / 很慢

国内换 PyPI 镜像（见第 4 步末尾）。

### 10.4 `Address already in use: port 8000`

8000 端口被占。改用别的端口（例如 8001）：

```bash
cd backend && ../.agent-env/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

或杀掉占用进程：

```bash
# Linux / macOS
lsof -i :8000 | awk 'NR==2 {print $2}' | xargs kill

# Windows (cmd)
netstat -ano | findstr :8000
taskkill /PID <上面看到的PID> /F
```

### 10.5 LLM 调用失败 / 超时

- 检查 `.env` 里 `OPENAI_BASE_URL` 是否正确（最常见错误：漏掉 `/v1` 后缀）
- 检查 LLM provider 控制台余额是否充足
- 国内访问 OpenAI 官方需要代理

### 10.6 openFDA 返回 HTTP 429（限流）

请求过频。在 `.env` 加 `OPENFDA_API_KEY`（[免费申请](https://open.fda.gov/apis/authentication/)）。

### 10.7 浏览器打不开 / 一直转圈

- 确认终端里 uvicorn 真的在跑（看到 `Application startup complete.`）
- 确认浏览器访问的是 `http://127.0.0.1:8000/` 不是 `https://`
- WSL / Docker 环境用 `hostname -I` 看实际 IP，浏览器换成 `http://<IP>:8000/`

---

## 11. 目录结构

```
FDA-Safety-Lens/
├── README.md            高层项目介绍
├── HANDOFF.md           完整交接文档（架构 + 路线图）
├── SETUP.md             阶段化改动日志（PRR / reflection / multi-agent / UI / eval）
├── QUICKSTART.md        本文件
├── .env.example         secrets 模板
├── .gitignore
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py              FastAPI 入口
│   │   ├── models.py            Pydantic 请求/响应模型
│   │   ├── agent/               LangGraph + reflection agents
│   │   ├── services/            openFDA / PubMed / signal_detector / fact_checker / report_critic / ...
│   │   └── static/index.html    Dashboard + 报告 UI
│   ├── tests/                   pytest（42 passed）
│   └── eval/                    Golden runs + metrics + baseline runners
├── frontend/                    旧 React 原型（仅存档，未在用）
├── evidence/raw/                每次 run 保存的 openFDA JSON（运行时填充，gitignored）
└── outputs/charts/              每次 run 生成的 matplotlib 图（运行时填充，gitignored）
```

---

## 12. Safety boundaries（重要）

本系统只解释公开监管数据，**不**做以下任何事：

- 提供医疗诊断
- 推荐用药 / 停药 / 换药 / 改剂量
- 把 openFDA / FAERS 报告数解释为发病率
- 从不良事件报告推断因果关系
- 给药物按安全性排名

每份生成的报告都包含数据局限性章节 + 非医疗建议提示。
