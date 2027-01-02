# 从 GitHub 部署项目（Windows）

本指南适用于 Windows 10/11 上的源码部署。当前应用是 `data/` 下的 Python + Flask + SQLite 系统，入口为 `data/app.py`，默认地址为 `http://127.0.0.1:5050/`。

GitHub 提供源码、脚本、文档和 `.env.example`，不提供实际数据库、API 密钥、虚拟环境或安装器 EXE。新环境可以自动建库；需要延续旧数据时，先按本文的数据迁移步骤处理。

## 1. 准备环境

- 安装 Git；也可以从 GitHub 下载 `main` 分支的 ZIP。
- 安装 Python 3.10 或以上版本，推荐 3.12，并加入 PATH。
- 安装包含 npm 的 Node.js LTS。Node/npm 用于 Playwright 浏览器采集依赖。
- 使用可写的项目目录，确保能访问 Python/npm/Playwright 下载源、500.com 和所配置的模型接口。

安装 Python 或 Node 后，重新打开 PowerShell，再检查：

```powershell
git --version
py -3.12 --version
node --version
npm --version
```

`py -3.12` 是推荐版本的检查示例；没有 Python launcher 时，可以使用实际可用的 `python --version`。安装脚本会查找可用的 Python 3.10+。

## 2. 获取源码

在准备存放项目的目录打开 PowerShell：

```powershell
git clone --branch main https://github.com/lai1tony/football_analysis.git
Set-Location football_analysis
```

如果使用 ZIP，解压后进入同时包含 `start_app.bat`、`requirements.txt` 和 `installer` 的目录。后续命令均从这个项目根目录执行。

## 3. 安装依赖

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\installer\install.ps1
```

安装脚本会创建 `.venv`，安装 `requirements.txt` 中的 Python 依赖，执行 `npm install`，下载 Playwright Chromium，然后检查运行环境和 Python 语法。它不会自动生成 `.env`、下载历史数据库或启动网页服务。

如果自动寻找 Python 失败，可以指定本机已安装的版本：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\installer\install.ps1 -PythonCommand 'py -3.12'
```

`-PythonCommand` 也可使用不含空格的实际 Python 可执行文件路径。安装脚本会按空白拆分该参数；路径含空格时，使用自动查找或下面的手工安装方式，在 PowerShell 中用 `&` 和引号调用解释器。正常网页运行不需要 `requirements-training.txt`；该文件只用于独立的离线研究工具。

### 手工安装

需要分步排查安装问题时，可按以下顺序执行；`py -3.12` 可替换为本机可用的 Python 3.10+：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm install
npx playwright install chromium
.\.venv\Scripts\python.exe data\check_runtime.py
```

这里的 npm 依赖用于浏览器采集，网页本身由 Flask 提供；没有 `npm run dev` 或 Next.js 启动步骤。

## 4. 配置模型和采集接口

准备本地配置文件；已有 `.env` 时保留它：

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
notepad .env
```

启动页面和同步赛事不要求先配置模型密钥。采集摘要复核与独立预测分别使用两组接口，完整使用时应分别配置，也可以启动后在“系统配置”页面填写：

| 用途 | 配置项 | 填写内容 |
| --- | --- | --- |
| 采集摘要复核 | `OPENAI_BASE_URL` | 摘要模型的 OpenAI-compatible 接口地址 |
| 采集摘要复核 | `OPENAI_API_KEY` | 摘要服务的 API 密钥 |
| 采集摘要复核 | `OPENAI_MODEL_RESEARCH` | 摘要服务中可用的模型名称 |
| 独立复核预测 | `COLLECTION_BASE_URL` | 预测模型的 OpenAI-compatible 接口地址 |
| 独立复核预测 | `COLLECTION_APIKEY` | 预测服务的 API 密钥 |
| 独立复核预测 | `COLLECTION_MODEL` | 预测服务中可用的模型名称 |
| 独立复核预测 | `COLLECTION_REVIEW_MAX_TOKENS` | 首次请求的生成上限，范围 256–4096，默认 900 |
| 独立复核预测 | `COLLECTION_REVIEW_REASONING_EFFORT` | 思考预算：`low`、`medium`、`high`、`xhigh`，默认 `xhigh` |
| 独立复核预测 | `LLM_REVIEW_ENABLED` | 设为 `true`，或在配置页勾选“启用复核模型独立预测” |

两组可以使用同一服务或不同模型，但仍需分别填齐。模板中的地址、模型名和密钥均为占位值。已有旧版 `.env` 时，按表补齐缺项即可，不要用模板覆盖原配置。

以下内容只是格式示例，必须换成实际服务信息：

```ini
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_API_KEY=replace-with-your-summary-key
OPENAI_MODEL_RESEARCH=your-summary-model
COLLECTION_BASE_URL=https://your-provider.example/v1
COLLECTION_APIKEY=replace-with-your-review-key
COLLECTION_MODEL=your-enabled-model
LLM_REVIEW_ENABLED=true
FOOTBALL_SCRAPER_BACKEND=requests
```

`.env` 使用 UTF-8 和逐行 `KEY=value` 格式。值外不要加引号，也不要在值末尾追加注释；当前解析器不会移除它们。启动时 `.env` 中的同名配置会覆盖进程环境变量。

其他搜索及补采配置可参照配置页和 `.env.example`。没有可用接口或外部来源未命中时，采集/预测可能显示缺失或失败，需要按页面给出的原因排查。

## 5. 启动与验收

```powershell
.\start_app.bat
```

启动脚本使用项目的 `.venv\Scripts\python.exe`，打开浏览器并运行 Flask。保持启动窗口打开；退出服务可以在该窗口按 Ctrl+C，或从项目根目录执行：

```powershell
.\stop_app.bat
```

也可以直接使用虚拟环境启动：

```powershell
.\.venv\Scripts\python.exe data\app.py
```

打开 `http://127.0.0.1:5050/`，按顺序验收：

1. 页面可以打开，顶部能看到 `Ver...` 源码版本号。
2. 首次启动后，项目内存在 `data\football_data.db`。应用会自动创建所需表结构，无需手工执行建表 SQL。
3. 首次打开空库首页时，程序会尝试同步当前赛事。若网络不可用，数据库仍可创建，但赛事列表需要在恢复连接后再同步。
4. 打开“系统配置”（`http://127.0.0.1:5050/config`），分别填写摘要模型和复核模型，启用独立预测并保存，执行“测试摘要模型连通性”和“测试复核模型”。
5. 先选一场赛事验证采集和预测，再执行当前期批量操作。
6. 有完场赛果且有可结算预测后，再执行“同步赛果并结算当前期”。缺少赛果或预测时仍可能未结算；采集异常场次不会进入未结算复查清单。

运行环境检查命令：

```powershell
.\.venv\Scripts\python.exe data\check_runtime.py
```

该检查只验证运行环境；接口测试、采集和预测需要实际访问相应服务。

## 6. 数据库与历史数据迁移

新建数据库只创建当前应用的数据结构，不会恢复其他机器上的赛事、采集、预测、结算反馈或学习记录。它们需要单独迁移。

主要本地文件：

| 路径 | 用途 |
| --- | --- |
| `data/football_data.db` | 通常使用的业务数据库 |
| `.env` | 本机接口及密钥配置 |
| `data/backups/` | 可用于保存本地数据库备份，Git 已忽略此目录 |
| `data/historical_training_artifacts/` | 可选离线研究工件，不随业务数据库自动重建 |

### 备份旧环境

停止网页服务及仍在运行的采集、预测、结算脚本。然后从旧环境项目根目录，用 SQLite 备份接口生成一致的备份：

```powershell
@'
from datetime import datetime
from pathlib import Path
import sqlite3

directory = Path('data/backups')
directory.mkdir(parents=True, exist_ok=True)
target = directory / ('football_data_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.db')
source = sqlite3.connect('file:data/football_data.db?mode=ro', uri=True)
destination = sqlite3.connect(str(target))
source.backup(destination)
destination.close()
source.close()
print(target.resolve())
'@ | .\.venv\Scripts\python.exe -
```

如果页面提示当前实际使用的是恢复库 `data/football_data_live.db`，应把上面源路径改为该恢复库，备份当前实际使用的数据。

### 放入新环境

1. 在新环境获取源码、安装依赖，并停止新环境服务。
2. 如果新环境已经有业务数据，先按上面的步骤备份目标数据库。
3. 通过私有渠道把旧环境的数据库备份传到新机器，放到新项目的 `data\football_data.db`。例如，把下面源路径替换为实际备份路径：

   ```powershell
   Copy-Item -LiteralPath 'D:\private-backup\football_data.db' -Destination .\data\football_data.db
   ```

4. 在新环境重新配置 `.env`，或通过私有渠道迁移旧配置并核对接口是否仍可用。
5. 运行 `start_app.bat`，核对期号、赛事和已保存的预测/反馈。启动初始化会补齐缺少的表与字段，并执行当前代码的最新记录清理规则。

实际数据库、备份、密钥和日志保持在本地或私有存储中，不提交到公开 GitHub。

## 7. 更新到 GitHub 最新版本

以下流程适用于用 Git clone 获取的项目：

1. 停止服务，并备份数据库和本地配置。
2. 在项目根目录拉取 `main`：

   ```powershell
   git pull --ff-only origin main
   ```

3. 如果 `requirements.txt` 或 Node 依赖发生变化，重新运行 `installer\install.ps1`。
4. 运行 `start_app.bat`，核对页面版本和本地数据。

GitHub 源码更新不携带实际 `.env` 或数据库，因此它们不会由普通源码更新替换。本地源码有修改而无法快进更新时，先处理这些修改再更新。

ZIP 部署没有 Git 更新记录；升级时使用新的源码目录，并按数据迁移步骤放入已有数据库及本地配置。

## 8. 常见问题

| 现象 | 排查方式 |
| --- | --- |
| 找不到 Python，或 `python` 打开 Microsoft Store | 检查 Python 安装和 PATH；使用 `-PythonCommand 'py -3.12'` 或实际可用的 Python 路径安装 |
| 找不到 Node/npm | 安装 Node.js LTS 后重新打开 PowerShell |
| pip/npm/Chromium 下载失败 | 检查到相应下载源的连接，恢复后重跑安装脚本 |
| 页面打不开或仍显示旧版本 | 确认地址、项目目录和版本；关闭本项目旧服务后重启，检查 5050 是否被占用 |
| 采集摘要或预测接口失败 | 摘要复核检查 `OPENAI_*`，独立预测检查 `COLLECTION_*` 及启用开关；分别测试地址、密钥、模型权限和 JSON 返回能力 |
| 新环境没有历史赛事和反馈 | 新库不会恢复旧数据；按本文迁移数据库备份 |
| SQLite 提示 locked/只读 | 停止重复服务和后台脚本，备份后排查；不要通过删除业务数据库解决锁定 |

应用支持 `FOOTBALL_APP_PORT` 配置，但 `start_app.bat` 的端口及浏览器地址固定为 5050。自定义端口时可直接运行 Python，并访问实际端口；使用启动脚本则需同步其 `PORT` 和 `APP_URL`。

当前启动方式默认只监听本机 `127.0.0.1`，仓库没有现成的云服务器、容器或外网服务部署脚本。跨机器访问需要另行配置服务运行方式和访问控制。

更多页面操作见 [使用说明](USAGE.md)，更多维护命令见 [安装与维护手册](../SETUP_GUIDE.md)。私有安装包的范围和流程见 [Windows 安装包说明](INSTALL_WINDOWS.md)。
