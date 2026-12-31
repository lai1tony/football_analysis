# Football Analysis Windows 安装部署说明

从 GitHub 获取源码的新环境，请使用 [源码部署指南](DEPLOYMENT.md)。下面的安装包内容和携带历史数据库、配置的说明适用于私有安装包。

## 安装包内容

安装包包含当前项目代码、`data/football_data.db` 历史数据库、当前 `.env` 配置、Python 依赖清单、Node/Playwright 依赖清单、安装脚本和启动脚本。

注意：本包按你的要求包含当前 `.env`，其中可能有 LLM、AnySearch、搜索服务等 API Key。请只在受控环境中分发。

Public GitHub 仓库与私有安装包范围不同：GitHub 只发布源码、文档、脚本和 `.env.example` 占位模板，不包含真实 `.env`、SQLite 数据库、日志、虚拟环境、构建输出或安装器。需要带历史库和本地密钥的交付，请使用受控的私有安装包或 ZIP。

## 新环境前置要求

安装脚本会自动创建 Python 虚拟环境并安装依赖，但新机器需要先具备：

1. Windows 10/11 x64。
2. Python 3.10 或更高版本，并勾选 Add Python to PATH。
3. Node.js LTS，包含 npm。
4. 能访问 Python/npm/Playwright 下载源以及 500.com、odds.500.com、Flashscore、RotoWire、Transfermarkt、Understat 等数据源。

正常安装只安装 `requirements.txt` 中的 Web/采集运行依赖。若要在目标机执行独立 Football-Data 历史建库、特征、模型冻结或盲测，再额外运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
```

离线训练工件默认写入 `data\historical_training_artifacts\`，不属于 Web 启动必需内容，也不得替换或写入 `data\football_data.db`。当前 `2324`--`2526` 盲测已失败且被观察，不能因换机器或换工件目录就重新视为独立验证；研究模型仍禁止接入生产。

## 一键安装

如果使用 `FootballAnalysisSetup.exe`：运行安装器，保持勾选“Run dependency installer after copying files”。安装完成后会自动执行依赖安装并启动系统。

如果使用 zip 包：解压到目标目录，右键 PowerShell 进入目录，执行：

```powershell
powershell -ExecutionPolicy Bypass -File installer\install.ps1
```

安装完成后运行：

```bat
.\start_app.bat
```

浏览器访问：

```text
http://127.0.0.1:5050/
```

## Playwright / playwright_cli

项目使用 npm 包 `playwright` 和 `@playwright/cli`。安装脚本会执行：

```powershell
npm install
npx playwright install chromium
```

如果新环境网络不能下载 Chromium，可以先在能联网环境中安装好 Playwright 浏览器缓存，或设置企业 npm/Playwright 下载镜像后重跑安装脚本。

## AnySearch / LLM / 外部搜索

项目通过 `.env` 中的配置调用外部能力。安装包已按要求携带当前 `.env`。如果新环境需要替换密钥，编辑安装目录下的 `.env`，然后重启 `start_app.bat`。

常见配置包括 OpenAI-compatible LLM、AnySearch/collection API、Tavily 或其它搜索入口。具体键名可参考 `.env.example`。

## 数据库

当前历史数据库位于：

```text
data\football_data.db
```

私有安装包已携带当前数据库。备份前停止网页服务及后台写入脚本，按 [源码部署指南](DEPLOYMENT.md) 的 SQLite 备份和迁移步骤操作。系统启动后会继续在该 SQLite 文件中写入新采集、新预测和反馈。

## 常用操作

启动系统：运行 `start_app.bat`。

停止系统：关闭启动窗口，或运行 `stop_app_port.bat` 释放 5050 端口。

检查依赖：

```powershell
.\.venv\Scripts\python.exe data\check_runtime.py
```

重新安装依赖：

```powershell
powershell -ExecutionPolicy Bypass -File installer\install.ps1
```

## 故障排查

如果提示找不到 Python：安装 Python 3.10+ 并加入 PATH，或者执行 `installer\install.ps1 -PythonCommand "C:\Path\To\python.exe"`。

如果提示找不到 Node/npm：安装 Node.js LTS 后重新打开 PowerShell。

如果 Playwright 下载失败：检查网络、代理、npm 源，或设置 `PLAYWRIGHT_DOWNLOAD_HOST` 后重新执行安装脚本。

如果 SQLite 显示只读或 locked：停止重复服务和后台写入脚本，备份当前实际使用的数据库，再排查锁定及恢复库状态。不要直接删除 `data\football_data.db-journal`，它可能包含待恢复的数据。

