# 安装、运行与维护手册

本文档描述当前 Python + Flask + SQLite 原型的实际运行方式。

## 环境要求

- Windows 10/11。
- Python 3.10+，推荐 3.12。
- 核心依赖: `flask`、`requests`、`beautifulsoup4`。
- 可选依赖: Playwright CLI、AnySearch、numpy、onnxruntime 等补采或增强组件；离线历史训练另使用 `requirements-training.txt`。

## 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

只有需要构建独立 Football-Data 历史训练存储时，才安装额外研究依赖：

```powershell
python -m pip install -r requirements-training.txt
```

正常 Web 运行和安装器不会依赖这组较大的 pandas、PyArrow、scikit-learn 与 soccerdata 组件。

本仓库没有稳定的 npm/Next.js 前端运行入口。即使根目录存在 `package.json` 或 `.next` 残留，也不要把它当作当前主应用。

## 配置

`.env` 位于仓库根目录，由 `data/config_service.py` 读取和保存。Public GitHub 仓库不会提交真实 `.env`；新环境从 `.env.example` 复制一份到 `.env` 后填写本地密钥。Web 配置页为:

```text
http://127.0.0.1:5050/config
```

常用配置:

```ini
OPENAI_BASE_URL=https://your-openai-compatible-api/v1
OPENAI_API_KEY=sk-...
OPENAI_MODEL_RESEARCH=gpt-4o

COLLECTION_BASE_URL=https://your-openai-compatible-api/v1
COLLECTION_APIKEY=sk-...
COLLECTION_MODEL=gpt-4o-mini

LLM_REVIEW_ENABLED=true
FOOTBALL_SCRAPER_BACKEND=requests
```

核心 500.com 抓取默认使用 `requests`；单场采集会并发抓取 `shuju`、`ouzhi`、`touzhu`、`yazhi` 四个详情页，每个 worker 使用独立 requests session。切到 `FOOTBALL_SCRAPER_BACKEND=playwright-cli` 时批量抓取会退回串行路径，避免浏览器会话互相堵塞。分析字段补采使用统一策略 `主源/已有数据 -> playwright-cli -> anysearch`，搜索兜底会过滤搜索页 UI/导航噪声。阵容/伤停按 Flashscore、Transfermarkt、RotoWire 顺序兜底，命中可信具体数据后停止；Transfermarkt 只补伤停/停赛，不补预计首发。投注比优先用 500 列表页比例，缺失时依次解析 500 `touzhu` 三行概率表和必发交易比例，搜索兜底不能覆盖可解析的 500 比例。球队身价以 Transfermarkt 为准，Playwright 未命中时由 AnySearch 抽取 Transfermarkt 页面兜底。LLM 和外部搜索是增强能力，缺失时应记录来源/质量或失败备注，不应伪造字段。

## 启动 Web

推荐:

```powershell
.\start_app.bat
```

手动:

```powershell
python data/app.py
```

本机如果 `python` 打开 Microsoft Store 或 `py` launcher 报找不到旧版本，使用明确的 Python 3.12 路径:

```powershell
C:\Users\15696\AppData\Local\Programs\Python\Python312\python.exe data\check_runtime.py
C:\Users\15696\AppData\Local\Programs\Python\Python312\python.exe data\app.py
```

访问:

```text
http://127.0.0.1:5050/
```

停止:

```powershell
.\stop_app.bat
```

清理 5050 占用:

```powershell
.\stop_app_port.bat
```

## CLI

批量同步和采集:

```powershell
python data/run_full_pipeline.py
```

预测:

```powershell
python data/run_prediction.py predict --match-id <match_id>
python data/run_prediction.py predict --issue <issue>
python data/run_prediction.py predict --match-id <match_id> --collect
python data/run_prediction.py predict --match-id <match_id> --json
```

预测 run 保存后会自动应用两层当前期批处理策略。胜平负执行动作由 `wdl_strict_source_selector` 重算并写回 `prediction_runs.recommendation`、`recommended_outcome`、`suggested_stake_pct` 和 `effective_*`，来源为 `target_batch_strategy`。让球盘推荐由透明市场逐场规则重算并写回 `handicap_recommendation`、`handicap_recommended_side`、`handicap_strategy_version` 和 `handicap_suggested_stake_pct`。单场预测会重算同期期数未结算 latest runs；整期预测完成后会再统一重算一次。已有 `feedback_logs` 的赛前 canonical run 会被跳过；比赛开赛后再生成的新 run 会追加保存，不会替换赛前基准。让球规则每场只读取预测时点前最新一批可执行亚盘快照，不读取历史预热/冻结状态、期内配额、胜平负推荐、比分输出、最终策略字段或当前期赛果。

反馈:

```powershell
python data/run_prediction.py feedback --run-id <run_id> --match-id <match_id> --actual-result home|draw|away --actual-score "2-1"
```

摘要和回测:

```powershell
python data/run_prediction.py summary
python data/run_prediction.py summary --json
python data/run_prediction.py backtest --json
```

历史补采与质量归档:

```powershell
python data/backfill_market_values.py --audit
python data/backfill_market_values.py --class partial_one_side --overwrite-partial --dry-run
python data/backfill_market_values.py --class partial_one_side --overwrite-partial --backup-db
python data/backfill_market_values.py
python data/backfill_collection_quality.py
python data/backfill_collection_quality.py --force
```

身价异常可按 `partial_one_side`、`both_failed`、`legacy_not_attempted` 分批处理。正式写库前先跑 `--dry-run`，需要落库时加 `--backup-db`；无法从 Transfermarkt 或其搜索片段确认的数据应保留缺失并写明失败原因。

`--force` 会重写已有 `analyses.collection_quality_summary` 的逐字段来源行，用于历史数据质量摘要格式升级；不会重新抓取外部数据。

## 可选离线历史训练与盲测

`data/football_data_training_store.py` 用于构建可审计的 Football-Data 研究库，不参与当前页面推荐。默认输出到 `data/historical_training_artifacts/`：保留源 CSV 与 manifest，生成独立 `historical_odds_training.db`、Parquet、报告和后续模型目录。该目录已被 Git 忽略，工具不会读写生产 `data/football_data.db`。

先用单联赛、单赛季验证下载和建库：

```powershell
python data/football_data_training_store.py download --division E0 --season 2526
python data/football_data_training_store.py build --division E0 --season 2526
```

也可以一次完成：

```powershell
python data/football_data_training_store.py all --division E0 --season 2526
```

自定义工件目录时，`--artifact-root` 放在子命令之前：

```powershell
python data/football_data_training_store.py --artifact-root D:\football-training all --division E0 --season 2526
```

不传 `--division` 或赛季参数会扩展到配置中的全部联赛和自 1993 年以来的完整赛季，正式批量运行前应先确认磁盘、网络和源 manifest。建库后可继续执行：

```powershell
python data/football_data_handicap_features.py
python data/football_data_handicap_models.py train-freeze
python data/football_data_handicap_models.py blind-test
```

特征脚本会保证同一自然日全部比赛先生成特征，再更新该日赛果。`train-freeze` 只在开发赛季选择模型和动作阈值，并把特征、代码和模型哈希写入冻结工件；`blind-test` 只允许在冻结校验通过后运行一次，已有盲测报告时拒绝覆盖。两套 early/close 模型必须分别通过冻结的覆盖、命中、动作数、ROI 置信区间和概率评分门槛，才会输出 `production_integration_allowed=true`；即使通过，也仍需人工明确接入生产链。

当前默认工件已经完成该盲测且未晋级：early 覆盖 55.29%、命中 46.28%、ROI -2.70%；close 覆盖 65.47%、命中 45.08%、ROI -3.99%，`production_integration_allowed=false`。`2324`--`2526` 已经被观察，后续修改模型不得再次宣称它们是 untouched blind set；新候选必须在建模前冻结新的未来验证区间。使用新的 `--artifact-root` 可以复现工具链，但不能让已看过的赛季恢复统计独立性。

可选的本地历史链接审计：

```powershell
python data/football_data_project_links.py
```

该命令以只读方式打开 `data/football_data.db`，但会使用已结算比分、开球时间和胜平负赔率指纹做一对一链接，只用于核对两个历史库的身份覆盖。它不是严格赛前 known-at 映射，禁止把链接结果直接作为训练特征、让球研究目标映射或生产推荐输入。

### 可选 Transfermarkt 历史 known-at 研究

仓库外 `%LOCALAPPDATA%\Temp\football_analysis_transfermarkt` 需要存在审计记录中的 CC0 Transfermarkt 压缩源。这组脚本只读源文件和 operational SQLite，不写生产库：

```powershell
python data/historical_transfermarkt_value_coverage.py
python data/historical_transfermarkt_form_features.py
python data/rebuild_historical_elo_ratings.py
python data/strict_independent_market_value_strategy_search.py
python data/strict_independent_transfermarkt_strategy_search.py
```

当前固定身价规格覆盖 889/1344 场（66.15%），known-at Elo 双边覆盖 1035/1344 场（77.01%）。加入状态、阵容连续性、主动阵容身价和 Elo 后共预声明 114 个候选；开发段选中策略全历史为 72.40% 覆盖、57.66% 命中，末 20 期为 71.73% 覆盖、56.43% 命中，双门槛候选为 0。该结果只用于严格研究审计，不得连接生产推荐；源文件清单、映射规则和工件哈希见 `data/handicap_independent_strategy_audit.md`。

## 学习候选与让球盘生产策略

1. 打开首页的“学习闭环”区域。
2. 设置学习窗口。
3. 点击“训练学习候选”。
4. 只有候选满足设定命中率和执行占比目标时，页面才允许启用。
5. 学习候选用于实验和历史对照；当前让球盘生产策略由代码常量透明市场规则决定，不依赖 SQLite active profile。

当前默认目标:

- 让球盘命中率 `>= 70%`
- 让球盘执行占比 `>= 65%`

当前让球盘生产策略键:

```text
transparent_market_v1|bid2_lower_water|agreement0.60|quotes6
```

规则逐场读取预测时点前最新一批白名单公司可执行亚盘；至少 6 家、必须包含立博，且低水方向一致度不低于 60% 时，按立博即时低水方向主推。公司数不足、缺少立博或一致度不足时写为“观望”，不会调用其它模型降级补选。主推动作持久化 0.5% 保守仓位，观望为 0%。现有免费 500 `yazhi` 页面已经提供所需盘口线、双侧水位和公司标识，无需额外采集源。

固定规则网格的全历史事后最佳结果为 1344 条样本、1001 个动作、执行占比 74.48%、执行命中率 58.34%；同一规则最后 20 期为 59.52% 覆盖、64.00% 命中。该规则由用户明确选择上线，但仍未满足上面的 65% 覆盖、70% 命中双门槛，不应把生产启用状态解释为统计达标或独立验证通过。

透明市场规则复核命令:

```powershell
python data/strict_independent_quote_rule_grid.py
```

## TOP3 重建

当前期赛果同步结算会自动刷新当期 TOP3 状态。首页 TOP3 的命中率只统计已结算精选场次；未开赛或未同步赛果的精选场次显示为待结算，不进入命中率分母。

在 `data/` 目录或仓库根目录均可运行:

```powershell
@'
from collection_repository import list_issues, compute_issue_top_picks

for issue in sorted(list_issues()):
    compute_issue_top_picks(issue)
'@ | python -
```

## 测试

常用回归测试:

```powershell
cd data
& "..\.venv\Scripts\python.exe" -m unittest test_action_policy test_outcome_policy test_learning_engine test_feedback_backtest
& "..\.venv\Scripts\python.exe" -m unittest test_collection_quality test_handicap_transparent_market_strategy test_prediction_model_isolation test_app_match_selection
& "..\.venv\Scripts\python.exe" -m unittest test_football_data_training_store test_football_data_handicap_features test_football_data_handicap_models test_football_data_project_links
```

若本地 `.venv\Scripts\python.exe` 损坏，使用可用 Python 重新创建根目录虚拟环境:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 排障

### 页面打不开

1. 确认访问的是 `http://127.0.0.1:5050/`。
2. 检查是否有多个 Python 服务:

```powershell
Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|pythonw' } | Select-Object ProcessId,CommandLine
```

3. 如果有多个 `data/app.py`，先停止重复进程再重启。

### database is locked

通常是重复 Flask 服务或后台脚本未退出。停止相关 Python 进程后再启动。

### 首页变慢

首页不应执行离线策略搜索。`fit_target_strategy()` 只应在训练学习候选时运行。

### 采集异常

先运行:

```powershell
python data/check_runtime.py
python data/list_current_matches.py
python data/collect_current_first_match.py
```

如果探针失败，优先检查 500.com 页面结构或网络状态。
如果单个分析字段缺失，查看 `analyses.collection_quality_summary` 判断该字段停在主源、Playwright 还是 AnySearch 阶段。
