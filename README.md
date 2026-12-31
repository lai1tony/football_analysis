# 足球分析与预测原型

当前仓库的真实可运行系统是 `data/` 下的 Python + Flask + SQLite 应用。根目录中曾经出现过面向更大前端系统或旧 TypeScript 实现的说明，但当前 checkout 不包含可运行的 Next.js/TypeScript 应用，维护时以本文件和 `data/README.md` 为准。

首次从 GitHub 部署，请阅读 [详细源码部署指南](docs/DEPLOYMENT.md)，按步骤完成环境安装、API 配置、首次自动建库、历史数据迁移和后续升级。

## 当前状态

- Web UI: `python data/app.py`，默认访问 `http://127.0.0.1:5050/`。
- 数据库: `data/football_data.db`。
- Public GitHub 仓库只包含源码、文档、脚本和 `.env.example` 占位模板；真实 `.env`、SQLite 数据库、日志、虚拟环境、构建输出和安装包只保留在本地或私有分发包中。
- 数据来源: 500.com 胜负彩页面及 odds.500.com 详情页；缺失字段通过统一策略按 `主源/已有数据 -> playwright-cli -> anysearch` 补采，公开辅助源包括 Flashscore、RotoWire、Understat、Soccerway 和 Transfermarkt。
- 采集并发范围: 单场采集会并发抓取 `shuju`、`ouzhi`、`touzhu`、`yazhi` 四个 500 详情页以缩短等待；页面解析、外部兜底、特征快照和 SQLite 写入仍串行执行。Playwright 后端保持串行，避免浏览器会话互相堵塞。
- 批量采集优化: 批量 fast 模式若只缺 `elo_home`、`elo_away` 或 `market_value_summary`，会复用已完成的 fast 结果做定向补采并更新分析/特征快照，不再为这些可补字段重新跑完整单场采集。
- 基础实力新增球队球员身价: `market_value_summary` 记录主客队总身价和差值，预测特征会把双方身价差纳入实力评估。身价源以 Transfermarkt 为准，Playwright 未命中时由 AnySearch 抽取 Transfermarkt 页面兜底。
- 伤停/阵容补采顺序: Flashscore 优先，缺失时依次回退 Transfermarkt、RotoWire；任一来源已采到可信具体数据就停止后续兜底。Transfermarkt 只用于伤停/停赛，不提供预计首发；候补页必须和球队名匹配，避免通用阵容页污染。
- 采集质量记录: `analyses.collection_quality_summary` 保存每个字段的采集阶段、来源和质量分，便于复盘哪些数据来自主源、Playwright 或 AnySearch；搜索兜底会过滤搜索页无障碍、隐私、条款、奖励入口等导航噪声，避免把 UI 文案当成有效比赛数据。
- 维度三投注数据: `betting_ratio_summary` 保存结构化胜/平/负投注比，优先来自 500 列表页，缺失时依次解析 500 投注页三行概率表和必发交易比例；预测模型只把该字段作为量化投注热度输入。`betting_heat_summary` 保留交易规模、冷热、盈亏和倾向等文本摘要，用于展示、LLM 上下文和人工复核。
- 预测架构: `build_prediction_context()` 统一生成共享数据上下文，三套模型入口 `predict_outcome_model()`、`predict_handicap_model()`、`predict_score_model()` 分别生成胜平负、让球盘和比分结果；`build_prediction_run_payload()` 再适配回现有 `prediction_runs` 字段，保持 Flask UI 和 SQLite schema 兼容。
- 学习闭环: 训练候选只在点击“训练学习候选”时执行离线策略搜索；首页会区分“历史保存反馈”和“当前策略回放”，避免把旧 prediction runs 的累计反馈误读为当前策略成绩。
- 历史回放补数: 点击“回放补齐历史期”会按缺口向更早期号回放，流程为同步对赛、逐场超时采集、整期预测、同步赛果、写入 `roi_source='replay_backfill'` 的反馈；部分闭环期不会计作完整学习样本。
- 历史回测与结算: 首页“回测历史”和“结算历史”只处理当前或选中期号之前的历史期；当前期走当前期预测和赛果结算流程，学习闭环期数随已结算反馈累积刷新。
- 半小时后未完场补入: 首页补入当前半小时后未完场对赛时使用纯日期期号，例如 `20260708`，避免 `WC` 前缀让按期排序和生产策略训练误判为无历史样本。
- 让球盘生产策略: 当前线上让球盘最终推荐使用逐场独立透明市场规则 `transparent_market_v1|bid2_lower_water|agreement0.60|quotes6`。每场读取预测时点前最新一批可执行 `odds_snapshots`；至少有 6 家白名单公司、包含立博且低水方向一致度不低于 60% 时，按立博即时低水方向主推，否则直接观望。规则不使用历史预热、冻结、期内配额、胜平负/比分输出或当前赛果；Exact Block Walk 仅保留为兼容和研究代码。
- 目标批量生产层: `wdl_strict_source_selector` 会在 `predict_match()` 单场保存后、`predict_issue()` 整期完成后应用到同期期数未结算 latest prediction runs，写回 `recommendation`、`recommended_outcome`、`suggested_stake_pct` 和 `effective_*`，来源标记为 `target_batch_strategy`。策略计算只读取基线证据，例如 `algo_*` 底稿、概率、EV、比分方向和让球覆盖率，避免把胜平负或让球最终推荐当成另一个策略的输入；已有 `feedback_logs` 的赛前 canonical run 会被跳过，防止赛后重预测改写赛前基准。
- 赛前预测证据链: `prediction_runs` 追加保存同一比赛的多次预测；存在可解析赛前 run 时，结算锁定开赛前最后一条 canonical run，后续赛后 run 只作审计且不接管旧反馈。旧存量若已没有任何赛前 run，兼容逻辑会回退到最新可解析 run，但它只能算代理记录，不能升级为真实赛前证据。`init_db()` 不再把一场压缩成最新一条 run，被预测引用的 `feature_snapshots` 也不会因后续重采集而删除。
- 本期精选 TOP3: 首页按当前期 `issue_top_picks` 展示精选场次；执行当前期赛果同步结算后会刷新 TOP3，已结算场次显示命中/错误、实际赛果和比分，命中率只按已结算 TOP3 计算。
- 历史样本: 本地 SQLite 会随同步、回放补齐和清理操作变化；历史回测和学习闭环只统计当前或选中期之前的完整已结算期，不把当前未结算期计入分母。
- 历史保存反馈: 首页“历史反馈”统计的是 `feedback_logs` 中已经保存的 prediction runs，可能混合旧策略和当前策略，不会自动重写历史记录。判断当前让球策略请以透明市场规则的严格赛前研究报告和新预测落库字段为准。
- 未来预测: 新生成的让球盘字段会由透明市场逐场规则批处理覆盖推荐方向，并在出手时同步持久化所选立博盘口线、双侧水位和市场一致度，保证页面与结算不沿用基础模型盘口；缺少赛前可执行盘口快照时保持观望，不从其它模型补选。胜平负最终执行动作仍由 `wdl_strict_source_selector` 目标批量生产层落库。
- 批量操作范围: 首页对赛列表支持勾选多场；勾选后采集、预测、同步赛果并结算只处理选中对赛，未勾选时仍按当前期全量处理；删除勾选对赛会同时清理对应采集、预测、反馈和 TOP3 关联记录。
- 页面口径: “赛后结果与赛前预测对比”分开展示胜平负和让球盘的已结算、正确、错误、命中率和 ROI。胜平负建议仓位沿用分数 Kelly；透明市场让球动作持久化为固定 0.5% 保守仓位，观望为 0%。

## 独立历史训练与盲测工具链（离线研究）

仓库另有一套不接入 Flask 生产链的 Football-Data 研究工具：`football_data_training_store.py` 下载并校验源 CSV、生成独立 SQLite 与 Parquet；`football_data_handicap_features.py` 生成同日结果隔离的滚动特征；`football_data_handicap_models.py` 先冻结开发段模型和阈值，再对 2023/24--2025/26 三个盲测赛季做一次性评估。让球训练样本使用来源实际提供的盘口线，并按最终比分生成全赢、半赢、走盘、半输、全输五态标签。

默认工件目录为被 Git 忽略的 `data/historical_training_artifacts/`，不会读写生产数据库 `data/football_data.db`，也不会自动改变当前透明市场推荐。研究依赖和小范围验证示例：

```powershell
python -m pip install -r requirements-training.txt
python data/football_data_training_store.py all --division E0 --season 2526
python data/football_data_handicap_features.py
python data/football_data_handicap_models.py train-freeze
python data/football_data_handicap_models.py blind-test
```

首次使用建议先限定一个联赛和赛季；不传筛选时会处理配置中的全部联赛和自 1993 年以来的完整赛季。冻结文件会绑定特征和模型代码哈希，盲测报告已经存在时命令会拒绝覆盖。

默认工件根已经在 2026-07-27 完成并消耗 `2324`--`2526` 盲测：early 为 5888/10650 出手、55.29% 覆盖、46.28% 命中、-2.70% ROI；close 为 6977/10656 出手、65.47% 覆盖、45.08% 命中、-3.99% ROI，最终 `production_integration_allowed=false`。这三个赛季已经被观察，修改模型后不能再把它们当作新的盲测证据；上述命令在默认目录只用于说明流程，现有报告不会被覆盖。

`python data/football_data_project_links.py` 是可选的跨库事后身份审计：它只读生产 SQLite，但会使用已结算比分和胜平负赔率指纹，并把链接结果写入隔离研究库。因此它不能用于严格赛前 known-at 映射、模型特征或生产推荐。研究术语见 `CONTEXT.md`，不可变存储与模型晋级边界见 `docs/adr/`。

另有一条隔离的 CC0 Transfermarkt 与公开 Elo 历史时点研究链。修正名称匹配和球员历史俱乐部归属后，固定身价规格双边可用 889/1344 场（66.15%），合法 known-at Elo 双边可用 1035/1344 场（77.01%）。加入球队状态、阵容连续性、主动阵容身价和 Elo 后共预声明 114 个候选；开发段选中规则全历史为 973/1344 出手、561 命中，即 72.40% 覆盖、57.66% 命中，末 20 期为 71.73% 覆盖、56.43% 命中，合格候选仍为 0。该链不写生产 SQLite，也不改变透明市场推荐；完整过程和工件哈希见 `data/handicap_independent_strategy_audit.md`。

## 快速启动

从仓库根目录运行:

```powershell
.\start_app.bat
```

或手动启动:

```powershell
python data/app.py
```

如果 Windows 上的 `python` 命中 Microsoft Store 占位程序或 `py` launcher 指向失效版本，先按源码部署指南完成安装，再使用项目虚拟环境检查:

```powershell
.\.venv\Scripts\python.exe data\check_runtime.py
```

确认依赖可用后，用同一个 Python 跑下面的 CLI 命令。

访问:

```text
http://127.0.0.1:5050/
```

停止服务:

```powershell
.\stop_app.bat
```

如果 5050 端口仍被占用:

```powershell
.\stop_app_port.bat
```

## 常用命令

批量同步和采集当前期:

```powershell
python data/run_full_pipeline.py
```

生成预测:

```powershell
python data/run_prediction.py predict --match-id <match_id>
python data/run_prediction.py predict --issue <issue>
python data/run_prediction.py predict --match-id <match_id> --collect
python data/run_prediction.py predict --match-id <match_id> --json
```

记录赛后反馈:

```powershell
python data/run_prediction.py feedback --run-id <run_id> --match-id <match_id> --actual-result home|draw|away --actual-score "2-1"
```

查看摘要和回测:

```powershell
python data/run_prediction.py summary
python data/run_prediction.py summary --json
python data/run_prediction.py backtest --json
```

回填历史身价和采集质量:

```powershell
python data/backfill_market_values.py --audit
python data/backfill_market_values.py --class partial_one_side --overwrite-partial --dry-run
python data/backfill_market_values.py --class partial_one_side --overwrite-partial --backup-db
python data/backfill_market_values.py
python data/backfill_collection_quality.py
python data/backfill_collection_quality.py --force
```

回放补齐学习闭环历史期:

```powershell
cd data
python replay_backfill.py
```

也可以在首页点击“回放补齐历史期”。完成后再点击“训练学习候选”，用补齐后的完整已结算期重新搜索候选。

让球盘严格历史复核与外部实力研究:

```powershell
python data/strict_independent_quote_rule_grid.py
python data/historical_transfermarkt_value_coverage.py
python data/historical_transfermarkt_form_features.py
python data/rebuild_historical_elo_ratings.py
python data/strict_independent_market_value_strategy_search.py
python data/strict_independent_transfermarkt_strategy_search.py
```

输出文件为 `data/strict_independent_quote_rule_grid_latest.json`。当前生产规格对应 `best_all_history_at_65`：1344 个样本、1001 个动作、74.48% 覆盖、584 个命中、58.34% 命中率；最后 20 期为 59.52% 覆盖、64.00% 命中。该规则是用户明确选择的生产实现，不代表已经达到“覆盖率不低于 65%、命中率不低于 70%”的研究目标。汇总全部严格逐场独立候选后，当前全历史合法前沿为 882/1344 出手、527 个命中，即 65.62% 覆盖、59.75% 命中，满足双门槛的候选仍为 0。

抓取探针:

```powershell
python data/list_current_matches.py
python data/collect_current_first_match.py
```

## 主要文档

- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): 从 GitHub 部署到新环境的完整步骤、自动建库和数据迁移。
- `data/README.md`: 当前 Python 数据与预测模块的技术说明。
- `docs/USAGE.md`: 页面操作、当前让球盘生产规则和历史指标口径。
- `docs/architecture/`: 当前采集、预测、数据库和维护流程图。
- `CONTEXT.md`: 独立历史赔率训练基础的统一术语和生产/研究边界。
- `docs/adr/`: 离线训练存储与模型晋级门槛的架构决策。
- `data/handicap_independent_strategy_audit.md`: 逐场独立让球策略的严格研究审计与生产落地边界。
- `SETUP_GUIDE.md`: 环境、启动、运行、排障手册。
- `data/PLAYWRIGHT_CLI_INTEGRATION.md`: Playwright CLI 抓取和统一补采策略说明。
- `AGENTS.md`: 维护规则、入口、边界和 GitNexus 要求。

## 维护注意

- 不要把入口改成 `python -m ...`，当前脚本使用本地绝对导入。
- 新代码优先依赖 `source_500_client.py`、`collection_service.py`、`collection_repository.py`、`prediction_engine.py`。
- `collector_store.py` 只作为兼容 facade。
- 不要提交真实 `.env`、`data/*.db`、日志、虚拟环境或 `dist/`/`build/` 产物；公开配置示例只更新 `.env.example`。
- 修改抓取或解析逻辑前，先用小探针验证 500.com 页面结构。
- 修改预测逻辑时保持三套模型隔离：基础模型只能共享采集字段、解析特征和 `run_data_quality()` 结果；策略层可以共享明确的基线证据，但不能读取彼此的最终推荐、执行动作或策略写回字段。
- SQLite 被锁时，先停止重复的 `data/app.py` Python 进程，再重新启动服务。
