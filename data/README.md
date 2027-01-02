# data 模块说明

`data/` 是当前仓库唯一真实可运行的应用主体，负责足球比赛数据同步、采集、预测、学习闭环、回测、赛后反馈和 Flask 检阅页面。

日常操作、单项重试和赛后复盘见[网页使用说明](../docs/USAGE.md)。网页默认使用复核模型，下面的量化模型和策略说明适用于显式选择的算法路径。

## 模块边界

| 文件 | 职责 |
| --- | --- |
| `app.py` | Flask Web 入口，页面渲染、表单动作、后台任务和进度轮询 |
| `source_500_client.py` | 500.com / odds.500.com 页面抓取、重试、`gb18030` 解码和核心详情页批量抓取 |
| `collection_strategy.py` | 统一采集策略，按字段记录 `主源/已有数据 -> playwright-cli -> anysearch` 的来源和质量，并过滤搜索兜底里的页面 UI 噪声 |
| `collection_service.py` | 采集编排、HTML 解析、结构化字段生成 |
| `collection_repository.py` | SQLite schema、读写、统计、学习配置、TOP3 持久化 |
| `source_market_value_client.py` | 球队球员身价采集，Transfermarkt/Playwright 优先，AnySearch 抽取 Transfermarkt 页面兜底 |
| `source_supplement_client.py` | Flashscore、Soccerway、Understat 等公开源补采入口 |
| `source_lineup_client.py` | 伤停和预计阵容补采，Flashscore 优先，缺失时依次回退 Transfermarkt、RotoWire；Transfermarkt 只补伤停/停赛，候补页必须匹配球队名 |
| `source_understat_client.py` | Understat 数据抓取和缓存 |
| `feature_engine.py` | 特征快照构建、概率和数值辅助函数 |
| `outcome_policy.py` | 三向赛果概率、市场概率、价值评分 |
| `action_policy.py` | 动作门禁、EV、仓位、风险动作 |
| `learning_engine.py` | 学习画像、概率校准、学习候选搜索、当前策略回放和启用门槛 |
| `replay_backfill.py` | 历史学习闭环回放补数，同步更早期号、逐场超时采集、预测、结算并标记反馈来源 |
| `historical_snapshot_audit.py` | 审计历史样本的赛前快照、采集质量和外部补采来源异常 |
| `historical_dimension_repair.py` | 按审计结果修复历史维度摘要和阻断性采集质量问题 |
| `handicap_walk_forward_validation.py` | 对让球盘策略执行按期滚动前推验证，输出每期动作数、命中率、ROI 和置信区间 |
| `handicap_dual_stream.py` | 让球盘双流基础结构和回归测试支持，不是当前生产选边来源 |
| `handicap_transparent_market_strategy.py` | 当前生产让球盘透明市场逐场规则，要求至少 6 家有效公司、包含立博且低水方向一致度不低于 60%，选择立博低水侧或观望 |
| `handicap_exact_block_walk_strategy.py` | 旧 Exact Block Walk 兼容/研究实现，不再是生产最终覆盖层 |
| `strict_independent_quote_rule_grid.py` | 透明市场固定规则的严格赛前研究复核入口，输出全历史与最后 20 期指标 |
| `strict_independent_quote_count_challenger.py` | 透明报价数量放宽挑战者；必须先冻结未结算期决策，再读取历史结算复核预声明小网格 |
| `historical_transfermarkt_value_coverage.py` | 只读构建严格 known-at 的历史球队身价覆盖工件；禁止比分和目标比赛实际阵容参与映射 |
| `historical_transfermarkt_form_features.py` | 从目标截点前的 Transfermarkt 比赛与出场记录构建球队状态、阵容连续性和主动阵容身价工件 |
| `rebuild_historical_elo_ratings.py` | 按每期冻结截点构建 ClubElo 与国家队 Elo 的合法 known-at 工件，禁止同日或更晚评级进入特征 |
| `strict_independent_market_value_strategy_search.py` / `strict_independent_transfermarkt_strategy_search.py` | 每期先冻结无标签决策、再读结算的身价、状态与 Elo 组合搜索；不使用预热、冻结区块、期内配额或 Exact Block Walk |
| `football_data_training_config.py` | 独立 Football-Data 研究库的联赛、赛季和工件路径配置 |
| `football_data_training_store.py` | 下载并校验历史 CSV，生成带来源哈希的独立 SQLite、直接让球五态训练样本和 Parquet |
| `football_data_handicap_features.py` | 从隔离库生成同日赛果隔离的滚动球队、Elo 和去水市场特征 |
| `football_data_handicap_models.py` | 开发段模型/阈值冻结、哈希校验、early/close 三赛季一次性盲测和晋级门禁 |
| `football_data_project_links.py` | 使用已结算比分、时间和胜平负赔率指纹做跨库事后身份审计；不是 known-at 映射或生产输入 |
| `prospective_market_snapshot_runner.py` | 每五分钟同步未来赛程、采集不可变开盘/T-6h/T-1h/T-15m 市场快照，并触发前向赛果标签同步 |
| `prospective_market_result_sync.py` | 只为已有完整开盘快照且开赛满三小时的比赛补权威比分；按期号冷却，不修改快照、预测或反馈 |
| `ui_collection_audit.py` | 按 UI 采集状态口径审计各期异常和警告 |
| `prediction_engine.py` | 共享预测上下文、胜平负/让球盘/比分三套独立模型入口、旧字段适配、LLM 复核、二级仲裁、报告、回测摘要 |
| `run_prediction.py` | 预测、反馈、摘要、回测 CLI |
| `run_full_pipeline.py` | 初始化、同步、批量采集 CLI |
| `collector_store.py` | 兼容旧导入的 facade，新代码不应继续扩展它 |

## 数据流

```text
500.com 当前期列表
  -> sync_matches()
  -> matches
500.com 当前半小时后未完场列表
  -> sync_finished_date_matches()  # 使用 YYYYMMDD 纯日期期号，不加 WC 前缀
  -> matches
  -> collect_match()  # 并发抓取 shuju/ouzhi/touzhu/yazhi；解析和写库仍串行
  -> collect_all_matches() fast path  # 批量 fast 缺可补字段时定向补采，不重跑完整单场采集
  -> collection_strategy.apply_unified_collection_strategy()
  -> analyses
  -> predict_match()  # 网页整场：胜平负 -> 让球 -> 大小球
     或 predict_match_market()  # 单独预测让球或大小球
  -> prediction_runs -> record_feedback() -> feedback_logs

算法路径（use_llm=False）
  -> predict_match()  # 共享上下文 -> 三套独立模型 -> 旧字段适配
  -> feature_snapshots + prediction_runs
  -> apply_target_batch_strategy_to_issue()
  -> apply_handicap_transparent_market_rule_to_issue()
  -> record_feedback()
  -> feedback_logs
  -> replay_backfill_learning_feedback()  # 可选：补齐更早期历史闭环反馈
  -> feedback_logs[roi_source='replay_backfill']
  -> train_learning_profile()
  -> learning_profiles
  -> compute_issue_top_picks()
  -> issue_top_picks

Football-Data 历史 CSV
  -> football_data_training_store.py download
  -> immutable raw files + source manifest/SHA-256
  -> football_data_training_store.py build
  -> historical_training_artifacts/historical_odds_training.db + base parquet
  -> football_data_handicap_features.py
  -> handicap_features.parquet + feature report
  -> football_data_handicap_models.py train-freeze
  -> frozen models + selection hash
  -> football_data_handicap_models.py blind-test  # one shot, refuses overwrite
  -> blind report + predictions
  -> football_data_project_links.py  # optional post-settlement overlap audit only
  # 与 football_data.db、Flask 预测链无连接

仓库外 CC0 Transfermarkt 压缩源
  -> historical_transfermarkt_value_coverage.py
  -> historical_transfermarkt_value_coverage_v1.json
  -> historical_transfermarkt_form_features.py
  -> historical_transfermarkt_form_features_v1.json
ClubElo 与国家队公开历史
  -> rebuild_historical_elo_ratings.py
  -> historical_elo_ratings_v1.json
Transfermarkt / Elo 无标签工件
  -> strict_independent_market_value_strategy_search.py
  -> strict_independent_transfermarkt_strategy_search.py
  # 只读 operational SQLite；决策与报告不写生产库，也不连接生产推荐
```

## 生产数据库核心表

- `matches`: 对阵、期号、联赛、比赛时间、列表页赔率和列表投注比。整场预测在保存前失败时，`aborted_prediction_market` 标记实际中断的项目，供“最近预测”使用。
- `analyses`: 采集后的近期状态、交锋、赔率、投注比、投注热度摘要、阵容、球队身价、补采摘要和 `collection_quality_summary`。
- `feature_snapshots`: 每场保留最新快照。新快照会使旧预测和对应反馈失效。
- `prediction_runs`: 每场保留一条当前预测。`save_market_prediction()` 单独写入让球或大小球时，按项目记录预测时间和赛后复盘标记，保留其他项目的方向。
- `feedback_logs`: 赛果、命中、ROI 和备注。
- `learning_profiles`: 学习候选、已启用配置、策略诊断和目标门槛。
- `issue_top_picks`: 旧版精选记录，默认网页不展示。

## 离线训练存储

`football_data_training_store.py` 默认把研究工件写到被 Git 忽略的 `data/historical_training_artifacts/`，也可用全局参数 `--artifact-root` 指向仓库外目录。它不导入或更新生产 `football_data.db`。

独立 SQLite 的主要表：

- `source_files`: 源 URL、相对路径、SHA-256、字节数、行数、列清单和获取时间。
- `matches`: 标准化联赛、赛季、当地开球时间、主客队和最终比分。
- `market_quotes`: 来源提供的胜平负、大小球、亚洲让球早盘/收盘报价。
- `handicap_training_examples`: 实际盘口线、双侧赔率、净胜球和主客五态结算标签；早盘与收盘是分开的训练阶段。

配置包含 17 个联赛/级别，其中 10 个标记为首批核心训练联赛；扩展联赛可以保存，但在另行完成覆盖与球队映射审计前不能当作可晋级样本。特征构建会在同一自然日全部比赛完成取值后才更新该日赛果，避免同日泄漏。模型脚本把 2023/24--2025/26 固定为盲测赛季，冻结文件绑定特征、代码和模型哈希，盲测报告存在后拒绝覆盖。

默认工件已生成 107889 行特征，其中 107676 行市场字段完整，并已执行一次盲测。early 阶段 5888/10650 出手、55.29% 覆盖、46.28% 命中、-2.70% ROI；close 阶段 6977/10656 出手、65.47% 覆盖、45.08% 命中、-3.99% ROI。两阶段均未通过，报告明确写入 `production_integration_allowed=false`；`2324`--`2526` 已经被观察，不能用于修订模型的新盲测。

`football_data_project_links.py` 会只读 operational SQLite，但通过已结算比分、开球窗口和胜平负赔率指纹核对两个历史库的重叠；它写入隔离训练库的 `project_match_links` 表。当前事后审计链接 732/742 场，覆盖 98.65%，只说明两个历史库的身份重叠充足。该结果不能替代严格赛前球队映射，也不能输入模型或生产推荐。建库、链接或盲测中的单项通过都不等于模型晋级；当前生产推荐仍由 operational SQLite 和透明市场规则负责。

## Transfermarkt 历史 known-at 研究

这条隔离研究链只读 `%LOCALAPPDATA%\Temp\football_analysis_transfermarkt` 下的 CC0 压缩源和 operational SQLite 的目标身份/结算步骤，不写 `football_data.db`。身价映射禁止使用比分和目标比赛实际阵容；俱乐部球员取截点前最后估值及其历史 `current_club_id`，国家队球员池只来自更早已结束比赛。

修正名称匹配与历史俱乐部归属后，固定身价规格双边可用 889/1344 场（66.15%），达到 874 场覆盖门槛；球队状态至少 5 场、阵容连续性至少 1 场和主动阵容身价的双边覆盖分别为 931、877、876 场。ClubElo 与国家队 Elo 双边可用 1035/1344 场（77.01%），92/92 期使用单一冻结早截点且没有来源日期越界。

加入 Elo 后严格逐期组合搜索共 114 个预声明候选。开发段选中的 `transfermarkt|extra_market50|all|share0.75` 全历史为 973/1344 出手、561 命中，即 72.40% 覆盖、57.66% 命中；末 20 期为 241/336 出手、136 命中，即 71.73% 覆盖、56.43% 命中。开发段、末 20 期和全历史合格候选均为 0；详细哈希与防泄漏审计见 `handicap_independent_strategy_audit.md`。

```powershell
python data/historical_transfermarkt_value_coverage.py
python data/historical_transfermarkt_form_features.py
python data/rebuild_historical_elo_ratings.py
python data/strict_independent_market_value_strategy_search.py
python data/strict_independent_transfermarkt_strategy_search.py
```

## 预测与动作策略

网页使用 `predict_match(use_llm=True)`，直接根据采集资料分别请求三项预测。胜平负或让球中断时不创建空记录；大小球失败时保留前两项，并记录 `over_under_prediction_status='failed'`。网页批量任务最多同时处理三场。

### 算法路径（use_llm=False）

`predict_match()` 在此路径先通过 `build_match_features()` 和 `run_data_quality()` 生成共享数据上下文，再分别调用三套独立模型:

- `predict_outcome_model(context)`: 胜平负概率、方向、EV、动作、仓位、LLM 复核和仲裁。
- `predict_handicap_model(context)`: 让球盘方向、覆盖概率、让球 EV、动作和学习策略。
- `predict_score_model(context)`: 比分候选、最可能比分、备选比分和比分置信度。

共享上下文只允许包含原始采集字段、解析特征和数据质量，不应包含最终胜平负概率、让球推荐、比分候选或任何一套模型的置信度。三套结果由 `build_prediction_run_payload()` 适配回现有 `prediction_runs` 字段，因此数据库结构和 Flask UI 字段保持兼容。

预测结果是三向赛果: `home`、`draw`、`away`。
基础实力维度包含 `market_value_summary`。当主客队双方身价都可解析时，`feature_engine` 会生成身价差和身价评分差，并交给量化、ML 和 legacy 市场模型使用；只有单方身价或失败备注不会强行影响模型。
市场数据维度中，`betting_ratio_summary` 是结构化胜/平/负投注比，优先用 500 列表页比例，缺失时依次解析 500 投注页三行概率表和必发交易比例。胜平负、让球盘和比分量化模型只把该字段作为数值特征；`betting_heat_summary` 只保留交易规模、冷热、盈亏和倾向等摘要，供页面、LLM 和人工复核使用。

推荐动作是执行强度:

- `主推`: 执行动作，优先级最高。
- `轻仓`: 执行动作，保守参与。
- `观望`: 不计入执行动作。

`wdl_strict_source_selector` 是当前胜平负目标批量生产层。`predict_match()` 保存单场 run 后会对同期期数未结算的 latest runs 应用该策略；`predict_issue()` 整期完成后会再统一应用一次，保证最终执行动作按完整期数重算。策略会写回 `recommendation`、`recommended_outcome`、`suggested_stake_pct`、`effective_recommendation`、`effective_stake_pct`，并把 `effective_action_source` 标记为 `target_batch_strategy`。

策略计算读取原始 `algo_recommendation`、`algo_recommended_outcome`、`algo_suggested_stake_pct`、胜平负概率、EV、比分方向和让球覆盖概率作为基线证据，不读取自己上次写回的最终动作，也不读取让球盘最终推荐侧。已有 `feedback_logs` 的 run 会被 `apply_target_batch_strategy_to_issue()` 跳过。整场重算会替换旧记录并清除原反馈；结算使用当前保留的预测，开球后的新结果不能当作赛前证据。

让球盘当前生产策略是透明市场逐场规则，策略键为 `transparent_market_v1|bid2_lower_water|agreement0.60|quotes6`。`apply_handicap_transparent_market_rule_to_issue()` 在单场保存和整期预测后，对同期期数未结算 latest runs 批量写回让球推荐、方向、策略版本和仓位；出手时还写回所选立博盘口线、双侧水位及该批报价一致度，页面展示和赛后结算不得继续沿用基础模型盘口。已结算 run 跳过，`selected_match_ids` 存在时只处理勾选比赛。每场读取该 run 预测时间之前最新一批 `market_type='handicap'`、`is_executable=1` 且早于开赛的 `odds_snapshots`，至少 6 家唯一公司、必须包含立博，低水方向多数度不低于 60% 时按立博低水侧主推，否则观望。它不读取历史预热/冻结状态、期内配额、胜平负推荐、比分结果、其它最终策略字段或当前期结算标签。`apply_handicap_exact_block_walk_to_issue()` 仅保留兼容和研究用途，生产调用链不再调用它。

Web 批量采集、预测、赛果结算和删除表单支持 `selected_match_ids`。有勾选时，`collect_all_matches()`、`predict_issue()`、`settle_issue_results()` 和目标批量策略只处理这些 match_id；删除勾选对赛会经 `delete_matches()` 清理 `feedback_logs`、`issue_top_picks`、`prediction_runs`、`feature_snapshots`、`analyses` 和 `matches`。未勾选时批量采集/预测/结算才按当前期全量处理。维护这条链路时要避免选中预测改写未勾选比赛的 latest run，也不要只删 `matches` 留下孤儿关联记录。
批量采集的 fast path 若只缺 `elo_home`、`elo_away` 或 `market_value_summary`，会在已有 fast 结果上调用统一采集策略补缺失字段并保存分析与特征快照；只有基础采集失败或必需维度仍缺失时才走完整自动重试。

`suggested_stake_pct` 是胜平负主推荐链路的最终仓位字段，会被 `wdl_strict_source_selector` 写回。让球盘使用独立持久化列 `handicap_suggested_stake_pct`；透明市场规则对主推动作写 `0.5`、观望写 `0.0`，Flask 页面直接显示该值。旧策略行仍可在 `_handicap_suggested_stake_pct()` 中使用基于方向、赔率、覆盖概率、EV 和信心的兼容派生逻辑。

当前期按已保存的预测结算；“结算历史”调用 `settle_issue_results(refresh_prediction=True)`，会先刷新历史预测。

## 学习闭环现状

- 点击“训练学习候选”会基于学习窗口内的已结算 canonical runs 进行离线搜索。
- 学习闭环首页期数来自 `feedback_logs` 中可学习的已结算反馈期，会随新一期完成预测、赛果同步和结算后刷新；未结算当前期不会提前计入。
- 首页“回测历史”和“结算历史”调用当前或选中期号之前的历史期，因此会排除当前期本身。
- 点击“回放补齐历史期”会补入学习窗口仍缺少的更早期号，默认目标是凑够 90 期完整已结算闭环样本。
- 回放补数不是导入凭空记录；它会重新同步历史期对赛，用历史赛前可得字段重跑预测，再同步赛果并把反馈标记为 `roi_source='replay_backfill'`。
- 每场采集在子进程内执行并有超时保护；重跑会跳过已有采集/反馈，支持断点续跑。若某期只生成部分反馈，该期进入 `partial_issues`，不应当成完整学习闭环样本。
- 学习候选功能仍可用于实验策略，但当前让球盘线上默认不依赖 SQLite active profile；生产策略由代码常量透明市场规则决定。
- 透明市场固定规则网格的全历史事后最佳结果为 1344 条样本、1001 个动作、执行占比 74.48%、执行命中率 58.34%；同一规则最后 20 期为 59.52% 覆盖、64.00% 命中。生产启用是明确的操作决策，不表示已经达到 65% 覆盖、70% 命中目标或通过独立验证。
- 首页“历史反馈”统计的是 `feedback_logs` 中已保存 prediction runs 的真实累计反馈，可能混合多个旧策略和当前策略；不要把它直接当作透明市场规则的严格研究指标。
- 未来预测仍会生成基线概率与原始 `algo_*` 底稿；透明市场规则只使用赛前可执行庄家报价批量改写让球盘最终推荐，胜平负最终执行动作由 `wdl_strict_source_selector` 目标批量生产层落库。
- 本地 SQLite 的比赛与期数会随同步、回放和清理变化；历史回测和学习闭环历史期通常排除当前期，界面计数应以数据库实时结果为准。
- 胜平负当前生产策略请以 `summarize_target_batch_strategy()` 和新预测落库字段为准；不要把历史保存反馈中旧策略混合成绩当作当前 `wdl_strict_source_selector` 的实时回放指标。

## 运行入口

从仓库根目录运行:

```powershell
python data/app.py
python data/run_full_pipeline.py
python data/run_prediction.py backtest --json
cd data; python replay_backfill.py
python data/check_runtime.py
python data/strict_independent_quote_rule_grid.py
python data/strict_independent_quote_count_challenger.py freeze --issue <issue>
python data/strict_independent_quote_count_challenger.py history --require-frozen-issue <issue>
python data/rebuild_historical_elo_ratings.py
python data/football_data_training_store.py all --division E0 --season 2526
python data/football_data_handicap_features.py
python data/football_data_handicap_models.py train-freeze
python data/football_data_handicap_models.py blind-test
python data/football_data_project_links.py
```

不要直接改成 `python -m data.app`，当前脚本依赖本地绝对导入。

## 测试

当前可直接运行的回归测试主要在 `data/test_*.py`:

```powershell
cd data
& "..\.venv\Scripts\python.exe" -m unittest test_action_policy test_outcome_policy test_learning_engine test_feedback_backtest
& "..\.venv\Scripts\python.exe" -m unittest test_handicap_transparent_market_strategy test_prediction_model_isolation test_collection_quality test_app_match_selection
& "..\.venv\Scripts\python.exe" -m unittest test_football_data_training_store test_football_data_handicap_features test_football_data_handicap_models test_football_data_project_links
```

如果根目录虚拟环境损坏，按 `SETUP_GUIDE.md` 重新创建 `.venv` 并安装 `requirements.txt`。

## 常见排障

- 页面打不开但 5050 端口有监听: 检查是否有多个 `data/app.py` 进程，重复服务会导致 SQLite `database is locked`。
- 首页请求超时: 不应在首页路径触发 `fit_target_strategy()` 这类离线搜索；训练搜索只应由学习训练动作触发。
- 回放补数卡住: 优先检查单场采集是否超时；`replay_backfill.py` 会对子进程设超时并保留已采集 rows，修复后可直接重跑续接。
- 采集失败: 先跑 `list_current_matches.py` 或 `collect_current_first_match.py` 验证上游页面结构。
- 500.com 编码异常: `source_500_client.fetch_html()` 默认按 `gb18030` 解码并重试，除非确认 bug，否则不要随意改。
- 搜索兜底污染: 如果字段里出现 `跳至内容`、`辅助功能反馈`、`隐私政策`、`使用条款` 或 `Rewards` 这类搜索页 UI 文案，优先检查 `collection_strategy.SEARCH_LINKS_JS` 和 `_format_search_summary()` 的过滤逻辑，再重采对应场次。
