# 当前系统架构

本文描述当前 checkout 中真实运行的 Python + Flask + SQLite 系统。根目录的旧前端残留不在运行路径内；运行和维护以 `data/` 下的代码为准。

配套图表：

- [系统总览](overview.mmd)
- [采集、预测与结算时序](data-flow.mmd)
- [生产与离线研究数据库关系](database-er.mmd)
- [关键执行流程](key-flows.mmd)
- [修改与验证检查表](maintenance-checklist.mmd)

## 运行时数据流

```text
500.com 当前期/详情页
  -> source_500_client.py
  -> collection_service.py
  -> collection_strategy.py
  -> collection_repository.py
  -> matches + analyses + odds_snapshots + feature_snapshots
  -> prediction_engine.predict_match()
       -> build_prediction_context()
       -> outcome / handicap / score 三套隔离模型
       -> build_prediction_run_payload()
  -> prediction_runs
  -> wdl_strict_source_selector
  -> transparent_market_v1|bid2_lower_water|agreement0.60|quotes6
  -> feedback_logs + issue_top_picks
```

采集端只在 `requests` 后端并发抓取 `shuju`、`ouzhi`、`touzhu`、`yazhi` 四个核心页面；解析、外部补采、特征快照和 SQLite 写入保持串行。缺失字段按 `主源/已有数据 -> playwright-cli -> anysearch` 补采，并把字段级来源和质量写入 `analyses.collection_quality_summary`。

## 预测与最终动作

`prediction_engine.predict_match()` 只负责编排。胜平负、基础让球和比分模型共享原始采集字段、解析特征和数据质量，但不能读取彼此的概率、推荐、置信度或比分候选。

模型结果保存后再应用两条生产策略：

- 胜平负：`wdl_strict_source_selector` 读取 `algo_*` 底稿、概率、EV 等基线证据，写入最终 `recommendation`、`recommended_outcome`、`suggested_stake_pct` 和 `effective_*`。
- 让球盘：透明市场规则逐场读取该 prediction run 创建时间前最新一批可执行亚盘快照。至少 6 家白名单公司、包含立博且低水方向一致度不低于 60% 时，选择立博低水侧并持久化立博盘口线、双侧水位和 0.5% 仓位；否则观望。

透明规则不读取预热/冻结状态、期内配额、其它模型输出、最终策略字段或结算标签。Exact Block Walk 只有兼容和研究实现，没有生产调用者。

## 赛前证据与结算

`prediction_runs` 是追加保存的审计记录。同场可以存在多次赛前预测和赛后预测；存在可解析赛前 run 时，结算锁定开赛前最后一条 canonical run，后续赛后 run 不接管反馈。旧存量若没有任何赛前 run，兼容逻辑会回退到最新可解析 run，但它不属于真实赛前证据。

被 `prediction_runs.feature_snapshot_id` 引用的 `feature_snapshots` 是不可变赛前证据。后续重采集只允许删除未引用旧快照，不能破坏已保存 prediction run 的输入链。策略应用遇到已有 `feedback_logs` 的 run 时默认跳过，避免赛后改写赛前动作。

## 数据存储边界

| 存储 | 用途 | 写入者 | 生产输入 |
| --- | --- | --- | --- |
| `data/football_data.db` | 当前对赛、采集、预测、反馈、TOP3 | Flask/采集/预测流程 | 是 |
| `data/historical_training_artifacts/historical_odds_training.db` | Football-Data 标准化历史研究库 | 离线训练工具 | 否 |
| `data/historical_training_artifacts/parquet/` | 可重建训练样本、特征、预测工件 | 离线训练工具 | 否 |
| 仓库外 Transfermarkt 临时源 | 历史时点阵容身价研究 | 只读研究脚本 | 否 |
| `data/historical_elo_ratings_v1.json` | ClubElo/国家队逐期冻结评级工件 | Elo 重建脚本 | 否 |

Transfermarkt 分支在修正名称匹配和球员历史俱乐部归属后，固定身价规格双边可用 889/1344 场（66.15%）；合法 Elo 双边可用 1035/1344 场（77.01%），92/92 期均使用单一冻结截点且无来源日期越界。加入状态、连续性、主动阵容身价和 Elo 后共 114 个预声明候选，开发段选中规则全历史为 973/1344 出手、57.66% 命中，合格候选仍为 0。该分支只生成隔离 JSON 决策与报告，不写 operational SQLite，也没有生产调用者。

## 离线 Football-Data 研究链

```text
football_data_training_store.py
  -> immutable CSV + manifest/SHA-256
  -> isolated SQLite + base Parquet
football_data_handicap_features.py
  -> same-day leakage-safe features
football_data_handicap_models.py train-freeze
  -> frozen development selection + code/data/model hashes
football_data_handicap_models.py blind-test
  -> one-shot 2023/24--2025/26 blind report
```

early 和 close 两个阶段必须分别通过预声明的覆盖率、命中率、至少 3000 次动作、正 ROI、赛季块 bootstrap 下界和相对市场/Poisson 的概率评分门槛。盲测报告存在后拒绝覆盖；即使全部通过，也只表示允许讨论接入，不会自动连接生产推荐。

默认工件已经在 2026-07-27 完成一次盲测并失败：early 为 55.29% 覆盖、46.28% 命中、-2.70% ROI；close 为 65.47% 覆盖、45.08% 命中、-3.99% ROI，`production_integration_allowed=false`。`2324`--`2526` 已不再是 untouched holdout；修订模型必须预先冻结新的未来验证区间。

`football_data_project_links.py` 是例外的事后审计工具：它只读 operational SQLite，但会使用已结算比分、开球时间和胜平负赔率指纹建立一对一链接，并把结果写入隔离研究库。当前审计链接 732/742 场（98.65%），只证明两个历史库的身份重叠；该链接不能用于 known-at 目标映射、模型特征或生产决策。

## 严格让球研究边界

严格逐场研究的当前目标是覆盖率不低于 65%、命中率不低于 70%，尚未达成。权威结果在 `data/handicap_independent_strategy_audit.md`：当前生产透明规则为 1001/1344 出手、74.48% 覆盖、58.34% 命中；全历史覆盖达标的合法最高前沿为 882/1344 出手、65.62% 覆盖、59.75% 命中。

任何新候选都必须整期先预测、再读取该期结算；禁止预热跳过、冻结区块、期内排名或配额、Exact Block Walk、赛果反推，以及读取胜平负/比分最终输出。历史目标映射只能使用决策时点已知的身份信息，不能使用比分或目标比赛实际阵容。

## 修改时的最小检查

- 代码级应用变更同步提升 `data/app.py` 的 `APP_VERSION` 和 `start_app.bat` 的 `_v=`。
- 勾选批量操作存在 `selected_match_ids` 时，不得改写未选比赛。
- 三套基础模型继续隔离；策略层不得把另一策略的最终写回字段当输入。
- 离线研究模块不得导入生产推荐链，也不得写入 `data/football_data.db`。
- 改动 prediction run、feature snapshot 或结算逻辑时，必须保留赛前 canonical 证据链。
