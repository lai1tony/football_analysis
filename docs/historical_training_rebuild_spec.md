# 历史训练库重建规格与采集粒度说明

本文件定义如何在另一套环境中迁移或重建隔离的历史训练数据库，明确原始采集粒度、SQLite 表粒度、训练样本粒度、产物目录和验收标准。

## 一、适用范围与边界

该训练库是 Football-Data 离线研究管线的基础存储，供特征工程和模型训练使用。

它不等同于：

- 生产采集库 `data/football_data.db`
- 500.com 完整历史采集库
- 生产预测或生产亚洲盘口策略的数据源

权威实现文件为：

- `data/football_data_training_config.py`
- `data/football_data_training_store.py`
- `requirements-training.txt`

默认产物根目录为：

`data/historical_training_artifacts/`

## 二、产物目录结构

```
historical_training_artifacts/
├── raw/football_data/<DIVISION>_<SEASON>.csv
├── raw/football_data_manifest.json
├── soccerdata/config/league_dict.json
├── historical_odds_training.db
├── parquet/matches.parquet
├── parquet/market_quotes.parquet
├── parquet/handicap_training_examples.parquet
├── reports/soccerdata_validation.json
├── reports/training_store_report.json
├── models/
└── reports/
```

如果要求可复现，直接复制整个产物根目录，包括原始 CSV、manifest、SQLite、Parquet、报告和模型/冻结产物。

如果重新构建，原始文件从以下地址下载：

`https://www.football-data.co.uk/mmz4281/<season>/<division>.csv`

`football_data_manifest.json` 记录：

- 下载地址
- 相对路径
- SHA-256
- 文件字节数
- 数据行数
- 原始列名
- 获取时间

## 三、采集与数据库粒度

| 层级 | 粒度 | 主键或唯一约束 | 主要内容 |
|---|---|---|---|
| `source_files` | 一个联赛代码 × 一个赛季的源文件 | 主键 `(division, season)` | 地址、路径、SHA-256、字节数、行数、列名、获取时间 |
| `matches` | 一场比赛 | `match_id`；同时约束 联赛 × 赛季 × 比赛日期 × 主队 × 客队 唯一 | 联赛、核心联赛标记、本地开球时间、时区、球队、最终比分、结果、源比赛 ID、源文件哈希 |
| `market_quotes` | 一场比赛 × 一个市场 × 一个阶段 × 一家博彩公司 × 一个盘口 | 比赛 × 市场类型 × 阶段 × 博彩公司 × 盘口唯一 | 亚洲盘口、胜平负、大小球赔率；阶段只能是 `early` 或 `close` |
| `handicap_training_examples` | 一场比赛 × 一个阶段 | 主键 `(match_id, phase)` | 亚洲盘口输入、可选胜平负/大小球输入、最终比分、结算状态、整数标签 |

### 3.1 源文件粒度

每个源文件对应一个联赛代码和一个赛季，例如：

`E0_2324.csv`

因此源文件层级不是“一场比赛一个文件”，而是：

> 一个联赛 × 一个赛季 = 一个源文件记录。

### 3.2 比赛粒度

`matches` 每一行对应一场已结束的比赛。

比赛身份由以下字段确定：

- `division`
- `season`
- `match_date`
- `home_team`
- `away_team`

`match_id` 由这些身份字段生成。最终比分和结果来自源文件，不能从后续预测或结算数据补写。

### 3.3 赔率粒度

`market_quotes` 每一行对应一个具体报价组合：

> 比赛 × 市场类型 × 阶段 × 博彩公司 × 盘口

支持的市场包括：

- `asian_handicap`：亚洲盘口
- `wdl`：胜平负
- `totals`：大小球

阶段含义：

- `early`：早盘
- `close`：临近开赛或收盘盘

同一场比赛、同一市场、同一家公司，只要盘口不同，就属于不同记录。

### 3.4 训练样本粒度

`handicap_training_examples` 每一行对应：

> 一场比赛 × 一个阶段

最多为同一场比赛生成两条样本：

- 一条 `early`
- 一条 `close`

只有同时满足以下条件，才会生成训练样本：

1. 比赛有最终主队和客队进球数；
2. 对应阶段存在有效亚洲盘口；
3. 亚洲盘口盘口值和双方赔率可解析。

胜平负、大小球、早盘字段属于可选输入。缺失时保留为 SQL `NULL`，不得填造默认值。

## 四、联赛与赛季范围

联赛名称、标准名称、时区和核心联赛标记均来自：

`data/football_data_training_config.py` 中的 `LEAGUES`。

不要在迁移环境中手工重新定义这些内容。

默认赛季起点为 1993 年，终点由 `complete_season_codes()` 计算为最近一个完整赛季。重现冻结实验时，应显式指定联赛和赛季，避免当前日期变化导致范围变化。

当前核心联赛代码为：

`E0, E1, D1, D2, I1, SP1, F1, F2, N1, P1`

其他联赛可以扩展，但不能在核心实验中无提示地混入。

## 五、重建命令

在仓库根目录执行：

```powershell
python -m pip install -r requirements-training.txt
python data/football_data_training_store.py --artifact-root data/historical_training_artifacts download --start-year 1993 --end-year <last-complete-start-year>
python data/football_data_training_store.py --artifact-root data/historical_training_artifacts build
```

也可以使用合并命令：

```powershell
python data/football_data_training_store.py --artifact-root data/historical_training_artifacts all --start-year 1993 --end-year <last-complete-start-year>
```

按范围重建时，可以重复传入：

- `--division E0`
- `--season 2324`

构建器会：

1. 先写入临时 SQLite 文件；
2. 完成后原子替换正式数据库；
3. 导出三张 Parquet 表；
4. 写入 `soccerdata_validation.json`；
5. 写入 `training_store_report.json`。

## 六、等价性与可复现要求

最强的等价性检查依次包括：

1. 原始 CSV 字节完全一致，manifest 中的 SHA-256 一致；
2. `soccerdata_validation.json` 中的行数校验一致；
3. SQLite schema 一致，且 `schema_version = 1`；
4. 按市场类型/阶段、样本阶段/联赛、日期范围、结算状态统计的数量一致；
5. 如要求字节级一致，三张 Parquet 的行数和内容哈希也必须一致。

重新从公共网站下载文件只能称为“重建”，不能称为“原库等价迁移”。上游修订、文件缺失、编码变化或球队改名，都可能导致数据变化，即使代码没有变化。

## 七、二级历史产物

研究扩展使用的 JSON 文件与基础训练库分离。应通过对应脚本重建，例如：

- `rebuild_historical_football_data_matches.py`
- `rebuild_historical_handicap_market.py`
- `rebuild_historical_handicap_trajectory.py`
- `rebuild_historical_handicap_bid3_trajectory.py`
- `rebuild_historical_understat_matches.py`
- `rebuild_historical_elo_ratings.py`
- `rebuild_historical_espn_lineups.py`
- `rebuild_historical_espn_player_stats.py`
- `rebuild_historical_european_trajectory.py`

这些产物有各自的覆盖范围和时间截点，不能仅凭基础 SQLite 重建结果推断它们已经重建完成。

Transfermarkt/Elo 历史特征必须保持无标签约束：

- 目标映射不能使用目标比赛比分；
- 目标映射不能使用目标比赛出场记录；
- 国家队候选池只能使用更早比赛；
- 评分时间必须早于对应 issue 的冻结截点；
- 结算后的跨库关联结果不能作为训练特征。

## 八、SQLite 验收检查

对重建后的 SQLite 执行：

```sql
PRAGMA foreign_keys;
PRAGMA integrity_check;
SELECT COUNT(*) FROM source_files;
SELECT COUNT(*) FROM matches;
SELECT market_type, phase, COUNT(*) FROM market_quotes
GROUP BY market_type, phase ORDER BY market_type, phase;
SELECT phase, COUNT(*) FROM handicap_training_examples
GROUP BY phase ORDER BY phase;
SELECT phase, home_settlement_state, COUNT(*)
FROM handicap_training_examples
GROUP BY phase, home_settlement_state
ORDER BY phase, home_settlement_state;
SELECT MIN(match_date), MAX(match_date) FROM matches;
```

必须满足：

- `PRAGMA integrity_check` 返回 `ok`；
- 每条赔率都能关联到已存在的比赛；
- 每条训练样本都能关联到已存在的比赛；
- 每条训练样本都有最终比分、亚洲盘口盘口值、双方亚洲赔率、结算状态和标签；
- `home_label` 映射为：全赢 0、半赢 1、走盘 2、半输 3、全输 4；
- `phase` 只能是 `early` 或 `close`；
- 发现源文件下载失败或部分缺失时，必须先检查 manifest，不能直接用于可信训练。

## 九、迁移到另一环境时应携带的内容

建议携带：

- 仓库源代码；
- `requirements-training.txt`；
- 原始 CSV；
- `football_data_manifest.json`；
- SQLite、Parquet 和报告；
- 冻结模型与 holdout manifest；
- 本次使用的完整命令行范围。

不要把以下内容作为训练迁移包的一部分：

- 凭据；
- `.env`；
- 生产 SQLite；
- 日志；
- 临时构建文件；
- 虚拟环境和构建输出。
