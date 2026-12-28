# 数据源实测与整改记录

检测日期：2026-12-27（北京时间）。范围为当前 Python 采集客户端、字段解析与统一补采入口。

| 原来源 | 实测结论 | 已实施整改 | 有效样本 |
|---|---|---|---|
| Transfermarkt | 浏览器与 AnySearch 同源兜底可取得完整总身价；浏览器搜索页存在间歇空页面，普通 HTTP 返回 202 且无总额 | 保留原来源；修复 `€1.14B.` 后句点导致将 `Squad size: 28` 误读为身价的错误；部分球员金额不能晋升为全队总身价 | 阿森纳 1330.0 百万欧元；切尔西 1140.0 百万欧元；切尔西修复后两条链一致 |
| Flashscore | 两个当日英国站赛事页可访问，但旧阵容 DOM 解析返回空名单 | 保留 `mid` 参数；空阵容保持缺失；修复并接入免费 RotoWire 备用，按双方球队和北京时间日期匹配，分别提取首发、缺阵、停赛、出战存疑 | RotoWire：考文垂—切尔西（2026-12-27）与水晶宫—阿森纳（2026-12-28）均取得双方 11 人名单及具体伤停；错误对赛被拒绝 |
| Understat | 英超、西甲及旧赛季页面均为维护占位，正文 `We will come back soon`，没有球队统计 | 原站失败后转免费 Football Charts；保留真实 provider、source_url、data_as_of；核验赛季、统计列、有限非负数与场次；统一补采和 xG 特征使用同一接口 | 英超、西甲各 20 队，数据截至分别为 2026-12-26、2026-12-21；六个支持联赛的公开表均已访问验证 |

替补入口为 `https://www.rotowire.com/soccer/lineups.php` 与 `https://www.football-charts.com/leagues/england/premier-league/xg-table`，通过普通免费网页请求获取，应用无需增加付费 API Key。球队身价继续以 Transfermarkt 为来源。

统一 xG 入口对阿森纳／切尔西、巴塞罗那／皇家马德里的验证均返回完整双方数据，补采 success=True、特征 coverage=1，并保留实际来源及截止日期。该验证复用此前真实请求产生的有效缓存；独立实时请求结果另见 Understat 探测文件。

实测证据：

- [Transfermarkt 修复前后](source_health_artifacts/transfermarkt_probe.json)
- [Flashscore 与 RotoWire](source_health_artifacts/flashscore_probe.json)
- [Understat 与 Football Charts](source_health_artifacts/understat_probe.json)
- [统一入口与特征](source_health_artifacts/integration_probe.json)

155 项回归测试全部通过，覆盖源客户端、无效输入、错误对赛、空阵容、来源标记、采集质量、模型隔离、大小球和历史兼容。最终新增联赛标题、canonical 页面与未来数据日期校验后，强制实时刷新英超、西甲仍各取得 20 队数据。已补入公开表中核实的 Manchester Utd、Dortmund、Ath Bilbao 等球队标题，避免中文队名匹配缺失。应用版本为 `Ver20261227-04`；Windows 安装依赖补充 tzdata，用于 RotoWire 的 ET／北京时间转换。

检测结果限于记录中的日期与样本。Flashscore 的旧 DOM 适配仍无法可靠提取名单，当前由备用链补齐。Football Charts 的 xG 模型口径与 Understat 可能不同，因此结果显式保留提供方，便于后续比较。重新启动应用、重新采集后使用更新链路。
