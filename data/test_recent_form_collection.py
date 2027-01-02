import json
import unittest

import collection_service as service


def record(date, home="主队", away="对手", score="2-1", half="1-0", handicap="-0.5", fid=""):
    fid_attr = f' fid="{fid}"' if fid else ""
    return (
        f'<tr{fid_attr}><td>英甲</td><td>{date}</td><td class="dz">'
        f'<a href="./shuju-100.shtml"><span class="dz-l"><span class="gray">[3]</span>{home}</span>'
        f'<em>{score}</em><span class="dz-r">{away}<span class="gray">[8]</span></span></a></td>'
        f'<td>{handicap}</td><td>{half}</td><td>胜</td><td>赢</td><td>大</td></tr>'
    )


def section(section_id, team, rows):
    return (
        f'<div id="{section_id}"><strong class="team_name">{team}</strong><table>'
        '<tr><th>赛事</th><th>比赛日期</th><th>主队 比分 客队</th><th>盘口</th>'
        '<th>半场</th><th>赛果</th><th>盘路</th><th>大小</th></tr>'
        + rows + '</table></div>'
    )


class RecentFormCollectionTests(unittest.TestCase):
    def setUp(self):
        self.match = {"match_id": "999", "home_team": "主队", "away_team": "客队",
                      "kickoff_at": "2027-01-02 04:00:00"}

    def test_collects_four_groups_and_focal_team_statistics(self):
        html = section("team_zhanji1_1", "主队", record("26-12-30") + record("26-12-26", "对手", "主队", "3-0"))
        html += section("team_zhanji1_0", "客队", record("26-12-30", "对手", "客队", "1-1"))
        html += section("team_zhanji2_1", "主队", record("26-12-30") + record("26-12-26", "对手", "主队"))
        html += section("team_zhanji2_0", "客队", record("26-12-30", "对手", "客队", "1-1") + record("26-12-26", "客队", "对手"))
        details = service.extract_recent_form_details(html, self.match)
        self.assertEqual(set(details), {"home_recent", "away_recent", "home_home", "away_away"})
        group = details["home_recent"]
        self.assertEqual(len(group["records"]), 2)
        self.assertEqual(group["records"][0]["home_team"], "主队")
        self.assertEqual(group["records"][0]["half_time"], "1-0")
        self.assertEqual(group["records"][0]["handicap"], "-0.5")
        self.assertEqual(group["records"][1]["result"], "负")
        self.assertEqual(group["summary"], {"count": 2, "wins": 1, "draws": 0, "losses": 1,
                          "goals_for": 2, "goals_against": 4, "goal_difference": -2, "win_rate": 50.0})
        self.assertEqual(len(details["home_home"]["records"]), 1)
        self.assertEqual(len(details["away_away"]["records"]), 1)

    def test_recent_wide_table_uses_headers_and_chinese_handicap(self):
        html = '<div id="team_zhanji1_1"><strong class="team_name">主队</strong><table>'
        html += '<tr><th>赛事</th><th>比赛日期</th><th>主队 比分 客队</th><th>半场</th><th>赛果</th><th>平均欧指</th><th>澳门 终盘 初盘</th><th>盘路</th><th>大小</th><th>备注</th></tr>'
        html += '<tr><td>英甲</td><td>26-12-30</td><td class="dz"><span class="dz-l">对手</span><em>0- 5</em><span class="dz-r">主队</span></td><td>0- 3</td><td>胜</td><td>4.7 3.5 1.7</td><td><span>0.87</span><span class="table_pl_center">受半球/一球</span><span>0.97</span></td><td>赢</td><td>大</td><td>-</td></tr></table></div>'
        row = service.extract_recent_form_details(html, self.match)["home_recent"]["records"][0]
        self.assertEqual(row["score"], "0-5")
        self.assertEqual(row["half_time"], "0-3")
        self.assertEqual(row["handicap"], "0.75")
        self.assertEqual(row["handicap_result"], "赢")
        self.assertEqual(row["over_under"], "大")

    def test_excludes_current_future_unplayed_bad_dates_and_other_teams(self):
        rows = record("27-01-02") + record("27-01-03") + record("26-12-30", score="VS")
        rows += record("26-13-30") + record("26-12-30", "别人", "另一队")
        rows += record("26-12-29", score="1-1", half="VS", handicap="-")
        details = service.extract_recent_form_details(section("team_zhanji1_1", "主队", rows), self.match)
        self.assertEqual(len(details["home_recent"]["records"]), 1)
        row = details["home_recent"]["records"][0]
        self.assertEqual(row["date"], "2026-12-29")
        self.assertEqual(row["half_time"], "")
        self.assertEqual(row["handicap"], "")

    def test_limits_sorts_and_deduplicates_by_match(self):
        rows = ''.join(record(f"26-12-{day:02d}") for day in range(1, 14)) + record("26-12-13")
        group = service.extract_recent_form_details(section("team_zhanji1_1", "主队", rows), self.match)["home_recent"]
        self.assertEqual(len(group["records"]), 10)
        self.assertEqual(group["records"][0]["date"], "2026-12-13")
        self.assertEqual(group["records"][-1]["date"], "2026-12-04")
        self.assertEqual(group["summary"]["count"], 10)

    def test_empty_or_missing_cutoff_keeps_statistics_missing(self):
        group = service.extract_recent_form_details("", self.match)["home_recent"]
        self.assertEqual(group["records"], [])
        self.assertEqual(group["summary"], {})
        self.assertEqual(service.extract_recent_form_details(section("team_zhanji1_1", "主队", record("26-12-30")), {})["home_recent"]["records"], [])

    def test_rejects_wrong_team_page_and_accepts_known_alias_without_match_id(self):
        html = section("team_zhanji1_1", "别的队", record("26-12-30", "别的队", "对手"))
        group = service.extract_recent_form_details(html, self.match)["home_recent"]
        self.assertEqual(group["records"], [])
        self.assertEqual(group["team"], "主队")
        html = section("team_zhanji1_1", "曼彻斯特联", record("26-12-30", "曼彻斯特联", "对手"))
        group = service.extract_recent_form_details(html, {"home_team": "曼联", "kickoff_at": "2027-01-02 04:00:00"})["home_recent"]
        self.assertEqual(len(group["records"]), 1)
        self.assertEqual(group["team"], "曼彻斯特联")

    def test_loughgall_list_name_matches_500_recent_and_home_records(self):
        html = section("team_zhanji1_1", "拉夫格尔", record("26-12-26", "阿尔马城", "拉夫格尔", "4-2"))
        html += section("team_zhanji2_1", "拉夫格尔", record("26-12-19", "拉夫格尔", "拉夫利兰流浪者", "3-0"))
        match = {"match_id": "1434432", "home_team": "劳夫哥尔", "away_team": "皇后大学",
                 "kickoff_at": "2027-01-02 03:45:00"}
        details = service.extract_recent_form_details(html, match)
        for key in ("home_recent", "home_home"):
            self.assertEqual(len(details[key]["records"]), 1)
            self.assertNotIn("note", details[key])
        self.assertEqual(details["home_recent"]["summary"]["goals_for"], 2)
        self.assertEqual(details["home_home"]["summary"]["goals_for"], 3)
        wrong_page = section("team_zhanji1_1", "拉夫利兰流浪者", record("26-12-19", "拉夫利兰流浪者", "对手"))
        self.assertEqual(service.extract_recent_form_details(wrong_page, match)["home_recent"]["records"], [])

    def test_current_fixture_id_matches_abbreviated_500_list_names(self):
        fixture = record(
            "27-01-01", "米尔沃尔", "狼队", score="2-0", half="1-0", handicap="-0.25", fid="1426354",
        )
        html = section(
            "team_zhanji1_1", "米尔沃尔",
            fixture + record("26-12-30", "米尔沃尔", "朴茨茅斯", score="4-2"),
        )
        html += section(
            "team_zhanji1_0", "狼队",
            fixture + record("26-12-30", "沃特福德", "狼队", score="0-0"),
        )
        html += section(
            "team_zhanji2_1", "米尔沃尔",
            record("26-12-30", "米尔沃尔", "朴茨茅斯", score="4-2"),
        )
        html += section(
            "team_zhanji2_0", "狼队",
            record("26-12-30", "沃特福德", "狼队", score="0-0"),
        )
        match = {"match_id": "1426354", "home_team": "米尔沃", "away_team": "伍尔弗",
                 "kickoff_at": "2027-01-01 20:30:00"}

        details = service.extract_recent_form_details(html, match)

        for key in ("home_recent", "away_recent", "home_home", "away_away"):
            self.assertEqual(len(details[key]["records"]), 1, key)
            self.assertNotIn("note", details[key])
        self.assertEqual(details["home_recent"]["team"], "米尔沃尔")
        self.assertEqual(details["home_recent"]["records"][0]["home_team"], "米尔沃尔")
        self.assertEqual(details["away_recent"]["team"], "狼队")
        self.assertEqual(details["away_recent"]["records"][0]["away_team"], "狼队")

    def test_build_sections_exposes_details_and_old_rows_remain_compatible(self):
        details = service.extract_recent_form_details("", self.match)
        row = {"recent_form_details": json.dumps(details, ensure_ascii=False), "recent_form_home": "旧摘要"}
        first = service.build_sections(row)[0]
        self.assertEqual(first["recent_form_details"], details)
        self.assertEqual(service.build_sections({})[0]["recent_form_details"], {})
        self.assertEqual(service.build_sections({"recent_form_details": "invalid"})[0]["recent_form_details"], {})


if __name__ == "__main__":
    unittest.main()
