from __future__ import annotations

import argparse
import json

from collection_repository import init_db
from collection_service import rerun_summary_review
from config_service import reload_env_to_os


def main() -> None:
    parser = argparse.ArgumentParser(
        description="仅使用已保存的采集数据重新执行摘要完整性复核，不重新抓取赛事页面。"
    )
    parser.add_argument("--issue", required=True, help="期号，例如 26188")
    parser.add_argument(
        "--match-id",
        action="append",
        default=[],
        help="只复核指定场次，可重复传入；不传则复核该期全部场次。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="调用摘要模型并显示结果，但不写回 analyses。",
    )
    args = parser.parse_args()

    init_db()
    reload_env_to_os()
    result = rerun_summary_review(
        args.issue,
        match_ids=args.match_id,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
