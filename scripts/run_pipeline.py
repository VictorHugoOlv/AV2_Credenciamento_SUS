"""Orquestrador completo: Bronze -> Prata -> Ouro/ML -> Data Warehouse (Supabase)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.etl_bronze import run_bronze
from src.etl_gold import run_gold
from src.etl_silver import run_silver
from src.load_dw import load_dw


def main() -> int:
    parser = argparse.ArgumentParser(description="Executa pipeline completo no Supabase.")
    parser.add_argument("--max-ig-posts", type=int, default=100, help="Limite de posts do Instagram.")
    parser.add_argument("--skip-ig-api", action="store_true", help="Reaproveita JSON bruto existente.")
    parser.add_argument("--skip-dw", action="store_true", help="Executa apenas Bronze/Prata/Ouro no Storage.")
    args = parser.parse_args()

    print("=== [1/4] Camada BRONZE ===")
    bronze_res = run_bronze(max_ig_posts=args.max_ig_posts, skip_instagram_api=args.skip_ig_api)
    print(json.dumps(bronze_res, ensure_ascii=False, indent=2))

    print("\n=== [2/4] Camada PRATA ===")
    silver_res = run_silver()
    print(json.dumps(silver_res, ensure_ascii=False, indent=2))

    print("\n=== [3/4] Camada OURO + ML/NLP ===")
    gold_res = run_gold()
    print(json.dumps(gold_res, ensure_ascii=False, indent=2))

    if args.skip_dw:
        print("\n=== [4/4] Data Warehouse pulado (--skip-dw) ===")
        return 0

    print("\n=== [4/4] Data Warehouse (Star Schema no Supabase Postgres) ===")
    dw_res = load_dw()
    print(json.dumps(dw_res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
