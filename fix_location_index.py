"""
修正 114_output/location_index.json 的三個問題：
1. 合併重複計畫（計畫名稱僅空格不同，產生兩個 key）
2. 修正 district vs county 衝突（如六龜區→屏東縣 應改為 高雄）
3. 正規化縣市格式（高雄市 → 高雄）

執行方式：
    cd WEB && python fix_location_index.py
"""
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

LOCATION_PATH = Path("114_output/location_index.json")

# ── district 優先縣市（若 district 明確在某縣市，以此覆蓋 county）────────
DISTRICT_COUNTY_OVERRIDE: dict[str, str] = {
    # 高雄市山區各區（原高雄縣）
    "六龜區": "高雄", "旗山區": "高雄", "美濃區": "高雄",
    "甲仙區": "高雄", "杉林區": "高雄", "茂林區": "高雄",
    "桃源區": "高雄", "那瑪夏區": "高雄", "內門區": "高雄",
    "田寮區": "高雄", "燕巢區": "高雄", "阿蓮區": "高雄",
    # 屏東縣
    "新園鄉": "屏東", "佳冬鄉": "屏東", "琉球鄉": "屏東",
    "牡丹鄉": "屏東", "來義鄉": "屏東", "霧台鄉": "屏東",
    "泰武鄉": "屏東",
}

# ── 縣市格式正規化（帶市/縣後綴 → 短名）────────────────────────────────
COUNTY_NORMALIZE: dict[str, str] = {
    "臺北市": "台北", "台北市": "台北",
    "新北市": "新北",
    "基隆市": "基隆",
    "桃園市": "桃園",
    "新竹市": "新竹", "新竹縣": "新竹",
    "苗栗縣": "苗栗",
    "臺中市": "台中", "台中市": "台中",
    "彰化縣": "彰化",
    "南投縣": "南投",
    "雲林縣": "雲林",
    "嘉義市": "嘉義", "嘉義縣": "嘉義",
    "臺南市": "台南", "台南市": "台南",
    "高雄市": "高雄",
    "屏東縣": "屏東",
    "臺東縣": "台東", "台東縣": "台東",
    "花蓮縣": "花蓮",
    "宜蘭縣": "宜蘭",
    "澎湖縣": "澎湖",
    "金門縣": "金門",
    "連江縣": "馬祖",
}


def _normalize_plan_key(key: str) -> str:
    """統一計畫名稱的全形/半形標點與空格，作為重複比較基準。"""
    s = re.sub(r'[\s　]+', '', key)
    s = s.replace('：', ':')                             # 全形冒號
    s = s.replace('，', ',')                             # 全形逗號
    s = s.replace('·', '·').replace('•', '·')           # 中點
    s = s.replace('–', '-').replace('—', '-').replace('─', '-')   # 破折號
    s = s.replace('「', '"').replace('」', '"')          # 書名引號
    return s


def fix_location_index():
    with open(LOCATION_PATH, encoding="utf-8") as f:
        data = json.load(f)

    for year in list(data.keys()):
        plans: dict = data[year].get("plans", {})
        fix_count = {"county_norm": 0, "district_override": 0, "merge": 0}

        # ── Step 1：縣市格式正規化 ────────────────────────────────────────
        for key, plan_data in plans.items():
            for field in plan_data.get("fields", []):
                raw = field.get("county", "")
                normalized = COUNTY_NORMALIZE.get(raw, raw)
                if normalized != raw:
                    field["county"] = normalized
                    fix_count["county_norm"] += 1

        # ── Step 2：district vs county 衝突修正 ──────────────────────────
        for key, plan_data in plans.items():
            for field in plan_data.get("fields", []):
                dist = field.get("district", "")
                correct = DISTRICT_COUNTY_OVERRIDE.get(dist, "")
                if correct and field.get("county", "") != correct:
                    old = field.get("county", "")
                    field["county"] = correct
                    fix_count["district_override"] += 1
                    print(f"  [修正] {key[:45]}…  {dist}: {old!r} → {correct!r}")

        # ── Step 3：合併重複計畫（以正規化後的 key 為基準）────────────────
        # 建立 normalized_key → canonical_key（取原始 key 中最短者為代表）
        norm_to_keys: dict[str, list[str]] = defaultdict(list)
        for key in plans:
            norm_to_keys[_normalize_plan_key(key)].append(key)

        to_delete: set[str] = set()
        for norm, keys in norm_to_keys.items():
            if len(keys) <= 1:
                continue
            # 以欄位最多的版本為主；若相等，取名稱最短的
            canonical = max(keys, key=lambda k: len(plans[k].get("fields", [])))
            duplicates = [k for k in keys if k != canonical]

            # 合併 fields（去重：以 location 字串為 key）
            seen_locs: set[str] = set()
            merged_fields: list[dict] = []
            for f in plans[canonical].get("fields", []):
                loc = f.get("location", "")
                if loc not in seen_locs:
                    seen_locs.add(loc)
                    merged_fields.append(f)

            for dup_key in duplicates:
                for f in plans[dup_key].get("fields", []):
                    loc = f.get("location", "")
                    if loc not in seen_locs:
                        seen_locs.add(loc)
                        merged_fields.append(f)
                to_delete.add(dup_key)
                fix_count["merge"] += 1

            plans[canonical]["fields"] = merged_fields
            print(f"  [合併] {canonical[:50]}…")
            for dup in duplicates:
                print(f"    ← 刪除：{dup[:50]}…")

        for key in to_delete:
            del plans[key]

        print(f"\n{year} 年修正結果：")
        print(f"  縣市格式正規化：{fix_count['county_norm']} 筆")
        print(f"  district 覆蓋修正：{fix_count['district_override']} 筆")
        print(f"  重複計畫合併：{fix_count['merge']} 組")
        print(f"  修正後計畫總數：{len(plans)}")

    with open(LOCATION_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n已更新：{LOCATION_PATH}")


if __name__ == "__main__":
    fix_location_index()
