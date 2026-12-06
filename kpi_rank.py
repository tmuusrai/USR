"""
KPI 排名查詢模組：處理「哪5件課程數/修課人數最多」類型的問題。

用法：
    from kpi_rank import try_kpi_ranking_answer
    answer = try_kpi_ranking_answer("114年哪5件計畫開設課程數最多", year="114")
    # 回傳 str（已格式化）或 None（非排名查詢）
"""
import re
import json
from pathlib import Path

# ── 排名查詢偵測 ────────────────────────────────────────────
# 命中條件：同時包含「排名意圖」與「KPI 指標」
_RANK_INTENT_RE = re.compile(
    r'前\s*\d+\s*(?:名|件|個|所|間)'
    r'|哪\s*\d+\s*(?:件|個|所|間|名)'
    r'|(?:最多|最高|最大|最少|最低)的?\s*(?:\d+\s*(?:件|個|名))?'
    r'|排名|排行|名列前茅'
)
_KPI_METRIC_RE = re.compile(
    r'課程數?|開設課程|開課數?|門次|門課'
    r'|修課[人學生]?數?|修課人次|選課|修課學生'
)

# ── KPI 索引載入（延遲，全域快取）──────────────────────────
_KPI_CACHE: dict[str, dict] = {}

def _load_kpi(year: str) -> dict:
    if year not in _KPI_CACHE:
        path = Path(__file__).parent / "114_output" / f"kpi_index_{year}.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                _KPI_CACHE[year] = json.load(f)
        else:
            _KPI_CACHE[year] = {}
    return _KPI_CACHE[year]


def _extract_top_n(question: str, default: int = 5) -> int:
    m = re.search(r'前\s*(\d+)|哪\s*(\d+)', question)
    if m:
        v = int(m.group(1) or m.group(2))
        return max(1, min(v, 20))
    return default


def try_kpi_ranking_answer(question: str, year: str = "114") -> str | None:
    """
    若問題是課程數/修課人數排名查詢，回傳格式化答案；否則回傳 None。
    """
    if not _RANK_INTENT_RE.search(question):
        return None
    if not _KPI_METRIC_RE.search(question):
        return None

    kpi = _load_kpi(year)
    if not kpi:
        return None

    top_n = _extract_top_n(question)

    # 判斷主要排名依據
    ask_enroll = bool(re.search(r'修課|選課|人次|學生人數|修課人數', question))
    ask_course = bool(re.search(r'課程數?|開設課程|開課|門次|門課', question))

    # 兩者都有（如原始問題「課程數或修課學生人數最多」）→ 分開各排一次
    if ask_enroll and ask_course:
        return _dual_ranking(kpi, top_n, year)
    elif ask_enroll:
        return _single_ranking(kpi, top_n, "enrollment", "修課人數", year)
    else:
        return _single_ranking(kpi, top_n, "course_count", "課程數", year)


def _single_ranking(kpi: dict, top_n: int, field: str, label: str, year: str) -> str:
    ranked = sorted(
        ((v[field], k, v) for k, v in kpi.items() if v.get(field)),
        reverse=True,
    )[:top_n]

    if not ranked:
        return f"目前資料庫中找不到足夠的{label}資料，無法排名。"

    lines = [f"**{year}年{label}前 {len(ranked)} 名計畫：**\n"]
    for i, (val, key, info) in enumerate(ranked, 1):
        school = info.get("school", "")
        plan   = info.get("plan", "")
        other_field = "enrollment" if field == "course_count" else "course_count"
        other_label = "修課人數" if field == "course_count" else "課程數"
        other_val = info.get(other_field)
        note = f"（{other_label}：{other_val}）" if other_val else ""
        lines.append(f"{i}. **{school}：{plan}**  \n   {label}：**{val}** {note}")

    return "\n".join(lines)


def _dual_ranking(kpi: dict, top_n: int, year: str) -> str:
    """同時列出課程數排名與修課人數排名（原始問題是「課程數或修課人數最多」）。"""
    by_course = sorted(
        ((v["course_count"], k, v) for k, v in kpi.items() if v.get("course_count")),
        reverse=True,
    )[:top_n]
    by_enroll = sorted(
        ((v["enrollment"], k, v) for k, v in kpi.items() if v.get("enrollment")),
        reverse=True,
    )[:top_n]

    lines = [f"**{year}年課程開設數前 {len(by_course)} 名：**\n"]
    for i, (val, key, info) in enumerate(by_course, 1):
        enroll = info.get("enrollment")
        note = f"（修課人數：{enroll}）" if enroll else ""
        lines.append(f"{i}. **{info['school']}：{info['plan']}**  \n   課程數：**{val}** {note}")

    lines.append(f"\n**{year}年修課人數前 {len(by_enroll)} 名：**\n")
    for i, (val, key, info) in enumerate(by_enroll, 1):
        course = info.get("course_count")
        note = f"（課程數：{course}）" if course else ""
        lines.append(f"{i}. **{info['school']}：{info['plan']}**  \n   修課人數：**{val}** {note}")

    return "\n".join(lines)
