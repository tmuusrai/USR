"""
從 114md/ 所有成果報告書中抽取課程數與修課人數，
輸出 114_output/kpi_index_114.json。

執行方式：
    cd WEB && python build_kpi_index.py
"""
import re
import json
from pathlib import Path

MD_DIR   = Path("114md")
OUT_FILE = Path("114_output/kpi_index_114.json")

# ── 正則：摘要段落的「X 門課，Y 人次」格式 ──────────────────
_COURSE_COUNT_RE = re.compile(
    r'(?:共(?:計)?|總開課數為?|開設|納入)[^\d]{0,10}(\d{1,4})\s*門'
)
_ENROLL_SUM_RE = re.compile(
    r'修課[^，。；\n]{0,20}?(\d{2,5})\s*人次'
    r'|(\d{2,5})\s*人次[^，。；\n]{0,10}修課'
    r'|【修課學生】[^\d]{0,5}(\d{2,5})'
    r'|修課學生[^\d]{0,10}(\d{2,5})'
)
_ENROLL_SUM_RE2 = re.compile(
    r'修課[^\n]*?(\d{2,5})\s*人'
)

# ── 正則：表格逐行格式 课程名稱: / 修課人數: ──────────────────
_ROW_COURSE_RE = re.compile(r'^課程名稱[:：]', re.MULTILINE)
_ROW_ENROLL_RE = re.compile(r'^修課人數[:：]\s*(\d+)', re.MULTILINE)

# ── 從 md 文字中抽取學校名稱與計畫名稱 ────────────────────────
_SCHOOL_RE = re.compile(r'學校名稱[　\s：:]+(\S[^\n]*)')
_PLAN_RE   = re.compile(r'計畫名稱[　\s：:]+(\S[^\n]*)')

def _clean_name(s: str) -> str:
    s = s.strip()
    s = re.sub(r'\s+', '', s)                       # 移除內部空白
    s = re.sub(r'\(1\d{2}USR[^)]*\)', '', s)        # 移除計畫編號 (114USR-...)
    s = re.sub(r'\(\d+\)$', '', s)                  # 移除尾部 (1)(2)
    return s.strip('_').strip()

def _extract_plan_key(text: str, filename: str):
    """從內文解析 '學校名：計畫名'；失敗時回落到檔名。"""
    school = plan = ""
    m_s = _SCHOOL_RE.search(text[:1500])
    m_p = _PLAN_RE.search(text[:1500])
    if m_s:
        school = _clean_name(m_s.group(1).split('\n')[0])
    if m_p:
        plan = _clean_name(m_p.group(1).split('\n')[0])

    # 學校名有時出現多次，取最長的（前幾行可能有縮寫）
    school_hits = _SCHOOL_RE.findall(text[:3000])
    if school_hits:
        candidates = [_clean_name(h.split('\n')[0]) for h in school_hits]
        school = max(candidates, key=len)

    if not school or not plan:
        # 回落：用檔名解析
        stem = Path(filename).stem
        stem = re.sub(r'\(1\d{2}USR[^)]*\)', '', stem)
        stem = re.sub(r'\(\d+\)$', '', stem).strip('_')
        parts = stem.split('_', 1)
        if len(parts) == 2:
            school = school or parts[0]
            plan   = plan   or parts[1]

    return school, plan


def _extract_kpi(text: str):
    """從文字中提取 (課程數, 修課總人數)；若找不到則回傳 (None, None)。"""

    # ── 1. 優先用摘要段落的明確數字 ────────────────────────
    # 先找「課程數」
    course_count = None
    for m in _COURSE_COUNT_RE.finditer(text):
        v = int(m.group(1))
        if 1 <= v <= 300:  # 合理範圍
            course_count = v
            break

    # 再找「修課人次」
    enroll_total = None
    for m in _ENROLL_SUM_RE.finditer(text):
        v = next((int(g) for g in m.groups() if g), None)
        if v and 1 <= v <= 50000:
            enroll_total = v
            break

    if enroll_total is None:
        for m in _ENROLL_SUM_RE2.finditer(text):
            v = int(m.group(1))
            if 10 <= v <= 50000:
                enroll_total = v
                break

    # ── 2. 若摘要沒找到，從表格逐行加總 ─────────────────────
    if course_count is None:
        rows = _ROW_COURSE_RE.findall(text)
        if rows:
            course_count = len(rows)

    if enroll_total is None:
        vals = [int(m) for m in _ROW_ENROLL_RE.findall(text) if int(m) > 0]
        if vals:
            enroll_total = sum(vals)

    return course_count, enroll_total


def build():
    md_files = list(MD_DIR.glob("*.md"))
    print(f"共 {len(md_files)} 個 md 檔案")

    result = {}
    missing = 0

    for path in sorted(md_files):
        try:
            text = path.read_text(encoding='utf-8')
        except Exception:
            try:
                text = path.read_text(encoding='utf-8-sig', errors='ignore')
            except Exception:
                continue

        school, plan = _extract_plan_key(text, path.name)
        if not school or not plan:
            print(f"[SKIP] 無法解析計畫名：{path.name}")
            missing += 1
            continue

        course_count, enroll_total = _extract_kpi(text)

        key = f"{school}：{plan}"
        entry = {
            "school":        school,
            "plan":          plan,
            "course_count":  course_count,
            "enrollment":    enroll_total,
        }
        result[key] = entry

        if course_count is None and enroll_total is None:
            print(f"[WARN] 無 KPI 數據：{key[:50]}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    total = len(result)
    has_course = sum(1 for v in result.values() if v['course_count'])
    has_enroll = sum(1 for v in result.values() if v['enrollment'])
    print(f"\n完成：{total} 件計畫，{has_course} 件有課程數，{has_enroll} 件有修課人數，{missing} 件跳過")
    print(f"輸出：{OUT_FILE}")


if __name__ == "__main__":
    build()
