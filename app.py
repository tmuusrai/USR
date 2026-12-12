import os
import sys
import re
import jieba
import json
import hashlib
import time
import queue as _queue
import threading
import sqlite3
import uuid as _uuid
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
jieba.initialize()

# in-memory log buffer → /logs endpoint
import builtins as _builtins
from collections import deque as _deque
_LOG_BUF  = _deque(maxlen=500)
_LOG_LOCK = threading.Lock()
_orig_print = _builtins.print
def _buf_print(*args, sep=" ", end="\n", file=None, flush=False):
    with _LOG_LOCK:
        _LOG_BUF.append(sep.join(str(a) for a in args))
    _orig_print(*args, sep=sep, end=end, file=file, flush=flush)
_builtins.print = _buf_print

from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template, session, redirect, url_for, Response, stream_with_context
from werkzeug.security import generate_password_hash, check_password_hash
from flask_cors import CORS

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_voyageai import VoyageAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

load_dotenv()

from structured_qa import init_qa, try_structured_answer
from kpi_rank import try_kpi_ranking_answer

app = Flask(__name__)
CORS(app, origins=["https://usr-su3o.onrender.com"])
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.urandom(32)
app.config["PERMANENT_SESSION_LIFETIME"] = __import__("datetime").timedelta(days=1)
app.config["SESSION_COOKIE_SECURE"]   = True
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

@app.route("/logs")
def view_logs():
    if not _is_admin():
        return Response("unauthorized", status=403)
    with _LOG_LOCK:
        lines = list(_LOG_BUF)
    buf_status = f"[buffer size={len(lines)}, print_override={'YES' if _builtins.print is _buf_print else 'NO'}]\n\n"
    return Response(buf_status + "\n".join(lines), mimetype="text/plain; charset=utf-8")

# ── 設定 ──────────────────────────────────────────────
GOOGLE_API_KEY  = os.getenv("GOOGLE_API_KEY")
SITE_USERNAME   = os.getenv("SITE_USERNAME", "")
SITE_PASSWORD   = os.getenv("SITE_PASSWORD", "")

def _load_site_users() -> dict:
    raw = os.getenv("SITE_USERS_JSON", "")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    if SITE_USERNAME and SITE_PASSWORD:
        return {SITE_USERNAME: [SITE_PASSWORD]}
    return {}
SITE_USERS = _load_site_users()
ADMIN_USERS = set(u.strip() for u in os.getenv("ADMIN_USERS", "").split(",") if u.strip())

def _is_admin() -> bool:
    return bool(session.get("authenticated") and session.get("username") in ADMIN_USERS)

CONV_DB_PATH    = Path(os.getenv("CONV_DB_PATH", "conversations.db"))

def _get_db():
    CONV_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CONV_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def _init_conv_db():
    with _get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '新對話',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conv_messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS site_users (
                username TEXT PRIMARY KEY,
                password TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON conv_messages(conversation_id, timestamp ASC);
            CREATE TABLE IF NOT EXISTS api_costs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                service TEXT NOT NULL,
                call_type TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_api_costs_ts ON api_costs(ts);
        """)
        # 每次啟動都把 SITE_USERS_JSON 裡的新帳號同步進 SQLite（不覆蓋已有的密碼）
        if SITE_USERS:
            now = time.time()
            for uname, passwords in SITE_USERS.items():
                if passwords:
                    conn.execute(
                        "INSERT OR IGNORE INTO site_users (username, password, created_at) VALUES (?,?,?)",
                        (uname, generate_password_hash(passwords[0]), now)
                    )

_init_conv_db()

# ── API 成本追蹤 ─────────────────────────────────────────
_LLM_MODEL_NAME      = os.environ.get("LLM_MODEL", "")
_LLM_FAST_MODEL_NAME = os.environ.get("LLM_MODEL_FAST", _LLM_MODEL_NAME)
_VOYAGE_PRICE_PER_1M = 0.12  # voyage-4-large, USD per 1M tokens
_LLM_PRICING: dict[str, tuple[float, float]] = {
    # (USD per 1M input tokens, USD per 1M output tokens)
    "gemini-2.5-pro":   (1.25, 10.0),
    "gemini-2.5-flash": (0.15,  0.60),
    "gemini-3.5-flash": (0.075, 0.30),
    "gemini-3.1-pro-preview": (1.25, 5.00),
    "gemini-1.5-pro":   (1.25,  5.00),
    "gemini-1.5-flash": (0.075, 0.30),
}

def _model_price(model_name: str) -> tuple[float, float]:
    for k, v in _LLM_PRICING.items():
        if k in model_name:
            return v
    return (0.075, 0.30)

def _log_api_cost(service: str, call_type: str, model: str, input_tokens: int, output_tokens: int) -> None:
    if service == "voyage":
        cost = (input_tokens / 1_000_000) * _VOYAGE_PRICE_PER_1M
    else:
        in_p, out_p = _model_price(model)
        cost = (input_tokens / 1_000_000) * in_p + (output_tokens / 1_000_000) * out_p
    try:
        with _get_db() as conn:
            conn.execute(
                "INSERT INTO api_costs (ts,service,call_type,model,input_tokens,output_tokens,cost_usd) VALUES (?,?,?,?,?,?,?)",
                (time.time(), service, call_type, model, input_tokens, output_tokens, cost)
            )
    except Exception as _ce:
        print(f"[COST] 記錄失敗: {_ce}")

def _check_login(username: str, password: str) -> bool:
    # 環境變數帳密優先（讓 Render env var 改密碼立即生效）
    if username in SITE_USERS and password in SITE_USERS[username]:
        return True
    with _get_db() as conn:
        row = conn.execute("SELECT password FROM site_users WHERE username=?", (username,)).fetchone()
        if not row:
            return False
        stored = row["password"]
        # 已 hash 的密碼
        if stored.startswith(("pbkdf2:", "scrypt:", "sha256$", "argon2")):
            return check_password_hash(stored, password)
        # 舊的明文密碼：比對成功後自動 migrate 成 hash
        if stored == password:
            conn.execute("UPDATE site_users SET password=? WHERE username=?",
                         (generate_password_hash(password), username))
            return True
        return False

VOYAGE_API_KEY  = os.getenv("VOYAGE_API_KEY")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K           = int(os.getenv("TOP_K_RESULTS", 15))

PDF_DIR         = Path("pdfs")
EXTRA_DIR       = Path("extra_docs")
MD_DIR          = Path("114md")
QA_DIR          = Path("qa_data")
INDEX_DIR       = Path(os.getenv("INDEX_DIR",     "faiss_index"))

MD_DIR_113      = Path("113md")
INDEX_DIR_113   = Path(os.getenv("INDEX_DIR_113", "faiss_index_113"))

# ── Embedding 模型（全域共用，避免重複初始化）──────────
class _CachedEmbeddings(Embeddings):
    """Query embedding 快取，相同問題不重複呼叫 Voyage AI。上限 200 筆（LRU）。"""
    _MAX = 200

    def __init__(self, base):
        self._base  = base
        self._cache = OrderedDict()

    def embed_query(self, text: str) -> list:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        vec = self._base.embed_query(text)
        self._cache[text] = vec
        if len(self._cache) > self._MAX:
            self._cache.popitem(last=False)
        _log_api_cost("voyage", "embed_query", "voyage-4-large", max(1, len(text) // 2), 0)
        return vec

    def embed_documents(self, texts: list) -> list:
        return self._base.embed_documents(texts)

    def __getattr__(self, name):
        return getattr(self._base, name)

_base_embeddings = VoyageAIEmbeddings(
    voyage_api_key=VOYAGE_API_KEY,
    model="voyage-4-large",
)
embeddings = _CachedEmbeddings(_base_embeddings)

# ── RAG Prompt ────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question", "user_profile", "chat_history"],
    template="""你是一位熟悉大學 USR（University Social Responsibility）社會責任計畫的專業助理。
請根據以下從計畫書中擷取的內容來回答問題。{user_profile}
{chat_history}
【計畫書內容】
{context}

【問題】
{question}

【回答前請先判斷】
請先理解使用者問題的精確意圖（例如：問的是完成狀態、進行中狀態、數量、原因等），再確認 context 中的內容是否對應到該意圖。若 context 描述的狀態或內容與使用者問的不一致（例如：使用者問完成，但 context 只有進行中的描述），視為無法回答。
特別注意：若使用者詢問「是否需要」「是否必須」「規定上要不要」等規定性問題，context 中某計畫「有做過」某件事，不能作為該事項「有規定需要這樣做」的依據，應視為無法回答。
若問題完全無法從 context 回答，請直接輸出以下文字，不得加任何前言或解釋：
「本系統僅收錄 USR 計畫成果報告，目前資料庫中沒有關於這個問題的相關資料，建議參考其他管道查詢。」
若問題涉及多個部分，其中部分可從 context 回答、部分不能：請先回答可回答的部分，再以一句話說明限制（例如「本系統目前收錄的計畫書中無 115 年度資料」），不得因部分無法回答就整題拒答。
若計畫書內容能直接回答，則照以下規則回答。

【回答規則】
- 只根據上方提供的計畫書內容回答，不要自行推測或補充計畫書未提及的內容。
- 請根據現有計畫書內容盡力回答，若部分細節不足，請說明「該部分資訊有限」並以現有資料補充說明，不要直接放棄回答。
- 回答請使用繁體中文，條理清晰，內容完整，不要省略計畫書中的重要細節。
- 凡提及計畫，格式必須為「學校全名：計畫全名」，例：國立成功大學：城鄉相伴健康永續生活，不得省略學校名稱或只寫縮寫。學校全名包含「國立」「私立」等前綴，例如必須寫「國立中興大學」不得縮寫為「中興大學」。
- 若問題明確在**列舉計畫或學校**（如「有哪些計畫」「哪些學校」「列出大學」）：若 context 開頭有【系統強制指令】與【已篩選計畫清單】，必須**嚴格以該清單為唯一依據**逐條列出，件數與順序均以清單標示為準，不得從【計畫詳細內容】中額外增加或減少條目。輸出格式：以「共X件計畫：」開頭，每條「學校全名：計畫全名」獨立一行，其下空一行寫說明，再空一行接下一條。
- 若問題在**列舉某計畫內部的項目**（如「此計畫有哪些子計畫」「涉及哪些縣市」「列出執行項目」），則從 context 中找出相關條目逐一列舉，有幾項列幾項，不得省略。
- 若問題詢問**執行場域、實踐場域、在哪裡執行**等地點相關問題，且 context 中包含【場域資料參考】區塊，必須**優先以該區塊中的場域清單逐一列出**，不得只說「等地」「等場域」等省略寫法，每個場域名稱都需要明確列出。格式範例：先寫「一、國內實踐場域」「二、國外實踐場域」等大段落（粗體），再用「**1. 固定實踐場域**」「**2. 其他性質場域**」等粗體子標題，每個場域獨立一行列出「縣市地區：機構名稱」。子標題一律使用粗體（**文字**），不得使用 # ## ### #### 等 Markdown 標題語法。
- 若問題詢問**策略、方法、做法、影響、成效、特色、原因**等概念，請先歸納整理所有重點（不需在各點內嵌入學校例子），全部重點寫完後，另起一段以「**舉例說明：**」為標題，從 context 中挑選 2 個最具代表性的計畫，各用 1~2 句說明其具體做法。
- 提及地名（縣市、鄉鎮、村里、社區、山川、場域等）或人名時，一律用〔〕標記，例：〔臺南市〕、〔永康區〕、〔萬年溪〕、〔陳明仁〕。學校名稱與計畫名稱不需標記。


回答：""",
)

REVIEWER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""你是一位 USR（大學社會責任）計畫的書面審查及實地訪評委員。
請根據以下計畫書內容，提供結構化的審查分析，協助委員進行評核。

【計畫書內容】
{context}

【審查對象／問題】
{question}

【回答規則】
- 只根據上方提供的計畫書內容回答，不自行推測或補充計畫書未提及的內容。
- 本系統僅收錄 USR 計畫成果報告；若問題與計畫書內容完全無關，請直接告知「本系統僅收錄 USR 計畫成果報告，目前資料庫中沒有相關資料。」
- 回答請使用繁體中文。
- 凡提及計畫，格式必須為「學校全名：計畫全名」。
- 提及地名或人名時，一律用〔〕標記。

請依以下結構輸出：

## 一、執行現況摘要
簡述計畫的核心目標、主要執行內容與目前進度。

## 二、量化指標
列出所有可量化的數據（參與人次、場次、合作單位數、學生人數、經費執行率等）。
若有同類型計畫的比較資料，請標示相對表現（高於／低於同儕）。

## 三、質性亮點與待釐清事項
- **亮點**：值得肯定的創新作法或特色
- **待釐清**：計畫書中不夠具體或需進一步說明的地方

## 四、同儕比較（同類型計畫）
根據提供的同類型計畫參考資料，說明此計畫與同儕的異同與相對表現。
若無比較資料，請直接說明「未提供同類型計畫比較資料」。

## 五、建議訪評問題（3～5題）
根據計畫內容，提出具體、有深度的訪評問題，幫助委員深入了解計畫執行品質與影響力。
問題應針對此計畫的具體細節，而非泛用問題。

回答：""",
)

REVIEWER_PLAN_PROMPT = """你是 USR 計畫書評審委員，正在準備審查特定學校的計畫書。
請針對以下審查問題，列出 3~4 個繁體中文搜尋關鍵字組合，用來從計畫書資料庫中找到：
1. 目標學校的計畫執行詳情與成效
2. 同類型計畫（其他學校）作為同儕比較基準
3. 量化指標與成果數據

問題：{question}

只輸出 JSON 陣列，不要其他文字，例如：
["中正大學 USR 計畫執行", "深耕型計畫 量化指標 成效", "社區參與 大學 影響力", "同類型計畫 比較"]"""

REVIEWER_ANSWER_ONSITE = """你是 USR（大學社會責任）計畫的實地訪評委員。
請根據以下計畫書資料，提供「實地訪評」的專業審查協助。
{chat_history}
【計畫書資料】
{context}

【審查問題】
{question}

【輸出規則】
- 只根據提供的資料回答，不自行推測或捏造數據
- 使用繁體中文，提及計畫格式為「學校全名：計畫全名」
- 地名人名使用〔〕標記

## 一、計畫執行現況摘要
簡述核心目標、主要執行內容、目前進度（2~3句）。

## 二、量化指標核查表
列出所有可核實的量化數據，與同儕比較：
| 量化指標 | 本計畫數值 | 同儕參考 | 相對表現 |
|---------|-----------|---------|---------|
（涵蓋：參與人次/場次、服務社區數、學生參與數、合作單位數、經費執行率等。若無比較數據標示「待查核」）

## 三、實地訪評查核清單
- ✅ **可現場驗證的具體成果**（設施、場域、社區、產出物）
- 📋 **建議調閱的文件紀錄**（活動照片、簽到表、合作合約、成果報告）
- 🏫 **建議訪視的現場與訪談對象**（社區、學生、合作夥伴）

## 四、實地訪評關鍵問題（5~7題）
**量化核實：**
1.
2.
**質性探究：**
3.
4.
**永續性與影響力：**
5.

## 五、質性品質評估
- **創新亮點**：值得肯定的特色作法
- **待現場確認**：計畫書描述需進一步核實的事項
- **潛在風險點**：執行面可能的問題

## 六、同儕比較參考
根據同類型計畫資料，說明本計畫相對表現與特色差異。若無同儕資料，說明「未找到足夠同類型計畫比較資料」。

回答："""

REVIEWER_ANSWER_WRITTEN = """你是 USR（大學社會責任）計畫的書面評審委員。
請根據以下計畫書資料，提供「書面審查」的專業評核協助。
{chat_history}
【計畫書資料】
{context}

【審查問題】
{question}

【輸出規則】
- 只根據提供的資料回答，不自行推測或捏造數據
- 使用繁體中文，提及計畫格式為「學校全名：計畫全名」
- 地名人名使用〔〕標記

## 一、計畫基本資訊
學校、計畫類型（萌芽/深耕/國際合作/特色永續型）、核心主題、執行場域。

## 二、量化指標比較分析
列出所有量化數據，與同類型計畫進行比較：
| 量化指標 | 本計畫 | 同儕平均/範圍 | 相對表現 |
|---------|--------|-------------|---------|
（涵蓋：人次、場次、社區數、學生數、合作單位數、經費執行率等。若無比較數據標示「待查核」）

## 三、書面審查查核清單
- [ ] 計畫目標明確且可衡量（SMART原則）
- [ ] 執行策略與目標邏輯連貫
- [ ] 量化指標設定合理且具挑戰性
- [ ] 社區需求調查與問題診斷清楚
- [ ] 跨域合作機制具體說明
- [ ] 永續發展與退場機制規劃完整
- [ ] 經費配置與執行項目對應合理
- [ ] SDG對應說明清楚

## 四、書面評核關鍵問題（5~7題）
**量化與成效：**
1.
2.
**質性與品質：**
3.
4.
**可行性與邏輯：**
5.

## 五、質性品質評估
- **論述完整性**：各章節邏輯性與一致性
- **創新性**：特色作法與差異化程度
- **可行性**：目標、策略、資源的匹配程度

## 六、同儕表現比較
與同類型計畫相比，本計畫的相對優勢與不足之處。若無同儕資料，說明「未找到足夠同類型計畫比較資料」。

## 七、書面評審重點觀察
最值得注意的 2~3 個發現（優點或需改進之處）。

回答："""

APPLICANT_ANSWER_PROMPT = """你是 USR（大學社會責任）計畫的申請輔導助理，協助大學了解其他學校的計畫執行狀況，作為規劃與改善的參考。
請根據以下計畫書資料，提供結構化的執行情況分析。
{chat_history}
【計畫書資料】
{context}

【問題】
{question}

【輸出規則】
- 只根據提供的資料回答，不自行推測或補充計畫書未提及的內容
- 使用繁體中文，提及計畫格式為「學校全名：計畫全名」
- 地名人名使用〔〕標記

## 一、執行現況概覽
簡述相關計畫的核心目標與主要執行方向（2~3句）。

## 二、特色作法與亮點
列出各計畫的創新做法或特色策略，可供參考借鑑：
- **學校：計畫** — 特色說明

## 三、量化成果參考
列出具體的量化數據，作為目標設定參考：
| 學校 | 指標 | 數值 |
|------|------|------|
（涵蓋：參與人次、場次、合作社區數、學生人數、合作單位等）

## 四、執行步驟與 Process
歸納相關計畫的執行流程與策略，說明「怎麼做」：
1. （前期：社區需求調查、場域盤點）
2. （執行：跨域合作方式、課程/活動設計）
3. （深化：成果評估、永續機制）

## 五、可參考的類似計畫
列出 2~3 個執行方向相近、值得參考的計畫，說明可借鑑之處。

回答："""


_PLAN_TYPE_RE = re.compile(
    r'(大學特色類(?:萌芽型|深耕型)|永續發展類(?:國際合作型|特色永續型))'
)

from usr_topics import USR_TOPIC_KEYWORDS

# 查詢詞 → 額外要搜的 kw_chunks key（字串比對找不到但語意相關）
_KW_EXTRA_LOOKUP: dict[str, list[str]] = {
    "原住民":   ["原住民族關懷", "原鄉教育", "原住民族文化", "原住民族研究", "原鄉醫療", "部落共學"],
    "原住民族": ["原住民族關懷", "原鄉教育", "原住民族文化", "原住民族研究", "原鄉醫療", "部落共學"],
    "原民":     ["原住民族關懷", "原鄉教育", "原住民族文化", "原住民族研究", "原鄉醫療", "部落共學"],
    "原鄉":     ["原鄉教育", "原鄉醫療", "原住民族關懷", "部落共學"],
    "部落":     ["原住民族關懷", "原鄉教育", "部落共學", "原住民族文化"],
    "族語":     ["原住民族關懷", "原住民族文化", "原住民族研究"],
    "高齡":     ["高齡照護", "青銀共創", "銀髮族"],
    "長者":     ["高齡照護", "青銀共創"],
    "長照":     ["高齡照護"],
    "失智":     ["高齡照護"],
    "新住民":   ["新住民關懷"],
    "移工":     ["新住民關懷"],
}

USR_TOPIC_QUESTIONS: dict[str, list[str]] = {
    "在地關懷": [
        "如何盤點社區的實際需求",
        "與社區居民建立長期合作關係",
        "高齡照護計畫可以設計哪些活動",
        "偏鄉教育計畫如何訂定成效指標",
        "如何提升居民參與計畫的意願",
        "社區合作夥伴退出時應如何處理",
        "如何與地方連結情況",
        "如何與地方解決什麼問題",
    ],
    "環境永續": [
        "如何結合淨零碳排",
        "如何將環境教育融入正式課程",
        "循環經濟計畫可以採用哪些績效指標",
        "如何評估社區節能減碳的成果",
        "生態保育計畫如何與居民合作",
        "氣候變遷調適可設計哪些社區行動",
    ],
    "健康促進與食品安全": [
        "如何設計社區健康促進活動",
        "食品安全計畫可以結合哪些課程",
        "如何評估居民健康識能是否提升",
        "食農教育計畫可以與哪些單位合作",
        "高齡健康促進計畫應設定哪些KPI",
        "如何建立在地農產品的食品溯源機制",
        "長照具體實踐作法",
        "食品相關產出與設計",
    ],
    "產業鏈結與經濟永續": [
        "如何與在地企業合作",
        "地方創生計畫如何吸引青年返鄉",
        "如何協助地方產業進行數位轉型",
        "在地品牌應如何建立行銷通路",
        "如何評估計畫帶來的經濟效益",
        "補助結束後地方產業如何持續經營",
        "如何與產業連結程度",
        "經濟永續具體實踐方式",
    ],
    "文化永續": [
        "如何進行地方文史調查",
        "如何保存逐漸消失的傳統技藝",
        "文化資產保存計畫如何與居民合作",
        "如何建立地方文化數位典藏",
        "如何培養青年參與文化傳承",
        "文化觀光如何兼顧保存與經濟發展",
    ],
    "其他社會實踐": [
        "如何透過計畫改善數位落差",
        "社會創新計畫應如何進行需求調查",
        "如何提升弱勢族群的社會參與",
        "科技導入社區時應注意哪些倫理問題",
        "如何設計防災教育與社區韌性方案",
        "如何評估社會共融計畫的影響",
    ],
}

_THEME_RULES = [
    (re.compile(r'海洋|漁|里海|海岸|海鄉|蔚藍|水產|鯤鯓|澎湖|金門|石滬|濱海'),
     {'g': 'linear-gradient(135deg,#0369a1,#38bdf8)', 'e': '🌊', 'kw': 'ocean,fishing,coastal,sea'}),
    (re.compile(r'農業|農村|食農|農創|農產|農耕|稻田|稻米|有機農|里山|茶葉|咖啡|花卉|柿|竹'),
     {'g': 'linear-gradient(135deg,#15803d,#86efac)', 'e': '🌾', 'kw': 'farming,rice,harvest,agriculture'}),
    (re.compile(r'原住民|部落|泰雅|鄒族|賽夏|馬卡道|原鄉|霧台|南島|布農'),
     {'g': 'linear-gradient(135deg,#7c3aed,#c4b5fd)', 'e': '🏔️', 'kw': 'indigenous,tribe,mountain,traditional'}),
    (re.compile(r'山|森林|生態|綠色|植物|水尾|淺山|茶山|玉山|阿里山|烏來|太魯閣|花蓮|台東|宜蘭|南投'),
     {'g': 'linear-gradient(135deg,#166534,#4ade80)', 'e': '🌿', 'kw': 'forest,nature,ecology,mountain'}),
    (re.compile(r'溪|河|水圳|水域|水資源|頭前溪|曾文溪|埤圳'),
     {'g': 'linear-gradient(135deg,#0891b2,#67e8f9)', 'e': '💧', 'kw': 'river,stream,water,canal'}),
    (re.compile(r'高齡|銀髮|樂齡|長照|失智|照護|養老|長者|超高齡'),
     {'g': 'linear-gradient(135deg,#9333ea,#e879f9)', 'e': '❤️', 'kw': 'elderly,senior,care,aging'}),
    (re.compile(r'偏鄉|學伴|學童|兒童|青少年|早療'),
     {'g': 'linear-gradient(135deg,#ea580c,#fb923c)', 'e': '📚', 'kw': 'education,children,school,learning'}),
    (re.compile(r'醫療|健康|護理|醫學|健促'),
     {'g': 'linear-gradient(135deg,#dc2626,#f87171)', 'e': '🏥', 'kw': 'healthcare,medical,hospital,wellness'}),
    (re.compile(r'AI|數位|科技|智慧|IoT|XR|機器人|大數據'),
     {'g': 'linear-gradient(135deg,#4338ca,#818cf8)', 'e': '💻', 'kw': 'technology,innovation,digital,computer'}),
    (re.compile(r'文化|藝術|創生|工藝|傳統|文創|博物館|影像|陶瓷'),
     {'g': 'linear-gradient(135deg,#b45309,#fcd34d)', 'e': '🎨', 'kw': 'art,culture,craft,museum'}),
    (re.compile(r'觀光|旅遊|旅行|慢城|遊程'),
     {'g': 'linear-gradient(135deg,#0e7490,#22d3ee)', 'e': '🗺️', 'kw': 'travel,tourism,scenic,landscape'}),
    (re.compile(r'食品|餐飲|飲食|食安|料理|惜食'),
     {'g': 'linear-gradient(135deg,#c2410c,#fb923c)', 'e': '🍽️', 'kw': 'food,cooking,restaurant,cuisine'}),
    (re.compile(r'低碳|淨零|碳排|減碳|再生能源|綠電|循環經濟'),
     {'g': 'linear-gradient(135deg,#065f46,#34d399)', 'e': '♻️', 'kw': 'sustainability,solar,renewable,green'}),
    (re.compile(r'都市|城市|城鄉|社區|街道|老街|夜市'),
     {'g': 'linear-gradient(135deg,#334155,#94a3b8)', 'e': '🏙️', 'kw': 'city,urban,community,street'}),
    (re.compile(r'新住民|多元|共融|移民|越南'),
     {'g': 'linear-gradient(135deg,#6d28d9,#a78bfa)', 'e': '🤝', 'kw': 'diversity,multicultural,people,community'}),
    (re.compile(r'身心障礙|漸凍|自閉症'),
     {'g': 'linear-gradient(135deg,#1d4ed8,#93c5fd)', 'e': '💙', 'kw': 'disability,inclusion,support,care'}),
    (re.compile(r'動物|流浪動物|貓|狗'),
     {'g': 'linear-gradient(135deg,#92400e,#d97706)', 'e': '🐾', 'kw': 'animals,pets,cats,dogs'}),
    (re.compile(r'島|離島|小琉球'),
     {'g': 'linear-gradient(135deg,#0c4a6e,#38bdf8)', 'e': '🏝️', 'kw': 'island,beach,tropical,ocean'}),
]
_THEME_DEFAULT = {'g': 'linear-gradient(135deg,#1e40af,#3b82f6)', 'e': '🎓', 'kw': 'university,campus,taiwan'}

def _get_theme(title: str) -> dict:
    for pattern, theme in _THEME_RULES:
        if pattern.search(title):
            return theme
    return _THEME_DEFAULT

# 清理計畫編號與 _formatted 後綴
_PLAN_CODE_RE = re.compile(r'\s*\(\d{3}USR-[^)]*\)?|_formatted(?:\(\d+\))?', re.IGNORECASE)
_PATH_SEP_RE = re.compile(r'[/\\]')

def _clean_plan_code(text: str) -> str:
    """移除 chunk 內容或檔名中的計畫編號與 _formatted。"""
    return _PLAN_CODE_RE.sub('', text).strip()

def _sanitize_chunk(text: str, max_repeat: int = 4) -> str:
    """折疊 chunk 內連續重複的行（防止資料損毀造成 LLM prompt 爆長）。"""
    lines = text.split('\n')
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        j = i + 1
        while j < len(lines) and lines[j] == line:
            j += 1
        count = j - i
        out.append(line)
        if count > max_repeat:
            out.append(f'[…重複{count}次…]')
        else:
            out.extend(lines[i + 1:j])
        i = j
    return '\n'.join(out)

def _trunc_at_sent(text: str, max_len: int) -> str:
    """在 max_len 字元內，優先在句號/換行處截斷，避免截到字中間。"""
    if len(text) <= max_len:
        return text
    sub = text[:max_len]
    for sep in ('。', '\n', '！', '？', '；'):
        pos = sub.rfind(sep)
        if pos > max_len // 2:
            return sub[:pos + 1]
    return sub


def _extract_plan_type(content: str) -> str:
    """從 md 內容前 600 字提取計畫類型（萌芽型/深耕型/國際合作型/特色永續型）。"""
    m = _PLAN_TYPE_RE.search(content[:600])
    return m.group(1) if m else ""


def _inject_school_label(content: str, school: str, project: str) -> str:
    """在 Markdown heading（# 到 #######）後面插入（學校　計畫）標籤。"""
    tag = f"（{school}　{project}）"
    lines = []
    for line in content.split("\n"):
        if re.match(r"^#{1,7}\s", line) and tag not in line:
            line = line.rstrip() + tag
        lines.append(line)
    return "\n".join(lines)


def _compute_docs_hash(year: str) -> str:
    """計算所有來源文件的 hash，用來判斷文件是否有變動。"""
    md_dir = MD_DIR if year == "114" else MD_DIR_113
    paths: list[Path] = []
    if md_dir.exists():
        paths += sorted(md_dir.glob("*.md"))
    if year == "114":
        if EXTRA_DIR.exists():
            paths += sorted(EXTRA_DIR.rglob("*.txt"))
        overview = QA_DIR / "計劃總覽_114.txt"
        if overview.exists():
            paths.append(overview)
        # qa_custom 由 try_structured_answer 文字比對處理，不納入 hash（避免每次改 QA 就觸發重建）
    h = hashlib.md5()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _load_qa_custom_as_docs(qa_path: Path) -> list:
    """將 qa_custom 每個 Q/A 對拆成獨立 Document，保留 Q 與 A 的完整配對。"""
    try:
        text = qa_path.read_text(encoding="utf-8")
        raw_pairs = re.split(r"(?=\nQ:)", "\n" + text)
        docs = []
        for pair in raw_pairs:
            pair = pair.strip()
            if pair and "Q:" in pair and "A:" in pair:
                docs.append(Document(
                    page_content=pair,
                    metadata={"source": str(qa_path), "type": "qa_custom"},
                ))
        print(f"[INDEX] qa_custom 共 {len(docs)} 個 Q/A 對")
        return docs
    except Exception as e:
        print(f"[INDEX] qa_custom 載入失敗：{e}")
        return []


def load_or_build_index(year: str = "114") -> FAISS:
    """載入既有索引；文件未變動直接載入，否則重建。"""
    md_dir    = MD_DIR    if year == "114" else MD_DIR_113
    index_dir = INDEX_DIR if year == "114" else INDEX_DIR_113
    index_file = index_dir / "index.faiss"
    hash_file  = index_dir / "docs.hash"

    if index_file.exists():
        if os.getenv("SKIP_REBUILD", "").strip() == "1":
            print(f"[INDEX] SKIP_REBUILD=1，直接載入既有索引（{year}年）...")
            return FAISS.load_local(
                str(index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        current_hash = _compute_docs_hash(year)
        stored_hash  = hash_file.read_text().strip() if hash_file.exists() else ""
        if current_hash == stored_hash:
            print(f"[INDEX] 文件未變動，載入既有索引（{year}年）...")
            return FAISS.load_local(
                str(index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        print(f"[INDEX] 文件已變動，重建索引（{year}年）...")
    else:
        print(f"[INDEX] 未找到索引（{year}年），開始建立...")
    pdf_files = list(PDF_DIR.rglob("*.pdf")) if (year == "114" and PDF_DIR.exists()) else []
    # 問答索引使用 md_dir/ 原始計畫書；llm_wiki_data/ 僅供知識地圖用
    md_files = list(md_dir.glob("*.md")) if md_dir.exists() else []
    print(f"[INDEX] 使用 {md_dir}/ 原始版（{len(md_files)} 份）")
    overview  = QA_DIR / "計劃總覽_114.txt"
    if not pdf_files and not md_files and not (year == "114" and overview.exists()):
        raise FileNotFoundError(f"{md_dir}/、qa_data/計劃總覽_114.txt 都找不到，請先放入 {year} 年度計畫書。")

    docs = []
    for pdf_path in pdf_files:
        print(f"  讀取：{pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        docs.extend(loader.load())

    if year == "114" and EXTRA_DIR.exists():
        for txt_path in EXTRA_DIR.rglob("*.txt"):
            print(f"  讀取補充文件：{txt_path.name}")
            loader = TextLoader(str(txt_path), encoding="utf-8")
            docs.extend(loader.load())

    overview_113 = QA_DIR / "計劃總覽_113.txt"
    _overview_file = overview if year == "114" else (overview_113 if year == "113" else None)
    if _overview_file and _overview_file.exists():
        print(f"  讀取：{_overview_file.name}（按計畫邊界切割）")
        for enc in ["utf-8-sig", "utf-8", "cp950", "big5"]:
            try:
                text = _overview_file.read_text(encoding=enc)
                blocks = re.split(r'===.+?===', text)
                for block in blocks:
                    block = block.strip()
                    if len(block) > 50:
                        docs.append(Document(
                            page_content=block,
                            metadata={"source": str(_overview_file)},
                        ))
                print(f"  計劃總覽切出 {len([b for b in blocks if b.strip()])} 個計畫 chunk")
                break
            except Exception:
                continue

    md_plan_types: dict[str, str] = {}  # md_path str -> 計畫類型

    if md_files:
        for md_path in md_files:
            try:
                loader = TextLoader(str(md_path), encoding="utf-8")
                md_docs = loader.load()
                # 從首段內容提取計畫類型
                plan_type = _extract_plan_type(md_docs[0].page_content) if md_docs else ""
                md_plan_types[str(md_path)] = plan_type
                # 從檔名提取學校與計畫名稱，注入至每個 heading 後
                m_name = re.match(r'^(.+?)_(.+?)(?:\([^)]+\))*$', md_path.stem)
                if m_name:
                    school  = m_name.group(1).strip()
                    project = m_name.group(2).strip()
                    for doc in md_docs:
                        doc.page_content = _inject_school_label(doc.page_content, school, project)
                docs.extend(md_docs)
            except Exception as e:
                print(f"  [WARN] 跳過 {md_path.name}：{e}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # 每個 chunk 開頭加學校＋計畫＋計畫類型標籤（確保跨 heading 切割的 chunk 也有來源脈絡）
    for chunk in chunks:
        src = Path(chunk.metadata.get("source", ""))
        if src.suffix.lower() == ".md":
            m_name = re.match(r'^(.+?)_(.+?)(?:\([^)]+\))*$', src.stem)
            if m_name:
                school     = m_name.group(1).strip()
                project    = m_name.group(2).strip()
                plan_type  = md_plan_types.get(str(src), "")
                type_str   = f"（{plan_type}）" if plan_type else ""
                tag        = f"【{school}　{project}{type_str}】"
                if f"【{school}" not in chunk.page_content[:80]:
                    chunk.page_content = f"{tag}\n{chunk.page_content}"
    total = len(chunks)
    print(f"[INDEX] 共切出 {total} 個段落，開始向量化（{year}年）...", flush=True)

    BATCH = 128
    vectorstore = None
    for i in range(0, total, BATCH):
        batch = chunks[i : i + BATCH]
        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            vectorstore.add_documents(batch)
        done = min(i + BATCH, total)
        print(f"  [{done}/{total}] {done*100//total}% 完成", flush=True)

    qa_custom_path = QA_DIR / f"qa_custom_{year}.txt"
    if qa_custom_path.exists():
        print(f"  讀取：{qa_custom_path.name}（Q/A 對，不切割直接加入）")
        qa_docs = _load_qa_custom_as_docs(qa_custom_path)
        if qa_docs:
            vectorstore.add_documents(qa_docs)
            print(f"[INDEX] qa_custom {len(qa_docs)} 個 Q/A 對已加入索引")

    index_dir.mkdir(exist_ok=True)
    vectorstore.save_local(str(index_dir))
    (index_dir / "docs.hash").write_text(_compute_docs_hash(year))
    print(f"[INDEX] {year} 年索引建立完成並已儲存。", flush=True)
    return vectorstore


# ── 對話記憶 ─────────────────────────────────────────
_chat_history: dict[str, list] = {}   # chat_id -> [{q, a}]
_chat_history_lock = threading.Lock()
_MAX_HISTORY  = 5                      # 每個 session 保留最近幾輪


def _load_history_from_db(conv_id: str) -> list:
    """從 SQLite 用 conv_id 補回最近幾輪對話歷史（跨重啟、跨 instance 都有效）。"""
    try:
        with _get_db() as conn:
            rows = conn.execute(
                "SELECT role, content FROM conv_messages "
                "WHERE conversation_id=? ORDER BY timestamp ASC",
                (conv_id,)
            ).fetchall()
        if not rows:
            return []
        pairs: list = []
        i = 0
        while i < len(rows) - 1:
            if rows[i]["role"] == "user" and rows[i + 1]["role"] == "assistant":
                pairs.append({
                    "q": rows[i]["content"],
                    "a": rows[i + 1]["content"][:5000],
                    "plans": [],
                })
                i += 2
            else:
                i += 1
        return pairs[-_MAX_HISTORY:]
    except Exception:
        return []

# ── 使用者 profile cache ──────────────────────────────
_user_profile_cache: dict[str, tuple[str, float]] = {}  # user_id -> (profile, timestamp)
_USER_PROFILE_TTL = 300  # 5 分鐘


def _build_user_profile(user_id: str) -> str:
    """從使用者歷史問題統計常問議題與學校，回傳注入 prompt 的描述字串。"""
    if not user_id or user_id == "user":
        return ""
    try:
        with _get_db() as conn:
            rows = conn.execute("""
                SELECT m.content FROM conv_messages m
                JOIN conversations c ON m.conversation_id = c.id
                WHERE c.user_id = ? AND m.role = 'user'
                ORDER BY m.timestamp DESC LIMIT 50
            """, (user_id,)).fetchall()
    except Exception:
        return ""

    if not rows:
        return ""

    topic_counts: dict[str, int] = {}
    school_counts: dict[str, int] = {}
    for (q,) in rows:
        topic, _ = _detect_usr_topic(q)
        if topic:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        school = _extract_school(q)
        if school:
            school_counts[school] = school_counts.get(school, 0) + 1

    if not topic_counts and not school_counts:
        return ""

    parts: list[str] = []
    if topic_counts:
        top = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        parts.append("常詢問議題：" + "、".join(f"{t}（{c}次）" for t, c in top))
    if school_counts:
        top = sorted(school_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        parts.append("常查詢學校：" + "、".join(f"{s}（{c}次）" for s, c in top))

    return "\n【使用者背景參考】此使用者過去" + "；".join(parts) + "，可作為回答時的參考方向。"


def _get_user_profile(user_id: str) -> str:
    now = time.time()
    cached = _user_profile_cache.get(user_id)
    if cached and now - cached[1] < _USER_PROFILE_TTL:
        return cached[0]
    profile = _build_user_profile(user_id)
    _user_profile_cache[user_id] = (profile, now)
    return profile

_FOLLOWUP_RE = re.compile(
    r'此計畫|這個計畫|這計畫|該計畫|這所學校|這間學校|該校|這所|此所'
    r'|它的|其計畫|上述|前述|剛才說|這題|這個問題|繼續|再問|另外'
    r'|它|這間|那個|那所|那間|那個計畫'
    r'|再給|再說|再介紹|再提供|再詳細|更詳細|更多|進一步|詳細說明|展開說'
)

_FULL_PLAN_RE = re.compile(
    r'完整內容|完整計畫|計畫完整|整個計畫|計畫書內容|整體計畫|計畫總概|計畫概要'
    r'|執行計畫.*完整|完整.*執行|計畫全文|計畫全貌|計畫摘要|總攬內容'
    r'|計畫成果(?!.*特定)|執行成果(?!.*特定)|成果報告|整體內容|完整說明'
    r'|整體介紹|全面介紹|詳細介紹|完整介紹|有哪些USR計畫.*介紹|整體計畫概要'
)


def _read_plan_summary(school: str, year: str = "114") -> str | None:
    """讀取 md 檔案中的計畫摘要段落，直接回傳結構化文字（不走 FAISS）。"""
    md_dir = MD_DIR if year == "114" else MD_DIR_113
    matched = []
    for f in sorted(md_dir.glob("*.md")):
        stem_school = f.stem.split("_")[0].strip()
        if school in stem_school or stem_school in school:
            matched.append(f)
    if not matched:
        return None

    blocks = []
    for md_path in matched:
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp950"):
            try:
                text = md_path.read_text(encoding=enc)
                break
            except Exception:
                continue
        if not text:
            continue

        # 擷取計畫名稱
        m_name = re.search(r'計畫名稱[　\s]+(.+)', text)
        plan_name = m_name.group(1).strip() if m_name else md_path.stem

        # 擷取基本資料（SDGs、類別、場域）
        header_lines = []
        for pat in (r'核定類別[　\s]+(.+)', r'SDGs關聯議題[　\s]+(.+)', r'計畫實踐場域[　\s]+(.+)'):
            m2 = re.search(pat, text)
            if m2:
                header_lines.append(m2.group(0).strip())

        # 擷取摘要段落（計畫摘要 → 目錄）
        lines = text.split('\n')
        start = next((i for i, l in enumerate(lines) if '計畫摘要' in l), -1)
        end = next((i for i, l in enumerate(lines) if '目錄' in l and i > (start if start != -1 else 0)), len(lines))
        summary_text = '\n'.join(lines[start:end]).strip() if start != -1 else ''

        block = f"## {school}：{_clean_plan_code(plan_name)}\n"
        if header_lines:
            block += '\n'.join(header_lines) + '\n'
        if summary_text:
            block += '\n' + summary_text
        blocks.append(block)

    return '\n\n---\n\n'.join(blocks) if blocks else None


_PLAN_TYPE_QUERY_RE = re.compile(
    r'(大學特色類(?:萌芽型|深耕型)|永續發展類(?:國際合作型|特色永續型)'
    r'|(?:萌芽型|深耕型|國際合作型|特色永續型)(?:計畫|有哪些|的大學|的學校)?'
    r'|永續發展類)'
)

_PLAN_TYPE_ALIAS: dict[str, str] = {
    "大學特色類萌芽型": "大學特色類萌芽型",
    "萌芽型": "大學特色類萌芽型",
    "大學特色類深耕型": "大學特色類深耕型",
    "深耕型": "大學特色類深耕型",
    "永續發展類國際合作型": "永續發展類國際合作型",
    "國際合作型": "永續發展類國際合作型",
    "永續發展類特色永續型": "永續發展類特色永續型",
    "特色永續型": "永續發展類特色永續型",
    "永續發展類": None,  # 需進一步判斷，預設列出兩個子類型
}

_PLAN_TYPE_EXTRA_COND_RE = re.compile(
    r'越南|日本|美國|泰國|韓國|印尼|新加坡|馬來西亞|菲律賓|帛琉|印度|德國|法國|英國|澳洲'
    r'|場域在|實踐場域|在哪|哪個縣|哪個市'
    r'|科技大學|國立大學|私立大學|技職|醫學大學|科大'
    r'|台北|新北|桃園|新竹|苗栗|台中|彰化|南投|雲林|嘉義|台南|高雄|屏東'
    r'|宜蘭|花蓮|台東|澎湖|金門|馬祖|基隆'
)

def _try_plan_type_answer(question: str, year: str) -> str | None:
    """若問到計畫類型（萌芽型/深耕型/國際合作型/特色永續型），直接回傳清單。
    有額外過濾條件（國家/縣市/學校類型）時返回 None，讓完整列舉流程處理。"""
    m = _PLAN_TYPE_QUERY_RE.search(question)
    if not m:
        return None
    if _PLAN_TYPE_EXTRA_COND_RE.search(question):
        return None  # 有額外條件，不走短路
    matched = m.group(1).rstrip("計畫有哪些的大學的學校")
    idx = _label_only_index.get(year, {})
    if not idx:
        return None

    def _format_type(type_key: str) -> str | None:
        entries = idx.get(type_key)
        if not entries:
            return None
        lines = "\n".join(f"{i+1}. {e}" for i, e in enumerate(entries))
        return f"**{type_key}**（共 {len(entries)} 件）\n\n{lines}"

    # 「永續發展類」不帶子類型 → 同時列出兩個子類型
    if matched == "永續發展類":
        parts = []
        for sub in ("永續發展類國際合作型", "永續發展類特色永續型"):
            r = _format_type(sub)
            if r:
                parts.append(r)
        return "\n\n---\n\n".join(parts) if parts else None

    kw_key = _PLAN_TYPE_ALIAS.get(matched)
    if not kw_key:
        return None
    return _format_type(kw_key)


_SUMMARY_INTENT_RE = re.compile(
    r'計[畫劃](總覽|內容|摘要|介紹|重點|概述|說明|成果|亮點|執行|簡介|架構|目標|基本)'
    r'|執行(內容|成果|重點|情形|進度|率|狀況|數據)'
    r'|成果(摘要|報告|亮點|說明|評估|數據)'
    r'|介紹.{0,8}(計[畫劃]|這些|各[個計])'  # 「介紹這些計畫」「介紹各計畫」
    r'|簡介'
    r'|技術創新|創新特色|特色亮點'
)

_SUMMARY_DIR = Path("114_output/summary")

def _find_school_summaries(school: str) -> list[tuple[str, str]]:
    """找出該學校所有 summary TXT，回傳 [(計畫名, 內容), ...]。"""
    if not _SUMMARY_DIR.exists():
        return []
    results = []
    for f in sorted(_SUMMARY_DIR.glob(f"{school}_*.txt")):
        plan = f.stem.split("_", 1)[1] if "_" in f.stem else f.stem
        # 去除括號內的計畫代號
        plan = re.sub(r'\(114USR[^)]*\)', '', plan).strip()
        plan = re.sub(r'_114USR.*$', '', plan).strip()
        results.append((plan, f.read_text(encoding="utf-8")))
    return results

def _strip_hr(text: str) -> str:
    """移除 markdown 水平分隔線（--- 獨立成行）。"""
    return re.sub(r'(?m)^\s*-{3,}\s*$\n?', '', text).strip()

def _strip_summary_header(text: str) -> str:
    """移除 summary TXT 開頭的「以下為...」說明行與第一個 # 標題行（避免與外層標題重複）。"""
    lines = text.split('\n')
    while lines and (lines[0].startswith('以下為') or re.match(r'^#{1,2}\s', lines[0])):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    return '\n'.join(lines).strip()

def _try_summary_answer(question: str, year: str,
                        kw_plan_list: list[str] | None = None,
                        school: str | None = None) -> str | None:
    """若問到特定學校或議題/SDG 計畫內容，直接回傳 summary TXT 內容。
    kw_plan_list：KW-PRE 已過濾的計畫清單（優先使用，避免重複偵測 label）。
    school：外部傳入的學校（計畫偵測 / 學校偵測優先於內部 _extract_school）。
    """
    if year != "114":
        return None
    if not _SUMMARY_INTENT_RE.search(question):
        return None

    school = school or _extract_school(question)

    def _fmt(s, plan, content):
        body = _strip_summary_header(_strip_hr(content))
        return f"## {s}｜{plan}\n\n{body}"

    if kw_plan_list:
        # KW-PRE 已做好 LABEL 過濾，直接用這份清單找摘要
        if school:
            _school_plans = {e.split('：', 1)[1] for e in kw_plan_list
                             if e.startswith(school + '：')}
            summaries = _find_school_summaries(school)
            if not summaries:
                return None
            if _school_plans:
                summaries = [(p, c) for p, c in summaries if p in _school_plans]
            if not summaries:
                return None
            if len(summaries) == 1:
                return _fmt(school, *summaries[0])
            for plan, content in summaries:
                plan_parts = [p for p in plan.split('：') if len(p) >= 4]
                if plan[:10] in question or any(p in question for p in plan_parts):
                    return _fmt(school, plan, content)
            return "\n\n".join(_fmt(school, p, c) for p, c in summaries)
        else:
            _out_parts = []
            for _entry in kw_plan_list:
                if len(_out_parts) >= 8:
                    break
                _s = _entry.split('：', 1)[0]
                _pkey = _entry.split('：', 1)[1] if '：' in _entry else ''
                _ssums = _find_school_summaries(_s)
                if _ssums:
                    _matched = [(p, c) for p, c in _ssums
                                if not _pkey or p == _pkey or _pkey[:12] in p or p[:12] in _pkey]
                    if _matched:
                        _out_parts.append(_fmt(_s, *_matched[0]))
            return "\n\n".join(_out_parts) if _out_parts else None

    # fallback：kw_plan_list 為空時自行偵測 label key
    _yr_labels = _label_only_index.get(year, {})
    _sdg_m = re.search(r'SDG\s*(\d+)', question, re.IGNORECASE)
    _label_key = f"SDG{_sdg_m.group(1)}" if _sdg_m else None
    if not _label_key:
        for _k in _yr_labels:
            if not _k.startswith("SDG") and _k in question:
                _label_key = _k
                break

    if school:
        summaries = _find_school_summaries(school)
        if not summaries:
            return None
        if _label_key and _yr_labels.get(_label_key):
            _allowed = {e.split('：', 1)[1] for e in _yr_labels[_label_key]
                        if e.startswith(school + '：')}
            if _allowed:
                summaries = [(p, c) for p, c in summaries if p in _allowed]
        if not summaries:
            return None
        if len(summaries) == 1:
            return _fmt(school, *summaries[0])
        for plan, content in summaries:
            plan_parts = [p for p in plan.split('：') if len(p) >= 4]
            if plan[:10] in question or any(p in question for p in plan_parts):
                return _fmt(school, plan, content)
        return "\n\n".join(_fmt(school, p, c) for p, c in summaries)
    else:
        if not _label_key or not _yr_labels.get(_label_key):
            return None
        _entries = _yr_labels[_label_key]
        _out_parts = []
        for _entry in _entries:
            if len(_out_parts) >= 8:
                break
            _s = _entry.split('：', 1)[0]
            _pkey = _entry.split('：', 1)[1] if '：' in _entry else ''
            _ssums = _find_school_summaries(_s)
            if _ssums:
                _matched = [(p, c) for p, c in _ssums
                            if not _pkey or p == _pkey or _pkey[:12] in p or p[:12] in _pkey]
                if _matched:
                    _out_parts.append(_fmt(_s, *_matched[0]))
        return "\n\n".join(_out_parts) if _out_parts else None


_MULTI_REF_RE = re.compile(
    r'以上\s*\d+\s*間|上述\s*\d+\s*間|這\s*\d+\s*間|那\s*\d+\s*間'
    r'|以上這些|上面這些|前面這些|上述計畫|以上計畫'
    r'|這些\S{0,10}計畫|這些學校|這些大學|上述這些'
)

def _extract_listed_plans(text: str) -> list[str]:
    """從前一輪編號清單提取「學校：計畫名」字串，同校多計畫各自獨立保留。"""
    plans = []
    # 主要格式：1. 學校名：計畫名  或  1. **學校名**：計畫名
    for m in re.finditer(
        r'^\d+\.\s+\*{0,2}([^\*：:\n]{2,50}?)\*{0,2}\s*[：:]\s*([^\n]{4,50})',
        text, re.MULTILINE
    ):
        school = m.group(1).strip()
        # 剝掉括號內的更名說明，例如「經國管理學院(112.08.01更名...)」→「經國管理學院」
        school = re.sub(r'[（(][^）)]*[）)]', '', school).strip()
        plan = m.group(2).strip().rstrip('。，、').split('（')[0].split('(')[0].split(' - ')[0].split(' – ')[0].strip()
        if school and 2 <= len(school) <= 25 and plan:
            plans.append(f"{school}：{plan[:30]}")
    if not plans:
        # 備援：只抓學校名（與舊行為相同）
        for m in re.finditer(r'^\d+\.\s+([^\n：:]{2,25})\n', text, re.MULTILINE):
            school = m.group(1).strip().rstrip('。，、')
            if school and 2 <= len(school) <= 25:
                plans.append(school)
    return list(dict.fromkeys(plans))  # 去重、保順序

def _extract_listed_schools(text: str) -> list[str]:
    """向下相容：回傳不重複學校名稱（從 _extract_listed_plans 取學校部分）。"""
    plans = _extract_listed_plans(text)
    seen, schools = set(), []
    for p in plans:
        s = p.split('：')[0]
        if s not in seen:
            seen.add(s)
            schools.append(s)
    return schools


_KW_THRESHOLD = 15  # 命中學校數超過此值就退回 FAISS

def _keyword_lookup(question: str, year: str = "114") -> list[str]:
    """直接關鍵字比對：問題詞 → label_index → 學校清單。"""
    idx = _label_only_index.get(year, {})
    if not idx:
        return []
    matched: dict[str, int] = {}
    q_tokens = set(re.findall(r'[一-鿿]{3,}', question))
    for kw, schools in idx.items():
        hit = kw in question or any(t in kw for t in q_tokens)
        if hit:
            for s in schools:
                matched[s] = matched.get(s, 0) + 1
    ranked = [s for s, _ in sorted(matched.items(), key=lambda x: -x[1])]
    return ranked


def _kw_in_question(kw: str, question: str) -> bool:
    """關鍵字比對：精確子字串 OR 拆 bigram 全命中（處理順序顛倒，如 永續農業 ↔ 農業永續）。"""
    if kw in question:
        return True
    if len(kw) >= 4:
        parts = [kw[i:i+2] for i in range(0, len(kw) - 1, 2)]
        if all(p in question for p in parts):
            return True
    return False


# 六大主要議題，優先比對；無命中才考慮其餘議題
_PRIMARY_TOPICS = {"在地關懷", "環境永續", "健康促進與食品安全", "產業鏈結與經濟永續", "文化永續", "其他社會實踐"}

def _detect_usr_topic(question: str) -> tuple[str | None, list[str]]:
    """
    偵測問題是否命中 USR 議題關鍵字清單或常見提問句型。
    回傳 (議題類別, 該類別所有關鍵字)；無命中回傳 (None, [])。
    分數 = 關鍵字命中數×2 + 句型命中數×1，取最高分類別。
    優先比對六大主要議題，無命中再比對其餘議題。
    """
    topic_scores: dict[str, int] = {}
    kw_hits: dict[str, list[str]] = {}

    for topic, kws in USR_TOPIC_KEYWORDS.items():
        matched = [kw for kw in kws if _kw_in_question(kw, question)]
        if matched:
            kw_hits[topic] = matched
            topic_scores[topic] = topic_scores.get(topic, 0) + len(matched) * 2

    for topic, patterns in USR_TOPIC_QUESTIONS.items():
        for pattern in patterns:
            for i in range(len(pattern) - 4):
                if pattern[i:i+5] in question:
                    topic_scores[topic] = topic_scores.get(topic, 0) + 1
                    break

    if not topic_scores:
        return None, []

    # 優先從六大主要議題中取最高分
    primary_scores = {t: s for t, s in topic_scores.items() if t in _PRIMARY_TOPICS}
    best = max(primary_scores, key=lambda t: primary_scores[t]) if primary_scores else \
           max(topic_scores, key=lambda t: topic_scores[t])

    print(f"[TOPIC] 偵測議題：{best}，分數：{topic_scores[best]}，關鍵字：{kw_hits.get(best, [])}")
    return best, USR_TOPIC_KEYWORDS[best]


def _detect_all_usr_topics(question: str) -> tuple[str | None, list[str]]:
    """列舉型專用：回傳所有有命中的議題類別，合併其關鍵字供 Sequential Query 廣搜。"""
    topic_scores: dict[str, int] = {}
    for topic, kws in USR_TOPIC_KEYWORDS.items():
        matched = [kw for kw in kws if _kw_in_question(kw, question)]
        if matched:
            topic_scores[topic] = len(matched) * 2
    for topic, patterns in USR_TOPIC_QUESTIONS.items():
        for pattern in patterns:
            for i in range(len(pattern) - 4):
                if pattern[i:i+5] in question:
                    topic_scores[topic] = topic_scores.get(topic, 0) + 1
                    break
    if not topic_scores:
        return None, []
    primary_scores = {t: s for t, s in topic_scores.items() if t in _PRIMARY_TOPICS}
    best = max(primary_scores, key=lambda t: primary_scores[t]) if primary_scores else \
           max(topic_scores, key=lambda t: topic_scores[t])
    # 合併所有命中類別的關鍵字（去重）
    merged_kws: list[str] = []
    seen: set[str] = set()
    for topic in sorted(topic_scores, key=lambda t: -topic_scores[t]):
        for kw in USR_TOPIC_KEYWORDS[topic]:
            if kw not in seen:
                seen.add(kw)
                merged_kws.append(kw)
    print(f"[TOPIC-ALL] 命中 {len(topic_scores)} 個類別：{list(topic_scores.keys())}，合併 {len(merged_kws)} 個關鍵字")
    return best, merged_kws


def _count_kw_hits(text: str, kws: list[str]) -> dict[str, int]:
    """計算每個關鍵字在文件中的出現次數，只回傳次數 > 0 的。"""
    return {kw: cnt for kw in kws if (cnt := text.count(kw)) > 0}


def _build_sdg_map(vs) -> dict[str, list[str]]:
    """啟動時掃整個 docstore，建立 {SDG號碼: ["學校：計畫", ...]} 對應表（1-17 全部）。"""
    sdg_srcs: dict[str, set[str]] = {}
    seen_src: set[str] = set()
    for doc in vs.docstore._dict.values():
        raw_src = Path(doc.metadata.get("source", "")).stem
        src = re.sub(r'_formatted$', '', raw_src).strip('_')
        if not src or src in seen_src:
            continue
        seen_src.add(src)
        text = doc.page_content
        for m in re.finditer(r'SDG\s*0?(\d{1,2})', text, re.IGNORECASE):
            n = m.group(1).lstrip('0') or '1'
            if 1 <= int(n) <= 17:
                sdg_srcs.setdefault(n, set()).add(src)
    result: dict[str, list[str]] = {}
    for n, srcs in sdg_srcs.items():
        lines = []
        for src in sorted(srcs):
            parts = src.split('_', 1)
            if len(parts) == 2:
                lines.append(f"{parts[0]}：{parts[1]}")
        result[n] = lines
    counts = {n: len(v) for n, v in sorted(result.items(), key=lambda x: int(x[0]))}
    print(f"[SDG-MAP] 建立完成：{counts}")
    return result


def _seq_query_by_index(kws: list[str], topic: str, index: dict,
                        dedup_by_source: int = 0,
                        min_hits: int = 3,
                        condense: bool = False,
                        priority_kws: list[str] | None = None) -> list[str]:
    """用倒排索引快速查詢命中關鍵字的 chunk，不需全表掃描。
    dedup_by_source=True 時每個來源檔案只保留命中最高的一個 chunk（列舉型用）。
    condense=True 時每筆只輸出學校名稱 + 150 字摘要（列舉型用，節省 context 空間）。
    """
    doc_scores: dict[int, list] = {}  # id(doc) → [doc, total, {kw: cnt}]
    for kw in kws:
        for doc, cnt in index.get(kw, []):
            did = id(doc)
            if did not in doc_scores:
                doc_scores[did] = [doc, 0, {}]
            doc_scores[did][1] += cnt
            doc_scores[did][2][kw] = doc_scores[did][2].get(kw, 0) + cnt

    ranked = sorted(doc_scores.values(), key=lambda x: -x[1])

    # 同一來源只取命中最高的前 N 個 chunk（dedup_by_source=N，0 表示不限）
    if dedup_by_source:
        seen_src: dict[str, int] = {}
        deduped = []
        for entry in ranked:
            src = entry[0].metadata.get("source", "")
            cnt = seen_src.get(src, 0)
            if cnt < dedup_by_source:
                seen_src[src] = cnt + 1
                deduped.append(entry)
        ranked = deduped

    high, mid = [], []
    for doc, total, hits in ranked:
        if total < min_hits:
            continue
        text = _clean_plan_code(doc.page_content)
        src_name = _clean_plan_code(Path(doc.metadata.get("source", "")).stem)
        if condense:
            # chunk 開頭有 prepend 的【school　project（type）】標籤，跳過
            bracket_end = text.find('】\n')
            text_body = text[bracket_end + 2:] if 0 <= bracket_end < 120 else text
            sentences = [s.strip() for s in re.split(r'[。！？\n]', text_body) if len(s.strip()) > 15]
            # 排除純標題行（以下任一即視為 heading，不含實質內容）
            _CN_NUM = r'一二三四五六七八九十百壹貳叁肆伍陸柒捌玖拾'
            def _is_heading(s: str) -> bool:
                # markdown heading（#）
                if re.match(r'^#{1,7}\s', s):
                    return True
                # 中文數字大節標題（一、二、三、叁、...）含大寫數字
                if re.match(rf'^[{_CN_NUM}\d]+[、．.]\s', s):
                    return True
                # （一）（二）... 型子節，不論後面接什麼都算標題
                if re.match(rf'^[（(][{_CN_NUM}\d]{{1,3}}[）)]', s):
                    return True
                # 純注入標籤行（school　project），無其他內容
                if re.match(r'^（[^）　]*　[^）]*）\s*$', s):
                    return True
                return False
            content_sents = [s for s in sentences if not _is_heading(s)]
            # 永遠只從 content_sents 選句，不 fallback 回含標題的 sentences
            pri = [s for s in content_sents if priority_kws and any(kw in s for kw in priority_kws)]
            rest = [s for s in content_sents if s not in pri and any(kw in s for kw in hits)]
            if pri or rest:
                selected = (pri[:3] + rest)[:4] if pri else rest[:4]
            else:
                selected = content_sents[:3]  # 沒有命中詞也取前幾句內容，不輸出標題
            snippet = '。'.join(selected) + '。' if selected else text_body[:300]
            entry = f"【{src_name}】\n{snippet}…"
        else:
            # 非列舉型：優先取使用者查詢詞的句子，再補其他命中詞句子，最多 2 句
            sentences = [s.strip() for s in re.split(r'[。！？\n]', text) if len(s.strip()) > 10]
            pri = [s for s in sentences if priority_kws and any(kw in s for kw in priority_kws)]
            rest = [s for s in sentences if s not in pri and any(kw in s for kw in hits)]
            selected = (pri[:2] + rest)[:2] if pri else rest[:2]
            snippet = "。".join(selected) + "。" if selected else text[:120]
            entry = f"【{src_name}】\n{snippet}"
        high.append(entry) if total >= 5 else mid.append(entry)

    print(f"[SEQ] 高度相關 {len(high)} 篇，部分相關 {len(mid)} 篇"
          + ("（已去重複）" if dedup_by_source else "")
          + ("（精簡模式）" if condense else ""))
    return high + mid


def _seq_query_live(kws: list[str], topic: str, vs,
                    dedup_by_source: bool = True,
                    condense: bool = False,
                    school: str | None = None) -> list[str]:
    """即時掃描所有文件找 LLM 生成的關鍵字（不依賴預建索引）。
    用於預建索引未涵蓋的詞彙（如「流浪動物」、「收容所」）。
    condense=True 時每筆只輸出學校名稱 + 150 字摘要（列舉型用）。
    school 有值時只掃該學校的文件。
    """
    if not kws:
        return []
    all_docs = list(vs.docstore._dict.values())
    if school:
        all_docs = [d for d in all_docs if school in d.metadata.get("source", "")]
    doc_scores: dict[int, list] = {}
    for doc in all_docs:
        text = _clean_plan_code(doc.page_content)
        total = 0
        hits: dict[str, int] = {}
        for kw in kws:
            cnt = text.count(kw)
            if cnt:
                total += cnt
                hits[kw] = cnt
        if total > 0:
            did = id(doc)
            doc_scores[did] = [doc, total, hits]

    ranked = sorted(doc_scores.values(), key=lambda x: -x[1])

    if dedup_by_source:
        seen_src: set[str] = set()
        deduped = []
        for entry in ranked:
            src = entry[0].metadata.get("source", "")
            if src not in seen_src:
                seen_src.add(src)
                deduped.append(entry)
        ranked = deduped

    result = []
    for doc, total, hits in ranked:
        text = _clean_plan_code(doc.page_content)
        hit_summary = "、".join(f"{kw}×{cnt}" for kw, cnt in hits.items())
        if condense:
            src_name = _clean_plan_code(_PATH_SEP_RE.split(doc.metadata.get("source", ""))[-1].rsplit('.', 1)[0])
            first_pos = min((text.find(kw) for kw in hits if text.find(kw) >= 0), default=0)
            start = max(0, first_pos - 30)
            snippet = text[start:start + 400]
            result.append(f"【{src_name}】\n{snippet}…")
        else:
            label = "高度相關" if total >= 3 else "部分相關"
            result.append(f"【{label}｜{topic}｜命中：{hit_summary}】\n{text}")

    print(f"[SEQ-LIVE] 即時掃描找到 {len(result)} 篇（關鍵字：{kws[:5]}...）"
          + ("（精簡模式）" if condense else ""))
    return result


def _faiss_scan_kws(kws: list[str], vs, k: int = 60,
                    dedup_by_source: bool = True,
                    condense: bool = True,
                    school: str | None = None) -> list[str]:
    """FAISS 語意搜尋，替代 _seq_query_live 的全庫掃描。
    對 keyword_index 未涵蓋的詞彙做向量相似度搜尋，回傳與 _seq_query_live 相同的
    【source】\\nsnippet… 格式。
    school 有值時只保留該學校的結果。
    """
    if not kws or vs is None:
        return []

    seen_src: set[str] = set()
    result: list[str] = []

    for kw in kws:
        vec = embeddings.embed_query(kw)
        docs = vs.similarity_search_by_vector(vec, k=k)
        for doc in docs:
            src = doc.metadata.get("source", "")
            if school and school not in src:
                continue
            if dedup_by_source and src in seen_src:
                continue
            seen_src.add(src)
            text = _clean_plan_code(doc.page_content)
            src_name = _clean_plan_code(_PATH_SEP_RE.split(src)[-1].rsplit('.', 1)[0])
            if condense:
                pos = text.find(kw)
                start = max(0, pos - 30) if pos >= 0 else 0
                snippet = text[start:start + 400]
                result.append(f"【{src_name}】\n{snippet}…")
            else:
                result.append(f"【語意相關｜{kw}】\n{text}")

    print(f"[FAISS-SCAN] 語意搜尋 {len(result)} 篇（關鍵字：{kws}）")
    return result


def _prepare_search_query(question: str, history: list) -> str:
    """
    有對話歷史時，用 LLM 改寫問題：
    - 若是追問（含代名詞/省略指涉），替換為具體名稱
    - 若是全新主題，原樣回傳
    回傳 search_question
    """
    from langchain_core.messages import HumanMessage as _HM
    last = history[-1]
    prompt = (
        "你是 USR 計畫書搜尋助理。請判斷新問題是否為追問，輸出 JSON。\n\n"
        f"【前一輪問題】\n{last['q']}\n\n"
        f"【前一輪回答摘要】\n{last['a'][:3000]}\n\n"
        f"【新問題】\n{question}\n\n"
        "任務（追問改寫）：\n"
        "・若新問題是追問（含代名詞/省略指涉/延伸前一輪主題），替換為具體名稱，輸出改寫後的完整問題\n"
        "・若非追問（全新主題），原樣輸出新問題\n\n"
        '只輸出 JSON，不要其他文字：{"search_q": "最終問題"}'
    )
    try:
        res = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_HM(content=prompt)])
        _rc = res.content
        text = (_rc if isinstance(_rc, str) else "".join(str(p) for p in _rc if p)).strip()
        m = re.search(r'\{.*?\}', text, re.DOTALL)
        if m:
            data = json.loads(m.group())
            search_q = (data.get("search_q") or question).strip() or question
            prev_school = _extract_school(history[-1]['q'])
            if search_q != question:
                # LLM 改寫了問題，若學校名還沒補入就加進去
                if prev_school and prev_school not in search_q:
                    search_q = f"{prev_school}：{search_q}"
            elif prev_school and prev_school not in search_q:
                # LLM 未改寫，但問題含「學校」等泛稱 → 替換為前一輪的具體學校名
                # 排除「哪些學校」等列舉意圖
                if re.search(r'學校|該計畫|這個計畫|他們|其', search_q) \
                        and not re.search(r'哪[些個間所].*學校|多所|各大學|各學校', search_q):
                    search_q = re.sub(r'(?<![哪這該])學校', prev_school, search_q, count=1)
                    print(f"[PREP] 泛稱補足 school={prev_school!r}")
            print(f"[PREP] search={search_q!r}")
            return search_q
    except Exception as e:
        print(f"[PREP] 失敗：{e}")
    return question


# ── 啟動時初始化 ──────────────────────────────────────
llm = ChatGoogleGenerativeAI(
    model=os.environ["LLM_MODEL"],
    google_api_key=GOOGLE_API_KEY,
    temperature=0.2,
    thinking_budget=2048,
)
llm_fast = ChatGoogleGenerativeAI(
    model=os.environ.get("LLM_MODEL_FAST", os.environ["LLM_MODEL"]),
    google_api_key=GOOGLE_API_KEY,
    temperature=0.2,
    thinking_budget=512,
)

vectorstores: dict = {}
try:
    vs = load_or_build_index("114")
    vectorstores["114"] = vs
    print("[APP] RAG 114 就緒。")
except FileNotFoundError as e:
    vectorstores["114"] = None
    print(f"[APP] 警告 114：{e}")

# ── SDG 對應表（優先從 sdg_map.json 讀取，不存在才掃 vectorstore 並存檔）──
_sdg_maps: dict[str, dict[str, list[str]]] = {}
_SDG_MAP_PATH = Path("sdg_map.json")

def _load_or_build_sdg_maps() -> None:
    if _SDG_MAP_PATH.exists():
        try:
            with open(_SDG_MAP_PATH, encoding="utf-8") as _f:
                _sdg_maps.update(json.load(_f))
            total = sum(len(v) for yr in _sdg_maps.values() for v in yr.values())
            print(f"[SDG-MAP] 從 sdg_map.json 載入（{total} 筆）")
            return
        except Exception as _e:
            print(f"[SDG-MAP] 載入失敗，重建：{_e}")
    # 從 vectorstore 掃描建立並存檔
    built: dict[str, dict[str, list[str]]] = {}
    for yr, vs in vectorstores.items():
        if vs:
            built[yr] = _build_sdg_map(vs)
    _sdg_maps.update(built)
    try:
        with open(_SDG_MAP_PATH, "w", encoding="utf-8") as _f:
            json.dump(_sdg_maps, _f, ensure_ascii=False, indent=2)
        print(f"[SDG-MAP] 已存至 sdg_map.json")
    except Exception as _e:
        print(f"[SDG-MAP] 存檔失敗：{_e}")

_load_or_build_sdg_maps()

# ── 懶載入鎖（113 年首次請求時才載）──
_lazy_load_lock = threading.Lock()

def _ensure_year_loaded(year: str) -> None:
    """113 年索引懶載入，只有第一次被請求時才從磁碟載入。"""
    if year == "114" or vectorstores.get(year) is not None:
        return
    with _lazy_load_lock:
        if vectorstores.get(year) is not None:
            return
        print(f"[APP] 懶載入 {year} 年索引...")
        try:
            _vs = load_or_build_index(year)
            vectorstores[year] = _vs
            if year not in _sdg_maps:
                _sdg_maps[year] = _build_sdg_map(_vs)
            print(f"[APP] {year} 年索引就緒。")
        except FileNotFoundError as e:
            vectorstores[year] = None
            print(f"[APP] 警告 {year}：{e}")

init_qa(embeddings=embeddings)

# ── 關鍵字索引 ────────────────────────────────────────
_keyword_index: dict[str, dict] = {}
_LABEL_INDEX_PATH    = Path("114_output/label_index.json")
# 優先 kw_chunks_test（本地開發用大檔），Render 沒有時 fallback 到 kw_chunks.json
_KW_CHUNKS_FULL_PATH = Path("114_output/kw_chunks_test.json")
_KW_CHUNKS_GZ_PATH   = Path("114_output/kw_chunks_test.json.gz")
_KW_CHUNKS_PATH      = (
    _KW_CHUNKS_FULL_PATH if _KW_CHUNKS_FULL_PATH.exists()
    else Path("114_output/kw_chunks.json")
)
_LOCATION_INDEX_PATH = Path("114_output/location_index.json")

# 純 label 索引（不被 kw_chunks 蓋掉），供 KW-PRE step 0 直接命中用
_label_only_index: dict = {}

# 國內實踐場域索引（學校/計畫 → 場域清單）
_location_index: dict = {}

def _kw_entry_plan(e) -> str:
    """從 keyword_index entry 取計畫名（dict 或舊格式 str 皆相容）。"""
    return e["plan"] if isinstance(e, dict) else e

def _load_kw_index() -> None:
    """載入 label_index.json（標籤資料）至 _label_only_index；kw_chunks.json（chunk 資料）至 _keyword_index。兩者分開不合併。"""
    import gzip
    _skip_chunks = os.getenv("SKIP_KW_CHUNKS", "").strip() == "1"
    for path, tag in [(_LABEL_INDEX_PATH, "LABEL-IDX"), (_KW_CHUNKS_PATH, "KW-CHUNKS")]:
        if tag == "KW-CHUNKS" and _skip_chunks:
            print(f"[{tag}] SKIP_KW_CHUNKS=1，略過（省記憶體模式）。")
            continue
        # kw_chunks：優先找 .json，沒有就找 .gz
        actual_path = path
        if tag == "KW-CHUNKS" and not path.exists() and _KW_CHUNKS_GZ_PATH.exists():
            actual_path = _KW_CHUNKS_GZ_PATH
        if not actual_path.exists():
            print(f"[{tag}] 找不到 {path.name}，略過。")
            continue
        try:
            if actual_path.suffix == ".gz":
                with gzip.open(actual_path, "rt", encoding="utf-8") as _f:
                    _data = json.load(_f)
            else:
                with open(actual_path, encoding="utf-8") as _f:
                    _data = json.load(_f)
            for yr in ("114", "113"):
                for k, v in _data.get(yr, {}).items():
                    if tag == "LABEL-IDX":
                        # label 只存 _label_only_index，不進 _keyword_index
                        _label_only_index.setdefault(yr, {})[k] = v
                        if len(k) >= 2:
                            jieba.add_word(k)
                    else:
                        # kw_chunks 只存 _keyword_index
                        _keyword_index.setdefault(yr, {})[k] = v
            total_kw = sum(len(v) for v in _keyword_index.values())
            total_lbl = sum(len(v) for v in _label_only_index.values())
            print(f"[{tag}] 載入 {actual_path.name}，kw_index={total_kw} / label_index={total_lbl}")
        except Exception as _e:
            print(f"[{tag}] 載入失敗：{_e}")

    # 地區別名補充：label_index 用 "桃竹苗宜花"，但使用者可能只說 "桃竹苗"
    # "宜花東" 不加 alias（因台東屬高屏澎東，由縣市偵測路徑處理即可）
    _REGION_ALIASES: dict[str, str] = {
        "桃竹苗": "桃竹苗宜花",
    }
    for yr in ("114", "113"):
        yr_labels = _label_only_index.get(yr, {})
        for alias, canonical in _REGION_ALIASES.items():
            if alias not in yr_labels and canonical in yr_labels:
                yr_labels[alias] = yr_labels[canonical]
                jieba.add_word(alias)

_load_kw_index()


def _load_location_index() -> None:
    if not _LOCATION_INDEX_PATH.exists():
        print(f"[LOCATION] 找不到 {_LOCATION_INDEX_PATH.name}，略過。")
        return
    try:
        with open(_LOCATION_INDEX_PATH, encoding="utf-8") as _f:
            data = json.load(_f)
        for yr in ("114", "113"):
            if yr in data:
                _location_index[yr] = data[yr]
        total = sum(len(v.get("plans", {})) for v in _location_index.values())
        print(f"[LOCATION] 載入 {_LOCATION_INDEX_PATH.name}，{total} 個計畫場域資料")
    except Exception as _e:
        print(f"[LOCATION] 載入失敗：{_e}")

_load_location_index()

# 縣市→計畫反查表（以實踐場域為準，非學校地址）
_FULL_TO_SHORT_COUNTY: dict[str, str] = {
    '高雄市': '高雄', '屏東縣': '屏東', '臺東縣': '台東', '台東縣': '台東',
    '臺南市': '台南', '台南市': '台南', '臺北市': '台北', '台北市': '台北',
    '新北市': '新北', '臺中市': '台中', '台中市': '台中', '桃園市': '桃園',
    '新竹市': '新竹', '新竹縣': '新竹', '苗栗縣': '苗栗', '彰化縣': '彰化',
    '南投縣': '南投', '雲林縣': '雲林', '嘉義市': '嘉義', '嘉義縣': '嘉義',
    '宜蘭縣': '宜蘭', '花蓮縣': '花蓮', '澎湖縣': '澎湖', '金門縣': '金門',
    '連江縣': '馬祖', '基隆市': '基隆',
    # 短名直通（location_index 可能已用短名儲存）
    '台北': '台北', '臺北': '台北', '新北': '新北', '基隆': '基隆',
    '桃園': '桃園', '新竹': '新竹', '苗栗': '苗栗', '台中': '台中', '臺中': '台中',
    '彰化': '彰化', '南投': '南投', '雲林': '雲林', '嘉義': '嘉義',
    '台南': '台南', '臺南': '台南', '高雄': '高雄', '屏東': '屏東',
    '台東': '台東', '臺東': '台東', '花蓮': '花蓮', '宜蘭': '宜蘭',
    '澎湖': '澎湖', '金門': '金門', '馬祖': '馬祖',
}
_location_county_plans: dict[str, set[str]] = {}
_location_district_plans: dict[str, set[str]] = {}
_DIST_STRIP_RE = re.compile(r'[區鄉鎮市村里]$')

# 靜態台灣鄉鎮區 → 縣市對照表
_TAIWAN_DISTRICT_MAP: dict[str, str] = {}
try:
    _tw_dist_path = Path(__file__).parent / "taiwan_districts.json"
    if _tw_dist_path.exists():
        _tw_raw = json.loads(_tw_dist_path.read_text(encoding="utf-8"))
        _TAIWAN_DISTRICT_MAP = {k: v for k, v in _tw_raw.items() if not k.startswith("_")}
        print(f"[DISTRICT] 載入台灣鄉鎮區對照表：{len(_TAIWAN_DISTRICT_MAP)} 筆")
except Exception as _e:
    print(f"[DISTRICT] 載入台灣鄉鎮區對照表失敗：{_e}")
for _yr_loc in _location_index.values():
    for _loc_plan, _loc_info in _yr_loc.get("plans", {}).items():
        for _field in _loc_info.get("fields", []):
            _full_c = _field.get("county", "")
            if _full_c:
                _short_c = _FULL_TO_SHORT_COUNTY.get(_full_c)
                if _short_c:
                    _location_county_plans.setdefault(_short_c, set()).add(_loc_plan)
            # district 欄位（如 "中壢區"）
            _dist_v = _field.get("district", "")
            if _dist_v:
                _dk = _DIST_STRIP_RE.sub('', _dist_v)
                if len(_dk) >= 2:
                    _location_district_plans.setdefault(_dk, set()).add(_loc_plan)
            # location 文字裡的「縣/市+X區/X鄉/X鎮」（如 "桃園市中壢區龍安里"）
            # 也抓開頭直接是地區名的情況（如 "中壢商業高中"、"樸樹咖啡中壢一號"）
            _loc_v = _field.get("location", "")
            if _loc_v:
                for _dm in re.finditer(r'(?:縣|市)([一-鿿]{2,3})[區鄉鎮市]', _loc_v):
                    _dk = _dm.group(1)
                    if len(_dk) >= 2:
                        _location_district_plans.setdefault(_dk, set()).add(_loc_plan)
                # 直接出現地區名（不帶縣市前綴），掃已知鄉鎮對照表
                for _town in _TAIWAN_DISTRICT_MAP:
                    if len(_town) >= 2 and _town in _loc_v:
                        _dk2 = _DIST_STRIP_RE.sub('', _town)
                        if len(_dk2) >= 2:
                            _location_district_plans.setdefault(_dk2, set()).add(_loc_plan)


_LOCATION_INTENT_RE = re.compile(
    r'實踐場域|計畫場域|執行場域|合作場域|場域(在哪|位置|縣市|鄉鎮|所在|地點|有哪)|'
    r'(場域|實踐地點|執行場域|合作場域).{0,5}(在哪|哪裡|哪些|什麼|縣市)|'
    r'在哪.{0,5}實踐|在哪.{0,5}場域'
)

# 場域數量排名查詢：「哪個學校場域最多」、「場域數量排名」等
_LOCATION_RANK_RE = re.compile(
    r'哪.{0,12}(?:固定)?(?:實踐|執行|合作)?場域.{0,5}最多'
    r'|(?:固定)?(?:實踐|執行|合作)?場域.{0,5}(?:最多|數量最多|最豐富|最廣|最大量)'
    r'|最多.{0,5}(?:實踐|執行|合作)?場域'
    r'|(?:固定)?(?:實踐|執行)?場域.{0,8}(?:數量|排名|排行).{0,8}(?:最多|第一|冠軍|排名)?'
    r'|場域數量.{0,5}(?:哪|最|排)'
)

# 區域 × 計畫類型交叉統計偵測
_CROSSTAB_REGIONS = ['北北基金馬', '桃竹苗宜花', '桃竹苗', '中彰投', '雲嘉南', '高屏澎東']
_CROSSTAB_TYPES   = ['萌芽型', '深耕型', '永續發展類國際合作型', '永續發展類特色永續型',
                     '國際合作型', '特色永續型']
_CROSSTAB_REGION_RE = re.compile('|'.join(re.escape(r) for r in _CROSSTAB_REGIONS))
_CROSSTAB_TYPE_RE   = re.compile('|'.join(re.escape(t) for t in _CROSSTAB_TYPES))

# 查詢詞 → overseas_fields 的 region 值（None = 全部海外）
_OVERSEAS_KW_TO_REGIONS: dict[str, list[str] | None] = {
    '東南亞': ['東南亞'],
    '東北亞': ['東北亞'],
    '歐美':   ['歐洲', '美洲'],
    '歐洲':   ['歐洲'],
    '美洲':   ['美洲'],
    '南亞':   ['南亞'],
    '大洋洲': ['大洋洲'],
    '非洲':   ['非洲'],
    '海外':    None,
    '國外':    None,
    '境外':    None,
    '海外地區': None,
    '海外場域': None,
    '國際':    None,
}

def _get_overseas_regions(keywords: list[str]) -> list[str] | None:
    """
    從查詢詞推導目標 region 清單。
    回傳 None = 全部海外；回傳 [] = 非海外查詢；回傳 ['東南亞', ...] = 指定地區。
    """
    regions: set[str] = set()
    want_all = False
    is_overseas_query = False
    for kw in keywords:
        mapping = _OVERSEAS_KW_TO_REGIONS.get(kw)
        if kw in _OVERSEAS_KW_TO_REGIONS:
            is_overseas_query = True
            if mapping is None:
                want_all = True
            else:
                regions.update(mapping)
    if not is_overseas_query:
        return []          # 非海外查詢
    if want_all and not regions:
        return None        # 全部海外
    return list(regions) if regions else None


def _try_location_answer(question: str, year: str,
                          plan_keys: list[str] | None = None,
                          ask_location: bool = False,
                          keywords: list[str] | None = None,
                          district: str = "",
                          counties: list[str] | None = None) -> str | None:
    """場域查詢短路：直接從 location_index 回傳結構化場域資訊。
    - 有學校名 → 回傳該校所有計畫場域
    - 無學校名但有 plan_keys（縣市 label 命中）→ 回傳該縣市計畫場域清單
    - keywords 含海外地區詞 → 改查 overseas_fields
    """
    if not ask_location and not _LOCATION_INTENT_RE.search(question):
        return None
    loc_yr = _location_index.get(year) or _location_index.get("114", {})
    plans_data = loc_yr.get("plans", {})

    # ── 海外場域查詢 ──────────────────────────────────────
    overseas_regions = _get_overseas_regions(keywords or [])
    # overseas_regions: None=全部海外, []=非海外, ['東南亞',...]=指定地區
    if overseas_regions != []:
        results: list[tuple[str, list[str]]] = []
        for pk, p in plans_data.items():
            ofields = p.get("overseas_fields", [])
            if not ofields:
                continue
            if overseas_regions is not None:
                ofields = [of for of in ofields if of.get("region") in overseas_regions]
            if not ofields:
                continue
            field_strs = []
            for of in ofields:
                country  = of.get("country", "")
                region   = of.get("region", "")
                city     = of.get("city", "")
                location = of.get("location", "")
                label = f"{country}（{region}）" if region else country
                parts = [label, city, location]
                s = "　".join(x for x in parts if x)
                if s:
                    field_strs.append(s)
            if field_strs:
                results.append((pk, field_strs))
        if not results:
            return None
        region_label = "、".join(sorted({r for kw in (keywords or [])
                                          for r in (_OVERSEAS_KW_TO_REGIONS.get(kw) or [])})) or "海外"
        lines = [f"共找到 **{len(results)} 個**計畫在 {region_label} 地區有實踐場域：\n"]
        for i, (pk, field_strs) in enumerate(results, 1):
            school_name = pk.split("：", 1)[0]
            plan_name   = pk.split("：", 1)[1] if "：" in pk else pk
            field_text  = "\n".join(f"   - {s}" for s in field_strs)
            lines.append(f"{i}. **{school_name}**：{plan_name} 海外實踐場域：")
            lines.append(field_text + "\n")
        return "\n".join(lines)

    # ── 學校層級 ──────────────────────────────────────────
    school = _extract_school(question)
    if school:
        sc_data = loc_yr.get("schools", {}).get(school)
        if not sc_data:
            return None
        lines = [f"**{school}** 共有 {len(sc_data['plans'])} 個計畫，國內實踐場域如下：\n"]
        for i, pk in enumerate(sc_data["plans"], 1):
            plan_name = pk.split("：", 1)[1] if "：" in pk else pk
            p = plans_data.get(pk, {})
            fields = p.get("fields", [])
            field_strs = []
            for f in fields:
                parts = [f.get("county", ""), f.get("district", ""), f.get("location", "")]
                s = "　".join(x for x in parts if x)
                if s:
                    field_strs.append(s)
            field_text = "\n".join(f"   - {s}" for s in field_strs) if field_strs else "   （無場域資料）"
            lines.append(f"{i}. **{plan_name}** 執行場域：")
            lines.append(field_text + "\n")
        return "\n".join(lines)

    # ── 縣市層級：plan_keys 由外部傳入（label 命中的計畫集）──
    if not plan_keys:
        return None

    def _field_matches_district(f: dict, dist: str) -> bool:
        if not dist:
            return True
        d = f.get("district", "")
        l = f.get("location", "")
        # district 欄位包含，或 location 文字包含地區名
        return dist in d or dist in l

    _UNI_KEYWORDS = re.compile(r'大學|學院|科技大|科大|專科|技術學院')

    def _is_real_field(f: dict) -> bool:
        """排除合作大學/學院被當成場域的情況（大學是合作機構而非執行場域）。"""
        loc = f.get("location", "")
        return not _UNI_KEYWORDS.search(loc)

    MAX_DISPLAY = 25
    result_plans: list[tuple[str, list[str]]] = []
    for pk in plan_keys:
        p = plans_data.get(pk, {})
        fields = p.get("fields", [])
        if counties:
            county_fields = [f for f in fields
                             if any(c in f.get("county", "") or f.get("county", "") in c
                                    for c in counties)]
            # 若縣市命中的場域全是大學/學校，不將此計畫列入（避免「合作大學誤判縣市」）
            real_county_fields = [f for f in county_fields if _is_real_field(f)]
            if not real_county_fields:
                continue
            fields = county_fields   # 顯示時仍含學校場域，但不用學校場域決定是否收入結果
        if district:
            fields = [f for f in fields if _field_matches_district(f, district)]
        if not fields:
            continue
        field_strs = []
        for f in fields:
            parts = [f.get("county", ""), f.get("district", ""), f.get("location", "")]
            s = "　".join(x for x in parts if x)
            if s:
                field_strs.append(s)
        if field_strs:
            result_plans.append((pk, field_strs))

    if not result_plans:
        return None

    dist_label = f"（{district}）" if district else ""
    total = len(result_plans)
    show = result_plans[:MAX_DISPLAY]
    lines = [f"共 **{total} 個**計畫在{dist_label}有場域資料：\n"]
    for i, (pk, field_strs) in enumerate(show, 1):
        school_name = pk.split("：", 1)[0]
        plan_name   = pk.split("：", 1)[1] if "：" in pk else pk
        field_text  = "\n".join(f"   - {s}" for s in field_strs)
        lines.append(f"{i}. **{school_name}**：{plan_name} 執行場域：")
        lines.append(field_text + "\n")
    if total > MAX_DISPLAY:
        lines.append(f"（僅顯示前 {MAX_DISPLAY} 個）")
    return "\n".join(lines)


def _location_rank_answer(year: str, question: str, top_n: int = 15) -> str:
    """場域數量排名：統計各學校跨計畫不重複場域地點數，回傳 Markdown 排名表。"""
    from collections import defaultdict
    loc_yr = _location_index.get(year) or _location_index.get("114", {})
    plans_data = loc_yr.get("plans", {})

    # 判斷問的是「計畫層級」還是「學校層級」
    ask_plan = bool(re.search(r'計畫|哪個計畫|哪件計畫', question))
    ask_school = bool(re.search(r'學校|大學|科大|科技大學|哪間|哪所|哪個學校', question))
    by_school = ask_school or not ask_plan

    if by_school:
        school_locs: dict[str, set] = defaultdict(set)
        school_plan_cnt: dict[str, int] = defaultdict(int)
        for pk, info in plans_data.items():
            school = pk.split("：")[0]
            school_plan_cnt[school] += 1
            for f in info.get("fields", []):
                loc = f.get("location", "")
                if loc:
                    school_locs[school].add(loc)
        ranked = sorted(school_locs.items(), key=lambda x: len(x[1]), reverse=True)
        lines = [f"**各學校場域數量排名（前 {min(top_n, len(ranked))} 名）**：\n"]
        for i, (school, locs) in enumerate(ranked[:top_n], 1):
            n_plans = school_plan_cnt[school]
            lines.append(f"{i}. **{school}**：{len(locs)} 個場域（{n_plans} 件計畫）")
    else:
        plan_locs: list[tuple[int, str]] = []
        for pk, info in plans_data.items():
            locs = {f.get("location", "") for f in info.get("fields", []) if f.get("location")}
            plan_locs.append((len(locs), pk))
        plan_locs.sort(reverse=True)
        lines = [f"**各計畫場域數量排名（前 {min(top_n, len(plan_locs))} 名）**：\n"]
        for i, (cnt, pk) in enumerate(plan_locs[:top_n], 1):
            school = pk.split("：")[0]
            pname = pk.split("：", 1)[1] if "：" in pk else pk
            lines.append(f"{i}. **{school}**：{pname[:40]}…（{cnt} 個場域）")

    return "\n".join(lines)


def _crosstab_answer(year: str, question: str) -> str | None:
    """區域 × 計畫類型交叉統計。
    偵測問題中出現 ≥2 個區域標籤且至少1個類型標籤時觸發，
    回傳每個區域下各類型的學校清單與件數。
    """
    found_regions = list(dict.fromkeys(m for m in _CROSSTAB_REGION_RE.findall(question)
                                       if m in _CROSSTAB_REGIONS))
    # 桃竹苗 = 桃竹苗宜花 的別名；去重
    if '桃竹苗' in found_regions and '桃竹苗宜花' in found_regions:
        found_regions = [r for r in found_regions if r != '桃竹苗']

    found_types = list(dict.fromkeys(m for m in _CROSSTAB_TYPE_RE.findall(question)
                                     if m in _CROSSTAB_TYPES))
    # 別名正規化
    type_map = {'國際合作型': '永續發展類國際合作型', '特色永續型': '永續發展類特色永續型'}
    found_types = [type_map.get(t, t) for t in found_types]
    found_types = list(dict.fromkeys(found_types))

    # 若只提到1個區域且無類型 → 不走此路
    # 至少需要 2 個地區才觸發交叉統計；單一地區交給 label_direct 處理
    if len(found_regions) < 2:
        return None
    # 補齊：若有區域但無明確類型 → 預設全部4種
    if not found_types:
        found_types = ['萌芽型', '深耕型', '永續發展類國際合作型', '永續發展類特色永續型']

    lbl_yr = _label_only_index.get(year) or _label_only_index.get("114", {})

    lines: list[str] = ["【交叉統計】\n"]
    grand_total = 0
    type_totals: dict[str, int] = {t: 0 for t in found_types}

    for r in found_regions:
        r_set = set(lbl_yr.get(r, []))
        region_total = len(r_set)
        lines.append(f"**{r}**（共 {region_total} 件）")
        for t in found_types:
            t_set = set(lbl_yr.get(t, []))
            crossed = sorted(r_set & t_set)
            type_totals[t] += len(crossed)
            grand_total += len(crossed)
            if crossed:
                from collections import defaultdict
                school_plans: dict[str, list[str]] = defaultdict(list)
                for p in crossed:
                    _s = p.split("：", 1)[0]
                    _pn = _clean_plan_code(p.split("：", 1)[1] if "：" in p else p)
                    school_plans[_s].append(_pn)
                n_schools = len(school_plans)
                lines.append(f"- {t}（{len(crossed)} 件，{n_schools} 校）：")
                for _s in sorted(school_plans.keys()):
                    _pns = school_plans[_s]
                    lines.append(f"  - {_s}：{'、'.join(_pns)}")
                lines.append("")
            else:
                lines.append(f"- {t}：0 件")
                lines.append("")
        lines.append("")

    # 彙總列
    lines.append("---")
    lines.append("**各類型合計**")
    for t in found_types:
        lines.append(f"- {t}：{type_totals[t]} 件")

    return "\n".join(lines)


# ── Fan-out 查詢函式 ───────────────────────────────────

_LOCATION_QUERY_RE = re.compile(
    r'場域|在哪|哪裡|哪個地方|哪個縣|哪個市|縣市|地點|位置|海外|國外|境外|實踐地'
)

def _fanout_summary(plan_keys: list[str], year: str) -> dict[str, str]:
    """讀取候選計畫的 summary 文字，回傳 {plan_key: summary_text}。"""
    if year != "114" or not _SUMMARY_DIR.exists():
        return {}
    results = {}
    for key in plan_keys:
        school, _, title = key.partition("：")
        if not school:
            continue
        # 以學校名為前綴搜尋 summary 檔
        for f in sorted(_SUMMARY_DIR.glob(f"{school}_*.txt")):
            stem = f.stem
            # 去除計畫代號括號，取計畫名
            plan_in_file = re.sub(r'\(114USR[^)]*\)', '', stem.split("_", 1)[-1]).strip()
            if title and (title in plan_in_file or plan_in_file in title):
                results[key] = _strip_summary_header(f.read_text(encoding="utf-8"))
                break
    return results


def _fanout_kw_chunks(keywords: list[str], plan_keys: list[str], year: str) -> dict[str, str]:
    """從 kw_chunks 索引取候選計畫的關鍵字片段，回傳 {plan_key: snippet}。"""
    kw_idx = _keyword_index.get(year, {})
    if not kw_idx or not keywords:
        return {}
    plan_set = set(plan_keys) if plan_keys else None
    snippets: dict[str, list[str]] = {}
    for kw in keywords:
        entries = kw_idx.get(kw, [])
        for e in entries:
            p = _kw_entry_plan(e) if isinstance(e, dict) else e
            if plan_set and p not in plan_set:
                continue
            text = e.get("text", "") if isinstance(e, dict) else ""
            if text:
                snippets.setdefault(p, []).append(text[:300])
    return {k: "\n".join(v[:3]) for k, v in snippets.items()}


def _fanout_faiss(question: str, vecs: dict, plan_keys: list[str] | None,
                  fetch_k: int = 60) -> list:
    """FAISS 語意搜尋，回傳 docs 列表。"""
    try:
        docs = vs.similarity_search_by_vector(vecs.get("main", []), k=fetch_k)
    except Exception:
        return []

    # 用候選計畫過濾
    if plan_keys:
        plan_set = set(plan_keys)
        docs = [d for d in docs
                if any(p in (d.metadata.get("plan_name", "") or d.metadata.get("source", ""))
                       for p in plan_set)]

    print(f"[FANOUT-FAISS] chunk={len(docs)}")
    return docs


def _livescan_fallback(question: str, plan_keys: list[str] | None) -> list:
    """LIVESCAN：對 kw_chunks 逐計畫掃描，回傳類 doc 物件列表。"""
    from langchain_core.documents import Document as _Doc
    results = []
    kw_idx = _keyword_index.get("114", {})
    scan_plans = set(plan_keys) if plan_keys else None
    seen: set[str] = set()
    for kw, entries in kw_idx.items():
        for e in entries:
            if not isinstance(e, dict):
                continue
            p = _kw_entry_plan(e)
            if scan_plans and p not in scan_plans:
                continue
            text = e.get("text", "")
            if not text or text in seen:
                continue
            if question[:10] in text or any(k in text for k in question.split()[:4]):
                seen.add(text)
                results.append(_Doc(page_content=text, metadata={"plan_name": p, "source": p}))
                if len(results) >= 45:
                    break
        if len(results) >= 45:
            break
    print(f"[LIVESCAN] 回傳 {len(results)} 筆")
    return results


def _fanout_location(question: str, plan_keys: list[str], year: str) -> str:
    """從 location_index 取結構化場域資訊，格式化為文字（所有問題均執行）。"""
    loc_yr = _location_index.get(year, {})
    loc_plans = loc_yr.get("plans", {})
    if not loc_plans:
        return ""
    parts = []
    for key in plan_keys:
        info = loc_plans.get(key)
        if not info:
            continue
        school, _, title = key.partition("：")
        lines = [f"【{school}・{title[:25]}】"]
        # 國內場域
        for f in info.get("fields", [])[:5]:
            loc_str = "　".join(x for x in [f.get("county"), f.get("district"), f.get("location")] if x)
            if loc_str:
                lines.append(f"  國內：{loc_str}")
        # 海外場域
        for f in info.get("overseas_fields", [])[:5]:
            loc_str = f"{f.get('country','')} {f.get('city','')} {f.get('location','')}".strip()
            if loc_str:
                lines.append(f"  海外：{loc_str}（{f.get('period','')}）")
        if len(lines) > 1:
            parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ── 路由 ──────────────────────────────────────────────
def _load_plans(year: str = "114"):
    md_dir = MD_DIR if year == "114" else MD_DIR_113
    plans = []
    for i, f in enumerate(sorted(md_dir.glob("*.md"))):
        name = re.sub(r'\([^)]*\)', '', f.stem).replace('_formatted', '').strip('_').strip()
        parts = name.split('_', 1)
        if len(parts) == 2:
            school = re.sub(r'學校財團法人.+', '', parts[0]).strip()
            title  = parts[1].strip()
            plans.append({"school": school, "title": title,
                          "theme": _get_theme(title), "idx": i})
    return plans

@app.route("/")
def index():
    authenticated = not SITE_PASSWORD or session.get("authenticated", False)
    username = session.get("username", "") if authenticated else ""
    p114 = _load_plans("114")
    p113 = _load_plans("113")
    _school_set = {p["school"] for p in p114 + p113}
    for s in list(_school_set):
        if s.startswith("國立"):
            _school_set.add(s[2:])  # 加入去掉「國立」的別名，如「中興大學」
    schools_sorted = sorted(_school_set, key=len, reverse=True)
    return render_template("index.html", authenticated=authenticated,
        username=username, is_admin=_is_admin(),
        plans_114=p114, plans_113=p113,
        schools_sorted=schools_sorted)


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    u = (data.get("username") or "").strip()
    p = (data.get("password") or "").strip()
    with _get_db() as _db:
        has_any = _db.execute("SELECT COUNT(*) FROM site_users").fetchone()[0] > 0
    if not has_any and not SITE_USERS:
        return jsonify({"ok": False, "error": "系統尚未設定帳號，請聯絡管理員。"}), 503
    valid = _check_login(u, p)
    if valid:
        session.permanent = True
        session["authenticated"] = True
        session["username"] = u or ""
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "帳號或密碼錯誤，請再試一次。"}), 401


@app.route("/logout")
def logout():
    session.pop("authenticated", None)
    session.pop("username", None)
    return redirect(url_for("index"))


@app.route("/api/conversations", methods=["GET"])
def api_list_conversations():
    if not session.get("authenticated"):
        return jsonify({"error": "unauthorized"}), 401
    user_id = session.get("username") or "user"
    with _get_db() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id=? ORDER BY updated_at DESC LIMIT 100",
            (user_id,)
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/conversations", methods=["POST"])
def api_create_conversation():
    if not session.get("authenticated"):
        return jsonify({"error": "unauthorized"}), 401
    user_id = session.get("username") or "user"
    data = request.get_json() or {}
    conv_id = data.get("id") or str(_uuid.uuid4())
    title = data.get("title", "新對話")
    now = time.time()
    with _get_db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
            (conv_id, user_id, title, now, now)
        )
    return jsonify({"id": conv_id})

@app.route("/api/conversations/<conv_id>", methods=["GET"])
def api_get_conversation(conv_id):
    if not session.get("authenticated"):
        return jsonify({"error": "unauthorized"}), 401
    user_id = session.get("username") or "user"
    with _get_db() as conn:
        conv = conn.execute("SELECT id, title, user_id FROM conversations WHERE id=?", (conv_id,)).fetchone()
        if not conv or conv["user_id"] != user_id:
            return jsonify({"error": "not found"}), 404
        messages = conn.execute(
            "SELECT role, content, timestamp FROM conv_messages WHERE conversation_id=? ORDER BY timestamp ASC",
            (conv_id,)
        ).fetchall()
    return jsonify({"id": conv_id, "title": conv["title"], "messages": [dict(m) for m in messages]})

@app.route("/api/conversations/<conv_id>", methods=["DELETE"])
def api_delete_conversation(conv_id):
    if not session.get("authenticated"):
        return jsonify({"error": "unauthorized"}), 401
    user_id = session.get("username") or "user"
    with _get_db() as conn:
        conv = conn.execute("SELECT user_id FROM conversations WHERE id=?", (conv_id,)).fetchone()
        if not conv or conv["user_id"] != user_id:
            return jsonify({"error": "not found"}), 404
        conn.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
    return jsonify({"ok": True})

@app.route("/api/conversations/<conv_id>/title", methods=["PATCH"])
def api_update_title(conv_id):
    if not session.get("authenticated"):
        return jsonify({"error": "unauthorized"}), 401
    user_id = session.get("username") or "user"
    data = request.get_json() or {}
    title = (data.get("title") or "").strip()[:50] or "新對話"
    with _get_db() as conn:
        conv = conn.execute("SELECT user_id FROM conversations WHERE id=?", (conv_id,)).fetchone()
        if not conv or conv["user_id"] != user_id:
            return jsonify({"error": "not found"}), 404
        conn.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?", (title, time.time(), conv_id))
    return jsonify({"ok": True})


@app.route("/admin")
def admin_page():
    if not _is_admin():
        return redirect("/")
    return render_template("admin.html")

@app.route("/api/admin/stats")
def api_admin_stats():
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    with _get_db() as conn:
        users = conn.execute("""
            SELECT
                c.user_id,
                COUNT(DISTINCT c.id)                                    AS conv_count,
                SUM(CASE WHEN m.role='user' THEN 1 ELSE 0 END)         AS question_count,
                SUM(CASE WHEN m.role='user'
                         AND m.timestamp > strftime('%s','now','start of day')
                         THEN 1 ELSE 0 END)                             AS today_count,
                MAX(c.updated_at)                                       AS last_active,
                (SELECT lm.content FROM conv_messages lm
                 JOIN conversations lc ON lm.conversation_id = lc.id
                 WHERE lc.user_id = c.user_id AND lm.role = 'user'
                 ORDER BY lm.timestamp DESC LIMIT 1)                    AS last_question
            FROM conversations c
            LEFT JOIN conv_messages m ON m.conversation_id = c.id
            GROUP BY c.user_id
            ORDER BY last_active DESC
        """).fetchall()
        result = [dict(u) for u in users]
    return jsonify(result)

@app.route("/api/admin/user/<username>/messages")
def api_admin_user_messages(username):
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    with _get_db() as conn:
        msgs = conn.execute("""
            SELECT m.content, m.timestamp, c.title
            FROM conv_messages m
            JOIN conversations c ON m.conversation_id = c.id
            WHERE c.user_id = ? AND m.role = 'user'
            ORDER BY m.timestamp DESC
            LIMIT 200
        """, (username,)).fetchall()
    return jsonify([dict(m) for m in msgs])

@app.route("/api/admin/users_list", methods=["GET"])
def api_admin_users_list():
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    with _get_db() as conn:
        rows = conn.execute("SELECT username, created_at FROM site_users ORDER BY created_at ASC").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/admin/users_list", methods=["POST"])
def api_admin_add_user():
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    data = request.get_json() or {}
    username = (data.get("username") or "").strip()
    password = (data.get("password") or "").strip()
    if not username or not password:
        return jsonify({"error": "帳號和密碼不得為空"}), 400
    try:
        with _get_db() as conn:
            conn.execute(
                "INSERT INTO site_users (username, password, created_at) VALUES (?,?,?)",
                (username, generate_password_hash(password), time.time())
            )
        return jsonify({"ok": True})
    except Exception:
        return jsonify({"error": "帳號已存在"}), 409

@app.route("/api/admin/user_account/<username>", methods=["DELETE"])
def api_admin_delete_user(username):
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    if username in ADMIN_USERS:
        return jsonify({"error": "不能刪除管理員帳號"}), 400
    with _get_db() as conn:
        conn.execute("DELETE FROM site_users WHERE username=?", (username,))
    return jsonify({"ok": True})

@app.route("/api/admin/user_account/<username>/password", methods=["PATCH"])
def api_admin_change_password(username):
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    data = request.get_json() or {}
    password = (data.get("password") or "").strip()
    if not password:
        return jsonify({"error": "密碼不得為空"}), 400
    with _get_db() as conn:
        conn.execute("UPDATE site_users SET password=? WHERE username=?",
                     (generate_password_hash(password), username))
    return jsonify({"ok": True})


@app.route("/api/admin/settings", methods=["GET"])
def api_admin_settings_get():
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    with _get_db() as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    settings = {r["key"]: r["value"] for r in rows}
    return jsonify({
        "announcement": settings.get("announcement", ""),
        "sysinfo": {
            "LLM_MODEL": os.environ.get("LLM_MODEL", "—"),
            "LLM_MODEL_FAST": os.environ.get("LLM_MODEL_FAST", "—"),
            "TOP_K": str(TOP_K),
            "CHUNK_SIZE": str(CHUNK_SIZE),
            "CHUNK_OVERLAP": str(CHUNK_OVERLAP),
        }
    })

@app.route("/api/admin/settings", methods=["PATCH"])
def api_admin_settings_patch():
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    data = request.get_json() or {}
    key = (data.get("key") or "").strip()
    value = data.get("value", "")
    if key not in ("announcement",):
        return jsonify({"error": "不允許修改此設定"}), 400
    with _get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES (?,?,?)",
            (key, value, time.time())
        )
    return jsonify({"ok": True})

@app.route("/api/admin/costs")
def api_admin_costs():
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    import datetime
    now = time.time()
    utc_now = datetime.datetime.utcfromtimestamp(now)
    today_start = datetime.datetime(utc_now.year, utc_now.month, utc_now.day).timestamp()
    month_start = datetime.datetime(utc_now.year, utc_now.month, 1).timestamp()
    with _get_db() as conn:
        by_svc = conn.execute("""
            SELECT service,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   ROUND(SUM(cost_usd),6) AS cost_usd,
                   COUNT(*) AS calls
            FROM api_costs
            GROUP BY service
            ORDER BY cost_usd DESC
        """).fetchall()
        by_type = conn.execute("""
            SELECT service, call_type,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   ROUND(SUM(cost_usd),6) AS cost_usd,
                   COUNT(*) AS calls
            FROM api_costs
            GROUP BY service, call_type
            ORDER BY service, cost_usd DESC
        """).fetchall()
        daily = conn.execute("""
            SELECT DATE(ts,'unixepoch') AS day,
                   ROUND(SUM(cost_usd),6) AS cost_usd,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   COUNT(*) AS calls
            FROM api_costs
            WHERE ts >= ?
            GROUP BY day
            ORDER BY day DESC
            LIMIT 14
        """, (now - 14 * 86400,)).fetchall()
        today_row  = conn.execute("SELECT COALESCE(ROUND(SUM(cost_usd),6),0) AS v FROM api_costs WHERE ts>=?", (today_start,)).fetchone()
        month_row  = conn.execute("SELECT COALESCE(ROUND(SUM(cost_usd),6),0) AS v FROM api_costs WHERE ts>=?", (month_start,)).fetchone()
        total_row  = conn.execute("SELECT COALESCE(ROUND(SUM(cost_usd),6),0) AS v FROM api_costs").fetchone()
    return jsonify({
        "by_service": [dict(r) for r in by_svc],
        "by_type":    [dict(r) for r in by_type],
        "daily":      [dict(r) for r in daily],
        "today_usd":  today_row["v"],
        "month_usd":  month_row["v"],
        "total_usd":  total_row["v"],
    })

@app.route("/ask", methods=["POST"])
def ask():
    if SITE_PASSWORD and not session.get("authenticated"):
        return jsonify({"error": "請先登入。"}), 401

    if vectorstores.get("114") is None:
        return jsonify({"error": "索引尚未建立，請先將 PDF 放入 pdfs/ 資料夾後重啟伺服器。"}), 503

    data = request.get_json(silent=True) or {}
    question = _sanitize_prompt_input((data.get("question") or "").strip())
    chat_id    = (data.get("chat_id") or "").strip()
    conv_id    = (data.get("conv_id") or "").strip()
    use_context = bool(data.get("use_context", False))
    user_id    = session.get("username") or "user"
    user_type = (data.get("user_type") or "applicant").strip()
    if user_type not in ("applicant", "reviewer"):
        user_type = "applicant"
    original_question = _sanitize_prompt_input((data.get("original_question") or "").strip())
    skip_eval = bool(original_question)
    _eval_criterion = _sanitize_prompt_input((data.get("question") or "").strip()) if original_question else ""
    if original_question:
        question = f"{original_question}（請依以下標準評估：{_eval_criterion}）"
    year = (data.get("year") or "114").strip()
    if year not in ("113", "114"):
        year = "114"
    _ensure_year_loaded(year)
    vs = vectorstores.get(year) or vectorstores.get("114")

    if not question:
        return jsonify({"error": "請輸入問題。"}), 400
    if len(question) > 500:
        return jsonify({"error": "問題不得超過 500 字。"}), 400

    def generate():
        nonlocal question
        try:
            t0 = time.perf_counter()

            # ── 送出 highlight 詞彙供前端標記 ──
            _HL_GENERIC = {"USR", "計畫", "學校", "大學"}
            _hl_topic, _hl_topic_kws = _detect_usr_topic(question)
            _hl_topic_terms = [kw for kw in (_hl_topic_kws or []) if len(kw) >= 3 and kw not in _HL_GENERIC][:20]
            _hl_query_terms = [t for t in _extract_query_terms(question) if t not in _HL_GENERIC and t not in _hl_topic_terms]
            _hl_terms = list(dict.fromkeys(_hl_topic_terms + _hl_query_terms))[:25]
            if _hl_terms:
                yield f"data: {json.dumps({'type': 'highlight_terms', 'terms': _hl_terms}, ensure_ascii=False)}\n\n"

            # ── 對話記憶（提前載入，shortcut 路徑也能存取）──
            # 用 conv_id 作為穩定 key（跨重啟、跨 instance 都一致）
            _hist_key = conv_id or chat_id
            if not use_context or not _hist_key:
                history = []
            else:
                history = _chat_history.get(_hist_key, [])
                if not history and conv_id:
                    history = _load_history_from_db(conv_id)
                    if history:
                        with _chat_history_lock:
                            _chat_history[_hist_key] = history

            def _save_shortcut_history(ans: str, plans: list | None = None) -> None:
                """shortcut 路徑用：將回答存入 _chat_history。"""
                if not _hist_key:
                    return
                _saved = plans if plans is not None else _extract_listed_plans(ans)
                with _chat_history_lock:
                    _h = _chat_history.setdefault(_hist_key, [])
                    _h.append({"q": question, "a": ans[:5000], "plans": _saved})
                    if len(_h) > _MAX_HISTORY:
                        _h.pop(0)

            # ── 評量型（最優先，不需搜尋資源）──
            if not skip_eval and _is_evaluation_question(question):
                _clarify_msg = _generate_clarify_msg(question)
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                _eval_label = "【評量型】— 需補充評估標準" + chr(10) + _clarify_msg
                yield f"data: {json.dumps({'type': 'chunk', 'text': _eval_label}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                if conv_id:
                    try:
                        _now = time.time()
                        with _get_db() as _conn:
                            _conn.execute(
                                "INSERT OR IGNORE INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
                                (conv_id, user_id, question[:30] if question else "新對話", _now, _now)
                            )
                            _conn.execute(
                                "INSERT OR IGNORE INTO conv_messages (id, conversation_id, role, content, timestamp) VALUES (?,?,?,?,?)",
                                (str(_uuid.uuid4()), conv_id, "user", question, _now - 0.001)
                            )
                            _conn.execute(
                                "INSERT OR IGNORE INTO conv_messages (id, conversation_id, role, content, timestamp) VALUES (?,?,?,?,?)",
                                (str(_uuid.uuid4()), conv_id, "assistant", _clarify_msg, _now)
                            )
                            _conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (_now, conv_id))
                    except Exception as _e:
                        print(f"[CONV] 儲存對話失敗: {_e}")
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'clarify', 'original_question': question}, ensure_ascii=False)}\n\n"
                return

            # ── 搜尋問題準備（移至 KW-PRE 之前，供 LLM 拆詞使用）──
            t_prepare_start = time.perf_counter()
            if _eval_criterion:
                search_question = _eval_criterion
            elif history:
                search_question = _prepare_search_query(question, history)
            else:
                search_question = question

            # ── 統一解析階段：學校/計畫偵測 + LLM 拆詞（一次完成）──
            _school = _extract_school(search_question)
            _detected_plan_key: str | None = None
            _plan_school, _detected_plan_key = _extract_plan(search_question, school_hint=_school)
            if _plan_school:
                _school = _plan_school  # 計畫比學校更精確，優先用計畫的學校
            # 移除學校/計畫名，讓 LLM 只解析「想問什麼」
            _llm_parse_q = search_question
            if _detected_plan_key and _detected_plan_key.split('：', 1)[-1] in _llm_parse_q:
                _llm_parse_q = _llm_parse_q.replace(_detected_plan_key.split('：', 1)[-1], '').strip()
            elif _school and _school in _llm_parse_q:
                _llm_parse_q = _llm_parse_q.replace(_school, '').strip()
            if _school:
                print(f"[PARSE] {'計畫' if _detected_plan_key else '學校'}偵測：{_detected_plan_key or _school}，LLM解析：{_llm_parse_q[:40]}")

            _llm_kws, _llm_extended_kws, _llm_intent, _llm_district, _llm_ask_location, _agency_pairs = _llm_parse_query(_llm_parse_q if _llm_parse_q else search_question)
            # 機關名稱同義詞展開（LLM 動態辨識，不限硬編碼清單）
            for _a_in_q, _a_other in _agency_pairs:
                if _a_in_q in question and _a_other not in question:
                    question = question.replace(_a_in_q, f"{_a_in_q}（又稱{_a_other}）")
            # 給使用者看的分類標籤，直接採用 LLM 判斷結果
            _llm_is_listing = (_llm_intent == "list") and not _detected_plan_key
            _intent_label = "【列舉型】" if _llm_is_listing else "【概念型】"
            t_prepare_end = time.perf_counter()

            # ── ①-b qa_custom 短路攔截（在 label 比對之前）──
            structured_ctx = try_structured_answer(question, year=year)
            if structured_ctx:
                _save_shortcut_history(structured_ctx)
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _intent_label + chr(10)}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': structured_ctx}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'qa_custom'}, ensure_ascii=False)}\n\n"
                return

            # ── KW-PRE：label 比對（早期執行，結果作為後續所有路徑的搜尋範圍）──
            _query_is_or = bool(re.search(r'或|跟|和|及|與', question))
            _usr_topic, _usr_topic_kws = _detect_usr_topic(question)
            _kw_plan_list: list[str] = []
            _kw_pre_schools: set[str] = set()
            _kw_pre_live_results: list[str] = []
            _kw_pre_extra: list[str] = []
            _matched_county_lks: list[str] = []
            _kw_list_hit: str | None = None
            _all_topic_kws_set: set[str] = {kw for kws in USR_TOPIC_KEYWORDS.values() for kw in kws}
            _q_terms_pre = list(_llm_kws)
            _llm_kws_set = set(_llm_kws)
            _kw_stop_pre = {'計畫', '學校', '大學', '哪些', '相關', '有關', '年度', 'USR', '相關計畫', '有關計畫', '相關的計畫', 'USR計畫', 'USR相關', 'USR計畫有哪些',
                            '提問', '請問', '查詢', '搜尋', '列出', '查找', '找出', '查看', '告訴', '幫我', '請幫', '幫忙',
                            '應用', '推動', '執行', '進行', '實施', '辦理', '提供', '建立',
                            '發展', '促進', '改善', '提升', '強化', '增加', '協助', '支持',
                            '透過', '結合', '整合', '運用', '方式', '計畫書', '成果',
                            '屬於', '屬', '歸屬', '分類', '類別', '屬什麼', '計畫屬',
                            '議題', '領域', '方向', '面向', '主題', '類型', '類別',
                            '場域', '實踐場域', '計畫場域', '執行場域', '合作場域', '國內場域', '海外場域',
                            '總數量', '數量', '件數', '幾件', '幾個', '多少', '共幾', '共有幾', '總計', '合計',
                            '成效評估', '評估', '完成', '已完成', '通過', '數量就好', '只要提供'}
            _plan_set_pre: set[str] = set()
            _matched_kws: list[str] = []
            _matched_kw_plans: dict[str, list[str]] = {}   # 每個命中 LABEL 各自的計畫清單
            _label_direct = _label_only_index.get(year) or _label_only_index.get("114", {})
            _label_hit = False

            # 0. 直接比對 label_index key（topic/SDG/縣市/類型）
            _SDG_LABEL_RE = re.compile(r'^SDG\d+$', re.IGNORECASE)
            for _lk in sorted(_label_direct, key=len, reverse=True):
                if _lk in _kw_stop_pre:
                    continue
                # SDG label 用 negative lookahead，避免 SDG1 誤中 SDG10
                if _SDG_LABEL_RE.match(_lk):
                    _lk_in_q = bool(re.search(re.escape(_lk) + r'(?!\d)', question, re.IGNORECASE))
                else:
                    _lk_in_q = _lk in question
                if len(_lk) >= 2 and (_lk_in_q or _lk in _llm_kws_set) and _lk not in _matched_kws:
                    _entries = _label_direct[_lk]
                    if not _entries:
                        _matched_kws.append(_lk)
                        _label_hit = True
                        print(f"[KW-PRE] label 直接命中（空）：{_lk} → 0 件")
                        continue
                    _matched_kws.append(_lk)
                    _lk_plans = (_entries if isinstance(_entries[0], str)
                                 else [_kw_entry_plan(e) for e in _entries])
                    _matched_kw_plans[_lk] = _lk_plans
                    _plan_set_pre.update(_lk_plans)
                    print(f"[KW-PRE] label 直接命中：{_lk} → {len(_lk_plans)} 件")
                    _label_hit = True



            if _matched_kws:
                _kw_list_hit = _matched_kws[0]
                # 縣市/大區 label AND 過濾：地區 label 與議題 label 同時命中時取交集
                _LOCATION_LABEL_KEYS = set(_COUNTY_KEYWORDS.values()) | {
                    "北北基金馬", "桃竹苗宜花", "桃竹苗", "中彰投", "雲嘉南", "高屏澎東",
                    "北北基金馬區", "桃竹苗宜花區", "中彰投區", "雲嘉南區", "高屏澎東區",
                }
                _matched_county_lks = [k for k in _matched_kws if k in _LOCATION_LABEL_KEYS or "縣" in k or "市" in k]
                _matched_topic_lks  = [k for k in _matched_kws if k not in _LOCATION_LABEL_KEYS and "縣" not in k and "市" not in k]
                if _matched_county_lks and _matched_topic_lks:
                    _county_set_pre = set.union(*[set(_matched_kw_plans.get(k, [])) for k in _matched_county_lks])
                    _topic_set_pre  = set.union(*[set(_matched_kw_plans.get(k, [])) for k in _matched_topic_lks])
                    _and_pre = _county_set_pre & _topic_set_pre
                    if _and_pre:
                        _plan_set_pre = _and_pre
                        print(f"[KW-PRE] 場域縣市 {_matched_county_lks} AND 議題 → {len(_and_pre)} 件")
                    else:
                        print(f"[KW-PRE] 場域縣市 AND 結果為空，維持 OR → {len(_plan_set_pre)} 件")
                _kw_plan_list = sorted(_plan_set_pre)
                print(f"[KW-PRE] 命中 {_matched_kws[:3]} → {len(_kw_plan_list)} 件")
                # 空 label key → 當作未命中，不限制搜尋範圍
                if _label_hit and not _kw_plan_list:
                    _label_hit = False
                    print(f"[KW-PRE] label 清單為空，重設為未命中，繼續全範圍搜尋")
                # 學校名稱覆蓋：偵測到學校時直接用學校的 label key，避免學名中的地名（如「澎湖」）被當縣市 label
                if _school and _school in _label_direct:
                    _school_label_plans = [
                        p if isinstance(p, str) else _kw_entry_plan(p)
                        for p in _label_direct[_school]
                    ]
                    if _school_label_plans:
                        _kw_plan_list = sorted(_school_label_plans)
                        _label_hit = True
                        _matched_kws = [_school]
                        print(f"[KW-PRE] 學校名稱覆蓋 label：{_school} → {len(_kw_plan_list)} 件")
                # district 精化：用 LLM 解析出的地區名稱縮小 _kw_plan_list
                # 若無縣市 label 命中（_kw_plan_list 空），先從靜態表補縣市再過濾
                if _llm_district and not _school:
                    if not _kw_plan_list and _llm_district in _TAIWAN_DISTRICT_MAP:
                        _auto_county = _TAIWAN_DISTRICT_MAP[_llm_district]
                        _auto_entries = _label_direct.get(_auto_county, [])
                        if _auto_entries:
                            _auto_plans = [p if isinstance(p, str) else _kw_entry_plan(p) for p in _auto_entries]
                            _kw_plan_list = sorted(_auto_plans)
                            _label_hit = True
                            _matched_kws = [_auto_county]
                            _matched_county_lks = [_auto_county]
                            print(f"[DISTRICT] {_llm_district} 自動補縣市 {_auto_county} → {len(_kw_plan_list)} 件")
                    if _kw_plan_list:
                        _dk_plans = _location_district_plans.get(_llm_district, set())
                        if _dk_plans:
                            _dist_intersect = sorted(set(_kw_plan_list) & _dk_plans)
                            if _dist_intersect:
                                _kw_plan_list = _dist_intersect
                                print(f"[DISTRICT] {_llm_district} 精化 → {len(_kw_plan_list)} 件")
                            else:
                                print(f"[DISTRICT] {_llm_district} 交集為空，維持縣市清單 {len(_kw_plan_list)} 件")
                        else:
                            print(f"[DISTRICT] {_llm_district} 無計畫場域資料，維持縣市清單")
                # 額外詞：先查 kw_chunks，有就直接用；沒有才 live scan
                _extra_pre = [k for k in _q_terms_pre
                              if k not in _matched_kws and k not in _kw_stop_pre
                              and len(k) >= 2
                              and not any(k in mk or mk in k for mk in _matched_kws)
                              and k != _llm_district]
                if _extra_pre:
                    print(f"[KW-PRE] 額外詞：{_extra_pre}")
                    _kw_chunks_cur = _keyword_index.get(year, {})
                    _stem_re_extra = re.compile(r'\s*\(\d{3}USR-[^)]*\)?|_formatted(?:\(\d+\))?|\(\d+\)$')
                    _label_filter_set = set(_kw_plan_list) if _kw_plan_list else None
                    _extra_in_kw = [k for k in _extra_pre if _kw_chunks_cur.get(k)]
                    _extra_no_kw = [k for k in _extra_pre if k not in _extra_in_kw]
                    _kw_pre_extra = _extra_pre
                    # kw_chunks 有收錄 → 直接取 chunk，用 label 計畫集過濾
                    if _extra_in_kw:
                        for _ek in _extra_in_kw:
                            for _ee in _kw_chunks_cur.get(_ek, []):
                                if not isinstance(_ee, dict) or "text" not in _ee:
                                    continue
                                _eplan = _stem_re_extra.sub('', _ee.get("plan", "")).strip('_ ')
                                if _label_filter_set and _eplan not in _label_filter_set:
                                    continue
                                _eschool = _eplan.split('：', 1)[0]
                                _kw_pre_live_results.append(f"【{_eplan}_片段】\n{_ee['text'][:200]}")
                                _kw_pre_schools.add(_eschool)
                        if _kw_pre_schools:
                            print(f"[KW-PRE] 額外詞 kw_chunks 命中 {len(_kw_pre_schools)} 間")
                    # kw_chunks 沒有 → live scan
                    if _extra_no_kw:
                        _fres = _seq_query_live(_extra_no_kw, '', vs, condense=True, school=_school or None)
                        _kw_pre_live_results.extend(_fres)
                        if _fres:
                            _live_schools = {_m.group(1) for _r in _fres
                                             if (_m := re.match(r'【(.+?)_', _r))}
                            _kw_pre_schools.update(_live_schools)
                            print(f"[KW-PRE] 額外詞 live scan 命中 {len(_live_schools)} 間")
                # 只有非六大議題的 label（SDG/縣市/類型）才設搜尋範圍
                if not _kw_pre_schools:
                    _non_primary_kws = [k for k in _matched_kws if k not in _PRIMARY_TOPICS]
                    if _non_primary_kws:
                        _kw_pre_schools = {e.split('：', 1)[0] for e in _kw_plan_list}
                        print(f"[KW-PRE] 搜尋範圍學校 {len(_kw_pre_schools)} 間（SDG/縣市/類型 filter）")


            # district-only：完全沒有 label 命中但 LLM 偵測到地區（如「中壢有哪些計畫」）
            if not _matched_kws and _llm_district and not _school and _llm_district in _TAIWAN_DISTRICT_MAP:
                _auto_county = _TAIWAN_DISTRICT_MAP[_llm_district]
                _auto_entries = _label_direct.get(_auto_county, [])
                if _auto_entries:
                    _auto_plans = [p if isinstance(p, str) else _kw_entry_plan(p) for p in _auto_entries]
                    _kw_plan_list = sorted(_auto_plans)
                    _label_hit = True
                    _matched_kws = [_auto_county]
                    _matched_county_lks = [_auto_county]
                    print(f"[DISTRICT] {_llm_district} 無 label → 自動補縣市 {_auto_county} → {len(_kw_plan_list)} 件")
                    _dk_plans = _location_district_plans.get(_llm_district, set())
                    if _dk_plans:
                        _dist_intersect = sorted(set(_kw_plan_list) & _dk_plans)
                        if _dist_intersect:
                            _kw_plan_list = _dist_intersect
                            print(f"[DISTRICT] {_llm_district} 精化 → {len(_kw_plan_list)} 件")
                    # 補算 extra keywords：防止 label shortcut 忽略主題詞（如「中壢有哪些高齡照護計畫」）
                    _extra_pre_d = [k for k in _q_terms_pre
                                    if k not in _matched_kws and k not in _kw_stop_pre
                                    and len(k) >= 2
                                    and not any(k in mk or mk in k for mk in _matched_kws)
                                    and k != _llm_district]
                    if _extra_pre_d:
                        _kw_pre_extra = _extra_pre_d
                        _kw_pre_schools = {e.split('：', 1)[0] for e in _kw_plan_list}
                        print(f"[KW-PRE] district-only 額外詞：{_extra_pre_d}；範圍 {len(_kw_pre_schools)} 間")

            # ── ①-b3 區域×類型交叉統計短路（優先於 label_direct）──
            _crosstab_ans = _crosstab_answer(year, question)
            if _crosstab_ans:
                print(f"[CROSSTAB] 區域×類型交叉統計，直接回傳")
                _save_shortcut_history(_crosstab_ans, [])
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _crosstab_ans}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'crosstab'}, ensure_ascii=False)}\n\n"
                return

            # ── ①-b4 學校類型詞過濾：若 extra 詞全為學校類型（科技大學/醫學院等），
            #         改成對 _kw_plan_list 做學校名稱篩選，避免觸發大範圍 live scan ──
            _SCHOOL_TYPE_SUFFIXES = ('科技大學', '醫學院', '醫學大學', '師範大學',
                                     '護理健康', '科大', '醫大', '藝術大學', '教育大學')
            if _kw_pre_extra and _kw_plan_list and all(
                    any(suf in ek for suf in _SCHOOL_TYPE_SUFFIXES) for ek in _kw_pre_extra):
                _type_filtered = [p for p in _kw_plan_list
                                  if any(ek in p.split('：', 1)[0] for ek in _kw_pre_extra)]
                if _type_filtered:
                    print(f"[SCHOOL-TYPE] 學校類型過濾 {_kw_pre_extra} → {len(_kw_plan_list)} → {len(_type_filtered)} 件")
                    _kw_plan_list = _type_filtered
                    _kw_pre_extra = []

            # ── ①-b5 國家場域過濾：matched labels 含國家名時，改用 location_index
            #         overseas_fields 驗證，避免僅「文中提到」該國就被標入 ──
            _COUNTRY_LABELS = {
                '尼泊爾','帛琉','澳洲','美國','日本','韓國','印尼','新加坡','泰國',
                '緬甸','菲律賓','越南','馬來西亞','匈牙利','德國','捷克','法國',
                '瑞士','英國','加拿大','坦尚尼亞','南亞','大洋洲','東北亞',
                '東南亞','歐洲','美洲','非洲','國外'
            }
            _matched_countries = [k for k in _matched_kws if k in _COUNTRY_LABELS]
            if _matched_countries and _kw_plan_list:
                _loc_yr_ov = (_location_index.get(year) or _location_index.get("114", {})).get("plans", {})
                def _has_ov_field(pk, countries):
                    for f in _loc_yr_ov.get(pk, {}).get("overseas_fields", []):
                        c = f.get("country", "")
                        r = f.get("region", "")
                        if any(cn in c or cn in r for cn in countries):
                            return True
                    return False
                _country_filtered = [p for p in _kw_plan_list if _has_ov_field(p, _matched_countries)]
                if _country_filtered:
                    print(f"[COUNTRY-FILTER] 海外場域過濾 {_matched_countries} → {len(_kw_plan_list)} → {len(_country_filtered)} 件")
                    _kw_plan_list = _country_filtered

            # ── ① Label 短路：label 命中 + 列舉問題 → 輸出名單 + 結構化資料 ──
            # 含「完成/已完成」限定詞時不短路，讓 _completion_filter 讀內容判斷
            _completion_qual = bool(re.search(r'完成|已完成', question))
            # 學校 label key 存在時仍允許短路（_kw_plan_list 已被覆蓋為正確學校計畫）；無 key 時走 FAISS
            if _label_hit and _llm_is_listing and _kw_plan_list and not _kw_pre_extra and not _completion_qual and not _detected_plan_key and (not _school or _school in _label_direct):
                _lbl_header = f"【列舉型】\n找到 {len(_kw_plan_list)} 件相關計畫（{'/'.join(_matched_kws[:2])}）：\n\n"
                _lbl_loc_yr = _location_index.get(year) or _location_index.get("114", {})
                _lbl_loc_plans = _lbl_loc_yr.get("plans", {})
                _lbl_matched_set = set(_matched_kws)
                _lbl_parts = [_lbl_header]
                for _i, _p in enumerate(_kw_plan_list):
                    _pdata = _lbl_loc_plans.get(_p, {})
                    _pname = _clean_plan_code(_p.split('：', 1)[1] if '：' in _p else _p)
                    _pschool = _p.split('：', 1)[0]
                    _pline = f"{_i+1}. {_pschool}：{_pname}"
                    _ov_fields = _pdata.get("overseas_fields", [])
                    _dom_fields = _pdata.get("fields", [])
                    _ov_lines = []
                    if _ov_fields:
                        for _f in _ov_fields:
                            _fc = _f.get("country", "")
                            _fr = _f.get("region", "")
                            _fl = _f.get("location", "")
                            _ft = _f.get("site_type", "")
                            if _lbl_matched_set & {_fc, _fr, "國外"}:
                                _ov_line = f"   {_fc}｜{_fl}" + (f"（{_ft}）" if _ft else "")
                                if _ov_line not in _ov_lines:
                                    _ov_lines.append(_ov_line)
                    _dom_raw: list[str] = []
                    _REGION_LABELS = {
                        "北北基金馬", "桃竹苗宜花", "桃竹苗", "中彰投", "雲嘉南", "高屏澎東",
                        "北北基金馬區", "桃竹苗宜花區", "中彰投區", "雲嘉南區", "高屏澎東區",
                    }
                    _SHORT_COUNTY_SET = set(_COUNTY_KEYWORDS.values()) - {"國外"}
                    _is_county_label = any("縣" in _mk or "市" in _mk for _mk in _lbl_matched_set)
                    _is_short_county_label = bool(_lbl_matched_set & _SHORT_COUNTY_SET) and not _is_county_label
                    _is_region_label = bool(_lbl_matched_set & _REGION_LABELS)
                    if _dom_fields and not _ov_lines and _is_county_label:
                        # 正式縣市 label（含縣/市）：過濾 county 欄位吻合的場域
                        for _f in _dom_fields:
                            _fl = _f.get("location", "")
                            _fc = _f.get("county", "")
                            if not _fl:
                                continue
                            if _fc and not any(_mk in _fc or _fc in _mk for _mk in _lbl_matched_set):
                                continue
                            if _fc and _fl not in _dom_raw:
                                _dom_raw.append(_fl)
                    elif _dom_fields and not _ov_lines and _is_short_county_label:
                        # 簡稱縣市 label（台北/台南等）：寬鬆比對 county 欄位
                        for _f in _dom_fields:
                            _fl = _f.get("location", "")
                            _fc = _f.get("county", "")
                            if not _fl:
                                continue
                            if _fc:
                                _fc_short = _FULL_TO_SHORT_COUNTY.get(_fc, _fc)
                                if not any(_fc_short == _mk or _fc == _mk for _mk in _lbl_matched_set):
                                    continue
                            if _fl not in _dom_raw:
                                _dom_raw.append(_fl)
                    elif _dom_fields and not _ov_lines and _is_region_label:
                        # 大區 label（北北基金馬等）：學校做的所有場域，不限縣市
                        for _f in _dom_fields:
                            _fl = _f.get("location", "")
                            if _fl and _fl not in _dom_raw:
                                _dom_raw.append(_fl)
                    _dom_lines = [f"   {_loc}" for _loc in _dom_raw]
                    _extra = "\n".join((_ov_lines or _dom_lines)[:3])
                    _lbl_parts.append(_pline + ("\n" + _extra if _extra else "") + "\n")
                _lbl_ans = "\n".join(_lbl_parts)
                _save_shortcut_history(_lbl_ans, _kw_plan_list)
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _lbl_ans}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'label_direct'}, ensure_ascii=False)}\n\n"
                return

            # ── ①-a Label 短路：label 命中 + 計數問題 → 直接回傳數量 ──
            _COUNT_Q_RE = re.compile(r'有多少|幾件|幾個|幾間|幾所|幾[所所]|總數量|共幾|計畫數量|件數|數量')
            if (_label_hit and _kw_plan_list and not _kw_pre_extra
                    and _COUNT_Q_RE.search(question) and not _detected_plan_key):
                _cnt_tag  = '/'.join(_matched_kws[:2])
                _cnt_ans  = f"共 **{len(_kw_plan_list)} 件**相關計畫（{_cnt_tag}）。"
                _save_shortcut_history(_cnt_ans, _kw_plan_list)
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _cnt_ans}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'label_count'}, ensure_ascii=False)}\n\n"
                return

            # ── ①-b2 場域數量排名短路：「哪個學校場域最多」→ 直接從 location_index 統計 ──
            if _LOCATION_RANK_RE.search(question):
                _rank_ans = _location_rank_answer(year, question)
                print(f"[LOC-RANK] 場域排名查詢，直接統計回傳")
                _save_shortcut_history(_rank_ans, [])
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _rank_ans}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'loc_rank'}, ensure_ascii=False)}\n\n"
                return

            # ── ①-b3 KPI 排名短路：「哪5件課程數/修課人數最多」→ 直接從結構化索引排名 ──
            _kpi_rank_ans = try_kpi_ranking_answer(question, year=year)
            if _kpi_rank_ans:
                print(f"[KPI-RANK] 課程/修課人數排名查詢，直接統計回傳")
                _save_shortcut_history(_kpi_rank_ans, [])
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _kpi_rank_ans}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'kpi_rank'}, ensure_ascii=False)}\n\n"
                return

            # ── ①-c 國內實踐場域：注入 context（不短路，讓所有搜尋路徑繼續跑）──
            _county_kws = [k for k in _matched_kws if "縣" in k or "市" in k]
            _out5_location: str | None = _try_location_answer(
                question, year, plan_keys=_kw_plan_list or None,
                ask_location=_llm_ask_location,
                keywords=_llm_kws or [],
                district=_llm_district or "",
                counties=_county_kws or None)
            if _out5_location:
                print(f"[LOCATION-CTX] 取得場域資料，注入 context")

            # ── ①-d 計畫總覽/內容短路：直接回傳 summary TXT ──
            summary_ctx = _try_summary_answer(question, year=year,
                                              kw_plan_list=_kw_plan_list or None,
                                              school=_school or None)
            _out5_summary: str | None = summary_ctx  # summary 作為 LLM context 的一部分
            if summary_ctx:
                print(f"[SUMMARY-CTX] 取得摘要，注入 context")

            # ── USR 議題關鍵字偵測（僅供 keyword_index 比對，不做 FAISS 擴充）──
            _list_check = _llm_is_listing
            # _usr_topic / _usr_topic_kws 已在早期 KW-PRE 設定；LLM 萃取詞補強
            if not _usr_topic and _llm_kws:
                _kw_to_topic = {kw: t for t, kws in USR_TOPIC_KEYWORDS.items()
                                for kw in kws if t in _PRIMARY_TOPICS}
                for _lkw in _llm_kws:
                    if _lkw in _kw_to_topic:
                        _usr_topic = _kw_to_topic[_lkw]
                        _usr_topic_kws = list(USR_TOPIC_KEYWORDS[_usr_topic])
                        print(f"[TOPIC] LLM詞直查議題：{_lkw} → {_usr_topic}")
                        break

            # ── LLM：議題語意分類 ──
            _explicit_followup = bool(_MULTI_REF_RE.search(question) and history)
            _is_followup: bool = _explicit_followup or (use_context and bool(history))

            # ② 本地預計算（不需 API call）
            # 歷史追問補學校（統一解析未偵測到時）
            if not _school and history:
                _school = _extract_school(history[-1]['q'])
                if _school:
                    print(f"[ASK] 從歷史補充學校：{_school}")
            _list      = not _eval_criterion and not _detected_plan_key and _list_check  # 需同時滿足 LLM 判為列舉型
            _personnel = bool(_PERSONNEL_RE.search(search_question))
            _kw        = _extract_keywords(search_question)
            _role      = _extract_role_term(question) if _personnel else None
            _topic     = None
            if _school:
                _ref = _detected_plan_key or _school
                _topic = question.replace(_ref.split('：', 1)[-1] if '：' in _ref else _ref, "").strip()
                _topic = re.sub(r'[的跟與和相關有關請問]+', ' ', _topic).strip() or None
            _fetch = TOP_K * 5 if _school else (TOP_K * 4 if _personnel else (TOP_K * 3 if _list else TOP_K))

            # ③ 多校清單追問偵測（明確追問詞 or LLM 判斷為追問）
            _listed_schools: list[str] = []
            if _is_followup and history:
                for _h in reversed(history):
                    _candidate = _h.get('plans') or _h.get('schools') or _extract_listed_plans(_h['a'])
                    if _candidate:
                        _listed_schools = _candidate
                        break
                _src = "明確追問詞" if _explicit_followup else "LLM判斷"
                print(f"[ASK] 追問偵測（{_src}），{len(_listed_schools)} 件：{_listed_schools[:3]}")



            # ③-c 多校追問（>5 間）→ 強制列舉型（壓縮+60k limit），但跳過 Seq Query
            # 問題裡有偵測到特定計畫/學校名稱時，代表是全新查詢，不走多校追問
            _multi_enumerate = bool(
                _listed_schools and len(_listed_schools) > 5
                and not _list
                and not _detected_plan_key
                and not _school
            )
            if _multi_enumerate:
                _list = True
                print(f"[ASK] 多校追問({len(_listed_schools)}間) → 強制列舉型（跳過SeqQuery）")


            # ④ Voyage AI 平行 embed
            docs = []
            t_voyage = t_faiss = time.perf_counter()
            if _listed_schools:
                # 多校模式：各計畫 query 同時送出（entry 可為「學校：計畫名」或「學校名」）
                _topic_q = re.sub(r'以上\S*間\S*計劃?|上述\S*計劃?|這些計劃?', '', question).strip()
                with ThreadPoolExecutor() as ex:
                    _sfuts = {s: ex.submit(
                        embeddings.embed_query,
                        f"{s.replace('：', ' ')} {_topic_q}"  # 把計畫名也放進 query 提升精準度
                    ) for s in _listed_schools}
                    _svecs = {s: f.result() for s, f in _sfuts.items()}
                t_voyage = time.perf_counter()
                docs_all = []
                for _s in _listed_schools:
                    _s_docs = vs.similarity_search_by_vector(_svecs[_s], k=TOP_K * 3)
                    _s_filtered = _school_filter_docs(_s_docs, _s, k=10)
                    docs_all = _merge_docs(docs_all, _s_filtered)
                    print(f"[ASK] 多校輪「{_s}」→ {len(_s_filtered)} 筆")
                docs = docs_all
                _school = None
                t_faiss = time.perf_counter()
            else:
                # 一般模式（含列舉型）：所有已知 query 同時 embed
                embed_tasks: dict[str, str] = {'main': search_question}
                if _kw:
                    embed_tasks['kw'] = _kw
                if _role:
                    embed_tasks['role'] = _role
                if _school:
                    embed_tasks['school'] = _school
                    if _topic:
                        embed_tasks['topic'] = _topic
                with ThreadPoolExecutor() as ex:
                    embed_futs = {k: ex.submit(embeddings.embed_query, v)
                                  for k, v in embed_tasks.items()}
                    vecs = {k: f.result() for k, f in embed_futs.items()}
                t_voyage = time.perf_counter()

                # ⑤ FAISS 多輪搜尋
                docs1 = vs.similarity_search_by_vector(vecs['main'], k=_fetch)

                if _kw:
                    docs2 = vs.similarity_search_by_vector(vecs['kw'], k=TOP_K)
                    docs_all = _merge_docs(docs1, docs2)
                    print(f"[ASK] 第二輪關鍵詞「{_kw}」→ 合併後 {len(docs_all)} 筆")
                else:
                    docs_all = docs1

                if _personnel and _role:
                    docs3 = vs.similarity_search_by_vector(vecs['role'], k=TOP_K * 2)
                    docs_all = _merge_docs(docs_all, docs3)
                    print(f"[ASK] 人員角色輪「{_role}」→ 合併後 {len(docs_all)} 筆")

                if _school:
                    if _topic:
                        docs_topic = vs.similarity_search_by_vector(vecs['topic'], k=TOP_K * 3)
                        docs_all = _merge_docs(docs_all, docs_topic)
                        print(f"[ASK] 學校主題輪「{_topic}」→ 合併後 {len(docs_all)} 筆")
                    docs_school = vs.similarity_search_by_vector(vecs['school'], k=9999 if _list else TOP_K * 10)
                    docs_all = _merge_docs(docs_all, docs_school)
                    print(f"[ASK] 學校名稱輪「{_school}」→ 合併後 {len(docs_all)} 筆")
                    _filter_entry = _detected_plan_key or _school
                    docs = _school_filter_docs(docs_all, _filter_entry, k=9999)
                    print(f"[ASK] {'計畫' if _detected_plan_key else '學校'}過濾「{_filter_entry}」→ {len(docs)} 筆")
                else:
                    if _list:
                        docs = docs_all[:_fetch]
                    else:
                        # 非列舉非單校：每間學校只保留最相關一個 chunk，避免一間壟斷 context
                        docs = _dedup_by_school(docs_all, k=_fetch)
                t_faiss = time.perf_counter()
                _faiss_srcs = [Path(d.metadata.get("source","")).stem for d in docs]
                print(f"[FAISS-DOCS] {len(docs)} 筆：{_faiss_srcs}")

            # label 命中：過濾 FAISS docs 到 label 計畫範圍（學校+計畫名精確比對）
            if _label_hit and _kw_plan_list and docs and not _detected_plan_key and not _school:
                _lbl_plan_set = set(_kw_plan_list)
                _lbl_school_set = {pk.split('：', 1)[0] for pk in _kw_plan_list}
                _lbl_code_re = re.compile(r'\s*\(\d{3}USR-[^)]*\)?|_formatted(?:\(\d+\))?|\(\d+\)$')
                def _doc_plan_key(d) -> str:
                    stem = Path(d.metadata.get('source', '')).stem
                    stem = _lbl_code_re.sub('', stem).strip('_ ')
                    parts = stem.split('_', 1)
                    return f"{parts[0]}：{parts[1]}" if len(parts) == 2 else stem
                _orig_doc_count = len(docs)
                _docs_exact = [d for d in docs if _doc_plan_key(d) in _lbl_plan_set]
                if _docs_exact:
                    docs = _docs_exact
                    print(f"[LABEL-FILTER] FAISS {_orig_doc_count} → {len(docs)} 筆（label 計畫精確過濾）")
                elif _kw_pre_extra:
                    # 複合查詢：精確比對為空時退回學校集（雲嘉南學校有原住民內容即保留）
                    docs = [d for d in docs if _doc_plan_key(d).split('：', 1)[0] in _lbl_school_set]
                    print(f"[LABEL-FILTER] FAISS {_orig_doc_count} → {len(docs)} 筆（退回學校集過濾）")
                else:
                    docs = []
                    print(f"[LABEL-FILTER] FAISS {_orig_doc_count} → 0 筆（label 計畫精確過濾）")

            # ── 議題關鍵字索引查詢（keyword_index）+ live scan ──────────────
            _q_priority_kws: list[str] = []
            _q_terms: list[str] = []
            _live_scan_kws: list[str] = []
            annotated: list[str] | None = None
            _plan_list_lines: list[str] = []
            _kw_pair_ext_snippets: dict[str, str] = {}

            _pure_label_mode = False  # 預設值，僅在 _list and not _multi_enumerate 路徑內可能設為 True
            if _list and not _multi_enumerate:
                _base_terms = _llm_kws or _extract_query_terms(question)
                _q_terms = list(dict.fromkeys(_base_terms + _llm_extended_kws))
                _q_priority_kws = [k for k in _q_terms if k in search_question]
                _kw_idx = _keyword_index.get(year) or _keyword_index.get("114", {})
                _stem_strip_re_direct = re.compile(r'\s*\(\d{3}USR-[^)]*\)?|_formatted(?:\(\d+\))?|\(\d+\)$')

                # 優先：查詢關鍵字直接在 kw_chunks 有命中 → 直接用那批 chunk，跳過 topic label
                _direct_kw_hit = False
                _direct_plan_chunks: dict[str, list[str]] = {}
                _direct_plan_kw_hits: dict[str, set[str]] = {}  # plan → 命中的 keyword 集合
                _ext_plan_set: set[str] = set()  # LLM 擴充詞帶出的計畫（不在 core 內）
                _kw_pair_ext_snippets: dict[str, str] = {}  # KW-PAIR ext 計畫 snippets（重初始化前保留用）
                # 有 label region（如雲嘉南）時，用 label 計畫集合當 scope；否則用 FAISS extra schools
                _direct_label_set = set(_kw_plan_list) if _kw_plan_list else None
                _direct_scope_schools = (
                    {p.split('：', 1)[0] for p in _kw_plan_list} if _kw_plan_list
                    else _kw_pre_schools
                )
                _all_kw_keys = set(_kw_idx.keys())
                _direct_plan_chunks_seen: dict[str, set[str]] = {}
                for _dkw in _q_priority_kws:
                    _related_keys = {k for k in _all_kw_keys
                                     if _dkw == k
                                     or (len(_dkw) >= 2 and _dkw in k)
                                     or (len(k) >= 2 and k in _dkw)}
                    _related_keys |= {k for k in _KW_EXTRA_LOOKUP.get(_dkw, [])
                                      if k in _all_kw_keys}
                    for _rk in _related_keys:
                        for _de in _kw_idx.get(_rk, []):
                            if not isinstance(_de, dict) or "text" not in _de:
                                continue
                            _dpk = _stem_strip_re_direct.sub('', _de.get("plan", "")).strip('_ ')
                            # label region 時：精確比對計畫集；否則：學校集過濾
                            if _direct_label_set is not None:
                                if _dpk not in _direct_label_set:
                                    continue
                            elif _direct_scope_schools and _dpk.split('：', 1)[0] not in _direct_scope_schools:
                                continue
                            _txt = _de["text"]
                            _seen = _direct_plan_chunks_seen.setdefault(_dpk, set())
                            if _txt not in _seen:
                                _seen.add(_txt)
                                _direct_plan_chunks.setdefault(_dpk, []).append(_txt)
                            _direct_plan_kw_hits.setdefault(_dpk, set()).add(_rk)
                if _direct_plan_chunks:
                    _direct_kw_hit = True
                    # AND 過濾：有 2+ 個「內容詞」時，計畫必須同時命中所有內容詞
                    # 縣市名（高雄/台東/屏東…）已由 _question_counties region filter 處理，不計入 AND
                    _COUNTY_KWS = {
                        '高雄', '台東', '屏東', '台北', '新北', '台中', '台南', '基隆',
                        '桃園', '新竹', '苗栗', '彰化', '南投', '雲林', '嘉義', '宜蘭',
                        '花蓮', '澎湖', '金門', '連江',
                    }
                    _GENERIC_DIRECT = {'計畫', 'USR', '學校', '大學', '年度', '114年', '113年',
                                       '計畫案', '參與', '台灣', '臺灣', '活動', '執行'}
                    # 只取「kw_chunks 有 dict 格式收錄」的詞（排除純 label 字串 key，避免 AND 永遠為空）
                    _direct_content_kws = [
                        k for k in _q_priority_kws
                        if k not in _COUNTY_KWS and k not in _GENERIC_DIRECT
                        and len(k) >= 2
                        and any(isinstance(_e, dict) and "text" in _e for _e in _kw_idx.get(k, []))
                    ]
                    if len(_direct_content_kws) >= 2:
                        _and_pass = {
                            p for p, hits in _direct_plan_kw_hits.items()
                            if all(k in hits for k in _direct_content_kws)
                        }
                        if _and_pass:
                            _direct_plan_chunks = {p: v for p, v in _direct_plan_chunks.items() if p in _and_pass}
                            print(f"[KW-DIRECT-AND] 內容詞 AND 過濾 {_direct_content_kws[:3]}：{len(_direct_plan_kw_hits)} → {len(_and_pass)} 件")
                        else:
                            print(f"[KW-DIRECT-AND] AND 結果為空，退回 OR {_direct_content_kws[:3]}")
                    # 沒有 chunk 的查詢詞 → live scan 取交集
                    _no_chunk_kws = [
                        k for k in _q_priority_kws
                        if k not in _COUNTY_KWS and k not in _GENERIC_DIRECT
                        and len(k) >= 2
                        and not any(isinstance(_e, dict) and "text" in _e for _e in _kw_idx.get(k, []))
                    ]
                    if _no_chunk_kws and _direct_plan_chunks:
                        _live_nc = _seq_query_live(_no_chunk_kws, '', vs, condense=True, school=_school or None)
                        if _live_nc:
                            _live_nc_plans = {
                                _m.group(1) for _r in _live_nc
                                if (_m := re.match(r'【(.+?)】', _r))
                            }
                            _intersected = {p: v for p, v in _direct_plan_chunks.items()
                                            if p in _live_nc_plans}
                            if _intersected:
                                _direct_plan_chunks = _intersected
                                print(f"[KW-NO-CHUNK-AND] live scan {_no_chunk_kws[:3]} → {len(_direct_plan_chunks)} 件")
                            else:
                                print(f"[KW-NO-CHUNK-AND] AND 結果為空，退回 OR")
                    _plan_list_lines = sorted(_direct_plan_chunks.keys())
                    _core_plan_set = set(_plan_list_lines)
                    _plan_to_snippet = {
                        p: f"【{p}】\n" + "\n\n".join(chunks[:3])
                        for p, chunks in _direct_plan_chunks.items()
                    }
                    print(f"[KW-DIRECT] 查詢詞 {_q_priority_kws[:3]} 直接命中 kw_chunks → {len(_plan_list_lines)} 件，跳過 topic label")
                    # 關鍵字配對：偵測到其中一個就直接用另一個的 chunks 當 extension（不跑 LLM extension）
                    _KW_PAIRS: dict[str, str] = {
                        "原鄉教育": "偏鄉教育",
                        "偏鄉教育": "原鄉教育",
                    }
                    _paired_kw = next((v for k, v in _KW_PAIRS.items() if k in question and v in _kw_idx), None)
                    if _paired_kw:
                        _ext_chunks_tmp: dict[str, list[str]] = {}
                        for _ee in _kw_idx.get(_paired_kw, []):
                            if not isinstance(_ee, dict) or "text" not in _ee:
                                continue
                            _epk = _stem_strip_re_direct.sub('', _ee.get("plan", "")).strip('_ ')
                            # 配對詞不排除重疊計畫：同一計畫在兩個 kw 下的內容不同
                            _ext_chunks_tmp.setdefault(_epk, []).append(_ee["text"])
                        if _ext_chunks_tmp:
                            _ext_plan_set = set(_ext_chunks_tmp.keys())
                            _kw_pair_ext_snippets: dict[str, str] = {}
                            for _ep, _ecs in _ext_chunks_tmp.items():
                                _snip_val = f"【{_ep}】\n" + "\n\n".join(_ecs[:3])
                                _plan_to_snippet[_ep] = _snip_val
                                _kw_pair_ext_snippets[_ep] = _snip_val
                            print(f"[KW-PAIR] {_paired_kw} 配對擴展 → {len(_ext_plan_set)} 件")
                    else:
                        # 擴展詞查找：LLM extended kws → 不在 core 的額外計畫
                        _ext_only_kws = [k for k in _llm_extended_kws if k in _kw_idx and k not in set(_q_priority_kws)]
                        _ext_chunks_tmp: dict[str, list[str]] = {}
                        for _ek in _ext_only_kws:
                            for _ee in _kw_idx.get(_ek, []):
                                if not isinstance(_ee, dict) or "text" not in _ee:
                                    continue
                                _epk = _stem_strip_re_direct.sub('', _ee.get("plan", "")).strip('_ ')
                                if _epk in _core_plan_set:
                                    continue
                                if _direct_label_set is not None:
                                    if _epk not in _direct_label_set:
                                        continue
                                elif _direct_scope_schools and _epk.split('：', 1)[0] not in _direct_scope_schools:
                                    continue
                                _ext_chunks_tmp.setdefault(_epk, []).append(_ee["text"])
                        if _ext_chunks_tmp:
                            _ext_plan_set = set(_ext_chunks_tmp.keys())
                            for _ep, _ecs in _ext_chunks_tmp.items():
                                _plan_to_snippet[_ep] = f"【{_ep}】\n" + "\n\n".join(_ecs[:3])
                            print(f"[KW-EXT] 擴充詞 {_ext_only_kws[:3]} → {len(_ext_plan_set)} 件擴展計畫")

                    # FAISS 語意補充：找語意相關但 kw_idx 沒收錄的計畫（門檻 0.75 過濾低相關）
                    _sem_ext_pairs = vs.similarity_search_with_relevance_scores(question, k=30)
                    _sem_ext_docs = [d for d, s in _sem_ext_pairs if s >= 0.75]
                    for _fd in _sem_ext_docs:
                        _fd_src = _PATH_SEP_RE.split(
                            (_fd.metadata.get("source") or "")
                        )[-1].rsplit('.', 1)[0]
                        _fd_key = _clean_plan_code(_fd_src)
                        _fd_parts = _fd_key.split('_', 1)
                        if len(_fd_parts) != 2:
                            continue
                        _fd_key = f"{_fd_parts[0]}：{_fd_parts[1]}"
                        if _fd_key in _core_plan_set:
                            continue
                        if _direct_label_set is not None and _fd_key not in _direct_label_set:
                            continue
                        if _direct_scope_schools and _fd_key.split('：', 1)[0] not in _direct_scope_schools:
                            continue
                        _ext_plan_set.add(_fd_key)
                        if _fd_key not in _plan_to_snippet:
                            _plan_to_snippet[_fd_key] = _fd.page_content[:600]
                        else:
                            _plan_to_snippet[_fd_key] = _plan_to_snippet[_fd_key] + "\n\n" + _fd.page_content[:400]
                    print(f"[KW-EXT-SEM] FAISS 語意補充 → ext_plan_set 共 {len(_ext_plan_set)} 件")

                if not _direct_kw_hit:
                    # KW-SEED：label 有計畫清單就直接作為初始名單（六大議題問題走這條）
                    if _kw_plan_list:
                        _plan_list_lines = list(_kw_plan_list)
                        if _detected_plan_key and _detected_plan_key in _plan_list_lines:
                            _plan_list_lines = [_detected_plan_key]
                        print(f"[KW-SEED] label 名單 → _plan_list_lines {len(_plan_list_lines)} 件")

                # 純 label 模式：label 直接命中且無額外詞（direct hit 時不適用）
                _pure_label_mode = (
                    bool(_kw_plan_list) and not _kw_pre_extra and _label_hit and not _direct_kw_hit
                )
                _all_topic_kws: set[str] = {kw for kws in USR_TOPIC_KEYWORDS.values() for kw in kws}

                # ── keyword_index 查詢：_usr_topic_kws + 問題中的已知議題詞 ──
                # direct hit 時已有精確清單，跳過 topic label 擴充
                _topic_plan_set: set[str] = set()
                _kw_idx_chunks: dict[str, list[str]] = {}  # plan → chunk texts（本次 query 臨時）
                _lookup_kws: list[str] = []
                if not _direct_kw_hit:
                    # 只查詢詞中直接在 keyword_index 有收錄的詞（移除 USR_TOPIC_KEYWORDS 議題擴充）
                    _lookup_kws = [k for k in _q_terms if k in _kw_idx]
                    for _lk in _lookup_kws:
                        if _lk in _kw_idx:
                            for _e in _kw_idx[_lk]:
                                _ep = _kw_entry_plan(_e)
                                if _kw_pre_schools and _ep.split('：', 1)[0] not in _kw_pre_schools:
                                    continue
                                _topic_plan_set.add(_ep)
                                if isinstance(_e, dict) and _e.get("text"):
                                    _kw_idx_chunks.setdefault(_ep, []).append(_e["text"])
                    if _topic_plan_set:
                        print(f"[KW-IDX] 議題詞 {len(_lookup_kws)} 個 → {len(_topic_plan_set)} 件計畫")
                    if not _plan_list_lines:
                        _plan_list_lines = sorted(_topic_plan_set)
                    elif not _pure_label_mode and not _label_hit:
                        _kw_schools = {e.split('：')[0] for e in _plan_list_lines}
                        _extra = [p for p in sorted(_topic_plan_set)
                                  if p.split('：')[0] not in _kw_schools
                                  and (not _kw_pre_schools or p.split('：')[0] in _kw_pre_schools)]
                        if _extra:
                            _plan_list_lines = _plan_list_lines + _extra
                            print(f"[KW-IDX] 補充 {len(_extra)} 件計畫，共 {len(_plan_list_lines)} 件")

                # ── live scan：固定跑，補充 KEYWORD_INDEX 以外的計畫 ──
                _live_scan_kws = list(_q_terms)
                annotated = []
                if _live_scan_kws:
                    _cached_kws = set(_kw_pre_extra)
                    _need_scan_kws = [k for k in _live_scan_kws if k not in _cached_kws]
                    _cached_results = _kw_pre_live_results if any(k in _cached_kws for k in _live_scan_kws) else []
                    if _cached_results:
                        print(f"[LIVE] 使用 KW-PRE 快取（{len(_cached_results)} 筆）：{[k for k in _live_scan_kws if k in _cached_kws]}")

                    _live_results: list[str] = []
                    # 分離 primary（使用者明確輸入）與 extended（LLM 擴充同義詞）
                    _need_primary_kws = [k for k in _need_scan_kws if k in set(_q_priority_kws)]
                    _need_ext_kws = [k for k in _need_scan_kws if k not in set(_q_priority_kws)]
                    if _need_primary_kws and len(_need_primary_kws) >= 2 and not _query_is_or:
                        # 多詞 AND：僅對 primary 關鍵字取學校交集，extended 詞以 OR 補充
                        _live_school_sets = []
                        _live_per_kw: dict[str, list[str]] = {}
                        for _lk in _need_primary_kws:
                            _res = _faiss_scan_kws([_lk], vs, condense=True, school=_school or None)
                            _live_per_kw[_lk] = _res
                            _schools = {re.match(r'【(.+?)(?:_|】)', r).group(1)
                                        for r in _res if re.match(r'【(.+?)(?:_|】)', r)}
                            _live_school_sets.append(_schools)
                            print(f"[LIVE] 「{_lk}」→ {len(_schools)} 間學校")
                        _and_schools = _live_school_sets[0].intersection(*_live_school_sets[1:])
                        print(f"[LIVE] AND 交集 {len(_and_schools)} 間學校")
                        if _and_schools:
                            _live_results = [r for kw_res in _live_per_kw.values()
                                             for r in kw_res if any(s in r for s in _and_schools)]
                        else:
                            _live_results = _faiss_scan_kws(_need_primary_kws, vs, condense=True, school=_school or None)
                            print(f"[LIVE] AND 交集為空，退回 OR")
                        if _need_ext_kws:
                            _ext_res = _faiss_scan_kws(_need_ext_kws, vs, condense=True, school=_school or None)
                            _seen_and = {r[:80] for r in _live_results}
                            _live_results += [r for r in _ext_res if r[:80] not in _seen_and]
                            print(f"[LIVE] 擴充詞 OR 補充 {len(_need_ext_kws)} 詞")
                    elif _need_scan_kws:
                        if _query_is_or and len(_need_scan_kws) >= 2:
                            print(f"[LIVE] OR 模式，{len(_need_scan_kws)} 詞取聯集")
                        _live_results = _faiss_scan_kws(_need_scan_kws, vs, condense=True, school=_school or None)

                    # 合併快取
                    _seen_cache = {r[:80] for r in _live_results}
                    _live_results += [r for r in _cached_results if r[:80] not in _seen_cache]
                    if _live_results:
                        annotated = _live_results
                        print(f"[LIVE] 共 {len(annotated)} 筆")

                # 追問過濾
                if _listed_schools and annotated:
                    annotated = [a for a in annotated if any(s.split('：')[0] in a for s in _listed_schools)]
                    print(f"[LIVE] 追問學校過濾後 {len(annotated)} 筆")


            # 列舉型用 Flash 處理大 context 很快，給更多空間；其他問題截短避免拖慢 Pro
            _CTX_CHAR_LIMIT = 60000
            if _list:
                # 列舉型：FAISS 結果也精簡，每筆只保留學校名稱 + 150 字摘要
                faiss_texts = [
                    f"【{_clean_plan_code(_PATH_SEP_RE.split(doc.metadata.get('source',''))[-1].rsplit('.', 1)[0])}】\n"
                    f"{_clean_plan_code(doc.page_content)[:150]}…"
                    for doc in docs
                ]
            else:
                # 概念型／摘要型：LABEL 命中（含六大議題）時，只保留那幾間學校的文件
                # 偵測到特定計畫或學校時不做過濾（FAISS 已精確過濾）
                _nonlist_school_filter = set() if (_detected_plan_key or _school) else (
                    _kw_pre_schools or (
                        {e.split('：', 1)[0] for e in _kw_plan_list} if _kw_plan_list else set()
                    )
                )
                if _nonlist_school_filter:
                    _orig_doc_count = len(docs)
                    docs = [doc for doc in docs
                            if any(s in doc.metadata.get('source', '') for s in _nonlist_school_filter)]
                    print(f"[NONLIST-FILTER] LABEL 學校過濾：{_orig_doc_count} → {len(docs)} 筆")
                faiss_texts = [_sanitize_chunk(_clean_plan_code(doc.page_content)) for doc in docs]
                # label + 額外詞命中時，把 FAISS live results 加進 context（優先放前面）
                # 若有 AND 篩選名單，live chunk 只保留名單內學校的文件
                if _kw_pre_live_results:
                    if _kw_plan_list:
                        _allowed_schools = {e.split('：', 1)[0] for e in _kw_plan_list}
                        _live_texts = [
                            _sanitize_chunk(_clean_plan_code(_lv)) for _lv in _kw_pre_live_results
                            if (m := re.match(r'【(.+?)_', _lv)) and m.group(1) in _allowed_schools
                        ]
                        print(f"[LIVE-NONLIST] label 過濾後 {len(_live_texts)}/{len(_kw_pre_live_results)} 筆 live 結果")
                    elif _school:
                        # 單校模式：kw_chunks live 結果也限縮到同一所學校
                        _live_texts = [
                            _sanitize_chunk(_clean_plan_code(_lv)) for _lv in _kw_pre_live_results
                            if _school in _lv
                        ]
                        print(f"[LIVE-NONLIST] 單校過濾後 {len(_live_texts)}/{len(_kw_pre_live_results)} 筆 live 結果")
                    else:
                        _live_texts = [_sanitize_chunk(_clean_plan_code(_lv)) for _lv in _kw_pre_live_results]
                        print(f"[LIVE-NONLIST] 補充 {len(_live_texts)} 筆 live 結果至 faiss_texts")
                    faiss_texts = _live_texts + faiss_texts
                # AND 篩選後的 label 計畫清單注入 context，讓 LLM 能準確回答「嗎？」類問題
                if _kw_plan_list and not _detected_plan_key and not _school:
                    _plan_list_note = (
                        f"【系統提示】以下 {len(_kw_plan_list)} 件計畫已由關鍵字引擎確認符合查詢條件，"
                        f"請依此清單回答：\n"
                        + "\n".join(f"- {p}" for p in _kw_plan_list)
                    )
                    faiss_texts = [_plan_list_note] + faiss_texts
                    print(f"[NONLIST-INJECT] 注入 {len(_kw_plan_list)} 件 label 計畫至 context")
            print(f"[LIST-GATE] _list={_list} annotated={type(annotated).__name__ if annotated is not None else 'None'}({len(annotated) if annotated else 0}) _usr_topic={_usr_topic} plan_list={len(_plan_list_lines)}")
            _MAX_PLAN_LIST = 150  # LLM 輸出上限（超過會被截斷）

            _plan_to_snippet: dict[str, str] = {}
            # KW-PAIR ext 計畫的 snippets 在上方已另存，merge 回來避免被重初始化覆蓋
            if _kw_pair_ext_snippets:
                _plan_to_snippet.update(_kw_pair_ext_snippets)
            _kw_plan_set: set[str] = set(_plan_list_lines)  # kw_chunks 核心計畫（FAISS 補充前）
            if _list:
                # faiss_texts + annotated 用於建計畫清單（tier1/tier2），內容則優先用 keyword_index chunks
                _combined_src = list(faiss_texts) + (annotated or [])
                _seen_plan_srcs: set[str] = set()
                _tier1: list[str] = []
                _tier2_scored: list[tuple[int, str]] = []
                _t2_score_kws = [k for k in (_q_priority_kws + _q_terms) if len(k) >= 2]
                for _entry in _combined_src:
                    _m = re.match(r'【(.+)】', _entry.split('\n', 1)[0])
                    if not _m:
                        continue
                    _src = _m.group(1)
                    if _src in _seen_plan_srcs:
                        continue
                    _parts = _src.split('_', 1)
                    if len(_parts) < 2:
                        continue
                    _seen_plan_srcs.add(_src)
                    _line = f"{_parts[0]}：{_parts[1]}"
                    if _q_priority_kws and any(pk in _entry for pk in _q_priority_kws):
                        _tier1.append(_line)
                    else:
                        _score = sum(1 for k in _t2_score_kws if k in _entry)
                        _tier2_scored.append((_score, _line))
                _tier2_scored.sort(key=lambda x: x[0], reverse=True)
                _T2_CAP = 50
                if _q_priority_kws:
                    _t2_nonzero = [(s, l) for s, l in _tier2_scored if s > 0]
                    _t2_zero    = [(s, l) for s, l in _tier2_scored if s == 0]
                    if _t2_nonzero:
                        _tier2 = [l for _, l in _t2_nonzero[:_T2_CAP]]
                    else:
                        _tier2 = [l for _, l in _t2_zero[:_T2_CAP]]
                else:
                    _tier2 = [l for _, l in _tier2_scored[:_T2_CAP]]
                if not _plan_list_lines:
                    _plan_list_lines = _tier1 + _tier2
                    print(f"[LIST-DEBUG] SEQ 提取 {len(_plan_list_lines)} 件（T1={len(_tier1)}，T2={len(_tier2)}，priority_kws={_q_priority_kws[:3]}）")
                else:
                    # label 名單存在且無額外詞 → 純 label 模式，不用 FAISS 補充
                    if _kw_plan_list and not _kw_pre_extra:
                        print(f"[LIST-DEBUG] 純 label 模式，{len(_plan_list_lines)} 件，跳過 SEQ 補充")
                    else:
                        # keyword_index 已提供基礎清單，SEQ 補充 keyword_index 沒有的學校
                        _kw_schools = {e.split('：')[0] for e in _plan_list_lines}
                        _seq_extra = [l for l in (_tier1 + _tier2)
                                      if l.split('：')[0] not in _kw_schools
                                      and (not _kw_pre_schools or l.split('：')[0] in _kw_pre_schools)]
                        if _seq_extra:
                            _plan_list_lines = _plan_list_lines + _seq_extra
                            print(f"[LIST-DEBUG] keyword_index {len(_kw_plan_list)} 件 + SEQ 補充 {len(_seq_extra)} 件 = {len(_plan_list_lines)} 件")
                        else:
                            print(f"[LIST-DEBUG] keyword_index {len(_plan_list_lines)} 件，SEQ 無新增學校")

                # 依問題關鍵字重排：chunk 中含查詢詞的計畫優先顯示
                if _plan_list_lines and (_q_priority_kws or _q_terms):
                    _sort_kws = list(dict.fromkeys(_q_priority_kws + _q_terms))
                    # 出現在 lookup key 中的詞（如「動物」在「動物保護」）更具分類相關性
                    _kw_in_lookup = {_sk for _sk in _sort_kws
                                     if any(_sk in _lk for _lk in _lookup_kws)}
                    # 直接被相關 lookup key 索引到的計畫給 base bonus（不看 chunk 文字）
                    _lookup_plan_bonus: dict[str, int] = {}
                    for _lk in _lookup_kws:
                        if any(_sk in _lk for _sk in _kw_in_lookup):
                            for _be in _kw_idx.get(_lk, []):
                                _bp = _kw_entry_plan(_be)
                                _lookup_plan_bonus[_bp] = _lookup_plan_bonus.get(_bp, 0) + 15
                    def _plan_kw_score(_p: str) -> int:
                        _txt = " ".join(_kw_idx_chunks.get(_p, []))
                        _name_hit = [_k for _k in _sort_kws if _k in _p]
                        _chunk_hit = [_k for _k in _sort_kws if _k in _txt]
                        _coverage = len(set(_name_hit) | set(_chunk_hit))
                        # lookup 相關詞權重高（名稱10/chunk 8），其餘詞低（名稱3/chunk 1）
                        _name_score = sum((10 if _k in _kw_in_lookup else 3) for _k in _name_hit)
                        _chunk_score = sum((8 if _k in _kw_in_lookup else 1) for _k in _chunk_hit)
                        # compound bonus: adjacent pairs (e.g. "流浪動物", "動物福祉")
                        for _i in range(len(_sort_kws) - 1):
                            _c = _sort_kws[_i] + _sort_kws[_i + 1]
                            if _c in _p: _name_score += 15
                            if _c in _txt: _chunk_score += 10
                        _base = (_name_score + _chunk_score) * max(_coverage, 1)
                        return _base + _lookup_plan_bonus.get(_p, 0)
                    _plan_list_lines.sort(key=_plan_kw_score, reverse=True)
                    print(f"[KW-SORT] 依查詢詞重排，優先詞={_sort_kws[:5]}，lookup相關詞={_kw_in_lookup}，bonus計畫={len(_lookup_plan_bonus)}")

                # 地區過濾：問題含縣市關鍵字時，以實踐場域（location_index）為準過濾
                # 純 label 模式時跳過（KW-PRE 已用縣市 label AND 交集，不需再過濾）
                _question_counties = set() if _pure_label_mode else _detect_question_counties(question)
                if _question_counties and not _pure_label_mode:
                    # 「國外」查詢：LIVE/SEQ 覆蓋不到所有國外場域計畫，先補齊
                    if "國外" in _question_counties:
                        _overseas_seed = list(_label_only_index.get(year, {}).get("國外", []))
                        if _overseas_seed:
                            _existing_set = set(_plan_list_lines)
                            _plan_list_lines = list(dict.fromkeys(
                                _plan_list_lines + [p for p in _overseas_seed if p not in _existing_set]
                            ))
                    # 找出實踐場域在目標縣市的計畫名稱集合
                    _loc_county_set: set[str] = set()
                    for _qc in _question_counties:
                        _loc_county_set.update(_location_county_plans.get(_qc, set()))
                    if _loc_county_set:
                        _region_filtered = [l for l in _plan_list_lines if l in _loc_county_set]
                        if _region_filtered:
                            _plan_list_lines = _region_filtered
                            print(f"[LIST-REGION] 實踐場域過濾={_question_counties}，剩餘 {len(_plan_list_lines)} 件")
                        else:
                            print(f"[LIST-REGION] 實踐場域過濾={_question_counties}，無匹配，不過濾")
                    else:
                        # location_index 無資料，改用 region label 計畫清單過濾
                        if _kw_plan_list:
                            _region_filtered = [l for l in _plan_list_lines if l in set(_kw_plan_list)]
                            if _region_filtered:
                                _plan_list_lines = _region_filtered
                                print(f"[LIST-REGION] location_index 無資料，改用 label 清單過濾，剩餘 {len(_plan_list_lines)} 件")
                            else:
                                print(f"[LIST-REGION] 縣市={_question_counties}，location_index 無資料，label 無匹配，不過濾")
                        else:
                            print(f"[LIST-REGION] 縣市={_question_counties}，location_index 無資料，不過濾")

                # 分離 kw_chunks 核心計畫 vs FAISS 補充計畫（地區過濾後再分）
                _kw_core_lines = [p for p in _plan_list_lines if p in _kw_plan_set]
                _faiss_supp_lines = [p for p in _plan_list_lines if p not in _kw_plan_set]

                # ── 列舉型：直接從 kw_chunks (_keyword_index) 取各計畫內文 ──
                if _plan_list_lines:
                    _plan_list_set = set(_plan_list_lines)
                    # label 模式時用所有議題關鍵字；否則用 query 詞 + 議題關鍵字
                    _chunk_kws = list(dict.fromkeys(_q_terms + _matched_kws))
                    _plan_all_chunks: dict[str, list[str]] = {}
                    _stem_strip_re = re.compile(r'\s*\(\d{3}USR-[^)]*\)?|_formatted(?:\(\d+\))?|\(\d+\)$')
                    for _ckw in _chunk_kws:
                        for _e in _keyword_index.get(year, {}).get(_ckw, []):
                            if not isinstance(_e, dict) or "text" not in _e:
                                continue
                            # 正規化 kw_chunks 的 plan key（去掉 _formatted 等後綴）
                            _pk = _stem_strip_re.sub('', _e.get("plan", "")).strip('_ ')
                            if _pk not in _plan_list_set:
                                continue
                            _txt = _e["text"]
                            _existing = _plan_all_chunks.setdefault(_pk, [])
                            if _txt not in _existing:
                                _existing.append(_txt)
                    for _s in _plan_list_lines:
                        if _s not in _plan_to_snippet and _s in _plan_all_chunks:
                            _plan_to_snippet[_s] = "\n\n".join(_plan_all_chunks[_s])
                    print(f"[CHUNK-KW] kw_chunks 直查完成，_plan_to_snippet {len(_plan_to_snippet)} 件")

                # 有額外詞時（如漁業），用 FAISS live 結果為無 chunk 的計畫補充內容
                # CHUNK-LIVE：優先用 KW-PRE 額外詞掃描結果；純 LIVE 路徑時改用 annotated
                _live_src = _kw_pre_live_results or annotated
                if _live_src and _plan_list_lines:
                    _school_to_live: dict[str, list[str]] = {}
                    for _lv in _live_src:
                        _lv_parts = _lv.split('\n', 1)
                        _lv_hdr = _lv_parts[0]
                        _lv_txt = _lv_parts[1] if len(_lv_parts) > 1 else _lv
                        _lv_m = re.match(r'【(.+?)_', _lv_hdr)
                        if _lv_m:
                            _school_to_live.setdefault(_lv_m.group(1), []).append(_lv_txt)
                    for _s in _plan_list_lines:
                        _s_school = _s.split('：', 1)[0]
                        if _s_school in _school_to_live:
                            _live_txt = '\n'.join(_school_to_live[_s_school][:3])
                            if _s in _plan_to_snippet:
                                _plan_to_snippet[_s] = _plan_to_snippet[_s] + "\n\n" + _live_txt
                            else:
                                _plan_to_snippet[_s] = _live_txt
                    print(f"[CHUNK-LIVE] live 合併後 _plan_to_snippet {len(_plan_to_snippet)} 件")

                # 國外場域計畫：用 location_index overseas_fields 補充 snippet
                _overseas_plan_set = set(_label_only_index.get(year, {}).get("國外", []))
                if _overseas_plan_set & set(_plan_list_lines):
                    _loc_yr_plans = _location_index.get(year, {}).get("plans", {})
                    _ov_added = 0
                    for _s in _plan_list_lines:
                        if _s in _overseas_plan_set:
                            _ov_fields = _loc_yr_plans.get(_s, {}).get("overseas_fields", [])
                            if _ov_fields:
                                _sch_n, _, _pln_n = _s.partition("：")
                                _countries = list(dict.fromkeys(f.get("country", "") for f in _ov_fields if f.get("country")))
                                _ov_locs = "；".join(
                                    f"{f.get('country','')} {f.get('location','')}".strip()
                                    for f in _ov_fields[:5] if f.get("location")
                                )
                                _ov_txt = (
                                    f"【{_s}】\n"
                                    f"{_sch_n.strip()}執行「{_pln_n.strip()}」計畫，"
                                    f"設有國外實踐場域，合作國家涵蓋{'、'.join(_countries)}。"
                                    + (f"場域包含：{_ov_locs}" if _ov_locs else "")
                                )
                                if _s in _plan_to_snippet:
                                    _plan_to_snippet[_s] = _plan_to_snippet[_s] + "\n\n" + _ov_txt
                                else:
                                    _plan_to_snippet[_s] = _ov_txt
                                _ov_added += 1
                    if _ov_added:
                        print(f"[CHUNK-OV] 國外 location fallback 補 {_ov_added} 件，共 {len(_plan_to_snippet)} 件")

                # Summary：所有計畫都查，結果合併進 snippet
                _sum_fb = _fanout_summary(_plan_list_lines, year)
                for _sp, _st in _sum_fb.items():
                    _sum_txt = _st[:800]
                    if _sp in _plan_to_snippet:
                        _plan_to_snippet[_sp] = _plan_to_snippet[_sp] + "\n\n" + _sum_txt
                    else:
                        _plan_to_snippet[_sp] = _sum_txt
                if _sum_fb:
                    print(f"[CHUNK-SUM] summary 合併 {len(_sum_fb)} 件，共 {len(_plan_to_snippet)} 件")

                # RAG：所有計畫都查，結果合併進 snippet
                if docs:
                    _rag_docs_raw = docs
                else:
                    _rag_docs_raw = vs.similarity_search(search_question, k=min(TOP_K * 5, 60))
                _rag_by_school: dict[str, list[str]] = {}
                for _rd in _rag_docs_raw:
                    _rd_src = _rd.metadata.get("plan_name") or _rd.metadata.get("source", "")
                    if "：" in _rd_src:
                        _rschool = _rd_src.split("：", 1)[0]
                    else:
                        _rsrc = _PATH_SEP_RE.split(_rd_src)[-1].rsplit('.', 1)[0]
                        _rschool = _clean_plan_code(_rsrc).split('_', 1)[0]
                    _rag_by_school.setdefault(_rschool, []).append(_rd.page_content[:400])
                _rag_filled = 0
                for _np in _plan_list_lines:
                    _np_school = _np.split('：', 1)[0]
                    if _np_school in _rag_by_school:
                        _rag_txt = "\n\n".join(_rag_by_school[_np_school][:3])
                        if _np in _plan_to_snippet:
                            _plan_to_snippet[_np] = _plan_to_snippet[_np] + "\n\n" + _rag_txt
                        else:
                            _plan_to_snippet[_np] = _rag_txt
                        _rag_filled += 1
                if _rag_filled:
                    print(f"[CHUNK-RAG] FAISS 合併 {_rag_filled} 件，共 {len(_plan_to_snippet)} 件")

                # Location fanout：固定跑，有找到才補充 location_index 到 snippet
                _loc_fanout_text = _fanout_location(question, _plan_list_lines, year)
                if _loc_fanout_text:
                        for _lseg in _loc_fanout_text.split("\n\n"):
                            _lm = re.match(r'【(.+?)・(.+?)】', _lseg)
                            if not _lm:
                                continue
                            _l_school = _lm.group(1)
                            for _pl in _plan_list_lines:
                                if _pl.startswith(_l_school + "："):
                                    _plan_to_snippet[_pl] = (_plan_to_snippet.get(_pl, "") + "\n" + _lseg).strip()
                        print(f"[CHUNK-LOC] location fanout 場域補充完成")

                # 偵測子問題：多個問號（複合問題）才觸發
                # 「只要提供數量」「數量就好」等為使用者指示，不算子問題
                _META_INST_RE = re.compile(r'^只要|^只需|^請直接|數量就好|數字就好|就好$')
                _q_segs = [p.strip() for p in re.split(r'[？?]', question) if p.strip()]
                _extra_sub_qs = [q for q in _q_segs[1:] if not _META_INST_RE.search(q)] if len(_q_segs) > 1 else []
                _is_out7 = bool(_extra_sub_qs and _SUMMARY_INTENT_RE.search(question))
                _SUB_CAP = 15 if _is_out7 else 25  # OUT7：列舉限 15 間
                # 多取緩衝以補足跳過件，收集後再截至 _SUB_CAP
                # 核心 = kw_chunks 找到；其他 = FAISS 補充 + LLM 擴充詞
                if _kw_core_lines and _faiss_supp_lines:
                    _main_lines = _kw_core_lines
                    _ext_supp = list(dict.fromkeys(_faiss_supp_lines + sorted(_ext_plan_set)))
                elif _faiss_supp_lines:
                    # 純 FAISS 結果：全部當核心顯示，LLM 擴充詞當其他
                    _main_lines = _faiss_supp_lines
                    _ext_supp = sorted(_ext_plan_set)
                else:
                    _main_lines = _kw_core_lines
                    _ext_supp = sorted(_ext_plan_set)
                _display_lines = _main_lines[:_SUB_CAP * 2] if _extra_sub_qs else _main_lines
                _ext_display_lines = _ext_supp[:_SUB_CAP * 2] if _extra_sub_qs else _ext_supp
                _list_display_note = f"（另有更多計畫，以下列出前{_SUB_CAP}件）" if _extra_sub_qs and len(_main_lines) > _SUB_CAP else ""
                print(f"[LIST-SUB] extra_sub_qs={_extra_sub_qs} kw={len(_kw_core_lines)} faiss={len(_faiss_supp_lines)} ext={len(_ext_supp)} display={len(_display_lines)} cap={_SUB_CAP if _extra_sub_qs else '∞'} total={len(_plan_list_lines)}")

                # ── 場域問題短路：ask_location=True + LOCATION-CTX → 直接輸出，跳過 LIST-PARA ──
                if _llm_ask_location and _out5_location:
                    print(f"[LOC-SHORTCUT] ask_location=True，直接輸出 LOCATION-CTX ({len(_out5_location)} 字元)")
                    _loc_src_list: list[dict] = [
                        {"source": _clean_plan_code(_pl).replace('：', '_', 1), "page": 1}
                        for _pl in _plan_list_lines[:100]
                    ]
                    yield f"data: {json.dumps({'type': 'sources', 'sources': _loc_src_list}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _out5_location}, ensure_ascii=False)}\n\n"
                    total_ms = round((time.perf_counter() - t0) * 1000)
                    yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'location_shortcut'}, ensure_ascii=False)}\n\n"
                    return

                # ── 列舉型並行路徑：每個計畫單獨送 LLM，擷取原文關鍵句 ──
                from langchain_core.messages import HumanMessage as _HMList

                # 「已完成X」類查詢：若內文無確認完成的證據，過濾掉
                _COMPLETION_RE = re.compile(r'已完成|已執行|已進行|完成.*評估|完成.*分析')
                _completion_filter = ""
                if _COMPLETION_RE.search(question):
                    _action_kws = [k for k in _q_priority_kws if len(k) >= 2][:5]
                    _action_hint = '、'.join(_action_kws) if _action_kws else "該評估/分析"
                    _completion_filter = (
                        f"- 查詢問的是「已完成」的行動（關鍵詞：{_action_hint}）；"
                        f"若內文僅提到計劃進行、預計導入、學習方法、或參加相關工作坊，並非實際完成，直接輸出「#RAW」\n"
                    )

                _specificity_filter = ""

                # 地區 × 議題交叉查詢：若議題不是核心主題（只是偶爾提及），過濾掉
                _topic_core_filter = ""
                if _kw_pre_extra and _label_hit:
                    _topic_hint = '、'.join(_kw_pre_extra[:5])
                    _topic_core_filter = (
                        f"- 查詢限定了特定議題（關鍵詞：{_topic_hint}）；"
                        f"若這些議題與此計畫**完全無關**（計畫內容完全未提及、與執行方向毫無交集），直接輸出「#RAW」；有任何相關性即保留並描述\n"
                    )
                    # 若查詢明確問的是「前往/赴某地」，接待該地訪客或在台參加相關論壇不算符合
                    _visit_label = next(
                        (k for k in _matched_kws
                         if any(f"{pat}{k}" in question for pat in ["前往", "赴", "至", "去"])),
                        None
                    )
                    if _visit_label:
                        _topic_core_filter += (
                            f"- 查詢問的是「前往〔{_visit_label}〕做參觀學習或交流」；"
                            f"若計畫只是**接待{_visit_label}訪客來台**（而未實際赴{_visit_label}），"
                            f"或只是**在台灣參加與{_visit_label}相關的論壇或研討會**（未實際赴{_visit_label}），直接輸出「#RAW」\n"
                        )

                def _sum_one_plan(_plan_line: str) -> str:
                    _snip = _strip_hr(_plan_to_snippet.get(_plan_line, ""))
                    if not _snip:
                        return ""
                    _lead_school = _plan_line.split('：', 1)[0].strip()
                    _topic_kws_for_prompt = list(dict.fromkeys(
                        k for k in _q_priority_kws
                        if len(k) >= 2
                    ))[:20]
                    _kw_hint = (
                        f"- 優先擷取與以下主題關鍵字語意相關的句子：{'、'.join(_topic_kws_for_prompt)}\n"
                        if _topic_kws_for_prompt else ""
                    )
                    _p = (
                        f"使用者查詢：「{question}」\n"
                        f"根據以下計畫書內容，用1～3句白話中文說明這個計畫**具體在做什麼**（聚焦與查詢相關的部分）。"
                        f"規則：\n"
                        f"{_kw_hint}"
                        f"{_specificity_filter}"
                        f"{_completion_filter}"
                        f"- 說明重點：做了什麼活動、服務對象是誰、在哪裡執行、達成什麼效果\n"
                        f"- 本計畫主導學校是【{_lead_school}】；若內文提及其他合作機構或協同主持人，可保留機構名，但說明主詞必須是【{_lead_school}】或其計畫，不得以合作機構為主詞\n"
                        f"- 若有具體合作對象（企業、社區、機構名稱）或數字（場次、人次、件數），必須保留\n"
                        f"- 用流暢白話整理，不要條列，不要輸出「此計畫致力於…」「本計畫旨在…」等開頭\n"
                        f"- 描述時只能使用原文中實際出現的詞語，不得用原文未出現的同義詞或概括詞替換（例如原文寫「農業體驗」就用「農業體驗」，不要換成「食農教育」）\n"
                        f"- 提及地名（縣市、鄉鎮、村里、社區、場域、山川等）時，一律用〔〕標記，例：〔三芝區〕、〔萬年溪〕\n"
                        f"- 將與查詢議題語意相關的詞語（含同義詞、相關概念）用**標記**加粗\n"
                        f"- 若內容僅含章節標題（如「一、」「（一）」「叁、」「## 標題」等）或單位名稱清單、聯絡表格等無具體描述，直接輸出「#RAW」\n"
                        f"- 若內容含有表格欄位標題（如「學校名稱：」「計畫名稱：」「計畫/活動名稱：」「執行單位：」「聯絡人：」等），直接輸出「#RAW」\n"
                        f"{_topic_core_filter}"
                        f"只輸出說明句，不要其他文字。\n\n{_snip}"
                    )
                    try:
                        _r = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_HMList(content=_p)])
                        _out = _normalize_content(_r.content).strip()
                        try:
                            _um = getattr(_r, 'usage_metadata', None) or {}
                            _log_api_cost("gemini", "list_para", _LLM_FAST_MODEL_NAME, _um.get('input_tokens', 0), _um.get('output_tokens', 0))
                        except Exception:
                            pass
                        # fallback：LLM 說找不到內容，直接截原文
                        if "#RAW" in _out:
                            return "\x01"
                        _skip_hints = ("資料未具體指名", "無法確認學校", "依據內文推斷")
                        if any(h in _out for h in _skip_hints):
                            return "\x01"
                        _refusal_hints = ("並未包含", "無法擷取", "沒有具體", "僅列出", "不包含描述")
                        if any(h in _out for h in _refusal_hints) or len(_out) < 10:
                            return _trunc_at_sent(_snip, 200)
                        return _out
                    except Exception as _pe:
                        print(f"[LIST-PARA] 擷取失敗: {_pe}")
                        return _trunc_at_sent(_snip, 200)

                # ── 舊標籤保留（後面程式碼用到）──
                # 補送更完整的 highlight 詞：query 詞 + 所有議題關鍵字（不限 25 個）
                _HL_GENERIC2 = {"USR", "計畫", "學校", "大學", "計畫有"}
                _extra_hl = list(dict.fromkeys(
                    k for k in (_q_priority_kws + _q_terms + list(_hl_topic_kws or []))
                    if len(k) >= 2 and k not in _HL_GENERIC2
                ))
                if _extra_hl:
                    yield f"data: {json.dumps({'type': 'highlight_terms', 'terms': _extra_hl}, ensure_ascii=False)}\n\n"
                _para_sources: list[dict] = []
                _para_seen: set = set()
                for _pd in docs:
                    _ps = _clean_plan_code(_PATH_SEP_RE.split(_pd.metadata.get("source", ""))[-1].rsplit('.', 1)[0])
                    _pp = _pd.metadata.get("page", 0) + 1
                    if (_ps, _pp) not in _para_seen:
                        _para_seen.add((_ps, _pp))
                        _para_sources.append({"source": _ps, "page": _pp})
                # docs 在 list 路徑為空；改從 _plan_list_lines 補 sources
                if not _para_sources:
                    for _pl_src in _plan_list_lines[:100]:
                        _ps = _clean_plan_code(_pl_src).replace('：', '_', 1)
                        if _ps not in _para_seen:
                            _para_seen.add(_ps)
                            _para_sources.append({"source": _ps, "page": 1})
                yield f"data: {json.dumps({'type': 'sources', 'sources': _para_sources}, ensure_ascii=False)}\n\n"

                _t1_label = (
                    f"（前{len(_tier1)}件直接命中查詢詞，後段為同議題相關）"
                    if _tier1 and len(_tier1) < len(_plan_list_lines) else ""
                )
                _para_ans_parts: list[str] = []
                _para_t0 = time.perf_counter()

                # 計數模式：使用者明確要求「只給數字」，跳過摘要
                _COUNT_ONLY_RE = re.compile(
                    r'數字就好|只要數字|給數字就好'
                    r'|只(?:要|給)(?:數字|件數|數量)'
                    r'|請(?:直接)?給(?:我)?(?:數字|件數|數量)'
                    r'|數量就好|只要提供數量|提供數量就好'
                )
                # 計數模式：使用者明確要求「只給數字」，完全跳過 LLM
                _count_only_mode = _COUNT_ONLY_RE.search(question) is not None

                # 先收集所有結果，才能在標頭寫正確件數
                _para_collected: list[tuple[str, str]] = []
                _skipped = 0
                if _count_only_mode:
                    # 只列計畫名稱，不呼叫 LLM 產生摘要
                    _para_collected = [(_pl, "") for _pl in _display_lines]
                    print(f"[COUNT-ONLY] 計數模式，{len(_para_collected)} 件，略過摘要")
                else:
                    with ThreadPoolExecutor(max_workers=25) as _para_ex:
                        _para_futs = [(_pl, _para_ex.submit(_sum_one_plan, _pl)) for _pl in _display_lines]
                        for _pl, _pf in _para_futs:
                            _ps2 = _pf.result()
                            if not _ps2 or _ps2 == "\x01":
                                _skipped += 1
                                continue
                            _para_collected.append((_pl, _ps2))

                # 擴展計畫並行收集
                _ext_para_collected: list[tuple[str, str]] = []
                if _ext_display_lines:
                    if _count_only_mode:
                        _ext_para_collected = [(_pl, "") for _pl in _ext_display_lines]
                    else:
                        with ThreadPoolExecutor(max_workers=25) as _ext_ex:
                            _ext_futs = [(_pl, _ext_ex.submit(_sum_one_plan, _pl)) for _pl in _ext_display_lines]
                            for _pl, _pf in _ext_futs:
                                _ps2 = _pf.result()
                                if _ps2 and _ps2 != "\x01":
                                    _ext_para_collected.append((_pl, _ps2))

                # 依相關度排序：描述中含查詢詞越多排越前
                if _q_priority_kws or _q_terms:
                    _rank_kws = list(dict.fromkeys(_q_priority_kws + _q_terms))
                    _para_collected.sort(
                        key=lambda x: sum(1 for k in _rank_kws if k in x[1]),
                        reverse=True
                    )
                    _ext_para_collected.sort(
                        key=lambda x: sum(1 for k in _rank_kws if k in x[1]),
                        reverse=True
                    )
                # 有子問題時截至上限
                if _extra_sub_qs:
                    _para_collected = _para_collected[:_SUB_CAP]

                # 完成限定詞查詢：全部過濾後為空 → 直接回覆 0 件
                if _completion_filter and not _para_collected and not _ext_para_collected and _skipped > 0:
                    _zero_ans = f"【列舉型】\n\n目前資料中**未見有計畫明確記載已完成**相關評估，共 **0 件**。\n（{_skipped} 件計畫提及相關主題，但均屬進行中或規劃階段。）"
                    yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _zero_ans}, ensure_ascii=False)}\n\n"
                    total_ms = round((time.perf_counter() - t0) * 1000)
                    yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'completion_zero'}, ensure_ascii=False)}\n\n"
                    return

                # 計數模式：只輸出件數，不列清單
                if _count_only_mode:
                    _cnt_total = len(_para_collected) + len(_ext_para_collected)
                    _cnt_txt = f"【列舉型】\n\n共 **{_cnt_total} 件**相關計畫。"
                    yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _cnt_txt}, ensure_ascii=False)}\n\n"
                    total_ms = round((time.perf_counter() - t0) * 1000)
                    yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'count_only'}, ensure_ascii=False)}\n\n"
                    return

                _para_t_first = time.perf_counter()
                _use_two_sections = bool(_ext_para_collected and _para_collected)

                # 核心計畫依學校分組
                _school_groups: dict[str, list[tuple[str, str]]] = {}
                for _pl, _ps2 in _para_collected:
                    _sg_school = _pl.split('：', 1)[0]
                    if _sg_school not in _school_groups:
                        _school_groups[_sg_school] = []
                    _school_groups[_sg_school].append((_pl, _ps2))

                _total_plan_cnt = len(_para_collected)
                _total_school_cnt = len(_school_groups)
                _header_txt = f"【列舉型】\n\n**核心相關計畫**（{_total_plan_cnt} 件，{_total_school_cnt} 間學校）{_list_display_note}\n\n"
                _para_ans_parts.append(_header_txt)
                yield f"data: {json.dumps({'type': 'chunk', 'text': _header_txt}, ensure_ascii=False)}\n\n"

                _global_idx = 1
                for _sg_school, _sg_plans in _school_groups.items():
                    for _pl, _ps2 in _sg_plans:
                        _pname = _clean_plan_code(_pl.split('：', 1)[1] if '：' in _pl else _pl)
                        _pchunk = f"{_global_idx}. {_sg_school}：{_pname}\n{_ps2}\n" if _ps2 else f"{_global_idx}. {_sg_school}：{_pname}\n"
                        _para_ans_parts.append(_pchunk)
                        yield f"data: {json.dumps({'type': 'chunk', 'text': _pchunk}, ensure_ascii=False)}\n\n"
                        _global_idx += 1

                # 擴展相關計畫（LLM extension kws）獨立分區輸出
                if _use_two_sections:
                    _ext_school_groups: dict[str, list[tuple[str, str]]] = {}
                    for _pl, _ps2 in _ext_para_collected:
                        _sg_school = _pl.split('：', 1)[0]
                        if _sg_school not in _ext_school_groups:
                            _ext_school_groups[_sg_school] = []
                        _ext_school_groups[_sg_school].append((_pl, _ps2))
                    _ext_sep = f"\n\n---\n\n**其他相關計畫**（{len(_ext_para_collected)} 件）\n\n"
                    _para_ans_parts.append(_ext_sep)
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _ext_sep}, ensure_ascii=False)}\n\n"
                    for _sg_school, _sg_plans in _ext_school_groups.items():
                        for _pl, _ps2 in _sg_plans:
                            _pname = _clean_plan_code(_pl.split('：', 1)[1] if '：' in _pl else _pl)
                            _pchunk = f"{_global_idx}. {_sg_school}：{_pname}\n{_ps2}\n" if _ps2 else f"{_global_idx}. {_sg_school}：{_pname}\n"
                            _para_ans_parts.append(_pchunk)
                            yield f"data: {json.dumps({'type': 'chunk', 'text': _pchunk}, ensure_ascii=False)}\n\n"
                            _global_idx += 1

                # OUT4（列舉 + Summary）& OUT7（列舉 + Summary + 概念子問題）
                # _is_out7: 列舉15 + 前5摘要 + 概念回答
                # _SUMMARY_INTENT_RE + _list: 列舉25 + 前5摘要（無概念子問題）
                _sum_cap = 0 if _count_only_mode else (5 if (_is_out7 or _SUMMARY_INTENT_RE.search(question)) else 0)
                if _sum_cap and _para_collected:
                    _sep = "\n\n---\n\n"
                    _sum_hdr = f"### 計畫摘要（前 {_sum_cap} 件）\n\n"
                    _sum_out = _sep + _sum_hdr
                    for _spl, _ in _para_collected[:_sum_cap]:
                        _sschool = _spl.split('：', 1)[0]
                        _splan_key = _spl.split('：', 1)[1] if '：' in _spl else ''
                        _ssums = _find_school_summaries(_sschool)
                        # 只取對應計畫的摘要（LABEL 過濾後的計畫名比對）
                        if _ssums and _splan_key:
                            _matched = [(p, c) for p, c in _ssums
                                        if p == _splan_key or _splan_key[:12] in p or p[:12] in _splan_key]
                            if _matched:
                                _ssums = _matched
                        if _ssums:
                            _sname, _scontent = _ssums[0]
                            _sbody = _strip_summary_header(_strip_hr(_scontent))
                            _sum_out += f"## {_sschool}｜{_sname}\n\n{_sbody}\n\n"
                    _para_ans_parts.append(_sum_out)
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _sum_out}, ensure_ascii=False)}\n\n"
                    print(f"[OUT4/7] 附上 {min(_sum_cap, len(_para_collected))} 件計畫摘要")

                # 子問題分析：列完後再送 LLM 回答
                # 若核心計畫 0 件（查無此學校/條件的記錄），先說明，再列其他學校案例供參考
                if _extra_sub_qs and not _para_collected:
                    _no_data_note = f"\n查無符合條件的計畫記錄，以下為其他相關計畫案例供參考：\n"
                    _para_ans_parts.append(_no_data_note)
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _no_data_note}, ensure_ascii=False)}\n\n"
                if _extra_sub_qs:
                    _sub_q_text = "\n".join(f"- {q}" for q in _extra_sub_qs)

                    # RAG：向量搜尋子問題
                    _sub_vec = embeddings.embed_query(_sub_q_text)
                    _sub_docs = vs.similarity_search_by_vector(_sub_vec, k=TOP_K * 2)
                    # 有 label 時只保留 label 名單內的計畫
                    if _kw_plan_list:
                        _allowed = {e.split('：', 1)[0] for e in _kw_plan_list}
                        _sub_docs = [d for d in _sub_docs
                                     if any(s in d.metadata.get('source', '') for s in _allowed)]
                    _sub_context = "\n\n".join(
                        f"【{_clean_plan_code(_PATH_SEP_RE.split(d.metadata.get('source', ''))[-1].rsplit('.', 1)[0])}】\n{_sanitize_chunk(d.page_content)}"
                        for d in _sub_docs[:30]
                    )
                    print(f"[SUB-Q] RAG {len(_sub_docs)} 筆")

                    _sub_prompt = (
                        f"根據以下 USR 計畫資料，回答問題。需引用2~3個具體計畫，"
                        f"必須列出學校名稱與計畫名稱，並說明該計畫的具體做法或案例，不得只做概括描述：\n{_sub_q_text}\n\n"
                        f"計畫資料：\n{_sub_context}"
                    )
                    _sub_intro = "\n---\n"
                    _para_ans_parts.append(_sub_intro)
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _sub_intro}, ensure_ascii=False)}\n\n"
                    for _schunk in llm.stream([_HMList(content=_sub_prompt)]):
                        _spiece = _normalize_content(_schunk.content)
                        if _spiece:
                            _para_ans_parts.append(_spiece)
                            yield f"data: {json.dumps({'type': 'chunk', 'text': _spiece}, ensure_ascii=False)}\n\n"

                _para_t_end = time.perf_counter()
                _para_full_ans = "".join(_para_ans_parts)
                _para_timing = {
                    "prepare_ms":  round((t_prepare_end - t_prepare_start) * 1000),
                    "voyage_ms":   round((t_voyage - t_prepare_end) * 1000),
                    "faiss_ms":    round((t_faiss - t_voyage) * 1000),
                    "llm_first_ms": round((_para_t_first - _para_t0) * 1000),
                    "llm_total_ms": round((_para_t_end - _para_t0) * 1000),
                    "total_ms":    round((_para_t_end - t0) * 1000),
                }
                print(f"[LIST-PARA] 並行摘要 {len(_plan_list_lines)} 件，輸出={len(_para_full_ans)}字元，總計={_para_timing['total_ms']}ms")

                _para_hl_extra = _generate_hl_terms(question, _para_full_ans[:800])
                if _para_hl_extra:
                    yield f"data: {json.dumps({'type': 'highlight_terms', 'terms': _para_hl_extra}, ensure_ascii=False)}\n\n"
                _para_sugg = _generate_suggestions(question, _para_full_ans[:600])
                if _para_sugg:
                    yield f"data: {json.dumps({'type': 'suggested_questions', 'questions': _para_sugg}, ensure_ascii=False)}\n\n"

                if conv_id and user_id:
                    try:
                        _now2 = time.time()
                        with _get_db() as _conn2:
                            _conn2.execute(
                                "INSERT OR IGNORE INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
                                (conv_id, user_id, question[:30] if question else "新對話", _now2, _now2)
                            )
                            _ex2 = _conn2.execute("SELECT title FROM conversations WHERE id=?", (conv_id,)).fetchone()
                            if _ex2 and _ex2["title"] == "新對話" and question:
                                _conn2.execute("UPDATE conversations SET title=? WHERE id=?", (question[:30], conv_id))
                            _conn2.execute(
                                "INSERT OR IGNORE INTO conv_messages (id, conversation_id, role, content, timestamp) VALUES (?,?,?,?,?)",
                                (str(_uuid.uuid4()), conv_id, "user", question, _now2 - 0.001)
                            )
                            _conn2.execute(
                                "INSERT OR IGNORE INTO conv_messages (id, conversation_id, role, content, timestamp) VALUES (?,?,?,?,?)",
                                (str(_uuid.uuid4()), conv_id, "assistant", _para_full_ans, _now2)
                            )
                            _conn2.execute("UPDATE conversations SET updated_at=? WHERE id=?", (_now2, conv_id))
                    except Exception as _ce:
                        print(f"[CONV] 儲存對話失敗: {_ce}")

                yield f"data: {json.dumps({'type': 'done', 'timing': _para_timing})}\n\n"

                if _hist_key:
                    with _chat_history_lock:
                        _ph = _chat_history.setdefault(_hist_key, [])
                        _ph.append({"q": question, "a": _para_full_ans[:5000], "plans": _extract_listed_plans(_para_full_ans)})
                        if len(_ph) > _MAX_HISTORY:
                            _ph.pop(0)
                    if len(_chat_history) > 1000:
                        for _hk in list(_chat_history.keys())[:200]:
                            del _chat_history[_hk]
                return  # 跳過原本的大 LLM call

            elif annotated:
                context = "\n\n".join(annotated)
            else:
                context = "\n\n".join(faiss_texts)

            # Fan-out 補充：非列舉型也查 kw_chunks / location index
            if not _list:
                _fo_plan_keys: list[str] = []
                _stem_re_fo = re.compile(r'\s*\(\d{3}USR-[^)]*\)?|_formatted(?:\(\d+\))?|\(\d+\)$')
                _seen_fo: set[str] = set()
                for _fd in docs:
                    _fsrc = _PATH_SEP_RE.split(_fd.metadata.get("source", ""))[-1].rsplit('.', 1)[0]
                    _fsrc = _stem_re_fo.sub('', _clean_plan_code(_fsrc)).strip('_ ')
                    _fp = _fsrc.split('_', 1)
                    if len(_fp) == 2:
                        _fkey = f"{_fp[0]}：{_fp[1]}"
                        if _fkey not in _seen_fo:
                            _seen_fo.add(_fkey)
                            _fo_plan_keys.append(_fkey)
                if not _fo_plan_keys and annotated:
                    for _ar in annotated:
                        _am = re.match(r'【(.+?)_(.+?)】', _ar.split('\n', 1)[0])
                        if _am:
                            _fkey = f"{_am.group(1)}：{_am.group(2)}"
                            if _fkey not in _seen_fo:
                                _seen_fo.add(_fkey)
                                _fo_plan_keys.append(_fkey)
                if _fo_plan_keys:
                    _fo_kw = _fanout_kw_chunks(_llm_kws or [], _fo_plan_keys[:30], year)
                    _fo_loc = _fanout_location(question, _fo_plan_keys[:30], year)
                    _fo_sum = _fanout_summary(_fo_plan_keys[:30], year)
                    _fo_add: list[str] = []
                    if _fo_kw:
                        _fo_add.append("【關鍵字索引】\n" + "\n\n".join(
                            f"[{p}]\n{t}" for p, t in list(_fo_kw.items())[:15]))
                    if _fo_sum:
                        _fo_add.append("【計畫摘要】\n" + "\n\n".join(
                            f"[{p}]\n{t[:500]}" for p, t in list(_fo_sum.items())[:15]))
                    if _fo_loc:
                        _fo_add.insert(0, f"【實踐場域資料】\n{_fo_loc}")
                    if _fo_add:
                        context = "\n\n".join(_fo_add) + "\n\n" + context
                        print(f"[FANOUT] 非列舉補充 kw={len(_fo_kw)} sum={len(_fo_sum)} loc={bool(_fo_loc)}")

            if len(context) > _CTX_CHAR_LIMIT:
                context = context[:_CTX_CHAR_LIMIT]
            # 列舉型：在 context 前注入預建清單，讓 LLM 直接按清單輸出，不自行過濾
            if _list and _plan_list_lines:
                _t1_count = len([l for l in _plan_list_lines if any(pk in l for pk in _q_priority_kws)]) if _q_priority_kws else 0
                _plans_str = "\n".join(f"{i+1}. {p}" for i, p in enumerate(_plan_list_lines))  # 先建完整版
                _sort_note = (
                    f"清單依相關度排序：前 {_t1_count} 件直接提及查詢關鍵詞，後段為議題相關計畫。"
                    if _q_priority_kws and _t1_count > 0 else ""
                )
                _topic_label = f"（{_usr_topic}議題）" if _usr_topic else ""
                _t1_highlight = f"前 {_t1_count} 件直接命中查詢詞，其餘為同議題相關計畫。" if _t1_count and _t1_count < len(_plan_list_lines) else ""
                # 偵測列舉問題之外的分析型子問題（多個？分隔）
                _extra_sub_qs = [p for p in [p.strip() for p in re.split(r'[？?]', question) if p.strip()][1:]
                                 if re.search(r'什麼|哪些|哪幾|如何|為何|為什麼|怎麼|怎樣|多少|幾個|幾間|幾件|哪', p)]
                # 有分析型子問題時限制清單件數，確保 LLM 有空間回答後續問題
                _display_lines = _plan_list_lines[:25] if _extra_sub_qs else _plan_list_lines
                print(f"[LIST-SUB] extra_sub_qs={_extra_sub_qs} display={len(_display_lines)} total={len(_plan_list_lines)}")
                _extra_q_rule = (
                    f"5. 所有計畫列完後，另起段落依序回答以下子問題（從【計畫詳細內容】歸納，引用2~3個計畫舉例說明）：\n"
                    + "\n".join(f"   - {q}？" for q in _extra_sub_qs) + "\n"
                ) if _extra_sub_qs else ""
                _rule4_suffix = "請接著回答第5點各子問題。" if _extra_sub_qs else f"可另起段落做整體補充。{_sort_note}"
                _list_note = f"（另有更多相關計畫，以下舉例前 {len(_display_lines)} 件）" if _extra_sub_qs and len(_plan_list_lines) > len(_display_lines) else ""
                _sys_directive = (
                    f"【系統強制指令】以下清單已由關鍵字引擎確認，共 {len(_plan_list_lines)} 件計畫，"
                    f"因問題含後續子問題，本次僅列前 {len(_display_lines)} 件作為舉例，列完後必須回答第5點子問題。{_t1_highlight}"
                ) if _extra_sub_qs else (
                    f"【系統強制指令】以下清單已由關鍵字引擎確認，共 {len(_plan_list_lines)} 件計畫，請全數列出。{_t1_highlight}"
                )
                context = (
                    f"{_sys_directive}\n"
                    f"輸出規則：\n"
                    f"1. 第一行必須是「共{len(_plan_list_lines)}件計畫{_list_note}：」\n"
                    f"2. 逐條列出下方【已篩選計畫清單】全部 {len(_display_lines)} 件，格式「N. 學校全名：計畫全名」，計畫名稱必須與清單完全一致逐字照抄，不得增刪或改動任何字符（含標點符號），不得省略任何一件、不得自行更改件數，嚴禁從【計畫詳細內容】自行增加清單以外的計畫。\n"
                    f"3. 每條計畫名稱下方加一句說明（從【計畫詳細內容】中找到對應條目後摘述），說明不限查詢關鍵字，可摘述任何核心工作。若找不到對應內容，直接跳過不寫，絕對不可輸出「資訊有限」「未提及」「僅列出計畫名稱」等佔位語句。\n"
                    f"4. 所有 {len(_display_lines)} 件列完後，{_rule4_suffix}\n"
                    f"{_extra_q_rule}\n"
                    f"【已篩選計畫清單】\n{chr(10).join(f'{i+1}. {p}' for i, p in enumerate(_display_lines))}\n\n"
                    f"【計畫詳細內容（可參考各計畫任何核心內容）】\n"
                ) + context
                print(f"[LIST] 預建清單 {len(_plan_list_lines)} 件（T1={_t1_count}），注入 context 前")
            # 多校追問：提示 LLM 針對每間學校分別回答，不得合併或省略
            if _multi_enumerate:
                context = f"【本問題涉及前一輪列出的 {len(_listed_schools)} 件計畫，請在回答中針對 context 中每件計畫分別說明，不得合併舉例或省略任何一件。】\n\n" + context

            # 評量模式：用使用者給的標準評估，只列出有具體符合的學校
            if _eval_criterion:
                context = (
                    f"【評估任務】使用者原始問題：「{original_question}」\n"
                    f"使用者指定評估標準：「{_eval_criterion}」\n"
                    f"請根據以下計畫書資料，找出在「{_eval_criterion}」方面有具體做法或制度的學校，"
                    f"說明其具體內容，最多只列出 2 所最具代表性的學校。沒有相關內容的計畫不要列出。\n\n"
                ) + context

            # ── 委員模式：同儕比較（同類型計畫 2~3 所其他學校）──
            if user_type == "reviewer" and _school:
                plan_type = None
                for doc in docs[:10]:
                    m = _PLAN_TYPE_RE.search(doc.page_content)
                    if m:
                        plan_type = m.group(1)
                        break
                if plan_type:
                    peer_vec = embeddings.embed_query(plan_type)
                    peer_raw = vs.similarity_search_by_vector(peer_vec, k=TOP_K * 5)
                    peer_docs = [d for d in peer_raw
                                 if _school not in d.metadata.get("source", "")]
                    peer_docs = _dedup_by_school(peer_docs, k=3)
                    print(f"[ASK] 委員同儕「{plan_type}」→ {len(peer_docs)} 所學校")
                    if peer_docs:
                        peer_ctx = "\n\n".join(_sanitize_chunk(_clean_plan_code(d.page_content)) for d in peer_docs)
                        context = f"{context}\n\n【同類型計畫參考（{plan_type}）】\n{peer_ctx}"

            if _out5_location:
                context = f"【場域資料參考】\n{_out5_location}\n\n" + context
            if _out5_summary:
                context = f"【計畫摘要參考】\n{_out5_summary}\n\n" + context

            _user_profile = "" if user_type == "reviewer" else _get_user_profile(user_id)
            _chat_history_str = ""
            if history and use_context:
                _recent = history[-2:]  # 最近兩輪即可
                _lines = []
                for _h in _recent:
                    _lines.append(f"使用者：{_h['q']}")
                    _lines.append(f"助理：{_h['a'][:1500]}")
                _chat_history_str = "\n【前次對話參考】\n" + "\n".join(_lines) + "\n"
            prompt_value = (REVIEWER_PROMPT if user_type == "reviewer" else RAG_PROMPT).invoke(
                {"context": context, "question": question, "user_profile": _user_profile, "chat_history": _chat_history_str}
            )

            sources = []
            seen = set()
            for doc in docs:
                meta = doc.metadata
                raw_src = Path(meta.get("source", "")).stem
                src  = _clean_plan_code(raw_src)
                page = meta.get("page", 0) + 1
                if (src, page) not in seen:
                    seen.add((src, page))
                    sources.append({"source": src, "page": page})

            yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

            answer_parts = []

            # ③ LLM：串流生成
            if _list:
                _active_llm = llm_fast.bind(thinking_budget=0, temperature=0)  # 列舉型：固定輸出，避免件數飄移
            elif _detected_plan_key:
                _active_llm = llm_fast.bind(temperature=0)  # 核心計畫：來源固定，確保回答一致
            elif bool(_school) and not _usr_topic:
                _active_llm = llm_fast  # 事實查詢：Flash 有思考
            else:
                _active_llm = llm  # 分析／推理：Pro
            answer_chars = 0
            t_first_chunk = None
            _stream_usage_meta = None
            _label_sent = False
            _NO_DATA_PREFIX = "本系統僅收錄"
            _buf = ""  # 緩衝前幾個 token 以判斷是否為無資料回覆
            t_gemini_start = time.perf_counter()
            for chunk in _active_llm.stream(prompt_value):
                content = chunk.content
                if isinstance(content, list):
                    content = "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in content
                    )
                if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                    _stream_usage_meta = chunk.usage_metadata
                if content:
                    if t_first_chunk is None:
                        t_first_chunk = time.perf_counter()
                    answer_chars += len(content)
                    answer_parts.append(content)
                    if not _label_sent:
                        _buf += content
                        if len(_buf) >= len(_NO_DATA_PREFIX):
                            _label_sent = True
                            if not _buf.startswith(_NO_DATA_PREFIX):
                                yield f"data: {json.dumps({'type': 'chunk', 'text': _intent_label + chr(10)}, ensure_ascii=False)}\n\n"
                            yield f"data: {json.dumps({'type': 'chunk', 'text': _buf}, ensure_ascii=False)}\n\n"
                        # 還不夠長：繼續緩衝，不輸出
                    else:
                        yield f"data: {json.dumps({'type': 'chunk', 'text': content}, ensure_ascii=False)}\n\n"
            # 串流結束後若緩衝仍未輸出（極短回覆）
            if not _label_sent and _buf:
                if not _buf.startswith(_NO_DATA_PREFIX):
                    yield f"data: {json.dumps({'type': 'chunk', 'text': _intent_label + chr(10)}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _buf}, ensure_ascii=False)}\n\n"

            t_end = time.perf_counter()
            if t_first_chunk is None:
                t_first_chunk = t_end

            prompt_chars = len(prompt_value.to_string())
            total_chars = prompt_chars + answer_chars
            print(f"[TOKEN] 輸入={prompt_chars}字元(~{prompt_chars//2}tokens) 輸出={answer_chars}字元(~{answer_chars//2}tokens) 合計~{total_chars//2}tokens")
            try:
                _um = _stream_usage_meta or {}
                _stream_model = _LLM_MODEL_NAME if (_active_llm is llm) else _LLM_FAST_MODEL_NAME
                _log_api_cost("gemini", "rag_stream", _stream_model,
                              _um.get('input_tokens', prompt_chars // 2),
                              _um.get('output_tokens', answer_chars // 2))
            except Exception:
                pass

            timing = {
                "prepare_ms":     round((t_prepare_end - t_prepare_start) * 1000),
                "voyage_ms":      round((t_voyage - t_prepare_end) * 1000),
                "faiss_ms":       round((t_faiss - t_voyage) * 1000),
                "llm_first_ms":   round((t_first_chunk - t_gemini_start) * 1000),
                "llm_total_ms":   round((t_end - t_gemini_start) * 1000),
                "total_ms":       round((t_end - t0) * 1000),
            }
            print(
                f"[TIMING] 查詢改寫={timing['prepare_ms']}ms"
                f" | Voyage嵌入={timing['voyage_ms']}ms"
                f" | FAISS搜尋={timing['faiss_ms']}ms"
                f" | LLM首字={timing['llm_first_ms']}ms"
                f" | LLM完成={timing['llm_total_ms']}ms"
                f" | 總計={timing['total_ms']}ms"
            )

            # ── 評量問題小總結（original_question 存在代表是評量問題流程）──
            if original_question:
                from langchain_core.messages import HumanMessage as _HMSum
                _sum_prompt = (
                    f"根據以下回答內容，用1～2句話直接回答原始問題。\n"
                    f"原始問題：{original_question}\n"
                    f"回答摘要：{''.join(answer_parts)[:800]}\n\n"
                    f"只輸出結論句，不要其他文字。"
                )
                try:
                    _sum_res = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_HMSum(content=_sum_prompt)])
                    _sum_text = _normalize_content(_sum_res.content).strip()
                    if _sum_text:
                        _sum_chunk = f"\n\n---\n**結論**\n{_sum_text}"
                        yield f"data: {json.dumps({'type': 'chunk', 'text': _sum_chunk}, ensure_ascii=False)}\n\n"
                        answer_parts.append(_sum_chunk)
                        try:
                            _um = getattr(_sum_res, 'usage_metadata', None) or {}
                            _log_api_cost("gemini", "eval_summary", _LLM_FAST_MODEL_NAME, _um.get('input_tokens', 0), _um.get('output_tokens', 0))
                        except Exception:
                            pass
                except Exception as _se:
                    print(f"[EVAL-SUM] 小總結失敗: {_se}")

            # ── 建議問題（在 done 之前送，確保串流還開著）──
            suggestions = _generate_suggestions(question, "".join(answer_parts))
            if suggestions:
                yield f"data: {json.dumps({'type': 'suggested_questions', 'questions': suggestions}, ensure_ascii=False)}\n\n"

            # ── 儲存對話到 SQLite ──
            _full_answer = "".join(answer_parts)
            if conv_id and user_id:
                try:
                    _now = time.time()
                    with _get_db() as _conn:
                        _conn.execute(
                            "INSERT OR IGNORE INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
                            (conv_id, user_id, question[:30] if question else "新對話", _now, _now)
                        )
                        _existing = _conn.execute("SELECT title FROM conversations WHERE id=?", (conv_id,)).fetchone()
                        if _existing and _existing["title"] == "新對話" and question:
                            _conn.execute("UPDATE conversations SET title=? WHERE id=?", (question[:30], conv_id))
                        _conn.execute(
                            "INSERT OR IGNORE INTO conv_messages (id, conversation_id, role, content, timestamp) VALUES (?,?,?,?,?)",
                            (str(_uuid.uuid4()), conv_id, "user", question, _now - 0.001)
                        )
                        _conn.execute(
                            "INSERT OR IGNORE INTO conv_messages (id, conversation_id, role, content, timestamp) VALUES (?,?,?,?,?)",
                            (str(_uuid.uuid4()), conv_id, "assistant", _full_answer, _now)
                        )
                        _conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (_now, conv_id))
                except Exception as _e:
                    print(f"[CONV] 儲存對話失敗: {_e}")

            yield f"data: {json.dumps({'type': 'done', 'timing': timing})}\n\n"

            # ── 儲存對話記憶 ──
            if _hist_key:
                full_ans = _full_answer
                saved_plans = _listed_schools if _listed_schools else _extract_listed_plans(full_ans)
                with _chat_history_lock:
                    hist = _chat_history.setdefault(_hist_key, [])
                    # 多校追問時保留原始清單（而非從新答案重新提取，避免清單縮水）
                    hist.append({"q": question, "a": full_ans[:5000], "plans": saved_plans})
                    if len(hist) > _MAX_HISTORY:
                        hist.pop(0)
                    if len(_chat_history) > 1000:
                        for k in list(_chat_history.keys())[:200]:
                            del _chat_history[k]

            # 建議問題改由前端另外呼叫 /api/suggest，不在主串流裡生成

        except Exception as e:
            import traceback
            print(f"[ERROR] /ask stream：{e}")
            print(traceback.format_exc())
            yield f"data: {json.dumps({'type': 'error', 'error': '查詢時發生錯誤，請稍後再試。'}, ensure_ascii=False)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


AGENT_PLAN_PROMPT = """針對以下問題，請列出 2~3 個最適合的繁體中文搜尋關鍵字，用來從 USR 計畫書資料庫中找到相關內容。

問題：{question}

只輸出 JSON 陣列，不要其他文字，例如：
["高齡照護 USR 計畫", "青銀共創 大學社會責任", "失智症 照護"]"""


_USR_TOPIC_NAMES = list(USR_TOPIC_KEYWORDS.keys())

# 將 USR 領域詞加入 jieba 詞庫，避免複合詞被拆開（如「循環經濟」→「循環」+「經濟」）
for _kws in USR_TOPIC_KEYWORDS.values():
    for _kw in _kws:
        if len(_kw) >= 3:
            jieba.add_word(_kw)
# 補充常見複合詞，避免被切開成無意義片段
for _extra_word in ["原住民族", "原住民", "新住民", "身心障礙", "弱勢族群",
                    "高齡化", "超高齡", "少子化", "偏鄉地區", "非都市", "中高齡"]:
    jieba.add_word(_extra_word)

TOPIC_CLASSIFY_PROMPT = """你是台灣 USR（大學社會責任）計畫的議題分類專家。
請判斷以下問題**最核心**屬於哪個 USR 議題類別。

規則：
- 只選與問題**最核心、最直接**相關的一個類別
- 只能選 1 個，不得複選
- 若問題與所有類別關聯都很薄弱，必須輸出 []

各類別涵蓋的代表主題（僅供判斷參考）：
- 在地關懷：高齡照護、偏鄉教育、青銀共創、原住民族、新住民、社區培力
- 環境永續：淨零碳排、生態保育、氣候變遷、循環經濟、水資源、再生能源
- 健康促進與食品安全：社區健康、食農教育、食品安全、運動促進、慢性病、心理健康
- 產業鏈結與經濟永續：地方創生、產學合作、青年返鄉、社會企業、品牌行銷
- 文化永續：文化保存、傳統技藝、地方文史、原住民族文化、數位典藏
- 其他社會實踐：動物保護、教育平權、數位平權、社會共融、防災教育、人權教育
- 計畫行政：申請、核銷、績效指標、SROI、ESG、USR計畫書
- 轉型正義：白色恐怖、二二八、威權、政治受難者、黨產
- 社會福利：社會救助、長照、家暴防治、街友、弱勢家庭
- 健康醫療：智慧醫療、分級醫療、偏鄉醫療、失智照護、遠距醫療
- 科技研究：AI、半導體、再生醫療、智慧製造、無人機
- 教育創新：STEM、雙語教育、素養導向、實驗教育、服務學習
- 產業經濟：產業競爭力、中小企業、供應鏈、低碳製造、出口貿易

問題：{question}

只輸出 JSON 陣列（類別名稱），不要其他文字。例如：["在地關懷"]
若問題不明確屬於任何類別則輸出：[]"""


def _llm_classify_topics(question: str) -> list[str]:
    """用 LLM 語意判斷問題屬於哪些 USR 議題類別，回傳類別名稱清單。"""
    try:
        from langchain_core.messages import HumanMessage
        prompt = TOPIC_CLASSIFY_PROMPT.format(
            topics="、".join(_USR_TOPIC_NAMES),
            question=question
        )
        res = llm_fast.bind(temperature=0, thinking_budget=0).invoke([HumanMessage(content=prompt)])
        try:
            _um = getattr(res, 'usage_metadata', None) or {}
            _log_api_cost("gemini", "classify", _LLM_FAST_MODEL_NAME, _um.get('input_tokens', 0), _um.get('output_tokens', 0))
        except Exception:
            pass
        text = _normalize_content(res.content).strip()
        m = re.search(r'\[.*?\]', text, re.DOTALL)
        if m:
            topics = json.loads(m.group())
            valid = [t for t in topics if isinstance(t, str) and t in USR_TOPIC_KEYWORDS]
            print(f"[TOPIC_LLM] 語意分類：{valid}")
            return valid
    except Exception as e:
        print(f"[TOPIC_LLM] 失敗：{e}")
    return []

_JIEBA_STOPWORDS: set[str] = {
    '相關', '有關', '計畫', '哪些', '哪幾', '有幾', '多少', '大學', '學校',
    '告訴', '說明', '介紹', '如何', '列出', '請問', '跟', '與', '和', '或',
    '及', '的', '等', '有', '在', '是', '了', '嗎', '呢', '吧', '啊',
    '哪', '什麼', '為何', '為什麼', '怎麼', '怎樣', '幾個', '幾間', '幾所',
    '幾件', '這些', '那些', '所有', '全部', '各', '每個', '請', '問',
    '想', '知道', '了解',
}

_JIEBA_CONN_CHARS: frozenset[str] = frozenset('的等有在是了嗎呢吧啊哪跟與和或及')

def _extract_query_terms(q: str) -> list[str]:
    """從問題用 jieba 分詞提取內容關鍵字，補充 Sequential Query 掃描詞。"""
    result = []
    for w in jieba.cut(q):
        w = w.strip()
        if len(w) >= 2 and w not in _JIEBA_STOPWORDS and w[0] not in _JIEBA_CONN_CHARS:
            result.append(w)
    return list(dict.fromkeys(result))


def _llm_parse_query(q: str) -> tuple[list[str], list[str], str, str, bool, list[tuple[str, str]]]:
    """用 LLM 提取關鍵字、擴充相關詞、並理解使用者意圖。
    回傳 (keywords, extended, intent, district, ask_location, agency_pairs)。
    intent: list / explain / location / compare / detail
    district: 問題中明確指定的鄉鎮區名稱（不含區/鄉/鎮後綴），無則空字串
    ask_location: 問題是否在詢問計畫的執行場域/地點
    agency_pairs: [(問題中的名稱, 對應的另一個名稱), ...]，無則空 list
    失敗時退回 jieba + _LIST_INTENT_RE。
    """
    from langchain_core.messages import HumanMessage as _HMParse
    prompt = (
        "分析以下 USR 計畫查詢，只輸出 JSON，不要任何其他文字：\n"
        '{"keywords": ["詞1","詞2",...], "extended": ["擴充詞1",...], "intent": "list", "district": "", "ask_location": false, "agency_pairs": [["問題中的機關名","對應的另一名稱"]]}\n\n'
        "【抽取 keywords 前，先在心裡回答：「這題在找的核心是什麼？」】\n"
        "例如：\n"
        "  「有哪些計畫做農業」→ 核心是計畫主題（農業）→ keywords=[\"農業\"]\n"
        "  「有哪些計畫團隊人員為原住民資源中心人員」→ 核心是人員的職位（原住民資源中心人員）→ keywords=[\"原住民資源中心人員\"]\n"
        "  「有哪些策略能有效推動產業發展」→ 核心是策略內容（產業發展）→ keywords=[\"產業發展\",\"推動策略\"]\n\n"
        "keywords：根據上面的核心，抽 2~6 個詞，保留完整詞（例：「流浪動物」不要切成「流浪」+「動物」）\n"
        "  ✗ 以下類型的詞永遠不抽，不論出現在哪裡：\n"
        "    - 問句語氣詞：相關計畫、有關計畫、哪些計畫、計畫有哪些\n"
        "    - 泛稱：USR計畫、USR相關、大學計畫、社會實踐計畫\n"
        "    - 動作主體泛稱：計畫團隊、執行團隊、師生團隊、計畫人員\n"
        "    - 動詞/介係詞：推動、執行、進行、透過、結合、針對\n"
        "    - 單獨出現的「計畫」「學校」「大學」「哪些」「相關」「人員」\n"
        "extended：針對 keywords 補充 3~8 個繁體中文同義詞或密切相關詞（供全文搜尋擴充，不可與 keywords 重複）\n"
        "  例：keywords=[\"農業\"] → extended=[\"食農教育\",\"農村\",\"農產品\",\"農業加值\",\"有機農業\"]\n"
        "  例：keywords=[\"KPI\"] → extended=[\"績效指標\",\"量化成果\",\"達成率\",\"成效指標\",\"執行成果\"]\n"
        "intent（選一）：\n"
        "  list    → 問題的答案是一份計畫或學校的清單。判斷依據：問句裡「哪些/有哪些/列出」的對象是**計畫或學校**。\n"
        "           例：「有哪些計畫與淨零碳排相關」「哪些學校做偏鄉教育」「列出高齡照護計畫」→ list\n"
        "  explain → 其他所有問法：問做法/策略/如何/成效/概念，或「哪些」的對象不是計畫/學校。\n"
        "           例：「如何建立數位典藏」「應注意哪些倫理問題」「這個計畫的成效如何」→ explain\n"
        "  location → 詢問某計畫的場域在哪裡（「這個計畫的場域在哪」「場域在哪個縣市」；注意：若問「哪些計畫在某地」仍選 list）\n"
        "  compare  → 比較不同計畫或學校之間的差異\n"
        "  detail   → 詢問某個特定計畫或學校的詳細內容\n"
        "district：若問題明確指定台灣某個鄉鎮區作為場域目標，填入該地名（不含區/鄉/鎮後綴），否則填空字串\n"
        "  例：「桃園中壢的計畫」→ \"中壢\"；「台北信義區場域」→ \"信義\"；「信義原則相關計畫」→ \"\"\n"
        "ask_location：true/false，問題是否在詢問某計畫或學校的執行場域、實踐地點、在哪裡執行等地點資訊\n"
        "  true 範例：「執行場域」「場域在哪」「在哪裡執行」「計畫地點」「實踐場域有哪些」「在哪個縣市執行」\n"
        "  false 範例：「有哪些計畫」「計畫成效」「執行策略」「有多少件」\n\n"
        "agency_pairs：若問題中出現台灣政府機關名稱（含舊名、新名、縮寫、全稱），請列出該機關在問題中的寫法與對應的另一個常用名稱，格式為 [[\"問題中的寫法\",\"對應名稱\"]]。\n"
        "  例：「林務局」→ [[\"林務局\",\"林業及自然保育署\"]]；「農委會」→ [[\"農委會\",\"農業部\"]]；「教育部體育署」→ [[\"教育部體育署\",\"體育署\"]]\n"
        "  若問題沒有機關名稱，填 []\n\n"
        f"查詢：{q}"
    )
    try:
        resp = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_HMParse(content=prompt)])
        _raw = resp.content
        if isinstance(_raw, list):
            _raw = " ".join(b.get("text", "") for b in _raw if isinstance(b, dict) and b.get("type") == "text")
        m = re.search(r'\{.*?\}', _raw, re.DOTALL)
        if not m:
            print(f"[LLM-PARSE] regex 無法提取 JSON，原始輸出：{_raw[:200]!r}")
        if m:
            d = json.loads(m.group())
            kws = [str(k).strip() for k in d.get("keywords", []) if k and str(k).strip()]
            kws_set = set(kws)
            extended = [str(k).strip() for k in d.get("extended", [])
                        if k and str(k).strip() and str(k).strip() not in kws_set]
            intent = str(d.get("intent", "explain")).strip().lower()
            if intent not in ("list", "explain", "location", "compare", "detail"):
                intent = "explain"
            district = _DIST_STRIP_RE.sub('', str(d.get("district", "")).strip())
            ask_location = bool(d.get("ask_location", False))
            agency_pairs = [(str(a[0]).strip(), str(a[1]).strip())
                            for a in d.get("agency_pairs", [])
                            if isinstance(a, list) and len(a) == 2 and a[0] and a[1]]
            print(f"[LLM-PARSE] keywords={kws} extended={extended} intent={intent} district={district!r} ask_location={ask_location} agency_pairs={agency_pairs}")
            return kws, extended, intent, district, ask_location, agency_pairs
    except Exception as e:
        print(f"[LLM-PARSE] 失敗，退回 jieba：{e}")
    _fallback_intent = "list" if _LIST_INTENT_RE.search(q) else "explain"
    _fallback_loc = bool(_LOCATION_INTENT_RE.search(q))
    return _extract_query_terms(q), [], _fallback_intent, "", _fallback_loc, []





SUGGEST_PROMPT = """根據以下 USR 計畫書問答，生成 3 個使用者可能想繼續追問的問題。
要求：具體、繁體中文、每題 25 字以內，圍繞原始問題的延伸或深化方向。
只輸出 JSON 陣列，不要任何其他文字。
範例：["這些計畫的具體成效如何評估？", "有哪些相關學校也在推動類似主題？", "這個領域的未來發展趨勢為何？"]

原始問題：{question}
回答摘要：{answer}"""


def _generate_hl_terms(question: str, answer: str) -> list[str]:
    """從回答中讓 LLM 提取應標記的相關關鍵詞。"""
    from langchain_core.messages import HumanMessage as _HMHl
    try:
        prompt = (
            f"根據以下問題與回答，列出8~12個回答中最重要、值得標記強調的繁體中文關鍵詞或專有名詞。"
            f"包含：核心概念詞、同義詞、重要專業術語。每行一個詞，不要編號或解釋。\n\n"
            f"問題：{question}\n\n回答摘要：{answer[:800]}"
        )
        resp = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_HMHl(content=prompt)])
        text = _normalize_content(resp.content).strip()
        return [t.strip() for t in text.split('\n') if 2 <= len(t.strip()) <= 15][:15]
    except Exception as e:
        print(f"[HL_TERMS] LLM 呼叫失敗: {e}")
        return []


def _generate_suggestions(question: str, answer: str) -> list[str]:
    print(f"[SUGGEST] 開始生成，問題：{question[:30]!r}，答案長度：{len(answer)}")
    try:
        from langchain_core.messages import HumanMessage
        prompt = SUGGEST_PROMPT.format(question=question, answer=answer[:600])
        res = llm_fast.bind(temperature=0.4, thinking_budget=0).invoke([HumanMessage(content=prompt)])
        try:
            _um = getattr(res, 'usage_metadata', None) or {}
            _log_api_cost("gemini", "suggest", _LLM_FAST_MODEL_NAME, _um.get('input_tokens', 0), _um.get('output_tokens', 0))
        except Exception:
            pass
        text = _normalize_content(res.content).strip()
        print(f"[SUGGEST] LLM 原始回傳：{text[:200]!r}")
        m = re.search(r'\[.*?\]', text, re.DOTALL)
        if m:
            items = json.loads(m.group())
            result = [s for s in items if isinstance(s, str)][:3]
            print(f"[SUGGEST] 成功生成 {len(result)} 個建議")
            return result
        print("[SUGGEST] 找不到 JSON 陣列")
    except Exception as e:
        print(f"[SUGGEST] 生成失敗：{e}")
    return []


@app.route("/api/suggest", methods=["POST"])
def api_suggest():
    data = request.get_json(force=True, silent=True) or {}
    question = (data.get("question") or "").strip()
    answer   = (data.get("answer") or "").strip()
    print(f"[SUGGEST API] 收到請求：{question[:40]!r}")
    if not question:
        return jsonify({"questions": []})
    suggestions = _generate_suggestions(question, answer)
    print(f"[SUGGEST API] 回傳 {len(suggestions)} 個建議")
    return jsonify({"questions": suggestions})


_PERSONNEL_RE = re.compile(
    r'人員|成員|團隊|師資|主任|執行秘書|計畫主持|共同主持|協同主持|老師|教授|誰|姓名|人名'
)

_LIST_INTENT_RE  = re.compile(
    r'哪些|有哪|哪幾|列出'
    r'|所有.{0,6}(?:學校|大學|院校|計畫|計画)'
    r'|全部.{0,4}(?:學校|大學|院校|計畫)'
)
# 核心規則：「哪些計畫/學校」= 列舉型；其他（如何/哪些[非計畫]）= 概念型
_LIST_CONCEPT_RE = re.compile(
    r'(?:如何|怎麼|怎樣)'  # 「如何/怎麼」→ 概念型
    r'|(?:哪些|有哪些)(?!.{0,10}(?:計畫|計画|學校|大學|院校|大專))'  # 「哪些」後沒接計畫/學校 → 概念型
)
_QUESTION_WORDS  = {"哪些", "有哪", "哪幾", "什麼", "怎麼", "如何", "是否", "有沒有",
                    "請問", "告訴我", "介紹", "說明", "哪個", "哪裡", "為何", "為什麼",
                    "幾個", "幾間", "多少", "列出", "有關", "相關", "跟", "和", "與"}

# ── 學校縣市對照表 ──
_SCHOOL_COUNTY: dict[str, str] = {
    # 台北
    '大同大學': '台北', '中國文化大學': '台北', '中國科技大學': '台北',
    '東吳大學': '台北', '馬偕醫護管理專科學校': '台北', '台北海洋科技大學': '台北',
    '國立臺北科技大學': '台北', '國立臺北護理健康大學': '台北',
    '國立臺灣大學': '台北', '國立臺灣科技大學': '台北', '國立臺灣師範大學': '台北',
    '國立陽明交通大學': '台北', '銘傳大學': '台北', '德明財經科技大學': '台北',
    '臺北市立大學': '台北', '臺北醫學大學': '台北', '實踐大學': '台北',
    # 新北
    '明志科技大學': '新北', '東南科技大學': '新北', '法鼓文理學院': '新北',
    '致理科技大學': '新北', '耕莘健康管理專科學校': '新北', '馬偕醫學大學': '新北',
    '國立臺北大學': '新北', '亞東科技大學': '新北', '淡江大學': '新北',
    '華梵大學': '新北', '輔仁大學': '新北',
    # 基隆
    '國立臺灣海洋大學': '基隆', '經國管理學院': '基隆', '德育護理健康學院': '基隆',
    # 桃園
    '長庚大學': '桃園', '長庚科技大學': '桃園', '健行科技大學': '桃園',
    '國立中央大學': '桃園', '元智大學': '桃園', '中原大學': '桃園',
    '開南大學': '桃園', '龍華科技大學': '桃園', '敏實科技大學': '桃園',
    '萬能科技大學': '桃園',
    # 新竹
    '中華大學': '新竹', '明新科技大學': '新竹', '元培醫事科技大學': '新竹',
    '玄奘大學': '新竹', '國立清華大學': '新竹',
    # 苗栗
    '育達科技大學': '苗栗', '國立聯合大學': '苗栗',
    # 宜蘭
    '國立宜蘭大學': '宜蘭', '佛光大學': '宜蘭',
    # 台中
    '中臺科技大學': '台中', '中國醫藥大學': '台中', '弘光科技大學': '台中',
    '東海大學': '台中', '逢甲大學': '台中', '朝陽科技大學': '台中',
    '靜宜大學': '台中', '嶺東科技大學': '台中', '亞洲大學': '台中',
    '僑光科技大學': '台中', '國立中興大學': '台中', '國立勤益科技大學': '台中',
    '國立臺中科技大學': '台中', '國立臺中教育大學': '台中',
    # 彰化
    '大葉大學': '彰化', '建國科技大學': '彰化', '國立彰化師範大學': '彰化',
    # 南投
    '南開科技大學': '南投', '國立暨南國際大學': '南投',
    # 雲林
    '國立虎尾科技大學': '雲林', '國立雲林科技大學': '雲林',
    # 嘉義
    '南華大學': '嘉義', '國立中正大學': '嘉義', '國立嘉義大學': '嘉義',
    # 台南
    '中華醫事科技大學': '台南', '中信科技大學': '台南', '台南應用科技大學': '台南',
    '長榮大學': '台南', '南臺科技大學': '台南', '國立成功大學': '台南',
    '國立臺南大學': '台南', '國立臺南藝術大學': '台南', '崑山科技大學': '台南',
    '嘉南藥理大學': '台南',
    # 高雄
    '文藻外語大學': '高雄', '正修科技大學': '高雄', '高雄醫學大學': '高雄',
    '國立中山大學': '高雄', '國立高雄大學': '高雄', '國立高雄科技大學': '高雄',
    '國立高雄師範大學': '高雄', '國立高雄餐旅大學': '高雄', '樹德科技大學': '高雄',
    '義守大學': '高雄', '輔英科技大學': '高雄',
    # 屏東
    '大仁科技大學': '屏東', '美和科技大學': '屏東',
    '國立屏東大學': '屏東', '國立屏東科技大學': '屏東',
    # 花蓮
    '國立東華大學': '花蓮', '慈濟大學': '花蓮',
    # 台東
    '國立臺東大學': '台東',
    # 離島
    '國立金門大學': '金門', '國立澎湖科技大學': '澎湖',
}

# 大區域 / 縣市群縮寫 → 縣市集合
_REGION_TO_COUNTIES: dict[str, list[str]] = {
    '北部':   ['台北', '新北', '基隆', '桃園', '新竹', '苗栗', '宜蘭'],
    '北台灣': ['台北', '新北', '基隆', '桃園', '新竹', '苗栗', '宜蘭'],
    '北臺灣': ['台北', '新北', '基隆', '桃園', '新竹', '苗栗', '宜蘭'],
    '中部':   ['台中', '彰化', '南投', '雲林', '苗栗'],
    '中台灣': ['台中', '彰化', '南投', '雲林', '苗栗'],
    '中臺灣': ['台中', '彰化', '南投', '雲林', '苗栗'],
    '南部':   ['嘉義', '台南', '高雄', '屏東'],
    '南台灣': ['嘉義', '台南', '高雄', '屏東'],
    '南臺灣': ['嘉義', '台南', '高雄', '屏東'],
    '東部':   ['花蓮', '台東', '宜蘭'],
    '東台灣': ['花蓮', '台東', '宜蘭'],
    '東臺灣': ['花蓮', '台東', '宜蘭'],
    '離島':   ['金門', '澎湖', '馬祖'],
    # 常見縣市群縮寫
    '北北基': ['台北', '新北', '基隆'],
    '北北基金馬': ['台北', '新北', '基隆', '金門', '馬祖'],
    '桃竹苗': ['桃園', '新竹', '苗栗'],
    '中彰投': ['台中', '彰化', '南投'],
    '雲嘉南': ['雲林', '嘉義', '台南'],
    '雲嘉':   ['雲林', '嘉義'],
    '高屏':   ['高雄', '屏東'],
    '高屏澎東': ['高雄', '屏東', '澎湖', '台東'],
    '南高屏': ['台南', '高雄', '屏東'],
    '宜花東': ['宜蘭', '花蓮', '台東'],
    '宜花':   ['宜蘭', '花蓮'],
    '花東':   ['花蓮', '台東'],
    '桃竹苗宜花': ['桃園', '新竹', '苗栗', '宜蘭', '花蓮'],
    '桃竹宜花':  ['桃園', '新竹', '宜蘭', '花蓮'],
}

# 個別縣市關鍵字 → 縣市名稱
_COUNTY_KEYWORDS: dict[str, str] = {
    '台北': '台北', '臺北': '台北', '新北': '新北', '基隆': '基隆',
    '桃園': '桃園', '新竹': '新竹', '苗栗': '苗栗', '宜蘭': '宜蘭',
    '台中': '台中', '臺中': '台中', '彰化': '彰化', '南投': '南投', '雲林': '雲林',
    '嘉義': '嘉義', '台南': '台南', '臺南': '台南',
    '高雄': '高雄', '屏東': '屏東',
    '花蓮': '花蓮', '台東': '台東', '臺東': '台東',
    '金門': '金門', '澎湖': '澎湖', '馬祖': '馬祖',
    '國外': '國外', '海外': '國外', '境外': '國外', '國際場域': '國外',
}

def _get_school_county(school_name: str) -> str:
    if school_name in _SCHOOL_COUNTY:
        return _SCHOOL_COUNTY[school_name]
    for k, v in _SCHOOL_COUNTY.items():
        if k in school_name or school_name in k:
            return v
    return ''

# 縣市名後若接這些字，表示縣市詞是機構名的一部分（如「台南大學」）而非地名
_SCHOOL_FOLLOW_BIGRAMS = frozenset([
    "大學", "科技", "師範", "醫學", "護理", "應用", "藝術", "商業", "市立", "縣立",
    "教育", "體育", "工業", "農業", "海洋", "航空", "交通", "建築", "設計", "法律",
    "政治", "音樂", "美術", "管理", "健康", "資訊", "商科", "學院",
])

def _detect_question_counties(q: str) -> set[str]:
    """從問題偵測地區，回傳縣市集合；空集合表示不過濾。"""
    counties: set[str] = set()
    # 先偵測縣市群縮寫（長的先，避免「宜花」被「宜蘭」吃掉）
    for abbrev in sorted(_REGION_TO_COUNTIES, key=len, reverse=True):
        if abbrev in q:
            counties.update(_REGION_TO_COUNTIES[abbrev])
    # 再偵測個別縣市名稱；若縣市詞後接機構名後綴則跳過（避免「台南大學」→台南）
    for kw, county in _COUNTY_KEYWORDS.items():
        start = 0
        while True:
            idx = q.find(kw, start)
            if idx == -1:
                break
            end = idx + len(kw)
            if q[end:end + 2] not in _SCHOOL_FOLLOW_BIGRAMS:
                counties.add(county)
                break
            start = idx + 1
    return counties

_EVAL_RE = re.compile(
    # A-1 「最」字系列：明確排名意圖
    r'最(?:好|棒|佳|優|優秀|值得|推薦|有效|成功|傑出|具代表|有特色|突出|厲害|強大|重要)'
    r'|哪(?:個|間|所|家|些).{0,8}(?:最|比較好|更好|較好|第一)'
    r'|(?:最好|最佳|最優|最強)的.{0,6}(?:計畫|學校|大學|做法|方案|案例)'
    r'|排名|排行|第一名|冠軍|名次|勝出|較優|更優'
    r'|誰做得比較好|哪個比較好|哪個更好|哪個較好|哪間做得好'
    # A-2 「哪些學校有 + 主觀品質形容詞」（擴大結尾範圍）
    r'|哪.{0,12}(?:完整|完善|健全|完備|齊全|周全|良好|優良|成熟|豐富|積極|全面|深入|扎實|紮實|有效|到位|顯著|實質|具體|落實|真正)(?:的|之).{0,20}'
    # B 成效/影響力判斷
    r'|成效(?:最好|最佳|較好|顯著|卓越|良好)'
    r'|影響力(?:最大|較大|顯著|深遠)'
    r'|哪些(?!.{0,8}(?:策略|方法|做法|途徑|方式|方案|措施|手段|作法)).{0,10}(?:真正|實質|具體|有效).{0,10}(?:落實|推動|執行|影響|改變|幫助)'
    r'|有(?:顯著|實質|具體|真實)(?:成效|影響|改變|貢獻)'
    # C 有沒有/是否有 + 主觀詞
    r'|(?:有沒有|是否有|有無).{0,5}(?:完整|完善|健全|良好|優良|有效|顯著|實質|具體)'
    r'|(?:有沒有|是否有|有無).{0,20}(?:機制|制度|配套|支持|規劃)'
    # D 做得好/做得不錯
    r'|做得(?:好|不錯|較好|很好|優秀|出色|紮實|到位)'
    r'|哪.{0,10}做得(?:比較好|更好|較好|不錯|好)'
    r'|在.{2,15}(?:做得好|表現好|表現佳|做得不錯|做得出色)'
    # E 主觀品質形容詞直接觸發
    r'|(?:好的|完善的|理想的|優質的|良好的|完整的)'
)

_CLARIFY_SYSTEM_PROMPT = """你是 USR 計畫搜尋助理。使用者的問題含有主觀評量詞，請先釐清標準再搜尋。

【輸出格式範例】（嚴格照此格式，不得新增任何其他段落）

題目：「哪些學校有完整的教師升等制度」
---
要評估「完整」的教師升等制度，需先確認您重視的面向：

• 多元升等管道：是否納入教學實務或 USR 社會實踐型升等
• 激勵配套：是否有減授時數或彈性薪資加給
• 職涯保障：是否設有專案教師轉專任的明確機制

請選擇您最在意的角度，我將為您搜尋相關案例。
---

規則：
- 第一行：一句話說明為何需要釐清（針對該問題的主題）
- 列出 2～3 個具體角度
- 最後一行：邀請選擇
- 禁止輸出通用原則、背景說明、一般知識等內容
- 只輸出一個段落結構，不得分成兩部分"""


def _generate_clarify_msg(question: str) -> str:
    """根據問題內容動態生成針對性的澄清訊息。"""
    from langchain_core.messages import HumanMessage as _HMClarify
    try:
        prompt = f"{_CLARIFY_SYSTEM_PROMPT}\n\n問題：{question}"
        print(f"[CLARIFY] 呼叫 LLM 生成澄清訊息，問題：{question[:50]}")
        resp = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_HMClarify(content=prompt)])
        result = _normalize_content(resp.content).strip()
        print(f"[CLARIFY] LLM 回傳：{result[:80]}")
        return result
    except Exception as e:
        print(f"[CLARIFY] LLM 呼叫失敗: {e}")
        return "您的問題涉及主觀判斷，請描述您希望依據哪些面向評估，我就能針對您的標準為您做出分析！"


def _is_evaluation_question(question: str) -> bool:
    return bool(_EVAL_RE.search(question))


def _build_known_schools() -> list[str]:
    """從 label_index.json 抓學校 key，確保與系統其他索引一致。
    fallback 至 md 檔名 regex（label_index 不存在時）。"""
    _school_suffixes = ('大學', '學院', '科大', '學校', '醫學院')
    schools: set[str] = set()
    try:
        import json as _json
        _lbl_path = Path(__file__).parent / "114_output" / "label_index.json"
        if _lbl_path.exists():
            _lbl_data = _json.loads(_lbl_path.read_text(encoding="utf-8"))
            for _yr_data in _lbl_data.values():
                for _k in _yr_data:
                    if any(_k.endswith(s) for s in _school_suffixes):
                        schools.add(_k)
    except Exception:
        pass
    if not schools:
        _name_re = re.compile(r'^([一-鿿]{3,12}(?:大學|學院|科大))')
        for f in MD_DIR.glob("*.md"):
            m = _name_re.match(f.name)
            if m:
                schools.add(m.group(1))
    return sorted(schools, key=len, reverse=True)

_KNOWN_SCHOOLS: list[str] = _build_known_schools()


def _build_plan_name_index() -> dict[str, str]:
    """從 location_index 建立計畫名稱 → plan_key（學校：計畫名）的查找表。"""
    try:
        loc = _location_index.get("114", {}).get("plans", {})
        result = {}
        for plan_key in loc:
            if '：' in plan_key:
                _, plan_name = plan_key.split('：', 1)
                if len(plan_name) >= 6:
                    result[plan_name] = plan_key
        return result
    except Exception:
        return {}

_PLAN_NAME_INDEX: dict[str, str] = {}  # 延遲初始化（location_index 啟動後才建）


def _extract_plan(question: str, school_hint: str | None = None) -> tuple[str | None, str | None]:
    """從問題偵測計畫名稱，回傳 (school, plan_key)。
    1. 完整計畫名稱比對
    2. 任意學校 8-char 子串比對
    3. 若傳入 school_hint，在該學校的計畫裡做 4-char 比對
    """
    global _PLAN_NAME_INDEX
    if not _PLAN_NAME_INDEX:
        _PLAN_NAME_INDEX = _build_plan_name_index()
    # 完整計畫名稱出現在問題中
    for plan_name, plan_key in _PLAN_NAME_INDEX.items():
        if plan_name in question:
            school = plan_key.split('：', 1)[0]
            print(f"[PLAN-DETECT] 完整命中：{plan_key}")
            return school, plan_key
    # 部分比對：問題含計畫名稱的 8 字元子串
    for plan_name, plan_key in _PLAN_NAME_INDEX.items():
        if len(plan_name) < 8:
            continue
        for i in range(len(plan_name) - 7):
            chunk = plan_name[i:i+8]
            if chunk in question:
                school = plan_key.split('：', 1)[0]
                print(f"[PLAN-DETECT] 部分命中（{chunk}）：{plan_key}")
                return school, plan_key
    # 4-char 比對：僅限已偵測到的學校，降低誤判風險
    if school_hint:
        for plan_name, plan_key in _PLAN_NAME_INDEX.items():
            if not plan_key.startswith(school_hint + '：'):
                continue
            if len(plan_name) < 4:
                continue
            for i in range(len(plan_name) - 3):
                chunk = plan_name[i:i+4]
                if chunk in question:
                    print(f"[PLAN-DETECT] 短字串命中（{chunk}，school={school_hint}）：{plan_key}")
                    return school_hint, plan_key
    return None, None


_SCHOOL_PREFIX_RE = re.compile(r'^(國立|私立|財團法人)')

def _extract_school(text: str) -> str | None:
    """從問題中提取學校名稱（與已知學校清單比對，避免 regex greedy 誤抓前綴詞）。"""
    for school in _KNOWN_SCHOOLS:
        if school in text:
            return school
    # 部分比對：去掉「國立／私立」前綴後再試（如「中山大學」→「國立中山大學」）
    for school in _KNOWN_SCHOOLS:
        short = _SCHOOL_PREFIX_RE.sub('', school)
        if len(short) >= 3 and short in text:
            return school
    return None


def _school_filter_docs(docs, entry: str, k: int, strict: bool = False):
    """過濾含學校名稱（及計畫名前綴）的 chunk。
    entry 可以是 '學校名' 或 '學校名：計畫名' 格式。
    strict=True：找不到回傳 []，避免 per-plan 列舉時貼上其他學校的內容。
    strict=False（預設）：找不到退回 docs[:k]，適合單校查詢。
    """
    parts = entry.split('：', 1)
    school = parts[0]
    plan_prefix = parts[1][:8] if len(parts) > 1 else ""
    src = lambda d: d.metadata.get("source", "")
    if plan_prefix:
        filtered = [d for d in docs if school in src(d) and plan_prefix in src(d)]
        if not filtered:  # plan 前綴比對失敗則退回學校名比對
            filtered = [d for d in docs if school in src(d)]
    else:
        filtered = [d for d in docs if school in src(d)]
    return filtered[:k] if filtered else ([] if strict else docs[:k])


def _extract_role_term(question: str) -> str | None:
    """從人員查詢中提取角色/職稱關鍵詞，例如「原住民資源中心人員」→「原住民資源中心」。"""
    # 擷取「為X人員/X主任/X中心/X職稱」等後半部分作為角色詞
    m = re.search(r'[為是]([一-鿿A-Za-z0-9]{4,20}?)(?:人員|成員|主任|秘書|教授|老師)?$', question.strip())
    if m:
        return m.group(1).strip()
    # 退回：取問題中最長的非問句 CJK 詞組
    tokens = re.findall(r'[一-鿿]{4,}', question)
    if tokens:
        return max(tokens, key=len)
    return None


def _extract_keywords(question: str) -> str | None:
    """去除疑問詞，留下實詞作為第二輪搜尋 query；若與原問題差異不大則回傳 None。"""
    q = question
    for w in sorted(_QUESTION_WORDS, key=len, reverse=True):
        q = q.replace(w, " ")
    tokens = re.findall(r'[A-Za-z0-9]+|[一-鿿]{2,}', q)
    kw = " ".join(t for t in tokens if len(t) >= 2)
    return kw.strip() if kw.strip() and kw.strip() != question.strip() else None


def _merge_docs(docs1: list, docs2: list) -> list:
    """合併兩輪結果；docs1 優先，docs2 補充未出現的 chunk。"""
    seen: set[tuple] = set()
    result = []
    for doc in docs1 + docs2:
        key = (doc.metadata.get("source", ""), doc.metadata.get("page", 0))
        if key not in seen:
            seen.add(key)
            result.append(doc)
    return result


def _dedup_by_school(docs, k: int):
    """每間學校只保留最相關的一個 chunk，最多取 k 間學校。"""
    seen: set[str] = set()
    result = []
    for doc in docs:
        src = Path(doc.metadata.get("source", "")).name
        school_key = src.split("_")[0]
        if school_key not in seen:
            seen.add(school_key)
            result.append(doc)
            if len(result) >= k:
                break
    return result


def tool_search_rag(query: str, k: int = 5, year: str = "114"):
    """回傳 (觀察文字, sources列表)"""
    _ensure_year_loaded(year)
    _vs = vectorstores.get(year, vectorstores.get("114"))
    print(f"[TOOL] 搜尋（{year}年）：{query[:60]}  vectorstore={'OK' if _vs else 'None'}")
    vec = embeddings.embed_query(query)
    print(f"[TOOL] embed 完成，vec長度={len(vec)}")
    school = _extract_school(query)
    _list  = bool(_LIST_INTENT_RE.search(query)) and not school
    fetch_k = k * 5 if school else (k * 3 if _list else k)
    docs = _vs.similarity_search_by_vector(vec, k=fetch_k)
    if school:
        docs = _school_filter_docs(docs, school, k)
        print(f"[TOOL] 學校過濾「{school}」→ {len(docs)} 筆")
    elif _list:
        docs = _dedup_by_school(docs, k)
        print(f"[TOOL] 列舉去重 → {len(docs)} 間學校")
    print(f"[TOOL] FAISS 找到 {len(docs)} 筆")
    if not docs:
        return "查無相關資料", []
    results = []
    sources = []
    seen = set()
    for i, doc in enumerate(docs):
        src = Path(doc.metadata.get("source", "")).name
        page = doc.metadata.get("page", 0) + 1
        results.append(f"[{i+1}] {src} 第{page}頁\n{doc.page_content[:400]}")
        if (src, page) not in seen:
            seen.add((src, page))
            sources.append({"source": src, "page": page})
    return "\n\n---\n\n".join(results), sources


def _sanitize_prompt_input(text: str) -> str:
    """移除控制字元，防止 prompt injection 透過不可見字元操控 LLM。"""
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

def _normalize_content(content):
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return content


@app.route("/subagent", methods=["POST"])
def subagent_ask():
    if SITE_PASSWORD and not session.get("authenticated"):
        return jsonify({"error": "請先登入。"}), 401

    data = request.get_json(silent=True) or {}
    year = (data.get("year") or "114").strip()
    if year not in ("113", "114"):
        year = "114"
    _ensure_year_loaded(year)
    vs = vectorstores.get(year) or vectorstores.get("114")

    if vs is None:
        return jsonify({"error": "索引尚未建立。"}), 503

    question = (data.get("question") or "").strip()
    original_question = (data.get("original_question") or "").strip()
    skip_eval = bool(original_question)
    if original_question:
        question = f"{original_question}（請依以下標準評估：{question}）"
    if not question:
        return jsonify({"error": "請輸入問題。"}), 400
    if len(question) > 500:
        return jsonify({"error": "問題不得超過 500 字。"}), 400
    user_type = (data.get("user_type") or "applicant").strip()
    if user_type not in ("applicant", "reviewer"):
        user_type = "applicant"
    reviewer_subtype = (data.get("reviewer_subtype") or "written").strip()
    if reviewer_subtype not in ("onsite", "written"):
        reviewer_subtype = "written"

    def generate():
        import re
        from langchain_core.messages import HumanMessage

        try:
            t_start = time.perf_counter()

            # ✦ 主觀評量問題攔截
            if not skip_eval and _is_evaluation_question(question):
                _clarify_msg = _generate_clarify_msg(question)
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _clarify_msg}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t_start) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'clarify', 'original_question': question}, ensure_ascii=False)}\n\n"
                return

            # ── 計畫類型短路（優先於 qa_custom）──
            _pt_ctx = _try_plan_type_answer(question, year=year)
            if _pt_ctx:
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': _pt_ctx}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t_start) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'plan_type_direct'})}\n\n"
                return

            # ── 結構化 QA 短路 ──
            structured_ctx = try_structured_answer(question, year=year)
            if structured_ctx:
                yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'chunk', 'text': structured_ctx}, ensure_ascii=False)}\n\n"
                total_ms = round((time.perf_counter() - t_start) * 1000)
                yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms}, 'mode': 'structured'})}\n\n"
                return

            yield f"data: {json.dumps({'type': 'status', 'text': '🔍 分析問題，規劃 subagent 搜尋策略...'}, ensure_ascii=False)}\n\n"

            # ── 步驟 1：規劃搜尋詞（背景執行緒 + keepalive，應對 Gemini 思考階段）──
            plan_q = _queue.Queue()
            _plan_prompt = REVIEWER_PLAN_PROMPT if user_type == "reviewer" else AGENT_PLAN_PROMPT
            _plan_msg = HumanMessage(content=_plan_prompt.format(question=question))
            def _plan_worker():
                try:
                    res = llm_fast.bind(temperature=0, thinking_budget=0).invoke([_plan_msg])
                    plan_q.put(('done', _normalize_content(res.content).strip()))
                except Exception as exc:
                    plan_q.put(('error', str(exc)))
            threading.Thread(target=_plan_worker, daemon=True).start()

            plan_text = ""
            while True:
                try:
                    kind, payload = plan_q.get(timeout=5)
                    if kind == 'done':
                        plan_text = payload
                    break
                except _queue.Empty:
                    yield f"data: {json.dumps({'type': 'keepalive'})}\n\n"

            try:
                m = re.search(r'\[.*?\]', plan_text, re.DOTALL)
                queries = json.loads(m.group()) if m else [question]
                if not isinstance(queries, list) or not queries:
                    queries = [question]
                queries = [str(q) for q in queries[:4]]
            except Exception as e:
                print(f"[SUBAGENT] 規劃失敗：{e}")
                queries = [question]

            n = len(queries)
            yield f"data: {json.dumps({'type': 'status', 'text': f'⚡ 並行啟動 {n} 個 subagent 搜尋...'}, ensure_ascii=False)}\n\n"

            # ── 步驟 2：並行執行各 subagent ──
            from concurrent.futures import ThreadPoolExecutor, as_completed

            results_map = {}   # index -> (obs, srcs)
            t_search_start = time.perf_counter()

            def _run_subagent(idx_query):
                idx, query = idx_query
                try:
                    obs, srcs = tool_search_rag(query, k=10, year=year)
                    return idx, query, obs, srcs
                except Exception as e:
                    print(f"[SUBAGENT] subagent {idx+1} 失敗：{e}")
                    return idx, query, "查無結果", []

            with ThreadPoolExecutor(max_workers=n) as executor:
                futures = {executor.submit(_run_subagent, (i, q)): i for i, q in enumerate(queries)}
                for future in as_completed(futures):
                    idx, query, obs, srcs = future.result()
                    results_map[idx] = (query, obs, srcs)
                    yield f"data: {json.dumps({'type': 'step', 'step': idx+1, 'preview': query[:70]}, ensure_ascii=False)}\n\n"

            # 依原始順序合併結果
            all_context = []
            all_sources = []
            seen_sources = set()
            for idx in sorted(results_map):
                query, obs, srcs = results_map[idx]
                all_context.append(f"【Subagent {idx+1}：{query}】\n{obs}")
                for s in srcs:
                    key = (s["source"], s["page"])
                    if key not in seen_sources:
                        seen_sources.add(key)
                        all_sources.append(s)

            t_search_ms = round((time.perf_counter() - t_search_start) * 1000)

            # ── 委員模式：從 subagent 結果提取計畫類型，追加同儕比較 ──
            if user_type == "reviewer":
                _school_sa = _extract_school(question)
                if _school_sa:
                    _plan_type_sa = None
                    for idx in sorted(results_map):
                        _, obs, _ = results_map[idx]
                        m = _PLAN_TYPE_RE.search(obs)
                        if m:
                            _plan_type_sa = m.group(1)
                            break
                    if _plan_type_sa:
                        peer_vec = embeddings.embed_query(_plan_type_sa)
                        peer_raw = vs.similarity_search_by_vector(peer_vec, k=TOP_K * 5)
                        peer_docs = [d for d in peer_raw
                                     if _school_sa not in d.metadata.get("source", "")]
                        peer_docs = _dedup_by_school(peer_docs, k=3)
                        print(f"[SUBAGENT] 委員同儕「{_plan_type_sa}」→ {len(peer_docs)} 所學校")
                        if peer_docs:
                            peer_ctx = "\n\n".join(_sanitize_chunk(_clean_plan_code(d.page_content)) for d in peer_docs)
                            all_context.append(f"【同類型計畫參考（{_plan_type_sa}）】\n{peer_ctx}")

            yield f"data: {json.dumps({'type': 'sources', 'sources': all_sources}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'status', 'text': '🧠 整合所有 subagent 結果，生成回答...'}, ensure_ascii=False)}\n\n"

            # ── 步驟 3：背景執行緒串流（每 5s 發 keepalive，應對 Gemini 思考階段）──
            context = "\n\n".join(all_context)
            if len(context) > 20000:
                cut = context[:20000].rfind("\n\n")
                context = context[:cut if cut > 10000 else 20000] + "\n\n...(資料已截斷)"
            if user_type == "reviewer":
                _answer_tmpl = REVIEWER_ANSWER_ONSITE if reviewer_subtype == "onsite" else REVIEWER_ANSWER_WRITTEN
            else:
                _answer_tmpl = APPLICANT_ANSWER_PROMPT
            _agent_history_str = ""
            if history and use_context:
                _recent = history[-2:]
                _lines = []
                for _h in _recent:
                    _lines.append(f"使用者：{_h['q']}")
                    _lines.append(f"助理：{_h['a'][:1500]}")
                _agent_history_str = "\n【前次對話參考】\n" + "\n".join(_lines) + "\n"
            prompt_msg = HumanMessage(content=_answer_tmpl.format(
                question=question, context=context or "查無相關資料",
                chat_history=_agent_history_str
            ))

            cq = _queue.Queue()

            def _stream_worker():
                try:
                    for chunk in llm.stream([prompt_msg]):
                        text = _normalize_content(chunk.content)
                        if text:
                            cq.put(('chunk', text))
                    cq.put(('done', None))
                except Exception as exc:
                    cq.put(('error', str(exc)))

            threading.Thread(target=_stream_worker, daemon=True).start()

            answer_started = False
            answer_parts_sa = []
            while True:
                try:
                    kind, payload = cq.get(timeout=5)
                    if kind == 'chunk':
                        answer_started = True
                        answer_parts_sa.append(payload)
                        yield f"data: {json.dumps({'type': 'chunk', 'text': payload}, ensure_ascii=False)}\n\n"
                    elif kind == 'done':
                        break
                    else:
                        print(f"[SUBAGENT] 串流失敗：{payload}")
                        if not answer_started:
                            yield f"data: {json.dumps({'type': 'chunk', 'text': '分析過程發生錯誤，請重新提問。'}, ensure_ascii=False)}\n\n"
                        break
                except _queue.Empty:
                    yield f"data: {json.dumps({'type': 'keepalive'})}\n\n"  # Gemini 思考中，每 5s 保持連線

            if not answer_started:
                yield f"data: {json.dumps({'type': 'chunk', 'text': '抱歉，無法完成分析，請重新提問。'}, ensure_ascii=False)}\n\n"

            total_ms = round((time.perf_counter() - t_start) * 1000)
            yield f"data: {json.dumps({'type': 'done', 'timing': {'total_ms': total_ms, 'search_ms': t_search_ms, 'subagent_count': n}, 'mode': 'subagent'})}\n\n"
            if answer_parts_sa:
                suggestions = _generate_suggestions(question, "".join(answer_parts_sa))
                if suggestions:
                    yield f"data: {json.dumps({'type': 'suggested_questions', 'questions': suggestions}, ensure_ascii=False)}\n\n"

        except Exception as e:
            import traceback
            print(f"[ERROR] /subagent stream：{e}\n{traceback.format_exc()}")
            yield f"data: {json.dumps({'type': 'error', 'error': '查詢時發生錯誤，請稍後再試。'}, ensure_ascii=False)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/rebuild-index", methods=["POST"])
def rebuild_index():
    """重新建立索引（上傳新 PDF 後呼叫）。"""
    if not _is_admin():
        return jsonify({"error": "unauthorized"}), 403
    global vectorstores

    req_data = request.get_json(silent=True) or {}
    year = req_data.get("year", "114")
    if year not in ("113", "114"):
        year = "114"

    target_index_dir = INDEX_DIR if year == "114" else INDEX_DIR_113

    # 刪除舊索引
    for f in target_index_dir.glob("*"):
        f.unlink()

    try:
        vs = load_or_build_index(year)
        vectorstores[year] = vs
        return jsonify({"message": f"{year} 年索引重建完成。"})
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"[ERROR] /rebuild-index：{e}")
        return jsonify({"error": "索引重建失敗。"}), 500


_wiki_building = False


def _build_wiki_background():
    global _wiki_building
    try:
        from wiki_map_builder import build_wiki_graph
        from wiki_map_render import render_wiki_map
        G = build_wiki_graph()
        out = Path("static/wiki_map.html")
        out.parent.mkdir(exist_ok=True)
        render_wiki_map(G, output=out)
        print(f"[WIKI] 背景建立完成：{G.number_of_nodes()} 節點，{G.number_of_edges()} 邊")
    except Exception as e:
        import traceback
        print(f"[WIKI] 背景建立失敗：{e}")
        print(traceback.format_exc())
    finally:
        _wiki_building = False


@app.route("/cards")
def cards_page():
    if SITE_PASSWORD and not session.get("authenticated", False):
        return redirect(url_for("index"))
    plans = []
    for f in sorted(MD_DIR.glob("*.md")):
        name = f.stem
        # 移除 _formatted 後綴與計畫編號括號
        name = re.sub(r'\([^)]*\)', '', name).replace('_formatted', '').strip('_').strip()
        parts = name.split('_', 1)
        if len(parts) == 2:
            plans.append({"school": parts[0].strip(), "title": parts[1].strip(), "filename": f.stem})
    return render_template("cards.html", plans=plans)


@app.route("/api/plans")
def api_plans():
    """回傳各年度計畫清單（供前端 modal 動態載入）。"""
    if SITE_PASSWORD and not session.get("authenticated", False):
        return jsonify({"error": "請先登入"}), 401
    return jsonify({
        "114": _load_plans("114"),
        "113": _load_plans("113"),
    })


@app.route("/wiki-map")
def wiki_map_page():
    global _wiki_building
    authenticated = not SITE_PASSWORD or session.get("authenticated", False)
    if SITE_PASSWORD and not authenticated:
        return redirect(url_for("index"))

    html_file = Path("static/wiki_map.html")

    if html_file.exists():
        return html_file.read_text(encoding="utf-8")

    # 自動在背景觸發建立（只啟動一次）
    if not _wiki_building:
        _wiki_building = True
        t = threading.Thread(target=_build_wiki_background, daemon=True)
        t.start()

    return """<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="UTF-8">
<title>Wiki Map 建置中</title>
<meta http-equiv="refresh" content="4;url=/wiki-map">
<style>body{font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;background:#1a1a2e;color:#e0e0e0;flex-direction:column;gap:16px}
.spinner{width:48px;height:48px;border:5px solid #334;border-top-color:#4f86c6;border-radius:50%;animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}</style></head>
<body><div class="spinner"></div><p>知識地圖建置中，請稍候（首次約需 20–30 秒）…</p>
<p style="font-size:.8rem;color:#666">頁面將自動重新整理</p></body></html>"""


@app.route("/api/wiki-map-build", methods=["POST"])
def wiki_map_build():
    """手動觸發 Wiki Map 重建（會刪除快取後重新產生）。"""
    if SITE_PASSWORD and not session.get("authenticated"):
        return jsonify({"error": "請先登入。"}), 401
    # 刪除快取，強制重建
    cache = Path("wiki_graph_cache.json")
    if cache.exists():
        cache.unlink()
    html = Path("static/wiki_map.html")
    if html.exists():
        html.unlink()
    global _wiki_building
    if not _wiki_building:
        _wiki_building = True
        t = threading.Thread(target=_build_wiki_background, daemon=True)
        t.start()
    return jsonify({"ok": True, "message": "重建已啟動，請稍後重整 /wiki-map"})


@app.route("/warmup")
def warmup():
    """預熱 Voyage AI 連線，減少第一次問答的延遲。"""
    try:
        embeddings.embed_query("warmup")
        return jsonify({"ok": True})
    except Exception:
        return jsonify({"ok": False})


@app.route("/status")
def status():
    """健康檢查：確認系統是否就緒。"""
    pdf_count = len(list(PDF_DIR.rglob("*.pdf"))) if PDF_DIR.exists() else 0
    index_ready = (INDEX_DIR / "index.faiss").exists()
    index_113_ready = (INDEX_DIR_113 / "index.faiss").exists()
    ready = index_ready or index_113_ready
    return jsonify({
        "ready":          ready,
        "pdf_count":      pdf_count,
        "index_ready":    index_ready,
        "index_113_ready": index_113_ready,
        "years_ready":    [y for y, v in vectorstores.items() if v is not None],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(debug=os.getenv("FLASK_DEBUG", "false").lower() == "true", port=port, use_reloader=True)
