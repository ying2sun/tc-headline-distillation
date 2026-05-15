"""
Evaluation rubric for Step 2.5 (AI judge + human evaluation + agreement analysis).

This module is the SINGLE SOURCE OF TRUTH for the rubric. It is imported by:
    - step2_5a_ai_evaluation.py         (AI judge prompt)
    - step2_5b_prepare_human_eval.py    (worksheet Rubric sheet)
    - step2_5c_agreement_analysis.py    (sanity check that rubric_version matches)

WHY A SEPARATE MODULE:
    The AI judge (Claude Sonnet 4.6) scored every article against the RUBRIC
    text below. The human evaluator must see the SAME text so that the
    Pearson correlation in 2.5c compares scores grounded in identical
    definitions. Pulling the rubric into one file eliminates drift risk and
    makes rubric revisions auditable (bump RUBRIC_VERSION when anchors change).

RUBRIC TEXT PROVENANCE:
    The RUBRIC string below is an exact copy of the RUBRIC constant that
    was in step2_5a_ai_evaluation.py (lines 173-244 as of 2026-04-14, when
    Step 2.5a was run on the full 106-article corpus). Do not edit the text
    without bumping RUBRIC_VERSION, otherwise 2.5c will conflate human
    scores given against a revised rubric with AI scores given against the
    original rubric.
"""

RUBRIC_VERSION = "v1"

# Canonical ordering of criteria. All downstream code iterates this list
# rather than hardcoding names, so adding/removing a criterion is a
# one-line edit here plus updates to the rubric text itself.
CRITERIA = [
    "fidelity",
    "info_preservation",
    "hk_voice",
    "geo_structure",
    "glossary",
    "language_quality",
]

# Bilingual short labels used in UI surfaces (worksheet column headers,
# analysis reports). Chinese is first because the rubric itself is in
# Chinese -- cross-referencing between the Scores sheet and the Rubric
# sheet works better when the language matches.
CRITERIA_SHORT = {
    "fidelity":          "事實忠實度 / Fidelity",
    "info_preservation": "資訊保留度 / Info preservation",
    "hk_voice":          "香港報章語體 / HK voice",
    "geo_structure":     "GEO 結構質量 / GEO structure",
    "glossary":          "詞彙一致性 / Glossary",
    "language_quality":  "語言質量 / Language quality",
}

# The rubric text, byte-for-byte from step2_5a_ai_evaluation.py.
# This string is what Claude Sonnet 4.6 saw when scoring all 106 articles.
# The human evaluator must see the same string (rendered in Excel) so that
# AI and human scores are grounded in identical definitions.
RUBRIC = """# 評分準則

每項標準以 1-5 分評分，並提供一句話的中文評語說明評分理由。

## 1. 事實忠實度（fidelity） — 最重要的標準

**評分必須以中文翻譯（Chinese source）為主要參照基準，因為這是 Step 2 改寫器接收的輸入。**
英文原文僅作為次要參考，用於核對中文翻譯本身是否準確。如發現中文翻譯與英文原文有出入，但改寫忠於中文翻譯，仍應給予高分（這是 Step 1.5 的責任，不是 Step 2 的責任）。

- **5分**：所有事實、數字、人名、引述、日期均完全來自中文原文，可逐一對應。允許將中文數字（一九七二）轉為阿拉伯數字（1972），這是合理的格式正規化，不算添加。
- **4分**：基本忠實，但有 1 項輕微不明確的擴充（例如將「年底」具體化為某年，或將「週三」具體化為某日）。並未誤導讀者。
- **3分**：包含 1-2 處小幅未經支持的添加 — 例如推斷出原文未明示的時間、擴大引述範圍、添加未提及的背景。
- **2分**：包含明確的事實添加 — 發明統計數字、虛構消息來源、或加入原文沒有的因果關係。
- **1分**：嚴重幻覺 — 虛構統計、捏造引述、或添加會誤導讀者的因果聲明。讀者依此報道行事將被誤導。

## 2. 資訊保留度（information preservation / recall）

評估改寫是否保留了中文原文中的關鍵事實。事實性遺漏比語言問題更嚴重。

- **5分**：所有重要事實均出現在改寫中，包括關鍵數字、具名來源、核心背景。是忠實的精煉，並非選擇性遺漏。
- **4分**：保留大部分重要事實，可能省略 1 項次要細節，但讀者理解事件全貌不受影響。
- **3分**：遺漏 1 項中等重要的事實 — 例如關鍵數字、具名來源、或影響讀者理解的背景。
- **2分**：遺漏多項重要事實，讀者對事件的理解明顯不完整。
- **1分**：嚴重資訊遺失，相比原文，讀者得到的圖像具有實質誤導性。

## 3. 香港報章語體（HK editorial voice）

評估是否符合所附 style_fingerprint.json 中描述的香港報章編輯風格。

- **5分**：讀來如真實的香港報章文章。使用標誌性短語（據悉、消息人士指出、截至發稿）、香港詞彙（電單車、三藩市、宣告不治、收押）、正確的歸因模式、合適的書面語語體。與 fingerprint 中描述的風格無法區分。
- **4分**：明顯的香港報章語體，個別詞彙或句式略為通用化，但整體風格正確。
- **3分**：可辨認為書面中文，但語體偏向通用 — 像來自任何中文報紙，而非特定的香港報章。沒有明顯違規但也沒有體現 HK 特色。
- **2分**：出現少量風格錯誤 — 偶用台灣或大陸用語，或個別句式偏向口語化或翻譯腔。
- **1分**：風格明顯錯誤 — 系統性使用台灣（摩托車、人工智慧）或大陸（舊金山、互联网）用語，書面語語體錯誤，或讀來像機器翻譯而非新聞報道。

## 4. GEO 結構質量（geo_structure）

超越結構驗證器只檢查標籤數量的層次，評估 GEO 格式是否真正發揮作用。

- **5分**：導語提供具體統計數字的真實「快速答案」。重點列表有實質資訊密度，每項皆有具體事實（不是重複導語）。H2 小標題語義明確、貼合內容（不流於公式化）。FAQ 問題像真實讀者會問的，答案有實質內容。
- **4分**：格式正確且內容大致紮實，個別小標題或 FAQ 問題稍嫌一般化。
- **3分**：格式技術上正確但流於公式化。重點列表部分重複導語。FAQ 問題顯而易見或一般化。H2 小標題模板化。
- **2分**：格式存在但結構單薄 — 重點列表填充感強，FAQ 內容空洞。
- **1分**：結構上能運作但內容空泛 — 重點列表是填充物，FAQ 毫無意義，H2 小標題不貼合內容。讀者從結構中無法獲得任何價值。

## 5. 詞彙與譯名一致性（glossary）

評估是否符合所附 glossary.json 的硬規則。

- **5分**：所有人名、地名、術語符合詞彙表。首次提及為「中文（English）」格式。特朗普稱號正確（美國總統特朗普，非「前總統」）。香港地名用 HK 形式（三藩市、加沙）。
- **4分**：基本符合詞彙表，個別專有名詞首次提及未附英文，或一處輕微非標準用語。
- **3分**：1-2 處小幅疏漏 — 例如缺少首次提及的英文、輕微非標準用語、或地名使用了錯誤的地區變體。
- **2分**：多處詞彙表違規或一處嚴重違規。
- **1分**：嚴重違規 — 錯誤的特朗普稱號（前總統特朗普）、錯誤的地名、或系統性詞彙表失誤。

## 6. 語言質量（language_quality）

純語言質量，獨立於內容：文法、流暢度、無翻譯腔、無中英混雜（除既定例外）、無 Markdown 殘留、無簡體字污染。

- **5分**：流暢自然的香港中文。無文法錯誤、無翻譯腔痕跡、無 Markdown 殘留、無簡體字污染。
- **4分**：整體流暢，個別句式略為生硬但不影響閱讀。
- **3分**：大致可讀但包含 1 處明顯問題 — 一處生硬的直譯短語、一個彆扭句子、或單個簡體字。
- **2分**：包含多處語言質量問題，需要明顯的編輯潤飾。
- **1分**：多處嚴重語言問題，發表前需要全面文字編輯。

# 重要評分原則

1. **事實忠實度為最高優先**：任何在事實忠實度上得 1 或 2 分的文章，無論其他評分如何，都應在 concerns 欄位明確標示。
2. **嚴格遵守錨點**：不要因為文章「總體不錯」就給高分。每項評分必須對應錨點描述。
3. **評語必須具體**：不要寫「事實準確」這種空泛評語。要指出具體的句子或事實。
4. **would_train_on 是獨立判斷**：這是「會不會用這篇文章訓練 Student 模型」的整體判斷。可以與評分數字略有差異（例如全部 4 分但 concerns 欄位有重要保留，可以 false）。
"""

# Sanity check: CRITERIA list and CRITERIA_SHORT dict must stay aligned.
assert set(CRITERIA) == set(CRITERIA_SHORT.keys()), (
    "CRITERIA list and CRITERIA_SHORT dict keys are out of sync. Fix eval_rubric.py."
)

# Note: we intentionally do NOT assert that each CRITERIA key appears
# verbatim in RUBRIC. The rubric headings use spelled-out English names
# like "information preservation / recall" rather than the underscore-cased
# Python keys like "info_preservation". The mapping from rubric heading to
# JSON key is established in step2_5a_ai_evaluation.py's output-format
# section, not in the rubric anchors themselves.
