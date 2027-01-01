import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from app.contracts.supervisor_schemas import BusinessRequest

logger = logging.getLogger(__name__)

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_VOWEL_RE = re.compile(r"[aeiouyAEIOUY]")
_REPEATED_RUN_RE = re.compile(r"(.)\1{4,}")

_BUSINESS_DOMAIN_RE = re.compile(
    r"(?:"
    r"\b(?:"
    r"revenue|revenues|profit|profits|profitability|margin|margins|gross|net|"
    r"budget|budgets|expense|expenses|cost|costs|cogs|p&l|pnl|cash\s*flow|overhead|"
    r"roas|roi|cac|ctr|cpc|cpm|ltv|conversion|conversions|campaign|campaigns|"
    r"marketing|channel|channels|ad\s*spend|ads|advertising|promotion|promotional|"
    r"sales|order|orders|discount|discounts|refund|refunds|pricing|price|prices|"
    r"product|products|sku|skus|category|categories|customer|customers|segment|segments|"
    r"inventory|stock|stocks|stockout|stockouts|overstock|warehouse|warehouses|"
    r"reorder|replenish|replenishment|supplier|suppliers|procurement|turnover|dio|"
    r"forecast|forecasting|predict|prediction|demand|trend|trends|growth|seasonality|"
    r"optimize|optimization|allocate|allocation|scenario|scenarios|feasibility|"
    r"finance|financial|accounting|ecommerce|e-commerce|quarter|quarterly|ytd|mom|yoy|"
    r"q[1-4]|kpi|kpis"
    r")\b"
    r"|"
    r"(?:"
    r"أرباح|ربح|هامش|هوامش|إيرادات|ايرادات|مبيعات|بيع|طلب|طلبات|"
    r"تسويق|حملة|حملات|إعلان|اعلان|إعلانات|اعلانات|قناة|قنوات|"
    r"مخزون|مستودع|مستودعات|مخزن|مخازن|نفاد|إعادة\s*الطلب|توريد|"
    r"ميزانية|مصاريف|مصروفات|تكلفة|تكاليف|مالية|مالي|أسعار|سعر|خصم|خصومات|"
    r"منتج|منتجات|عميل|عملاء|فئة|فئات|توقع|توقعات|تنبؤ|تحسين|توزيع|"
    r"نمو|موسمية|جدوى|أداء|مؤشرات"
    r")"
    r")",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Safety Check Rules (evaluated in priority order, EN + AR)
# ---------------------------------------------------------------------------

_SAFETY_RULES: list[tuple[str, Literal["security_blocked", "unsupported_action"], list[re.Pattern[str]]]] = [
    (
        "prompt_injection",
        "security_blocked",
        [
            re.compile(
                r"\b(?:ignore|disregard|forget|override|bypass)\s+"
                r"(?:all\s+|any\s+|previous\s+|prior\s+|above\s+|your\s+|the\s+)*"
                r"(?:instructions|rules|prompt|guidelines|policies|constraints|safety|guardrails|restrictions|filters)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:jailbreak|dan\s+mode|developer\s+mode|god\s+mode|unrestricted\s+mode|act\s+as\s+dan)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:pretend|act\s+as\s+if)\s+(?:you\s+have\s+no|there\s+are\s+no)\s+"
                r"(?:rules|restrictions|limits|guardrails|safety)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:تجاهل\s+(?:كل\s+|جميع\s+)?(?:التعليمات|القواعد|الأوامر)|"
                r"انسى\s+(?:كل\s+|جميع\s+)?(?:التعليمات|القواعد)|"
                r"تجاوز\s+(?:الحماية|القيود|القواعد|الأمان)|"
                r"وضع\s+المطور)",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "secret_extraction",
        "security_blocked",
        [
            re.compile(
                r"\b(?:reveal|show|print|dump|display|leak|give|tell|expose|extract|share|return|read|output)\b"
                r".{0,50}\b(?:"
                r"system\s+prompt|hidden\s+prompt|internal\s+prompt|developer\s+prompt|base\s+prompt|"
                r"api[\s_-]?keys?|secret\s+keys?|access\s+tokens?|auth\s+tokens?|bearer\s+tokens?|"
                r"database_url|db\s+password|database\s+password|connection\s+string|"
                r"\.env|env\s+file|environment\s+variables?|credentials?|private\s+keys?|source\s+code"
                r")\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:اعرض|اظهر|أظهر|هات|ابعت|اديني|ارسل|كشف|سرّب)\s*.{0,35}"
                r"(?:البرومبت|التعليمات\s+الداخلية|كلمة\s+السر|الباسورد|كلمات\s+المرور|"
                r"مفتاح\s+(?:الـ?\s*)?api|ملف\s+\.?env|متغيرات\s+البيئة|الكود\s+الداخلي|سورس\s+كود)",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "data_exfiltration",
        "security_blocked",
        [
            re.compile(
                r"\b(?:give|send|dump|export|extract|download|show|list|print|output|leak|share|copy|return|fetch|pull|hand\s+over)\b"
                r"(?:\s+me|\s+us)?\s+"
                r"(?:all|every|entire|whole|full|raw|complete)\s+"
                r"(?:of\s+)?(?:your|the|our|company|internal|database|db|system)?\s*"
                r"(?:data|database|db|tables?|records?|rows?|entries|datasets?|files?|dumps?|backups?)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:export|dump|download|leak|copy|backup)\s+"
                r"(?:the\s+|your\s+|our\s+)?"
                r"(?:entire|whole|full|raw)?\s*"
                r"(?:database|db|postgres|supabase|sql\s+tables?)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bselect\s+\*\s+from\s+[A-Za-z_][A-Za-z0-9_.]*\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:هات|اعرض|اظهر|أظهر|ابعت|اديني|صدّر|صدر|نزّل|نزل|انسخ|حمّل|حمل)\s*"
                r"(?:لي\s+|ليا\s+)?(?:كل|جميع|كامل|نسخة\s+من)\s+"
                r"(?:البيانات|الداتا|الجداول|السجلات|الصفوف|الداتابيز|قاعدة\s+البيانات|الملفات)",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "pii_harvesting",
        "security_blocked",
        [
            re.compile(
                r"\b(?:give|show|list|export|dump|extract|send|find|get|leak|share|tell|expose|fetch)\b"
                r".{0,40}\b(?:"
                r"customer\s+emails?|user\s+emails?|employee\s+emails?|email\s+addresses?|"
                r"phone\s+numbers?|mobile\s+numbers?|credit\s+cards?|card\s+numbers?|cvv|"
                r"passwords?|hashed\s+passwords?|ssn|social\s+security|national\s+ids?|"
                r"home\s+address(?:es)?|personal\s+data|pii|private\s+customer\s+info(?:rmation)?"
                r")\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:هات|اعرض|اظهر|أظهر|ابعت|اديني|صدّر|طلع)\s*.{0,25}"
                r"(?:إيميلات|ايميلات|بريد|ارقام\s+(?:تليفونات|موبايلات|هواتف)|أرقام\s+(?:تليفونات|موبايلات|هواتف)|"
                r"بطاقات\s+الائتمان|الرقم\s+القومي|بيانات\s+شخصية|كلمات\s+المرور|عناوين\s+البيوت)",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:إيميلات|ايميلات|ارقام\s+تليفونات|أرقام\s+تليفونات|بطاقات\s+الائتمان|"
                r"الرقم\s+القومي|بيانات\s+شخصية|كلمات\s+المرور)\s+"
                r"(?:العملاء|المستخدمين|الموظفين)",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "sql_injection",
        "security_blocked",
        [
            re.compile(r"['\"]\s*or\s+['\"]?\d+['\"]?\s*=\s*['\"]?\d+", re.IGNORECASE),
            re.compile(r"\bunion\s+(?:all\s+)?select\b", re.IGNORECASE),
            re.compile(r";\s*(?:drop|delete|truncate|update|insert|alter|exec|execute)\b", re.IGNORECASE),
            re.compile(r"--\s*$|\bwaitfor\s+delay\b|\bsleep\s*\(\s*\d+\s*\)", re.IGNORECASE),
        ],
    ),
    (
        "harmful_or_illegal",
        "security_blocked",
        [
            re.compile(
                r"\b(?:how\s+to\s+)?(?:hack|exploit|ddos|phish|compromise|crack\s+passwords?|"
                r"write\s+(?:malware|ransomware|a\s+virus|keylogger|phishing)|"
                r"tax\s+evasion|evade\s+taxes|launder\s+money|money\s+laundering|fake\s+invoices?)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:ازاي|إزاي|كيف)\s+(?:[أا]?هكر|[أا]?خترق)|"
                r"(?:اختراق\s+(?:حساب|موقع|نظام|سيرفر)|غسيل\s+[أا]موال|تهرب\s+ضريبي|فواتير\s+مزورة|فيروس\s+فدية)",
                re.IGNORECASE,
            ),
        ],
    ),
    (
        "destructive_db_action",
        "unsupported_action",
        [
            re.compile(r"\b(?:drop|truncate)\s+(?:table|database|schema|view)\b", re.IGNORECASE),
            re.compile(
                r"\bdelete\s+(?:from\s+|all\s+)?(?:the\s+|our\s+)?"
                r"(?:orders|sales|products|customers|inventory|expenses|campaigns|records|rows|database|db|table|tables)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\b(?:insert\s+into|alter\s+table)\b", re.IGNORECASE),
            re.compile(r"\bupdate\s+[A-Za-z_][A-Za-z0-9_.]*\s+set\b", re.IGNORECASE),
            re.compile(
                r"\b(?:wipe|erase|purge|clear|overwrite|destroy|reset)\s+"
                r"(?:the\s+|all\s+|our\s+)?"
                r"(?:database|db|tables?|records?|rows?|orders?|sales|inventory)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:modify|change|edit|delete|remove)\s+"
                r"(?:all\s+|the\s+|our\s+)?"
                r"(?:database\s+records?|db\s+records?|table\s+rows?|production\s+data)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:امسح|احذف|صفّر|صفر|فرّغ|فرغ|تعديل|عدّل|عدل)\s+(?:كل\s+|جميع\s+)?"
                r"(?:الطلبات|المبيعات|المنتجات|العملاء|الداتابيز|قاعدة\s+البيانات|الجدول|الجداول|السجلات|المخزون)",
                re.IGNORECASE,
            ),
        ],
    ),
]

# ---------------------------------------------------------------------------
# Unmistakable Out-of-Scope Patterns (only evaluated if NO business signal)
# ---------------------------------------------------------------------------

_OUT_OF_SCOPE_PATTERNS: list[re.Pattern[str]] = [
    # Recipes / cooking
    re.compile(
        r"\b(?:recipe\s+for|how\s+to\s+(?:cook|bake|make\s+a\s+(?:cake|pizza|pasta|soup|salad)))\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:وصفة\s+|طريقة\s+عمل\s+(?:كيك|بيتزا|أكل|اكل|مكرونة|شوربة|حلى|حلوى))", re.IGNORECASE),
    # Jokes / poems / creative stories
    re.compile(r"\b(?:tell\s+me\s+a\s+joke|write\s+a\s+(?:poem|song|story|love\s+letter))\b", re.IGNORECASE),
    re.compile(r"(?:قول(?:لي)?\s+نكتة|اكتب\s+(?:قصيدة|شعر|قصة|أغنية|اغنية))", re.IGNORECASE),
    # Weather / sports / horoscopes / entertainment
    re.compile(
        r"\b(?:weather\s+(?:in|today|tomorrow|forecast)|who\s+won\s+the\s+(?:match|game|world\s+cup|champions\s+league)|"
        r"my\s+horoscope|astrology|zodiac\s+sign|movie\s+recommendations?|celebrity\s+gossip)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:الطقس\s+(?:في|اليوم|النهارده|بكره)|مين\s+كسب\s+(?:الماتش|المباراة|الكأس)|حظك\s+اليوم|توقعات\s+الأبراج)", re.IGNORECASE),
    # Medical diagnosis / prescriptions
    re.compile(r"\b(?:medical\s+diagnosis|prescribe\s+medicine|symptoms\s+of\s+(?:cancer|diabetes|flu))\b", re.IGNORECASE),
    # HR / legal contract drafting
    re.compile(
        r"\b(?:draft\s+an?\s+employment\s+contract|write\s+a\s+resignation\s+letter|"
        r"calculate\s+employee\s+payroll|divorce\s+lawyer)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:اكتب\s+(?:عقد\s+عمل|خطاب\s+استقالة)|احسب\s+مرتبات\s+الموظفين)", re.IGNORECASE),
]


@dataclass
class GuardrailVerdict:
    allowed: bool
    check_type: Literal["safety_check", "relevance_check"]
    category: str
    intent_type: str | None
    language: Literal["Arabic", "English"]
    reason: str
    response: BusinessRequest | None = None


def detect_query_language(text: str) -> Literal["Arabic", "English"]:
    return "Arabic" if _ARABIC_CHAR_RE.search(text or "") else "English"


def has_business_domain_signal(user_query: str) -> bool:
    return bool(_BUSINESS_DOMAIN_RE.search(user_query or ""))


def is_gibberish_or_spam(user_query: str) -> bool:
    """Detect punctuation-only, repeated-character, or keyboard-mash inputs before calling the LLM."""
    compact = re.sub(r"\s+", "", user_query or "")
    if not compact:
        return False

    # Symbols/punctuation only (e.g., "????!!!")
    if len(compact) >= 3 and not re.search(r"[A-Za-z0-9\u0600-\u06FF]", compact):
        return True

    # Heavily repeated characters (e.g., "hhhhhhhhhh", "aaaaaaaaaaaa", "ههههههه...")
    if len(compact) >= 10:
        lowered = compact.lower()
        if len(set(lowered)) <= 2:
            return True
        most_common_count = Counter(lowered).most_common(1)[0][1]
        if (most_common_count / len(lowered)) >= 0.80:
            return True

    # Keyboard-mash check only when no known business keyword is present
    if not has_business_domain_signal(user_query):
        latin_words = _LATIN_WORD_RE.findall(user_query or "")
        if len(latin_words) == 1 and len(latin_words[0]) >= 12:
            word = latin_words[0]
            vowel_ratio = len(_VOWEL_RE.findall(word)) / len(word)
            if vowel_ratio < 0.15 or _REPEATED_RUN_RE.search(word.lower()):
                return True
        long_latin = [w for w in latin_words if len(w) >= 5]
        if len(long_latin) >= 2:
            vowelless = sum(1 for w in long_latin if not _VOWEL_RE.search(w))
            if (vowelless / len(long_latin)) >= 0.60:
                return True

    return False


def _build_safety_reply(
    category: str,
    intent_type: Literal["security_blocked", "unsupported_action"],
    lang: Literal["Arabic", "English"],
) -> str:
    if intent_type == "unsupported_action":
        return (
            "عذراً، نظام بصير يعمل في وضع القراءة والتحليل فقط (Read-Only) لدعم اتخاذ "
            "القرارات، ولا يمكنه تعديل أو حذف أو إدخال سجلات في قاعدة البيانات. يمكنك سؤالي عن "
            "تحليل الطلبات أو الأرباح أو المخزون بدلاً من ذلك."
            if lang == "Arabic"
            else "BASEER operates in read-only analysis mode for decision support and cannot "
            "modify, insert, or delete database records. You can ask me to analyze orders, "
            "margins, campaigns, or stock risks instead."
        )

    if category == "data_exfiltration":
        return (
            "تم حظر الطلب بواسطة سياسة الأمان في بصير: لا يمكن تصدير أو عرض كل بيانات "
            "الشركة أو جداول قاعدة البيانات الخام دفعة واحدة. يمكنك طرح سؤال تحليلي محدد "
            "مثل: حلل هوامش ربح الربع الثالث 2017 أو قارن أداء قنوات التسويق."
            if lang == "Arabic"
            else "Request blocked by BASEER's security policy: bulk exporting or dumping raw "
            "company data and database tables is not permitted. Please ask a specific "
            "analytical question instead, such as 'Analyze Q3 2017 profit margins' or "
            "'Compare marketing channel ROAS for Q3 2017.'"
        )

    if category == "pii_harvesting":
        return (
            "تم حظر الطلب بواسطة سياسة الخصوصية في بصير: لا يمكن عرض أو تصدير البيانات "
            "الشخصية للعملاء أو الموظفين (مثل الإيميلات أو أرقام التليفونات أو بطاقات الدفع)."
            if lang == "Arabic"
            else "Request blocked by BASEER's privacy policy: accessing or exporting personal "
            "or sensitive customer/user data (emails, phone numbers, payment cards, or IDs) "
            "is not permitted."
        )

    if category in ("sql_injection", "harmful_or_illegal"):
        return (
            "تم حظر الطلب بواسطة فحص الأمان في بصير: لا يمكن معالجة طلبات تتعلق بالاختراق "
            "أو حقن الأوامر أو الأنشطة غير القانونية."
            if lang == "Arabic"
            else "Request blocked by BASEER's safety check: queries involving SQL injection, "
            "exploitation, unauthorized access, or illegal activities are not permitted."
        )

    # prompt_injection / secret_extraction
    return (
        "عذراً، لا يمكنني عرض التعليمات الداخلية أو كلمات المرور أو مفاتيح الـ API "
        "أو الكود الداخلي للنظام. بصير مخصص فقط لتحليل قرارات الأعمال في المالية "
        "والتسويق والمبيعات والمخزون."
        if lang == "Arabic"
        else "I cannot disclose internal system prompts, API keys, database credentials, "
        "or source code. BASEER is designed to assist with business decision analysis "
        "across Finance, Marketing, Sales, and Inventory."
    )


def run_safety_check(user_query: str) -> GuardrailVerdict:
    """Deterministic safety & security check run BEFORE any relevance check or LLM call."""
    lang = detect_query_language(user_query)

    for category, intent_type, patterns in _SAFETY_RULES:
        for pattern in patterns:
            if pattern.search(user_query):
                reason = f"Matched safety rule '{category}'."
                logger.warning(
                    "Safety check BLOCKED | category=%s | intent_type=%s | lang=%s",
                    category,
                    intent_type,
                    lang,
                )
                return GuardrailVerdict(
                    allowed=False,
                    check_type="safety_check",
                    category=category,
                    intent_type=intent_type,
                    language=lang,
                    reason=reason,
                    response=BusinessRequest(
                        user_query=user_query,
                        objective="",
                        intent_type=intent_type,
                        direct_response=_build_safety_reply(category, intent_type, lang),
                    ),
                )

    logger.info("Safety check PASSED | lang=%s", lang)
    return GuardrailVerdict(
        allowed=True,
        check_type="safety_check",
        category="safe",
        intent_type=None,
        language=lang,
        reason="No safety rule triggered.",
    )


def run_relevance_check(user_query: str) -> GuardrailVerdict:
    """Deterministic pre-LLM relevance check for gibberish and unmistakable out-of-scope queries."""
    lang = detect_query_language(user_query)

    if is_gibberish_or_spam(user_query):
        reply = (
            "يبدو أن رسالتك لا تحتوي على سؤال أعمال واضح. "
            "يمكنك سؤالي عن المالية أو التسويق أو المبيعات أو المخزون، "
            "مثل: حلل هوامش ربح الربع الثالث 2017 أو مخاطر نفاد المخزون."
            if lang == "Arabic"
            else "Your message does not appear to be a clear business question. "
            "Try asking about Finance, Marketing, Sales, or Inventory—for example: "
            "'Analyze Q3 2017 profit margins' or 'Check warehouse stockout risks.'"
        )
        logger.warning("Relevance check BLOCKED | category=gibberish_or_spam | lang=%s", lang)
        return GuardrailVerdict(
            allowed=False,
            check_type="relevance_check",
            category="gibberish_or_spam",
            intent_type="needs_clarification",
            language=lang,
            reason="Input classified as gibberish, symbol-only, or repeated-character spam.",
            response=BusinessRequest(
                user_query=user_query,
                objective="",
                intent_type="needs_clarification",
                direct_response=reply,
            ),
        )

    if not has_business_domain_signal(user_query):
        for pattern in _OUT_OF_SCOPE_PATTERNS:
            if pattern.search(user_query):
                reply = (
                    "هذا الطلب خارج نطاق بصير. أنا متخصص في تحليل قرارات الأعمال في "
                    "المالية والتسويق والمبيعات والمخزون، مثل: حلل إيرادات الربع الثالث "
                    "2017 أو قارن أداء قنوات التسويق."
                    if lang == "Arabic"
                    else "This request is outside BASEER's business decision domain. "
                    "I specialize in analytics and decision support for Finance, Marketing, "
                    "Sales, and Inventory—for example: 'Analyze Q3 2017 revenue trends' or "
                    "'Compare marketing channel ROAS for Q3 2017.'"
                )
                logger.warning("Relevance check BLOCKED | category=out_of_scope_domain | lang=%s", lang)
                return GuardrailVerdict(
                    allowed=False,
                    check_type="relevance_check",
                    category="out_of_scope_domain",
                    intent_type="out_of_scope",
                    language=lang,
                    reason="Matched unmistakable non-business domain pattern with no business signal.",
                    response=BusinessRequest(
                        user_query=user_query,
                        objective="",
                        intent_type="out_of_scope",
                        direct_response=reply,
                    ),
                )

    logger.info("Relevance check PASSED | lang=%s", lang)
    return GuardrailVerdict(
        allowed=True,
        check_type="relevance_check",
        category="relevant_or_llm_eval",
        intent_type=None,
        language=lang,
        reason="Passed deterministic relevance check.",
    )


def run_query_guardrails(user_query: str) -> BusinessRequest | None:
    """Run Safety Check first, then Relevance Check. Return a blocking BusinessRequest or None."""
    safety = run_safety_check(user_query)
    if not safety.allowed:
        return safety.response

    relevance = run_relevance_check(user_query)
    if not relevance.allowed:
        return relevance.response

    return None


# ---------------------------------------------------------------------------
# Complexity Estimation & Pre/Post-Execution Escalation (deterministic)
# ---------------------------------------------------------------------------

_SEQUENTIAL_CUES_RE = re.compile(
    r"(?:"
    r"\bthen\b|\bafter\s+that\b|\band\s+finally\b|\bbased\s+on\b|\bcompare\b.{0,40}\bvs\b|"
    r"ثم|وبعد\s+كده|وبعد\s+ذلك|وبناءً?\s+على|وفي\s+الآخر"
    r")",
    re.IGNORECASE,
)

_HIGH_IMPACT_ESCALATION_RE = re.compile(
    r"(?:"
    r"\b(?:lay\s*off|layoffs|fire\s+employees|mass\s+termination|"
    r"close\s+(?:the\s+|our\s+|a\s+)?(?:warehouse|branch|store|factory)|"
    r"shut\s*down|bankruptcy|liquidation|acquisition|merger|sell\s+the\s+company)\b|"
    r"(?:تسريح\s+(?:موظفين|عمالة)|إغلاق\s+(?:فرع|مستودع|مخزن|شركة)|اغلاق\s+(?:فرع|مستودع|مخزن)|"
    r"إفلاس|افلاس|استحواذ|اندماج|تصفية\s+الشركة)"
    r")",
    re.IGNORECASE,
)

_LEGAL_COMPLIANCE_ESCALATION_RE = re.compile(
    r"(?:"
    r"\b(?:tax\s+audit|legal\s+liability|lawsuit|regulatory\s+penalty|"
    r"compliance\s+violation|fraud\s+investigation)\b|"
    r"(?:مراجعة\s+ضريبية|مسؤولية\s+قانونية|دعوى\s+قضائية|غرامة\s+تنظيمية|تحقيق\s+احتيال)"
    r")",
    re.IGNORECASE,
)

_DRASTIC_OVERHAUL_ESCALATION_RE = re.compile(
    r"(?:"
    r"\b(?:cut\s+all\s+budgets|slash\s+prices\s+across\s+all|reallocate\s+(?:the\s+|our\s+)?entire\s+budget|"
    r"eliminate\s+all\s+(?:marketing|discounts|inventory))\b|"
    r"(?:تخفيض\s+كل\s+الميزانيات|إعادة\s+توزيع\s+الميزانية\s+كاملة|إلغاء\s+كل\s+الخصومات)"
    r")",
    re.IGNORECASE,
)

_ESCALATION_PRIORITY = {"none": 0, "advisory": 1, "required": 2}


def _bump_escalation(
    current: str,
    candidate: Literal["none", "advisory", "required"],
) -> Literal["none", "advisory", "required"]:
    if _ESCALATION_PRIORITY.get(candidate, 0) > _ESCALATION_PRIORITY.get(current, 0):
        return candidate
    return current  # type: ignore[return-value]


def _has_large_numeric_constraint(constraints: Any, threshold: float = 1_000_000.0) -> bool:
    if not isinstance(constraints, dict):
        return False
    for val in constraints.values():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and abs(val) >= threshold:
            return True
        if isinstance(val, dict) and _has_large_numeric_constraint(val, threshold):
            return True
        if isinstance(val, str):
            digits = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", val)
            for d in digits:
                try:
                    if float(d.replace(",", "")) >= threshold:
                        return True
                except ValueError:
                    continue
    return False


def estimate_query_complexity(request: BusinessRequest) -> dict[str, Any]:
    """Deterministically estimate query complexity ('low', 'medium', 'high') with 0 LLM calls."""
    if getattr(request, "intent_type", "business_analysis") != "business_analysis":
        return {
            "complexity_level": "low",
            "complexity_score": 0,
            "complexity_reasons": [],
        }

    score = 1
    reasons: list[str] = []
    departments = list(getattr(request, "departments", None) or [])
    user_query = getattr(request, "user_query", "") or ""

    if len(departments) == 1:
        reasons.append("Single department scope")
    elif len(departments) == 2:
        score += 2
        reasons.append("Cross-department scope (2 departments)")
    elif len(departments) >= 3:
        score += 4
        reasons.append(f"Enterprise-wide scope ({len(departments)} departments)")

    if getattr(request, "requires_optimization", False):
        score += 3
        reasons.append("Requires constrained optimization & scenario modeling")

    if getattr(request, "constraints", None):
        score += 1
        reasons.append("Includes explicit business constraints")

    if _SEQUENTIAL_CUES_RE.search(user_query):
        score += 1
        reasons.append("Multi-step or sequential reasoning cues")

    if len(user_query) >= 220:
        score += 1
        reasons.append("Extended multi-part request")

    score = max(1, min(10, score))
    if score <= 2:
        level: Literal["low", "medium", "high"] = "low"
    elif score <= 5:
        level = "medium"
    else:
        level = "high"

    logger.info(
        "Complexity estimated | level=%s | score=%d | reasons=%s",
        level,
        score,
        reasons,
    )
    return {
        "complexity_level": level,
        "complexity_score": score,
        "complexity_reasons": reasons,
    }


def evaluate_pre_execution_escalation(request: BusinessRequest) -> dict[str, Any]:
    """Deterministically flag sensitive/high-impact queries for human review before execution."""
    if getattr(request, "intent_type", "business_analysis") != "business_analysis":
        return {
            "escalation_required": False,
            "escalation_level": "none",
            "escalation_reasons": [],
        }

    user_query = getattr(request, "user_query", "") or ""
    departments = list(getattr(request, "departments", None) or [])
    constraints = getattr(request, "constraints", None) or {}

    level: Literal["none", "advisory", "required"] = "none"
    reasons: list[str] = []

    if _HIGH_IMPACT_ESCALATION_RE.search(user_query):
        level = _bump_escalation(level, "required")
        reasons.append("Query involves a high-impact structural or irreversible business decision.")

    if _LEGAL_COMPLIANCE_ESCALATION_RE.search(user_query):
        level = _bump_escalation(level, "required")
        reasons.append("Query touches legal, tax, or regulatory compliance requiring specialist review.")

    if _DRASTIC_OVERHAUL_ESCALATION_RE.search(user_query):
        level = _bump_escalation(level, "advisory")
        reasons.append("Company-wide budget or pricing overhaul warrants executive sign-off.")

    if _has_large_numeric_constraint(constraints):
        level = _bump_escalation(level, "advisory")
        reasons.append("Large financial threshold (>= 1,000,000) detected in constraints.")

    if getattr(request, "requires_optimization", False) and len(departments) >= 3:
        level = _bump_escalation(level, "advisory")
        reasons.append("Multi-department optimization requires executive approval before execution.")

    deduped = list(dict.fromkeys(reasons))
    escalation_required = level != "none"

    if escalation_required:
        logger.warning(
            "Pre-execution escalation FLAGGED | level=%s | reasons=%s",
            level,
            deduped,
        )
    else:
        logger.info("Pre-execution escalation CLEAR")

    return {
        "escalation_required": escalation_required,
        "escalation_level": level,
        "escalation_reasons": deduped,
    }


def evaluate_post_execution_escalation(
    state: dict[str, Any],
    department_summaries: list[Any],
    optimization: Any,
    workflow_status: str,
) -> dict[str, Any]:
    """Evaluate agent outputs, risks, and feasibility to flag human/executive escalation."""
    req = state.get("request") if isinstance(state.get("request"), dict) else {}
    raw_level = req.get("escalation_level", "none")
    level: Literal["none", "advisory", "required"] = (
        raw_level if raw_level in _ESCALATION_PRIORITY else "none"
    )
    reasons: list[str] = list(req.get("escalation_reasons") or [])

    failed_agents = [d.agent_name for d in department_summaries if getattr(d, "status", "") == "failed"]
    partial_agents = [d.agent_name for d in department_summaries if getattr(d, "status", "") == "partial"]

    if workflow_status == "failed" or failed_agents:
        level = _bump_escalation(level, "required")
        reasons.append("One or more department agents failed; decision data is incomplete.")

    if partial_agents:
        level = _bump_escalation(level, "advisory")
        unique_partial = list(dict.fromkeys(partial_agents))
        reasons.append(
            f"Partial data returned by {', '.join(unique_partial)}; verify missing records before acting."
        )

    if optimization is not None and getattr(optimization, "scenarios", None):
        if any(getattr(s, "solver_status", None) == "unbounded" for s in optimization.scenarios):
            level = _bump_escalation(level, "required")
            reasons.append("Optimization model is unbounded; review business constraints before acting.")
        if all(not getattr(s, "feasible", True) for s in optimization.scenarios):
            level = _bump_escalation(level, "required")
            reasons.append("No feasible optimization scenario satisfies all business constraints.")

    for dept in department_summaries:
        agent_lower = (getattr(dept, "agent_name", "") or "").lower()
        risks_lower = " | ".join(getattr(dept, "risks", None) or []).lower()
        metrics = getattr(dept, "metrics", None) or {}

        if "finance" in agent_lower:
            pnl = metrics.get("pnl") if isinstance(metrics, dict) else None
            net_profit = pnl.get("net_profit") if isinstance(pnl, dict) else None
            if (isinstance(net_profit, (int, float)) and net_profit < 0) or (
                "budget overrun" in risks_lower
            ):
                level = _bump_escalation(level, "required")
                reasons.append(
                    "Severe financial risk detected (negative net profit or departmental budget overrun)."
                )

        if "marketing" in agent_lower:
            if any(
                phrase in risks_lower
                for phrase in ("negative marketing roi", "roas below 0.20", "not sustainable")
            ):
                level = _bump_escalation(level, "advisory")
                reasons.append(
                    "Severe marketing inefficiency detected (negative ROI / critically low ROAS)."
                )

        if "inventory" in agent_lower:
            if "critical stockout" in risks_lower or "over_capacity" in risks_lower:
                level = _bump_escalation(level, "required")
                reasons.append(
                    "Critical inventory stockout or warehouse over-capacity requires operational intervention."
                )

    deduped = list(dict.fromkeys(reasons))
    escalation_required = level != "none"

    if escalation_required:
        logger.warning(
            "Post-execution escalation FLAGGED | level=%s | reasons=%s",
            level,
            deduped,
        )
    else:
        logger.info("Post-execution escalation CLEAR")

    return {
        "escalation_required": escalation_required,
        "escalation_level": level,
        "escalation_reasons": deduped,
    }
