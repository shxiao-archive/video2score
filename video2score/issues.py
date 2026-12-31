"""Structured issue definitions and classification: tags each alert with `code`, `severity`, and `auto_fixed`.

- `tab_issues.txt` keeps its original human-readable text unchanged;
- `tab_issues.json` preserves legacy `number`/`image`/`raw`/`seconds`/`issues` fields while adding
  `scope`/`severity`/`minor`/`items` so the server, UI, and internal logic share one classification
  instead of substring-matching Chinese strings everywhere;
- legacy `tab_issues.json` files missing the new fields are backfilled consistently by `normalize_entry`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SEVERITY_ORDER = {"error": 0, "warn": 1, "info": 2}


@dataclass(frozen=True)
class IssueItem:
    code: str
    severity: str  # "error" | "warn" | "info"
    auto_fixed: bool
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# (substring patterns, code, severity, auto_fixed); first matching rule wins.
_RULES: tuple[tuple[tuple[str, ...], str, str, bool], ...] = (
    # ---- Song-level / structural ----
    (("按视频时间估成",), "tempo_estimated", "warn", False),
    (("PDF 里没印",), "tempo_missing", "warn", False),
    (("里没读到，谱里缺了这",), "missing_measures", "error", False),
    (("始终没露全，谱里缺了这一小节",), "unseen_measure", "error", False),
    (("小节号多半是推出来的",), "high_inferred_numbers", "error", False),
    (("页面里还有没收进来的谱行",), "uncollected_page_row", "error", False),
    (("MusicXML 自检没做完",), "xml_self_check", "error", False),
    # ---- Entire measure unreadable ----
    (("小节图读不出", "没有 TAB"), "unreadable_measure", "error", False),
    # ---- Auto-fixed (likely correct) ----
    (("按拍号修正：",), "meter_fixed", "info", True),
    (("TAB 上没读到的音，",), "head_filled", "info", True),
    (("，最后的闷音按 ",), "meter_mute_extended", "info", True),
    # ---- Placeholder rests (often paired with auto-fixes above; still need review if standalone) ----
    (("先用休止占位",), "missing_tab_placeholder", "warn", False),
    # ---- Errors requiring careful review ----
    (("时值超出：",), "meter_overflow", "error", False),
    (("五线谱符头和 TAB 品位对不上",), "head_tab_mismatch", "error", False),
    (("整小节写成休止，但 TAB 上有像数字的墨迹",), "rest_has_tab_ink", "error", False),
    (("带括号的音和前一个音不在同一弦同一品",), "paren_tie_mismatch", "error", False),
    (("MusicXML 自检：",), "xml_self_check", "error", False),
    (("TAB 有音、没找到符干", "TAB 有音、五线谱没对上", "有符干、TAB 数字没读到"), "stem_tab_unmatched", "error", False),
    # ---- General warnings ----
    (("时值不足", "补了休止"), "meter_underflow_rest", "warn", False),
    (("读到拍号", "没采用"), "meter_rejected", "warn", False),
    (("下一小节又印了",), "meter_inferred", "warn", False),
    (("合并休止的号没读出来",), "multirest_inferred", "warn", False),
    (("合并休止印的小节数上半截被切掉了",), "multirest_cut", "warn", False),
    (("合并休止没有展开",), "multirest_unexpanded", "warn", False),
    (("上方印着房子记号",), "ending_bracket", "warn", False),
    (("只写了开头的速度",), "tempo_change", "warn", False),
    (("反复线上方印的遍数看不清",), "repeat_times_unclear", "warn", False),
    (("按前一个音补成重复音",), "repeat_note_filled", "warn", False),
    (("推弦箭头没印推多少",), "bend_size_assumed", "warn", False),
    (("去掉了延音", "补上", "只有终点，去掉了", "只有起点，去掉了", "连音括号只有一头"), "pair_repaired", "warn", False),
)


def classify_issue(text: str) -> IssueItem:
    """Classify an issue text string into a structured `IssueItem`."""
    for patterns, code, severity, auto_fixed in _RULES:
        if len(patterns) == 2 and code in ("meter_underflow_rest", "meter_rejected"):
            matched = all(part in text for part in patterns)
        else:
            matched = any(part in text for part in patterns)
        if matched:
            return IssueItem(code=code, severity=severity, auto_fixed=auto_fixed, text=text)
    return IssueItem(code="other", severity="warn", auto_fixed=False, text=text)


def is_minor(items: list[IssueItem]) -> bool:
    """Return True if all alerts in this measure were auto-fixed (including placeholder rests resolved by auto-fixes); mixed alerts still require review."""
    fixed = [item.auto_fixed for item in items]
    return any(fixed) and all(done or item.code == "missing_tab_placeholder" for done, item in zip(fixed, items))


def worst_severity(items: list[IssueItem]) -> str:
    if not items:
        return "info"
    return min((item.severity for item in items), key=lambda level: SEVERITY_ORDER.get(level, 9))


def build_entry(
    texts: list[str],
    *,
    number: int | None = None,
    image: str | None = None,
    raw: str | None = None,
    seconds: float | None = None,
    scope: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured entry for `tab_issues.json`, maintaining full backwards compatibility with legacy fields."""
    items = [classify_issue(text) for text in texts]
    resolved_scope = scope or ("song" if number is None else "measure")
    entry: dict[str, Any] = {
        "number": number,
        "image": image,
        "scope": resolved_scope,
        "severity": worst_severity(items),
        "minor": is_minor(items),
        "issues": list(texts),
        "items": [item.to_dict() for item in items],
    }
    if raw is not None or number is not None:
        entry["raw"] = raw
    if seconds is not None or number is not None:
        entry["seconds"] = seconds
    if extra:
        entry.update(extra)
    return entry


def normalize_entry(raw_entry: dict[str, Any]) -> dict[str, Any]:
    """Populate missing structured fields on legacy or new `tab_issues.json` entries without dropping any original fields."""
    texts = list(raw_entry.get("issues") or [])
    raw_items = raw_entry.get("items")
    if isinstance(raw_items, list) and raw_items and all(isinstance(item, dict) and "code" in item for item in raw_items):
        items = [
            IssueItem(
                code=str(item["code"]),
                severity=str(item.get("severity") or "warn"),
                auto_fixed=bool(item.get("auto_fixed", False)),
                text=str(item.get("text") or ""),
            )
            for item in raw_items
        ]
    else:
        items = [classify_issue(text) for text in texts]
    entry = dict(raw_entry)
    entry.setdefault("scope", "song" if entry.get("number") is None else "measure")
    entry["items"] = [item.to_dict() for item in items]
    entry["severity"] = raw_entry.get("severity") or worst_severity(items)
    entry["minor"] = raw_entry["minor"] if isinstance(raw_entry.get("minor"), bool) else is_minor(items)
    return entry
