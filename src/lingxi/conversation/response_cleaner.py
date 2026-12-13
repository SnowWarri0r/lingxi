"""Post-process the extracted speech portion of a TurnOutput.

Even when we ask the LLM to put narration in JSON meta, it sometimes
still writes prose narration into the speech. This cleaner strips the
most recognisable artifacts from speech text BEFORE it reaches channels.

Input: parsed `speech` field (plain text, no JSON/delimiter)
Output: cleaned speech
"""

from __future__ import annotations

import re

# The name she calls herself by in place of 「我」, set once at startup from
# the persona's voice_baseline. Empty switches the sibling fix below off.
_SELF_NAME = ""


def set_self_name(name: str) -> None:
    global _SELF_NAME
    _SELF_NAME = name or ""


def _own_sibling(text: str) -> str:
    """Her name glued to 姐 is how other people address her.

    She refers to herself by name, so 「我姐」 comes out as 「可可姐」 — which
    a reader takes as someone calling her, not her sister — it went out in an
    opener. Told in the persona file to say 「可可的姐姐」, the model got it
    wrong more often (4/90 vs 0/90), so the fix is here. Quoted or after 叫/喊
    it is someone addressing her and stays.
    """
    if not _SELF_NAME:
        return text
    name = re.escape(_SELF_NAME)
    return re.sub(rf"(?<![「“『\"叫喊]){name}姐姐?(?!妹)",
                  f"{_SELF_NAME}的姐姐", text)


# Words/phrases that strongly signal a line is stage-direction, not dialogue.
# If a line consists (mostly) of these, we drop the whole line.
_NARRATION_MARKERS = (
    # Expression / body language
    "笑了笑", "轻笑", "微笑", "苦笑", "忍不住笑",
    "眨了眨眼", "眨眨眼",
    "点点头", "点了点头", "摇摇头", "摇了摇头",
    "皱了皱眉", "皱眉", "挑眉",
    "抬头", "低下头", "歪着头", "歪头",
    "看了看时间", "看了一眼", "扫了一眼",
    "停顿了一下", "停顿一下", "稍微停顿",
    "愣了一下", "愣一下", "愣住",
    "若有所思", "若有所思地", "沉思",
    "叹了口气", "叹气",
    "深呼吸", "倾身",
    # Expression phrases
    "带着", "露出", "闪过",
    # "说" with modifier
    "温和地说", "温暖地说", "轻声说", "小声说", "柔声说", "认真地说",
    "缓缓地说", "关心地说", "好奇地说", "有点困惑", "有些困惑", "有些不好意思",
    # Meta introductions
    "简单地介绍", "简单介绍", "自我介绍",
    "解释道", "补充道", "解释一下", "补充一下",
)

# Meta-commentary (AI self-awareness leaks)
_META_PATTERNS = [
    re.compile(r"^[^\n]*我是不是[^\n]*?(?:太|听起来|显得)[^\n]*?(?:客观|理性|严肃|冷静|正式|书面|AI|机器)[^\n]*?[?？]", re.MULTILINE),
    re.compile(r"^[^\n]*抱歉[^\n]*?(?:说话|表达|语气|用词)[^\n]*?(?:理性|客观|正式|文艺|诗意|书面|严肃)[^\n]*$", re.MULTILINE),
    re.compile(r"^[^\n]*(?:让我)?重新(?:说|组织|表达)一?(?:下|次)?[^\n]*$", re.MULTILINE),
    re.compile(r"^[^\n]*其实我(?:是|想|要)?想说[^\n]*$", re.MULTILINE),
]

# Internal-monologue leaks: the model produces retrospective thought-narration
# ("想起来 X 他问我 Y...") instead of dialogue. Two-part trigger required —
# a retrospective/inner-thought opener AND a third-person reference to the
# chat partner (or chat-history reference). Conservative on purpose: a bare
# "想起来" line could be legitimate dialogue ("想起来一件事 你猜怎么着")
# so we only drop when it pairs with the leak signal. Allow up to 12 chars
# between 他/她/对方 and 问/说/etc to catch "他昨天问我" / "她那时候说我"
# style leaks.
_MONOLOGUE_PATTERNS = [
    # Retrospective opener + third-person reference to user / chat history.
    # Negative lookahead at the START rules out lines that contain second-
    # person "你" or joint-pronoun "我们/咱们" — those are addressing the
    # user directly ("想起来你上次提到了...", "想到我们之前聊过的电影")
    # and must be preserved as legitimate follow-up dialogue.
    re.compile(
        r"^(?![^\n]*(?:你|我们|咱们))"
        r"[^\n]*?(?:想起来|想起|刚才(?:在想|想到|想起)|我注意到|我意识到|"
        r"突然想起|我突然想到|我发现自己)"
        r"[^\n]*?"
        r"(?:(?:他|她|对方)[^\n]{0,12}?(?:问|说|跟|对|和)我|聊起|提到了|聊过)"
        r"[^\n]*$",
        re.MULTILINE,
    ),
    # Bare "对方 ...问我 X" at line scope: the person she is talking to,
    # named in the third person. Only triggers when the line has no second-
    # person / joint pronoun anywhere. 他/她 are left out here: a persona with
    # a sister and bandmates says 「她最后问我…」 about them. Across 440
    # logged replies the bare 他/她 form cut two such stories and caught no
    # leak, and once took an opener's first bubble and sent the second alone.
    re.compile(
        r"^(?![^\n]*(?:你|我们|咱们))"
        r"[^\n]*?对方[^\n]{0,12}?(?:问|说|跟|对|和)我[^\n]*$",
        re.MULTILINE,
    ),
]

# AI-template phrases that signal client-service / explainer mode. Lines
# containing these get dropped wholesale (they're never dialogue). Borrowed
# from her-skill/anti_ai_rules.md, filtered to phrases we actually see leak.
_AI_PHRASE_BLACKLIST = (
    "希望这对你有帮助",
    "希望对你有帮助",
    "总的来说",
    "综上所述",
    "值得注意的是",
    "不难发现",
    "让我来为你",
    "我很乐意帮助",
    "作为一个人工智能",
    "作为一个语言模型",
    "作为一个 AI",
    "作为一个AI",
    "这是一个很好的问题",
    "这是个很好的问题",
    "我理解你的感受",
)

# Inline action-phrase at end of sentence: strip after the ending punctuation
_INLINE_TRAILING = re.compile(
    r"(?P<keep>[^\n]*?[。！？!?])\s+(?P<tail>[^\n]*)"
)


def _is_narration_line(line: str) -> bool:
    """Heuristic: does this line look like pure stage direction?"""
    stripped = line.strip()
    if not stripped:
        return False

    marker_hits = sum(1 for m in _NARRATION_MARKERS if m in stripped)
    if marker_hits == 0:
        return False

    # A line with a SENTENCE-ENDING punctuation mark is dialogue, even if it
    # contains narration vocabulary. Only drop when no full sentence.
    has_sentence_end = any(p in stripped for p in "。！？.!?")
    if has_sentence_end:
        return False

    # Pure narration: multiple markers OR short fragment with marker
    if marker_hits >= 2:
        return True
    if marker_hits >= 1 and len(stripped) < 30:
        return True
    return False


def _clean_inline_trailing(text: str) -> str:
    """Strip trailing narration that's stuck after a proper sentence."""
    result_lines = []
    for line in text.split("\n"):
        # If the line ends with a narration marker phrase after punctuation,
        # drop that tail
        m = _INLINE_TRAILING.match(line)
        if m:
            keep = m.group("keep")
            tail = m.group("tail")
            # Is the tail pure narration?
            tail_hits = sum(1 for marker in _NARRATION_MARKERS if marker in tail)
            has_tail_dialogue = any(p in tail for p in "？！?!")
            if tail_hits >= 1 and not has_tail_dialogue and len(tail) < 40:
                result_lines.append(keep)
                continue
        result_lines.append(line)
    return "\n".join(result_lines)


def clean_speech(text: str, *, fallback: bool = True) -> str:
    """Remove narration and meta-commentary from already-extracted speech.

    With `fallback`, text that cleans to nothing is returned as it came, so a
    whole reply is never lost. A single bubble sent ahead of the rest passes
    False: a paragraph that is all narration is dropped, as it would be
    inside the whole reply.
    """
    if not text:
        return text

    original = text

    # 1. Remove pure-narration lines
    lines = text.split("\n")
    kept = [line for line in lines if not _is_narration_line(line)]
    text = "\n".join(kept)

    # 2. Meta-commentary patterns
    for pat in _META_PATTERNS:
        text = pat.sub("", text)

    # 3. Inline trailing narration after a sentence
    text = _clean_inline_trailing(text)

    # 4. Strip leftover *stage-direction* markers
    text = re.sub(r"\*[^*\n]{1,60}\*\s*", "", text)

    # 4b. Strip parenthetical action narration — (蹭蹭你) / （尾巴搭你手腕）.
    #     The persona is told to wrap any in-bubble action in (), giving the
    #     model a *legal* place for its cat-physicality that we can then remove
    #     reliably. Only drop parens whose inner text has >=2 Han chars, so
    #     kaomoji like (>﹏<) / (^_^) / (｡･ω･｡) survive (they have ~0 Han chars).
    def _drop_action_paren(m: "re.Match") -> str:
        inner = m.group(1)
        han = len(re.findall(r"[一-鿿]", inner))
        return "" if han >= 2 else m.group(0)

    text = re.sub(r"[（(]([^（()）]{0,60})[)）]\s*", _drop_action_paren, text)

    # 5. Replace AI-style em-dash pauses with comma + space
    #    Catches: "——" (double), "—" (single), " -- " (spaced double).
    #    Keeps inline hyphens like "4-6 月" untouched.
    text = re.sub(r"\s*——+\s*", "，", text)
    text = re.sub(r"\s+—\s+", "，", text)
    text = re.sub(r"\s+--\s+", "，", text)

    # 6. Preserve `\n\n` as a multi-bubble marker (channel will split on
    #    it and send each piece as a separate IM message — mimics how real
    #    people send 2-3 short messages in a row instead of one long one).
    #    Collapse 3+ newlines to exactly two (paragraph break = bubble break).
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    if not text and fallback:
        text = original.strip()

    # 7. HARD FILTERS — applied last and bypass the fallback. If the entire
    #    output is internal-monologue or AI-template phrases, returning empty
    #    is correct: better to send nothing than to send a leak. Channels
    #    handle empty speech by skipping the bubble.
    for pat in _MONOLOGUE_PATTERNS:
        text = pat.sub("", text)

    if any(phrase in text for phrase in _AI_PHRASE_BLACKLIST):
        kept_lines = [
            line for line in text.split("\n")
            if not any(phrase in line for phrase in _AI_PHRASE_BLACKLIST)
        ]
        text = "\n".join(kept_lines)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return _own_sibling(text.strip())


def split_into_bubbles(speech: str, max_bubbles: int = 3) -> list[str]:
    """Split a cleaned speech into separate IM-message bubbles.

    Splits on `\\n\\n` (preserved by clean_speech). Each piece becomes one
    IM message. Drops empty pieces. If the model emits more than
    `max_bubbles` blank-line-separated paragraphs, overflow is **merged
    into the last allowed bubble** rather than discarded — capping limits
    the message COUNT but preserves all content.
    """
    if not speech:
        return []
    parts = [p.strip() for p in speech.split("\n\n") if p.strip()]
    if len(parts) <= max_bubbles:
        return parts
    head = parts[: max_bubbles - 1]
    # Merge overflow back together as the last bubble. Use single-space
    # join (not `\n\n`) so the merged content reads as one continuous
    # message instead of an embedded paragraph break.
    tail = " ".join(parts[max_bubbles - 1:])
    return head + [tail]
