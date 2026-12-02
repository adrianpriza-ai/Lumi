"""Message splitting and truncation."""

from __future__ import annotations

import threading

from lumi.util.text import (
    TELEGRAM_LIMIT,
    escape_html,
    escape_markdown,
    format_error,
    markdown_bold_to_html,
    markdown_code_to_html,
    markdown_table_to_html,
    sanitize_html,
    split_message,
    truncate,
    truncate_middle,
)


def test_short_text_is_one_chunk() -> None:
    assert split_message("hello") == ["hello"]


def test_empty_text_is_no_chunks() -> None:
    assert split_message("") == []


def test_splits_on_paragraphs() -> None:
    text = "\n\n".join(["word " * 30] * 20)
    chunks = split_message(text, 200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert "".join(chunks).replace("\n", "").startswith("word")


def test_every_chunk_respects_the_limit() -> None:
    text = "a" * 20000
    for limit in (50, 100, 1000, 4000):
        for chunk in split_message(text, limit):
            assert len(chunk) <= limit, f"limit {limit} violated"


def test_no_content_is_lost() -> None:
    text = "\n\n".join(f"paragraph {i} " + "x" * 50 for i in range(40))
    rebuilt = "".join(split_message(text, 300))
    for i in range(40):
        assert f"paragraph {i}" in rebuilt


def test_hard_split_for_unbroken_input() -> None:
    chunks = split_message("z" * 500, 100)
    assert len(chunks) >= 5
    assert all(len(c) <= 100 for c in chunks)


def test_html_tags_are_reopened_after_a_split() -> None:
    """A chunk cut inside <pre> must still parse on its own."""
    text = "<pre>" + "x" * 400 + "</pre>"
    chunks = split_message(text, 120)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.count("<pre>") == chunk.count("</pre>")
        assert chunk.count("<b>") == chunk.count("</b>")


def test_inline_tags_reopen_across_a_split() -> None:
    """Realistic nesting depth (a few tags) survives cuts at a small limit."""
    text = ("<b>bold " * 4) + ("body " * 80) + "end</b>"
    chunks = split_message(text, 120)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.count("<b>") == chunk.count("</b>")


def test_pathological_nesting_terminates_and_respects_the_limit() -> None:
    """Depth that cannot fit its own closers must not loop forever: chunks stay
    within the limit and the sender's plain-text fallback absorbs the mess."""
    text = "<b>bold " * 30 + "end</b>"
    chunks = split_message(text, 100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert "".join(chunks).count("<b>") >= 30


def test_a_tag_cut_in_half_is_not_balanced_away() -> None:
    """A literal partial tag (escaped by the sanitizer later) splits cleanly."""
    text = "word " * 60 + "<brken " + "word " * 60
    chunks = split_message(text, 100)
    assert "".join(chunks).replace("\n", "")


def test_stray_tag_with_attributes_is_not_counted() -> None:
    """Only the shapes the sanitizer keeps may be balanced."""
    text = '<b onclick="x">' + "y" * 300
    chunks = split_message(text, 100)
    assert all("</b>" not in chunk for chunk in chunks)


def test_never_splits_inside_a_fenced_code_block() -> None:
    block = "```python\n" + "print('x')\n" * 100 + "```"
    chunks = split_message("intro\n\n" + block, 300)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.count("```") % 2 == 0, "an unbalanced fence would break Telegram"
        assert len(chunk) <= 300


def test_unterminated_fence_is_balanced_across_chunks() -> None:
    """A code block larger than a message still has to render correctly."""
    body = "```\n" + "x" * 2000  # no closing fence at all
    chunks = split_message(body, 300)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.count("```") % 2 == 0
        assert len(chunk) <= 300


def test_fence_that_fits_closes_on_the_same_chunk() -> None:
    body = "a" * 100 + "\n```\nshort block\n```\n" + "b" * 300
    assert len(body) > 400  # otherwise there is nothing to split
    chunks = split_message(body, 400)
    assert len(chunks) > 1
    assert chunks[0].rstrip().endswith("```")


def test_word_boundaries_are_preferred() -> None:
    chunks = split_message("alpha beta gamma delta epsilon zeta", 20)
    assert all(not c.endswith("alph") for c in chunks)
    assert " ".join(chunks).split() == ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]


def test_default_limit_leaves_room_for_the_api() -> None:
    assert TELEGRAM_LIMIT == 4096


def test_pathological_markup_always_terminates() -> None:
    """Pins the infinite loop found by fuzzing: unbalanced tags plus an open
    fence could make the reopen prefix exactly as long as the cut, so
    ``remaining`` never shrank and ``split_message`` spun forever (which would
    wedge the bot's event loop, since `reply` calls it synchronously)."""
    text = (
        "<b>b`<b>````a a_\n><<pre>`</pre>>\n\n>#a```\n\n_<b><b><</b> &*<pre>#_"
        "</pre> b>xx<b>#</pre>\n ` *\n</pre>><#_\n\n</pre><_x\n````````</b>``*<"
    )
    results: list[list[str]] = []

    def run() -> None:
        results.append(split_message(text, 40))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "split_message did not terminate"
    assert results and results[0]
    assert all(len(chunk) <= 40 for chunk in results[0])


def test_markup_heavy_chunks_never_exceed_the_limit() -> None:
    """The fence branch reserved its own closing fence in ``suffix`` but the
    tag-closer check did not count it, so chunks came back up to four
    characters over the limit and Telegram rejected them."""
    text = (
        "<i><b><pre>*\n\n ```<pre><i><pre>```</pre>\n\n>\n\n<i>><pre>`<https://example.com\n"
        "<b>\n<b> </pre>`<</i>*<pre>`</pre> <i><pre></b><b>https://example.com</pre>```<b>a`a"
        "<pre><i>\n\nhttps://example.com```</i><pre>```</b>\nhttps://example.com\n&\n</pre>* "
        "<i>a<i>ahttps://example.com<i>a\n\n< <i>#</pre>></b><bb`a</i><pre>`&\nbb </pre></i>*>"
    )
    for limit in (20, 40, 80):
        chunks = split_message(text, limit)
        assert len(chunks) > 1
        assert all(len(chunk) <= limit for chunk in chunks), (
            f"limit {limit} violated: {[len(c) for c in chunks]}"
        )


# --------------------------------------------------------------------------- #
# truncation
# --------------------------------------------------------------------------- #


def test_truncate_leaves_short_text_alone() -> None:
    assert truncate("hello", 100) == "hello"


def test_truncate_marks_the_cut() -> None:
    result = truncate("x" * 500, 100)
    assert len(result) <= 100
    assert "truncated" in result


def test_truncate_never_returns_more_than_the_cap() -> None:
    """A cap smaller than the marker used to return the marker itself — 14
    characters for a 5-character budget — which is not a hard cap at all."""
    text = "abcdefghijklmnopqrstuvwxyz" * 4
    for cap in range(1, 30):
        result = truncate(text, cap)
        assert len(result) <= cap, f"cap {cap} returned {len(result)} chars: {result!r}"
    assert truncate("abcdefghij", 5) == "abcd…"
    assert truncate("abcdefghij", 1) == "…"


def test_truncate_middle_keeps_both_ends() -> None:
    result = truncate_middle("START" + "y" * 500 + "END", 100)
    assert result.startswith("START")
    assert result.endswith("END")
    assert len(result) <= 100


def test_the_last_chunk_closes_an_expandable_quote_with_a_valid_tag() -> None:
    """Telegram accepts </blockquote>, not </blockquote expandable>. The final
    chunk used to build its closer from the raw open-tag text, so a message
    ending inside an expandable quote was rejected and sent as plain text."""
    chunks = split_message("<blockquote expandable>" + "y" * 400, 120)
    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    joined = "".join(chunks)
    assert "</blockquote expandable>" not in joined
    assert joined.rstrip().endswith("</blockquote>")


def test_truncate_middle_never_returns_more_than_the_cap() -> None:
    """Same hard cap as ``truncate``: a marker longer than the budget used to
    come back whole, and ``keep == 0`` made ``text[-0:]`` append the entire
    string — returning *more* than the text it was asked to shorten."""
    text = "START" + "y" * 200 + "END"
    for cap in range(1, 30):
        result = truncate_middle(text, cap)
        assert len(result) <= cap, f"cap {cap} returned {len(result)} chars: {result!r}"
        assert result != text
    assert truncate_middle(text, 1) == "…"
    assert len(truncate_middle(text, 2)) <= 2


# --------------------------------------------------------------------------- #
# escaping
# --------------------------------------------------------------------------- #


def test_escape_markdown_escapes_the_dangerous_set() -> None:
    escaped = escape_markdown("a_b*c`d[e")
    for char in "_*`[":
        assert f"\\{char}" in escaped


def test_escape_leaves_ordinary_text_alone() -> None:
    assert escape_markdown("plain text 123") == "plain text 123"


# --------------------------------------------------------------------------- #
# Telegram HTML
# --------------------------------------------------------------------------- #


def test_escape_html_handles_the_three_reserved_characters() -> None:
    assert escape_html('a < b & c > "d"') == 'a &lt; b &amp; c &gt; "d"'
    assert escape_html("underscores_and_asterisks*stay*") == "underscores_and_asterisks*stay*"


def test_sanitize_html_passes_telegram_tags_through() -> None:
    text = "<b>bold</b> and <code>x_1</code> plus <pre>line1\nline2</pre>"
    assert sanitize_html(text) == text


def test_sanitize_html_keeps_the_expandable_quote() -> None:
    """The step feed's fold is a native Telegram quote, not a button; the one
    attribute Telegram adds to the whitelist survives, nothing else does."""
    text = "<blockquote expandable>one\ntwo</blockquote>"
    assert sanitize_html(text) == text
    assert sanitize_html("<blockquote collapsed>one</blockquote>").startswith("&lt;blockquote")
    assert sanitize_html("<blockquote>plain</blockquote>") == "<blockquote>plain</blockquote>"


def test_sanitize_html_escapes_stray_angle_brackets() -> None:
    assert "&lt;script&gt;" in sanitize_html("<script>alert(1)</script>")
    assert "2 &lt; 3" in sanitize_html("if 2 < 3 then ok")


def test_sanitize_html_escapes_bare_ampersands_but_not_entities() -> None:
    assert "R&amp;D" in sanitize_html("R&D at 5%")
    assert sanitize_html("a && b") == "a &amp;&amp; b"
    assert "&amp;amp;" not in sanitize_html("&amp;gt; already escaped")  # not double-escaped
    assert "&lt;" in sanitize_html("&lt; pre-escaped entity")


def test_sanitize_html_keeps_underscores_and_asterisks_visible() -> None:
    """The whole point: content the legacy Markdown mode choked on survives."""
    text = "saved to workspace/uploads/42/notes_test.txt, max_tokens = 4096"
    assert sanitize_html(text) == text


def test_sanitize_html_strips_tag_attributes() -> None:
    """A whitelisted tag carrying extra attributes is escaped into visible text."""
    text = '<b onclick="alert(1)">hi</b>'
    out = sanitize_html(text)
    assert out.startswith("&lt;b"), "the dangerous opener must become literal text"
    assert out.endswith("</b>")
    out = sanitize_html('see <a href="https://example.com/x">the page</a>')
    assert '<a href="https://example.com/x">' in out


def test_markdown_code_bridges_fences_and_spans() -> None:
    out = markdown_code_to_html("look:\n```python\nprint('hi')\n```\nand `x_1` inline")
    assert "<pre>print(&#39;hi&#39;)</pre>" in out or "<pre>print('hi')</pre>" in out
    assert "<code>x_1</code>" in out
    assert "```" not in out


def test_markdown_code_bridge_leaves_a_lone_backtick_alone() -> None:
    assert markdown_code_to_html("it's a ` mystery") == "it's a ` mystery"


def test_sanitize_plus_bridge_is_idempotent() -> None:
    """Escaped text sent through the pipeline again must not double-escape."""
    once = sanitize_html(markdown_code_to_html("a & b with `x < y`"))
    twice = sanitize_html(once)
    assert once == twice
    assert "&amp;amp;" not in twice


# --------------------------------------------------------------------------- #
# backticks through the bot's outbound pipeline
# --------------------------------------------------------------------------- #


def _formatted_reply(text: str) -> str:
    """The reply string the bot builds before splitting.

    Kept in the bot's order (code, then tables, then bold) so these tests fail
    if the passes are ever reordered or one is dropped.
    """
    return markdown_bold_to_html(markdown_table_to_html(markdown_code_to_html(text)))


def test_an_inline_span_becomes_code_not_a_literal_backtick() -> None:
    """A model writing Markdown inline code gets a real <code> span; the
    backticks themselves must not survive as visible characters."""
    assert _formatted_reply("run `ls -la` now") == "run <code>ls -la</code> now"


def test_an_unclosed_backtick_stays_literal_text() -> None:
    """One lone backtick is prose, not a code span: guessing where it should
    close would swallow the rest of the message into <code>."""
    text = "it's a ` mystery, not code"
    assert _formatted_reply(text) == text


def test_a_fenced_block_becomes_pre_and_the_fence_disappears() -> None:
    """A fence from smaller-model output has to reach Telegram as one block,
    with its contents escaped rather than parsed as markup. The sanitizer check
    is the sendable half: escaping must survive the final pass unchanged, so
    the entities are neither reverted nor escaped twice."""
    out = _formatted_reply('look:\n```python\nprint("<a & b>")\n```\nend')
    assert out == 'look:\n<pre>print("&lt;a &amp; b&gt;")</pre>\nend'
    assert sanitize_html(out) == out


def test_a_code_span_split_at_the_limit_is_balanced_on_every_chunk() -> None:
    """The formatter runs first and the splitter second, so a span wider than a
    message is cut inside <code>. Each chunk must close and reopen the tag:
    an unbalanced chunk is rejected by Telegram, and its text is lost."""
    body = "x" * 300
    chunks = split_message(_formatted_reply(f"see `{body}` here"), 120)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 120, f"limit violated: {len(chunk)} chars"
        assert chunk.count("<code>") == chunk.count("</code>")
    assert "".join(chunks).count("x") == len(body), "code content was dropped at a cut"


# --------------------------------------------------------------------------- #
# **bold** bridging
# --------------------------------------------------------------------------- #


def test_double_asterisk_becomes_bold() -> None:
    """The one Markdown habit models keep: rendered as real bold instead of
    literal asterisks that only "sometimes work"."""
    assert markdown_bold_to_html("this is **bold** text") == "this is <b>bold</b> text"


def test_bold_is_bridged_after_the_code_pass() -> None:
    out = markdown_bold_to_html(markdown_code_to_html("**run** then `ls **`"))
    assert "<b>run</b>" in out
    assert "<code>ls **</code>" in out  # asterisks in code are real ones


def test_pre_blocks_are_left_alone() -> None:
    text = "<pre>a**b</pre> and **c**"
    assert markdown_bold_to_html(text) == "<pre>a**b</pre> and <b>c</b>"


def test_uppercase_code_tags_are_left_alone() -> None:
    """Telegram accepts any letter case, so the code exclusion must too:
    ``<PRE>**text**</PRE>`` is code, not prose to bold."""
    assert markdown_bold_to_html("<PRE>**text**</PRE> and **c**") == (
        "<PRE>**text**</PRE> and <b>c</b>"
    )
    assert markdown_bold_to_html("<Code>a**b</Code>") == "<Code>a**b</Code>"


def test_code_tags_with_whitespace_are_left_alone() -> None:
    """The bold pass and sanitizer agree on optional whitespace before ``>``."""
    text = "<PrE >**inside pre**</pRe > and <cOdE\t>**inside code**</CoDe > and **out**"
    assert markdown_bold_to_html(text) == (
        "<PrE >**inside pre**</pRe > and <cOdE\t>**inside code**</CoDe > and <b>out</b>"
    )


def test_globs_and_lone_asterisks_stay_literal() -> None:
    assert markdown_bold_to_html("ls **/*.py and * star") == "ls **/*.py and * star"


def test_an_unclosed_pair_stays_literal() -> None:
    assert markdown_bold_to_html("**open forever") == "**open forever"


# --------------------------------------------------------------------------- #
# Markdown tables
# --------------------------------------------------------------------------- #


def test_markdown_table_becomes_an_aligned_pre_block() -> None:
    text = "Here you go:\n| Name | Age |\n|---|---|\n| Alice | 30 |\n| Bo | 7 |\ndone"
    out = markdown_table_to_html(text)
    assert out == (
        "Here you go:\n<pre>Name  | Age\n------+----\nAlice | 30 \nBo    | 7  </pre>\ndone"
    )


def test_table_without_outer_pipes_is_converted() -> None:
    out = markdown_table_to_html("x\nName | Age\n--- | ---\nAda | 36\ny")
    assert out.startswith("x\n<pre>")
    assert "36" in out


def test_table_separators_with_colons_and_short_dashes() -> None:
    out = markdown_table_to_html("| a | b |\n|:-:|-|")
    assert "<pre>" in out


def test_a_pipe_in_prose_is_not_a_table() -> None:
    text = "run `a | b` through it, or a && b"
    assert markdown_table_to_html(text) == text


def test_table_inside_a_code_block_is_left_alone() -> None:
    text = "```\n| a | b |\n|---|---|\n| 1 | 2 |\n```"
    out = markdown_code_to_html(text)
    assert markdown_table_to_html(out) == out  # already a <pre>; untouched


def test_table_cells_are_escaped() -> None:
    out = markdown_table_to_html("| x | y |\n|---|---|\n| a<b | c&d |")
    assert "a&lt;b" in out
    assert "c&amp;d" in out


def test_full_reply_pipeline_handles_a_table() -> None:
    """The order the bot composes: code, then tables, then bold — the table
    renderer strips bold markers from cells, and the bold pass protects the
    resulting <pre> block."""
    text = "**Summary**\n| key | val |\n|-----|-----|\n| a< | 1 |"
    out = markdown_bold_to_html(markdown_table_to_html(markdown_code_to_html(text)))
    assert "<b>Summary</b>" in out
    assert "<pre>" in out
    assert "a&lt;" in out
    assert "| key | val |" not in out


def test_html_table_markup_is_converted() -> None:
    """The shape a small model reaches for when told to 'write HTML':
    Telegram has no <table> tags, so unconverted it would render as escaped
    literal markup."""
    text = "<p>compare:</p>\n<table><tr><th>Name</th><th>Age</th></tr>\n<tr><td>Ada</td><td>36</td></tr></table>"
    out = markdown_table_to_html(text)
    assert "<table" not in out
    assert "<pre>Name | Age\n-----+----\nAda  | 36 </pre>" in out


def test_html_table_cells_keep_text_not_tags() -> None:
    text = "<table><tr><td><b>bold</b> &amp; more</td><td>x<br>y</td></tr></table>"
    out = markdown_table_to_html(text)
    assert "<b>" not in out
    assert "bold &amp; more" in out
    assert "x / y" in out


def test_markdown_table_cells_strip_bold_markers() -> None:
    """A model that bolds its header row must not end up with literal <b>
    tags inside the monospace block."""
    out = markdown_table_to_html("| **Name** | Age |\n|---|---|\n| Ada | 36 |")
    assert "**" not in out
    assert "<b>" not in out
    assert "Name | Age" in out


def test_html_table_inside_a_code_block_is_left_alone() -> None:
    out = markdown_code_to_html("```\n<table><tr><td>a</td></tr></table>\n```")
    assert markdown_table_to_html(out) == out


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #


def test_format_error_includes_the_type() -> None:
    assert format_error(ValueError("bad value")) == "ValueError: bad value"


def test_format_error_without_a_message() -> None:
    assert "KeyError" in format_error(KeyError())


def test_format_error_truncates_a_huge_message() -> None:
    """300 is the message cap, and the mark has to live inside it."""
    result = format_error(ValueError("x" * 5000))
    assert result.endswith("…")
    assert len(result) <= len("ValueError: ") + 300
