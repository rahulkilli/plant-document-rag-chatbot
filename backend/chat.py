"""
Chat handler — the core question-answering pipeline: query understanding,
retrieval, prompt construction, answer generation, and the several
verification/retry passes that catch a small free model's mistakes before
they reach the user.

Split out of app.py.
"""
import difflib
import re
import traceback

import db  # SQLite logging module
from llm import llm_generate, resolve_followup_query, rewrite_query_for_search
from search import hybrid_retrieve, rerank_documents, text_signature

# im['caption'] is built for retrieval/LLM-context use, not display: it's an
# internal type prefix ("Vector visual / callout / diagram: ", "Diagram: ")
# followed by whatever raw PDF text fell inside the image's crop region, plus
# an optional appended AI-generated description ("... | AI View: <text>").
_CAPTION_PREFIX_RE = re.compile(r"^(Vector visual / callout / diagram|Diagram)\s*:\s*", re.I)


def _caption_body(raw_caption: str) -> str:
    """Strip the internal type prefix, returning just the caption's own text
    (the AI View suffix, if present, is left in place — callers that only
    want the pre-AI-View portion split on " | AI View: " separately)."""
    return _CAPTION_PREFIX_RE.sub("", raw_caption or "").strip()


def _caption_labels_figure(raw_caption: str, fig_num: str) -> bool:
    """True only if `raw_caption` actually LABELS the image as Figure
    `fig_num` — not merely mentions it somewhere in a longer passage.

    The raw text captured inside an image's crop can be an unrelated
    paragraph that happens to reference a figure number in passing (e.g. a
    comprehension-check question asking "the correct statement... regarding
    Fig 3.51", cropped from a totally different part of the page than any
    Figure 3.51 itself). A genuine figure caption consistently puts the
    "Fig N.N" label as the very first thing in the crop's text, so requiring
    the match to fall near the start of the (prefix-stripped) caption filters
    out those false positives while still matching real captions.
    """
    body = _caption_body(raw_caption).split(" | AI View: ", 1)[0]
    lead = body[:40]
    return bool(re.search(r"\bfig(?:ure)?\.?\s*" + re.escape(fig_num) + r"\b", lead, flags=re.I))


def _display_caption(raw_caption: str, max_len: int = 140) -> str:
    """Turn an image's internal caption into something fit to show a user
    under a thumbnail — see _CAPTION_PREFIX_RE's comment for why the raw
    string isn't shown as-is."""
    caption = raw_caption or ""
    if " | AI View: " in caption:
        # Prefer the AI-generated description — an actual natural-language
        # sentence — over the raw surrounding-text portion before it.
        ai_part = caption.split(" | AI View: ", 1)[1].strip()
        if ai_part:
            caption = ai_part
    else:
        caption = _caption_body(caption)
    caption = caption.strip()
    if len(caption) > max_len:
        caption = caption[:max_len].rstrip() + "..."
    return caption


def select_context_chunks(ranked, max_context, small_chunk_budget=6000, hard_cap_factor=3):
    """Pick the chunks that go to the answering AI, from a best-first list of
    (chunk, score) pairs.

    Two rules, neither tied to any particular document or question:
      1. Each distinct text is used once. Copies add nothing but do fill the
         limited slots (a book that repeats one screenshot on many pages used
         to send the AI eight identical-looking chunks).
      2. The limit is meant to bound the amount of text sent, not the number
         of chunks. When the first `max_context` chunks are tiny (a few hundred
         characters each, like OCR text from an image) they use only a sliver
         of the budget, so more chunks are added until roughly
         `small_chunk_budget` characters are reached, capped at
         `hard_cap_factor` x `max_context` chunks. Normal-sized chunks already
         exceed that budget, so for ordinary documents nothing changes.
    """
    picked, seen, chars = [], set(), 0
    for c, _ in ranked:
        sig = text_signature(c.get("text", ""))
        if sig in seen:
            continue
        if len(picked) >= max_context and (
            chars >= small_chunk_budget or len(picked) >= max_context * hard_cap_factor
        ):
            break
        seen.add(sig)
        picked.append(c)
        chars += len(c.get("text", ""))
    return picked


# =============================================================
# CHAT HANDLER
# =============================================================
def chat_handler(query, history, chunks, images, embs, bm25, log_chat=True):
    # log_chat=False is for internal self-checks (e.g. testing whether a
    # suggested question is answerable) so they don't show up as real chats.
    if history is None:
        history = []
    # The frontend replaces its message list with the returned history, so
    # every return path must include the user's turn, errors included.
    user_turn = {"role": "user", "content": query}
    if not chunks or embs is None:
        history.append(user_turn)
        history.append({"role": "assistant", "content": "⚠️ Please upload and process a PDF document first."})
        return history, "", []

    try:
        # Displayed chat history always shows exactly what the user typed —
        # only the working copy used for search/answering below gets
        # rewritten, so a resolved "What language does Nidhi speak?" never
        # confusingly replaces the "she" the user actually asked with.
        original_query = query
        query = resolve_followup_query(query, history)
        if query != original_query:
            print(f"[FOLLOWUP RESOLVE] {original_query!r} -> {query!r}")

        doc_vocab = set()
        doc_case_map = {}
        for c in chunks:
            doc_vocab.add(c['concept'].lower())
            for w in re.findall(r'\b[A-Za-z]{3,}\b', c.get('concept', '')):
                doc_case_map.setdefault(w.lower(), w)
            for word in re.findall(r'\b[a-zA-Z]{3,}\b', c['text'].lower()):
                doc_vocab.add(word)
                if len(doc_vocab) > 60000:
                    break
            for w in re.findall(r'\b[A-Z]{2,}\b', c['text']):
                doc_case_map.setdefault(w.lower(), w)
            if len(doc_vocab) > 60000:
                break

        corrected_words = []
        vocab_list = list(doc_vocab)
        for word in query.lower().split():
            clean_w = word.strip(".,?!;:'\"()[]{}<>")
            if clean_w in doc_vocab or len(clean_w) <= 4:
                corrected_words.append(doc_case_map.get(clean_w, clean_w))
                continue
            matches = difflib.get_close_matches(clean_w, vocab_list, n=1, cutoff=0.9)
            if matches:
                corrected_words.append(doc_case_map.get(matches[0], matches[0]))
            else:
                corrected_words.append(clean_w)
        search_query = " ".join(corrected_words)

        query_lower = search_query.lower()
        query_words_set = set(query_lower.split())
        visual_keywords = {"picture", "image", "diagram", "figure", "photo", "show", "visual", "pic", "draw", "schematic", "map", "chart", "graph"}
        question_keywords = {"what", "how", "where", "why", "when", "who", "which", "explain", "advantages", "disadvantages", "adv", "define", "describe", "difference", "compare"}
        table_query_words = {
            "table", "chart", "specification", "specifications", "spec", "specs",
            "terminal", "terminals", "quick", "checks", "fault", "batching",
            "flowmeter", "rate", "product", "relay", "modbus", "troubleshooting"
        }
        is_table_like_query = any(w in query_lower for w in table_query_words)

        # "Summary"/"overview" requests were previously misrouted into
        # STAGE3_GENERAL, which treats the query as a TOPIC NAME to search
        # the document for — so it would literally search for the word
        # "summary" inside the document's own text, find nothing, and answer
        # "No info in document." This is a distinct intent (describe the
        # WHOLE document) and gets its own retrieval strategy below.
        summary_keywords = {"summary", "summarize", "summarise", "overview", "gist",
                             "tldr", "brief", "recap", "synopsis", "abstract"}
        is_summary_query = (
            any(sk in query_words_set for sk in summary_keywords)
            or "key points" in query_lower or "main points" in query_lower
            or "in short" in query_lower
        )

        is_stage1_visual = any(vk in query_words_set for vk in visual_keywords)
        is_stage2_question = any(qk in query_words_set for qk in question_keywords) or "?" in query_lower or is_table_like_query

        # Hybrid query understanding: the keyword rules above are fast and
        # free, and correct for most questions, but they can mis-fire (two
        # signals true at once, e.g. a visual keyword AND a question word) or
        # under-fire (none of the tracked keywords present, silently falling
        # through to the STAGE3_GENERAL default). Only in those ambiguous
        # cases — not every query — fall back to one small LLM call to
        # actually classify the intent, the same way hybrid_retrieve()
        # combines two complementary signals instead of trusting either
        # alone. If the call fails or returns something unparseable, the
        # keyword-based result above is kept as-is.
        _signal_count = sum([is_summary_query, is_stage1_visual, is_stage2_question])
        if _signal_count == 0 or _signal_count >= 2:
            try:
                _cls_raw = llm_generate(
                    [{
                        "role": "user",
                        "content": (
                            "Classify the intent of this question about a technical PDF "
                            "document into EXACTLY ONE of these labels:\n"
                            "SUMMARY - asks for an overview/summary of the whole document\n"
                            "VISUAL - asks to see or explain a specific image, diagram, figure, or picture\n"
                            "QUESTION - asks a specific factual question with a definite answer\n"
                            "GENERAL - asks for everything the document says about a named topic\n\n"
                            f"Question: {query}\n\n"
                            "Reply with ONLY the single label word, nothing else."
                        ),
                    }],
                    max_tokens=10,
                    temperature=0.0,
                )
                _cls = re.sub(r"[^A-Z]", "", (_cls_raw or "").strip().upper())
                if _cls in {"SUMMARY", "VISUAL", "QUESTION", "GENERAL"}:
                    is_summary_query = _cls == "SUMMARY"
                    is_stage1_visual = _cls == "VISUAL"
                    is_stage2_question = _cls == "QUESTION"
                    print(f"[QUERY UNDERSTANDING] Ambiguous ({_signal_count} keyword signals) -> LLM classified as {_cls}")
            except Exception as _e:
                print(f"[QUERY UNDERSTANDING] LLM classification fallback failed, keeping keyword-based result: {_e}")

        if is_summary_query:
            mode = "STAGE0_SUMMARY"
            max_context = 30
            system_prompt = (
                "You are a technical assistant summarizing a plant/engineering document. "
                "Using ONLY the provided CONTEXT (representative excerpts sampled across "
                "the whole document), write a clear, organized summary covering:\n"
                "- What the document is about (its overall subject/purpose)\n"
                "- The main sections/topics/systems it covers\n"
                "- Key components, procedures, or specifications it describes\n"
                "- Any especially important warnings or figures, if present\n\n"
                "STRICT RULES:\n"
                "1. Base the summary only on the CONTEXT given — do not invent content "
                "the excerpts don't support.\n"
                "2. Organize with short headers or bullet points, not one long paragraph.\n"
                "3. Keep it a genuine overview, not an exhaustive dump of every detail.\n"
                "4. Cite [Page X] after major points where useful.\n"
                "5. NO OUTSIDE KNOWLEDGE."
            )
        elif is_stage1_visual:
            mode = "STAGE1_VISUAL"
            max_context = 7
            system_prompt = (
                "You are a strict technical assistant. You must ONLY use the provided CONTEXT.\n"
                "The user is asking about a specific visual (image, diagram, picture, graph, chart, etc.) "
                "and wants it properly explained, not just located.\n"
                "1. Explain what the visual depicts: its subject, the components/parts/axes/labels it "
                "shows, and any values, trends, or relationships that are described in the context.\n"
                "2. If the context gives a caption or surrounding text for the visual, use it to explain "
                "what the reader is looking at in plain terms, as if walking them through the image.\n"
                "3. Use bullet points if there are multiple distinct elements to explain.\n"
                "4. If the visual or topic is not in the context, say exactly: 'No info in document.'\n"
                "5. Cite with [Page X] after each fact.\n"
                "6. NO OUTSIDE KNOWLEDGE. NO HALLUCINATION. Do not guess at details the context does not "
                "actually describe — explain only what is supported by the context."
            )
        elif is_stage2_question:
            mode = "STAGE2_QUESTION"
            max_context = 8
            system_prompt = (
                "You are a STRICT document-grounded PDF assistant. Use ONLY the provided CONTEXT.\n"
                "Do not use memory, training knowledge, assumptions, or information from other documents.\n\n"
                "CRITICAL RULES:\n"
                "1. Every fact in the answer must be directly supported by the provided CONTEXT.\n"
                "2. If NOTHING in the CONTEXT is relevant to the question, say exactly: No info in document.\n"
                "2b. EXCEPTION for 'why'/'what is the reason'/'what causes' questions: if the CONTEXT states "
                "the directly relevant rule, requirement, or fact but does NOT explain the reason behind it, "
                "do NOT say 'No info in document' — instead say the document doesn't explain why, then state "
                "the relevant rule/fact exactly as written in the CONTEXT. Never invent a reason that isn't "
                "in the CONTEXT.\n"
                "2c. EXCEPTION for questions about the document ITSELF (who wrote/published/owns it, its "
                "copyright, version, or revision history): a copyright notice, 'All Rights Reserved' line, "
                "or organization name in the CONTEXT DOES answer who is behind the document, even though it "
                "won't literally say 'author' or 'written by' — state that organization as the answer instead "
                "of saying 'No info in document' just because those exact words are missing. This is the same "
                "principle as every other rule here: judge whether the CONTEXT answers the actual question "
                "being asked, not just whether the question's exact wording appears in it.\n"
                "2d. EXCEPTION for a question with multiple distinct parts: if the CONTEXT answers SOME parts "
                "but is genuinely silent on others, answer the part(s) it supports and say plainly that the "
                "rest isn't covered — never withhold an answer you DO have just because another part of the "
                "same question couldn't be answered.\n"
                "3. Do NOT invent product names, model numbers, relay names, register names, constants, capacities, or specifications.\n"
                "4. Do NOT mix information from different tables, pages, products, manuals, or sections.\n"
                "5. If the user asks about a table, answer ONLY from the table whose title/heading matches the user question.\n"
                "6. If multiple unrelated tables are present in CONTEXT, ignore all tables that do not match the asked topic.\n"
                "7. For product specifications, only report rows that appear under the Product specifications table.\n"
                "8. Copy numbers, units, names, headings, and technical terms exactly as written in the CONTEXT.\n"
                "9. Cite [Page X] after every bullet or fact.\n"
                "10. Keep the answer concise and do not add explanations beyond the document.\n\n"
                "ANSWER FORMAT:\n"
                "- Use bullet points for multiple facts.\n"
                "- If answering from a table, preserve the table topic and row meaning.\n"
                "- If unsure, say: No info in document."
            )
        else:
            mode = "STAGE3_GENERAL"
            max_context = 12
            system_prompt = (
                "You are a strict technical assistant. The user gave a TOPIC NAME and wants "
                "EVERYTHING the document says about it. Use ONLY the provided CONTEXT.\n\n"
                "MANDATORY STRUCTURE — produce ALL of these sections that apply:\n"
                "**Definition / Description:** 1-2 sentences quoting the document's definition.\n"
                "**Purpose / Use:** what is it used for, where it is applied.\n"
                "**Components / Units:** list EVERY component or treatment unit mentioned, with any specs.\n"
                "**Design Criteria / Parameters:** list EVERY numerical value, dimension, retention time, "
                "percentage, capacity, etc. that the document gives for THIS topic.\n"
                "**Examples / Locations:** real-world installations or examples named.\n"
                "**Advantages / Disadvantages:** any pros or cons mentioned.\n"
                "**Other Notes:** anything else the document says about the topic.\n\n"
                "STRICT RULES:\n"
                "1. BE EXHAUSTIVE. Do NOT skip details. If the document lists 5 components, list all 5. "
                "If it gives retention times for each, include them all.\n"
                "2. CRITICAL — TOPIC BOUNDARY: Only use facts from chunks whose section heading or main "
                "subject is THIS topic. If a chunk in the CONTEXT discusses a DIFFERENT system (e.g. "
                "twin drain values when asked about DEWATS), IGNORE it entirely. Do not blend systems.\n"
                "3. Numbers, units, and names must be COPIED VERBATIM from the context. Never round, "
                "never paraphrase a number.\n"
                "4. Cite [Page X] after every fact or bullet.\n"
                "5. If the topic is not in the context, output exactly: 'No info in document.'\n"
                "6. NO OUTSIDE KNOWLEDGE. NO HALLUCINATION. NO MIXING TOPICS."
            )

        # A single retrieval pass over the whole question works fine for a
        # simple, single-topic question, but dilutes badly on a compound one
        # ("what forms do I submit, AND what percentage should I apply for")
        # — both halves compete inside one query instead of each getting a
        # real shot at matching its own section of the document. Retrieving
        # once per rewritten sub-query and merging covers both halves.
        sub_queries = rewrite_query_for_search(search_query)
        if len(sub_queries) > 1:
            # Each sub-query's hybrid_retrieve() call already reranks its
            # candidates against that exact sub-query — that score IS "how
            # well does this chunk answer this specific sub-question", which
            # is exactly what's needed here. Re-running a fresh rerank pass
            # over the merged pool afterwards would just repeat that work
            # (spending more CPU on a small server for the same
            # answer) and, worse, scoring against the original messy compound
            # question instead would wash out a chunk that's a perfect match
            # for only ONE sub-question — so those already-computed
            # per-sub-query scores are kept directly, taking each chunk's
            # BEST score across the sub-queries it appeared in.
            seen_ids = set()
            top_chunks = []
            chunk_scores = {}
            for sq in sub_queries:
                sq_chunks, sq_scores = hybrid_retrieve(sq, chunks, embs, bm25, top_k=25)
                for c, s in zip(sq_chunks, sq_scores):
                    key = id(c)
                    if key not in seen_ids:
                        seen_ids.add(key)
                        top_chunks.append(c)
                    chunk_scores[key] = max(chunk_scores.get(key, -1.0), s)
            text_scores = [chunk_scores[id(c)] for c in top_chunks]
        else:
            # Single-query path: hybrid_retrieve() already reranked these
            # exact chunks against this exact query, so its scores are
            # reused as-is instead of paying for a second identical rerank
            # call that would return the same ranking.
            top_chunks, text_scores = hybrid_retrieve(search_query, chunks, embs, bm25, top_k=25)
        scored_chunks = sorted(zip(top_chunks, text_scores), key=lambda x: x[1], reverse=True)

        STOP = {"what","is","the","a","an","of","and","in","to","for","with","on","by","at",
                "are","tell","me","about","please","explain","describe","define","show",
                "give","do","does","can","you","i","my","our","this","that","these","those",
                "how","why","when","where","which","who","whom","whose","used","use",
                "especially","particularly","mainly","also","there","they","them","its",
                "be","been","was","were","has","have","had","will","would","could","should"}
        raw_key_terms = [w for w in re.findall(r"[a-zA-Z]{3,}", search_query.lower()) if w not in STOP]
        # A section/figure/table number like "8.1" is dropped by the
        # alphabetic-only regex above, even though it's often the single
        # most distinguishing word in the question ("What is Table 8.1
        # about?"). Without it, a query that's otherwise just generic words
        # ("table", "about") looks entirely generic downstream and can trip
        # the is_generic_spec_query fallback meant for a totally different,
        # unnumbered kind of question.
        #
        # normalized_text() below turns "8.1" into "8 1" (every non-alnum
        # char becomes a space) before any matching happens, so the term
        # itself has to use that same "8 1" form — a "." or "-" here would
        # never match anything, since the blob it's compared against never
        # contains a literal dot or dash.
        raw_key_terms += [
            n.replace(".", " ").replace("-", " ")
            for n in re.findall(r"\d+\.\d+|\d+-\d+", search_query)
        ]
        key_terms = []
        for w in raw_key_terms:
            if w not in key_terms:
                key_terms.append(w)
        query_phrase = " ".join(key_terms)

        is_table_query = is_table_like_query

        generic_spec_words = {
            "product", "products", "specification", "specifications", "spec", "specs",
            "table", "tables", "chart", "charts", "data", "datasheet", "datasheets"
        }
        non_generic_terms = [t for t in key_terms if t not in generic_spec_words]
        is_generic_spec_query = (
            is_table_query
            and len(key_terms) > 0
            and len(non_generic_terms) == 0
        )

        def normalized_text(value):
            value = str(value or "").lower()
            value = re.sub(r"[^a-z0-9]+", " ", value)
            return re.sub(r"\s+", " ", value).strip()

        def chunk_search_blob(chunk):
            return normalized_text(f"{chunk.get('concept', '')} {chunk.get('text', '')}")

        def phrase_matches_blob(blob):
            if not query_phrase:
                return False
            phrase_re = r"\b" + r"\s+".join(re.escape(t) + r"s?" for t in key_terms) + r"\b"
            return re.search(phrase_re, blob) is not None

        def term_variants(term):
            variants = {term}
            if term.endswith("ies") and len(term) > 4:
                variants.add(term[:-3] + "y")
            if term.endswith("es") and len(term) > 4:
                variants.add(term[:-2])
            if term.endswith("s") and len(term) > 3:
                variants.add(term[:-1])
            else:
                variants.add(term + "s")
                variants.add(term + "es")
            return variants

        def key_term_hits(chunk):
            if not key_terms:
                return 1
            blob = chunk_search_blob(chunk)
            hits = 0
            for t in key_terms:
                if any(re.search(r"\b" + re.escape(v) + r"\b", blob) for v in term_variants(t)):
                    hits += 1
            return hits

        def chunk_heading_matches(chunk):
            if not key_terms:
                return True
            concept_l = normalized_text(chunk.get("concept", ""))
            return phrase_matches_blob(concept_l) or any(
                any(re.search(r"\b" + re.escape(v) + r"\b", concept_l) for v in term_variants(t))
                for t in key_terms
            )

        def lexical_score(chunk):
            blob = chunk_search_blob(chunk)
            score = key_term_hits(chunk)
            if phrase_matches_blob(blob):
                score += 4
            if chunk_heading_matches(chunk):
                score += 3
            if chunk.get("type") in {"table", "image_meta"}:
                score += 1
            return score

        def table_topic_matches(chunk):
            if not is_table_query or not key_terms:
                return True

            concept_l = normalized_text(chunk.get("concept", ""))
            text_l_raw = str(chunk.get("text", ""))
            text_l = text_l_raw.lower()
            blob = normalized_text(f"{chunk.get('concept', '')} {chunk.get('text', '')}")

            if is_generic_spec_query:
                exact_anchor = (
                    re.search(r"\bproduct\s+specifications?\b", concept_l) is not None
                    or re.search(r"\bproduct\s+specifications?\b", blob[:500]) is not None
                )
                has_spec_content = (
                    chunk.get("type") == "table"
                    or "parameter" in text_l
                    or "nominal" in text_l
                    or re.search(r"\d+\s*(?:mm|kg/cm|bar|°c|˚c|m/s|psi|hz|v|a|w)\b", text_l) is not None
                )
                return exact_anchor and has_spec_content

            hits = sum(1 for t in key_terms if re.search(r"\b" + re.escape(t) + r"s?\b", blob))
            required_hits = max(1, min(len(key_terms), 2))
            return hits >= required_hits

        if is_table_query:
            scored_chunks = [(c, s) for c, s in scored_chunks if table_topic_matches(c)]

        # Rerank scores are sigmoid-squashed to 0-1 relevance probabilities (unlike raw
        # cross-encoder logits), so these floors are small positive
        # numbers that preserve the old strictness ordering (STAGE2 tightest,
        # STAGE1 most permissive) rather than large negative ones.
        if mode == "STAGE2_QUESTION":
            RERANK_FLOOR = 0.02
            text_min = max(1, len(key_terms) // 2) if key_terms else 0
        elif mode == "STAGE3_GENERAL":
            RERANK_FLOOR = 0.01
            text_min = 1
        else:
            RERANK_FLOOR = 0.005
            text_min = 1 if key_terms else 0

        def chunk_passes(c, s):
            if not key_terms:
                return True
            lx = lexical_score(c)
            if lx >= max(2, min(len(key_terms), 2)):
                return True
            # A chunk with little/no literal keyword overlap used to be
            # rejected outright even when the reranker was highly
            # confident it's the right match — the keyword check was an
            # equal gate alongside semantic relevance, not a secondary
            # signal. A high-confidence score (> 0.5) is now trusted on its
            # own, so a semantically-right but differently-worded chunk
            # isn't thrown out just for not repeating the question's words.
            if s > 0.5:
                return True
            return s > RERANK_FLOOR and (chunk_heading_matches(c) or key_term_hits(c) >= text_min)

        filtered = [(c, s) for c, s in scored_chunks if chunk_passes(c, s)]

        if key_terms:
            fallback_candidates = [(c, lexical_score(c)) for c in chunks]
            if is_table_query:
                fallback_candidates = [(c, lx) for c, lx in fallback_candidates if table_topic_matches(c)]
            fallback_candidates = [(c, lx) for c, lx in fallback_candidates if lx >= max(2, min(len(key_terms), 2))]
            fallback_candidates.sort(key=lambda x: (x[1], -int(x[0].get("page", 10**9))), reverse=True)
            fallback_chunks = [c for c, _ in fallback_candidates[:max_context * 3]]
            seen = {(id(c), c.get("page"), c.get("type"), c.get("text", "")[:80]) for c, _ in filtered}
            for c in fallback_chunks:
                key = (id(c), c.get("page"), c.get("type"), c.get("text", "")[:80])
                if key not in seen:
                    filtered.append((c, 0.0))
                    seen.add(key)

        if is_table_query:
            filtered = [(c, s) for c, s in filtered if table_topic_matches(c)]

        topic_missing = len(filtered) == 0
        if topic_missing:
            final_top_chunks = []
        else:
            final_top_chunks = select_context_chunks(filtered, max_context)

        if mode == "STAGE0_SUMMARY":
            # A summary needs breadth across the WHOLE document, not the
            # keyword-driven retrieval above (which is built to find chunks
            # about a specific named topic, not to sample broadly). Evenly
            # sample chunks by position so early/middle/late sections are all
            # represented, instead of using whatever happened to rerank
            # highest against the literal words "summary"/"overview".
            text_like = [c for c in chunks if c.get("type") in ("text", "table")]
            pool = text_like if text_like else chunks
            sample_n = min(max_context, len(pool))
            step = max(1, len(pool) // sample_n) if sample_n else 1
            final_top_chunks = pool[::step][:sample_n]
            topic_missing = len(final_top_chunks) == 0

        final_rel_imgs = []
        final_rel_tabs = []
        if not topic_missing:
            if images and mode in {"STAGE1_VISUAL", "STAGE3_GENERAL"}:
                # Include each image's OCR'd text alongside its caption when
                # deciding WHICH image to show — not just for matching purposes.
                # Without this, an image could be correctly found and described
                # in the answer text (which does use OCR text, via its chunk)
                # while the image itself never gets picked to display, because
                # this selection step only saw the caption. im['caption'] alone
                # still drives what's displayed under the image, unchanged.
                # When the question names an explicit figure number ("Show me
                # figure 8.2"), match it directly against captions rather
                # than leaning on semantic rerank alone — testing found that
                # a "Figure 8.2" caption and an unrelated "Table 8.2" (or a
                # page footer like "8 - 2") aren't reliably told apart by
                # rerank score, since they share the digits and the same
                # document-wide vocabulary. That pulled a wrong extra image
                # into most explicit figure-number lookups. An exact digit
                # match on "Figure N" is unambiguous, so it skips the fuzzy
                # scoring path entirely when one is found.
                fig_num_match = (
                    re.search(r"\bfig(?:ure)?\.?\s*(\d+(?:[.\-]\d+)?)\b", query.lower())
                    if mode == "STAGE1_VISUAL" else None
                )
                exact_fig_matches = []
                if fig_num_match:
                    fig_num = fig_num_match.group(1).replace("-", ".")
                    exact_fig_matches = [
                        im for im in images
                        if re.search(r"\bfigure\s*" + re.escape(fig_num) + r"\b",
                                      im.get('caption', ''), flags=re.I)
                    ]

                if exact_fig_matches:
                    final_rel_imgs = exact_fig_matches[:1]
                else:
                    img_captions = [
                        f"{im['caption']} {im.get('ocr_text', '')}".strip()
                        for im in images
                    ]
                    img_scores = rerank_documents(search_query, img_captions)
                    scored_imgs = sorted(zip(images, img_scores), key=lambda x: x[1], reverse=True)
                    # STAGE1_VISUAL used to cap at 1 image with a strict 0.5 floor, which
                    # meant a genuine "explain this diagram" question would often come back
                    # empty. Widened so a relevant visual is more reliably found and shown.
                    #
                    # STAGE3_GENERAL previously used limit=10/floor=0.05 — since the
                    # document's overarching subject (e.g. "decentralized sewerage")
                    # nominally matches almost every image in it, a broad topic
                    # question cleared that near-zero floor with nearly the whole
                    # image set, dumping 10 loosely-related images under a text
                    # answer that didn't need any of them. Brought in line with
                    # STAGE1_VISUAL's stricter floor + relative-gap filter below.
                    limit = 3 if mode == "STAGE1_VISUAL" else 4
                    floor = 0.25 if mode == "STAGE1_VISUAL" else 0.15
                    top_candidates = [(im, score) for im, score in scored_imgs[:limit] if score > floor]
                    if top_candidates:
                        # A question wants the images that are actually relevant, not
                        # a padded set — a 2nd/3rd/4th image only earns its place if
                        # it's genuinely close to the best match, not merely above
                        # the same fixed floor. Without this, a weakly-related image
                        # sharing generic document-wide vocabulary with the real
                        # match can slip in as a false positive just to fill the slot.
                        best_score = top_candidates[0][1]
                        # A near-exact caption match (score >= 0.95 — e.g. the question
                        # quotes a figure's own caption almost verbatim, like "Schematic
                        # of the twin drain decentralized sewerage") is a strong signal
                        # only ONE figure is being asked about. The normal 75% gap is
                        # still loose enough for a thematically-close sibling figure in
                        # the same subsection (like Figure 8.10 sitting right next to
                        # Figure 8.9) to ride along — tighten to 90% when the top match
                        # is this confident.
                        gap_ratio = 0.9 if best_score >= 0.95 else 0.75
                        top_candidates = [
                            (im, score) for im, score in top_candidates
                            if score >= best_score * gap_ratio
                        ]
                    final_rel_imgs = [im for im, _ in top_candidates]

            # Table data is attached whenever the question is table-shaped (asking
            # about/showing a specific table), not only in the exhaustive STAGE3
            # topic-dump mode — so "explain this table" / "show me the spec table"
            # gets the real table alongside the narrated answer.
            if mode == "STAGE3_GENERAL" or is_table_query:
                rel_tabs = [c for c in chunks if c['type'] == 'table']
                if is_table_query and not is_generic_spec_query:
                    rel_tabs = [t for t in rel_tabs if table_topic_matches(t)]
                if rel_tabs:
                    tab_docs = [t['text'][:500] for t in rel_tabs]
                    tab_scores = rerank_documents(search_query, tab_docs)
                    scored_tabs = sorted(zip(rel_tabs, tab_scores), key=lambda x: x[1], reverse=True)
                    tab_limit = 8 if mode == "STAGE3_GENERAL" else 3
                    tab_floor = 0.01 if mode == "STAGE3_GENERAL" else 0.03
                    final_rel_tabs = [t for t, score in scored_tabs[:tab_limit] if score > tab_floor]

        if final_rel_tabs:
            # Guarantee the LLM's own context includes whatever table is about
            # to be shown as "Data Evidence" — these were previously found by
            # two independent searches (the general retrieval above vs. this
            # table-specific rerank), which could disagree: the LLM would say
            # "No info in document" while a clearly relevant table got shown
            # anyway. Prepended (not appended) so char_limit truncation below
            # trims less-important chunks first, never this guaranteed table.
            existing_keys = {(c.get("page"), c.get("type"), c.get("text", "")[:80]) for c in final_top_chunks}
            must_include = [
                t for t in final_rel_tabs
                if (t.get("page"), t.get("type"), t.get("text", "")[:80]) not in existing_keys
            ]
            final_top_chunks = must_include + final_top_chunks

        if topic_missing:
            context_str = "(No relevant passages were found in the document for this query.)"
        else:
            if mode == "STAGE2_QUESTION":
                # Was 6000 — testing found real, on-topic content routinely
                # sitting at 9,000-14,000+ chars once several same-page
                # candidate chunks (a generic heading like "Norms" repeated
                # across a whole document section) rank ahead of the chunk
                # that actually answers the question. The old limit silently
                # cut that chunk out before the LLM ever saw it, producing a
                # confident "No info in document" for content that's really
                # there. Raised to match STAGE3_GENERAL's existing budget.
                char_limit = 16000
            elif mode == "STAGE3_GENERAL":
                char_limit = 16000
            elif mode == "STAGE0_SUMMARY":
                char_limit = 16000
            else:
                char_limit = 9000
            context_parts = [f"--- [SOURCE: Page {c['page']} | Section: {c['concept']}] ---\n{c['text']}" for c in final_top_chunks]
            context_str = "\n\n".join(context_parts)[:char_limit]

        messages = [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": f"CONTEXT:\n{context_str}\n\nQUESTION: {query}"})

        if topic_missing:
            ans = "No info in document."
        else:
            # STAGE3_GENERAL and STAGE0_SUMMARY have to synthesize across a
            # dozen-plus chunks into one coherent answer, not just locate a
            # single fact — the default small/fast model noticeably
            # under-synthesizes on that job. Reach for a bigger model FIRST
            # for these two modes specifically, instead of only falling
            # back to it once the small one fails.
            synth_modes = {"STAGE3_GENERAL", "STAGE0_SUMMARY"}
            if mode == "STAGE2_QUESTION":
                llm_max = 450
            elif mode == "STAGE3_GENERAL":
                llm_max = 1200
            elif mode == "STAGE0_SUMMARY":
                llm_max = 900
            else:
                llm_max = 700
            prefer = "Groq-gptoss-120b" if mode in synth_modes else None
            ans = llm_generate(messages, max_tokens=llm_max, temperature=0.0, prefer=prefer)

            # Retrieval already found and passed along genuinely relevant
            # context (topic_missing is False) — so a flat "No info in
            # document" here means the small/fast default model failed to
            # connect the dots, not that the document is actually silent.
            # Seen concretely on questions the CONTEXT does answer but not
            # in the question's exact words (e.g. a copyright footer
            # answering "who published this"), and on compound questions
            # where the model gives up on the whole thing rather than
            # answering the part it can. Retrying once with the same bigger
            # reasoning model already used for STAGE3_GENERAL/STAGE0_SUMMARY
            # gives it a real second attempt before the refusal is trusted —
            # general escalation for any under-reasoned refusal, not a rule
            # about any specific topic or question wording.
            if (
                mode not in synth_modes
                and ans
                and ans.strip().lower() == "no info in document."
            ):
                retry_ans = llm_generate(messages, max_tokens=llm_max, temperature=0.0,
                                          prefer="Groq-gptoss-120b")
                if retry_ans and retry_ans.strip().lower() != "no info in document.":
                    print("[SECOND OPINION] Small model said 'No info' despite relevant "
                          "context being retrieved; bigger model found an answer instead.")
                    ans = retry_ans

            if is_table_query and ans and "no info in document" not in ans.lower():
                context_l_for_guard = context_str.lower()
                hallucination_markers = [
                    "mitsubishi", "programmable controller", "input relay", "output relay",
                    "internal relay", "latch relay", "link relay", "annunciator",
                    "step relay", "data register", "special register", "file register",
                    "index register", "interrupt pointer", "module access device",
                    "cpu module", "din rail", "mac address", "ph sensor", "orp sensor",
                    "tds sensor", "rtd", "conductivity sensor"
                ]
                bad_markers = [m for m in hallucination_markers if m in ans.lower() and m not in context_l_for_guard]
                if bad_markers:
                    print(f"[TABLE GUARD] Rejected hallucinated answer markers: {bad_markers}")
                    ans = "No info in document."

            if mode == "STAGE2_QUESTION" and ans and "no info in document" not in ans.lower():
                # A couple of free-tier models write the citation using
                # full-width/CJK brackets ("【Page 13】") instead of ASCII
                # ("[Page 13]") — matching only "[" "]" made the verifier
                # blind to those citations entirely, so it flagged a
                # genuinely-cited, correct number as an unverifiable
                # "hallucination" and rejected an otherwise-fine answer.
                # A citation bracket can hold more than one page ("[Page 13,
                # Page 16]"), not just one — matching a single \d+ per
                # bracket missed every page after the first comma, so a
                # perfectly real second citation like the "13" here got
                # treated as an unverifiable number and the whole answer was
                # rejected. Pull every number out of each bracketed span
                # that mentions "Page" instead of assuming one per bracket.
                citation_spans = re.findall(r"[\[【][^\[\]【】]*?Page[^\[\]【】]*?[\]】]", ans, flags=re.I)
                cited_pages = set()
                for span in citation_spans:
                    cited_pages.update(re.findall(r"\d+", span))
                verify_chunks = list(final_top_chunks)
                if cited_pages:
                    for c in chunks:
                        if str(c.get("page", "")) in cited_pages and c not in verify_chunks:
                            verify_chunks.append(c)
                verify_text = " ".join(c["text"] for c in verify_chunks).lower()

                # A number the answer states can also legitimately come from
                # the user's OWN question, not just the document — e.g. "An
                # applicant requests $100,000 against $500,000 of funds" —
                # those figures obviously won't appear in the document's
                # text, but repeating them back isn't a hallucination. And a
                # number that's neither in the question nor the document can
                # still be a genuine, correct CALCULATION combining two such
                # numbers (a percentage, a sum, a difference) — e.g. "$100k
                # is 20% of $500k" or "5 percentage points over the 15%
                # ceiling" (where 15% came from the document and 20% was
                # itself just derived one step earlier). Two rounds of
                # pairwise derivation over question+document numbers covers
                # both a direct calculation and one built on top of it,
                # without needing to know what the question is actually
                # about — a general arithmetic check, not a topic-specific
                # rule for this one scenario.
                def _num_val(s):
                    try:
                        return float(s.replace(",", ""))
                    except ValueError:
                        return None

                question_numbers = set(re.findall(r"\d+(?:[.,]\d+)*", original_query))
                known_values = set()
                for src in list(question_numbers) + re.findall(r"\d+(?:[.,]\d+)*", verify_text):
                    v = _num_val(src)
                    if v is not None:
                        known_values.add(v)

                # Accepts a number that's a known value, or one or two steps
                # of (a + b), |a - b| or a / b * 100 away from known values.
                #
                # This used to precompute every two-step value up front: the
                # set of one-step values is O(n^2), so pairing those again
                # is O(n^4). With a few dozen numbers in the context that was
                # tens of millions of values (~1.4GB of RAM and seconds of
                # CPU) on every answer. Now nothing is computed unless an
                # answer number isn't found directly, and then the second
                # step is solved backwards (given x and the target, the
                # needed y is known) with a binary search, not enumerated.
                import numpy as np

                _derived_cache = {}

                def _one_step_values():
                    if "k1" not in _derived_cache:
                        base = np.array(sorted(known_values), dtype="float64")
                        a, b = base[:, None], base[None, :]
                        off_diag = ~np.eye(len(base), dtype=bool)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ratio = np.where(b != 0, a / b * 100, np.nan)
                        level1 = np.concatenate([
                            (a + b)[off_diag], np.abs(a - b)[off_diag], ratio[off_diag],
                        ])
                        level1 = level1[np.isfinite(level1)]
                        _derived_cache["k1"] = np.unique(np.concatenate([base, level1]))
                    return _derived_cache["k1"]

                def _matches_known_value(n_val):
                    if not known_values:
                        return False
                    tol = max(0.5, abs(n_val) * 0.01)
                    k1 = _one_step_values()
                    last = len(k1) - 1
                    i = np.searchsorted(k1, n_val)
                    if any(abs(k1[j] - n_val) < tol for j in (max(i - 1, 0), min(i, last))):
                        return True
                    # Two steps: n_val = op(x, y) with x, y both in k1. For
                    # each x, solve op(x, y) = n_val for the ideal y, take
                    # the nearest real values on either side of it, and
                    # check the actual result against the same tolerance.
                    x = k1
                    with np.errstate(divide="ignore", invalid="ignore"):
                        checks = [
                            (n_val - x, lambda a, b: a + b),
                            (x - n_val, lambda a, b: np.abs(a - b)),
                            (x + n_val, lambda a, b: np.abs(a - b)),
                            (x * 100 / n_val if n_val else None,
                             lambda a, b: np.where(b != 0, a / b * 100, np.nan)),
                            (n_val * x / 100,
                             lambda a, b: np.where(a != 0, b / a * 100, np.nan)),
                        ]
                        for ideal_y, op in checks:
                            if ideal_y is None:
                                continue
                            idx = np.searchsorted(k1, ideal_y)
                            for y in (k1[np.clip(idx - 1, 0, last)], k1[np.clip(idx, 0, last)]):
                                result = op(x, y)
                                hit = (np.abs(result - n_val) < tol) & (x != y)
                                if np.any(hit & np.isfinite(result)):
                                    return True
                    return False

                answer_numbers = re.findall(r"\d+(?:[.,]\d+)*", ans)
                missing_numbers = []
                for n in answer_numbers:
                    n_low = n.lower()
                    if n_low in cited_pages:
                        continue
                    if re.search(r"(?:figure|table|section|chapter|appendix|fig\.?)\s*" + re.escape(n_low),
                                 ans, flags=re.I):
                        continue
                    if re.search(r"(?<!\d)" + re.escape(n_low) + r"(?!\d)", verify_text):
                        continue
                    if n_low in question_numbers:
                        continue
                    n_val = _num_val(n_low)
                    if n_val is not None and _matches_known_value(n_val):
                        continue
                    missing_numbers.append(n)

                if missing_numbers:
                    print(f"[VERIFIER] Numbers in answer NOT found in on-topic chunks: {missing_numbers}")
                    print(f"[VERIFIER] Verified against {len(verify_chunks)} chunks "
                          f"({len(verify_text)} chars). Cited pages: {cited_pages or 'none'}")
                    ans = (
                        "⚠️ **Could not verify answer against the document.**\n\n"
                        f"The model produced a number ({', '.join(missing_numbers)}) "
                        "that does not appear in the relevant source passages. "
                        "This may indicate a hallucination. Please rephrase your question "
                        "or check the document directly."
                    )

            # The LLM is instructed to refuse (say "No info in document") rather
            # than guess when several retrieved tables plausibly match the
            # question but disagree with each other — e.g. two "wiring colour
            # code" tables for different equipment models with different
            # colours for the same signal names. That refusal is the SAFE
            # outcome (picking the wrong one could mean genuinely wrong wiring
            # advice), but a bare "No info in document" leaves the user with
            # nothing. If there were 2+ relevant tables in the context the LLM
            # actually saw, surface them instead so the user can pick the one
            # that matches their equipment.
            if (
                not final_rel_tabs
                and ans.strip().lower() == "no info in document."
            ):
                seen_tk = set()
                ambiguous_tables = []
                for c in final_top_chunks:
                    if c.get("type") != "table":
                        continue
                    key = (c.get("page"), c.get("text", "")[:80])
                    if key in seen_tk:
                        continue
                    seen_tk.add(key)
                    ambiguous_tables.append(c)
                if len(ambiguous_tables) >= 2:
                    final_rel_tabs = ambiguous_tables[:4]
                    ans = (
                        "No info in document.\n\n"
                        "I did find more than one table that could be related, but they "
                        "give different values for the same signals — I can't tell which "
                        "one applies without more context. Check the tables below and use "
                        "the one that matches your equipment/model."
                    )

            # A prompt instruction alone ("if the document states the rule but
            # not the reason, say so instead of refusing") wasn't reliable —
            # tested it and small free models kept defaulting to a bare "No
            # info in document" even with the relevant rule sitting right in
            # their context. This does it in code instead: when retrieval
            # genuinely found something on-topic (topic_missing is False) for
            # a why/reason-type question, ask a second, narrowly-scoped
            # question — just state the relevant rule, don't invent a reason
            # — rather than leaving the user with nothing.
            if (
                ans.strip().lower() == "no info in document."
                and not topic_missing
                and re.search(r"\bwhy\b|\breason\b|what causes", query.lower())
            ):
                followup_messages = [
                    {"role": "system", "content": (
                        "You are a strict document-grounded assistant. The user asked a "
                        "'why' question but the CONTEXT below does not explain the reason "
                        "— it only states a rule, requirement, or fact. Do NOT invent a "
                        "reason. In 1-2 sentences, state the directly relevant rule/fact "
                        "from the CONTEXT, copied or closely paraphrased. Start your reply "
                        "with: 'The document does not explain why, but it states:'. If "
                        "nothing in the CONTEXT is actually relevant to the question at "
                        "all, reply with exactly: No info in document."
                    )},
                    {"role": "user", "content": f"CONTEXT:\n{context_str}\n\nQUESTION: {query}"},
                ]
                try:
                    followup = llm_generate(followup_messages, max_tokens=200, temperature=0.0)
                    if followup and followup.strip():
                        ans = followup.strip()
                except Exception:
                    pass  # keep the original "No info in document." on failure

        # Page citations like "[Page 3]" are kept in `ans` up to this point
        # because the STAGE2 verifier above (and the table hallucination
        # guard) rely on them to cross-check the LLM's claims against the
        # actual source chunks. Strip them from the text the user sees —
        # matching both ASCII brackets and the full-width "【...】" brackets
        # some free models use instead, and multi-page citations that repeat
        # the word "Page" per number ("[Page 13, Page 16]") rather than just
        # listing bare numbers after the first ("[Page 13, 16]").
        ans = re.sub(r"\s*[\[【][^\[\]【】]*?Page[^\[\]【】]*?[\]】]", "", ans, flags=re.I).strip()

        # Image matching above only ever ran for STAGE1_VISUAL/STAGE3_GENERAL,
        # keyed on a semantic caption-rerank score. Two real gaps that leaves:
        # (1) a STAGE2_QUESTION single-fact answer can still name a specific
        # figure in its own prose ("...as shown in Fig 3.1") and never even
        # attempted a lookup, since that mode was excluded outright; (2) even
        # within STAGE1_VISUAL/STAGE3_GENERAL, an answer that names several
        # different figures (a broad "everything about X" answer easily cites
        # 4-6) only ever got the single highest-scoring one attached, because
        # scoring is relative not absolute. Whatever figure NUMBER the answer
        # itself names is a far stronger, purpose-built signal than a semantic
        # score clearing some fixed floor — added directly by exact number
        # match, for every mode, on top of whatever the scoring step above
        # already found (not instead of it).
        if images and not topic_missing:
            cited_fig_nums = {
                n for n in re.findall(r"\bfig(?:ure)?\.?\s*(\d+(?:\.\d+)?)\b", ans, flags=re.I)
            }
            if cited_fig_nums:
                existing_ids = {im.get('id') for im in final_rel_imgs}
                for im in images:
                    if len(final_rel_imgs) >= 8:  # sane upper bound, not a per-topic tuning
                        break
                    if im.get('id') in existing_ids:
                        continue
                    caption = im.get('caption', '')
                    if any(_caption_labels_figure(caption, n) for n in cited_fig_nums):
                        final_rel_imgs.append(im)
                        existing_ids.add(im.get('id'))

        tables_md = ""
        if final_rel_tabs:
            tables_md = "\n\n### 📊 Data Evidence\n"
            # The page-number source line is only shown when there's more than
            # one candidate table — that's when it's actually needed, to tell
            # apart tables that otherwise look the same (e.g. two "wiring
            # colour code" tables for different equipment). For a single
            # confident table it's just clutter.
            show_source = len(final_rel_tabs) > 1
            for t in final_rel_tabs:
                # t['text'] carries an internal "### [TABLE DATA]" tag used only to
                # help the LLM recognize table chunks in its context — strip it here
                # so it doesn't leak into the user-visible answer.
                clean_table_text = re.sub(r"^###\s*\[TABLE DATA\]\s*\n?", "", t['text'])
                tables_md += f"\n{clean_table_text}\n"
                if show_source:
                    tables_md += f"\n*(Source: Page {t['page']})*\n"
                else:
                    tables_md += "\n"

        image_md = ""
        if final_rel_imgs:
            image_md += "\n\n### 🖼 Visual Evidence\n\n<div style='display:flex;flex-wrap:wrap;gap:14px;'>"
            for im in final_rel_imgs:
                dc = _display_caption(im.get('caption', ''))
                # Served via /image/<id> (a short URL) rather than embedded as
                # an inline base64 data: URI — a large inline data URI (tens
                # of thousands of characters, one unbroken "word") was
                # silently breaking in the frontend's Markdown/HTML parser,
                # producing an empty <img src> and no visible image even
                # though the underlying image data was always valid.
                img_url = f"/image/{im['id']}"
                image_md += (
                    "<div style='flex:1 1 280px;max-width:360px;background:#fff;border-radius:10px;padding:8px;'>"
                    f"<a href='{img_url}' target='_blank'>"
                    f"<img src='{img_url}' "
                    "style='width:100%;height:auto;border-radius:8px;display:block;' />"
                    "</a>"
                    f"<div style='font-size:12px;color:#0f172a;margin-top:6px;'>{dc}</div>"
                    "</div>"
                )
            image_md += "</div>\n"

        final_answer = ans + tables_md + image_md
        if log_chat:
            try:
                db.log_chat(original_query, final_answer, "PDF Document")
            except Exception:
                pass
        history.append({"role": "user", "content": original_query})
        history.append({"role": "assistant", "content": final_answer})
        return history, "", final_rel_imgs

    except Exception as e:
        traceback.print_exc()
        err = str(e)
        if "all llm providers failed" in err.lower():
            msg = ("⏳ **The AI models are busy right now.** Every free-tier provider is "
                   "rate-limited at the moment — please try again in a minute.")
        else:
            # Details are in the server log (traceback above); don't show
            # internal exception text to visitors.
            msg = "❌ **Something went wrong while answering.** Please try again or rephrase the question."
        history.append(user_turn)
        history.append({"role": "assistant", "content": msg})
        return history, "", []
