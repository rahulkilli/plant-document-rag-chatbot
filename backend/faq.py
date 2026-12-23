"""
Dynamic FAQ generation — the 5 suggested questions shown after a PDF
finishes processing, sampled from across the document so they cover
different sections rather than clustering on one topic.

Split out of app.py.
"""
import re

from llm import llm_generate


def _parse_faq_questions(raw: str, limit: int = 5) -> list:
    questions = []
    question_starters = (
        "what", "how", "where", "why", "when", "who", "which",
        "does", "do", "is", "are", "can", "should", "would",
        "will", "explain", "describe", "list", "define", "name"
    )
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^\*+\s*", "", line)
        line = re.sub(r"^Q\s*\d+[:.\)\-]\s*", "", line, flags=re.I)
        line = re.sub(r"^Question\s*\d+[:.\)\-]\s*", "", line, flags=re.I)
        line = re.sub(r"^\d+[\.\)]\s*", "", line)
        line = re.sub(r"^[-•·]\s*", "", line)
        line = line.strip("* ").strip()
        if not line:
            continue
        if len(line) < 8 or len(line) > 280:
            continue
        if line.endswith("?"):
            questions.append(line)
        else:
            first_word = line.split()[0].lower().strip(".,;:")
            if first_word in question_starters:
                line = line.rstrip(".!,;:") + "?"
                questions.append(line)
        if len(questions) == limit:
            break
    return questions


def generate_pdf_faq_questions(chunks, limit: int = 5):
    try:
        if not chunks:
            return []
        text_parts = []
        for c in chunks:
            if isinstance(c, dict):
                t = c.get("text", "")
                # Skip very short/trivial chunks (page headers, stray labels)
                # that don't have enough content to ground a real question.
                if isinstance(t, str) and len(t.strip()) > 80:
                    text_parts.append(t.strip())
        if not text_parts:
            return []
        n = min(limit, len(text_parts))
        step = max(1, len(text_parts) // n)
        sample = text_parts[::step][:n]

        # Excerpts are numbered and kept clearly separated, and the model is
        # told never to combine facts across them — a blended-context prompt
        # previously let the LLM mix an unrelated fact/number from one part of
        # the document with a device name from another part into a single
        # question that isn't actually answerable (e.g. pairing a motor
        # drive's current rating with "the electromagnetic flowmeter").
        excerpt_block = "\n\n".join(
            f"--- EXCERPT {i + 1} ---\n{s[:900]}" for i, s in enumerate(sample)
        )

        prompt = (
            "You are an expert at writing FAQ questions for a technical PDF document.\n"
            f"Below are {len(sample)} separate excerpts from DIFFERENT parts of the document, each numbered.\n"
            "Write ONE standalone question PER EXCERPT, using ONLY facts, numbers, and device/equipment "
            "names that appear INSIDE THAT SAME EXCERPT.\n\n"
            "STRICT RULES:\n"
            "- NEVER combine a fact, number, or device/equipment name from one excerpt with a fact from "
            "a different excerpt in the same question.\n"
            "- Do NOT write a 'why' / 'what is the reason' / 'what causes' question unless the excerpt "
            "ITSELF gives a reason or explanation — if it only states a rule, requirement, or fact with "
            "no justification (e.g. 'X shall be totally banned', with no 'because...'), ask a 'what' "
            "question about the rule itself instead of inventing a 'why' the excerpt can't answer.\n"
            "- If an excerpt has nothing question-worthy (e.g. a table of contents or index), skip it "
            "and simply write no question for it.\n"
            "- Output ONLY the questions, one per line, NO answers, NO explanations, NO numbering, "
            "NO bullet points, NO excerpt labels.\n"
            "- Each question must end with a question mark (?).\n\n"
            f"{excerpt_block}\n\n"
            f"Now write up to {len(sample)} questions, one per line, each ending with ?:"
        )

        all_questions = []
        for attempt in range(3):
            temp = 0.4 + attempt * 0.15
            raw = llm_generate(
                [{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=temp,
            )
            parsed = _parse_faq_questions(raw, limit)
            for q in parsed:
                if q.lower() not in {x.lower() for x in all_questions}:
                    all_questions.append(q)
                if len(all_questions) == limit:
                    break
            print(f"[FAQ] attempt {attempt+1}: got {len(parsed)} parsed, total unique = {len(all_questions)}")
            if len(all_questions) >= limit:
                break

        return all_questions[:limit]
    except Exception as e:
        print(f"[FAQ generation error] {e}")
        return []


def keep_answerable_questions(candidates, answer_fn, want: int = 5):
    """Return up to `want` of `candidates` that the bot can actually answer.

    The questions above are written by an AI from random excerpts of the
    document — including noisy OCR text from images — and nothing else checks
    that the answering pipeline can then answer them. One real suggestion
    ("What is the file path for the ... Version 7.01 ... shown in the
    diagram?") came back "No info in document." when clicked. A suggested
    question that fails is worse than none, so each candidate is run through
    the real pipeline via `answer_fn(question) -> answer text`.

    Checked ONE AT A TIME, stopping as soon as `want` have passed — this was
    tried as a ThreadPoolExecutor (checking several candidates concurrently)
    on the theory that testing them together, not one after another, would
    only cost as long as the slowest one. Measured directly against this
    project's real free-tier providers (Groq/OpenRouter) and it was SLOWER,
    not faster: those providers share one small per-minute quota across every
    concurrent caller, so firing several LLM calls at once just means more of
    them hit 429 Too Many Requests and fall back through several more
    providers with retry/backoff, which costs more wall-clock time than the
    concurrency saves. Sequential checking measured at 73s; 3-way concurrent
    checking of the same candidates measured at 120s; 8-way at 144s — worse
    the more concurrent it got. Sequential is also cheaper (stops at `want`
    passing checks instead of testing every candidate) and simpler, so it
    stays unless these providers' rate limits change.

    Only a definite "can't answer" verdict drops a question. If a check
    itself broke (an exception, or an error message such as every AI provider
    being unreachable) that says nothing about the question, so it is kept
    rather than wiping out the suggestions over an outage.
    """
    if not candidates:
        return []

    kept = []
    tested = 0
    for q in candidates:
        tested += 1
        try:
            answer = (answer_fn(q) or "").strip().lower()
        except Exception as e:
            print(f"[FAQ check] could not test {q!r} ({e}); keeping it")
            kept.append(q)
        else:
            if answer.startswith("no info in document") or "could not verify answer" in answer[:80]:
                print(f"[FAQ check] dropped (bot cannot answer it): {q!r}")
            else:
                kept.append(q)
        if len(kept) == want:
            break

    print(f"[FAQ check] kept {len(kept)} (tested {tested} of {len(candidates)} candidates)")
    return kept
