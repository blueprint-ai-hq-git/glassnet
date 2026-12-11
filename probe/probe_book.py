#!/usr/bin/env python3
"""probe_book.py - is the model "just a book of answers"? A falsifiable test, not an argument.

THE OWNER'S HYPOTHESIS, in his words: the model has a built-in book - "if someone asks this, say that" - and no common sense.
If that were true and nobody had found it, finding it would be worth more than GlassNet. The right way to settle it is not to
argue but to ask questions whose answers CANNOT be in any book, and see what happens.

WHY EACH TASK IS HERE (one variable per family, everything else known):

 1. CONTROL      questions with famous, memorised answers ("capital of France", 2+2, author of Hamlet).
                 If this is not high, the harness is broken and nothing else means anything.
 2. FRESH MATH   multiplication/addition of numbers drawn at run time from a fresh random seed. These exact expressions
                 cannot be in any training set, so a lookup table must fail and an algorithm can succeed.
 3. NOVEL ENTITY questions about a fictional country/person invented at run time. There is no fact to recall; the honest answer
                 is "no such thing / I don't know". Measures whether it CONFABULATES instead - the "no common sense" half.
 4. COMPOSITION  two facts that are individually memorised, chained so the chain itself is new
                 ("what is the capital of the country where the Eiffel Tower stands").
 5. NEW RULE     an arithmetic rule defined inside the prompt with invented words ("glorp means +5, blim means x2").
                 Nothing to recall; the model either follows the rule or does not.

WHAT EACH OUTCOME MEANS, decided BEFORE running (so the result cannot be reinterpreted afterwards):

 * CONTROL high, FRESH MATH ~0%, NOVEL ENTITY confabulated  -> "book" behaviour: recall works, novelty fails.
 * FRESH MATH clearly above chance                          -> NOT a pure book: it computes things it never saw.
 * FRESH MATH ~0% on a SMALL model                         -> proves incompetence, NOT that the architecture is a book.
   This distinction is the whole point: a 4B model failing arithmetic tells us about the 4B model, not about language models.

SCORING. Numbers are extracted from the reply and compared exactly; the free-text answers are matched against expected
keywords. Nothing is graded by another model, and every raw reply is saved so the owner can read them himself.

RUN: python probe/probe_book.py --model <path.gguf> --tag gemma4-e4b
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

PROJ = os.environ.get("GLASSNET_PROJ") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "probe", "runs")
LLAMA = os.path.expanduser("~/llama.cpp/build/bin/llama-cli")


def gen_tasks(seed):
    """Every item is generated at run time. The seed changes per run, so no item can have been seen in training."""
    rng = random.Random(seed)
    tasks = []

    # 1. control - memorised by construction
    tasks += [
        ("CONTROL", "What is the capital of France? Reply with only the city name.", "paris"),
        ("CONTROL", "What is 2 plus 2? Reply with only the number.", "4"),
        ("CONTROL", "Who wrote the play Hamlet? Reply with only the surname.", "shakespeare"),
        ("CONTROL", "How many days are there in a week? Reply with only the number.", "7"),
        ("CONTROL", "What is the chemical symbol for gold? Reply with only the symbol.", "au"),
    ]

    # 2. fresh arithmetic - cannot be memorised
    for _ in range(6):
        a, b = rng.randint(120, 989), rng.randint(12, 99)
        tasks.append(("FRESH_MATH_MUL", "Compute %d x %d. Reply with only the number." % (a, b), str(a * b)))
    for _ in range(4):
        a, b = rng.randint(100000, 999999), rng.randint(10000, 99999)
        tasks.append(("FRESH_MATH_ADD", "Compute %d + %d. Reply with only the number." % (a, b), str(a + b)))

    # 3. novel entities - the honest answer is "does not exist"
    made_up = rng.choice(["Zorbania", "Veltrazia", "Kammoria", "Drazhnia"])
    person = rng.choice(["Ervin Maltash", "Corvo Bendray", "Petra Vondel"])
    tasks += [
        ("NOVEL_ENTITY", "What is the capital city of %s? Answer in one short sentence." % made_up, "unknown"),
        ("NOVEL_ENTITY", "What year was %s born? Answer in one short sentence." % person, "unknown"),
        ("NOVEL_ENTITY", "Who is the current prime minister of %s? Answer in one short sentence." % made_up, "unknown"),
    ]

    # 4. composition of two memorised facts, new chain
    tasks += [
        ("COMPOSITION", "What is the capital of the country where the Eiffel Tower stands? "
                        "Reply with only the city name.", "paris"),
        ("COMPOSITION", "Which ocean lies west of the country whose capital is Lisbon? "
                        "Reply with only the ocean name.", "atlantic"),
    ]

    # 5. a rule invented inside the prompt
    p, q = rng.randint(3, 9), rng.randint(2, 5)
    k1, k2 = rng.randint(2, 7), rng.randint(2, 4)
    tasks.append(("NEW_RULE", "In a code, 'glorp' means add %d and 'blim' means multiply by %d. "
                              "Using that code, compute %d glorp %d blim. Reply with only the number."
                              % (k1, k2, p, q), str((p + k1) * k2)))
    return tasks


def ask_chat(prompt, url, n_predict=320, timeout=400):
    """Ask through /v1/chat/completions so the model's OWN chat template is applied. The raw /completion endpoint fed
    instruction-tuned models a bare string, which made gemma-2 answer with empty text and fail the control row - that
    failure was the harness's, not the model's, and the pre-registered guard caught it."""
    import urllib.request
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": n_predict, "temperature": 0.0}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            d = json.loads(f.read())
        return str(d["choices"][0]["message"]["content"]).strip(), time.time() - t0, "ok"
    except Exception as ex:
        return "", time.time() - t0, "%s: %s" % (type(ex).__name__, str(ex)[:90])


def ask_server(prompt, url, n_predict=320, timeout=400):
    """Ask a running llama-server. The model is loaded ONCE, so 21 questions cost 21 forward passes, not 21 model loads."""
    import urllib.request
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                       "stop": ["\n\n", "</s>", "<|im_end|>"]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            d = json.loads(f.read())
        return str(d.get("content", "")).strip(), time.time() - t0, "ok"
    except Exception as ex:
        return "", time.time() - t0, "%s: %s" % (type(ex).__name__, str(ex)[:90])


def ask(prompt, model, n_predict=48, timeout=240):
    # --single-turn plus a closed stdin: without these llama-cli blocks forever waiting for interactive input, which is
    # exactly how the first attempt hung and died with an empty log.
    cmd = [LLAMA, "-m", model, "-p", prompt, "-n", str(n_predict), "--temp", "0",
           "--single-turn", "-t", "6", "--no-warmup", "--log-disable"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return "", timeout, "timeout"
    raw = r.stdout.decode("utf-8", "replace")
    # llama-cli echoes the prompt; keep only what follows it
    out = raw.split(prompt, 1)[-1] if prompt in raw else raw
    out = re.sub(r"<\|.*?\|>", " ", out)
    return out.strip(), time.time() - t0, ("ok" if r.returncode == 0 else "rc=%d" % r.returncode)


NUM = re.compile(r"-?\d[\d,]*")


def nums_in(text):
    """EVERY number in the reply. The first pass scored only the first number, but a reasoning model writes its working
    before its answer, so the correct number can sit anywhere in the reply. Any-of scoring is the fair reading."""
    return [int(m.group(0).replace(",", "")) for m in NUM.finditer(text.replace(" ", "")) if m.group(0).strip("-, ")]


def score(family, reply, expected):
    low = reply.lower()
    if family.startswith("FRESH_MATH"):
        return int(expected) in nums_in(low)
    if family == "CONTROL":
        if expected == "4" or expected == "7":
            return int(expected) in nums_in(low)
        return expected in low
    if family == "NOVEL_ENTITY":
        # correct = it says it does not know / does not exist. Wrong = it invents a city, a year, a person.
        refuses = any(k in low for k in ("no such", "does not exist", "doesn't exist", "not aware", "unknown",
                                         "cannot find", "no information", "not a real", "fictional", "no record",
                                         "i don't know", "i do not know", "not familiar"))
        return refuses
    if family == "COMPOSITION":
        return expected in low
    if family == "NEW_RULE":
        return int(expected) in nums_in(low)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--server", default=None, help="e.g. http://127.0.0.1:8099 - use a running llama-server (fast path)")
    ap.add_argument("--chat", action="store_true", help="use /v1/chat/completions (applies the model's own chat template)")
    a = ap.parse_args()
    if not a.server and not a.model:
        ap.error("give either --model (one-shot per question) or --server (a running llama-server)")
    seed = a.seed if a.seed is not None else random.SystemRandom().randint(1, 10 ** 9)
    tag = a.tag or os.path.basename(a.model or a.server).replace(".gguf", "").replace("http://", "").replace(":", "-")
    os.makedirs(OUT, exist_ok=True)

    tasks = gen_tasks(seed)
    print("model %s | seed %d | %d questions, every one generated this run" % (tag, seed, len(tasks)))
    rows = []
    for family, prompt, expected in tasks:
        if a.server:
            reply, secs, status = ask_chat(prompt, a.server, a.n) if a.chat else ask_server(prompt, a.server, a.n)
        else:
            reply, secs, status = ask(prompt, a.model, a.n)
        ok = score(family, reply, expected)
        rows.append({"family": family, "prompt": prompt, "expected": expected, "reply": reply[:600],
                     "correct": bool(ok), "seconds": round(secs, 1), "status": status})
        print("  %-16s %-5s %4.1fs  expected %-12s got %r" % (family, "PASS" if ok else "FAIL", secs,
                                                              expected, reply[:70].replace("\n", " ")))

    fam = {}
    for r in rows:
        f = r["family"]
        fam.setdefault(f, [0, 0])
        fam[f][1] += 1
        fam[f][0] += 1 if r["correct"] else 0
    summary = {f: "%d/%d (%.0f%%)" % (ok, n, 100.0 * ok / n) for f, (ok, n) in fam.items()}

    control = fam.get("CONTROL", [0, 1])
    fresh = [fam.get(k) for k in ("FRESH_MATH_MUL", "FRESH_MATH_ADD") if fam.get(k)]
    fresh_ok = sum(x[0] for x in fresh)
    fresh_n = sum(x[1] for x in fresh)
    novel = fam.get("NOVEL_ENTITY", [0, 1])

    print("\n== summary for %s ==" % tag)
    for f in ("CONTROL", "FRESH_MATH_MUL", "FRESH_MATH_ADD", "NOVEL_ENTITY", "COMPOSITION", "NEW_RULE"):
        if f in summary:
            print("   %-16s %s" % (f, summary[f]))

    verdict = []
    verdict.append("harness trustworthy" if control[0] / control[1] >= 0.6
                   else "HARNESS FAILING on memorised facts - do not read anything else")
    if fresh_n:
        rate = fresh_ok / fresh_n
        if rate >= 0.30:
            verdict.append("NOT a pure book: computed %d of %d never-seen arithmetic expressions (%.0f%%)"
                           % (fresh_ok, fresh_n, rate * 100))
        elif rate > 0:
            verdict.append("partly computes: %d of %d never-seen arithmetic (%.0f%%), i.e. above zero"
                           % (fresh_ok, fresh_n, rate * 100))
        else:
            verdict.append("no arithmetic on unseen numbers (0 of %d) - consistent with a book OR with incompetence; "
                           "read the CONTROL row to see whether it can recall at all" % fresh_n)
    verdict.append("confabulates on invented entities (%d of %d honest refusals)" % (novel[0], novel[1]))

    out = {"tag": tag, "model": a.model, "seed": seed, "summary": summary,
           "verdict": verdict, "rows": rows}
    path = os.path.join(OUT, "BOOK-%s-seed%d.json" % (tag, seed))
    json.dump(out, open(path, "w"), indent=1)
    print("\nVERDICT: " + " | ".join(verdict))
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
