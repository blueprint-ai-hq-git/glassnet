"""Turn OpenAssistant oasst2 message rows into plain conversations our tokeniser can read.

WHY: at 14.3M tokens the English model reaches its best validation at epoch 6 and then overfits (VAL ppl 247.05 -> 322.75 by
epoch 20). The strongest measured lever in this project's history is more DISTINCT data, so this adds a licensed source already
sitting on the disk: oasst2, Apache-2.0, real human conversations.

WHAT IS KEPT
    English only (the model is being taught English), prompter/assistant pairs only, nothing deleted, and NO synthetic rows - a
    model trained on another model's output is not evidence about our learning, and the licence story stays simpler.

HOW A CONVERSATION IS RECONSTRUCTED
    The dump is flat messages with parent_id links. For each tree the LONGEST root-to-leaf path is rendered as
    "human: ..." / "assistant: ..." lines, because a tree has many branches and only one chain is a conversation.
"""

import gzip
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "external", "OpenAssistant__oasst2", "2023-11-05_oasst2_ready.messages.jsonl.gz")
OUT = os.path.join(ROOT, "data", "chat", "oasst2_en_conversations.jsonl.gz")
MAX_CHARS = 4000


def main():
    by_tree = defaultdict(list)
    n_rows = n_kept = 0
    with gzip.open(SRC, "rt") as f:
        for line in f:
            n_rows += 1
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("deleted"):
                continue
            if str(d.get("lang", ""))[:2] != "en":
                continue
            if d.get("synthetic"):
                continue
            role = d.get("role")
            if role not in ("prompter", "assistant"):
                continue
            text = (d.get("text") or "").strip()
            if not text:
                continue
            by_tree[d.get("message_tree_id")].append(
                {"id": d.get("message_id"), "parent": d.get("parent_id"), "role": role, "text": text})
            n_kept += 1
    print("messages read    : %d" % n_rows)
    print("messages kept    : %d (english, human, not deleted)" % n_kept)
    print("trees            : %d" % len(by_tree))

    written = 0
    total_chars = 0
    with gzip.open(OUT, "wt") as out:
        for tree_id, msgs in by_tree.items():
            by_id = {m["id"]: m for m in msgs}
            # depth of each message, so the longest chain can be found without walking every path
            depth = {}

            def d_of(mid, guard=0):
                if mid in depth:
                    return depth[mid]
                m = by_id.get(mid)
                if m is None or m["parent"] is None or d_of(m["parent"], guard + 1) is None or guard > 200:
                    depth[mid] = 0
                    return 0
                depth[mid] = d_of(m["parent"], guard + 1) + 1
                return depth[mid]

            leaf = max(msgs, key=lambda m: d_of(m["id"]))
            chain = []
            cur = leaf
            while cur is not None and len(chain) < 40:
                chain.append(cur)
                cur = by_id.get(cur["parent"])
            chain.reverse()
            if len(chain) < 2:
                continue
            parts = []
            for m in chain:
                who = "human" if m["role"] == "prompter" else "assistant"
                parts.append("%s: %s" % (who, m["text"]))
            text = "\n\n".join(parts)[:MAX_CHARS]
            if len(text) < 80:
                continue
            out.write(json.dumps({"chosen": text}) + "\n")
            written += 1
            total_chars += len(text)

    print("conversations written: %d" % written)
    print("total characters     : %d (%.1f MB of text)" % (total_chars, total_chars / 1e6))
    print("written to           : %s (%.1f MB gz)" % (OUT, os.path.getsize(OUT) / 1e6))


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()
