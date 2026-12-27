"""peek_sources.py - show the schema of each local licensed dataset (read-only)."""
import gzip
import json
import glob

def show(name, obj):
    if isinstance(obj, dict):
        print(name, list(obj.keys())[:14])
    print("   ", str(obj)[:300].replace("\n", " "))

with open("data/external/Open-Orca__SlimOrca/oo-labeled_correct.gpt4.sharegpt.jsonl") as f:
    show("slimorca", json.loads(f.readline()))

with open("data/external/WizardLMTeam__WizardLM_evol_instruct_V2_196k/WizardLM_evol_instruct_V2_143k.json") as f:
    show("wizardlm", json.load(f)[0])

with open("data/knowledge/magicoder_75k.jsonl") as f:
    show("magicoder", json.loads(f.readline()))

with open("data/knowledge/codefeedback.jsonl") as f:
    show("codefeedback", json.loads(f.readline()))

with open("data/code/apps_train.jsonl") as f:
    show("apps", json.loads(f.readline()))

d = json.load(open("data/knowledge/metamathqa_395k.json"))
print("metamathqa rows", len(d))
show("metamathqa", d[0])

with gzip.open("data/chat/hh_rlhf_helpful_train.jsonl.gz", "rt") as f:
    show("hh_helpful", json.loads(f.readline()))
with gzip.open("data/chat/hh_rlhf_harmless_train.jsonl.gz", "rt") as f:
    show("hh_harmless", json.loads(f.readline()))

with gzip.open("data/external/OpenAssistant__oasst2/2023-11-05_oasst2_all.messages.jsonl.gz", "rt") as f:
    show("oasst2", json.loads(f.readline()))

import pyarrow.parquet as pq
for p in ["data/knowledge/cosmo_khanacademy.parquet",
          "data/knowledge/opencodeinstruct_0.parquet",
          "data/knowledge/openr1_math_shard0.parquet",
          "data/knowledge/gutenberg_shard0.parquet",
          "data/external/Open-Orca__OpenOrca/1M-GPT4-Augmented.parquet",
          "data/external/nvidia__OpenMathInstruct-2/data/*.parquet",
          "data/external/ultrachat/data/*.parquet",
          "data/external/meta-math__MetaMathQA/data/*.parquet"]:
    fs = glob.glob(p)[:1]
    if not fs:
        print("missing", p)
        continue
    f = pq.ParquetFile(fs[0])
    names = f.schema_arrow.names
    row = f.read_row_group(0).slice(0, 1).to_pylist()[0]
    print(fs[0], "| rows", f.metadata.num_rows, "|", names[:10])
    print("   ", str(row)[:300].replace("\n", " "))
