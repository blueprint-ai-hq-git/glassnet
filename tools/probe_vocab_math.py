"""Can the talking vocabulary carry maths at all? Print what is missing."""
import json

P = "/run/media/yahya/HARD DISK 4/GlassNet"
v = json.load(open(P + "/data/chat/prepared_mix_ctrl_honest/vocab_v12000.json"))
s = set(v)
probe = ["0", "1", "2", "7", "9", "10", "100", "+", "-", "=", "x", "sqrt", "boxed", "$", "(", ")", "/", "%", "^", "\\"]
print("vocab size:", len(v))
print("probe present:", {p: (p in s) for p in probe})
print("digits present:", [d for d in "0123456789" if d in s])
print("maths words present:", [w for w in ("plus", "minus", "times", "equals", "divide", "sum", "number", "solve", "equation") if w in s])
