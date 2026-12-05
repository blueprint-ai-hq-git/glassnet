"""The whole library in five lines, then one more to see why it answered."""
import glassnet as gn

data = gn.load_chat(max_windows=20000)                 # 1  our corpus, matched conversation holdout
net  = gn.model(data)                                  # 2  readable net, concepts named from the corpus
res  = gn.fit(net, data, minutes=1)                    # 3  trains, nothing typed in
print(res)                                             # 4  real numbers, incl. held-out accuracy
print(gn.why(net, "the capital of france is", data))   # 5  why it answered
