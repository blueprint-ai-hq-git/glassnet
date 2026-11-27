# 2026-11-27 - inside the maths model: the readable layer was decorative, and making it real costs accuracy AND its own honesty

Three configurations, all read from the checkpoints' own weights on 2,949 held-out windows
(`tools/forensics_math_model.py`), plus end-to-end scoring on the fixed sets.

    configuration                     named-route share   agrees with answer   honest concepts   in-domain   MATH-500
    chat concepts  + direct route           21.3%               8.9%             29 of 29          3.0%       2.2%
    maths concepts + direct route           29.8%              17.6%             18 of 21          3.7%       1.4%
    maths concepts, NO direct route        100.0%             100.0%              4 of 21          2.7%       1.2%

## What each row says

**Row 1 - the readable layer was decorative.** All 29 concepts were honest (AUROC 0.966-0.999) and every one described
conversation rather than arithmetic: mentions_self, is_a_question, mentions_a_colour, mentions_clothing. The only maths-relevant
label was mentions_a_number at AUROC 0.881. Meanwhile the unnamed direct route supplied **78.7%** of the logits and the named route
alone picked the same token as the model **8.9%** of the time. The transparency claim was hollow.

**Row 2 - correct labels help the layer engage, not the answers.** 21 purpose-built maths concepts (has_plus, has_times,
has_divide, has_fraction, says_answer, has_three_digit, is_comparison...) took the named route's share to 29.8% and its agreement to
17.6%, with 18 of 21 honest. In-domain answers moved 3.0% -> 3.7%, MATH-500 fell 2.2% -> 1.4%. My pre-registered falsifier was
"under 30% of the logits means the bypass is architectural": it came in at **29.8%**, so the falsifier fired.

**Row 3 - remove the bypass and the model becomes fully readable and less accurate.** With no direct route the named route decides
**100%** of the answer, by construction - a genuinely transparent model. In-domain fell to **2.7%** and MATH-500 to 1.2%, exactly as
predicted (the prediction was "below 3.7%"). **The accuracy was coming from the part that could not be read.**

## The finding that matters most

When the concept layer is decorative, its labels are honest (29/29). When it is forced to carry the decision, **18 of 21 concepts
stop being honest** - only has_root 0.958, says_answer 0.953, is_ratio 0.936 and has_power 0.926 survive. The units repurpose
themselves under load.

So at this size and budget, transparency and accuracy are in direct tension, and the labels are trustworthy only when the layer
they describe is not doing the work. That is the honest state of the readable-architecture bet, measured rather than argued.

## Bugs fixed in this pass

* Forensics read the v2 concept spec regardless of which checkpoint it scored, so the maths-concepts model was judged against chat
  concept names and reported 18/21 MISLABELLED for the wrong reason. The spec now follows the checkpoint's run tag.
* MATH-500 lived in `/tmp` and the reboot wiped it, killing an eval. It now lives in `data/benchmarks/math500/` with its MIT licence
  line in DATA_LICENSES.md.
* Both eval and forensics assumed a `dmix` array, so the no-direct model - the one whose whole point is having no direct route -
  crashed both tools. Both now report "direct route: ABSENT" and run.
