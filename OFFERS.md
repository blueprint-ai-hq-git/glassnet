# THE THREE OFFERS - ready to send once he approves the prices

Drafted 2026-12-05. Every claim here is backed by something already in this tree and already measured. Nothing is promised that has not been done at least
once on our own models. **Prices are marked PENDING APPROVAL - nothing goes out until he agrees the number.**

---

## Offer 1 - THE READABILITY AUDIT

**One line:** we open your model and show exactly which of its internal states produced each answer, with the arithmetic printed and checked.

**Who buys it:** a company that has to answer "why did the system decide that?" - to a regulator, an enterprise customer, an insurer, or its own board.

**What they get**

1. A statement for a sample of **1,000 decision windows**: for each one, the top contributing internal states, their weights, and the sum that produced the answer -
   with a **residual check** proving the explanation is the computation and not a story about it. (Our own tool does this at a residual of 0.0 on audio,
   8.9e-16 on image, 7.1e-15 on text, and agrees with the model's own forward pass to 3.9e-06 float32 precision.)
2. A **label-honesty report**: for every named internal feature, a measured score of whether it means what its name says, **with bootstrap confidence intervals**
   so the weak ones are identified as weak rather than buried in a pass count. (On our own published text model: 25 of 26 features survive resampling; the one
   that does not is named.)
3. A written summary of what the model **cannot** be trusted to explain.

**What we do not claim:** that the model is correct, or that the audit improves it. Transparency is not accuracy, and we say so in writing.

**Price: PENDING APPROVAL** (proposed floor: $3,000 for a model of our size; $12,000 if the client's model is large and needs porting).
**Delivery:** 10 working days. **What we need from them:** the model file, or a way to run it, and 1,000 representative inputs. No data leaves their premises
unless they choose to send it.

---

## Offer 2 - THE TRANSPARENCY DOCUMENTATION PACK

**One line:** the paperwork an organisation needs when somebody asks how the model decides - generated from the measurements, not written by hand.

**Who buys it:** the same buyer, one step later: the audit produces findings, this produces the artefact that goes in a filing, a procurement pack, or a customer
due-diligence questionnaire.

**What they get**

1. A **decision record** for the deployed model: architecture, parameter count, what each internal feature is and what it measures, with the honesty scores attached.
2. A **sample of explained decisions** in plain language plus the arithmetic behind each.
3. A **limitations page** stating what the model cannot explain, what it was not tested on, and where the audit's confidence intervals are wide.
4. The **reproduction script**: one command that re-derives every number in the pack from their model file, so the document is checkable rather than trusted.

**Why it is not just a PDF:** because point 4 exists. A competitor can write a nicer PDF; they cannot make it recomputable.

**Price: PENDING APPROVAL** (proposed floor: $2,000; $5,000 with the audit bundled).
**Delivery:** 5 working days after the audit.

---

## Offer 3 - THE ON-PREM READABLE MODEL BUILD

**One line:** their data, their rules, their names - a small model that runs on their own machine, whose internal features are named after their business concepts.

**Who buys it:** an organisation that cannot send data to an API, cannot afford per-token pricing, or needs the model to be **editable by its own staff**.

**What they get**

1. A trained model **under 50M parameters** (fits on a laptop; the entire library installs with one `pip install` and needs no GPU) whose middle layer is a
   list of **named concepts drawn from their domain**, not an anonymous wall of numbers.
2. A **rewiring session**: because the model is plain arithmetic, we sit with their team and delete a wire, add a rule, or pre-set a known rule **before**
   training - and measure what changed. This is the part no black-box vendor can offer.
3. The audit and documentation pack from offers 1 and 2, included.
4. The source. It is their model, under a free licence.

**Honest limits we state up front:** a model this size is a **specialist**, not a general assistant. It is excellent where the task is narrow and the explanation
matters (triage routing, document classification, sensor flags, eligibility checks) and it is not a chat model. We will say no to work where it does not fit.

**Price: PENDING APPROVAL** (proposed floor: $5,000 for a first build; $30,000 for a multi-concept build with rewiring sessions).
**Delivery:** 3-4 weeks. **Ongoing:** optional support retainer so the model keeps working rather than rotting.

---

## The optional second engagement (this is the "twice per company" part)

A **support and priority-fix retainer**: named contact, fixes inside 5 working days, quarterly re-audit with fresh confidence intervals, and a standing right to
request a rewiring session. **Price: PENDING APPROVAL** (proposed $500-$2,000/month).

This is the natural second sale: the audit or the build is the entry, the retainer is the relationship.

---

## First-contact message (draft, plain, no hype)

> Subject: a model whose answers can be checked line by line
>
> Hello [name],
>
> I work on small neural networks whose internal features are named and whose every answer can be broken down into the exact arithmetic that produced it - the
> explanation is checked against the computation, not written afterwards.
>
> If your team has to answer "why did the system decide that?" for a customer, an auditor or a regulator, that is the problem this solves. I can send a one-page
> example - a real model, a real decision, every contribution printed and the sum verified - so you can judge it in five minutes.
>
> No attachment, no meeting needed to see the example. Would that be useful?
>
> [name], [project], [contact]

---

## What must be true before any of these goes out

- [ ] He approves the three prices (nothing is sent with an unapproved number).
- [ ] A payment route exists (Stripe / PayPal / bank) - **his to set up**.
- [ ] The demo runs on a machine that is not this one, from a clean install, in front of a stranger.
- [ ] One referenceable result that is not our own model, or a written statement that these are all self-measured.
