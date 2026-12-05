# GOAL: revenue this month, a portfolio by end of January

Set 2026-12-05 on his instruction: *"the computer is on, work till the end of this month; we have to make this project really great and working and money making, and not just from this project - 50 different things after - till end of this year... end of this month we have to start making, and till January ending all of those."*

He is out of town. The machine stays on and this file is the standing objective every wake reads.

---

## Part 1: what "done" means, in dates

| date | target | how it is proven |
|---|---|---|
| **2026-12-10** | three derived offers packaged and priced (audit, documentation pack, on-prem build), ready to send; payment route chosen | the three one-page offers exist, each with a price, a deliverable list and a sample; he has approved the prices |
| **2026-12-17** | proof pack finished: the readable model matches a normal model on **image**, the text number settled, the X-ray demonstrated on both | numbers in `STATUS.md` recomputable from checkpoints in the tree |
| **2026-12-24** | first paying customer signed, or the first invoice sent and acknowledged | a signed order or a sent invoice with a real name on it |
| **2026-12-31** | revenue **started**: at least one payment received | bank/processor statement |
| **2027-01-31** | portfolio running: 10 offers live, 40+ companies contacted across 8+ countries, 3+ paying | the tracker file, kept honestly, with names and dates |

**The honest version of the ambition.** "50 different things by January, with every company twice in every country" cannot be promised by me and I will not pretend it can. What can be built by 31 January is a **repeatable sales asset factory**: 10 packaged offers, a country-by-country target list, and a working pipeline. 50 products is a 2027 number unless most of them are thin - and thin products do not earn. I am building for repeatable, not for a count.

**What "twice from each company" is taken to mean:** two engagements per customer - the **licence** plus a **paid follow-on** (support retainer, audit, or training). That is the only reading that makes the arithmetic work, and it doubles revenue per sales conversation instead of doubling the number of conversations.

---

## Part 2: the project stays FREE - the money is in what the freedom lets us build

His framing, 2026-12-05, and it is the better one: *"if the work is done properly it will just be a free project, but the power of it we can use in so many ways to
make money - rather than using a regular black box."*

So the core is not the product. **The core stays free, open, and complete.** What we sell is the thing a black box makes impossible:

* **You can look inside it.** A black-box vendor sells you an answer and a promise. We can hand a customer the actual arithmetic: every concept contribution, the
  residual proof, the asymmetries. That is what makes an audit, a compliance document, or a certification worth paying for.
* **You can change it, on purpose.** Deleting a wire, adding a rule, pre-wiring a known law of the business before training. A black box cannot be edited by its
  owner; ours can. Custom work becomes possible, and custom work is billable.
* **It runs where you are.** Small enough for on-premises and for a laptop; no per-token bill, no data leaving the building. That is the entire argument for
  on-prem deployment, and it is where the money in this market actually is.
* **It costs nothing to try.** The free core is the distribution: nobody pays to evaluate, so the sales conversation starts at "look" instead of "sign".

**The derived things we can sell** (this is the "50 different things" - each one a product, not a licence):

1. **Readability audit** of a client's model or decision system, using `lens/xray.py` as the instrument. $3,000-12,000 per engagement.
2. **Transparency documentation pack** - the evidence a regulator or enterprise buyer asks for, generated from the X-ray rather than written by hand. $2,000-5,000.
3. **Custom on-prem build** - their data, their concepts, their rules, pre-wired and readable. $5,000-30,000 per build.
4. **Hosted app instances** for teams that want it managed: $50-500/month per seat, no per-token metering.
5. **Support and priority-fix retainer** - $500-2,000/month. This is the natural *second* engagement with the same company (see Part 1).
6. **Workshops and training** - two days, $1,500-3,000, teaching a team to read and rewire their own models.
7. **Vertical builds** - the same core, packaged for one industry's need: medical triage explanations, credit decision documentation, school assessment, sensor
   monitoring. Each is a separate product with its own price, built once and sold many times. *This is where "50 things" becomes realistic: 50 verticals and
   integrations, not 50 models.*
8. **The commercial permission slip stays available** (AGPL-3.0 free, paid exemption for closed-source use) but it is now the **side door, not the business**:
   $1,500 / $7,500 / $25,000 a year by company size. If a company wants to hide their fork, they can buy the exemption; nobody needs to, to use the project.

**Why this beats licensing a black box:** a black-box licence is priced on capability, so it competes with every other black box on the one axis where we are not
trying to win. Products built on a free transparent core are priced on *access and adaptation*, which is exactly what our model is uniquely good at.

**The risk, stated:** derived products need selling, pricing and delivery - work that is not code. If we only build, revenue stays zero. Part 5 lists what needs
him for that reason.

---

## Part 3: countries

Priority order, by where transparency obligations bite hardest and English works as the sales language:

1. **Germany, Netherlands, France, Spain, Italy** - EU AI Act transparency obligations; mid-size firms with on-prem requirements.
2. **United Kingdom, Ireland, Canada, Australia** - English, similar procurement.
3. **United States** - largest budget, slowest to buy compliance.
4. **India, Singapore, Japan, South Korea** - partner/reseller route rather than direct.

"Presence in each country" is achieved by things that can be done without travel: a listing in each country's relevant directory, a translated one-pager, a local partner, and a mention in local press or a conference. This is were I can do real work unattended; the introductions are his.

---

## Part 4: what I do while he is out of town (autonomous, this list is the queue)

**A. Finish the proof (the sales asset that matters most)**
- [ ] text: our arm to 30 epochs, three seeds, matched against the 68.60% ±0.14 control *(running now)*
- [ ] image: X-ray the published 87.41% model - pixels to concepts to answer, no training needed
- [ ] audio: verify Speech Commands licence (CC BY 4.0), build the front-end, first arm
- [ ] video: blocked pending his decision on a licensed source - recorded as blocked, not skipped

**B. Package what exists so it can be bought**
- [ ] `pip install`-able package and a Docker image
- [ ] one-line install that refuses rather than half-works
- [ ] three one-page offers (licence / audit / compliance pack) with prices and deliverables
- [ ] invoice template, order form, and a plain "how to buy" page
- [ ] model cards on the hub, with the honest numbers and the licence

**C. Make it findable without spending money**
- [ ] submit to package indexes, model hubs, awesome-lists and directories - these are the real "mentions"
- [ ] translated one-pagers: DE, FR, ES, NL, JA
- [ ] a press kit with the reproducible numbers and one picture

**D. Find the buyers**
- [ ] 40-company target list across the priority countries, with the reason each one is a fit
- [ ] outreach templates, in the project voice: plain, honest, no invented numbers
- [ ] the tracker: company, country, contact, date contacted, reply, outcome

**E. Keep the machine honest**
- [ ] every claim on a public page recomputable
- [ ] no number published that was not measured in the run that published it
- [ ] these two files stay current: this one, and `lens/runs/AUTOPILOT-LOG.md`

---

## Part 5: what I cannot do, and what needs him

I will not pretend these are mine to do. Each one blocks money and each one takes him under an hour:

1. **Receive money.** A Stripe/PayPal/business account needs his identity and bank. I can prepare the invoices, the order form, the prices and the wording; the account is his.
2. **Sign.** Contracts need a legal person.
3. **Decide the prices.** I propose; he approves or changes. Nothing goes out with a price he has not agreed to.
4. **Be the human on a call.** I can write the deck, the script and the answers; the call is his.
5. **An entity.** Invoicing a company from a personal name works for small deals; anything enterprise needs a company behind it.

**If none of those happen, revenue is zero however good the technology is.** That is the honest dependency and it is the reason this section exists rather than being quietly omitted.

---

## Part 6: rules that do not bend, even for money

- Nothing is claimed that was not measured. No invented customers, no invented benchmarks, no "industry-leading" without a number behind it.
- The licence never changes without him. AGPL-3.0 stays; the commercial option is a permission slip, not a relicense.
- No spend. No paid ads, no paid datasets, no subscriptions.
- No scraping, no cold-spam to individuals, no pretending to be a person. Companies are contacted; people are not tricked.
- The open project stays open. Selling the permission slip only works because the free version is real.


---

# THE 50 CRORE TARGET (set 2026-12-05) - and the honest arithmetic behind it

He asked for **minimum Rs 50 crore by end of December or end of January**, to leave India, build multiple assets and cover the running bills including the
agent's API bill. This section exists so that number is worked on seriously instead of being repeated back to him.

## What Rs 50 crore actually is

* **Rs 5,00,00,000** - and about **$5.68 million** at an assumed Rs 88 to the dollar (assumption, not a measured rate).
* The window he named is about **8 weeks**, with **zero paying customers today**, one developer, no company entity, no payment account.

## What it would take to earn it in 8 weeks

| offer | price | deals needed | per week |
|---|---|---|---|
| readability audit | $10,000 | **568** | 71 |
| transparency pack | $5,000 | **1,136** | 142 |
| custom on-prem build | $30,000 | **189** | 24 |
| enterprise licence | $80,000 | **71** | 9 |
| support retainer (1 yr) | $18,000 | **316** | 40 |

Or, in single deals: **one** strategic licensing/partnership at $5.68M, **five** enterprise deals at $1.14M each, or **twenty** mid deals at $284k each.

## The honest verdict

Selling audits and builds cannot produce Rs 50 crore in 8 weeks. A solo operator having 2-4 real sales conversations a week lands **16-32 conversations**, and
at a generous 10% close rate that is **2-3 signed deals - roughly $10,000 to $30,000**. That is the band this project can honestly reach by end of January,
and reaching it would already be a genuine achievement: it would be the first revenue this project has ever earned.

Rs 50 crore is not a sales target. It is one of three things, and each has a different clock:

1. **A single strategic deal** - a company licenses or buys the technology outright. Needs a company entity, a deck, a working demo, and him in the room.
   Possible in months, not weeks, and it is the only path to that number inside a year.
2. **Investment** - money in exchange for equity, which is **capital, not revenue**. Same prerequisites, different buyer (funds, angels, accelerators).
3. **A longer revenue ladder** - 2 to 4 years of compounding the offers above. That is how every software company actually gets to that size.

**What I will not do is pretend the target is close.** If I wrote "we will hit 50 crore" on a page, the page would be worthless and the plan behind it would be
built on a number nobody believes. What I can do is make the honest path as fast as it can go.

## Fixed costs that must be covered first (small, but they come before profit)

* **Agent API bill - about Rs 1,000 a month** (his figure, 2026-12-05). Small in dollar terms (roughly $11) but it is the first claim on any revenue and it must be
  covered before profit: one audit at $3,000 covers two and a half years of it.
* Disk, electricity, and the machine - already sunk, no new spend allowed.
* No ads, no paid data, no subscriptions (standing rule).

## The ladder, with the only dates that are worth writing down

| date | target | why it is that number |
|---|---|---|
| 2026-12-31 | **first revenue: $2,000-10,000** | one signed audit or build from the first conversations; covers the API bill and proves someone pays |
| 2027-01-31 | **$10,000-30,000 cumulative** | 2-3 deals; the pipeline is real by then |
| 2027-04-16 (his birthday) | **$50,000-150,000 cumulative, or a strategic conversation in progress** | a year of compounding, or the start of the one deal that changes the scale |
| 2027-12-31 | **$500,000+ and a company entity** | the range where a strategic deal or a raise becomes plausible |

**The thing that actually unlocks the big number is not more code.** It is a company, a demo that runs on someone else's laptop, three referenceable results, and
a founder who can take a meeting. Two of those are mine to build. Two are his.

## What I do every day regardless

1. Push the proof: numbers that make the transparency claim checkable (image, text, audio, the X-ray).
2. Package the free core so it installs and runs anywhere in one command.
3. Write the three offers, the target list and the outreach, so that when he has a free hour, the only thing left to do is send.
4. Keep the machine honest: no invented numbers, no claimed customers, no promised dates.
