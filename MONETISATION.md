# How this project makes money

## In plain words, first

**We never pay anybody.** The licence is free for us and free for everyone who uses the project. There is no fee, no subscription, no royalty going out.

**Money comes from one thing only:** a company wants to use this code but does **not** want to show its own source code to its users. The free licence says
"yes, use it, but if you run it as a service your users may ask for the source". A company that refuses that has to buy a **permission slip** from us instead.

Think of it like a free recipe. Anyone may cook it, change it, and even sell meals made from it. But if they sell it as a secret product, they must hand the
recipe to their customers. Some companies would rather pay us than hand it over. That payment is the whole business.

**Nobody else pays:** not students, not hobbyists, not researchers, not a company using it internally, not someone running it for their own users as long as
they comply with the licence.

**Nobody is forced to buy.** If no company ever wants the permission slip, we earn nothing from the licence, and that is the honest risk. The licence does not
create money by itself; it creates the **right to sell** it later.


This page exists because the licence alone does not answer the question a reader actually asks: *if a million people use this, who pays, how much, and
what do they get?* Everything here is a **policy proposal by the project owner**, not a legal document and not legal advice. The binding terms are in
`LICENSE` (AGPL-3.0) and, for anyone who needs different terms, in a signed commercial agreement.

---

## 1. The licence that is in place, in one paragraph

The code, the weights and the documentation are released under the **GNU Affero General Public License v3 (AGPL-3.0)**, with a **commercial licence
available as an alternative**. AGPL-3.0 is a real open-source licence: anyone may use, study, modify and redistribute this work, for free, including
commercially. The single clause that creates a business is **section 13**: if someone runs a *modified* version as a network service that other people
interact with, they must offer those users the corresponding source. Most companies that want to build a product on top of this do not want that
obligation, so they buy the commercial licence instead. That is the whole mechanism. Nothing is hidden and nothing is restricted for individuals,
students, researchers or hobbyists.

---

## 2. Why not a modified MIT licence, when many repositories use one

Because "modified MIT" is not one thing, and the versions that restrict commercial use fail in a specific, measurable way:

| option | what it is legally | what happens on GitHub | who can adopt it |
|---|---|---|---|
| MIT, unchanged | OSI open source, no restrictions | badge reads MIT, adoption is frictionless | everyone, and nobody owes you anything |
| MIT + "no commercial use" | **not** open source by the OSI definition; a custom contract | badge reads **NOASSERTION**, which is what GitHub prints when it cannot identify terms | almost nobody without a lawyer reading it |
| MIT + Commons Clause | source-available; blocks selling the software | NOASSERTION | rare, and legal teams treat it as proprietary |
| Business Source Licence (BSL) | source-available, converts to open source after a delay | recognised, but **not** open source until conversion | companies accept it, individuals often do not |
| **AGPL-3.0 + commercial** | OSI open source **and** a paid path | badge reads **AGPL-3.0** | everyone for free use; companies pay to avoid section 13 |

This project already lived through the failure mode once. The earlier custom "BAL-1.0" licence was reported by GitHub as **NOASSERTION** — legally
unclear, do not touch — which is worse than either extreme: it scares away the individuals who would have used it for free *and* it does not convince a
company to pay, because there is no clean right to buy. It is preserved unedited as `LICENSE-BAL-1.0` for the record and is not in force.

A modified MIT is defensible when the only goal is "no company may sell this". It costs you: the open-source badge, a large share of individual
adoption, and the ability to say the project is open source without qualifiers. AGPL gets the same protection against freeloading *products* while
keeping the badge, the adoption and the goodwill. That is why it was chosen.

---

## 3. What is free, what is paid, in plain examples

| who they are | what they do | do they pay? |
|---|---|---|
| a student, researcher, hobbyist | runs it, modifies it, publishes results | **no**, ever |
| a startup prototyping | uses it internally, not shipped to third parties | **no** |
| a company serving its **own employees** | internal tool, source shared inside the company | **no** |
| a company embedding it in a **closed-source product** they sell | ships it to customers without releasing their code | **yes** — commercial licence |
| a company offering it **as a paid hosted service** to third parties | their customers interact with a modified version over the network | **yes** — commercial licence |
| a company wanting it under **their own brand** | white-label or OEM distribution | **yes** — OEM licence, negotiated |
| anyone needing a **support contract, SLA or security backports** | running it in production with a phone number to call | **yes** — support subscription |
| a contributor | sends a patch that is merged | **no**, and the CLA is what lets their work be licensed commercially at all |

The line is not "how big you are" and not "how many users". It is **whether you take the source obligations off**. A ten-person team with no product pays
nothing. A company with a thousand internal users pays nothing. A company that resells access pays.

---

## 4. The million-user question, with the arithmetic shown

No number on this page is a measurement of the market; these are the inputs the owner sets, and the output is the arithmetic that follows. Change any
input and the output changes with it.

Let the paying fraction of users be `f`, the annual price per seat be `p`, and the number of users be `N`.

```
annual revenue = N x f x p
```

| scenario | `N` | `f` | `p` | annual revenue | note |
|---|---|---|---|---|---|
| one company, internal deployment | 1,000,000 | n/a | flat `p_flat` | `p_flat` | seat counting is not how enterprises buy; they buy a flat annual licence |
| one company, OEM white-label | 1,000,000 | n/a | negotiated | negotiated | priced against their own revenue from the product, typically a royalty |
| many small teams, hosted offering | 1,000,000 | 2% | `p_mid` | `20,000 x p_mid` | only the companies reselling access are counted at all |
| individual users of a hosted service run by someone else | 1,000,000 | 0 | 0 | 0 | the host pays; the end users never see this project |

Two honest consequences that follow from the table rather than from optimism:

1. **End users do not pay.** This is infrastructure. The payer is whichever organisation takes the AGPL's source obligation off, and there are far fewer
   of those than there are users. A page promising revenue per user would be a fantasy.
2. **A flat enterprise licence is the only sane price for large deployments.** Per-seat pricing against a million users of a free library produces a
   number no procurement team will sign, and it punishes exactly the companies whose adoption helps most.

Suggested starting ranges, stated as proposals for the owner to set and revise, not as facts: an annual enterprise licence in the low five figures, an
OEM royalty negotiated as a percentage of the product's revenue, and a support subscription priced per year per deployment. The owner decides these; this
page exists so the decision is written down in one place instead of being reinvented per conversation.

---

## 5. The revenue lines, other than dual licensing

- **Commercial licence** for closed products and hosted services (above).
- **OEM / white-label licence** where the product carries someone else's brand.
- **Support and SLA subscription**: response times, security backports, upgrade assistance.
- **Consulting and integration**: making a specific deployment work.
- **Sponsored development**: a company pays for a feature it needs, and the work lands in the open tree when it does not leak their advantage.
- **Training and documentation** for teams adopting it.
- **The name.** "GlassNet" identifies this project. Distributing a modified version under that name is not permitted without written agreement; the
  licence grants rights to the code, not to the project's identity.

---

## 6. The thing that makes all of this possible: the CLA

`CLA.md` is why dual licensing works at all. If a contributor's patch is merged under the AGPL alone, the owner cannot later sell a commercial licence
covering that patch without tracking down every contributor. The CLA grants the owner the right to license contributions under other terms. Without it,
the first outside patch weakens the commercial option; with it, the option stays intact for everyone who ever contributes.

---

## 7. What this page is not

It is not legal advice, and it is not a contract. The AGPL-3.0 text in `LICENSE` is the actual grant for anyone who does not sign anything. Anything in
this page that contradicts `LICENSE` is a drafting mistake in this page. Before signing a commercial agreement, or before relying on these terms for a
company with a legal department, take advice from a lawyer in the relevant jurisdiction. The one thing worth paying a lawyer for first: confirming that
the CLA actually gives the owner the relicensing rights this page assumes.

---

## Can the licence change later? Yes, but one thing can never be taken back

The question that gets asked next is always: *once this is popular, can we tighten it and start charging?* The honest answer has three parts, and the middle
one is the one that hurts.

**1. Future versions can be licensed however we like.** Anyone who owns the copyright can publish the next release under a different licence. That is why
`CLA.md` matters so much: if a contributor's patch is merged without a CLA, that contributor owns their part and the project can no longer be relicensed
without their permission. With the CLA in place, relicensing stays possible for every future version.

**2. A licence already granted cannot be revoked.** Everyone who received a copy under AGPL-3.0 keeps those rights to that copy, forever. Tightening the
licence in version 2 does not take anything away from version 1: the last AGPL release stays free, and anyone can fork it and carry on building from it. This
is not a technicality, it is the main reason companies think hard before tightening: Redis, Elastic and MongoDB all relicensed their popular projects, and all
three were immediately forked by their own communities (Valkey, OpenSearch, FerretDB). The fork keeps the users and the goodwill, and the original keeps the
name.

**3. Charging users usually does not require changing the licence at all.** The realistic money path is not "make the free thing paid", it is:

- **open core**: the readable model stays free; paid features sit beside it (hosting, dashboards, the training console, enterprise integrations);
- **a hosted service**: people pay for convenience and for someone else to run it, while the code stays open;
- **support and SLAs**: companies pay for a phone number and for security backports;
- **commercial and OEM licences**: as described above, for companies that will not publish their source.

All four of those can be built and priced without touching the licence, and each one keeps the adoption that makes the project worth paying for. Changing the
licence is the tool for one specific case: someone is monetising the project heavily while refusing to contribute back, and the community is being taken
advantage of. That is a real reason. "We would like more money" is not, because the fork is free and the goodwill is not recoverable.

**What must be true now, so the option exists later:** every contribution passes through the CLA; the copyright in the project stays with its owner; the name
"GlassNet" is used as the project's identity rather than handed out freely; and each release records which licence it shipped under, in this file, so the
history cannot be rewritten later by accident.

### If it is ever tightened, use a known licence rather than a custom one

A custom licence is the most expensive option available, and not in money. GitHub cannot identify it, so the repository is labelled **NOASSERTION**, which reads
to a reader as "legally unclear, do not touch": individuals stay away, and a company's legal team will not approve a bespoke contract it has never seen. This
project already made that mistake once with the licence that is kept, unedited, as `LICENSE-BAL-1.0`.

If the decision is ever to tighten, the versions used by projects that did it are the ones to copy, because lawyers already have opinions about them:

| licence | what it does | who used it | what happened next |
|---|---|---|---|
| **BSL 1.1** | source-available; each release converts to a real open-source licence after a stated number of years, with one named "additional use" restriction (usually "you may not offer it as a competing hosted service") | HashiCorp (Terraform), MariaDB, CockroachDB | OpenTofu forked Terraform from the last open version; the BSL version kept the enterprise customers |
| **Elastic License 2.0** | source-available; no offering it as a managed service, no circumventing the licence keys | Elasticsearch, Kibana | AWS forked OpenSearch; Elastic later added AGPL back as an option |
| **AGPL + commercial** (current) | open source, with the section-13 obligation that companies pay to avoid | Grafana, Nextcloud, this project | forks are legally possible but rarely worth it, because the free version is already complete |

**The pattern nobody escapes:** every project that tightened got forked from its last open release, and the fork took the community while the original kept the
brand and the paying customers. That is a survivable outcome for a company with revenue and support, and a fatal one for a project whose only asset is
goodwill. It is a decision to make once, with a reason, not a lever to pull whenever revenue is disappointing.

**And the part that is not a licence question at all:** you cannot buy a licence for code you already own. There is nothing to purchase from anyone. What money
buys is a lawyer's time to draft the alternative terms and to confirm the CLA actually grants the relicensing right this page depends on.

---

## Using our own code closed, under another company, and moving the company to another country

Two questions that come up together, and the first one has a cleaner answer than people expect.

### 1. Can we build a closed product from our own open-source code, under a different name and a different company?

**A licence binds the people you give it to, not you.** The copyright owner can do anything with their own work, including shipping it closed. So the short
answer is yes: the same code can be the open project and the engine of a closed product, and no fee is owed to anyone, because the owner is not a licensee of
themselves.

Three conditions make the difference between "yes, cleanly" and "no, we have a problem":

- **Every outside contribution must be under the CLA.** If a patch from another person is merged without it, that person owns their part, and shipping the
  result closed becomes a copyright problem. This is not a technicality: it is the single most common way an open project loses the ability to do this.
- **If a separate legal entity is involved, it needs paper.** A second company, even one owned by the same person, is a separate legal person. If the
  intellectual property sits with the first company, the second one is a third party as far as the licence is concerned, and running it closed without a written
  licence or an IP assignment would be a breach. The fix is a short written intra-group licence or assignment, not money.
- **Third-party components keep their own obligations.** Anything MIT or Apache-2.0 inside the tree still requires its attribution and notice, in the closed
  product too. That is easy to satisfy and impossible to ignore.

**The naming part is separate from copyright.** Copyright governs the code; a trademark governs the name. Shipping the same engine under a different product name
is exactly what trademarks are for, and it is perfectly normal. What is not permitted is publishing a *modified version of this project* under the name
"GlassNet" without permission, because that misrepresents whose work it is.

**The honest caveat is trust, not law.** If the open project looks like a funnel for a closed product that never gives anything back, the community reads it
that way and leaves. That is why the usual shape is **open core**: the readable model and the training path stay open, and the closed layer sits beside them
(hosting, dashboards, integrations). Legal permission and community permission are two different things, and only the first one can be signed.

### 2. What happens if the company moves from India to the United States or Turkey?

**What does not change:** the copyright, and the licence text. India, the US and Turkey are all Berne Convention countries, so a work created and owned in one is
recognised in the others. The AGPL keeps meaning exactly what it means today, and the code does not need re-licensing because the owner changed address. Existing
grants under the commercial licence also survive, because they are contracts with a named party.

**What does change, and needs doing on paper:**

- **The IP must be formally assigned or licensed to the new entity.** A company that is dissolved or left behind cannot own anything. Whether it is a US C-corp
  or a Turkish company, the intellectual property has to move with a signed instrument, and the sooner that document exists the cheaper it is.
- **Tax on the transfer.** Moving valuable IP between countries is a transfer of an asset, and tax authorities treat it that way: an exit charge may apply in
  India, and related-party transfers must be at arm's length. This is the item that surprises people, and the one worth professional advice on before moving
  rather than after.
- **Contractor and contributor paperwork.** CLAs and contracts signed with the old entity need re-papering to the new one, or the new entity cannot rely on them.
- **The trademark is territorial.** The name has to be registered in each market it is used in; a registration in India does nothing in the US or Turkey.
- **Which privacy law applies changes.** India's DPDP Act, Turkey's KVKK and the EU GDPR all attach to where users are and where the operator is. A move changes
  the obligations, not just the paperwork.
- **Export rules follow the technology, not the office.** The US treats advanced AI models and their weights as controlled technology in some cases, so a US
  entity, or a US-origin component, can bring rules with it. Turkey is not a sanctioned jurisdiction, but the rules travel with the technology rather than with
  the address.

**The practical sequence, if a move is ever likely:** keep the intellectual property in the entity that is going to survive, licence it in writing to whatever
entity operates the product, register the name where users are, and make the move **before** there are paying customers and outside contributors. After that,
every migration costs more and risks the one thing that cannot be bought back: the contributors' trust.

**None of this is legal advice.** It is the general mechanics, written down so the decisions are made once and on purpose. A lawyer in the jurisdiction of the
moving entity, engaged before the move, is cheaper than any of the mistakes described above.
