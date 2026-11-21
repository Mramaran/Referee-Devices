# Perceptron Hackathon 2026: Everything We Need to Know

> Compiled 19 Nov 2026 from the competition page, its API, the official problem-statement PDF and the Round 1 results CSV.
>
> - Page: https://techfest.org/competitions/perceptron-hackathon
> - Problem statement PDF: https://techfest.org/media/compiProbStatement/Perceptron_Hackathon_by_optive_PS.pdf
> - Round 1 results CSV: https://techfest.org/media/compiResults/percepresults.csv
> - Our Round 1 abstract: [Perceptron2026_TM-23743020186.pdf](Perceptron2026_TM-23743020186.pdf)

---

## 1. Our status

| Item | Value |
|---|---|
| Team | **Ember Syndicate** |
| Team ID | **TM-23743020186** |
| Submission ID | 143 |
| Team leader | Thirumaran |
| Theme | Theme 1: Efficient AI at Scale |
| Problem | Problem 1: Cheap Fine-Tuning Across Weak, Scattered Devices |
| Our project | *Referee Devices: devices too weak to train still judge* |
| Round 1 score | **4.8 / 5** |
| Rank in theme | **5th** (Theme 1 top 5 were 5, 4.9, 4.9, 4.9, 4.8) |
| Status | **Shortlisted for Round 2 (in-person finals)** |

### Countdown (from 19 Nov 2026)

| Milestone | Date | Days left |
|---|---|---|
| Midway Check (1-page progress report) | **1 Dec 2026** | 12 |
| Finals at IIT Bombay | **15–18 Dec 2026** | 26 |
| Prize money form (if we win) | by 31 Dec 2026 | 42 |

---

## 2. About

- **Presented by:** IITB-Optiver AI Innovation Lab (sponsor: Optiver, https://www.som.iitb.ac.in/aibfsi/optiverlab.html)
- **Venue of finals:** Techfest, IIT Bombay
- **Total prize pool:** **INR 2,00,000** (split among the top 3 teams; per-place split is not published)
- **Registrations:** 3,778
- **Format:** 10 problems across 6 themes. Round 1 judged the plan only. **Round 2 requires a working build.**

---

## 3. Competition structure

| Stage | What | Scored? |
|---|---|---|
| Round 1 – Online abstract | 600–900 word abstract + optional 1-page diagram | Yes (rubric in §7) |
| Midway Check | 1-page progress report, ~15 days before finals | **No.** Checkpoint only; flags teams that stalled or **pivoted away from their stated plan** |
| Round 2 – Finals | In-person presentation + live demo of working code/prototype | Yes |

### Round 2 (Finals) details
- 25–30 teams selected across **all themes combined** (not per theme).
- Must bring **working code / prototype** demonstrating the **Minimum Viable scope** plus any stretch goals attempted.
- Present to a **joint panel of Optiver judges and IIT Bombay professors**.
- Scores are **normalised across all finalists on a common scale**; **top 3 overall** win (not top 3 per theme).
- No separate Round 2 rubric is published. Assume the Round 1 criteria carry over, now judged on execution and results.

---

## 4. Timeline

| Event | Date |
|---|---|
| Registration closed | 15 Oct 2026 |
| Round 1 deadline | 31 Oct 2026 |
| Shortlist announced | 10 Nov 2026 ✅ |
| **Midway Check** | **1 Dec 2026** |
| **Finals** | **15–18 Dec 2026** |
| Prize money form deadline | 31 Dec 2026 |
| Prize payout (NEFT) | latest by May 2027 |

---

## 5. Our problem statement (verbatim requirements)

**Theme 1, Problem 1: Cheap Fine-Tuning Across Weak, Scattered Devices**

- **Context:** Organisations want to specialise a shared model using data spread over many machines without moving raw data.
- **Challenge:** A lightweight fine-tuning scheme where
  1. even low-power devices can meaningfully contribute updates,
  2. training stays stable when devices drop out mid-run,
  3. one data-rich device can't quietly dominate the result.
- **Starter resources:** HuggingFace PEFT (LoRA) + an open FL framework (e.g. Flower), small open model (GPT-2 / TinyLlama scale).

**Minimum Viable (must demo at finals):**
- [ ] Simulate 3–5 nodes with different data splits and compute budgets
- [ ] Show the shared model converges despite the heterogeneity

**Stretch goals:**
- [ ] Simulate node dropout mid-training
- [ ] Compare a smarter aggregation strategy against naive averaging

---

## 6. What we promised in Round 1 (the Midway Check compares against this)

**Approach: Referee mixing.** OPT-125M + LoRA (PEFT), federated in Flower with a custom strategy. Only LoRA **B** is trained; **A** stays frozen at a shared init (FFA-LoRA), so averaging B averages the weight updates exactly.

Each round:
1. **Propose:** K capable devices train B and upload. Server rescales each to the median proposal norm.
2. **Score:** every device (inference-only ones in 4-bit too) measures validation-batch loss before/after each other proposal: K+1 forward passes, sends K+1 losses with standard errors.
3. **Mix:** LP picks w ≥ 0, Σw ≤ 1, minimising the worst-off quarter's expected shortfall + λ·mean predicted loss (λ = 1); gains cut by one SE; all-zero w = no update.
4. **Audit:** log each proposer's share, leave-one-referee-out change, predicted vs realised gain.

**MVP setup:** 5 simulated nodes on 1 GPU: 2 trainers (different data sizes and step budgets) + 3 inference-only. AG News, Dirichlet label split, one capable node holds 60%. Plot every device's test loss/accuracy vs rounds, 5 seeds.

**Stretch:** dropout 0–50% per round (random or weak-only); an absent referee gets the worst score any present device gave. Compare against FedAvg, and run referee mixing over HO-FL's updates.

**Main experiment:** 8 nodes (4 capable, 4 inference-only), AG News Dirichlet, 10 paired seeds.
- Metrics: worst-device test loss, mean loss, accuracy, proposer shares, no-update rounds, forward passes and bytes per device per round.
- Baselines: FedAvg-LoRA, FedProx-LoRA, uniform mixing, HO-FL (same forward-pass budget), FedMGDA+ (oracle gradients).
- Ablations: drop inference-only rows; server-held validation set (Zeno-style); accept/reject-only referees (BaFFLe-style); smaller scoring batch.

**Committed claim:** on a split no referee scores, referee mixing lowers worst-device loss vs uniform mixing, vs the no-inference-only-rows LP, and vs HO-FL in **≥ 9 of 10 paired seeds with 95% intervals**, while mean accuracy stays **within 1 point of FedAvg-LoRA**.

**Pre-registered pivot rule:** 5-seed pilot first (seeds outside the main ten). Continue only if referee mixing wins ≥ 4/5 in both comparisons; otherwise switch to **superquantile aggregation**. *(Pivoting this way was declared in advance, so we can defend it at the Midway Check.)*

**Our own milestone plan (from the abstract):**

| Milestone | Target date | Status |
|---|---|---|
| Minimum viable | 17 Nov 2026 | ⚠️ date has passed, confirm |
| Main experiment (8 nodes, 10 seeds) | 24 Nov 2026 | |
| Dropout + HO-FL, Midway report | 1 Dec 2026 | |
| Ablations | 8 Dec 2026 | |
| Demo + slides freeze | ~12 Dec 2026 (suggested) | |

**Stated limits:** inference-only devices vote but can't add directions; robust to noisy referees, not dishonest ones; referees see proposals, so no secure aggregation.

**Roles:** one member owns the simulation, one the mixing program, one the evaluation. Compute: free Colab/Kaggle GPUs + one personal GPU (< 1 h T4 per run, estimated).

---

## 7. Judging criteria (Round 1 rubric; expect the same lens at finals)

| Criterion | Weight | What reviewers check |
|---|---|---|
| Problem Understanding & Relevance | 20% | Correct technical crux; realistic scope for the MV bar |
| Technical Soundness & Feasibility | 25% | Method valid; tools/datasets suited; buildable by 3 people |
| Innovation / Novelty | 20% | Goes beyond the starter-resource baseline |
| Clarity & Structure | 10% | Precise, concrete, not buzzword-heavy |
| Impact & Rigor of Evaluation | 15% | Meaningful metrics/baselines that actually prove the claim |
| Team Fit & Readiness | 10% | Skill mix fits; credible milestones |

Scale per criterion: 5 Excellent · 4 Strong · 3 Adequate · 2 Weak · 1 Poor. Weighted score = Σ(score × weight), normalised to rank.

**Finals checklist derived from this:**
- [ ] Live demo of MV: 3–5 heterogeneous nodes converging
- [ ] Clear plot: worst-device loss, referee mixing vs FedAvg/uniform, with seed intervals
- [ ] Show the 60%-data node *not* dominating (proposer-share plot from the audit log)
- [ ] Dropout run (stretch)
- [ ] Novelty slide: comparison table vs FedAvg / FedMGDA+ / FedFomo / Superquantile
- [ ] Honest limits slide
- [ ] Results reproducible from seeds

---

## 8. Rules

1. Register on techfest.org; the Team ID is used for all references.
2. Organisers' and judges' decisions are final. Techfest may verify participant details.
3. Techfest is not responsible for late or lost entries.
4. Solutions must be **original** and not protected by existing patents, copyrights or publications.
5. Updates are posted on techfest.org; registered participants get email notifications.
6. **All queries go through the Doubt section of the Techfest Competition Portal.** Emailed queries are ignored.
7. Official announcements come from **satwik@techfest.org**.
8. Round 1 and **Midway Report** submissions only via the Techfest website, **by the Team Leader only**. **Multiple submissions → possible disqualification.**

### Eligibility
- Students with a valid institutional ID; cross-institutional teams allowed.
- Max 3 members per team.

---

## 9. Certificates & prizes

- **Top 3 teams (Round 2):** Certificate of Excellence + share of INR 2,00,000.
- **All Round 2 qualifiers:** E-certificate.
- **Payout:** NEFT, latest by May 2027.
- **Prize form:** on the Techfest website after the finals (link visible via the registered email), **submit by 31 Dec 2026**. Have ready:
  1. Account holder's name
  2. Account number
  3. Bank name and branch
  4. IFSC code

---

## 10. Contacts

| Purpose | Contact |
|---|---|
| Competition coordinator | Sai Mahanth: mahanth.techfest@gmail.com, 9063713590 |
| Official announcements | satwik@techfest.org |
| Queries (only valid channel) | Doubt section on the competition page |
| WhatsApp community | https://chat.whatsapp.com/K56nSp2WtJ62WfelpxqoKM |
| Techfest Discord | https://discord.gg/XfzAud8MNk |

---

## 11. Competition landscape (Round 1 results)

The results CSV lists 51 teams: ranks 1–5 in each of the 6 themes (30 teams), then 21 more rows without a theme rank. Ranked scores range from 4.7 to 5.0.

**Theme 1: Efficient AI at Scale (ranked)**

| Rank | Team | Score |
|---|---|---|
| 1 | Varchasva | 5.0 |
| 2 | Luna | 4.9 |
| 3 | 2bits | 4.9 |
| 4 | Trust the Gradients | 4.9 |
| **5** | **Ember Syndicate (us)** | **4.8** |

Other Theme 1 rows without a rank: Team Name (4.15), delulus_unite (4.7).

Since finals scores are normalised across all themes, we compete against all ~30 finalists for the top 3, not just Theme 1.

---

## 12. All 10 problem statements (reference)

| # | Theme | Problem | MV summary |
|---|---|---|---|
| 1 | Efficient AI at Scale | Cheap fine-tuning across weak, scattered devices **(ours)** | 3–5 heterogeneous nodes; convergence |
| 2 | Efficient AI at Scale | Long-context inference in less memory (KV cache compression) | Existing method's memory savings + recall accuracy drop |
| 3 | Cause & Effect | Off-policy evaluation of a deployed policy | IPW/DR estimate; case where it differs from naive before/after |
| 4 | Markets & Trading | LOB forecasting under regime shifts | Direction/spread prediction + KS-test shift detection |
| 5 | Markets & Trading | Market-impact-aware execution | TWAP/VWAP baseline + agent beating it on slippage (ABIDES) |
| 6 | Markets & Trading | Cross-asset stat-arb with latency budgets | Mispricing detection + decay time |
| 7 | Agents | Dynamic shared-resource allocation | Rule-based allocator + RL/planning agent beating it on shifts |
| 8 | AI That Teaches | Misconception-tracing tutor | Classify into 3–5 misconceptions + generate targeted problem |
| 9 | Trustworthy AI | Guardrail before agent acts | Verify one action class vs source; catch a bad action |
| 10 | Trustworthy AI | Text + time-series fusion with conformal bounds | Fusion model + MAPIE confidence bounds |
