# 003 — When influence functions are allowed

**Date:** 2026-08-23   **Status:** accepted

## Decision
No influence-function machinery — EK-FAC, Kronfluence, or equivalent — until **both** gates pass:

1. **Phase 2 gate:** a measured, meaningful stage transition exists that is worth explaining.
2. **Phase 3 gate:** cheap attribution (activation difference, representation similarity, gradient
   dot products) produces per-dimension scores that are seed-stable **and** not one common factor.

Phase 4 then compares a small number of methods, escalating only where the cheap method demonstrably
falls short.

## Context
"Which training data caused this behavior?" invites reaching for the most sophisticated available
estimator first. Influence functions at LLM scale are expensive to implement, expensive to run, and
have well-known fragility (Hessian approximation quality, non-convexity, checkpoint dependence).
The project's question is scientific, not methodological.

## Alternatives considered
- **Start with EK-FAC.** Strongest estimator, best prior art. Rejected: it front-loads weeks of
  implementation onto an attribution target that may not exist. If Phase 2 shows no stage
  transition, or Phase 3 shows attribution has no dimensional structure, that work is wasted.
- **Skip attribution; go straight to data ablation.** Retrain repeatedly with random subsets removed
  and see what moves. Rejected: the search space is far too large, and without a per-dimension
  prediction the result cannot distinguish H3 from "removing data changes things".
- **Use only cheap attribution throughout.** Tempting, and it may suffice. Not adopted as a decision
  because if Phase 5's lesion fails, we must be able to distinguish "the hypothesis is wrong" from
  "the attribution was too crude to find the right examples" — which requires at least one stronger
  method as a check.

## Why chosen
Cheap methods are hours, not weeks; they answer the structural question (are the per-dimension
scores distinct?) that decides whether the expensive method has anything to estimate. The gate order
follows the cost gradient: cheapest test of the load-bearing assumption first.

There is also a scientific reason, not only a budget one. The load-bearing claim of Phase 5–6 is a
**selective** effect under retraining. That claim is validated by the retraining, not by the
attribution score. A better estimator produces a better candidate set; it does not make a weak
dissociation strong.

## Risks
- Cheap attribution may produce a false negative on H3 — real dimensional structure that activation
  similarity cannot see — and we would stop early. **Mitigation:** before declaring H3 dead, run one
  stronger method on a subsample as a check. Record that check in the experiment file.
- "Do not turn this into an influence-functions benchmark" can be over-applied into never comparing
  methods at all. Phase 4 exists precisely to compare a *small number*.

## What would make us revisit
- Cheap attribution passing its gate but its top-attributed examples failing the Phase 5 lesion →
  escalate the estimator before abandoning H3.
- A published, maintained implementation making EK-FAC on a 1B model a day of work rather than weeks
  → the cost argument weakens and the gate can move earlier.
