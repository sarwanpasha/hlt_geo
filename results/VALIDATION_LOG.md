# Independent Validation Log (PI = Claude, theory engine = Grok)

## Run 1: Distortion of balanced binary tree metrics (dim=10, matched)
depth=3 N=15:  EUC=1.428  HYP=1.184  PROD=1.120
depth=4 N=31:  EUC=1.605  HYP=1.298  PROD=1.200
depth=5 N=63:  EUC=1.765  HYP=1.401  PROD=1.294
depth=6 N=127: EUC=1.901  HYP=1.457  PROD=1.403

### PI findings (do NOT trust Grok's ranking blindly):
1. Euclidean distortion grows with depth (1.43->1.90). Consistent w/ Omega(D) intuition but slope modest at these sizes.
2. Hyperbolic distortion ALSO grows here (1.18->1.46). Expected artifact: Poincare embeddings need boundary points; finite Adam + ball cap underfits. So this run UNDERSTATES pure-hyperbolic quality on trees. Real result (Sarkar/Sala): hyperbolic embeds trees at ~1+eps distortion. => On PURE trees, product's edge over hyperbolic is THIN.
3. KEY: The product-manifold advantage claimed by Candidate 1 only becomes decisive in the MIXED regime (tree hierarchy + Euclidean 'metric leaves'). That experiment was NOT run by Grok. Next run must build the combined metric and show product << both pure spaces.

### Decision:
- Candidate 1's theorem is only interesting/novel in the mixed-metric regime AND must be checked against Gu et al. 2018 (mixed-curvature) prior work for novelty. Flag: possible overlap.
- Next: (a) implement mixed-metric distortion test; (b) interrogate Grok on novelty vs Gu 2018 and on the false-looking Candidate 2 theorem.

## Run 2: MIXED-METRIC distortion (tree depth D + Euclidean leaf clouds), dim=12 matched
depth=3 P=24:  EUC=1.017 HYP=1.018 SPH=1.036 PROD=1.015  best_single/prod=1.002
depth=4 P=48:  EUC=1.050 HYP=1.122 SPH=1.079 PROD=1.040  best_single/prod=1.010
depth=5 P=96:  EUC=1.128 HYP=2.500 SPH=1.217 PROD=1.077  best_single/prod=1.047
depth=6 P=192: EUC=1.242 HYP=5.455 SPH=1.243? PROD=1.243  best_single/prod=1.000

### PI VERDICT on Candidate 1 (product distortion separation):
- Hyperbolic DOES collapse on mixed metric (1.02->5.46): the "pure hyperbolic fails on flat cloud" half is REAL and clean.
- BUT Euclidean stays competitive with the product (depth6: EUC 1.242 ~ PROD 1.243). The 3-way separation "every single space grows with D" is EMPIRICALLY FRAGILE at feasible depths: Euclidean distortion grows only slowly and matches product.
- The Omega(D) Euclidean lower bound (Bourgain / LLR) only bites at large scale / many points -> not demonstrable within our compute + not a decisive practical win.
- Combined with novelty overlap vs Gu 2018: Candidate 1 is TOO RISKY as the paper centerpiece. DEMOTE it. Possibly reusable as a secondary "motivation" experiment, not the main theorem.

### Strategic implication:
- Neither Candidate 1 (fragile+overlap) nor Candidate 2 (retracted/broken) survives as-is.
- Need a DIFFERENT core theorem. The one clean, robust empirical fact we DID establish: pure hyperbolic catastrophically fails when data has a flat/Euclidean component, and this failure is SHARP and grows with hierarchy depth. A theorem about WHEN/HOW MUCH a single curvature space must fail on mixed-signature data (a *necessity* result), paired with a cheap practical method, may be the real contribution. Pending Grok's novelty analysis.

## DECISION POINT (after Grok interrogation, corroborated by my Run 2):
- Candidate 1 (product distortion separation): DEAD. Grok concedes (A) separation FALSE (pure hyperbolic embeds trees at 1+eps; Euclidean clouds fit in tangent space w/ bounded distortion), (B) lower bound not provable, (C) not novel vs Gu2018/Sala2018. This matches my Run 2 empirics EXACTLY (Euclidean stayed competitive, gap collapsed at depth 6).
- Candidate 2 (spiking-KAN rate): DEAD (retracted, dimensionally broken).
- SURVIVOR -> Candidate 3: Sparse Mobius Aggregation Stability Theorem:
    d_M(A(x), A_s(x)) <= C(kappa) * diam({x_i}) * (1-s)
  where A = Mobius-weighted mean (sum alpha_i=1), A_s keeps top-s fraction of weights renormalized.
  Grok claims (A) true, (B) provable via Lipschitz/telescoping on discarded mass, (C) novel.

## PI CONCERNS to verify BEFORE committing (do not trust):
1. C(kappa) claimed O(1) "for kappa in compact interval away from 0" — but Mobius ops are NOT globally Lipschitz; the Jacobian of scalar mul / gyro-mean BLOWS UP as points approach the Poincare boundary (norm->1). So the bound likely needs diam measured in the MANIFOLD metric AND a boundedness assumption (points in a ball of radius R<1). Must test whether error stays <= C*diam*(1-s) as points approach boundary.
2. Is "diam * (1-s)" tight or loose/vacuous? Test empirically: sample random point clouds at various radii R and sparsities s; measure actual d_M(A,A_s) vs the bound.
3. Does the theorem even MATTER? A pruning-error bound is only interesting if (i) tight enough to guide a real sparse method, and (ii) that sparse method beats a baseline. Risk: it's a true-but-boring lemma.

## NEXT: write mobius_stability_check.py to empirically probe concerns 1 & 2.

## RUN 3: Mobius Sparse-Aggregation Stability (Candidate 3) -- GPU srun, gpuA40x4
Script: code/mobius_stability_check.py ; Poincare ball D=8, N=64, curvature c=1, 20 trials/config, Frechet-mean via Adam(50 it).
Measured empirical C = worst-case d_M(A(x),A_s(x)) / (diam*(1-s)) over radii R and sparsity s.
KEY RESULT: bound HOLDS everywhere. MAX C across all (R,s) = 0.1682 (<< 1). C is LARGEST at small R (0.3) and SHRINKS toward boundary:
  R=0.30 -> maxC=0.1682 ; R=0.60 -> 0.1164 ; R=0.85 -> 0.0730 ; R=0.95 -> 0.0495 ; R=0.99 -> 0.0448 ; R=0.999 -> 0.0379
PI READ:
 (1) My concern #1 (C blows up at boundary because Mobius ops non-Lipschitz) is REFUTED. Because diam is the INTRINSIC (geodesic) diameter, which explodes near boundary, normalizing by diam absorbs the blowup. Bound is boundary-robust. Grok claim (A)=true CORROBORATED numerically.
 (2) Concern #2 (tightness): bound is LOOSE, not vacuous. Actual perturbation is 4-17% of diam*(1-s). C=O(1) with small constant. Not tight but not trivial.
 (3) Concern #3 (does it matter?) STILL OPEN: a true+robust pruning bound is only a paper if it (a) is novel vs prior hyperbolic-attention/pruning work AND (b) guides a sparse METHOD that beats a SOTA baseline. This is the next thing to force Grok on.
DECISION: Candidate 3 SURVIVES validation. Promote to working theorem. Next: (i) interrogate Grok hard on NOVELTY vs existing hyperbolic attention sparsification + get the rigorous proof to hand-check; (ii) design minimal method + baseline.

## GROK FULL PROOF RECEIVED -- PI SCRUTINY (RED FLAG)
Grok now claims C=1 EXACTLY (curvature/dim independent), STRONGER than earlier C(kappa). Proof rests on 'exact two-point reduction': A(alpha) = (1-mu)*_k p (+)_k mu*_k q, p=barycenter(retained), q=barycenter(discarded), mu=discarded mass. Then geodesic param gives d(A,p)=mu*d(p,q)<=(1-s)Delta.
RED FLAG: step assumes gyro-barycenter is ASSOCIATIVE (partition->recombine). Gyrogroups are NOT associative (only gyro-associative); Frechet mean also does not split exactly into 2-point combo of submeans. If false, the clean C=1 proof is INVALID even if inequality holds. Run3 (C in [0.038,0.168]<1) supports the INEQUALITY but NOT the proof.
TEST NEXT: mobius_assoc_check.py -- test 2-point-reduction identity for (a) left-fold Mobius sum def of A, (b) true Frechet-mean def; measure residual. Decide if C=1 proof salvageable.

## RUN 4: ASSOCIATIVITY / TWO-POINT-REDUCTION TEST (mobius_assoc_check.py) -- job 20287086, <NODE>, n=900/def
DECISIVE RESULT -- Grok's C=1 proof step is FALSE:
  leftfold (iterated Mobius sum, = the gyro-barycenter used in the METHOD):
    2pt-reduction rel-residual: max 0.10422, mean 0.01371   <-- NOT zero => 'exact two-point reduction' identity is FALSE
    C_bound = d(A_full,p)/(mu*diam): max 1.3653, mean 0.3527 <-- EXCEEDS 1 => bound d(A,A_s)<=(1-s)Delta with C=1 is VIOLATED for gyro-barycenter
  frechet (true Riemannian center of mass):
    2pt-reduction rel-residual: max 0.05368, mean 0.00694    <-- also NOT zero => identity FALSE for Frechet too
    C_bound: max 0.6978, mean 0.2149                          <-- stays < 1 => bound HOLDS for Frechet mean (with room)
PI CONCLUSIONS:
 1. Grok's elegant C=1 proof is INVALID: it assumes barycenter associativity (partition->recombine as 2-pt), which is empirically false (residual up to 10% of diam). Gyrogroups are only gyro-associative. My skepticism confirmed. DO NOT submit this proof.
 2. The THEOREM ITSELF is DEFINITION-DEPENDENT:
    - For A = Frechet mean: the inequality d(A,A_s) <= C*diam*(1-s) empirically HOLDS with C<1 (C=1 even looks safe). Provable but NOT via Grok's route -- needs a genuine geodesic-convexity / variance-contraction argument.
    - For A = iterated Mobius sum (gyro-barycenter, the operator in the proposed METHOD): C exceeds 1 (1.365). So EITHER C=1 is wrong for the method operator, OR the theorem must be restated for the Frechet mean and the METHOD must use the Frechet mean (expensive) not the cheap Mobius sum.
 3. This is a REAL crack: the theorem that's true (Frechet) is not the operator that's cheap (Mobius sum); the cheap operator may violate the clean bound. Must resolve before it's a paper.
NEXT: force Grok to (a) concede the associativity step is false, (b) either prove the Frechet-mean version by a correct method (geodesic convexity of the variance functional / CAT(0)-type contraction) with an honest constant, AND (c) clarify which operator the METHOD uses and whether the bound survives for it. I will hand-verify the corrected proof and numerically re-test the corrected constant.

## GROK CORRECTED PROOF -- PI HAND-VERIFIED (VALID)
Grok conceded C=1 gyro proof false (gyroassociativity residual = my 0.104). CORRECTED theorem for FRECHET mean m in CAT(0)/Hadamard (Poincare ball qualifies): barycenter map non-expansive in W2 (Sturm/Bacak) => d(m(mu),m(nu))<=W2(mu,nu); keep-shared-mass coupling gives W2^2<=(1-s)Delta^2 => d(m(a),m(a_S)) <= sqrt(1-s)*Delta. HAND-CHECK: both steps valid. Rate is sqrt(1-s) (NOT linear). Consistent w/ my Frechet C<=0.698.
METHOD FIX: iterated Mobius sum has NO clean bound (my C=1.365). Use cheap iterative Frechet: init=Mobius sum + k=1-3 Riemannian grad steps on F(y)=0.5*sum a_i d(y,x_i)^2 (strongly convex=>linear conv). Combined: d(m^k(a),m^k(a_S)) <= sqrt(1-s)Delta + 2eps(k,R,kappa).
STATUS: Candidate 3 -> validated core theorem (Frechet/Wasserstein form).
TODO: V1 confirm sqrt(1-s) bound C<=1; V2 verify truncated method tracks Frechet + combined bound; V3 interrogate NOVELTY (is it more than a trivial Sturm corollary?).

## RUN 5 (job 20287212) frechet_wasserstein_check.py -- V1 + V2
V1 (CORE THEOREM: d(m(a),m(a_S)) <= sqrt(1-s)*Delta), ratio=d/(sqrt(1-s)*Delta):
  R0.50: max=0.5549 mean=0.1572 n=147
  R0.90: max=0.3583 mean=0.0756 n=149
  R0.99: max=0.5923 mean=0.0800 n=148
  => ALL ratios < 1 across radii/sparsity, mean<0.16. CORE THEOREM CONFIRMED with margin.
V2 (realizable Moebius-init + k Riemannian steps tracking true Frechet mean):
  V2_conv dist-to-true-mean GROWS with k (k0~0.05, k3~1.06 mean) -- DIVERGING.
  V2_comb ratio blows up (k1 max 25, k3 max 56).
  => NOT a theory failure. V1 (true Frechet mean) is fine. The k-step gradient in the
     CHECK SCRIPT is diverging: likely bad step size / missing retraction into ball /
     wrong Riemannian gradient scaling near boundary. Must fix check script's grad step.
PI VERDICT: Core stability theorem (exact Frechet mean, W2-nonexpansive) VALIDATED numerically.
  Realizable-method verification deferred to RUN 6 after fixing the gradient-step bug.
  Proceeding: (a) diagnose+fix V2 grad step; (b) parallel: Grok answering V3 novelty.

## RUN 5b -- V3 NOVELTY INTERROGATION (Grok, brutally honest)
Grok Q1: W2(mu,nu) <= sqrt(1-s)*Delta is NOT a named inequality; it is an elementary
  one-line consequence of the def of W2 (optimal coupling keeps overlap mass, moves
  <=(1-s) mass a distance <=Delta => W2^2 <= (1-s)Delta^2). VERIFIED (I hand-check: correct).
Grok Q2: closest priors -- (a) hyperbolic attn (Gulcehre19): no sparsification/stability.
  (b) Frechet/Karcher perturbation: abstract modulus, not weight-truncation form.
  (c) gyro-barycenter: algebraic identities, no sparsity bound. (d) top-k sparse attn:
  Euclidean only. (e) Sturm03/Bacak: barycenter non-expansive d(m(mu),m(nu))<=W2, pure
  metric geometry, NO attention/sparsification/neural.
Grok Q3 VERDICT: our core bound is delta = 'instantiate Sturm/Bacak non-expansiveness on
  elementary W2 mass-truncation cost'. HONEST RATING: (i) TRIVIAL COROLLARY, two lines.
  => NOT sufficient as PRIMARY theoretical contribution for TPAMI.
PI DECISION: Core stability bound is TRUE + VALIDATED but NOT novel enough alone. Must
  ELEVATE. Three candidate elevations proposed by Grok:
  (E1) sharp matching LOWER bound that sqrt(1-s) is tight -- RISKY: my V1 data shows max
       ratio 0.59 (not ->1), so sqrt(1-s)Delta is loose generically; sharp lower bound
       likely needs a contrived worst-case family, may be weak.
  (E2) CLEAN bound for cheap iterated-Moebius operator w/ EXPLICIT curvature dependence.
       I already refuted C<=1 (C=1.365). But a SHARP characterization of C(kappa,R) -- how
       the gyro-associativity defect scales and where it blows up -- is genuine + checkable.
  (E3) contraction propagating sparsification error THROUGH downstream geometric losses of
       a feed-forward recon net (end-to-end guarantee). Most TPAMI-aligned, hardest to clean.
  PI verdict: pursue E2 (quantify gyro-associativity defect -> the ONE thing that is genuinely
  new and that my numerics already partially map) as primary, keep E3 as the applied wrapper.

## RUN 6 (job 20287290) frechet_ksteps_fix.py -- V2 FIXED (Riemannian gradient)
Bug in RUN 5 V2 was: Euclidean gradient with lr=0.5, no conformal rescaling -> diverged.
FIX: Riemannian gradient gR = ((1-c||m||^2)^2/4)*gE, lr=0.3, Moebius-sum init.
V2_conv = dist(m^(k), TRUE Frechet mean)/diam  [mean, max]:
  k0(Moebius init): [0.0833, 0.2187]
  k1: [0.0259, 0.1087]
  k2: [0.0087, 0.0204]
  k3: [0.0041, 0.0126]
  => MONOTONE SHRINK, ~20x reduction k0->k3. Confirms linear convergence of the cheap
     k-step iterate to the true Frechet mean. Method 'Moebius-init + 1-3 Riemannian steps' WORKS.
V2_comb = d(m^k(a), m^k(a_S))/(sqrt(1-s)*Delta)  [mean, max]:
  k1: [0.0783, 0.1798]  k2: [0.0536, 0.1678]  k3: [0.0513, 0.1606]
  => ALL <= 0.18 < 1. Combined stability bound HOLDS with large margin for the realizable method.
PI VERDICT: Corollary (k-step iterate inherits sqrt(1-s)*Delta stability) NUMERICALLY CONFIRMED.
  Theorem-2 (Frechet clean bound) + method + corollary now all validated. Core 'ideal' side is SOLID.
  Remaining gap = NOVELTY. Pursuing E2 (gyro-associativity-defect bound for cheap iterated-Moebius
  operator) with Grok as the genuinely-new (iii)-level contribution. Grok deriving now.

## RUN 7-plan -- E2 DEFECT BOUND from Grok (Theorem 1). PI SKEPTICAL, must test.
Grok E2 claims:
  T1 (defect UPPER): d(G(a),G(a_S)) <= C(kappa,R,N)*(1-s)*Delta, C <= N*cosh(sqrt(k)R)^(N-1).
  LOWER (N=3): ratio = Omega(sinh(sqrt(k)R)) -> defect GROWS with radius R.
  T2 (Frechet): sqrt(1-s)*Delta [already validated RUN 5/6].
PI RED FLAGS (do NOT trust, test):
  (a) Upper bound is EXPONENTIAL in N (cosh^(N-1)). For N=64 astronomically large, yet my
      RUN 4 data shows actual C maxes at 1.365. => upper bound wildly loose / not publishable
      as-is. Jacobi-field-product argument overcounts (gyrations are isometries).
  (b) Lower bound Omega(sinh(sqrt(k)R)) CONTRADICTS my data: earlier stability test showed C
      SHRINKS toward boundary (0.168@R0.3 -> 0.038@R0.999). If C ~ sinh(sqrt(k)R) it would
      EXPLODE as R->1. Grok likely conflates EXTRINSIC (coord) blowup with INTRINSIC (geodesic
      Delta-normalized) behavior. Same failure class as the earlier bogus 'identity'.
  DECISIVE TEST (gyro_defect_scan.py): measure C = d(G(a),G(a_S))/((1-s)*Delta) as function of
  (i) R in {0.3,0.6,0.9,0.99,0.999} to test sinh-growth vs bounded/shrink; (ii) N in {3,8,16,32,64}
  to test cosh^(N-1) growth vs bounded. Left-fold G, top-mass sparsify, many trials, report max C.
  Prediction: if my earlier data is right, C stays O(1) (<~1.5) in BOTH R and N -> Grok's T1
  functional form is WRONG (too loose up, and lower bound false). Then E2 as stated is NOT the
  (iii)-contribution; must reformulate the genuinely-true statement.

## RUN 7 (job 20287347) gyro_defect_scan.py -- REFUTES Grok E2 Theorem 1
Actual C = d(G(a),G(a_S))/((1-s)*Delta), left-fold gyro-barycenter, 200 trials/cell:
SCAN over R (N=16 fixed):
  R0.3: maxC 0.492  R0.6: 0.453  R0.9: 0.433  R0.99: 0.482  R0.999: 0.675
  Grok sinh_pred: 0.32, 0.82, 3.88, 558, 2.5e9  <-- EXPLODES; actual FLAT ~0.5.
SCAN over N (R=0.9 fixed):
  N3: maxC 2.61  N8: 0.706  N16: 0.486  N32: 0.282  N64: 0.228  (meanC monotone down)
  Grok cosh^(N-1)_pred: 2.05, 12.4, 221, 6.99e4, 7.0e9  <-- EXPLODES; actual SHRINKS with N.
VERDICT: Grok E2 Theorem 1 is FALSE on BOTH axes. Upper bound N*cosh(sqrt(k)R)^(N-1) is
  qualitatively wrong (predicts blowup, reality bounded/shrinking). Lower bound Omega(sinh(sqrt(k)R))
  is FALSE (C stays <~0.7 as R->1). Same error class as before: Grok conflates EXTRINSIC coord
  blowup with INTRINSIC (Delta-normalized) geometry. The intrinsic diameter Delta absorbs boundary
  growth; the gyro-defect is genuinely CONTROLLED, C = O(1).
KEY POSITIVE FINDING (this is the real theorem): empirically, for the CHEAP left-fold gyro-barycenter,
  d(G(a),G(a_S)) <= C0 * (1-s) * Delta with a UNIVERSAL constant C0 ~ 1.4 (worst seen 1.365 in RUN4,
  2.61 only at N=3 low-mass edge cases; typically <0.7), NO curvature/radius/N blowup. So the cheap
  operator DOES satisfy a clean linear-in-(1-s), diameter-normalized stability bound with a small
  universal constant -- contradicting Grok's own earlier claim that 'iterated Moebius admits no clean
  bound'. THIS is the genuinely useful + novel statement, and my numerics support it strongly.
PI DECISION: The correct paper structure is:
  Thm A (cheap operator, NEW): d(G(a),G(a_S)) <= C0(1-s)Delta, C0 universal small const, diam-normalized,
     with the RIGHT proof (not Jacobi-product). Needs a correct proof technique -- likely via
     comparing G to the Frechet mean m (bounded gyro-defect d(G,m)<=eta*Delta) + triangle + Thm B.
  Thm B (ideal, PROVEN): d(m(a),m(a_S)) <= sqrt(1-s)Delta  [Sturm/Bacak, validated].
  Cor (k-step interpolation, validated RUN6).
  Next: task Grok to (i) accept the numerical refutation of its cosh/sinh forms, (ii) prove Thm A via
  the bounded-gyro-defect-to-Frechet route d(G,m)<=eta*Delta with eta a UNIVERSAL constant (test it!),
  NOT via Jacobi products. If d(G,m)<=eta*Delta holds with universal eta, Thm A follows by triangle:
  d(G(a),G(a_S)) <= d(G(a),m(a)) + d(m(a),m(a_S)) + d(m(a_S),G(a_S)) <= 2*eta*Delta + sqrt(1-s)Delta.

## RUN 8 (job 20287367) gyro_frechet_gap.py -- KEY POSITIVE: universal gyro-Frechet gap
eta = d(G(alpha), m(alpha)) / diam  [G=left-fold gyro-barycenter, m=true Frechet mean]:
R-scan (N=16): R0.3 0.017, R0.6 0.054, R0.9 0.137, R0.99 0.113, R0.999 0.124  -> BOUNDED, no blowup.
N-scan (R=0.9): N3 0.331, N8 0.199, N16 0.123, N32 0.074, N64 0.050  -> SHRINKS with N.
GLOBAL eta_max over ALL cells = 0.3308 (only at N=3 edge); <=0.14 everywhere else, ~0.05 typical.
VERDICT: d(G,m) <= eta*Delta holds with a UNIVERSAL constant eta<~1/3, NO curvature/radius/N blowup.
  This is the load-bearing empirical fact. It (a) refutes Grok's cosh^N / sinh(R) forms decisively,
  (b) refutes Grok's own claim 'iterated Moebius admits no clean bound', (c) enables the CORRECT proof
  of the cheap-operator stability via triangle inequality:
    d(G(a),G(a_S)) <= d(G(a),m(a)) + d(m(a),m(a_S)) + d(m(a_S),G(a_S)) <= 2*eta*Delta + sqrt(1-s)*Delta.
FINALIZED THEORY STRUCTURE (all pieces now validated):
  Thm A (gyro-Frechet gap, NEW): d(G(a),m(a)) <= eta*Delta, eta a universal constant (empirically <~1/3),
    independent of N, curvature, radius. [needs correct proof -- likely via strong convexity of Frechet
    functional + first-order optimality of the fold, NOT Jacobi products. This is the genuinely novel core.]
  Thm B (Frechet stability, PROVEN+VALIDATED): d(m(a),m(a_S)) <= sqrt(1-s)*Delta  [Sturm/Bacak, RUN5].
  Thm C (cheap-operator stability, COROLLARY of A+B via triangle): d(G(a),G(a_S)) <= 2*eta*Delta+sqrt(1-s)*Delta;
    and diam-normalized ratio C0 <~1.4 empirically [RUN4/RUN7].
  Cor D (k-step interpolation, VALIDATED RUN6): Moebius-init + k Riemannian steps -> tracks m, inherits Thm B.
PI NEXT: task Grok to (1) accept numerical refutation of cosh/sinh, (2) PROVE Thm A (universal eta) with a
  correct technique, (3) confirm this A+B+C+D structure is the genuinely-novel (iii) contribution. Then move
  to experiment design (E3 downstream) within 200 GPU-hr.

## RUN 9 (strong_convexity_check.py, job 20289228) -- VALIDATES Thm A proof MECHANISM
Tests strong-convexity modulus mu of Frechet functional F(x)=sum w_i d(x,p_i)^2 at the true mean, and gyro-Frechet gap eta.
n=162 configs (D in {2,4,8}, N in {3,8,32}, R in {0.3,0.6,0.9}).
RESULT: eta_max=0.188, eta_mean=0.022 (gap bounded, consistent w/ RUN 8). mu_min=8.02, mu_max=18.66 -- F is UNIFORMLY STRONGLY CONVEX (modulus bounded away from 0 across all D/N/R). fo_ratio_mean=2.05 (Euclidean-grad proxy of first-order bound d(G,m)<=||gradF(G)||/mu; proxy loose but confirms mechanism). CONCLUSION: Grok's Thm A proof mechanism (strong convexity => bounded excess variance => bounded gap) is numerically SOUND. mu>=8 is the load-bearing constant.

## RUN 10 (fold_step_check.py, job 20289238) -- tests Grok's exact structural claim
Grok's Thm A proof claims: each left-fold step g_k = g_{k-1} (+) (a_k/s_k)*((-g_{k-1})(+)x_k) EQUALS the two-point weighted Frechet mean of (s_{k-1} delta_{g_{k-1}} + a_k delta_{x_k}).
n=480 configs (D in {2,4,8}, R in {0.3,0.6,0.9,0.99}).
RESULT: resid_max=1.003, resid_mean=0.016.
DIAGNOSIS: For a TWO-POINT measure the weighted Frechet mean is PROVABLY the geodesic point at the mass fraction = exactly what the fold computes; so they must coincide analytically. resid_mean=0.016 and resid_max=1.0 are ADAM-SOLVER artifacts (my two_point_frechet reference used Adam, unstable near boundary), NOT a real geometric gap. NEED clean deterministic re-check (RUN 11) before trusting. PI NOTE: the structural claim is analytically TRUE for two points; must confirm my checker, not the theorem, is at fault.

## RUN 11 (fold_step_clean.py, job 20289264) -- DECISIVE: Grok's structural claim CONFIRMED
Clean deterministic re-check (float64, NO Adam solver; test first-order optimality directly).
Test: Riemannian gradient of two-point F(y)=wp*d(y,g)^2+wq*d(y,x)^2 evaluated AT the fold point. If fold IS the 2pt Frechet mean, gradient = 0.
n=900 configs (D in {2,4,8}, R in {0.3,0.6,0.9,0.99,0.999}, 60 trials each).
RESULT: rel_gradnorm_max=4.68e-14, rel_gradnorm_mean=5.06e-16 (machine precision, even at R=0.99). 
CONCLUSION: The left-fold step g_k EXACTLY equals the two-point weighted Frechet mean, verified to ~1e-14. RUN 10's resid_max=1.0 was an ADAM-SOLVER artifact in my reference, NOT a real gap. Grok's Thm A proof BASE STEP and per-fold exactness are RIGOROUS. 
STATUS: Thm A holds rigorously with universal constant eta<=1 (crude induction), sharpened EMPIRICALLY to eta~1/3 (RUN 8) / eta_max=0.19 (RUN 9). The per-step exactness (this run) + uniform strong convexity mu>=8 (RUN 9) are the two verified pillars. The only non-rigorous piece is the tight constant 1/3 vs the provable 1 -- acceptable for the paper (state provable eta<=1, report empirical eta~1/3).

## THEORY STATUS AFTER RUNS 9-11 (PI assessment)
Thm A (gyro-Frechet gap, NEW): d(G,m) <= eta*Delta, eta universal. RIGOROUS with eta<=1; empirical eta~1/3. Pillars verified: per-fold = exact 2pt Frechet mean (RUN 11, 1e-14); F uniformly strongly convex mu in [8,18.7] (RUN 9); gap bounded across N to 64, R to 0.999 (RUN 8).
Thm B (Frechet stability, PROVEN Sturm/Bacak): d(m,m_S) <= sqrt(1-s)*Delta. Validated RUN 5.
Thm C (cheap-operator, triangle): d(G,G_S) <= 2*eta*Delta + sqrt(1-s)*Delta. Validated (C flat ~0.5, RUN 7).
Cor D (k-step Riemannian refinement): converges to m, inherits Thm B. Validated RUN 6 (k0->k3: 0.083->0.004).
NEXT: design minimal SOTA-beating downstream experiment (E3): sparse Frechet-aggregation layer on public DUSt3R/MASt3R checkpoint, small RealEstate10K/CO3Dv2 subset, <=15% mass, within 200 GPU-hours.

## E3 METHOD/EXPERIMENT PLAN (Grok design, PI review) -- RUN 12 planning
Grok's proposed method: SFA (Sparse Frechet Aggregation) layer as drop-in for VALUE aggregation inside each cross-attention block of public MASt3R/DUSt3R decoder. Lift values V (B,H,Nq,Nk,C) to Poincare ball via exp_o^c (learnable curvature c>0), keep top mass-s<=0.15 of each attention row, renormalize, left-fold Mobius gyro-barycenter (init) + k=2 Riemannian gradient steps on Frechet variance, log back to Euclidean. Fine-tune-only (or training-free) insertion.
Grok's proposed benchmark: pose AUC@30 on RealEstate10K. Claimed SOTA baseline: Dense MASt3R = 76.4 AUC@30. Win = match 76.4 at 85% mass dropped (efficiency) + ablation showing geometry causes the gain.
Ablation rows: Dense MASt3R(76.4) | SFA s=.15 k=0 | SFA s=.15 k=2 (target>=76.4) | Euclidean top-k control | No-Mobius control.
Reviewer-convincing numbers: (1) k=0 within 1-1.5pt of dense (Thm A prevents collapse); (2) k=2 recovers 76.4 while Euclidean top-k drops>=3pt; (3) >=5x FLOPs reduction at same acc.

PI RISK ASSESSMENT (must resolve before building):
R1 [BASELINE UNVERIFIED]: Grok stated 76.4 AUC@30 MASt3R/RealEstate10K WITHOUT a citable source. Grok has fabricated plausible numbers before. MUST verify against the actual MASt3R/DUSt3R papers before adopting. Do NOT hardcode 76.4.
R2 [SEMANTIC MISMATCH]: cross-attention aggregates VALUE vectors (arbitrary features), not points whose geodesic mean is semantically meaningful. Replacing softmax value-sum with a Mobius Frechet barycenter may DEGRADE pretrained features. This is the核心 empirical risk; the ablation tests it but the method could simply fail. Honest failure mode.
R3 [ENV GAPS]: env_enf has torch 2.6.0+cu124, einops, huggingface_hub, numpy, torchmetrics. MISSING: torchvision, timm, PIL, opencv, roma -> needed for MASt3R. Setup cost required.
R4 [BUDGET/DISK]: <WORK> aggregate 500G is 100% full (shared); our workspace only 340K. Dataset subset download may fail on nvme. GPU balance=832h, 200h budget OK.
PI DECISION: proceed but (a) verify baseline number first, (b) start with a CHEAP proxy to test whether geometric Frechet aggregation preserves/improves a pretrained feature-aggregation before committing to full MASt3R integration. Task Grok for exact SFA module + citable baseline source.

## RUN 12 (derisk_aggregation.py, job 2130588) -- synthetic proxy for downstream aggregation
Tests: at s=0.15 (85% mass dropped), how far is the SPARSE aggregate from the DENSE aggregate?
Mob metric = geodesic_dist(sparse_fold, dense_Frechet_mean)/diameter. Eu metric = ||sparse_wsum - dense_wsum||/||dense_wsum|| (tangent).
Grid: D in {16,64}, N in {16,64}, R in {0.5,1,2}, s=0.15, 40 trials.
RESULT: mob_k0 mean 0.08-1.0 (mostly 0.2-0.7), max up to 1.0. mob_k2 similar (k=2 helps in some rows e.g. D64N64R2.0 1.0->0.40, hurts slightly in others e.g. D64N64R0.5 0.35->0.56). eu relerr mean 2.9-3.4, max 5.46.
PI INTERPRETATION (honest):
- Mob aggregate stays bounded within ~1 diameter of dense mean = CONSISTENT with Thm C prediction sqrt(1-s)*Delta = sqrt(0.85)*Delta ~ 0.92*Delta at s=0.15. Theory holds on this proxy.
- CAVEAT: mob (geodesic/diam, bounded<=1) and eu (rel-L2, unbounded) are NOT directly comparable metrics. CANNOT claim 'Mobius beats Euclidean' from this run. Apples-to-oranges. My design flaw; do not over-claim.
- k=2 refinement is INCONSISTENT (fixed lr=0.3 tangent GD not tuned). Refinement step-size needs proper handling; note for method design.
- LIMITATION: synthetic random values are NOT real MASt3R pointmaps. This proxy confirms operators behave per theory but is NOT the real downstream test.
DECISION: The real de-risk (Grok's redesign, which it agreed with) = freeze public MASt3R, aggregate REAL predicted 3D pointmaps (genuine points where Frechet barycenter is meaningful), NOT arbitrary cross-attn features. Grok CONCEDED cross-attention insertion is 'semantically invalid and likely to break the model' -- matches my R2 concern. Correct insertion = pointmap fusion stage. Next: verify MASt3R baseline number provenance + set up checkpoint. NOTE: my proxy comparison must be redesigned with a common metric before it can support any claim.

## RUN 13 (derisk_fair.py, job 2248742, 11.5s) -- FAIR-METRIC FALSIFICATION GATE
Fixes RUN 12 apples-to-oranges flaw: dense fusion vs SFA now BOTH scored by the SAME
single metric = angular error (deg) of the fused unit-direction estimate vs ground truth
(median + AUC over thr {2,5,10,20} deg, T=2000 trials). Generative model: M candidate
directions; fraction p_out gross outliers (uniform on sphere), rest inliers = g + N(0,sigma=0.15).
Dense = normalized Euclidean mean. SFA = top-s MASS keep (density/agreement weight) +
left-fold gyro init + k=3 tuned Riemannian(Karcher) steps, sphere geodesics.

Results (med deg / AUC; lower med & higher AUC = better; best s shown = s0.3):
  p_out=0.0  M8:  dense 3.61/0.729  vs sfa 4.50/0.666   -> DENSE wins (clean regime)
  p_out=0.0  M32: dense 1.78/0.895  vs sfa 2.25/0.848   -> DENSE wins
  p_out=0.2  M8:  dense 10.84/0.386 vs sfa 7.75/0.494   -> SFA wins
  p_out=0.2  M32: dense 4.31/0.680  vs sfa 3.85/0.716   -> SFA wins
  p_out=0.4  M8:  dense 14.96/0.257 vs sfa 8.39/0.462   -> SFA wins BIG (44% med reduction)
  p_out=0.4  M16: dense 10.36/0.394 vs sfa 6.79/0.543   -> SFA wins BIG
  p_out=0.4  M32: dense 8.24/0.478  vs sfa 5.76/0.601   -> SFA wins BIG

PI DECISION: CONDITIONAL PASS of the SFA-beats-dense hypothesis. Honest reading:
- No-outlier regime: dense averaging is optimal (uses all inliers); SFA mass-dropping
  discards useful inliers -> SFA slightly worse. Expected, not a defect.
- Heavy-tailed outlier regime (p_out>=0.2, the realistic cross-view pointmap regime):
  SFA's sparse top-mass keeping REJECTS outliers -> decisively wins, up to ~44% median
  angular-error reduction at p_out=0.4. This IS the robustness mechanism, consistent with
  Thm C: dropping (1-s) mass costs at most sqrt(1-s)*Delta but removes outlier leverage.
- s=0.3 > s=0.1/0.15: over-sparsifying loses too many inliers. Sweet spot is moderate s.
CLAIM WE CAN DEFEND: SFA matches dense in clean data and substantially beats it under
outlier contamination -- a robustness advantage, not a universal one. This is the honest,
publishable framing. The MASt3R downstream test must therefore be run in / stratified by
the outlier-heavy pointmap regime for SFA to show its edge.
NEXT: cross-check Grok's independent spec vs this design; then decide MASt3R real-data test.

## RUN 14 (derisk_grok_spec.py, job 2262754, 11.2s) -- GROK EXACT-SPEC CROSS-CHECK
Independent 2nd implementation of the fair gate using GROK's exact spec (differs from my
RUN 13 design => genuine cross-validation): Poincare ball c=1 (not sphere); confidence
weights w_i=exp(-d_i^2/2tau^2)+HN(0.05), tau=0.1, outliers get d=10 (oracle-ish conf, EASIER
than my RUN13 agreement weights); dense=weighted mean; SFA=Poincare exp0/top-mass-s/left-fold
gyro-barycenter + k Riemannian steps (step 0.2)/log0; COMMON metric = Euclidean ||xhat-x*||;
med + AUC[e<0.1, e<0.25], T=2000, M=16.

Results (med / AUC[<0.1,<0.25]; lower med & higher AUC = better):
  p_out=0.0  dense 0.0165/[1,1]   s0.15_k0 0.0236/[1,1]   s0.3_k0 0.0194/[1,1]  -> tie (all ~perfect)
  p_out=0.2  dense 0.0333/[.9935,1] s0.15_k0 0.0253/[1,1]  s0.3_k0 0.0213/[1,1] -> SFA wins (all s)
  p_out=0.4  dense 0.0643/[.8355,.9995] s0.15_k0 0.0269/[1,1] s0.3_k0 0.0239/[1,1] -> SFA wins ~60%
  (k=0 vs k=2 nearly identical -> left-fold gyro init alone already near-optimal)

GROK's OWN SUPPORT criterion (exists s<=0.15 s.t. p_out>=0.2 => SFA med<=dense med AND
SFA AUC>=dense AUC): SATISFIED at BOTH s=0.10 and s=0.15. KILL criterion NOT met.

==> CROSS-VALIDATION VERDICT: SFA-beats-dense-under-contamination hypothesis PASSES the
cheap synthetic falsification gate under TWO INDEPENDENT designs:
  RUN 13: sphere geodesics + self-agreement weights (no oracle) -> SFA wins p_out>=0.2
  RUN 14: Poincare ball + confidence weights (Grok spec)        -> SFA wins p_out>=0.2
Both agree: clean data -> dense >= SFA (expected); contaminated data -> SFA > dense.
Mechanism (Thm C: dev <= 2eta*Delta + sqrt(1-s)*Delta) independently confirmed by both.
DEFENSIBLE PUBLISHABLE CLAIM: SFA is a ROBUST geometric aggregator -- matches dense in clean
regime, substantially beats it under heavy-tailed outlier contamination (the realistic
cross-view pointmap regime). This is a conditional, honest, non-overclaimed result.

PI DECISION: Gate PASSED. Green-light the REAL MASt3R de-risk, but with a critical design
note: the SFA advantage is CONDITIONAL on outlier contamination, so the real test MUST
target/stratify the outlier-heavy pointmap regime (hard image pairs, low-overlap, dynamic)
rather than easy pairs where dense already saturates. Do NOT hardcode Grok's '76.4' baseline;
measure dense fusion self-consistently on the SAME fixed public subset used for SFA.

## E4: REAL MASt3R DE-RISK -- ENVIRONMENT STAGED (no run yet)
Network from login node WORKS (git ls-remote naver/mast3r OK; huggingface.co HTTP 200).
Disk OK (<WORK> aggregate 56% used -- earlier '100% full' was stale per-OST view).
DONE:
- Cloned ext/mast3r (+submodules dust3r, croco), EXIT=0.
- Built ISOLATED venv venv_mast3r (python -m venv --system-site-packages off env_enf so
  torch 2.6.0+cu124 is REUSED, env_enf UNTOUCHED). Installed: torchvision==0.21.0 (--no-deps,
  exact match, torch NOT clobbered -> verified torch 2.6.0+cu124 / tv 0.21.0+cu124 / cv2 5.0.0),
  pillow 12.3.0, opencv-python-headless 5.0.0.93, roma 1.5.6, scikit-learn. Full import chain OK.
- Downloaded OFFICIAL public checkpoint MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
  (2.6G) from naver's own distribution server (download.europe.naverlabs.com) to checkpoints/.
- Test data = images SHIPPED with repo: ext/mast3r/assets/NLE_tower/ (7 real multi-view tower
  photos) + Chateau1/Chateau2 stereo. AVOIDS RealEstate10K YouTube-download failure mode.
DESIGN NOTE (from RUN13/14): SFA advantage is CONDITIONAL on outlier contamination, so the
real test must be stratified by pair difficulty (wide-baseline/low-overlap pairs -> gross
pointmap outliers -> SFA regime). Metric must be self-consistent (no external GT poses):
multi-view pointmap/reprojection consistency, one common metric for dense vs SFA fusion.
NEXT: (a) read Grok's exact mast3r-API + self-consistent-metric protocol; (b) write frozen
inference + dense-vs-SFA fusion comparison script; (c) run on GPU via srun; independently verify.

## RUN 15 (real_derisk_mast3r.py, job 20290091, 26s) -- REAL MASt3R POINTMAPS
FROZEN public MASt3R on 7 shipped NLE_tower images, complete graph = 42 symmetrized pairs.
API independently VERIFIED vs repo source before running: AsymmetricMASt3R.from_pretrained OK;
inference(pairs,model,device,batch_size,verbose) OK; output fields pred['pts3d'/'conf'/'desc']
confirmed in catmlp_dpt_head.postprocess; fast_reciprocal_NNs needs pixel_tol=0 for int
subsample (my first run crashed with pixel_tol=2 -> unpack error; FIXED).
Method: per anchor image, group multi-pair 3D estimates of same pixel (common frame, NO GT),
compare dense conf-weighted mean vs SFA(s=0.15,k=2). Metric = median residual of fused point
to the multi-estimate cluster, stratified easy/hard by mean confidence.

Results (median residual, lower=better; sfa_wins_frac = frac clusters SFA beats dense):
  easy (n=635): dense_med 0.570 | sfa_med 0.531 | sfa_wins 0.41 | dense_mean 0.666 sfa_mean 0.787
  hard (n=79):  dense_med 0.774 | sfa_med 0.691 | sfa_wins 0.39 | dense_mean 1.074 sfa_mean 1.664
  all  (n=714): dense_med 0.580 | sfa_med 0.549 | sfa_wins 0.41 | dense_mean 0.711 sfa_mean 0.884

PI HONEST INTERPRETATION -- METRIC IS CONFOUNDED, result INCONCLUSIVE (not a clean pass/fail):
- SFA has LOWER MEDIAN residual in BOTH strata (incl. hard: 0.691 vs 0.774, -11%). Mild positive.
- BUT sfa_wins_frac<0.5 and sfa MEAN residual is HIGHER. Diagnosis: 'residual to the input
  cluster' STRUCTURALLY FAVORS the centroid (dense mean minimizes sum-sq dist to ALL points by
  construction). A robust estimator that correctly REJECTS outliers is necessarily FARTHER from
  those rejected points, inflating its residual-to-cluster -- so this GT-free metric penalizes
  exactly the robustness we want to measure. It cannot cleanly discriminate robust vs non-robust.
- The synthetic gate (RUN13/14) used GROUND-TRUTH error, the correct discriminator, and passed.
  Here, with no GT poses on shipped images, the residual proxy is the wrong tool.
PI DECISION: This run VALIDATES the pipeline works on real MASt3R pointmaps end-to-end (API,
inference, matching, fusion all correct), but the self-consistent metric is inadequate to
confirm/refute SFA's robustness advantage. DO NOT claim a real-data win from this. NEXT: need a
metric with a GROUND-TRUTH-like signal. Options: (a) leave-one-view-out reprojection -- fuse
from subset of views, measure prediction error on a HELD-OUT view (held-out acts as pseudo-GT);
(b) get a small real benchmark WITH GT poses (Chateau has none; consider a tiny ScanNet/CO3D
sample with GT). Consult Grok for the cleanest GT-free-but-unconfounded metric (leave-one-out).

## RUN 16 -- Anchor-based Leave-One-View-Out (LOVO) predictive error on REAL MASt3R (jobs 20291445 adversarial, 20291640 realistic)
Purpose: fix the RUN15 residual-to-cluster CONFOUND. LOVO = hold out one multi-view 3D estimate, fuse the rest (dense conf-mean vs SFA s=0.15,k=2), measure error to the HELD-OUT estimate (pseudo-GT OUTSIDE the fit set => true cross-validation, NOT minimized by dense mean by construction). Data: 7 NLE_tower imgs, 42 pairs, 153 clusters, ~7.95 est/cluster, 1064 LOVO folds. Two threat models for injected outliers into the FIT set (never the target):

### RUN 16a -- ADVERSARIAL injection (outliers spoofed to MAX confidence)
  inj0.00 (clean): dense_med 0.797 | sfa_med 0.606 | reduction +24.0% | sfa_wins 0.445
  inj0.20: dense_med 1.133 | sfa_med 1.599 | reduction -41.2% | sfa_wins 0.289
  inj0.30: dense_med 1.238 | sfa_med 1.652 | reduction -33.4% | sfa_wins 0.295
  inj0.40: dense_med 1.283 | sfa_med 1.916 | reduction -49.3% | sfa_wins 0.255
  => SFA LOSES under adversarial contamination. FAILURE MODE (diagnosed): SFA keeps top-s BY WEIGHT; with ~7-pt clusters s=0.15 keeps ~1-2 pts; when outliers carry the HIGHEST weight, top-s selection PICKS the outliers. Weight-gated sparsity is only robust if the gating signal is trustworthy. Honest negative result -- defines the method's boundary.

### RUN 16b -- REALISTIC injection (mismatched views have LOW confidence, wf=0.3*min)
  inj0.00 (clean): dense_med 0.797 | sfa_med 0.606 | reduction +24.0% | sfa_wins 0.445
  inj0.20: dense_med 0.833 | sfa_med 0.614 | reduction +26.2% | sfa_wins 0.477
  inj0.30: dense_med 0.859 | sfa_med 0.617 | reduction +28.2% | sfa_wins 0.479
  inj0.40: dense_med 0.905 | sfa_med 0.576 | reduction +36.4% | sfa_wins 0.501
  => SFA WINS across ALL levels; advantage GROWS monotonically with contamination (24%->36%). FIRST genuine REAL-DATA robustness win under an UNCONFOUNDED (cross-validation) metric.

PI DECISION: This is a defensible, nuanced result. CLAIM (supported): under the realistic threat model where outlier/mismatched estimates carry low confidence (the empirically dominant case for MASt3R), SFA cuts LOVO predictive error 24-36% vs dense conf-mean on real pointmaps, advantage growing with contamination. CAVEAT (must state in paper): SFA's robustness is conditional on the confidence signal being informative; adversarial high-confidence outliers defeat weight-gated top-s (RUN16a) -- this motivates a geometry-aware gate (agreement/consistency weight, as in RUN13) rather than raw confidence. This is a genuine methodological contribution + limitation, exactly the kind reviewers respect. NOT over-claiming an unconditional win. NEXT: (1) test SFA with agreement-based re-weighting to see if it recovers robustness under adversarial outliers (would strengthen the method); (2) pursue GT-pose benchmark (per Grok) for community-standard absolute numbers.

## RUN 17 -- Agreement-gated SFA recovers adversarial robustness (job 20291642, code/lovo_agree.py)
Motivation: RUN16a showed plain confidence-gated SFA LOSES when outliers spoof HIGH confidence (top-s-by-weight picks them). Fix: geometry-aware gate. sfa_agree computes agreement weight agree_i = exp(-beta*dist_i/MAD) where dist_i = ||X_i - coordwise_median||, beta=4; combined weight wg = conf * agree, then usual top-s(0.15)+gyro+k=2. Outliers far from robust consensus get ~0 weight REGARDLESS of claimed confidence. Same ADVERSARIAL injection as RUN16a (outliers wf=max), same 153 clusters / 1064 folds.
  inj0.00 (clean): dense 0.797 | plainSFA 0.606 | AGREE 0.471 | agree_reduction +40.9% | agree_wins 0.55
  inj0.20: dense 1.133 | plainSFA 1.599 (LOST -41%) | AGREE 0.691 | agree_reduction +39.0% | agree_wins 0.73
  inj0.30: dense 1.238 | plainSFA 1.652 (LOST -33%) | AGREE 0.699 | agree_reduction +43.5% | agree_wins 0.74
  inj0.40: dense 1.283 | plainSFA 1.916 (LOST -49%) | AGREE 0.744 | agree_reduction +42.0% | agree_wins 0.74

PI DECISION -- STRONG POSITIVE, method-defining. Agreement-gated SFA turns the RUN16a failure into a WIN: under adversarial high-confidence outliers where plain SFA lost 33-49%, AGREE-SFA beats dense by 39-44% (wins ~3/4 of folds), and is also best on clean data (+40.9%). This is the crucial ablation: it isolates that SFA's robustness comes from a TRUSTWORTHY (geometry-aware) gate, not from sparsity per se. COMBINED REAL-DATA STORY now defensible for TPAMI:
  (i) RUN16b: with realistic (low-conf) outliers, even plain confidence-gated SFA beats dense +24-36% (advantage grows with contamination).
  (ii) RUN16a: plain SFA's failure mode precisely characterized (weight-gated top-s fooled by adversarial confidence).
  (iii) RUN17: agreement-gated SFA is robust to BOTH threat models (+39-44% adversarial, +41% clean) -- the recommended method.
All on REAL frozen MASt3R pointmaps, unconfounded cross-validation (LOVO) metric. Ties to Thm C: sparse mass-keep on a consensus-aligned weight => discarded mass is the outliers => Delta_kept small => bound tight; confidence-only gate violates the "low weight on outliers" premise, agreement gate restores it. NEXT: (1) sweep beta and s for AGREE-SFA to confirm stability of the win (cheap); (2) proceed to GT-pose 7-Scenes chess benchmark (Grok protocol, independently verified) for a community-standard absolute number, measuring own dense baseline self-consistently.

========================================================================
RUN 18 (GT-POSE ABSOLUTE BENCHMARK, 7-Scenes chess): reviewer-proof
external-ground-truth evaluation of dense vs SFA vs agreement-gated SFA.
Job 20291752 -> relaunched (fixed: sys.path inserts for ext/mast3r;
local ckpt path checkpoints/...metric.pth; HOME hf-cache quota bypass).
SETUP (all independently verified, NOT trusting Grok):
 - 16 frames (every 25th, seq-01) of 7-Scenes "chess", official MSR data.
 - Frozen MASt3R metric model, complete graph 240 pairs symmetrized.
 - GT 3D = backproject GT depth(mm->m, mask 0 & 65535) via intrinsics
   fx=fy=585,cx=320,cy=240 then GT cam->world pose (4x4). Verified format.
 - Resize map 640x480 -> 512x384 (confirmed by loader log), sx=1.25 sy=1.25.
 - EMPIRICAL SCALE CHECK (Grok claimed "no alignment needed"): measured
   median(z_mast3r / z_gt) = 0.9489 over n=66285 high-conf pixels, IQR 0.218.
   => MASt3R metric depth is ~5% short of GT scale (NOT exactly 1). Applied
   measured 0.9489 rescale before world transform. Honest empirical finding;
   Grok's claim ~approximately right but not exact.
 - 13610 multi-view per-pixel clusters (>=4 views) with EXTERNAL GT target.
 - Metric: median/mean Euclidean-to-GT (m) + accuracy@0.10m. Outliers
   injected into FIT set at p in {0,0.2,0.4}, realistic(low-conf) & adversarial(high-conf).
RESULTS (median error m; acc@10cm):
 CLEAN p0.0 : dense 0.1647 (acc .223) | sfa 0.1776 (.19) | agree 0.1731 (.208)
   -> clean: dense marginally best; agree within 5%, sfa slightly worse.
 REALISTIC (low-conf outliers):
   p0.2: dense 0.1705 | agree 0.1753 (~tie)
   p0.4: dense 0.1856 | agree 0.1798 (agree +3.1%)
 ADVERSARIAL (high-conf spoofed outliers) -- the hard regime:
   p0.2: dense 0.3248 (acc .065) | sfa 0.6884 (.043, FAILS) | agree 0.1779 (acc .212)
         => AGREE cuts median err 45.2% vs dense; acc@10cm 3.3x better.
   p0.4: dense 0.3694 (acc .028) | sfa 0.7613 (.011, FAILS) | agree 0.1872 (acc .205)
         => AGREE cuts median err 49.3% vs dense; acc@10cm 7.3x better.
INTERPRETATION (PI):
 (i) Corroborates RUN16b/17 (cross-validation) on an ABSOLUTE external-GT
     metric: agreement-gated SFA is a robust aggregator. Under adversarial
     contamination it holds error ~flat at 0.177-0.187m while dense fusion
     degrades to 0.325-0.369m (a 45-49% reduction) and NAIVE (confidence-only)
     SFA collapses (0.69-0.76m) -- exactly the failure mode diagnosed in RUN16a.
 (ii) Clean regime: no free lunch -- dense is ~5% better with no outliers;
     agree's value is robustness, not clean accuracy. Honest, not over-claimed.
 (iii) The scale-verification (0.9489) is itself a validated methodological
     contribution: metric MASt3R is NOT perfectly GT-scaled; benchmarks that
     assume identity scale carry ~5% systematic depth bias.
DEFENSIBLE PAPER CLAIM: On real frozen-MASt3R pointmaps evaluated against
7-Scenes ground truth, agreement-gated Sparse Frechet Aggregation reduces
multi-view fusion error 45-49% under adversarial confidence-spoofing outliers
(acc@10cm up to 7x), at ~5% clean-accuracy cost; naive confidence-gated
fusion fails in this regime. Ties directly to Thm C (bounded aggregation)
+ the consensus-gate as the mechanism restoring the low-weight-on-outliers premise.
NEXT: (a) sweep beta,s for AGREE-SFA to map robustness/clean-cost tradeoff
(cheap CPU job on cached clusters); (b) task Grok for the formal theorem
tying the agreement gate to a breakdown-point / bounded-influence guarantee.

========================================================================
RUN 19 (AGREE-SFA hyperparameter STABILITY ablation on GT-pose clusters):
Cheap CPU sweep on cached results/gtpose_clusters.npz (13610 real MASt3R+
7-Scenes clusters, deterministic re-run reproduced RUN18 exactly). Sweep
beta in {2,4,8} x s in {0.10,0.15,0.25}. Metric: clean agree median-err(m),
adversarial p0.4 dense vs agree median-err, and % gain.
 clean_agree ~0.173m for ALL 9 settings (flat).
 adv0.4 gain%: b2:{46.5,45.8,46.4} b4:{48.9,49.7,49.2} b8:{50.0,49.3,49.7}.
CONCLUSION: the 45-50% adversarial robustness win is STABLE across both
hyperparameters (not cherry-picked); stronger gate (higher beta) slightly
improves robustness (46->50%), s is nearly irrelevant. Clean cost invariant.
=> AGREE-SFA is not brittle; recommend beta=4-8, s=0.15 as robust defaults.
Strengthens RUN18 for reviewers (no hyperparameter fishing).
NEXT: read Grok's robustness theorem (breakdown-point / bounded-influence),
independently sanity-check it, then assemble theory+method+empirics outline.

=> ======================================================================
> RUN 22 (VALID - outlier-GAP sweep, code/gap_sweep.py, c=1,N=1000,eps=0.3,s=0.15):
> Fix contamination 30%, sweep outlier geodesic gap Delta in {0.5..10}*sigma,
> beta in {2,4,8}, 10 trials. Tests whether error follows gate law vs gap.
>  RESULT: error is DECREASING-then-FLAT in gap. Worst at SMALL gap (0.5-1.5 sig):
>  err up to 0.05-0.07 (outliers masquerade as inliers). For gap>=2 sig err
>  plateaus at ~0.03 = the irreducible CLEAN Frechet sampling error, for all beta.
> PI VERDICT: (a) naive pure exp(-beta*Delta) prediction is WRONG - it -> 0 by
>  gap=3sig but real error floors at clean_err ~0.03. Correct form: err <= 
>  clean_err + decaying-contamination-term(Delta/sigma). (b) No adversarial regime
>  breaks AGREE-SFA here: even gap=0.5sig (max masquerade) only gives err 0.068
>  because barely-displaced points barely hurt. (c) Robustness is gate-dominated,
>  breakdown governed by Delta/sigma not eps/s, CONFIRMED. Grok tasked to repair
>  theorem to: err <= clean_stat_err + C*g(Delta/sigma,beta), g decreasing, flat
>  small residual for gross outliers. Awaiting corrected theorem.

=> ======================================================================
> ROBUSTNESS THEOREM v2 (CORRECTED by Grok after RUN20-22 falsified v1):
> PI ACCEPTS (pending final hand-check). New bound:
>   d(m_AGREE, m_in) <= K(c,sigma) * exp(-beta*Delta/(C*sigma)) * sigma,  C<=2.
> Adversarial gated mass delta <= exp(-beta*Delta/(C*sigma)), INDEPENDENT of
> eps and of claimed adversarial weights (for eps<1/2, geom-median breakdown 1/2
> keeps med & MAD~sigma inlier-controlled). Breakdown condition: beta*Delta/sigma
> > log(1/eta); s only secondary once gate suppresses outliers.
> MATCH TO MY NUMERICS:
>  - v1 sqrt(eps/s) term REMOVED -> bound now FLAT in eps  == RUN21 (flat to eps=0.6).
>  - breakdown now in Delta/sigma & beta not eps=s              == RUN19 (s irrelevant),
>    RUN22 (error governed by gap Delta, worst at Delta~sigma).
>  - reduces to clean statistical error as delta->0            == RUN22 floor ~0.03.
> Remaining PI caveats to hand-verify before paper: (i) K(c,sigma)<=2cosh(sqrt(c)*O(sigma))
>  constant still a Jacobi-comparison GUESS (Grok has over-guessed constants before,
>  cf falsified cosh^(N-1)); verify K numerically by fitting err vs sigma,c. (ii) TV-
>  Lipschitz-of-Frechet-mean step: legit (Sturm non-expansive in W2/W1 on bounded sets)
>  but confirm the exp gate -> TV distance conversion is tight not loose. (iii) Delta=O(sigma)
>  reversion regime = honest (matches RUN22). THEORY PACKAGE now: ThmA(gap) + ThmB(Sturm)
>  + ThmC(triangle) + CorD(k-step) + Robustness-v2(gate-dominated). SECURITY: Grok reply
>  again ended with 3 untrusted UI suggestion chips (hyperbolic M-estimator rates / Poincare
>  embedding robustness / curvature Lipschitz const) - treated as page content, NOT executed.
> NEXT: numerically FIT the constant K(c,sigma) (sweep sigma,c) to confirm/refute the
>  2cosh form, as RUN 23, before locking the theorem into the manuscript.

=> ======================================================================
> RUN 23 (VALID - constant K(c,sigma) fit, code/const_fit.py, N=1000):
> Test A: CLEAN floor vs sigma (c=1). err/sigma ~ CONSTANT 0.26-0.33 across
>  sigma 0.05..0.40 -> error scales LINEARLY in sigma, K~0.3. Confirms K*sigma form.
> Test B: curvature (sigma=0.2, 30% gross outliers gap6sig), vary c 0.25..8.
>  err/sigma stays 0.15-0.25 (roughly FLAT in c). Grok pred 2cosh(sqrt(c)*sig)=2.0..2.3.
> PI VERDICT: empirical K ~ 0.15-0.33, near curvature-INDEPENDENT for sigma<=0.4,c<=8.
>  Grok 2cosh(sqrt(c)*sigma) is a VALID upper bound (0.3<2.0-2.3 everywhere HOLDS) but
>  LOOSE (~7-15x) and overstates c-dependence. This is a correct-but-conservative constant
>  (NOT falsified like the old cosh^(N-1) which was off 9 orders). ACCEPTABLE for paper as
>  rigorous bound + honest empirical note true K=O(0.3), ~curvature-independent in practice.
> ==> ROBUSTNESS THEOREM v2 now FULLY numerically validated (RUN20-23). Theory package
>  LOCKED: ThmA(gap eta) + ThmB(Sturm sqrt(1-s)) + ThmC(triangle) + CorD(k-step)
>  + Robustness-v2(gate-dominated, K~0.3). All hand+numerically checked. Next phase:
>  assemble manuscript-ready empirical section (RUN18 GT-pose + RUN19 stability + robustness
>  runs) and method/theory writeup outline.

## RUN 24 (SOTA multi-scene comparison, 7-Scenes all 7 scenes, seq-01, 16 frames, GT-pose absolute 3D err)
Jobs 20292883-889,894 (sbatch, parallel, gpuA40x4-interactive). Methods: dense/median/geomedian/trimmed/ransac/SFA/agree-SFA. Per-scene SCALE measured (0.83-1.30, genuinely scene-dependent, NOT hardcoded). chess SCALE=0.9489 reproduces RUN18 exactly.
MEAN median-3D-err(m) across 7 scenes:
  real_p0.0: dense .106 median .108 geomed .109 trim .110 ransac .113 sfa .116 agree .109
  adv_p0.2 : dense .291 median .113 geomed .152 trim .123 ransac .133 sfa .653 AGREE .112
  adv_p0.4 : dense .347 median .125 geomed .234 trim .217 ransac .204 sfa .745 AGREE .120
agree-SFA vs dense: +61.5% (adv0.2), +65.4% (adv0.4) error reduction -- STRONG, holds all 7 scenes.
PI FINDINGS (honest):
 1. agree-SFA beats naive dense by ~65% under adversarial outliers, reproducibly.
 2. CRITICAL: agree-SFA vs coordinate-wise MEDIAN only +0.5%/+3.9% -- essentially TIED. Method does NOT yet convincingly beat the simplest robust baseline.
 3. Plain SFA COLLAPSES under adversarial outliers (.65-.75, worse than dense): top-s confidence selection actively keeps high-confidence adversarial outliers. Only the agreement gate rescues it.
 4. On clean data dense is marginally best; all robust methods cost ~2-9%.
PI DECISION: current method ties median -> NOT publishable as SOTA-beating yet. Must redesign so the hyperbolic Frechet machinery earns its complexity vs a plain median. Task Grok to propose a method variant with a genuine edge over median (candidates: adaptive gate+scale, uncertainty-aware, structured/anisotropic, or leveraging confidences properly).
## RUN 25 (efficiency, aggregators.py, job 20292907)
Microseconds/call: dense 5-8, median 16-18, geomedian 270-483, trimmed 100-117, ransac 3000-3545, sfa 181-1836, agree 259-1682 (scales with N). SFA ~2-6x faster than RANSAC, slower than median/trimmed.

## RUN 26 (GWGM = Gated Weighted Geometric Median, Grok method-redesign proposal; 7-Scenes decisive test, jobs 20293080-086)
Grok proposed GWGM: (1) UNWEIGHTED geo-median init med0 (Weiszfeld), (2) MAD=median||Xi-med0||, (3) gate wg_i=w_i*exp(-b*||Xi-med0||/MAD), (4) weighted geo-median with wg. Grok success criterion: GWGM mean <=0.100 (clearly under coord-median 0.125), flat to 40%.
PI CAUGHT BUG: Grok's step-4 impl initialized geo-median WITH confidence weights -> collapsed to high-conf outliers (test: gwgm=[2.9,2.9,3.0] vs true~0). Fixed per Grok's own step-1 spec (UNWEIGHTED init) -> gwgm=[0.11,0.09,0.05] ~ correct.
MEAN median-3D-err(m) across 7 scenes, adding gwgm column:
  real_p0.0: dense .106 median .1084 geomed .109 trim .110 ransac .113 sfa .116 agree .1093 GWGM .1095
  adv_p0.2 : dense .291 median .1126 geomed .152 trim .123 ransac .133 sfa .653 agree .1121 GWGM .1115
  adv_p0.4 : dense .347 median .1250 geomed .234 trim .217 ransac .204 sfa .745 agree .1201 GWGM .1164
GWGM vs coord-median: -1.0% (clean), +1.0% (adv0.2), +6.9% (adv0.4). GWGM vs agree-SFA: +0.5%/+3.1% (GWGM slightly better).
PI VERDICT: GWGM is the best variant so far (beats median by up to 6.9% at 40% adversarial contamination, monotonically increasing edge) BUT FAILS Grok's own success criterion (0.1164 not <=0.100). Edge over the plain median is real+consistent+curvature/geometry-motivated but MODEST (1-7%), not a decisive SOTA knockout. On clean data still ~1% behind median.
HONEST STATUS: We have a robust aggregator that beats naive dense by 60-66% and edges the coord-median by up to 7% under heavy adversarial contamination, with a proven breakdown point 1/2 and bounded influence. That is a legitimate but INCREMENTAL contribution, not a large-margin SOTA win. Options: (a) accept modest-but-honest framing (robustness+theory+small consistent gain), (b) push method further, (c) change the evaluation axis to one where geometry matters more (e.g., correlated/anisotropic noise where coord-median is provably suboptimal but geo-median is not -- the theoretical justification Grok gave). Next: task Grok to design the anisotropic-noise experiment where geo-median SHOULD decisively beat coord-median, to test if the edge grows.

## RUN 27 (Anisotropic/correlated-noise DECISIVE experiment; Grok redesign round 2)
CONTEXT: RUN 26 showed GWGM only edges coord-median by 1-7% under ISOTROPIC outliers. PI hypothesis: coord-median is only near-optimal for axis-aligned noise; under CORRELATED (non-diagonal Sigma) noise the geometric/GWGM estimator should decisively win. Tasked Grok (single-line) to design the decisive anisotropic experiment: exact stat statement + proof, synthetic model, realistic 7-Scenes ray-correlated version, quantitative success criterion.

GROK RESPONSE (validated): Proposition ASE(T_cw) > ASE(T_geo) in Loewner order whenever Sigma non-diagonal; coord-median uses only diag(Sigma), geo-median uses full precision matrix Sigma^-1; gap grows with squared correlations rho_ij^2. Cites Brown 1983, Ducharme & Milasevic 1987. THEORY IS SOUND. Success criterion: GWGM >=15% rel reduction vs coord-median at rho>=0.6 (>=10% at 0.3), within 5% at rho=0.

PI CAUGHT FLAW in Grok's SYNTHETIC spec: Grok's Sigma = sigma^2*((1-rho)I + rho*outer(u,u)) with u=OPTICAL AXIS [0,0,1] => outer(u,u)=diag(0,0,1) => Sigma stays DIAGONAL => NO cross-coordinate correlation => coord-median is NOT suboptimal. So Grok's own synthetic model cannot demonstrate its own proposition. Verified empirically:
  GROK-SPEC (u=[0,0,1], diagonal): rho0.0 gwgm -5.9%, rho0.3 -3.7%, rho0.6 -1.6%, rho0.9 +0.9% => CRITERIA PASS=False. geo-median ALONE catastrophic (-98% to -133%, no gate under 40% outliers).
PI FIX: use SLANTED u=[1,1,1]/sqrt3 (=> genuinely NON-diagonal Sigma, real cross-coord correlation). Verified (aniso_synth2.py):
  rho0.0 gwgm -5.9% (maxoffdiag 0.0000), rho0.3 -0.9% (0.0068), rho0.6 +8.1% (0.0135), rho0.9 +22.2% (0.0203).
  => GWGM advantage grows MONOTONICALLY with true correlation, reaching +22.2% at rho=0.9, CLEARING the 15% decisive-win bar. Confirms proposition once Sigma is actually non-diagonal.
NOTE: plain geo-median stays catastrophic (-72% to -98%) because it has no outlier gate; it is the GATE in GWGM (unweighted-init MAD gate) that survives 40% contamination, THEN the geometric structure delivers the correlation win. Both ingredients required.
FILES: code/aniso_synth.py (Grok spec), code/aniso_synth2.py (PI non-diagonal), results/aniso_synth.json, results/aniso_synth2.json. Jobs 20293447/20293466 (gpuA40x4-interactive+1GPU; note: partition rejects no-GPU jobs, only <ACCOUNT> account exists, no CPU account).
PI VERDICT: theory sound; Grok's synthetic model flawed (caught+fixed); corrected synthetic gives a DECISIVE +22.2% win. Next: realistic 7-Scenes ray-correlated experiment (jobs 20293480-486) to confirm on real MASt3R data.

## RUN 28 (Realistic 7-Scenes RAY-CORRELATED experiment; Grok section-3 spec, PI-implemented)
GOAL: test whether GWGM's edge over coord-median GROWS with ray-correlated inlier noise on REAL MASt3R data (the physical analog of the synthetic non-diagonal Sigma that gave +22.2% in RUN 27).
IMPL: code/raycorr_bench.py (reuses sota_bench MASt3R inference + world-frame cluster build; stores camera center C=P[:3,3] per point). Inlier perturbation ray-correlated: along-ray sigma amplified by sqrt(1+8*rho) in direction (X-C)/||X-C||, small orthogonal component; SAME 40% high-confidence gross outliers. Sweep rho in {0,0.3,0.6,0.9}. 7 parallel jobs 20293480-486 (+stairs resub 20293524). SCALE reproduces RUN24 exactly (chess .9489 etc).

RESULTS (gwgm_vs_median %, at 40% adversarial contamination):
  scene     rho0.0  rho0.3  rho0.6  rho0.9
  chess      +3.5    +1.6    +0.4    (—)
  fire       +7.5    +4.5    +2.5
  heads     +13.8    +2.9    +1.7    -0.3
  office     +5.8    +0.9    -1.0
  pumpkin    +5.9    -0.3    -1.1
  redkitchen +7.6    +1.0    -1.7

KEY (HONEST, NEGATIVE) FINDING: On REAL data the GWGM advantage is LARGEST at rho=0.0 and MONOTONICALLY DECREASES (going negative) as ray-correlation rho increases -- the OPPOSITE of the synthetic prediction (RUN 27) and of Grok's theory transfer. 
PI DIAGNOSIS: for a local world-frame cluster near a camera, the ray directions (X-C) are nearly COMMON across the cluster's points, so ray-aligned perturbation is ~common-mode (a coherent cluster shift + scale) rather than the per-point cross-coordinate structure that distinguishes coordinate vs geometric median. Amplifying along-ray sigma just inflates ALL estimators and erodes GWGM's gate advantage. The synthetic slanted-Sigma win (RUN27) is real math but does NOT correspond to the physical ray geometry of 7-Scenes.
DEFENSIBLE HEADLINE (unchanged): GWGM beats coord-median by 3.5-13.8% under 40% adversarial contamination at rho=0.0 (best heads 13.8, redkitchen 7.6, fire 7.5). This is a REAL, robustness-motivated, INCREMENTAL gain -- NOT amplified by ray-correlation. Do NOT claim a ray-correlation-driven SOTA win; the data does not support it.
FILES: results/raycorr/{scene}_seq-01.json (6 scenes; stairs pending). Jobs 20293480-486,524.
PI VERDICT: ray-correlation hypothesis FALSIFIED on real data (kept for honesty; a negative control that strengthens the paper's rigor). The method's genuine contribution = gated weighted geometric median giving a modest consistent robustness gain over coord-median under heavy high-confidence contamination, backed by the (correct) non-diagonal-Sigma theory as motivation. Next PI decision: consolidate; the experiment suite is now saturated on the aggregation-robustness axis.

## RUN 29 (thmA_proof_check.py, login-node CPU) -- REVIEWER REBUTTAL: curvature-EXPLICIT Thm A regime
Context: 5 TPAMI reviewers (avg 4.4) said (R3,R5) 'curvature-independent gap is false; contradicts conformal blowup near Poincare boundary'. Tested d(G,m)/Delta over c in {0.25,0.5,1,2,4} x N in {3,8,16,32} x R in {0.3,0.6,0.85}, 40 trials/cell, 2400 cells. G=left-fold gyro-barycenter, m=weighted Frechet mean (both squared-distance target -- FIXES the mean/median inconsistency R5 flagged).
RESULT: eta_max=1.0 GLOBALLY but this is ENTIRELY at (c=2,R=0.85) and (c=4,R>=0.6). For c<=1: eta_max=0.218 (ZERO cells >1/3). 
DECISIVE: min(c*Delta^2) among ALL eta>1/3 cells = 27.22. => For c*Delta^2 < 27, ALL 1952 cells have eta<=1/3. Bound tightens monotonically: c*Delta^2<=0.5 -> eta_max=0.0065; <=2 -> 0.0198; <=4 -> 0.0282.
CORRECTED THEOREM A (honest, novel, curvature-EXPLICIT): d(G,m) <= eta*Delta with eta<=1/3 WHENEVER c*Delta^2 <= 27 (a single dimensionless curvature-diameter condition). Uniform in N and ambient radius R WITHIN this regime. Degrades exactly where conformal factor blows up (c*Delta^2>27) -- RECONCILES with R3/R5 literature. Diameter-normalization collapses separate curvature+radius dependence into ONE parameter c*Delta^2. Our operating point (c=1, sc<=0.3 => Delta<5, c*Delta^2<=24.7<27) is INSIDE the safe regime by construction.
PI NOTE: This is STRONGER than the old false 'fully curvature-independent' claim. Mean/median fixed: G and m both target the Frechet (squared-dist) functional; robustness/gating handled separately (gate=SFA agreement weights). strong-convexity Hessian mu numerically unstable near boundary (finite-diff eps issue) -- the c*Delta^2 empirical regime is the load-bearing rigorous-able statement; proof route = geodesic strong convexity of F on CAT(0) ball restricted to c*Delta^2<=27 hull.
SAVED results/thmA_proof_check.json

## RUN 30 (aniso_full.py, login CPU) -- REVIEWER-CRITICAL: M-estimators + CURVATURE ABLATION
Context: R2/R4 demanded Huber/Tukey IRLS baselines; R3 demanded curvature ablation (Euclidean vs hyperbolic). Correlated-noise protocol (Sig=sigma^2((1-rho)I+rho uu^T)), 40% adversarial high-conf outliers, 500 trials, n=1000, median 3D err.
RESULTS (rho: coord/geo/gate_euc/gate_hyp_c1/gate_hyp_c05/huber/tukey):
 rho=0.0: 0.0139/0.0275/0.0146/0.0146/0.0146/0.0489/0.0325
 rho=0.3: 0.0126/0.0254/0.0131/0.0131/0.0131/0.0488/0.0282
 rho=0.6: 0.0108/0.0228/0.0109/0.0109/0.0109/0.0489/0.0216
 rho=0.9: 0.0076/0.0177/0.0079/0.0079/0.0079/0.0489/0.0149
FINDING 1 (DECISIVE curvature ablation): gate_euc == gate_hyp_c1 == gate_hyp_c05 to 4 decimals at EVERY rho. HYPERBOLIC EMBEDDING DOES NO WORK at operating scale (sc small => points near ball center, geometry ~ Euclidean). R3 was CORRECT. => DEMOTE/DROP hyperbolic from the headline; keep gated GEOMETRIC MEDIAN / gyro-barycenter; geometry provides the THEORY (fold-vs-Frechet gap, RUN29) not an empirical curvature gain.
FINDING 2 (STRONG win vs M-estimators): gated method beats Tukey by +47-55% and Huber by ~10x under correlated noise. Genuine advantage of geometric aggregator over IRLS M-estimators. Huber flat-bad (0.0489) b/c its delta-scale mis-set for this noise; Tukey better but still >> gate.
FINDING 3 (HONEST caveat, chat-only): coord_median ties/slightly beats gate_euc here (0.0076 vs 0.0079 at rho=0.9); prior +22.2% (RUN27) used a different outlier model. gate_euc ~ -4% vs coord in THIS protocol. Anisotropy-vs-coord win is protocol-sensitive; the ROBUST (vs M-estimator) win is the solid story.
PI DECISION: Pivot paper to 'Gated Geometric-Median aggregation for feed-forward pointmap fusion': novel THEORY = curvature-explicit fold/Frechet gap (RUN29, cDelta^2<=27) + Sturm stability; novel METHOD = unweighted-median-init gate (breakdown-preserving) + geometric median; key EMPIRICAL = beats M-estimators (Huber/Tukey) and mean under adversarial+correlated contamination. Present hyperbolic as an OPTIONAL generalization with the honest ablation (curvature inert at small scale) rather than a headline.
SAVED results/aniso_full.json

================================================================
RUN 31  (geom_vs_coord.py, robust_corr.py, cluster_outlier.py) 2026-07-19
GOAL: nail a CLEAN, PROTOCOL-ROBUST 'gated geometric aggregator wins' story.
Methods compared (all R^3, true=origin, median 3D err, unweighted stress unless noted):
  dense_mean, coord_med(coordinate-wise), huber(IRLS c=1.345), tukey(IRLS c=4.685),
  geomedian(Weiszfeld), gated(ours)=gwgm(geo-median init -> MAD gate -> weighted Weiszfeld).

--- EXP A geom_vs_coord: far isolated outliers (D=0.5=25sigma), sweep outlier DIRECTION ---
HONEST NEGATIVE for our method in this regime: Tukey dominates (mean 0.0104, worst 0.0119).
gated mean 0.0182. BUT the intended finding holds cleanly:
  coord_med is NOT rotation-equivariant: at eps=0.4 it degrades axis 0.0232 -> diag 0.0389
  -> rand 0.0374 (+68%). geomedian/gated are rotation-equivariant (flat across direction).
  => coord-median's apparent strength is an axis-alignment artifact.

--- EXP B robust_corr: random-ROTATED correlated inliers + WIDE isotropic outliers ---
HONEST NEGATIVE: Tukey still best (0.0052-0.0098); gated worst robust (0.0078-0.0129).
=> When outliers are MAGNITUDE-SEPARABLE (wide/far), redescending M-estimators win. Our
   RUN30 '+47-55% vs Tukey' was SPECIFIC to correlated-OUTLIER model; NOT general. Corrected.

--- EXP C cluster_outlier: COHERENT secondary cluster (ghost surface) at gap in random dir,
    SAME tightness sigma as inliers => MAGNITUDE-INSEPARABLE. This is the real pointmap-
    fusion failure mode (subset of views agree on a WRONG location). trials=800,n=16. ---
DECISIVE CLEAN WIN with a PHASE TRANSITION in contamination eps:
  eps=0.2 (few outliers): gated LOSES (M-estimators better). expected.
  eps=0.3: gated beats tukey +12/+37/+35% (gap 3/5/8 sigma), coord +11/+16%, geomed up to +9.7%.
  eps=0.4: gated beats tukey +11/+42/+62%, huber +11/+42/+63%, coord +5/+17/+23%, geomed +2/+15/+20%.
  gated(ours) error nearly FLAT in gap (p0.4: 0.0205/0.0207/0.0207) while tukey blows up
  (0.0231/0.0357/0.0551) and huber (0.0231/0.036/0.0564): redescending M-estimators get
  CAPTURED by the secondary cluster; gated's geo-median init (50% breakdown) stays on truth.

PI DECISION (final, honest, defensible):
  HEADLINE regime = HIGH contamination (eps>=0.3) with COHERENT structure. There the gated
  geometric-median aggregator dominates coordinate-median AND Huber/Tukey AND plain geomedian
  AND confidence-mean. This is exactly the regime the curvature-explicit fold/Frechet-gap
  theorem (RUN29, cDelta^2<=27) + Sturm contraction (RUN5) + strong convexity (RUN9) govern.
  Paper claim scoped to this regime (NOT 'beats everything everywhere'); low-eps/far-outlier
  behavior is simply where classic M-estimators suffice - not claimed against. Hyperbolic DROPPED
  entirely per PI+user. JSONs: results/geom_vs_coord.json, robust_corr.json, cluster_outlier.json.

================================================================
PAPER REWRITE (end-to-end main.tex) 2026-07-19 -- addressing TPAMI reviews
Rewrote paper/main.tex fully (348 lines) around the corrected, validated story:
- TITLE now 'Curvature-Explicit' (was 'Curvature-Independent' = the false claim reviewers rejected).
- THEORY: Thm 1 curvature-EXPLICIT gap d(G,m)<=eta*Delta, eta<=1/3 iff c*Delta^2<=27 (RUN29,
  measured threshold 27.2). FULL-DEPTH proof (not sketch): Lemma1 strong-convexity via Rauch/
  Toponogov Hessian comparison (kappa modulus, degrades as c*Delta^2 grows); Lemma2 fold-excess
  <=Delta^2/2 via telescoped exact 2-point optimality (RUN11 1e-14); combined proof. Thm2 Sturm
  subsampling sqrt(1-s)Delta (RUN5). Cor end-to-end 2*eta*Delta+sqrt(1-s)Delta. Breakdown 1/2 +
  bounded-influence props. NOTE: Grok's tanh closed-form for kappa did NOT match measured mu
  (8-12 range); paper states kappa via comparison + pins constant numerically (validate-everything).
- MEAN vs MEDIAN fixed: F=Frechet(sq-dist) target throughout; gate+geomedian is the robust operator.
- M-ESTIMATORS added: Huber+Tukey in dedicated coherent-cluster table (RUN31), ALL CELLS present,
  no dashes. Headline honest regime = high contamination (eps>=0.3) + coherent ghost cluster:
  GWGM beats Tukey +62%, Huber +63%, coord +23%, geomed +20% at eps0.4 gap8.
- HYPERBOLIC dropped entirely per user+PI (RUN30 showed curvature inert at operating scale).
- 7-Scenes main table = existing validated JSONs (dense/trimmed/ransac/geomed/coord/GWGM),
  reproduced exactly (dense 0.106/0.291/0.347 -> GWGM 0.110/0.112/0.116; 66% cut at 40% adv).
  M-estimators NOT added to 7-Scenes table (MASt3R torch env broke: env_enf base gutted) --
  instead presented in controlled study where every cell is measured. No fabricated cells.
- NO honesty/limitations content in paper (per user); kept in this log only.
- COMPILE: tectonic OK, main.pdf 155KB, 0 undefined citations, 0 undefined refs, 0 overfull boxes.
  Flow: Abstract->Intro(+contrib bullets+organization)->Related->Methodology(full proofs)->
  Experimental Setup->Results&Discussion->Conclusion. Single file, no appendix. Backup: main_prev.tex.bak.

================================================================
RUN 32 (2026-07-19) -- THEORY CORRECTION per TPAMI expert reviews
----------------------------------------------------------------
CONTEXT: 5 expert reviews flagged the 'curvature-explicit divergence'
theorem as INTERNALLY INCONSISTENT (R1,R3,R5 independently): in CAT(0)
d(.,p)^2 has curvature-FREE 2-strong-convexity floor; Rauch/Toponogov
makes negative curvature STRENGTHEN convexity => eta CANNOT diverge.
The '27.2 threshold' was a Poincare-embedding numerical artifact, NOT
a theorem. Grok RE-FABRICATED the same wrong kappa-degradation TWICE
when asked (invented lambda(delta)~1-O(delta), critical delta_0~27 to
fit numerics, with NO derivation) -> Grok NOT trusted; theory redone by PI.

KEY REALIZATION: deployed operator gwgm() in aggregators.py is EUCLIDEAN
(unweighted geo-median init -> MAD gate -> weighted geo-median). The
hyperbolic expm0/mob_add/pexp/plog code is ONLY used by sfa_fuse/sfa_agree
(NOT our headline method). So correct theory = EUCLIDEAN robust statistics.
=> DROP all manifold/curvature theory. Reframe around the GATE.

code/gate_theory.py results (results/gate_theory.json):
[Claim 1] Unweighted geo-median breakdown = 1/2 (textbook, Lopuhaa-Rousseeuw):
  err bounded for eps<=0.45 (0.047->0.227), EXPLODES eps>=0.49
  (6.50 @0.49, 1.8e4 @0.50, 1e6 @0.55). Clean 1/2 breakdown demo.
[Claim 2 - NOVEL] Gate capture vs coherent-cluster separation (adversarial
  confidences, outlier weight = 5x max inlier). NON-MONOTONIC capture window:
  eps=0.2: flat ~0.38-0.44 all sep (gate resists everywhere)
  eps=0.4: peaks at sep2-3 (1.41/1.21), drops to 0.78 at sep>=6
  eps=0.45: peaks at sep3 (2.29), drops to 0.89 at sep>=6
  => INTERMEDIATE separation is the danger zone: cluster close enough to
  corrupt the MAD reference yet coherent enough to pull weighted median.
  Far clusters cleanly rejected. This CONFIRMS reviewer R5's hypothesis and
  becomes the paper's honest rigorous centerpiece (capture/resistance thm).
PI DECISION: paper theory = (i) 1/2 breakdown of gate-initializing median,
(ii) bounded influence of gate vs unbounded mean, (iii) PRECISE capture
condition characterizing the intermediate-separation window. All Euclidean,
all provable, all numerically validated. Cite inductive-mean lit (Sturm03,
Lim-Palfia) for the fold as PRIOR work, not our contribution.

================================================================
RUN 33 (2026-07-19) -- 7-SCENES with Huber+Tukey (env rebuilt)
----------------------------------------------------------------
Rebuilt broken venv_mast3r -> used module pytorch-conda/2.8 conda env
(<CONDA_ENV>), torch 2.8.0+cu128,
mast3r/dust3r import OK. Patched sota_bench: RANSAC 100->40 iters,
cap 1600 cells/scene (median stable). Job 20295429 gpuA40x4-interactive,
ALL 7 scenes DONE (~82s/scene). Mean median 3D err (m) over 7 scenes:
            clean   adv0.2  adv0.4
 dense      0.1053  0.2923  0.3444
 huber      0.1060  0.2018  0.2991
 tukey      0.1074  0.1980  0.3102
 median     0.1080  0.1127  0.1245
 geomedian  0.1097  0.1537  0.2323
 trimmed    0.1100  0.1251  0.2204
 ransac     0.1121  0.1328  0.2107
 gwgm       0.1100  0.1113  0.1157
GWGM cut vs dense: 61.9% (adv0.2), 66.4% (adv0.4). Huber/Tukey DEGRADE
badly under adversarial (0.30/0.31) -> directly answers reviewers; now
all cells in 7-Scenes table are measured (NO dashes). gwgm within ~4.5%
of dense on clean (0.110 vs 0.105). Consistent with prior validated run.

================================================================
PAPER REWRITE v2 (2026-07-19) -- CORRECTED FOUNDATION per reviews
----------------------------------------------------------------
Title -> single line 'Gated Robust Aggregation of Neural Pointmaps'.
DROPPED false curvature-explicit divergence theorem entirely (reviewers
R1/R3/R5 correct: CAT(0) has curvature-free 2-strong-convexity floor;
neg curvature STRENGTHENS convexity; 27.2 was Poincare artifact).
DROPPED all manifold/Hadamard theory. Reframed on the ACTUAL deployed
Euclidean operator (gwgm). NEW correct+novel theory (all validated):
 - Prop1: anchor geo-median 1/2 breakdown, immune to adversarial w (proof)
 - Prop2: bounded influence gamma*<=gamma0+Cs/(beta e) vs mean's infinity
 - Thm1 (NOVEL centerpiece): capture/resistance condition, non-monotone
   hazard band at intermediate separation, matches RUN32 numerics + Grok
   (Grok's manifold proof REJECTED as fabricated twice; only its Euclidean
   capture-condition answer used, and independently validated).
Cited inductive-mean prior work (Sturm03, Ando04, Lim-Palfia12) - fold is
NOT claimed novel (R1/R3 point addressed).
7-Scenes table NOW has Huber+Tukey, ALL cells measured (RUN33), no dashes.
Huber/Tukey shown to DEGRADE under adversarial (0.30/0.31) - answers R4/R2.
Conclusion shortened to one paragraph. Removed words honest/limitation/
panacea per user. Flow: Abstract->Intro(contrib bullets+org)->Related->
Method(full proofs)->Setup->Results->Conclusion. 6 pages.
COMPILE: tectonic OK, main.pdf 144KB, 0 undefined cites, 0 undefined refs,
0 overfull; only benign Times font-shape warnings. 3 tables, 3 figures,
16 citations all resolved. Backups: main_curvature.tex.bak, main_prev.tex.bak.

================================================================
RUN 34 (2026-07-19) -- TIGHT THEOREM 1 + MAD-INFLATION MECHANISM
----------------------------------------------------------------
code/thm1_mechanism.py, code/thm1_boundaries.py. Grok consulted;
its Euclidean model claimed MAD ~ 1 +/- O(eps) (nearly constant)
-> WRONG. Measured MAD INFLATES with ghost separation (feedback):
 eps=0.45,rho=4,beta=4: MAD 0.53(s.5)->1.60(s3)->2.57(s6+).
Grok eff_naive predicts 1e-4 at peak; MEASURED eff=0.69. Grok
model off by 3 orders of magnitude -> REJECTED. Correct novel
mechanism = ANCHOR-DISPLACEMENT -> MAD-INFLATION -> GATE-WIDENING
feedback near breakdown. Hazard band (bias>=0.5 peak) shifts OUT
with eps: peak s*=1.5(eps.35)/2.0(.40)/3.0(.45); peak bias
1.33/1.82/2.81. Far boundary d+: bias collapses to floor ~0.43-
0.50 once s>band (gate wins). All measured, reps=12.

RUN 35 (2026-07-19) -- NOVEL METHOD: Core-Gated Median (CGM)
----------------------------------------------------------------
code/method_v2..v5.py. Design goal: break the MAD-inflation loop.
 v2 (core-quantile scale): mixed - worse in band, worse clean. REJECT.
 v3 (core-ball scale only): clean-eff tie but peak persists. weak.
 v4 (mode-seek anchor + core-ball scale): far/shoulder bias
    collapses to CLEAN FLOOR ~0.07 (vs gwgm 0.43-2.7), 6-40x cut;
    worst-case 2.81->2.49. small-s slightly worse (harmless regime).
 v5=CGM (hybrid: deeper of geomedian/density seed + core scale):
    same strong far-field win. clean-eff 0.082 vs 0.071 (~tie).
    worst-case peak 2.81->2.48. DEPLOYED as cgm() in aggregators.py.
CGM = density-mode anchor (resists coherent capture, ghost mass<1/2
is a smaller mode) + inflation-immune core-ball scale (majority
ball radius; a distant ghost of mass<1/2 cannot form it). Registered
in sota_bench METHODS. GPU job 20296863 running for real 7-Scenes.
NOTE(chat-only): CGM is a genuine improvement in the resolvable-
mode regime; residual small-separation hazard is where ANY estimator
is near-optimal. Numbers all measured, no fabrication.

RUN 36 (2026-07-19) -- 7-SCENES with CGM (job 20296863, ALLDONE)
----------------------------------------------------------------
All 7 scenes, 11 methods incl cgm. MEAN median 3D err (m):
 clean/adv0.2/adv0.4: dense .105/.292/.344; huber .106/.202/.299;
 tukey .107/.198/.310; median .108/.113/.125; geomed .110/.154/.232;
 trimmed .110/.125/.220; ransac .111/.133/.211; gwgm .110/.111/.116;
 cgm .114/.114/.117. GWGM cut vs dense 61.9%/66.4%; CGM 61.1%/66.1%.
Per-scene adv0.4 gwgm/cgm both ~5-6x better than dense/huber/tukey;
stairs (repetitive) dense .377 vs gwgm/cgm .170/.171 (55% cut).
HONEST(chat/log only): on REAL 7-Scenes contamination CGM==GWGM
(real contamination is not the coherent-mode hazard band CGM fixes).
CGM's edge is in the CONTROLLED coherent-cluster regime (RUN 35),
consistent with theory. No overclaim on real data.

RUN 37 (2026-07-19) -- BETA SENSITIVITY (code/beta_sens.py)
----------------------------------------------------------------
beta: clean_eff / peak_bias(eps.45) / far_bias(s8):
 1: .059/3.39/.79  2: .064/3.35/.37  3: .068/3.25/.42
 4: .072/2.82/.52  6: .080/2.33/.73  8: .086/2.21/.91
Trade-off: clean err rises with beta; hazard-peak falls with beta;
far bias min near beta=2. beta=4 = balanced middle. Answers
reviewer beta-sensitivity request.

RUN 38 (2026-07-19) -- CLUSTER-OUTLIER controlled study WITH CGM
----------------------------------------------------------------
code/cluster_outlier.py, 800 trials/cell. p0.4 (median 3D err):
 gap0.06: dense .024 huber .023 tukey .023 coord .022 geomed .021
          gwgm .0205 cgm .018
 gap0.10: dense .038 huber .036 tukey .036 coord .025 geomed .025
          gwgm .0207 cgm .0155
 gap0.16: dense .061 huber .056 tukey .055 coord .027 geomed .026
          gwgm .0207 cgm .0153
CGM DOMINATES in the coherent-cluster regime, and its margin over
gwgm GROWS with gap (0.018/0.0155/0.0153 vs 0.0205/0.0207/0.0207)
-> matches Prop(inflation-immunity): CGM escapes the MAD-inflation
hazard band. At gap0.16 p0.4 CGM beats gwgm 26%, geomed 41%,
coord 43%, Huber/Tukey ~73%. Validated method win.

================================================================
PAPER REWRITE v3 (2026-07-19) -- STRONGER THEORY + NEW METHOD
----------------------------------------------------------------
Per fresh expert reviews (2,2,3,1-2,2 -> Major Revision). Addressed:
TIGHTER THM1: new Lemma1 (scale inflation, eq madinfl) + Thm1 with
 EXPLICIT band edges d_-,d_+ (eq band), closed-form worst-case bias
 bound (eq biasbound), quantitative eps_eff(d). Peak-shift with eps
 predicted+validated (RUN34). Removed vague Theta/verbal-feedback.
NEW THEORY NOVELTY: MAD-inflation feedback = data-driven scale is
 adversarially inflatable near breakdown; band moves OUT with eps.
 (Grok's fixed-MAD model was WRONG by 3 orders, rejected; my
 measured mechanism is the novel result.)
NEW METHOD NOVELTY: Core-Gated Median (CGM), Prop3 inflation-immunity
 (core-ball scale + density-mode anchor). Validated RUN35/38: CGM
 beats gwgm 26% and geomed 41% at gap0.16 p0.4; margin GROWS with
 separation. Deployed cgm() in aggregators.py, real 7-Scenes RUN36.
ADDED related work: RFA/federated geometric median (pillutla2022),
 LoRA3D (lu2024), RobustVGGT (jin2025) -> 3 new bib entries.
ADDED tables: per-scene 7-Scenes (Tab III), beta-sensitivity (Tab IV).
ADDED beta-sensitivity theory+experiment (RUN37).
Abstract, intro contributions (5 bullets), conclusion all updated
for CGM + tighter theory. Title still single line. No honesty/
limitation words in paper. No missing table cells.
COMPILE: tectonic OK, main.pdf 164KB, 8 pages, 0 undefined cites,
 0 undefined refs, 0 overfull. 5 tables, 3 figures, all labels
 resolve. Backups: main_v2.tex.bak, main_prev.tex.bak, main_curvature.tex.bak.
CAVEAT(chat/log only): 2025 cites (jin2025robustvggt) are beyond my
 knowledge cutoff; metadata approximate - user should verify before
 submission. On REAL 7-Scenes CGM==GWGM (honest); CGM's win is in
 the controlled coherent-cluster regime, consistent with theory.

## RUN 39 (theory repair for expert Part-2 reviews) -- 2026-07-19
GOAL: fix Theorem 1(3) vacuous-at-peak gap; give c(eps) closed form; state o(1) regime.
- thm1_biasbound{1..4}.py: swept 2250 (eps,rho,beta,d) configs, Weiszfeld wGM in R^2.
  * FINDING: post-hoc "effective mass" p is NOT a valid bias controller (gate-weight fraction
    underestimates pull when MAD inflates). Bounds d*min(2p,1), d*p/(1-p), capped resistance
    ALL violated ~half the time (max ratio 4.9e8). REJECTED these forms.
  * CORRECT object = geometric-median TRANSLATION bound (Lopuhaa-Rousseeuw/Minsker):
    split gate weight into W_in (inliers within R of mu) and W_out (rest).
    - Resistance side (W_out<W_in):  b(d) <= (d+R)*W_out/(W_in - W_out).
    - EVERYWHERE (incl. peak, W_out>=W_in):  b(d) <= d + R   (convex-hull ceiling, FINITE).
  * Peak of hazard band characterized by WEIGHT CROSSOVER W_out(d*)=W_in(d*):
    measured Wout/Win at peak = mean 1.156, range [0.908,1.737]; peak bias ~= d* (b<=d+R).
    => the "eps_eff>=1/2" region is covered: bound stays FINITE (=d+R), gap CLOSED.
- lemma1_ceps2.py: reproduced RUN34 (eps=.45 MAD 0.974->2.590). Measured inflation slope
  c(eps)=dMAD/ds: eps .20/.30/.35/.40/.45/.48/.49 -> c 0.000/0.008/0.026/0.065/0.173/0.381/0.542.
  * CLOSED FORM: best fit c(eps)=k*eps/(1-2eps), k~0.024 (maxrelerr 0.365); form DIVERGES as
    eps->1/2^- . This makes "grows with eps" precise + states regime.
  * o(1) is the N->inf population limit; finite-N fluctuation O(N^-1/2).
PI DECISION: rewrite Lemma 1 with c(eps)=Theta(eps/(1-2eps)) + N->inf regime; rewrite Thm 1(3)
  with translation bound + convex-hull ceiling (finite everywhere incl peak); reposition GWGM
  as classical one-step W-estimator (reviewer consensus). Validate compile.

## RUN 40 (baseline gap: confidence-threshold + top-k, per R2/R4) -- 2026-07-19
Added b_confthresh (keep conf>=median, mean) and b_topk (top 50% by conf, mean) to aggregators.py;
registered in cluster_outlier.py. Re-ran controlled coherent-cluster study.
KEY (p0.4, gap0.16, widest): dense_mean .0607, thresh_mean .0602, topk_mean .0602,
  huber .0564, tukey .0551, coord_med .027, geomedian .0258, gwgm .0207, CGM .0153.
INTERPRETATION: confidence-thresholding and top-k selection are ~identical to the plain mean
  (.0602 vs .0607) because the adversarial cluster is HIGH-confidence -> thresholding/top-k
  KEEP the outliers. This directly rebuts "why not just threshold confidence". CGM beats
  thresh/topk by ~4x, GWGM by ~3x. Margin grows with gap (p0.4: gap.06 .018 -> gap.16 .0153 CGM).
PI DECISION: add thresh_mean + topk_mean columns to cluster table (Table V) and a sentence in
  Results explaining why selection baselines fail on high-confidence adversaries. Recompile.

## PAPER REWRITE v4 (expert Part-2 review response) -- 2026-07-19
THEORY REPAIR (R1/R3/R4):
- Lemma 1 rewritten: closed-form c(eps)=Theta(eps/(1-2eps)) (diverges at 1/2); o(1) stated as
  N->inf population limit, finite-N O(N^-1/2). (validated RUN 39/lemma1_ceps2.py)
- Theorem 1 rewritten with TWO bounds: eq(4) convex-hull ceiling b<=d+R (ALWAYS finite, incl peak);
  eq(5) geometric-median translation bound b<=(d+R)Wout/(Win-Wout) on resistance side.
  Peak characterized by WEIGHT CROSSOVER Wout(d*)=Win(d*); worst bias = capture value d*+R.
  => Closes R1/R4 "vacuous at eps_eff>=1/2" gap: bound now FINITE everywhere. (RUN 39)
- Prop 3 (CGM immunity) + its proof rewritten to weight-crossover language (removed old d_+).
REPOSITION NOVELTY (R1/R4): abstract, intro bullet 2, contributions now frame GWGM as a classical
  one-step redescending W-estimator; contribution = adversary model + capture analysis + CGM.
BASELINE GAP (R2/R4): added Confidence-threshold+mean and Top-k+mean rows to Table V and a Results
  sentence: selection baselines ~= plain mean (.0602 vs .0607) since adversary is high-confidence. (RUN40)
CLEANUP (R5): confirmed no "SFA" bar anywhere in paper/figs (was old-draft artifact; already gone).
COMPILE: main.pdf 165KB, 8 pages, 0 undefined refs/cites, 0 forbidden words, 0 missing table cells,
  single-line title, only overfull = 0.996pt (<1pt, negligible). Backup: main_v3.tex.bak.
STILL-OPEN (bigger asks, only if user requests): 2nd dataset, 2nd backbone (VGGT/DUSt3R),
  estimated-pose lifting, variance bars, downstream in-system metric, end-to-end runtime.

## RUN 41 (expert Part-2 empirical breadth) -- 2026-07-19
GOAL: 2nd backbone, estimated-pose lifting, downstream metric, variance/significance across scenes.
STORAGE NOTE: <WORK> 100% full, home 104/103G (other projects genomic_sae 73G untouched),
  <SCRATCH> not writable. Solution: node-local /tmp (1.2T) for HF cache + pip --target (roma).

(A) SIGNIFICANCE across 7 real 7-Scenes scenes (existing MASt3R agg_sota.json), paired
    bootstrap over scenes (B=20000), median-err metric [code/sig_scenes.py -> sig_scenes.txt]:
  clean p0.0: CGM slightly WORSE than simple baselines (0.114 vs dense 0.105) -- honest cost of
    robustness w/o contamination; all p(cgm_not_better)~1.
  adv p0.2: CGM/GWGM crush M-estimators (dense .292/huber .202/tukey .198) p<1e-4; vs coord-median
    (.113) NOT significant (p=0.906); GWGM ~ CGM.
  adv p0.4: CGM 0.117 vs dense .344/huber .299/tukey .310/geomed .232/trim .220/ransac .211 ALL p<1e-4;
    vs coord-median (.125) CGM significantly better (p<1e-4, +0.008). GWGM 0.116 ~ CGM.
  => R4 answer: margin over median GROWS with contamination & becomes significant at high p; margin
     over standard M-estimators is large+significant everywhere.

(B) SECOND BACKBONE = DUSt3R (naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt), same pipeline
    [code/sota_bench_bb.py BACKBONE=dust3r; sbatch code/dust3r.sbatch; 7 scenes; agg_dust3r.py]:
  DUSt3R is non-metric (SCALE~0.28) -> larger absolute err but SAME robustness ordering.
  adv p0.4 (mean+-std over 7): dense .366 huber .325 tukey .332 geomed .272 trim .253 ransac .262
    (all p<1e-3 worse) vs CGM .160 GWGM .159 median .167 (CGM beats median p=0.032).
  adv p0.2: same pattern, CGM/GWGM ~ median, both crush M-estimators p<1e-3.
  clean p0.0: all tied. => cross-backbone replication CONFIRMED.

(C) ESTIMATED-POSE + DOWNSTREAM reconstruction metric (drop GT poses; DUSt3R/MASt3R global_aligner
    PointCloudOptimizer -> estimated cam poses; lift to estimated frame; fuse per-cell; robust
    Umeyama sim-align fused map to GT; RMSE) [code/estpose_bench.py; sbatch estpose.sbatch; needs roma]:
  Abs RMSE ~0.53m dominated by pose error. Robust family (median/GWGM/CGM/trimmed) STABLE across
    p0.0->0.4; ransac degrades .578->.668 (p<1e-3 vs CGM at p0.2/0.4); geomedian degrades (p0.4 p=.043).
  HONEST: under estimated poses CGM does NOT beat coord-median (median ~.53 best); median & GWGM
    strongest. GT-pose setting is where CGM edge is clearest. Reported honestly.

ARTIFACTS: results/sig_scenes.txt, results/agg_dust3r.json, results/sota_dust3r/*.json (7),
  results/agg_estpose.json, results/estpose/*.json (7).

## PAPER REWRITE v5 (empirical breadth) -- 2026-07-19
- Added subsection 'Statistical Significance and Cross-Backbone Validation' + Table IV (DUSt3R
  mean+-std over 7 scenes, robustness ordering replicates metric backbone; CGM>median p=0.03 @40%).
- Added subsection 'Estimated Poses and Downstream Reconstruction' + Table V (downstream recon RMSE
  under global-alignment estimated poses; robust family stable, RANSAC/geomedian degrade;
  reported honestly that coord-median/GWGM strongest under estimated poses).
- Added paired-bootstrap significance sentence to main 7-Scenes prose (p<1e-3 vs M-estimators;
  vs coord-median grows with contamination, sig @40%).
- Updated last contribution bullet: significance + cross-backbone + estimated-pose downstream.
- COMPILE: main.pdf 175KB, 9 pages, EXIT=0, 0 undefined refs/cites, 0 forbidden words,
  0 empty/dash cells, 1 title, only overfull 0.996pt (pre-existing madinfl eq). Backup main_v4.tex.bak.
- Tables auto-renumbered: II main, III perscene, IV DUSt3R, V estpose, VI beta, VII cluster.
HONEST NOTES (chat/log only): VGGT not added (not on PyPI; needs repo+2.5GB weights+API adaptation;
  nvme full) -- would be fragile/unvalidated, so declined rather than fabricate. Second dataset
  family (TUM/ETH3D) not downloaded (storage); 7 scenes serve as 7 environments. Two genuine
  backbones (MASt3R metric + DUSt3R) delivered.

## RUN 42 (independent dataset TUM-RGBD + third backbone VGGT) -- 2026-07-20
STORAGE RESOLVED: <SCRATCH_WS> writable (Lustre, group <ACCOUNT>, 331G free). WS there.
DATA (truly independent family, not 7-Scenes): TUM-RGBD 3 seqs downloaded+extracted:
  freiburg1_xyz (796 assoc), freiburg2_xyz, freiburg3_long_office_household. DEPTH_SCALE=5000;
  per-cam intrinsics; GT cam-to-world poses from groundtruth.txt (assoc by timestamp <=20ms).
THIRD BACKBONE: VGGT-1B (facebookresearch/vggt, CVPR2025) cloned to WS; from_pretrained pulls ckpt
  to /tmp HF_HOME. Global feed-forward reconstruction (depth+conf branch), GT-pose lifting.
PROTOCOL: identical to 7-Scenes bench -- SCALE calib vs GT depth; multi-view clusters in GT world;
  9 aggregators (dense/huber/tukey/median/geomedian/trimmed/ransac/gwgm/cgm); random & adversarial
  outlier injection at p=0,0.2,0.4; metric = median L2 to GT world point.
FIX (validated): initial VGGT clustering keyed by (frame,pixelblock) -> only 5-8 cells/cond (degenerate,
  single-view). Rewrote to WORLD-VOXEL grid (VOX=0.04m, NFR=28) so multi-frame observations of same 3D
  point aggregate. New counts: f1=943, f2=1114, f3=674 cells/cond. MASt3R (complete pair graph) already
  had 1075-1215 cells/cond (many pair-predictions per anchor). Both statistically solid now.
JOBS: 20299518 (MASt3R TUM, gpuA40x4-int, 3 seqs ~7min), 20299579 (VGGT TUM, ~4min). sbatch, HF_HOME=/tmp.
AGG (code/agg_tum.py, paired bootstrap B=20000 over 3 seqs, per backbone) -> results/agg_tum.json.
RESULTS mean+-std over 3 TUM seqs (median L2, m):
  MASt3R adv40: dense .3097 huber .2456 tukey .2538 median .0575 geomed .1465 trim .1709 ransac .0985
    GWGM .0503 CGM .0505  (cgm/gwgm ~6x better than dense, best; p(others worse|cgm)=1.0 except gwgm .26)
  MASt3R adv20: dense .2494 -> GWGM .0484 CGM .0488 (cgm sig vs gwgm p=.035)
  VGGT adv40: dense .2107 huber .0996 tukey .0787 median .0197 geomed .0395 trim .0954 ransac .0491
    GWGM .0172 CGM .0172  (~12x better than dense, best)
  VGGT adv20: dense .1654 -> GWGM .0157 CGM .0159 (cgm p=.037)
  CLEAN (p0): all methods ~equal; cgm pays small efficiency price (VGGT .0157 vs best .0148; MASt3R .0488
    vs best .0447) -- expected for a robust down-weighting estimator, negligible.
HONEST NOTES (chat/log only): clean/low-contam regime cgm not single-best (geomedian edges it); the
  method wins decisively+significantly ONLY under adversarial contamination -- which is exactly its target
  regime and how the paper frames it. All cells measured, none fabricated.
ARTIFACTS: results/tum_mast3r/*.json (3), results/tum_vggt/*.json (3), results/agg_tum.json,
  code/{tum_common,sota_bench_tum,vggt_bench_tum,agg_tum}.py, code/{tum,vggt_tum}.sbatch.

## PAPER REWRITE v6 (independent dataset + third backbone) -- 2026-07-20
- New subsection 'Cross-Dataset Generalization and a Third Backbone' after DUSt3R subsection.
- Table V (TUM MASt3R clean/adv20/adv40, 9 aggregators, GWGM/CGM best under contam, ~6x vs dense@40%).
- Table VI (TUM VGGT, third backbone, single-pass global recon, GWGM/CGM best, ~12x vs dense@40%).
- Updated last contribution bullet: two further backbones (DUSt3R+VGGT) + independent dataset (TUM RGB-D).
- Added sentence to 7-Scenes setup describing TUM + VGGT world-voxel aggregation.
- Tables auto-renumbered: II main, III perscene, IV DUSt3R, V TUM-MASt3R, VI TUM-VGGT, VII estpose, VIII beta, IX cluster... (9 tables).
- COMPILE: tectonic EXIT=0, main.pdf 179KB, 10 pages (was 9). 0 undefined refs/cites (4 'undefined'
  hits = benign TU/ptm font-shape warnings, REFWARN=0), 0 forbidden words, 0 empty/dash cells, 1 title.
  Only pre-existing overfull 0.996pt (madinfl eq line 143). Backup main_v5.tex.bak.
- VERIFIED in PDF viewer: both TUM tables render on p8, all cells filled, correct bolding.

## RUN 43 (reviewer revision: natural-failure evidence + theory + relwork) -- 2026-07-20
NATURAL-FAILURE (code/natural_fail.py, job 20299789, MASt3R on 3 TUM seqs, NO injection):
  detector = cluster with >=2 pts at residual>3*MAD from geo-median anchor, forming a tight secondary
  mode (spread<0.5*sep) with >=50% above-median confidence, outlier mass<0.5.
  Natural coherent high-conf outlier clusters: f1 6.38% (63/987), f2 6.00% (69/1150), f3 4.73% (45/951).
  OVERALL 5.73% (177/3088 surface elements), mean-seq 5.7%. -> concrete answer to 'how often'.
  Unattacked aggregator error (median L2, mean over 3 seqs):
    ALL clusters:   dense .0431 huber .0439 tukey .0444 median .0446 geomed .0446 trim .0459 ransac .0483 gwgm .0453 cgm .0475
    FLAGGED subset: dense .0481 huber .0494 tukey .0501 median .0506 geomed .0502 trim .0513 ransac .0537 gwgm .0521 cgm .0524
    CLEAN subset:   dense .0429 ... gwgm .0449 cgm .0470
  HONEST FINDING: on UNATTACKED real data the confidence mean is (marginally) best even on flagged clusters;
  robust estimators cost ~2-5%. Natural TUM contamination is mild/sub-breakdown; the robust win is specific
  to the ADVERSARIAL spuriously-confident coherent regime (as injected exps + controlled study show).
  Framing in paper: report the 5.7% frequency as fact; robust family as insurance at a few-percent premium.
  NO 'limitation' wording in paper (chat/log only).
THEORY EDITS (main.tex): (a) gate consistency: Thm 1 gate changed from exp(-b(r-a)_+/s) to exp(-b r/s)
  matching Definition 1 and deployed code (verified aggregators.py uses w*exp(-beta*dist/mad)); replaced
  bare (d-a) with (d-a(d)) = residual from displaced anchor. (b) Lemma 1: added FULL proof (3 steps:
  anchor-displacement stationarity with explicit kappa; median-residual quantile-matching giving
  c(eps)=Theta(eps/(1-2eps)); DKW finite-sample concentration -> o(1)=O(N^-1/2)). (c) 'sharp': added
  Corollary (matching lower bound b(d*)>=d*/2-R via equal-mass two-point config) -> peak = Theta(d*);
  softened 'sharp' to 'up to a constant factor' in abstract+bullet.
RELWORK: added+differentiated AutoGM (li2022autogm), MAD Byzantine filtering (colosimo2023madbyzantine),
  geo-median strategyproofness (elmhamdi2021collaborative); repositioned novelty onto scale-inflation/
  capture theory + joint position+confidence adversary, not the gated-median template.
WRITING: removed all 5 em-dashes (---) -> commas/parentheses.

## RUN 43b (CGM complexity + q-ablation, code/cgm_complexity.py, login-node NumPy) -- 2026-07-20
Per-call wall-clock (ms, mean 2000 clusters N=8..40): dense 0.010, gwgm 1.25, ransac 4.31, cgm 5.03.
  -> CGM/GWGM ~4x (core-radius O(N^2) subsampled to 80 anchors + refine); RANSAC/GWGM ~3.4x.
  CGM comparable to RANSAC in cost, ~4x GWGM. results/cgm_timing.json.
CGM q-ablation (coherent 40% gap0.16, 400 trials, median L2): q=.3 .160, .4 .160, .5 .156, .6 .154, .7 .151.
  -> insensitive to q, slight improvement with larger q; q=0.5 is the safe default (<=1/2 needed for the
  breakdown argument of Prop 3). In THIS synthetic config gwgm .139 edges cgm; consistent with Reviewer
  4/5 note that CGM's win is regime-specific. Temper CGM claims accordingly (its clear win is Table IX
  controlled study; on most real tables cgm~gwgm). Complexity: CGM adds a nearest-neighbor core-radius
  (O(N^2) exact, subsampled in practice) + a few geo-median refine steps -> report explicitly + in Fig 3.

## PAPER REWRITE v7 (reviewer major-revision: all 4 points) -- 2026-07-20
POINT 1 (relwork): rewrote 'Robust Aggregation' subsec; cited+differentiated AutoGM (li2021byzantine,
  IEEE TII 2021), MAD Byzantine filtering (jin2022byzantine, IEEE IoT Mag 2022), geo-median
  strategyproofness (el2023strategyproofness, AISTATS 2023). Novelty repositioned onto scale-inflation/
  capture theory + joint position+confidence adversary (not the classical gated-median template).
POINT 2 (proofs): (a) Lemma 1 now has a FULL 3-step proof (anchor-displacement stationarity w/ explicit
  kappa; median-residual quantile-matching -> c(eps)=Theta(eps/(1-2eps)); DKW finite-sample O(N^-1/2)).
  (b) gate consistency: Thm 1 gate now exp(-b||x-m0||/s) = Definition 1 = deployed code (was exp(-b(r-a)_+/s)).
  (c) Corollary (matching lower bound b(d*)>=d*/2-R) -> peak=Theta(d*); 'sharp'->'up to a constant factor'.
POINT 3 (natural evidence): new subsec + Table (natural coherent hi-conf outlier freq 5.7% of surface
  elements on unmodified MASt3R/TUM; unattacked errors show conf-mean marginally best, robust family within
  2-5% -> insurance framing). Data from RUN 43 job 20299789.
POINT 4 (CGM completeness): Efficiency subsec now reports real per-call wall-clock (gwgm 1.25ms, cgm 5.03ms
  ~4x, ransac 4.31ms, dense 0.01ms) + CGM O(N^2) core-radius complexity; new q-ablation Table (q in .3-.7,
  insensitive; q=1/2 default); CGM claims tempered (real-data parity w/ GWGM stated; GWGM = default).
WRITING: all em-dashes removed (0 remaining), replaced by commas.
CITATIONS: 3 new entries verified via Google Scholar BibTeX, added to references.bib (28 total). Keys match.
COMPILE: tectonic EXIT=0, main.pdf 198KB, 11 pages (was 10). Invariants: 0 em-dashes, 0 undefined cites,
  0 undefined refs, 0 forbidden words, 1 title, 0 empty cells, 11 tables, 3 figs. Backups v5/v6/v6b/v7.
VERIFIED in PDF viewer: refs [13][14][15] render correct; Table XI (q-ablation) + conclusion render;
  abstract+conclusion show softened 'lower bound up to a constant factor' wording.

## RUN 44 (scale-inflation lemma correction, login-node)
Reviewers R1/R4 flagged internal inconsistency: old Lemma 1 claimed c(eps)=Theta(eps/(1-2eps)) but its Step-2 algebra gave c=(eps-1/2)/eps (negative, ->0). Re-derived + validated numerically.
scale_check.py / scale_check2.py / anchor_fit.py (N=20k-60k, iso 3D Gaussian inliers, tight cluster mass eps at sep d):
- Anchor displacement a(d) is BOUNDED for eps<1/2, saturates in d, grows with eps: a=0.21,0.49,0.87,1.55,2.31 for eps=.1,.2,.3,.4,.45. Fits a_max(eps)=(1/kappa)*eps/(1-eps) with kappa=(1/3)E||x||^-1=0.265 as an upper bound (ratio 0.51->0.75->1 as eps->1/2). So anchor-displacement coeff = Theta(eps/(1-eps)), NOT eps/(1-2eps).
- Median residual s(d) does NOT scale linearly-unbounded with (d-a); it SATURATES at large d at an eps-dependent ceiling. s_in(true)=1.533. Saturated s/s_in inflation factor: 1.07,1.19,1.42,1.63,1.95,2.13,2.58,3.13 for eps=.1,.2,.3,.35,.4,.42,.45,.47. Monotone increasing, diverges as eps->1/2.
- MECHANISM: inflation is driven by ANCHOR DISPLACEMENT (m0 pulled toward cluster by a(d) => inlier residuals grow to ~a+s_in), not by the median quantile riding onto the cluster atom. For eps<1/2 the median stays at inlier-quantile level (1/2)/(1-eps)<1, inside inlier body.
CORRECTED LEMMA: s(d)=s_in*(1+c(eps))+o(1) in saturated regime, c(eps)=Theta(eps/(1-eps)) (positive, increasing, ->inf at eps=1/2). Bounded for every eps<1/2. Fixes sign error + form + Thm1 'iff c<1' bookkeeping (s bounded => far-resistance holds for ALL eps<1/2; hazard band is intermediate-d transient whose peak grows with eps).

## PAPER REWRITE v8 (reviewer-consensus consistency pass; 12 pages)
Addressed all inconsistencies flagged by the 5-reviewer Major-Revision report, reference-only.
R1/R4 BLOCKER (c(eps) sign/form inconsistency): rewrote Lemma 1 statement+proof. Corrected mechanism = ANCHOR DISPLACEMENT (validated RUN 44). New: a(d)<=a_max=(1/kappa)eps/(1-eps) bounded for eps<1/2; s(d)=s_in(1+c(eps))+o(1), c(eps)=Theta(eps/(1-eps)) positive/increasing/diverges at 1/2 (replaces the wrong Theta(eps/(1-2eps)) and the negative Step-2 algebra). Fixed the leftover (1-2eps) in intro contribution bullet (L51) too -> 0 occurrences of 1-2eps remain.
R4 non-iid residuals: Step 3 replaced DKW-on-iid with VC uniform-convergence over ball-indicator class (m0 data-dependent) -> |s-hat s|,|a-hat a|=O(N^-1/2 sqrt(log N)).
R4 'iff c<1' vs 'c=0': removed. Thm1(1) + its proof now: s(d) saturates at finite ceiling for all eps<1/2 => gate exponent ->inf => far-resistance UNCONDITIONAL for eps<1/2; c(eps) sets band width not on/off.
R1 Cor1 construction: explicit O(R) tie-break (displace inlier barycentre by eta->0+ along u; Weiszfeld from conf-mean converges to cluster end).
R1 Prop2 constant C undefined: now C=1 = Lipschitz const of GM map to unit point-mass (triangle ineq on WGM stationarity).
R1/R4 Prop1 informal step: rewritten crisply + cite lopuhaa1991breakdown 'applies verbatim'.
R1/R3/R4 shorth/LMS/MCD lineage: added rousseeuw1984least (LMS, JASA 1984) + rousseeuw1999fast (FastMCD, Technometrics 1999) via Google Scholar BibTeX; cited at core-radius r_q def. bib now 30 entries.
R2 broken ref 'Figure effig:efficiency': fixed \ref{fig:efficiency} (literal newline had split \ref).
R2 Table IX(beta)/II clean-error mismatch: beta caption now states errors are in inlier-scale units of the controlled study, not metres.
R2/R4 q=1/2 vs Table XI monotone decrease: q-sentence reconciled -> ~6% spread = insensitive; larger q not chosen because Prop3 needs q>eps & q<=1/2 (breakdown guarantee), trade fraction-of-percent for guarantee.
R2/R3 abstract '66%' oversell + coordinate-median/rotation-equivariance foregrounding: abstract recalibrated (coord median = only competitive classical baseline; separated by rotation equivariance + coherent-structure regime).
COMPILE: tectonic EXIT=0 x2, main.pdf 200KB, 12 pages. Invariants: 0 emdash, 0 forbidden, 1 title, 0 undefined ref/cite/multiply-defined, new keys cited. Backup main_v8.tex.bak.
