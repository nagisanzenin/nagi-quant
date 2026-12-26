/-
  Pillar16_HorizonAntiProxy_AttnQRouting_SaturationLimit.lean
  Formal Verification of Truncated-Horizon Premature-Exit Cliff, Bounded-Divergence
  Extreme-Tail Secant Decay & Stage-2 KV Leverage, Query-Routing Horizon Trade-Off,
  Short-Horizon Teacher-KL Anti-Proxy Under Saturation, and Exact Unbiased Finite-n
  Bernoulli Variance & Distribution-Free Minimax Cantelli Win Certificate:

    T16a. Over-Sharpening & Truncated-Horizon Premature-Exit Cliff (Boundary Law #19):
          Two-segment expected accuracy & continuation-margin theorem under truncated
          calibration horizon L_tr < L_ev, critical premature-exit threshold Delta*,
          short-vs-long divergence, pooled accuracy inversion iff, and composite
          over-sharpening / control-weight / truncated-rollout exit-pressure driver.
    T16b. Bounded-Divergence Extreme-Tail Secant Decay & Stage-2 KV Leverage (Boundary Law #20):
          Global delta-Lipschitz bound on Huber penalty yielding explicit O(1/(x2 - x1))
          bounded-range secant decay <= (lam*delta)*(M - tau0)/(x2 - x1) (and strict
          sub-Huber-FKL restoring force < lam*delta whenever M - tau0 < x2 - x1, plus
          asymptotic vanishing below any eps > 0) for ANY bounded divergence D <= M
          (faithfully covering smooth sub-ceiling 4*JSD < 4 ln 2 as well as capped
          divergences), contrasted against constant strictly positive restoring slope
          delta > 0 (weighted lam*delta > 0) for Huber-FKL on all x >= tau0 + delta;
          plus exact Stage-2 + Stage-3 additive KL decomposition, attribution ratio
          sum-to-1, >100% overshoot regime, and recovery barrier.
    T16c. Query-Routing Horizon Trade-Off (Boundary Law #21):
          Budget-neutral bit-reallocation theorem transferring Delta_b > 0 from attn_q
          to early K/V caches: simultaneous short single-hop improvement (alpha_KV > gamma_q)
          and multi-hop long-reasoning degradation (gamma_{q,long} > alpha_{KV,long}),
          exact Pareto-inversion threshold lambda* in (0, 1), constructive Pareto-inversion
          window (lambda1, lambda2), and Stage-3 partial recovery persistence.
    T16d. Short-Horizon Teacher-KL Anti-Proxy Under Saturation (Boundary Law #22):
          Weighted multi-horizon risk R(theta) = w1 * R_{H1}(theta) + w2 * R_{H2}(theta)
          near full-precision ceiling R_{H1}(theta0) - R_{H1}* <= eps1: exact headroom cap,
          simultaneous short-horizon improvement with strictly worse overall risk iff
          delta2 > (w1 / w2) * delta1, and universal ceiling-driven inevitability whenever
          delta2 > (w1 / w2) * eps1 regardless of short-horizon minimization.
    T16e. Exact Unbiased Finite-n Bernoulli Variance & Distribution-Free Cantelli Certificate:
          (i) General n >= 2 exact inductive binomial expectation identity
              E[K(n - K) / (n(n - 1))] = p(1 - p) plus explicit n = 3 four-term binomial
              expansion sum_{k=0}^3 C(3,k) p^k (1-p)^(3-k) k(3-k)/6 = p(1 - p);
          (ii) Exact naive plug-in underestimation factor (n - 1) / n (2/3 at n = 3, -33.3%);
          (iii) Exact algebraic Cantelli completion-of-squares optimality and sharp 2-point
                minimax tightness witness for the distribution-free second-moment Cantelli
                failure bound sigma^2 / (sigma^2 + Delta^2) > 0 under bounded headroom
                0 <= Delta <= eps_BF16: no distribution-free second-moment certificate can
                certify P(win) > Delta^2 / (sigma^2 + Delta^2) (nor 100.0% certainty),
                while specific light-tailed distributions (Gaussian/Binomial) can have much
                smaller tail failure probability; plus exact finite-n Bernoulli specialization.
    T16f. Non-Vacuity Certification on Exact Rationals (QField) + Direct QField Instantiations
          for all 5 Theorems (T16a–T16e).
    T16g. Concrete Empirical & Rational Witnesses (E20 Horizon Cliff, Stage-2 A1 KL & fw_max,
          S2-18SWA attn_q Trade-Off, E21-C2 Anti-Proxy & Macro avg@3, MMLU-200 Variance Share
          & BF16 Saturation Ceiling; 0 Axioms via `decide`).

  Zero external dependencies (pure Lean 4.37.1 core), zero unproved placeholders,
  zero custom axioms.
-/

namespace Pillar16

class OrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  lt : F → F → Prop
  le : F → F → Prop
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_left_neg : ∀ a, add (neg a) a = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel : ∀ a, a ≠ zero → mul a (inv a) = one
  zero_ne_one : zero ≠ one
  le_refl : ∀ a, le a a
  le_trans : ∀ a b c, le a b → le b c → le a c
  le_antisymm : ∀ a b, le a b → le b a → a = b
  lt_iff_le_not_le : ∀ a b, lt a b ↔ (le a b ∧ ¬ le b a)
  le_total : ∀ a b, le a b ∨ le b a
  add_le_add_left : ∀ a b c, le a b → le (add c a) (add c b)
  mul_nonneg : ∀ a b, le zero a → le zero b → le zero (mul a b)
  mul_pos : ∀ a b, lt zero a → lt zero b → lt zero (mul a b)

section FieldBasics
variable {F : Type} [OrderedField F]

notation "Z0" => OrderedField.zero
notation "O1" => OrderedField.one
def fsub (a b : F) : F := OrderedField.add a (OrderedField.neg b)
def fdiv (a b : F) : F := OrderedField.mul a (OrderedField.inv b)
def ftwo : F := OrderedField.add O1 O1
def fthree : F := OrderedField.add ftwo O1
def fsix : F := OrderedField.add fthree fthree

local infixl:65 " +ᶠ " => OrderedField.add
local infixl:65 " -ᶠ " => fsub
local prefix:75 "⁻ᶠ" => OrderedField.neg
local infixl:70 " *ᶠ " => OrderedField.mul
local infixl:70 " /ᶠ " => fdiv
local infixl:50 " ≤ᶠ " => OrderedField.le
local infixl:50 " <ᶠ " => OrderedField.lt

def fnat : Nat → F
  | 0 => Z0
  | k + 1 => fnat k +ᶠ O1

open Classical in
noncomputable def fmax (a b : F) : F := if a ≤ᶠ b then b else a

open Classical in
noncomputable def fmin (a b : F) : F := if a ≤ᶠ b then a else b

noncomputable def fpos (a : F) : F := fmax Z0 a

-- -------------------------------------------------------------------------
-- Core Algebraic & Order Lemmas
-- -------------------------------------------------------------------------

theorem add_zero (a : F) : a +ᶠ Z0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem add_right_neg (a : F) : a +ᶠ (⁻ᶠa) = Z0 := by
  rw [OrderedField.add_comm, OrderedField.add_left_neg]

theorem mul_one (a : F) : a *ᶠ O1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : F) : (a +ᶠ b) *ᶠ c = a *ᶠ c +ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem add_left_comm (a b c : F) : a +ᶠ (b +ᶠ c) = b +ᶠ (a +ᶠ c) := by
  rw [← OrderedField.add_assoc, OrderedField.add_comm a b, OrderedField.add_assoc]

theorem add_right_comm (a b c : F) : (a +ᶠ b) +ᶠ c = (a +ᶠ c) +ᶠ b := by
  rw [OrderedField.add_assoc, OrderedField.add_comm b c, ← OrderedField.add_assoc]

theorem mul_left_comm (a b c : F) : a *ᶠ (b *ᶠ c) = b *ᶠ (a *ᶠ c) := by
  rw [← OrderedField.mul_assoc, OrderedField.mul_comm a b, OrderedField.mul_assoc]

theorem mul_right_comm (a b c : F) : (a *ᶠ b) *ᶠ c = (a *ᶠ c) *ᶠ b := by
  rw [OrderedField.mul_assoc, OrderedField.mul_comm b c, ← OrderedField.mul_assoc]

theorem add_left_cancel {a b c : F} (h : a +ᶠ b = a +ᶠ c) : b = c := by
  have h1 : (⁻ᶠa) +ᶠ (a +ᶠ b) = (⁻ᶠa) +ᶠ (a +ᶠ c) := congrArg (OrderedField.add (⁻ᶠa)) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
      OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

theorem mul_zero (a : F) : a *ᶠ Z0 = Z0 := by
  have h : a *ᶠ Z0 +ᶠ a *ᶠ Z0 = a *ᶠ Z0 +ᶠ Z0 := by
    rw [← OrderedField.left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : F) : Z0 *ᶠ a = Z0 := by
  rw [OrderedField.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : F} (h : a +ᶠ b = Z0) : ⁻ᶠa = b :=
  add_left_cancel (by rw [add_right_neg, h])

theorem neg_zero : (⁻ᶠ(Z0 : F)) = Z0 :=
  neg_eq_of_add_eq_zero (add_zero Z0)

theorem neg_neg (a : F) : ⁻ᶠ(⁻ᶠa) = a :=
  neg_eq_of_add_eq_zero (OrderedField.add_left_neg a)

theorem neg_add (a b : F) : ⁻ᶠ(a +ᶠ b) = ⁻ᶠa +ᶠ ⁻ᶠb := by
  apply neg_eq_of_add_eq_zero
  calc (a +ᶠ b) +ᶠ (⁻ᶠa +ᶠ ⁻ᶠb)
      = (a +ᶠ ⁻ᶠa) +ᶠ (b +ᶠ ⁻ᶠb) := by
        rw [OrderedField.add_assoc, add_left_comm b (⁻ᶠa) (⁻ᶠb), ← OrderedField.add_assoc]
    _ = Z0 +ᶠ Z0 := by rw [add_right_neg, add_right_neg]
    _ = Z0 := add_zero Z0

theorem mul_neg (a b : F) : a *ᶠ (⁻ᶠb) = ⁻ᶠ(a *ᶠ b) := by
  symm; apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : F) : (⁻ᶠa) *ᶠ b = ⁻ᶠ(a *ᶠ b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : F) : (⁻ᶠa) *ᶠ (⁻ᶠb) = a *ᶠ b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem left_distrib_sub (a b c : F) : a *ᶠ (b -ᶠ c) = a *ᶠ b -ᶠ a *ᶠ c := by
  unfold fsub; rw [OrderedField.left_distrib, mul_neg]

theorem right_distrib_sub (a b c : F) : (a -ᶠ b) *ᶠ c = a *ᶠ c -ᶠ b *ᶠ c := by
  unfold fsub; rw [right_distrib, neg_mul]

theorem sub_add_cancel (a b : F) : (a -ᶠ b) +ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]

theorem add_sub_cancel (a b : F) : (a +ᶠ b) -ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, add_right_neg, add_zero]

theorem add_sub_cancel_left (a b : F) : (a +ᶠ b) -ᶠ a = b := by
  rw [OrderedField.add_comm a b, add_sub_cancel]

theorem sub_self (a : F) : a -ᶠ a = Z0 := add_right_neg a

theorem sub_zero (a : F) : a -ᶠ Z0 = a := by
  unfold fsub; rw [neg_zero, add_zero]

theorem zero_sub (a : F) : Z0 -ᶠ a = ⁻ᶠa := by
  unfold fsub; exact OrderedField.zero_add _

theorem neg_sub (a b : F) : ⁻ᶠ(a -ᶠ b) = b -ᶠ a := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_comm]

theorem sub_add_eq_sub_sub (a b c : F) : a -ᶠ (b +ᶠ c) = (a -ᶠ b) -ᶠ c := by
  unfold fsub; rw [neg_add, OrderedField.add_assoc]

theorem sub_sub_eq_add (a b c : F) : a -ᶠ (b -ᶠ c) = (a -ᶠ b) +ᶠ c := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_assoc]

theorem sub_eq_zero_iff {a b : F} : a -ᶠ b = Z0 ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (· +ᶠ b) h
    rwa [sub_add_cancel, OrderedField.zero_add] at h1
  · intro h; rw [h, sub_self]

theorem sub_sub_sub_cancel (c a b : F) : (c -ᶠ a) -ᶠ (c -ᶠ b) = b -ᶠ a := by
  unfold fsub
  rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ c) b,
      ← OrderedField.add_assoc, add_right_comm c (⁻ᶠ a) b,
      OrderedField.add_assoc (c +ᶠ b), OrderedField.add_comm (⁻ᶠ a) (⁻ᶠ c),
      ← OrderedField.add_assoc (c +ᶠ b) (⁻ᶠ c), add_right_comm c b (⁻ᶠ c),
      add_right_neg, OrderedField.zero_add]

theorem add_sub_add_left_cancel (c a b : F) : (c +ᶠ a) -ᶠ (c +ᶠ b) = a -ᶠ b := by
  unfold fsub
  rw [neg_add, OrderedField.add_comm c a, OrderedField.add_assoc a c,
      ← OrderedField.add_assoc c (⁻ᶠ c), add_right_neg, OrderedField.zero_add]

theorem add_sub_add_right_cancel (a b c : F) : (a +ᶠ c) -ᶠ (b +ᶠ c) = a -ᶠ b := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_sub_add_left_cancel c a b

theorem sub_sub_sub_right (a b c : F) : (a -ᶠ c) -ᶠ (b -ᶠ c) = a -ᶠ b := by
  unfold fsub; exact add_sub_add_right_cancel a b (⁻ᶠ c)

theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

theorem fthree_mul (a : F) : fthree *ᶠ a = ftwo *ᶠ a +ᶠ a := by
  unfold fthree; rw [right_distrib, OrderedField.one_mul]

theorem fsix_eq_fthree_mul_ftwo : (fsix : F) = fthree *ᶠ ftwo := by
  unfold fsix; rw [OrderedField.mul_comm, ftwo_mul]

theorem fnat_one : (fnat 1 : F) = O1 := by
  dsimp [fnat]; exact OrderedField.zero_add O1

theorem fnat_two : (fnat 2 : F) = ftwo := by
  dsimp [fnat]; rw [OrderedField.zero_add]; rfl

theorem fnat_three : (fnat 3 : F) = fthree := by
  dsimp [fnat]; rw [OrderedField.zero_add]; rfl

theorem sq_add (x y : F) : (x +ᶠ y) *ᶠ (x +ᶠ y) = x *ᶠ x +ᶠ ftwo *ᶠ (x *ᶠ y) +ᶠ y *ᶠ y := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm y x, ftwo_mul,
      OrderedField.add_assoc (x *ᶠ x), ← OrderedField.add_assoc (x *ᶠ y) (x *ᶠ y),
      ← OrderedField.add_assoc (x *ᶠ x)]

theorem diff_sq (x y : F) : (x -ᶠ y) *ᶠ (x +ᶠ y) = x *ᶠ x -ᶠ y *ᶠ y := by
  rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm y x]
  unfold fsub
  rw [neg_add, OrderedField.add_assoc, ← OrderedField.add_assoc (x *ᶠ y) (⁻ᶠ(x *ᶠ y)),
      add_right_neg, OrderedField.zero_add]

theorem mul_sq_distrib (a b : F) : (a *ᶠ b) *ᶠ (a *ᶠ b) = (a *ᶠ a) *ᶠ (b *ᶠ b) := by
  calc (a *ᶠ b) *ᶠ (a *ᶠ b)
      = a *ᶠ (b *ᶠ (a *ᶠ b)) := OrderedField.mul_assoc a b (a *ᶠ b)
    _ = a *ᶠ (a *ᶠ (b *ᶠ b)) := by rw [mul_left_comm b a b]
    _ = (a *ᶠ a) *ᶠ (b *ᶠ b) := (OrderedField.mul_assoc a a (b *ᶠ b)).symm

theorem le_of_lt {a b : F} (h : a <ᶠ b) : a ≤ᶠ b :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.1

theorem not_le_of_lt {a b : F} (h : a <ᶠ b) : ¬ b ≤ᶠ a :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.2

theorem lt_irrefl (a : F) : ¬ a <ᶠ a := fun h => not_le_of_lt h (OrderedField.le_refl a)

theorem ne_of_lt {a b : F} (h : a <ᶠ b) : a ≠ b := fun heq => by
  subst heq; exact lt_irrefl a h

theorem lt_of_le_of_lt {a b c : F} (h1 : a ≤ᶠ b) (h2 : b <ᶠ c) : a <ᶠ c := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.le_trans a b c h1 (le_of_lt h2), ?_⟩
  intro hca; exact not_le_of_lt h2 (OrderedField.le_trans c a b hca h1)

theorem lt_of_lt_of_le {a b c : F} (h1 : a <ᶠ b) (h2 : b ≤ᶠ c) : a <ᶠ c := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.le_trans a b c (le_of_lt h1) h2, ?_⟩
  intro hca; exact not_le_of_lt h1 (OrderedField.le_trans b c a h2 hca)

theorem lt_trans {a b c : F} (h1 : a <ᶠ b) (h2 : b <ᶠ c) : a <ᶠ c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem add_le_add_right {a b : F} (h : a ≤ᶠ b) (c : F) : a +ᶠ c ≤ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left a b c h

theorem add_le_add {a b c d : F} (h1 : a ≤ᶠ b) (h2 : c ≤ᶠ d) : a +ᶠ c ≤ᶠ b +ᶠ d :=
  OrderedField.le_trans _ _ _ (add_le_add_right h1 c) (OrderedField.add_le_add_left c d b h2)

theorem add_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 ≤ᶠ a +ᶠ b := by
  have h := add_le_add ha hb
  rwa [add_zero] at h

theorem add_lt_add_left {a b : F} (h : a <ᶠ b) (c : F) : c +ᶠ a <ᶠ c +ᶠ b := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.add_le_add_left a b c (le_of_lt h), ?_⟩
  intro hle
  have h1 := OrderedField.add_le_add_left (c +ᶠ b) (c +ᶠ a) (⁻ᶠc) hle
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
      OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at h1
  exact not_le_of_lt h h1

theorem add_lt_add_right {a b : F} (h : a <ᶠ b) (c : F) : a +ᶠ c <ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left h c

theorem add_lt_add {a b c d : F} (h1 : a <ᶠ b) (h2 : c <ᶠ d) : a +ᶠ c <ᶠ b +ᶠ d :=
  lt_trans (add_lt_add_right h1 c) (add_lt_add_left h2 b)

theorem add_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := add_lt_add_left hb a
  rw [add_zero] at h
  exact lt_trans ha h

theorem add_pos_of_pos_of_nonneg {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := OrderedField.add_le_add_left Z0 b a hb
  rw [add_zero] at h
  exact lt_of_lt_of_le ha h

theorem add_pos_of_nonneg_of_pos {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  rw [OrderedField.add_comm]; exact add_pos_of_pos_of_nonneg hb ha

theorem sub_pos_of_lt {a b : F} (h : b <ᶠ a) : Z0 <ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_lt_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

theorem sub_nonneg_of_le {a b : F} (h : b ≤ᶠ a) : Z0 ≤ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_le_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

theorem lt_of_sub_pos {a b : F} (h : Z0 <ᶠ a -ᶠ b) : b <ᶠ a := by
  have h1 := add_lt_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

theorem le_of_sub_nonneg {a b : F} (h : Z0 ≤ᶠ a -ᶠ b) : b ≤ᶠ a := by
  have h1 := add_le_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

theorem neg_pos_of_neg {a : F} (ha : a <ᶠ Z0) : Z0 <ᶠ ⁻ᶠa := by
  have h := sub_pos_of_lt ha; rwa [zero_sub] at h

theorem neg_nonneg_of_nonpos {a : F} (ha : a ≤ᶠ Z0) : Z0 ≤ᶠ ⁻ᶠa := by
  have h := sub_nonneg_of_le ha; rwa [zero_sub] at h

theorem neg_lt_zero_of_pos {a : F} (ha : Z0 <ᶠ a) : ⁻ᶠa <ᶠ Z0 := by
  apply lt_of_sub_pos; rw [zero_sub, neg_neg]; exact ha

theorem mul_lt_mul_of_pos_left {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : c *ᶠ a <ᶠ c *ᶠ b := by
  apply lt_of_sub_pos
  rw [← left_distrib_sub]
  exact OrderedField.mul_pos c (b -ᶠ a) hc (sub_pos_of_lt h)

theorem mul_lt_mul_of_pos_right {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : a *ᶠ c <ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : c *ᶠ a ≤ᶠ c *ᶠ b := by
  apply le_of_sub_nonneg
  rw [← left_distrib_sub]
  exact OrderedField.mul_nonneg c (b -ᶠ a) hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : a *ᶠ c ≤ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem sq_nonneg (a : F) : Z0 ≤ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · exact OrderedField.mul_nonneg a a h h
  · have hneg : Z0 ≤ᶠ ⁻ᶠa := neg_nonneg_of_nonpos h
    have hmul := OrderedField.mul_nonneg (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hmul; exact hmul

theorem sq_pos_of_ne_zero {a : F} (ha : a ≠ Z0) : Z0 <ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · have hpos : Z0 <ᶠ a := by
      rw [OrderedField.lt_iff_le_not_le]
      exact ⟨h, fun hle => ha (OrderedField.le_antisymm a Z0 hle h)⟩
    exact OrderedField.mul_pos a a hpos hpos
  · have hlt : a <ᶠ Z0 := by
      rw [OrderedField.lt_iff_le_not_le]
      exact ⟨h, fun hle => ha (OrderedField.le_antisymm a Z0 h hle)⟩
    have hneg : Z0 <ᶠ ⁻ᶠa := neg_pos_of_neg hlt
    have hp := OrderedField.mul_pos (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hp; exact hp

theorem zero_lt_one : (Z0 : F) <ᶠ O1 := by
  have hle : (Z0 : F) ≤ᶠ O1 := by have hsq := sq_nonneg (O1 : F); rw [mul_one] at hsq; exact hsq
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨hle, fun h10 => OrderedField.zero_ne_one (OrderedField.le_antisymm Z0 O1 hle h10)⟩

theorem ftwo_pos : (Z0 : F) <ᶠ ftwo := add_pos zero_lt_one zero_lt_one
theorem fthree_pos : (Z0 : F) <ᶠ fthree := add_pos ftwo_pos zero_lt_one
theorem fsix_pos : (Z0 : F) <ᶠ fsix := add_pos fthree_pos fthree_pos

theorem fnat_pos_of_pos : ∀ {n : Nat}, 0 < n → (Z0 : F) <ᶠ fnat n
  | 0, h => False.elim (Nat.lt_irrefl 0 h)
  | 1, _ => by dsimp [fnat]; rw [OrderedField.zero_add]; exact zero_lt_one
  | k + 2, _ => by
    dsimp [fnat]
    exact add_pos (fnat_pos_of_pos (Nat.zero_lt_succ k)) zero_lt_one

theorem fnat_lt_succ (n : Nat) : (fnat n : F) <ᶠ fnat (n + 1) := by
  dsimp [fnat]
  have h := add_lt_add_left (zero_lt_one (F := F)) (fnat n)
  rwa [add_zero] at h

theorem mul_left_cancel {a b c : F} (ha : a ≠ Z0) (h : a *ᶠ b = a *ᶠ c) : b = c := by
  have h1 := congrArg (OrderedField.inv a *ᶠ ·) h
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      OrderedField.mul_comm (OrderedField.inv a) a,
      OrderedField.mul_inv_cancel a ha, OrderedField.one_mul, OrderedField.one_mul] at h1
  exact h1

theorem mul_right_cancel {a b c : F} (hc : c ≠ Z0) (h : a *ᶠ c = b *ᶠ c) : a = b := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c] at h
  exact mul_left_cancel hc h

theorem mul_ne_zero {a b : F} (ha : a ≠ Z0) (hb : b ≠ Z0) : a *ᶠ b ≠ Z0 := by
  intro h0
  have h1 : a *ᶠ b = a *ᶠ Z0 := by rw [mul_zero]; exact h0
  exact hb (mul_left_cancel ha h1)

theorem inv_pos {a : F} (ha : Z0 <ᶠ a) : Z0 <ᶠ OrderedField.inv a := by
  rcases OrderedField.le_total (OrderedField.inv a) Z0 with hle | hge
  · have hmul : a *ᶠ OrderedField.inv a ≤ᶠ a *ᶠ Z0 :=
      mul_le_mul_of_nonneg_left hle (le_of_lt ha)
    rw [OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, mul_zero] at hmul
    exact False.elim (not_le_of_lt zero_lt_one hmul)
  · rw [OrderedField.lt_iff_le_not_le]
    refine ⟨hge, fun hz => ?_⟩
    have heq : OrderedField.inv a = Z0 := OrderedField.le_antisymm _ _ hz hge
    have h1 := OrderedField.mul_inv_cancel a (ne_of_lt ha).symm
    rw [heq, mul_zero] at h1; exact OrderedField.zero_ne_one h1

theorem pos_of_mul_pos_right {a b : F} (ha : Z0 <ᶠ a) (hab : Z0 <ᶠ a *ᶠ b) : Z0 <ᶠ b := by
  have h := mul_lt_mul_of_pos_left hab (inv_pos ha)
  rw [mul_zero, ← OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv a) a,
      OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, OrderedField.one_mul] at h
  exact h

theorem pos_of_mul_pos_left {a b : F} (hb : Z0 <ᶠ b) (hab : Z0 <ᶠ a *ᶠ b) : Z0 <ᶠ a := by
  rw [OrderedField.mul_comm] at hab
  exact pos_of_mul_pos_right hb hab

theorem div_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a /ᶠ b :=
  OrderedField.mul_pos a (OrderedField.inv b) ha (inv_pos hb)

theorem div_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 ≤ᶠ a /ᶠ b :=
  OrderedField.mul_nonneg a (OrderedField.inv b) ha (le_of_lt (inv_pos hb))

theorem zero_div (b : F) : Z0 /ᶠ b = Z0 := by
  unfold fdiv; exact zero_mul _

theorem div_self {a : F} (ha : a ≠ Z0) : a /ᶠ a = O1 := OrderedField.mul_inv_cancel a ha

theorem div_mul_cancel {a b : F} (hb : b ≠ Z0) : (a /ᶠ b) *ᶠ b = a := by
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) b,
      OrderedField.mul_inv_cancel b hb, mul_one]

theorem mul_div_cancel {a b : F} (hb : b ≠ Z0) : b *ᶠ (a /ᶠ b) = a := by
  rw [OrderedField.mul_comm, div_mul_cancel hb]

theorem div_mul_eq_mul_div (a b c : F) : (a /ᶠ b) *ᶠ c = (a *ᶠ c) /ᶠ b := by
  unfold fdiv; exact mul_right_comm a (OrderedField.inv b) c

theorem mul_div_assoc (a b c : F) : a *ᶠ (b /ᶠ c) = (a *ᶠ b) /ᶠ c := by
  unfold fdiv; exact (OrderedField.mul_assoc a b (OrderedField.inv c)).symm

theorem div_add_div_same (a b c : F) : a /ᶠ c +ᶠ b /ᶠ c = (a +ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib a b (OrderedField.inv c)).symm

theorem div_sub_div_same (a b c : F) : a /ᶠ c -ᶠ b /ᶠ c = (a -ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib_sub a b (OrderedField.inv c)).symm

theorem mul_div_mul_left {a b c : F} (hc : c ≠ Z0) (hb : b ≠ Z0) :
    (c *ᶠ a) /ᶠ (c *ᶠ b) = a /ᶠ b := by
  apply mul_right_cancel (mul_ne_zero hc hb)
  rw [div_mul_cancel (mul_ne_zero hc hb), OrderedField.mul_comm c b, ← OrderedField.mul_assoc,
      div_mul_cancel hb, OrderedField.mul_comm]

theorem div_sub_div {a b c d : F} (hb : b ≠ Z0) (hd : d ≠ Z0) :
    a /ᶠ b -ᶠ c /ᶠ d = (a *ᶠ d -ᶠ c *ᶠ b) /ᶠ (b *ᶠ d) := by
  apply mul_right_cancel (mul_ne_zero hb hd)
  rw [right_distrib_sub, div_mul_cancel (mul_ne_zero hb hd)]
  have h1 : (a /ᶠ b) *ᶠ (b *ᶠ d) = a *ᶠ d := by
    rw [← OrderedField.mul_assoc, div_mul_cancel hb]
  have h2 : (c /ᶠ d) *ᶠ (b *ᶠ d) = c *ᶠ b := by
    rw [OrderedField.mul_comm b d, ← OrderedField.mul_assoc, div_mul_cancel hd]
  rw [h1, h2]

theorem div_le_one_of_le {a b : F} (hb : Z0 <ᶠ b) (hab : a ≤ᶠ b) : a /ᶠ b ≤ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_le_mul_of_nonneg_right hab (le_of_lt (inv_pos hb))
  rwa [OrderedField.mul_inv_cancel b hbn] at h

theorem div_lt_one_of_lt {a b : F} (hb : Z0 <ᶠ b) (hab : a <ᶠ b) : a /ᶠ b <ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_lt_mul_of_pos_right hab (inv_pos hb)
  rwa [OrderedField.mul_inv_cancel b hbn] at h

theorem div_lt_div_of_pos_left_denom {a d1 d2 : F}
    (ha : Z0 <ᶠ a) (hd1 : Z0 <ᶠ d1) (h12 : d1 <ᶠ d2) :
    a /ᶠ d2 <ᶠ a /ᶠ d1 := by
  have hd2 : Z0 <ᶠ d2 := lt_trans hd1 h12
  apply lt_of_sub_pos
  rw [div_sub_div (ne_of_lt hd1).symm (ne_of_lt hd2).symm, ← left_distrib_sub]
  exact div_pos (OrderedField.mul_pos a (d2 -ᶠ d1) ha (sub_pos_of_lt h12))
                (OrderedField.mul_pos d1 d2 hd1 hd2)

theorem div_le_div_of_pos_left_denom {a d1 d2 : F}
    (ha : Z0 ≤ᶠ a) (hd1 : Z0 <ᶠ d1) (h12 : d1 ≤ᶠ d2) :
    a /ᶠ d2 ≤ᶠ a /ᶠ d1 := by
  have hd2 : Z0 <ᶠ d2 := lt_of_lt_of_le hd1 h12
  apply le_of_sub_nonneg
  rw [div_sub_div (ne_of_lt hd1).symm (ne_of_lt hd2).symm, ← left_distrib_sub]
  exact div_nonneg (OrderedField.mul_nonneg a (d2 -ᶠ d1) ha (sub_nonneg_of_le h12))
                   (OrderedField.mul_pos d1 d2 hd1 hd2)

-- Lattice helper lemmas
theorem fmax_eq_right {a b : F} (h : a ≤ᶠ b) : fmax a b = b := by
  unfold fmax; simp only [h, ↓reduceIte]

theorem fmax_eq_left {a b : F} (h : b ≤ᶠ a) : fmax a b = a := by
  unfold fmax
  by_cases h1 : a ≤ᶠ b
  · simp only [h1, ↓reduceIte]; exact OrderedField.le_antisymm b a h h1
  · simp only [h1, ↓reduceIte]

theorem fmin_eq_left {a b : F} (h : a ≤ᶠ b) : fmin a b = a := by
  unfold fmin; simp only [h, ↓reduceIte]

theorem fmin_eq_right {a b : F} (h : b ≤ᶠ a) : fmin a b = b := by
  unfold fmin
  by_cases h1 : a ≤ᶠ b
  · simp only [h1, ↓reduceIte]; exact OrderedField.le_antisymm a b h1 h
  · simp only [h1, ↓reduceIte]

theorem fpos_eq_self {a : F} (ha : Z0 ≤ᶠ a) : fpos a = a := fmax_eq_right ha

theorem fpos_nonneg (a : F) : Z0 ≤ᶠ fpos a := by
  unfold fpos fmax
  by_cases h : Z0 ≤ᶠ a
  · simp only [h, ↓reduceIte]
  · simp only [h, ↓reduceIte]; exact OrderedField.le_refl Z0

theorem half_sub_self (a : F) : a -ᶠ a /ᶠ ftwo = a /ᶠ ftwo := by
  have h2n : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
  apply mul_right_cancel h2n
  rw [right_distrib_sub, div_mul_cancel h2n, OrderedField.mul_comm a ftwo, ftwo_mul, add_sub_cancel]

-- =========================================================================
-- THEOREM 16a: Over-Sharpening & Truncated-Horizon Premature-Exit Cliff
--              (Boundary Law #19)
-- =========================================================================

def exitPressure (beta_tgt beta0 w_ctrl w0 r_tr k_beta k_c k_op : F) : F :=
  k_beta *ᶠ (beta_tgt -ᶠ beta0) +ᶠ k_c *ᶠ (w_ctrl -ᶠ w0) +ᶠ k_op *ᶠ r_tr

def shortAcc (a1 g1 delta : F) : F :=
  a1 +ᶠ g1 *ᶠ delta

def prematureLoss (c2 L_tr L_ev delta : F) : F :=
  c2 *ᶠ ((L_ev -ᶠ L_tr) *ᶠ delta)

def longAcc (a2 c2 L_tr L_ev delta : F) : F :=
  a2 -ᶠ prematureLoss c2 L_tr L_ev delta

def contMargin (m0 c2 L_tr L_ev delta : F) : F :=
  m0 -ᶠ prematureLoss c2 L_tr L_ev delta

def pooledAcc (p1 p2 a1 a2 g1 c2 L_tr L_ev delta : F) : F :=
  p1 *ᶠ shortAcc a1 g1 delta +ᶠ p2 *ᶠ longAcc a2 c2 L_tr L_ev delta

theorem theorem16a_truncated_horizon_premature_exit_cliff
    (p1 p2 a1 a2 g1 m0 c2 L_tr L_ev delta1 delta2 : F)
    (hg1 : Z0 ≤ᶠ g1) (hm0 : Z0 <ᶠ m0) (hc2 : Z0 <ᶠ c2)
    (hL : L_tr <ᶠ L_ev) (hd12 : delta1 <ᶠ delta2) :
    let gap := L_ev -ᶠ L_tr
    let delta_crit := m0 /ᶠ (c2 *ᶠ gap)
    -- (1) Short-horizon tasks (L < L_tr) remain non-degraded, and strictly improve iff g1 > 0
    (shortAcc a1 g1 delta1 ≤ᶠ shortAcc a1 g1 delta2 ∧
     (shortAcc a1 g1 delta1 <ᶠ shortAcc a1 g1 delta2 ↔ Z0 <ᶠ g1)) ∧
    -- (2) Monotonic premature-termination loss amplification on [L_tr, L_ev)
    (prematureLoss c2 L_tr L_ev delta2 -ᶠ prematureLoss c2 L_tr L_ev delta1 =
       (c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) ∧
     prematureLoss c2 L_tr L_ev delta1 <ᶠ prematureLoss c2 L_tr L_ev delta2 ∧
     longAcc a2 c2 L_tr L_ev delta2 <ᶠ longAcc a2 c2 L_tr L_ev delta1 ∧
     contMargin m0 c2 L_tr L_ev delta2 <ᶠ contMargin m0 c2 L_tr L_ev delta1) ∧
    -- (3) Exact critical cliff threshold Delta* > 0: continuation margin turns negative iff Delta > Delta*
    (Z0 <ᶠ delta_crit ∧
     (∀ delta : F, contMargin m0 c2 L_tr L_ev delta <ᶠ Z0 ↔ delta_crit <ᶠ delta) ∧
     -- Widening the horizon gap strictly lowers the cliff threshold Delta*
     (∀ L_ev' : F, L_ev <ᶠ L_ev' →
       m0 /ᶠ (c2 *ᶠ (L_ev' -ᶠ L_tr)) <ᶠ delta_crit)) ∧
    -- (4) Exact short-vs-long divergence widening identity (> 0)
    ((shortAcc a1 g1 delta2 -ᶠ longAcc a2 c2 L_tr L_ev delta2) -ᶠ
     (shortAcc a1 g1 delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta1) =
       (g1 +ᶠ c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) ∧
     Z0 <ᶠ (g1 +ᶠ c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1)) ∧
    -- (5) Exact pooled two-segment accuracy inversion iff
    (pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta2 -ᶠ
       pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta1 =
         (p1 *ᶠ g1 -ᶠ p2 *ᶠ (c2 *ᶠ gap)) *ᶠ (delta2 -ᶠ delta1) ∧
     (pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta2 <ᶠ
        pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta1 ↔
      p1 *ᶠ g1 <ᶠ p2 *ᶠ (c2 *ᶠ gap))) := by
  intro gap delta_crit
  have hgap_pos : Z0 <ᶠ gap := sub_pos_of_lt hL
  have hdd_pos : Z0 <ᶠ delta2 -ᶠ delta1 := sub_pos_of_lt hd12
  have hslope_pos : Z0 <ᶠ c2 *ᶠ gap := OrderedField.mul_pos c2 gap hc2 hgap_pos
  have hslope_ne : c2 *ᶠ gap ≠ Z0 := (ne_of_lt hslope_pos).symm
  -- (1) Short-horizon
  have hshort_diff : shortAcc a1 g1 delta2 -ᶠ shortAcc a1 g1 delta1 = g1 *ᶠ (delta2 -ᶠ delta1) := by
    unfold shortAcc; rw [add_sub_add_left_cancel, ← left_distrib_sub]
  have hshort_le : shortAcc a1 g1 delta1 ≤ᶠ shortAcc a1 g1 delta2 := by
    apply le_of_sub_nonneg; rw [hshort_diff]
    exact OrderedField.mul_nonneg g1 _ hg1 (le_of_lt hdd_pos)
  have hshort_iff : shortAcc a1 g1 delta1 <ᶠ shortAcc a1 g1 delta2 ↔ Z0 <ᶠ g1 := by
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hshort_diff] at hsp
      exact pos_of_mul_pos_left hdd_pos hsp
    · intro hgpos
      apply lt_of_sub_pos; rw [hshort_diff]
      exact OrderedField.mul_pos g1 _ hgpos hdd_pos
  -- (2) Premature-exit loss & long accuracy
  have hprem_diff : prematureLoss c2 L_tr L_ev delta2 -ᶠ prematureLoss c2 L_tr L_ev delta1 =
      (c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) := by
    unfold prematureLoss
    rw [← OrderedField.mul_assoc c2 gap delta2, ← OrderedField.mul_assoc c2 gap delta1,
        ← left_distrib_sub]
  have hprem_lt : prematureLoss c2 L_tr L_ev delta1 <ᶠ prematureLoss c2 L_tr L_ev delta2 := by
    apply lt_of_sub_pos; rw [hprem_diff]
    exact OrderedField.mul_pos _ _ hslope_pos hdd_pos
  have hlong_lt : longAcc a2 c2 L_tr L_ev delta2 <ᶠ longAcc a2 c2 L_tr L_ev delta1 := by
    apply lt_of_sub_pos; unfold longAcc; rw [sub_sub_sub_cancel]
    exact sub_pos_of_lt hprem_lt
  have hmarg_lt : contMargin m0 c2 L_tr L_ev delta2 <ᶠ contMargin m0 c2 L_tr L_ev delta1 := by
    apply lt_of_sub_pos; unfold contMargin; rw [sub_sub_sub_cancel]
    exact sub_pos_of_lt hprem_lt
  -- (3) Critical threshold Delta*
  have hcrit_pos : Z0 <ᶠ delta_crit := div_pos hm0 hslope_pos
  have hcrit_iff : ∀ delta : F, contMargin m0 c2 L_tr L_ev delta <ᶠ Z0 ↔ delta_crit <ᶠ delta := by
    intro delta
    have heq : Z0 -ᶠ contMargin m0 c2 L_tr L_ev delta =
        (c2 *ᶠ gap) *ᶠ (delta -ᶠ delta_crit) := by
      unfold contMargin prematureLoss
      rw [zero_sub, neg_sub, ← OrderedField.mul_assoc c2 gap delta,
          left_distrib_sub (c2 *ᶠ gap) delta delta_crit, mul_div_cancel hslope_ne]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [heq] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_right hslope_pos hsp)
    · intro hlt
      apply lt_of_sub_pos; rw [heq]
      exact OrderedField.mul_pos _ _ hslope_pos (sub_pos_of_lt hlt)
  have hcrit_shrink : ∀ L_ev' : F, L_ev <ᶠ L_ev' →
      m0 /ᶠ (c2 *ᶠ (L_ev' -ᶠ L_tr)) <ᶠ delta_crit := by
    intro L_ev' hLe'
    have hgap_lt : gap <ᶠ L_ev' -ᶠ L_tr := by
      dsimp only [gap]; unfold fsub; exact add_lt_add_right hLe' (⁻ᶠ L_tr)
    exact div_lt_div_of_pos_left_denom hm0 hslope_pos (mul_lt_mul_of_pos_left hgap_lt hc2)
  -- (4) Short-vs-long divergence widening
  have hdiv_eq : (shortAcc a1 g1 delta2 -ᶠ longAcc a2 c2 L_tr L_ev delta2) -ᶠ
      (shortAcc a1 g1 delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta1) =
        (g1 +ᶠ c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) := by
    have hre : (shortAcc a1 g1 delta2 -ᶠ longAcc a2 c2 L_tr L_ev delta2) -ᶠ
        (shortAcc a1 g1 delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta1) =
        (shortAcc a1 g1 delta2 -ᶠ shortAcc a1 g1 delta1) +ᶠ
        (longAcc a2 c2 L_tr L_ev delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta2) := by
      unfold fsub
      rw [neg_add, neg_neg, OrderedField.add_assoc,
          add_left_comm (⁻ᶠ longAcc a2 c2 L_tr L_ev delta2) (⁻ᶠ shortAcc a1 g1 delta1),
          ← OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ longAcc a2 c2 L_tr L_ev delta2)]
    rw [hre, hshort_diff]
    have hldiff : longAcc a2 c2 L_tr L_ev delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta2 =
        (c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) := by
      unfold longAcc; rw [sub_sub_sub_cancel, hprem_diff]
    rw [hldiff, ← right_distrib]
  have hdiv_pos : Z0 <ᶠ (g1 +ᶠ c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) :=
    OrderedField.mul_pos _ _ (add_pos_of_nonneg_of_pos hg1 hslope_pos) hdd_pos
  -- (5) Pooled accuracy inversion
  have hpool_diff : pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta2 -ᶠ
      pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta1 =
        (p1 *ᶠ g1 -ᶠ p2 *ᶠ (c2 *ᶠ gap)) *ᶠ (delta2 -ᶠ delta1) := by
    unfold pooledAcc
    have hre : (p1 *ᶠ shortAcc a1 g1 delta2 +ᶠ p2 *ᶠ longAcc a2 c2 L_tr L_ev delta2) -ᶠ
        (p1 *ᶠ shortAcc a1 g1 delta1 +ᶠ p2 *ᶠ longAcc a2 c2 L_tr L_ev delta1) =
        p1 *ᶠ (shortAcc a1 g1 delta2 -ᶠ shortAcc a1 g1 delta1) -ᶠ
        p2 *ᶠ (longAcc a2 c2 L_tr L_ev delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta2) := by
      rw [left_distrib_sub, left_distrib_sub]
      unfold fsub
      rw [neg_add, neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ (p2 *ᶠ longAcc a2 c2 L_tr L_ev delta1)),
          OrderedField.add_assoc, add_left_comm (p2 *ᶠ longAcc a2 c2 L_tr L_ev delta2) (⁻ᶠ (p1 *ᶠ shortAcc a1 g1 delta1)),
          ← OrderedField.add_assoc]
    have hldiff : longAcc a2 c2 L_tr L_ev delta1 -ᶠ longAcc a2 c2 L_tr L_ev delta2 =
        (c2 *ᶠ gap) *ᶠ (delta2 -ᶠ delta1) := by
      unfold longAcc; rw [sub_sub_sub_cancel, hprem_diff]
    rw [hre, hshort_diff, hldiff,
        ← OrderedField.mul_assoc p1 g1, ← OrderedField.mul_assoc p2 (c2 *ᶠ gap),
        ← right_distrib_sub]
  have hpool_iff : pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta2 <ᶠ
      pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta1 ↔
      p1 *ᶠ g1 <ᶠ p2 *ᶠ (c2 *ᶠ gap) := by
    have hrev : pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta1 -ᶠ
        pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta2 =
        (p2 *ᶠ (c2 *ᶠ gap) -ᶠ p1 *ᶠ g1) *ᶠ (delta2 -ᶠ delta1) := by
      rw [← neg_sub (pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev delta2),
          hpool_diff, ← neg_mul, neg_sub]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hrev] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_left hdd_pos hsp)
    · intro hlt
      apply lt_of_sub_pos; rw [hrev]
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt hlt) hdd_pos
  exact ⟨⟨hshort_le, hshort_iff⟩, ⟨hprem_diff, hprem_lt, hlong_lt, hmarg_lt⟩,
         ⟨hcrit_pos, hcrit_iff, hcrit_shrink⟩, ⟨hdiv_eq, hdiv_pos⟩,
         ⟨hpool_diff, hpool_iff⟩⟩

theorem theorem16a_oversharpening_exit_pressure
    (beta_tgt beta0 w_ctrl w0 r_tr k_beta k_c k_op a1 a2 g1 c2 L_tr L_ev : F)
    (hkb : Z0 <ᶠ k_beta) (hkc : Z0 <ᶠ k_c) (hkop : Z0 <ᶠ k_op)
    (hbeta : beta0 <ᶠ beta_tgt) (hw : w0 <ᶠ w_ctrl) (hr : Z0 <ᶠ r_tr)
    (hg1 : Z0 ≤ᶠ g1) (hc2 : Z0 <ᶠ c2) (hL : L_tr <ᶠ L_ev) :
    let d_exit := exitPressure beta_tgt beta0 w_ctrl w0 r_tr k_beta k_c k_op
    Z0 <ᶠ d_exit ∧
    shortAcc a1 g1 Z0 ≤ᶠ shortAcc a1 g1 d_exit ∧
    Z0 <ᶠ prematureLoss c2 L_tr L_ev d_exit ∧
    longAcc a2 c2 L_tr L_ev d_exit <ᶠ longAcc a2 c2 L_tr L_ev Z0 := by
  intro d_exit
  have hd_pos : Z0 <ᶠ d_exit := by
    dsimp only [d_exit, exitPressure]
    exact add_pos (add_pos (OrderedField.mul_pos _ _ hkb (sub_pos_of_lt hbeta))
                           (OrderedField.mul_pos _ _ hkc (sub_pos_of_lt hw)))
                  (OrderedField.mul_pos _ _ hkop hr)
  have hmain := theorem16a_truncated_horizon_premature_exit_cliff
    O1 O1 a1 a2 g1 O1 c2 L_tr L_ev Z0 d_exit
    hg1 zero_lt_one hc2 hL hd_pos
  have hprem0 : prematureLoss c2 L_tr L_ev Z0 = Z0 := by
    unfold prematureLoss; rw [mul_zero, mul_zero]
  have hprem_pos : Z0 <ᶠ prematureLoss c2 L_tr L_ev d_exit := by
    have hlt := hmain.2.1.2.1; rwa [hprem0] at hlt
  exact ⟨hd_pos, hmain.1.1, hprem_pos, hmain.2.1.2.2.1⟩

-- =========================================================================
-- THEOREM 16b: Bounded-Divergence Extreme-Tail Saturation &
--              Stage-2 KV Leverage (Boundary Law #20)
-- =========================================================================

open Classical in
noncomputable def huberPenalty (delta u : F) : F :=
  if u ≤ᶠ delta then (u *ᶠ u) /ᶠ ftwo else delta *ᶠ (u -ᶠ delta /ᶠ ftwo)

noncomputable def huberSlope (delta u : F) : F := fmin u delta

noncomputable def cappedDiv (M x : F) : F := fmin x M

noncomputable def huberExcessLoss (lam delta tau0 y : F) : F :=
  lam *ᶠ huberPenalty delta (fpos (y -ᶠ tau0))

def secantForce (f : F → F) (x1 x2 : F) : F :=
  (f x2 -ᶠ f x1) /ᶠ (x2 -ᶠ x1)

theorem huberPenalty_eq_linear {delta u : F} (h : delta ≤ᶠ u) :
    huberPenalty delta u = delta *ᶠ (u -ᶠ delta /ᶠ ftwo) := by
  unfold huberPenalty
  by_cases hle : u ≤ᶠ delta
  · simp only [hle, ↓reduceIte]
    have heq : u = delta := OrderedField.le_antisymm u delta hle h
    rw [heq, half_sub_self, mul_div_assoc]
  · simp only [hle, ↓reduceIte]

theorem huberPenalty_linear_diff {delta u1 u2 : F}
    (h1 : delta ≤ᶠ u1) (h2 : delta ≤ᶠ u2) :
    huberPenalty delta u2 -ᶠ huberPenalty delta u1 = delta *ᶠ (u2 -ᶠ u1) := by
  rw [huberPenalty_eq_linear h2, huberPenalty_eq_linear h1,
      ← left_distrib_sub, sub_sub_sub_right]

theorem huberPenalty_strict_mono {delta u1 u2 : F}
    (hd : Z0 <ᶠ delta) (hu1 : Z0 ≤ᶠ u1) (h12 : u1 <ᶠ u2) :
    huberPenalty delta u1 <ᶠ huberPenalty delta u2 := by
  have hquad : ∀ a b : F, Z0 ≤ᶠ a → a <ᶠ b → b ≤ᶠ delta →
      huberPenalty delta a <ᶠ huberPenalty delta b := by
    intro a b ha hab hbd
    have had : a ≤ᶠ delta := OrderedField.le_trans a b delta (le_of_lt hab) hbd
    unfold huberPenalty
    simp only [had, hbd, ↓reduceIte]
    apply lt_of_sub_pos
    rw [div_sub_div_same, ← diff_sq]
    have hb_pos : Z0 <ᶠ b := lt_of_le_of_lt ha hab
    exact div_pos (OrderedField.mul_pos _ _ (sub_pos_of_lt hab) (add_pos_of_pos_of_nonneg hb_pos ha))
                  ftwo_pos
  rcases OrderedField.le_total u2 delta with hu2d | hdu2
  · exact hquad u1 u2 hu1 h12 hu2d
  · rcases OrderedField.le_total delta u1 with hdu1 | hu1d
    · apply lt_of_sub_pos
      rw [huberPenalty_linear_diff hdu1 (OrderedField.le_trans _ _ _ hdu1 (le_of_lt h12))]
      exact OrderedField.mul_pos delta _ hd (sub_pos_of_lt h12)
    · by_cases heq1 : u1 = delta
      · apply lt_of_sub_pos
        rw [heq1, huberPenalty_linear_diff (OrderedField.le_refl delta) hdu2]
        rw [heq1] at h12
        exact OrderedField.mul_pos delta _ hd (sub_pos_of_lt h12)
      · have hu1_lt : u1 <ᶠ delta := by
          rw [OrderedField.lt_iff_le_not_le]
          exact ⟨hu1d, fun hge => heq1 (OrderedField.le_antisymm u1 delta hu1d hge)⟩
        have hstep1 : huberPenalty delta u1 <ᶠ huberPenalty delta delta :=
          hquad u1 delta hu1 hu1_lt (OrderedField.le_refl delta)
        by_cases heq2 : delta = u2
        · rwa [← heq2]
        · have hd_lt : delta <ᶠ u2 := by
            rw [OrderedField.lt_iff_le_not_le]
            exact ⟨hdu2, fun hge => heq2 (OrderedField.le_antisymm delta u2 hdu2 hge)⟩
          have hstep2 : huberPenalty delta delta <ᶠ huberPenalty delta u2 := by
            apply lt_of_sub_pos
            rw [huberPenalty_linear_diff (OrderedField.le_refl delta) hdu2]
            exact OrderedField.mul_pos delta _ hd (sub_pos_of_lt hd_lt)
          exact lt_trans hstep1 hstep2

theorem huberPenalty_lipschitz (delta : F) {u1 u2 : F}
    (h12 : u1 ≤ᶠ u2) :
    huberPenalty delta u2 -ᶠ huberPenalty delta u1 ≤ᶠ delta *ᶠ (u2 -ᶠ u1) := by
  have h2n : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
  have hquad : ∀ a b : F, a ≤ᶠ b → b ≤ᶠ delta →
      huberPenalty delta b -ᶠ huberPenalty delta a ≤ᶠ delta *ᶠ (b -ᶠ a) := by
    intro a b hab hbd
    have had : a ≤ᶠ delta := OrderedField.le_trans a b delta hab hbd
    unfold huberPenalty
    simp only [had, hbd, ↓reduceIte]
    rw [div_sub_div_same, ← diff_sq]
    have hsum : b +ᶠ a ≤ᶠ ftwo *ᶠ delta := by
      rw [ftwo_mul]; exact add_le_add hbd had
    have hmul : (b -ᶠ a) *ᶠ (b +ᶠ a) ≤ᶠ (b -ᶠ a) *ᶠ (ftwo *ᶠ delta) :=
      mul_le_mul_of_nonneg_left hsum (sub_nonneg_of_le hab)
    have hdiv : ((b -ᶠ a) *ᶠ (b +ᶠ a)) /ᶠ ftwo ≤ᶠ ((b -ᶠ a) *ᶠ (ftwo *ᶠ delta)) /ᶠ ftwo :=
      mul_le_mul_of_nonneg_right hmul (le_of_lt (inv_pos ftwo_pos))
    have hrhs : ((b -ᶠ a) *ᶠ (ftwo *ᶠ delta)) /ᶠ ftwo = delta *ᶠ (b -ᶠ a) := by
      apply mul_right_cancel h2n
      rw [div_mul_cancel h2n, OrderedField.mul_comm delta (b -ᶠ a),
          OrderedField.mul_assoc (b -ᶠ a) delta ftwo, OrderedField.mul_comm delta ftwo]
    rwa [hrhs] at hdiv
  rcases OrderedField.le_total u2 delta with hu2d | hdu2
  · exact hquad u1 u2 h12 hu2d
  · rcases OrderedField.le_total delta u1 with hdu1 | hu1d
    · rw [huberPenalty_linear_diff hdu1 (OrderedField.le_trans delta u1 u2 hdu1 h12)]
      exact OrderedField.le_refl _
    · have hpart1 : huberPenalty delta delta -ᶠ huberPenalty delta u1 ≤ᶠ delta *ᶠ (delta -ᶠ u1) :=
        hquad u1 delta hu1d (OrderedField.le_refl delta)
      have hpart2 : huberPenalty delta u2 -ᶠ huberPenalty delta delta = delta *ᶠ (u2 -ᶠ delta) :=
        huberPenalty_linear_diff (OrderedField.le_refl delta) hdu2
      have hsplit : huberPenalty delta u2 -ᶠ huberPenalty delta u1 =
          (huberPenalty delta u2 -ᶠ huberPenalty delta delta) +ᶠ
          (huberPenalty delta delta -ᶠ huberPenalty delta u1) := by
        symm; unfold fsub
        rw [OrderedField.add_assoc, ← OrderedField.add_assoc (⁻ᶠ huberPenalty delta delta),
            OrderedField.add_left_neg, OrderedField.zero_add]
      have hrhs : delta *ᶠ (u2 -ᶠ delta) +ᶠ delta *ᶠ (delta -ᶠ u1) = delta *ᶠ (u2 -ᶠ u1) := by
        rw [← OrderedField.left_distrib]
        congr 1
        unfold fsub
        rw [OrderedField.add_assoc, ← OrderedField.add_assoc (⁻ᶠ delta),
            OrderedField.add_left_neg, OrderedField.zero_add]
      rw [hsplit, hpart2, ← hrhs]
      exact OrderedField.add_le_add_left _ _ (delta *ᶠ (u2 -ᶠ delta)) hpart1

theorem theorem16b_bounded_divergence_tail_saturation
    (lam delta tau0 M : F) (D_bdd : F → F)
    (hlam : Z0 <ᶠ lam) (hdelta : Z0 <ᶠ delta) (htauM : tau0 <ᶠ M)
    (hD_ub : ∀ x : F, D_bdd x ≤ᶠ M) :
    -- (1) Bounded-Range Secant Decay Theorem for ANY bounded divergence D_bdd <= M
    --     (covering smooth sub-ceiling 4*JSD < 4 ln 2 as well as capped divergences):
    --     (a) explicit 1/(x2 - x1) secant restoring-force decay bounds, strictly below
    --         Huber-FKL's restoring force lam * delta whenever M - tau0 < x2 - x1;
    --     (b) asymptotic vanishing below any eps > 0 at large separation x2 - x1 > R;
    --     (c) flat-saturation zero-force special case when D_bdd x1 = M and D_bdd x2 = M.
    ((∀ x1 x2 : F, x1 <ᶠ x2 → tau0 ≤ᶠ D_bdd x1 → D_bdd x1 ≤ᶠ D_bdd x2 →
        secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 ≤ᶠ
          (lam *ᶠ delta) *ᶠ ((M -ᶠ D_bdd x1) /ᶠ (x2 -ᶠ x1)) ∧
        (lam *ᶠ delta) *ᶠ ((M -ᶠ D_bdd x1) /ᶠ (x2 -ᶠ x1)) ≤ᶠ
          (lam *ᶠ delta) *ᶠ ((M -ᶠ tau0) /ᶠ (x2 -ᶠ x1)) ∧
        (M -ᶠ tau0 <ᶠ x2 -ᶠ x1 →
          secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 <ᶠ
            lam *ᶠ delta)) ∧
     (∀ eps : F, Z0 <ᶠ eps →
        ∃ R : F, Z0 <ᶠ R ∧
          ∀ x1 x2 : F, tau0 ≤ᶠ D_bdd x1 → D_bdd x1 ≤ᶠ D_bdd x2 → R <ᶠ x2 -ᶠ x1 →
            secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 <ᶠ eps) ∧
     (∀ x1 x2 : F, D_bdd x1 = M → D_bdd x2 = M →
        secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 = Z0)) ∧
    -- (2) Canonical capped divergence min(x, M) satisfies zero restoring force past M
    (∀ x1 x2 : F, M ≤ᶠ x1 → x1 <ᶠ x2 →
      secantForce (fun x => huberExcessLoss lam delta tau0 (cappedDiv M x)) x1 x2 = Z0) ∧
    -- (3) Unbounded Huber-FKL preserves exact strictly positive restoring slope delta > 0
    --     (weighted slope lam * delta > 0) for ALL x1, x2 >= tau0 + delta
    (∀ x1 x2 : F, tau0 +ᶠ delta ≤ᶠ x1 → x1 <ᶠ x2 →
      huberExcessLoss lam delta tau0 x2 -ᶠ huberExcessLoss lam delta tau0 x1 =
        (lam *ᶠ delta) *ᶠ (x2 -ᶠ x1) ∧
      secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 = lam *ᶠ delta ∧
      secantForce (fun x => huberExcessLoss O1 delta tau0 x) x1 x2 = delta ∧
      Z0 <ᶠ secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2) ∧
    -- (4) Instantaneous Huber-FKL slope equals delta > 0 on all x >= tau0 + delta,
    --     and strictly positive secant force holds across the entire active tail tau0 <= x1 < x2
    ((∀ x : F, tau0 +ᶠ delta ≤ᶠ x →
        huberSlope delta (fpos (x -ᶠ tau0)) = delta ∧
        Z0 <ᶠ huberSlope delta (fpos (x -ᶠ tau0))) ∧
     (∀ x1 x2 : F, tau0 ≤ᶠ x1 → x1 <ᶠ x2 →
        Z0 <ᶠ secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2)) := by
  have hld_pos : Z0 <ᶠ lam *ᶠ delta := OrderedField.mul_pos lam delta hlam hdelta
  have hMt_pos : Z0 <ᶠ M -ᶠ tau0 := sub_pos_of_lt htauM
  -- (1a) General bounded-range secant decay
  have hpart1a : ∀ x1 x2 : F, x1 <ᶠ x2 → tau0 ≤ᶠ D_bdd x1 → D_bdd x1 ≤ᶠ D_bdd x2 →
      secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 ≤ᶠ
        (lam *ᶠ delta) *ᶠ ((M -ᶠ D_bdd x1) /ᶠ (x2 -ᶠ x1)) ∧
      (lam *ᶠ delta) *ᶠ ((M -ᶠ D_bdd x1) /ᶠ (x2 -ᶠ x1)) ≤ᶠ
        (lam *ᶠ delta) *ᶠ ((M -ᶠ tau0) /ᶠ (x2 -ᶠ x1)) ∧
      (M -ᶠ tau0 <ᶠ x2 -ᶠ x1 →
        secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 <ᶠ
          lam *ᶠ delta) := by
    intro x1 x2 hx12 hD1_ge hD12
    have hD2_ge : tau0 ≤ᶠ D_bdd x2 := OrderedField.le_trans tau0 (D_bdd x1) (D_bdd x2) hD1_ge hD12
    have hu1_nn : Z0 ≤ᶠ D_bdd x1 -ᶠ tau0 := sub_nonneg_of_le hD1_ge
    have hu2_nn : Z0 ≤ᶠ D_bdd x2 -ᶠ tau0 := sub_nonneg_of_le hD2_ge
    have hu12 : D_bdd x1 -ᶠ tau0 ≤ᶠ D_bdd x2 -ᶠ tau0 := by
      unfold fsub; exact add_le_add_right hD12 (⁻ᶠ tau0)
    have hpen_le : huberPenalty delta (D_bdd x2 -ᶠ tau0) -ᶠ huberPenalty delta (D_bdd x1 -ᶠ tau0) ≤ᶠ
        delta *ᶠ (D_bdd x2 -ᶠ D_bdd x1) := by
      have h := huberPenalty_lipschitz delta hu12
      rwa [sub_sub_sub_right] at h
    have hloss_le : huberExcessLoss lam delta tau0 (D_bdd x2) -ᶠ
        huberExcessLoss lam delta tau0 (D_bdd x1) ≤ᶠ (lam *ᶠ delta) *ᶠ (M -ᶠ D_bdd x1) := by
      unfold huberExcessLoss
      rw [fpos_eq_self hu2_nn, fpos_eq_self hu1_nn, ← left_distrib_sub]
      have hstep1 : lam *ᶠ (huberPenalty delta (D_bdd x2 -ᶠ tau0) -ᶠ
          huberPenalty delta (D_bdd x1 -ᶠ tau0)) ≤ᶠ (lam *ᶠ delta) *ᶠ (D_bdd x2 -ᶠ D_bdd x1) := by
        rw [OrderedField.mul_assoc]
        exact mul_le_mul_of_nonneg_left hpen_le (le_of_lt hlam)
      have hD2_le_M : D_bdd x2 -ᶠ D_bdd x1 ≤ᶠ M -ᶠ D_bdd x1 := by
        unfold fsub; exact add_le_add_right (hD_ub x2) (⁻ᶠ D_bdd x1)
      exact OrderedField.le_trans _ _ _ hstep1
        (mul_le_mul_of_nonneg_left hD2_le_M (le_of_lt hld_pos))
    have hdx_pos : Z0 <ᶠ x2 -ᶠ x1 := sub_pos_of_lt hx12
    have hsec_le1 : secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 ≤ᶠ
        (lam *ᶠ delta) *ᶠ ((M -ᶠ D_bdd x1) /ᶠ (x2 -ᶠ x1)) := by
      unfold secantForce; dsimp only
      rw [mul_div_assoc]
      exact mul_le_mul_of_nonneg_right hloss_le (le_of_lt (inv_pos hdx_pos))
    have hMD1_le : M -ᶠ D_bdd x1 ≤ᶠ M -ᶠ tau0 := by
      apply le_of_sub_nonneg; rw [sub_sub_sub_cancel]; exact hu1_nn
    have hsec_le2 : (lam *ᶠ delta) *ᶠ ((M -ᶠ D_bdd x1) /ᶠ (x2 -ᶠ x1)) ≤ᶠ
        (lam *ᶠ delta) *ᶠ ((M -ᶠ tau0) /ᶠ (x2 -ᶠ x1)) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right hMD1_le (le_of_lt (inv_pos hdx_pos)))
        (le_of_lt hld_pos)
    have hstrict : M -ᶠ tau0 <ᶠ x2 -ᶠ x1 →
        secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 <ᶠ lam *ᶠ delta := by
      intro hsep
      have hfrac_lt : (M -ᶠ tau0) /ᶠ (x2 -ᶠ x1) <ᶠ O1 := div_lt_one_of_lt hdx_pos hsep
      have hbound_lt : (lam *ᶠ delta) *ᶠ ((M -ᶠ tau0) /ᶠ (x2 -ᶠ x1)) <ᶠ lam *ᶠ delta := by
        have hm := mul_lt_mul_of_pos_left hfrac_lt hld_pos
        rwa [mul_one] at hm
      exact lt_of_le_of_lt (OrderedField.le_trans _ _ _ hsec_le1 hsec_le2) hbound_lt
    exact ⟨hsec_le1, hsec_le2, hstrict⟩
  -- (1b) Asymptotic vanishing of bounded-divergence secant force
  have hpart1b : ∀ eps : F, Z0 <ᶠ eps →
      ∃ R : F, Z0 <ᶠ R ∧
        ∀ x1 x2 : F, tau0 ≤ᶠ D_bdd x1 → D_bdd x1 ≤ᶠ D_bdd x2 → R <ᶠ x2 -ᶠ x1 →
          secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 <ᶠ eps := by
    intro eps heps
    let num := (lam *ᶠ delta) *ᶠ (M -ᶠ tau0)
    let R := num /ᶠ eps
    have hnum_pos : Z0 <ᶠ num := OrderedField.mul_pos _ _ hld_pos hMt_pos
    have hR_pos : Z0 <ᶠ R := div_pos hnum_pos heps
    have hR_ne : R ≠ Z0 := (ne_of_lt hR_pos).symm
    have heps_ne : eps ≠ Z0 := (ne_of_lt heps).symm
    refine ⟨R, hR_pos, ?_⟩
    intro x1 x2 hD1_ge hD12 hgtR
    have hdx_pos : Z0 <ᶠ x2 -ᶠ x1 := lt_trans hR_pos hgtR
    have hx12 : x1 <ᶠ x2 := lt_of_sub_pos hdx_pos
    have hb := hpart1a x1 x2 hx12 hD1_ge hD12
    have hle : secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 ≤ᶠ
        num /ᶠ (x2 -ᶠ x1) := by
      have h := OrderedField.le_trans _ _ _ hb.1 hb.2.1
      rwa [mul_div_assoc] at h
    have hlt : num /ᶠ (x2 -ᶠ x1) <ᶠ num /ᶠ R :=
      div_lt_div_of_pos_left_denom hnum_pos hR_pos hgtR
    have hnumR : num /ᶠ R = eps := by
      apply mul_right_cancel hR_ne
      rw [div_mul_cancel hR_ne]
      dsimp only [R]
      exact (mul_div_cancel heps_ne).symm
    rw [hnumR] at hlt
    exact lt_of_le_of_lt hle hlt
  -- (1c) Flat-saturation special case
  have hpart1c : ∀ x1 x2 : F, D_bdd x1 = M → D_bdd x2 = M →
      secantForce (fun x => huberExcessLoss lam delta tau0 (D_bdd x)) x1 x2 = Z0 := by
    intro x1 x2 h1 h2
    unfold secantForce; dsimp only
    rw [h1, h2, sub_self, zero_div]
  -- (2) Canonical cappedDiv
  have hpart2 : ∀ x1 x2 : F, M ≤ᶠ x1 → x1 <ᶠ x2 →
      secantForce (fun x => huberExcessLoss lam delta tau0 (cappedDiv M x)) x1 x2 = Z0 := by
    intro x1 x2 hx1 hx12
    have hx2 : M ≤ᶠ x2 := OrderedField.le_trans M x1 x2 hx1 (le_of_lt hx12)
    unfold secantForce cappedDiv; dsimp only
    rw [fmin_eq_right hx2, fmin_eq_right hx1, sub_self, zero_div]
  -- Helper: fpos (x - tau0) = x - tau0 and delta <= x - tau0 when tau0 + delta <= x
  have hlin_u : ∀ x : F, tau0 +ᶠ delta ≤ᶠ x →
      delta ≤ᶠ x -ᶠ tau0 ∧ fpos (x -ᶠ tau0) = x -ᶠ tau0 := by
    intro x hx
    have h1 : delta ≤ᶠ x -ᶠ tau0 := by
      have hs := sub_nonneg_of_le hx
      rw [sub_add_eq_sub_sub] at hs
      exact le_of_sub_nonneg hs
    have hnn : Z0 ≤ᶠ x -ᶠ tau0 := OrderedField.le_trans Z0 delta _ (le_of_lt hdelta) h1
    exact ⟨h1, fpos_eq_self hnn⟩
  -- (3) Unbounded Huber-FKL linear tail
  have hpart3 : ∀ x1 x2 : F, tau0 +ᶠ delta ≤ᶠ x1 → x1 <ᶠ x2 →
      huberExcessLoss lam delta tau0 x2 -ᶠ huberExcessLoss lam delta tau0 x1 =
        (lam *ᶠ delta) *ᶠ (x2 -ᶠ x1) ∧
      secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 = lam *ᶠ delta ∧
      secantForce (fun x => huberExcessLoss O1 delta tau0 x) x1 x2 = delta ∧
      Z0 <ᶠ secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 := by
    intro x1 x2 hx1 hx12
    have hx2 : tau0 +ᶠ delta ≤ᶠ x2 := OrderedField.le_trans _ x1 x2 hx1 (le_of_lt hx12)
    have hu1 := hlin_u x1 hx1
    have hu2 := hlin_u x2 hx2
    have hdx_pos : Z0 <ᶠ x2 -ᶠ x1 := sub_pos_of_lt hx12
    have hdx_ne : x2 -ᶠ x1 ≠ Z0 := (ne_of_lt hdx_pos).symm
    have hdiff_gen : ∀ w : F,
        huberExcessLoss w delta tau0 x2 -ᶠ huberExcessLoss w delta tau0 x1 =
          (w *ᶠ delta) *ᶠ (x2 -ᶠ x1) := by
      intro w
      unfold huberExcessLoss
      rw [hu2.2, hu1.2, ← left_distrib_sub, huberPenalty_linear_diff hu1.1 hu2.1,
          sub_sub_sub_right, ← OrderedField.mul_assoc]
    have hdiff_lam := hdiff_gen lam
    have hsec_lam : secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 =
        lam *ᶠ delta := by
      unfold secantForce; rw [hdiff_lam]
      apply mul_right_cancel hdx_ne
      rw [div_mul_cancel hdx_ne]
    have hsec_one : secantForce (fun x => huberExcessLoss O1 delta tau0 x) x1 x2 = delta := by
      unfold secantForce; rw [hdiff_gen O1, OrderedField.one_mul]
      apply mul_right_cancel hdx_ne
      rw [div_mul_cancel hdx_ne]
    have hsec_pos : Z0 <ᶠ secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 := by
      rw [hsec_lam]; exact hld_pos
    exact ⟨hdiff_lam, hsec_lam, hsec_one, hsec_pos⟩
  -- (4) Instantaneous slope & global active-tail positivity
  have hpart4a : ∀ x : F, tau0 +ᶠ delta ≤ᶠ x →
      huberSlope delta (fpos (x -ᶠ tau0)) = delta ∧
      Z0 <ᶠ huberSlope delta (fpos (x -ᶠ tau0)) := by
    intro x hx
    have hu := hlin_u x hx
    have heq : huberSlope delta (fpos (x -ᶠ tau0)) = delta := by
      unfold huberSlope; rw [hu.2]; exact fmin_eq_right hu.1
    exact ⟨heq, by rw [heq]; exact hdelta⟩
  have hpart4b : ∀ x1 x2 : F, tau0 ≤ᶠ x1 → x1 <ᶠ x2 →
      Z0 <ᶠ secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 := by
    intro x1 x2 hx1 hx12
    have hx2 : tau0 ≤ᶠ x2 := OrderedField.le_trans tau0 x1 x2 hx1 (le_of_lt hx12)
    have hu1_nn : Z0 ≤ᶠ x1 -ᶠ tau0 := sub_nonneg_of_le hx1
    have hu2_nn : Z0 ≤ᶠ x2 -ᶠ tau0 := sub_nonneg_of_le hx2
    have hu12 : x1 -ᶠ tau0 <ᶠ x2 -ᶠ tau0 := by
      unfold fsub; exact add_lt_add_right hx12 (⁻ᶠ tau0)
    have hpen_lt : huberPenalty delta (x1 -ᶠ tau0) <ᶠ huberPenalty delta (x2 -ᶠ tau0) :=
      huberPenalty_strict_mono hdelta hu1_nn hu12
    unfold secantForce huberExcessLoss; dsimp only
    rw [fpos_eq_self hu2_nn, fpos_eq_self hu1_nn, ← left_distrib_sub]
    exact div_pos (OrderedField.mul_pos lam _ hlam (sub_pos_of_lt hpen_lt))
                  (sub_pos_of_lt hx12)
  exact ⟨⟨hpart1a, hpart1b, hpart1c⟩, hpart2, hpart3, ⟨hpart4a, hpart4b⟩⟩

theorem theorem16b_stage2_stage3_kl_attribution
    (klA_s2 klB_s2 gA_s3 gB_s3 : F) :
    let klA := klA_s2 -ᶠ gA_s3
    let klB := klB_s2 -ᶠ gB_s3
    let dTot := klA -ᶠ klB
    let dS2 := klA_s2 -ᶠ klB_s2
    let dS3 := gB_s3 -ᶠ gA_s3
    -- (1) Exact additive Stage-2 + Stage-3 KL deficit decomposition
    (dTot = dS2 +ᶠ dS3) ∧
    -- (2) Exact attribution-ratio sum-to-1 identity whenever dTot != 0
    (dTot ≠ Z0 → dS2 /ᶠ dTot +ᶠ dS3 /ᶠ dTot = O1) ∧
    -- (3) Exact Stage-2 share threshold iff whenever dTot > 0
    (Z0 <ᶠ dTot → ∀ theta : F, theta <ᶠ dS2 /ᶠ dTot ↔ theta *ᶠ dTot <ᶠ dS2) ∧
    -- (4) Stage-3 overshoot (gB_s3 < gA_s3) with persistent Stage-2 dominance yields >100% Stage-2 share
    (gB_s3 <ᶠ gA_s3 → gA_s3 -ᶠ gB_s3 <ᶠ dS2 →
      Z0 <ᶠ dTot ∧ O1 <ᶠ dS2 /ᶠ dTot) ∧
    -- (5) Exact Stage-3 recovery barrier: parity (klA <= klB) requires extra S3 gain >= dS2
    (klA ≤ᶠ klB ↔ dS2 ≤ᶠ gA_s3 -ᶠ gB_s3) := by
  intro klA klB dTot dS2 dS3
  have hdecomp : dTot = dS2 +ᶠ dS3 := by
    dsimp only [dTot, klA, klB, dS2, dS3]
    unfold fsub
    rw [neg_add, neg_neg]
    calc (klA_s2 +ᶠ ⁻ᶠ gA_s3) +ᶠ (⁻ᶠ klB_s2 +ᶠ gB_s3)
        = klA_s2 +ᶠ (⁻ᶠ gA_s3 +ᶠ (⁻ᶠ klB_s2 +ᶠ gB_s3)) := OrderedField.add_assoc ..
      _ = klA_s2 +ᶠ (⁻ᶠ klB_s2 +ᶠ (⁻ᶠ gA_s3 +ᶠ gB_s3)) := by
          rw [add_left_comm (⁻ᶠ gA_s3) (⁻ᶠ klB_s2) gB_s3]
      _ = (klA_s2 +ᶠ ⁻ᶠ klB_s2) +ᶠ (gB_s3 +ᶠ ⁻ᶠ gA_s3) := by
          rw [← OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ gA_s3) gB_s3]
  have hsum1 : dTot ≠ Z0 → dS2 /ᶠ dTot +ᶠ dS3 /ᶠ dTot = O1 := by
    intro hne
    rw [div_add_div_same, ← hdecomp, div_self hne]
  have hthr : Z0 <ᶠ dTot → ∀ theta : F, theta <ᶠ dS2 /ᶠ dTot ↔ theta *ᶠ dTot <ᶠ dS2 := by
    intro hpos theta
    have hne : dTot ≠ Z0 := (ne_of_lt hpos).symm
    constructor
    · intro hlt
      have hm := mul_lt_mul_of_pos_right hlt hpos
      rwa [div_mul_cancel hne] at hm
    · intro hlt
      have hm := mul_lt_mul_of_pos_right hlt (inv_pos hpos)
      rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel dTot hne, mul_one] at hm
      exact hm
  have hgt100 : gB_s3 <ᶠ gA_s3 → gA_s3 -ᶠ gB_s3 <ᶠ dS2 →
      Z0 <ᶠ dTot ∧ O1 <ᶠ dS2 /ᶠ dTot := by
    intro hover hdom
    have hdtot_pos : Z0 <ᶠ dTot := by
      have heq : dTot = dS2 -ᶠ (gA_s3 -ᶠ gB_s3) := by
        rw [hdecomp]; dsimp only [dS3]; rw [← neg_sub gA_s3 gB_s3]; rfl
      rw [heq]; exact sub_pos_of_lt hdom
    have hdS3_neg : dS3 <ᶠ Z0 := by
      apply lt_of_sub_pos; rw [zero_sub]; dsimp only [dS3]; rw [neg_sub]
      exact sub_pos_of_lt hover
    have hdtot_lt_dS2 : dTot <ᶠ dS2 := by
      rw [hdecomp]
      have h := add_lt_add_left hdS3_neg dS2
      rwa [add_zero] at h
    have hgt1 : O1 <ᶠ dS2 /ᶠ dTot := by
      rw [hthr hdtot_pos O1, OrderedField.one_mul]
      exact hdtot_lt_dS2
    exact ⟨hdtot_pos, hgt1⟩
  have hbarrier : klA ≤ᶠ klB ↔ dS2 ≤ᶠ gA_s3 -ᶠ gB_s3 := by
    have heq : (gA_s3 -ᶠ gB_s3) -ᶠ dS2 = klB -ᶠ klA := by
      have h1 : dTot = dS2 -ᶠ (gA_s3 -ᶠ gB_s3) := by
        rw [hdecomp]; dsimp only [dS3]; rw [← neg_sub gA_s3 gB_s3]; rfl
      rw [← neg_sub dS2 (gA_s3 -ᶠ gB_s3), ← h1]; dsimp only [dTot]; exact neg_sub klA klB
    constructor
    · intro hle
      apply le_of_sub_nonneg; rw [heq]; exact sub_nonneg_of_le hle
    · intro hle
      apply le_of_sub_nonneg; rw [← heq]; exact sub_nonneg_of_le hle
  exact ⟨hdecomp, hsum1, hthr, hgt100, hbarrier⟩

-- =========================================================================
-- THEOREM 16c: Query-Routing Horizon Trade-Off (Boundary Law #21)
-- =========================================================================

def deltaE (alpha_kv gamma_q db : F) : F :=
  (⁻ᶠ alpha_kv) *ᶠ db +ᶠ gamma_q *ᶠ db

def mixDeltaE (lam dShort dLong : F) : F :=
  (O1 -ᶠ lam) *ᶠ dShort +ᶠ lam *ᶠ dLong

def paretoThreshold (alpha_kv gamma_q alpha_kv_long gamma_q_long : F) : F :=
  (alpha_kv -ᶠ gamma_q) /ᶠ ((alpha_kv -ᶠ gamma_q) +ᶠ (gamma_q_long -ᶠ alpha_kv_long))

theorem theorem16c_query_routing_horizon_tradeoff
    (alpha_kv gamma_q alpha_kv_long gamma_q_long db : F)
    (hdb : Z0 <ᶠ db) :
    let dShort := deltaE alpha_kv gamma_q db
    let dLong := deltaE alpha_kv_long gamma_q_long db
    -- (1) Budget neutrality (+db to KV, -db from attn_q) & exact factorizations
    ((db +ᶠ (⁻ᶠ db) = Z0) ∧
     dShort = (gamma_q -ᶠ alpha_kv) *ᶠ db ∧
     dLong = (gamma_q_long -ᶠ alpha_kv_long) *ᶠ db) ∧
    -- (2) Exact short-horizon improvement iff alpha_KV > gamma_q
    (dShort <ᶠ Z0 ↔ gamma_q <ᶠ alpha_kv) ∧
    -- (3) Exact long-horizon degradation iff gamma_{q,long} > alpha_{KV,long}
    (Z0 <ᶠ dLong ↔ alpha_kv_long <ᶠ gamma_q_long) ∧
    -- (4) Exact Pareto inversion regime & constructive Pareto inversion window (lambda1, lambda2)
    (gamma_q <ᶠ alpha_kv → alpha_kv_long <ᶠ gamma_q_long →
      let gS := alpha_kv -ᶠ gamma_q
      let dL := gamma_q_long -ᶠ alpha_kv_long
      let lam_star := paretoThreshold alpha_kv gamma_q alpha_kv_long gamma_q_long
      (dShort <ᶠ Z0 ∧ Z0 <ᶠ dLong) ∧
      (Z0 <ᶠ lam_star ∧ lam_star <ᶠ O1) ∧
      (∀ lam : F, mixDeltaE lam dShort dLong = ((gS +ᶠ dL) *ᶠ (lam -ᶠ lam_star)) *ᶠ db) ∧
      (∀ lam : F, mixDeltaE lam dShort dLong <ᶠ Z0 ↔ lam <ᶠ lam_star) ∧
      (mixDeltaE lam_star dShort dLong = Z0) ∧
      (∀ lam : F, Z0 <ᶠ mixDeltaE lam dShort dLong ↔ lam_star <ᶠ lam) ∧
      (∃ lam1 lam2 : F,
        Z0 <ᶠ lam1 ∧ lam1 <ᶠ lam_star ∧ lam_star <ᶠ lam2 ∧ lam2 <ᶠ O1 ∧
        mixDeltaE lam1 dShort dLong <ᶠ Z0 ∧ Z0 <ᶠ mixDeltaE lam2 dShort dLong) ∧
      -- Stage-3 partial recovery persistence: any recovery R_S3 < dLong leaves net degradation > 0
      (∀ R_s3 : F, R_s3 <ᶠ dLong → Z0 <ᶠ dLong -ᶠ R_s3)) := by
  intro dShort dLong
  have hfac : ∀ a g : F, deltaE a g db = (g -ᶠ a) *ᶠ db := by
    intro a g
    unfold deltaE fsub
    rw [right_distrib, OrderedField.add_comm (g *ᶠ db)]
  have hfacS : dShort = (gamma_q -ᶠ alpha_kv) *ᶠ db := hfac alpha_kv gamma_q
  have hfacL : dLong = (gamma_q_long -ᶠ alpha_kv_long) *ᶠ db := hfac alpha_kv_long gamma_q_long
  have hshort_iff : dShort <ᶠ Z0 ↔ gamma_q <ᶠ alpha_kv := by
    have hrev : Z0 -ᶠ dShort = (alpha_kv -ᶠ gamma_q) *ᶠ db := by
      rw [zero_sub, hfacS, ← neg_mul, neg_sub]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hrev] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_left hdb hsp)
    · intro hlt
      apply lt_of_sub_pos; rw [hrev]
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt hlt) hdb
  have hlong_iff : Z0 <ᶠ dLong ↔ alpha_kv_long <ᶠ gamma_q_long := by
    constructor
    · intro hpos
      rw [hfacL] at hpos
      exact lt_of_sub_pos (pos_of_mul_pos_left hdb hpos)
    · intro hlt
      rw [hfacL]
      exact OrderedField.mul_pos _ _ (sub_pos_of_lt hlt) hdb
  refine ⟨⟨add_right_neg db, hfacS, hfacL⟩, hshort_iff, hlong_iff, ?_⟩
  intro hS hL
  intro gS dL lam_star
  have hgS_pos : Z0 <ᶠ gS := sub_pos_of_lt hS
  have hdL_pos : Z0 <ᶠ dL := sub_pos_of_lt hL
  have hsum_pos : Z0 <ᶠ gS +ᶠ dL := add_pos hgS_pos hdL_pos
  have hsum_ne : gS +ᶠ dL ≠ Z0 := (ne_of_lt hsum_pos).symm
  have hls_pos : Z0 <ᶠ lam_star := div_pos hgS_pos hsum_pos
  have hls_lt1 : lam_star <ᶠ O1 := by
    apply div_lt_one_of_lt hsum_pos
    have h := add_lt_add_left hdL_pos gS
    rwa [add_zero] at h
  have hmix_eq : ∀ lam : F, mixDeltaE lam dShort dLong = ((gS +ᶠ dL) *ᶠ (lam -ᶠ lam_star)) *ᶠ db := by
    intro lam
    unfold mixDeltaE
    have hdS_neg : dShort = (⁻ᶠ gS) *ᶠ db := by
      rw [hfacS]; dsimp only [gS]; rw [← neg_sub alpha_kv gamma_q]
    rw [hdS_neg, hfacL]
    change (O1 -ᶠ lam) *ᶠ ((⁻ᶠ gS) *ᶠ db) +ᶠ lam *ᶠ (dL *ᶠ db) =
           ((gS +ᶠ dL) *ᶠ (lam -ᶠ lam_star)) *ᶠ db
    rw [← OrderedField.mul_assoc (O1 -ᶠ lam) (⁻ᶠ gS) db,
        ← OrderedField.mul_assoc lam dL db, ← right_distrib]
    congr 1
    dsimp only [lam_star, paretoThreshold]
    rw [right_distrib_sub, OrderedField.one_mul, mul_neg,
        left_distrib_sub (gS +ᶠ dL) lam (gS /ᶠ (gS +ᶠ dL)), mul_div_cancel hsum_ne, right_distrib]
    unfold fsub
    rw [neg_neg, OrderedField.add_assoc (⁻ᶠ gS), OrderedField.add_comm (⁻ᶠ gS),
        OrderedField.mul_comm gS lam, OrderedField.mul_comm dL lam]
  have hmix_neg : ∀ lam : F, mixDeltaE lam dShort dLong <ᶠ Z0 ↔ lam <ᶠ lam_star := by
    intro lam
    have hrev : Z0 -ᶠ mixDeltaE lam dShort dLong = ((gS +ᶠ dL) *ᶠ (lam_star -ᶠ lam)) *ᶠ db := by
      rw [zero_sub, hmix_eq lam, ← neg_mul, ← mul_neg, neg_sub]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hrev] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_right hsum_pos (pos_of_mul_pos_left hdb hsp))
    · intro hlt
      apply lt_of_sub_pos; rw [hrev]
      exact OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hsum_pos (sub_pos_of_lt hlt)) hdb
  have hmix_zero : mixDeltaE lam_star dShort dLong = Z0 := by
    rw [hmix_eq lam_star, sub_self, mul_zero, zero_mul]
  have hmix_pos : ∀ lam : F, Z0 <ᶠ mixDeltaE lam dShort dLong ↔ lam_star <ᶠ lam := by
    intro lam
    constructor
    · intro hpos
      rw [hmix_eq lam] at hpos
      exact lt_of_sub_pos (pos_of_mul_pos_right hsum_pos (pos_of_mul_pos_left hdb hpos))
    · intro hlt
      rw [hmix_eq lam]
      exact OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hsum_pos (sub_pos_of_lt hlt)) hdb
  -- Constructive Pareto inversion window (lam1 = lam_star / 2, lam2 = (lam_star + 1) / 2)
  have hwin : ∃ lam1 lam2 : F,
      Z0 <ᶠ lam1 ∧ lam1 <ᶠ lam_star ∧ lam_star <ᶠ lam2 ∧ lam2 <ᶠ O1 ∧
      mixDeltaE lam1 dShort dLong <ᶠ Z0 ∧ Z0 <ᶠ mixDeltaE lam2 dShort dLong := by
    have h2n : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
    let lam1 := lam_star /ᶠ ftwo
    let lam2 := (lam_star +ᶠ O1) /ᶠ ftwo
    have h1_pos : Z0 <ᶠ lam1 := div_pos hls_pos ftwo_pos
    have h1_lt : lam1 <ᶠ lam_star := by
      apply lt_of_sub_pos; dsimp only [lam1]; rw [half_sub_self]; exact h1_pos
    have h2_gt : lam_star <ᶠ lam2 := by
      apply lt_of_sub_pos
      have heq : lam2 -ᶠ lam_star = (O1 -ᶠ lam_star) /ᶠ ftwo := by
        apply mul_right_cancel h2n
        dsimp only [lam2]
        rw [right_distrib_sub, div_mul_cancel h2n, div_mul_cancel h2n,
            OrderedField.mul_comm lam_star ftwo, ftwo_mul,
            sub_add_eq_sub_sub, OrderedField.add_comm lam_star O1, add_sub_cancel]
      rw [heq]; exact div_pos (sub_pos_of_lt hls_lt1) ftwo_pos
    have h2_lt1 : lam2 <ᶠ O1 := by
      apply div_lt_one_of_lt ftwo_pos
      unfold ftwo
      exact add_lt_add_right hls_lt1 O1
    exact ⟨lam1, lam2, h1_pos, h1_lt, h2_gt, h2_lt1,
           (hmix_neg lam1).mpr h1_lt, (hmix_pos lam2).mpr h2_gt⟩
  have hrec : ∀ R_s3 : F, R_s3 <ᶠ dLong → Z0 <ᶠ dLong -ᶠ R_s3 :=
    fun _ hlt => sub_pos_of_lt hlt
  exact ⟨⟨hshort_iff.mpr hS, hlong_iff.mpr hL⟩, ⟨hls_pos, hls_lt1⟩,
         hmix_eq, hmix_neg, hmix_zero, hmix_pos, hwin, hrec⟩

-- =========================================================================
-- THEOREM 16d: Short-Horizon Teacher-KL Anti-Proxy Under Saturation
--              (Boundary Law #22)
-- =========================================================================

def weightedRisk (w1 w2 r1 r2 : F) : F :=
  w1 *ᶠ r1 +ᶠ w2 *ᶠ r2

theorem theorem16d_short_horizon_kl_antiproxy_under_saturation
    (w1 w2 r1_star r1_0 r2_0 r1_1 r2_1 eps1 : F)
    (hw1 : Z0 <ᶠ w1) (hw2 : Z0 <ᶠ w2)
    (hfloor1 : r1_star ≤ᶠ r1_1)
    (hsat : r1_0 -ᶠ r1_star ≤ᶠ eps1) :
    let d1 := r1_0 -ᶠ r1_1
    let d2 := r2_1 -ᶠ r2_0
    let R0 := weightedRisk w1 w2 r1_0 r2_0
    let R1 := weightedRisk w1 w2 r1_1 r2_1
    -- (1) Full-precision saturation caps feasible short-horizon gain: d1 <= eps1
    (d1 ≤ᶠ eps1) ∧
    -- (2) Exact total multi-horizon risk delta: R(theta1) - R(theta0) = w2 * d2 - w1 * d1
    (R1 -ᶠ R0 = w2 *ᶠ d2 -ᶠ w1 *ᶠ d1) ∧
    -- (3) Exact overall risk worsening iff d2 > (w1 / w2) * d1
    (R0 <ᶠ R1 ↔ (w1 /ᶠ w2) *ᶠ d1 <ᶠ d2) ∧
    -- (4) Exact anti-proxy bifurcation: 0 < d1 <= eps1 and d2 > (w1 / w2) * d1 yields
    --     strict short-horizon improvement simultaneously with strictly worse overall risk
    (Z0 <ᶠ d1 → (w1 /ᶠ w2) *ᶠ d1 <ᶠ d2 →
      r1_1 <ᶠ r1_0 ∧ d1 ≤ᶠ eps1 ∧ R0 <ᶠ R1) ∧
    -- (5) Universal ceiling-driven inevitability: whenever d2 > (w1 / w2) * eps1,
    --     NO feasible short-horizon gain (even reaching BF16 r1_1 = r1_star) can prevent R1 > R0!
    ((w1 /ᶠ w2) *ᶠ eps1 <ᶠ d2 →
      Z0 <ᶠ w2 *ᶠ d2 -ᶠ w1 *ᶠ eps1 ∧
      w2 *ᶠ d2 -ᶠ w1 *ᶠ eps1 ≤ᶠ R1 -ᶠ R0 ∧
      R0 <ᶠ R1) := by
  intro d1 d2 R0 R1
  have hw2_ne : w2 ≠ Z0 := (ne_of_lt hw2).symm
  -- (1) Saturation headroom cap
  have hd1_le : d1 ≤ᶠ eps1 := by
    have h1 : d1 ≤ᶠ r1_0 -ᶠ r1_star := by
      apply le_of_sub_nonneg
      dsimp only [d1]; rw [sub_sub_sub_cancel]; exact sub_nonneg_of_le hfloor1
    exact OrderedField.le_trans d1 (r1_0 -ᶠ r1_star) eps1 h1 hsat
  -- (2) Exact total risk delta
  have hR_diff : R1 -ᶠ R0 = w2 *ᶠ d2 -ᶠ w1 *ᶠ d1 := by
    dsimp only [R1, R0, weightedRisk, d1, d2]
    rw [left_distrib_sub, left_distrib_sub]
    unfold fsub
    rw [neg_add, neg_add, neg_neg]
    calc (w1 *ᶠ r1_1 +ᶠ w2 *ᶠ r2_1) +ᶠ (⁻ᶠ (w1 *ᶠ r1_0) +ᶠ ⁻ᶠ (w2 *ᶠ r2_0))
        = (w2 *ᶠ r2_1 +ᶠ w1 *ᶠ r1_1) +ᶠ (⁻ᶠ (w2 *ᶠ r2_0) +ᶠ ⁻ᶠ (w1 *ᶠ r1_0)) := by
          rw [OrderedField.add_comm (w1 *ᶠ r1_1), OrderedField.add_comm (⁻ᶠ (w1 *ᶠ r1_0))]
      _ = (w2 *ᶠ r2_1 +ᶠ ⁻ᶠ (w2 *ᶠ r2_0)) +ᶠ (w1 *ᶠ r1_1 +ᶠ ⁻ᶠ (w1 *ᶠ r1_0)) := by
          rw [OrderedField.add_assoc, add_left_comm (w1 *ᶠ r1_1) (⁻ᶠ (w2 *ᶠ r2_0)),
              ← OrderedField.add_assoc]
      _ = (w2 *ᶠ r2_1 +ᶠ ⁻ᶠ (w2 *ᶠ r2_0)) +ᶠ (⁻ᶠ (w1 *ᶠ r1_0) +ᶠ w1 *ᶠ r1_1) := by
          rw [OrderedField.add_comm (w1 *ᶠ r1_1)]
  -- (3) Exact worsening iff
  have hiff : R0 <ᶠ R1 ↔ (w1 /ᶠ w2) *ᶠ d1 <ᶠ d2 := by
    have heq : w2 *ᶠ (d2 -ᶠ (w1 /ᶠ w2) *ᶠ d1) = R1 -ᶠ R0 := by
      rw [hR_diff, left_distrib_sub, ← OrderedField.mul_assoc w2 (w1 /ᶠ w2) d1,
          mul_div_cancel hw2_ne]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [← heq] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_right hw2 hsp)
    · intro hlt
      apply lt_of_sub_pos; rw [← heq]
      exact OrderedField.mul_pos w2 _ hw2 (sub_pos_of_lt hlt)
  -- (4) Simultaneous anti-proxy bifurcation
  have hbif : Z0 <ᶠ d1 → (w1 /ᶠ w2) *ᶠ d1 <ᶠ d2 →
      r1_1 <ᶠ r1_0 ∧ d1 ≤ᶠ eps1 ∧ R0 <ᶠ R1 := by
    intro hd1_pos hd2_gt
    exact ⟨lt_of_sub_pos hd1_pos, hd1_le, hiff.mpr hd2_gt⟩
  -- (5) Universal ceiling-driven inevitability
  have hinev : (w1 /ᶠ w2) *ᶠ eps1 <ᶠ d2 →
      Z0 <ᶠ w2 *ᶠ d2 -ᶠ w1 *ᶠ eps1 ∧
      w2 *ᶠ d2 -ᶠ w1 *ᶠ eps1 ≤ᶠ R1 -ᶠ R0 ∧
      R0 <ᶠ R1 := by
    intro hd2_eps
    have hlb_pos : Z0 <ᶠ w2 *ᶠ d2 -ᶠ w1 *ᶠ eps1 := by
      have hm := mul_lt_mul_of_pos_left hd2_eps hw2
      rw [← OrderedField.mul_assoc w2 (w1 /ᶠ w2) eps1, mul_div_cancel hw2_ne] at hm
      exact sub_pos_of_lt hm
    have hlb_le : w2 *ᶠ d2 -ᶠ w1 *ᶠ eps1 ≤ᶠ R1 -ᶠ R0 := by
      rw [hR_diff]
      apply le_of_sub_nonneg
      rw [sub_sub_sub_cancel, ← left_distrib_sub]
      exact OrderedField.mul_nonneg w1 _ (le_of_lt hw1) (sub_nonneg_of_le hd1_le)
    exact ⟨hlb_pos, hlb_le, lt_of_sub_pos (lt_of_lt_of_le hlb_pos hlb_le)⟩
  exact ⟨hd1_le, hR_diff, hiff, hbif, hinev⟩

-- =========================================================================
-- THEOREM 16e: Exact Unbiased Finite-n Bernoulli Variance &
--              Cantelli Saturation Win-Probability Ceiling
-- =========================================================================

def binomExp (p : F) : Nat → (Nat → F) → F
  | 0, f => f 0
  | n + 1, f => (O1 -ᶠ p) *ᶠ binomExp p n f +ᶠ p *ᶠ binomExp p n (fun k => f (k + 1))

def binom3Sum (p : F) (f : Nat → F) : F :=
  ((O1 -ᶠ p) *ᶠ ((O1 -ᶠ p) *ᶠ (O1 -ᶠ p))) *ᶠ f 0 +ᶠ
  (fthree *ᶠ (p *ᶠ ((O1 -ᶠ p) *ᶠ (O1 -ᶠ p)))) *ᶠ f 1 +ᶠ
  (fthree *ᶠ ((p *ᶠ p) *ᶠ (O1 -ᶠ p))) *ᶠ f 2 +ᶠ
  (p *ᶠ (p *ᶠ p)) *ᶠ f 3

def unbiasedVarEst (n k : Nat) : F :=
  (fnat k *ᶠ (fnat n -ᶠ fnat k)) /ᶠ (fnat n *ᶠ fnat (n - 1))

def naiveVarEst (n k : Nat) : F :=
  (fnat k *ᶠ (fnat n -ᶠ fnat k)) /ᶠ (fnat n *ᶠ fnat n)

theorem binomExp_congr (p : F) : ∀ (n : Nat) (f g : Nat → F),
    (∀ k, f k = g k) → binomExp p n f = binomExp p n g
  | 0, _, _, h => h 0
  | n + 1, f, g, h => by
    dsimp [binomExp]
    rw [binomExp_congr p n f g h,
        binomExp_congr p n (fun k => f (k + 1)) (fun k => g (k + 1)) (fun k => h (k + 1))]

theorem binomExp_const (p c : F) : ∀ n : Nat, binomExp p n (fun _ => c) = c
  | 0 => rfl
  | n + 1 => by
    dsimp [binomExp]
    rw [binomExp_const p c n, ← right_distrib, sub_add_cancel, OrderedField.one_mul]

theorem binomExp_add (p : F) : ∀ (n : Nat) (f g : Nat → F),
    binomExp p n (fun k => f k +ᶠ g k) = binomExp p n f +ᶠ binomExp p n g
  | 0, _, _ => rfl
  | n + 1, f, g => by
    dsimp [binomExp]
    rw [binomExp_add p n f g,
        binomExp_add p n (fun k => f (k + 1)) (fun k => g (k + 1)),
        OrderedField.left_distrib, OrderedField.left_distrib]
    rw [OrderedField.add_assoc, add_left_comm ((O1 -ᶠ p) *ᶠ binomExp p n g),
        ← OrderedField.add_assoc]

theorem binomExp_sub (p : F) : ∀ (n : Nat) (f g : Nat → F),
    binomExp p n (fun k => f k -ᶠ g k) = binomExp p n f -ᶠ binomExp p n g
  | 0, _, _ => rfl
  | n + 1, f, g => by
    dsimp [binomExp]
    rw [binomExp_sub p n f g,
        binomExp_sub p n (fun k => f (k + 1)) (fun k => g (k + 1)),
        left_distrib_sub, left_distrib_sub]
    let q := O1 -ᶠ p
    change (q *ᶠ binomExp p n f -ᶠ q *ᶠ binomExp p n g) +ᶠ
           (p *ᶠ binomExp p n (fun k => f (k + 1)) -ᶠ p *ᶠ binomExp p n (fun k => g (k + 1))) =
           (q *ᶠ binomExp p n f +ᶠ p *ᶠ binomExp p n (fun k => f (k + 1))) -ᶠ
           (q *ᶠ binomExp p n g +ᶠ p *ᶠ binomExp p n (fun k => g (k + 1)))
    unfold fsub
    rw [neg_add, OrderedField.add_assoc,
        add_left_comm (⁻ᶠ (q *ᶠ binomExp p n g)),
        ← OrderedField.add_assoc]

theorem binomExp_smul (p c : F) : ∀ (n : Nat) (f : Nat → F),
    binomExp p n (fun k => c *ᶠ f k) = c *ᶠ binomExp p n f
  | 0, _ => rfl
  | n + 1, f => by
    dsimp [binomExp]
    rw [binomExp_smul p c n f,
        binomExp_smul p c n (fun k => f (k + 1)),
        OrderedField.left_distrib, mul_left_comm (O1 -ᶠ p) c, mul_left_comm p c]

theorem binomExp_div (p c : F) (n : Nat) (f : Nat → F) :
    binomExp p n (fun k => f k /ᶠ c) = binomExp p n f /ᶠ c := by
  have heq : (fun k => f k /ᶠ c) = (fun k => OrderedField.inv c *ᶠ f k) := by
    funext k; unfold fdiv; exact OrderedField.mul_comm _ _
  rw [heq, binomExp_smul]
  unfold fdiv; exact OrderedField.mul_comm _ _

theorem binomExp_mean (p : F) : ∀ n : Nat, binomExp p n fnat = fnat n *ᶠ p
  | 0 => by dsimp [binomExp, fnat]; rw [zero_mul]
  | n + 1 => by
    dsimp [binomExp]
    have hshift : binomExp p n (fun k => fnat (k + 1)) = fnat n *ᶠ p +ᶠ O1 := by
      have heq : (fun k => fnat (k + 1)) = (fun k => (fnat k : F) +ᶠ O1) := rfl
      rw [heq, binomExp_add, binomExp_mean p n, binomExp_const]
    rw [binomExp_mean p n, hshift, OrderedField.left_distrib, mul_one,
        ← OrderedField.add_assoc, ← right_distrib, sub_add_cancel, OrderedField.one_mul]
    dsimp [fnat]; rw [right_distrib, OrderedField.one_mul]

theorem binomExp_k_sub_k_succ (p : F) :
    ∀ n : Nat,
      binomExp p (n + 1) (fun k => fnat k *ᶠ (fnat (n + 1) -ᶠ fnat k)) =
        (fnat (n + 1) *ᶠ fnat n) *ᶠ (p *ᶠ (O1 -ᶠ p))
  | 0 => by
    dsimp [binomExp, fnat]
    rw [OrderedField.zero_add, zero_mul, sub_self, mul_zero, mul_zero, mul_zero,
        add_zero, zero_mul]
  | n + 1 => by
    let m := n + 1
    change (O1 -ᶠ p) *ᶠ binomExp p m (fun k => fnat k *ᶠ (fnat (m + 1) -ᶠ fnat k)) +ᶠ
           p *ᶠ binomExp p m (fun k => fnat (k + 1) *ᶠ (fnat (m + 1) -ᶠ fnat (k + 1))) =
           (fnat (m + 1) *ᶠ fnat m) *ᶠ (p *ᶠ (O1 -ᶠ p))
    have hL_fun : ∀ k, (fnat k : F) *ᶠ (fnat (m + 1) -ᶠ fnat k) =
        fnat k *ᶠ (fnat m -ᶠ fnat k) +ᶠ fnat k := by
      intro k
      have h1 : (fnat (m + 1) : F) -ᶠ fnat k = (fnat m -ᶠ fnat k) +ᶠ O1 := by
        dsimp [fnat]; unfold fsub; exact add_right_comm (fnat m) O1 (⁻ᶠ fnat k)
      rw [h1, OrderedField.left_distrib, mul_one]
    have hR_fun : ∀ k, (fnat (k + 1) : F) *ᶠ (fnat (m + 1) -ᶠ fnat (k + 1)) =
        fnat k *ᶠ (fnat m -ᶠ fnat k) +ᶠ (fnat m -ᶠ fnat k) := by
      intro k
      have h1 : (fnat (m + 1) : F) -ᶠ fnat (k + 1) = fnat m -ᶠ fnat k := by
        dsimp [fnat]; exact add_sub_add_right_cancel (fnat m) (fnat k) O1
      rw [h1]; dsimp [fnat]; rw [right_distrib, OrderedField.one_mul]
    have hL : binomExp p m (fun k => fnat k *ᶠ (fnat (m + 1) -ᶠ fnat k)) =
        (fnat m *ᶠ fnat n) *ᶠ (p *ᶠ (O1 -ᶠ p)) +ᶠ fnat m *ᶠ p := by
      rw [binomExp_congr p m _ _ hL_fun, binomExp_add,
          binomExp_k_sub_k_succ p n, binomExp_mean p m]
    have hR : binomExp p m (fun k => fnat (k + 1) *ᶠ (fnat (m + 1) -ᶠ fnat (k + 1))) =
        (fnat m *ᶠ fnat n) *ᶠ (p *ᶠ (O1 -ᶠ p)) +ᶠ fnat m *ᶠ (O1 -ᶠ p) := by
      rw [binomExp_congr p m _ _ hR_fun, binomExp_add,
          binomExp_k_sub_k_succ p n, binomExp_sub, binomExp_const, binomExp_mean p m,
          left_distrib_sub (fnat m) O1 p, mul_one]
    rw [hL, hR, OrderedField.left_distrib, OrderedField.left_distrib]
    let Base := (fnat m *ᶠ fnat n) *ᶠ (p *ᶠ (O1 -ᶠ p))
    have hbase_comb : (O1 -ᶠ p) *ᶠ Base +ᶠ p *ᶠ Base = Base := by
      rw [← right_distrib, sub_add_cancel, OrderedField.one_mul]
    have hcross1 : (O1 -ᶠ p) *ᶠ (fnat m *ᶠ p) = fnat m *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
      rw [OrderedField.mul_comm (O1 -ᶠ p), OrderedField.mul_assoc, OrderedField.mul_comm p (O1 -ᶠ p)]
    have hcross2 : p *ᶠ (fnat m *ᶠ (O1 -ᶠ p)) = fnat m *ᶠ (p *ᶠ (O1 -ᶠ p)) :=
      mul_left_comm p (fnat m) (O1 -ᶠ p)
    have hre : ((O1 -ᶠ p) *ᶠ Base +ᶠ (O1 -ᶠ p) *ᶠ (fnat m *ᶠ p)) +ᶠ
        (p *ᶠ Base +ᶠ p *ᶠ (fnat m *ᶠ (O1 -ᶠ p))) =
        ((O1 -ᶠ p) *ᶠ Base +ᶠ p *ᶠ Base) +ᶠ
        ((O1 -ᶠ p) *ᶠ (fnat m *ᶠ p) +ᶠ p *ᶠ (fnat m *ᶠ (O1 -ᶠ p))) := by
      rw [OrderedField.add_assoc, add_left_comm ((O1 -ᶠ p) *ᶠ (fnat m *ᶠ p)) (p *ᶠ Base),
          ← OrderedField.add_assoc]
    rw [hre, hbase_comb, hcross1, hcross2]
    dsimp only [Base]
    have htwo_add : fnat m *ᶠ (p *ᶠ (O1 -ᶠ p)) +ᶠ fnat m *ᶠ (p *ᶠ (O1 -ᶠ p)) =
        (fnat m *ᶠ ftwo) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
      rw [← right_distrib, OrderedField.mul_comm (fnat m) ftwo, ftwo_mul]
    rw [htwo_add, ← right_distrib, ← OrderedField.left_distrib]
    have hcoef : (fnat n : F) +ᶠ ftwo = fnat (m + 1) := by
      change (fnat n : F) +ᶠ (O1 +ᶠ O1) = (fnat n +ᶠ O1) +ᶠ O1
      exact (OrderedField.add_assoc (fnat n : F) O1 O1).symm
    rw [hcoef, OrderedField.mul_comm (fnat m) (fnat (m + 1))]

theorem binomExp_three (p : F) (f : Nat → F) :
    binomExp p 3 f = binom3Sum p f := by
  let q := O1 -ᶠ p
  change q *ᶠ (q *ᶠ (q *ᶠ f 0 +ᶠ p *ᶠ f 1) +ᶠ p *ᶠ (q *ᶠ f 1 +ᶠ p *ᶠ f 2)) +ᶠ
         p *ᶠ (q *ᶠ (q *ᶠ f 1 +ᶠ p *ᶠ f 2) +ᶠ p *ᶠ (q *ᶠ f 2 +ᶠ p *ᶠ f 3)) =
         (q *ᶠ (q *ᶠ q)) *ᶠ f 0 +ᶠ
         (fthree *ᶠ (p *ᶠ (q *ᶠ q))) *ᶠ f 1 +ᶠ
         (fthree *ᶠ ((p *ᶠ p) *ᶠ q)) *ᶠ f 2 +ᶠ
         (p *ᶠ (p *ᶠ p)) *ᶠ f 3
  repeat (first | rw [OrderedField.left_distrib q] | rw [OrderedField.left_distrib p])
  have t0 : q *ᶠ (q *ᶠ (q *ᶠ f 0)) = (q *ᶠ (q *ᶠ q)) *ᶠ f 0 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_assoc q q q]
  have t1a : q *ᶠ (q *ᶠ (p *ᶠ f 1)) = (p *ᶠ (q *ᶠ q)) *ᶠ f 1 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_comm (q *ᶠ q) p]
  have t1b : q *ᶠ (p *ᶠ (q *ᶠ f 1)) = (p *ᶠ (q *ᶠ q)) *ᶠ f 1 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
        OrderedField.mul_comm q p, OrderedField.mul_assoc p q q]
  have t1c : p *ᶠ (q *ᶠ (q *ᶠ f 1)) = (p *ᶠ (q *ᶠ q)) *ᶠ f 1 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_assoc p q q]
  have t2a : q *ᶠ (p *ᶠ (p *ᶠ f 2)) = ((p *ᶠ p) *ᶠ q) *ᶠ f 2 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
        OrderedField.mul_comm q p, OrderedField.mul_assoc p q p, OrderedField.mul_comm q p,
        ← OrderedField.mul_assoc]
  have t2b : p *ᶠ (q *ᶠ (p *ᶠ f 2)) = ((p *ᶠ p) *ᶠ q) *ᶠ f 2 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, mul_right_comm p q p]
  have t2c : p *ᶠ (p *ᶠ (q *ᶠ f 2)) = ((p *ᶠ p) *ᶠ q) *ᶠ f 2 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc]
  have t3 : p *ᶠ (p *ᶠ (p *ᶠ f 3)) = (p *ᶠ (p *ᶠ p)) *ᶠ f 3 := by
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc, OrderedField.mul_assoc p p p]
  rw [t0, t1a, t1b, t1c, t2a, t2b, t2c, t3]
  let A := (q *ᶠ (q *ᶠ q)) *ᶠ f 0
  let B := (p *ᶠ (q *ᶠ q)) *ᶠ f 1
  let C := ((p *ᶠ p) *ᶠ q) *ᶠ f 2
  let D := (p *ᶠ (p *ᶠ p)) *ᶠ f 3
  have h3B : (fthree *ᶠ (p *ᶠ (q *ᶠ q))) *ᶠ f 1 = (B +ᶠ B) +ᶠ B := by
    dsimp only [B]; rw [fthree_mul, ftwo_mul, right_distrib, right_distrib]
  have h3C : (fthree *ᶠ ((p *ᶠ p) *ᶠ q)) *ᶠ f 2 = (C +ᶠ C) +ᶠ C := by
    dsimp only [C]; rw [fthree_mul, ftwo_mul, right_distrib, right_distrib]
  rw [h3B, h3C]
  change ((A +ᶠ B) +ᶠ (B +ᶠ C)) +ᶠ ((B +ᶠ C) +ᶠ (C +ᶠ D)) =
         ((A +ᶠ ((B +ᶠ B) +ᶠ B)) +ᶠ ((C +ᶠ C) +ᶠ C)) +ᶠ D
  calc ((A +ᶠ B) +ᶠ (B +ᶠ C)) +ᶠ ((B +ᶠ C) +ᶠ (C +ᶠ D))
      = ((A +ᶠ (B +ᶠ B)) +ᶠ C) +ᶠ ((B +ᶠ (C +ᶠ C)) +ᶠ D) := by
        rw [← OrderedField.add_assoc (A +ᶠ B) B C, OrderedField.add_assoc A B B,
            ← OrderedField.add_assoc (B +ᶠ C) C D, OrderedField.add_assoc B C C]
    _ = (((A +ᶠ (B +ᶠ B)) +ᶠ C) +ᶠ (B +ᶠ (C +ᶠ C))) +ᶠ D := by
        rw [← OrderedField.add_assoc]
    _ = (((A +ᶠ (B +ᶠ B)) +ᶠ B) +ᶠ (C +ᶠ (C +ᶠ C))) +ᶠ D := by
        congr 1
        rw [OrderedField.add_assoc (A +ᶠ (B +ᶠ B)) C,
            add_left_comm C B (C +ᶠ C), ← OrderedField.add_assoc (A +ᶠ (B +ᶠ B)) B]
    _ = ((A +ᶠ ((B +ᶠ B) +ᶠ B)) +ᶠ ((C +ᶠ C) +ᶠ C)) +ᶠ D := by
        rw [OrderedField.add_assoc A (B +ᶠ B) B, OrderedField.add_comm C (C +ᶠ C)]

theorem theorem16e_unbiased_bernoulli_variance_and_n3_exact
    (p : F) :
    -- (1) General n >= 2: exact unbiasedness E[K(n-K)/(n(n-1))] = p(1-p)
    (∀ n : Nat, 2 ≤ n →
      binomExp p n (unbiasedVarEst n) = p *ᶠ (O1 -ᶠ p)) ∧
    -- (2) General n >= 2: naive plug-in E[K(n-K)/n^2] = ((n-1)/n) * p(1-p) with exact bias -p(1-p)/n
    (∀ n : Nat, 2 ≤ n →
      binomExp p n (naiveVarEst n) = (fnat (n - 1) /ᶠ fnat n) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
      binomExp p n (naiveVarEst n) -ᶠ p *ᶠ (O1 -ᶠ p) =
        (⁻ᶠ (O1 /ᶠ fnat n)) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
      (Z0 <ᶠ p → p <ᶠ O1 → binomExp p n (naiveVarEst n) <ᶠ p *ᶠ (O1 -ᶠ p))) ∧
    -- (3) Explicit n = 3 four-term binomial expansion:
    --     sum_{k=0}^3 C(3,k) p^k (1-p)^(3-k) k(3-k)/6 = p(1-p) and naive plug-in = (2/3) p(1-p)
    (binom3Sum p (unbiasedVarEst 3) = p *ᶠ (O1 -ᶠ p) ∧
     binom3Sum p (naiveVarEst 3) = (ftwo /ᶠ fthree) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
     binom3Sum p (naiveVarEst 3) -ᶠ p *ᶠ (O1 -ᶠ p) =
       (⁻ᶠ (O1 /ᶠ fthree)) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
     (Z0 <ᶠ p → p <ᶠ O1 → binom3Sum p (naiveVarEst 3) <ᶠ p *ᶠ (O1 -ᶠ p))) := by
  have hunb : ∀ n : Nat, 2 ≤ n → binomExp p n (unbiasedVarEst n) = p *ᶠ (O1 -ᶠ p) := by
    intro n hn
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    have hm_pos : 0 < m := by omega
    have h1_pos : (Z0 : F) <ᶠ fnat (m + 1) := fnat_pos_of_pos (Nat.succ_pos m)
    have h2_pos : (Z0 : F) <ᶠ fnat m := fnat_pos_of_pos hm_pos
    have hden_ne : (fnat (m + 1) : F) *ᶠ fnat m ≠ Z0 :=
      mul_ne_zero (ne_of_lt h1_pos).symm (ne_of_lt h2_pos).symm
    change binomExp p (m + 1) (fun k => (fnat k *ᶠ (fnat (m + 1) -ᶠ fnat k)) /ᶠ
      (fnat (m + 1) *ᶠ fnat m)) = p *ᶠ (O1 -ᶠ p)
    rw [binomExp_div, binomExp_k_sub_k_succ p m]
    apply mul_right_cancel hden_ne
    rw [div_mul_cancel hden_ne, OrderedField.mul_comm]
  have hnaive : ∀ n : Nat, 2 ≤ n →
      binomExp p n (naiveVarEst n) = (fnat (n - 1) /ᶠ fnat n) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
      binomExp p n (naiveVarEst n) -ᶠ p *ᶠ (O1 -ᶠ p) =
        (⁻ᶠ (O1 /ᶠ fnat n)) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
      (Z0 <ᶠ p → p <ᶠ O1 → binomExp p n (naiveVarEst n) <ᶠ p *ᶠ (O1 -ᶠ p)) := by
    intro n hn
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    have h1_pos : (Z0 : F) <ᶠ fnat (m + 1) := fnat_pos_of_pos (Nat.succ_pos m)
    have h1_ne : (fnat (m + 1) : F) ≠ Z0 := (ne_of_lt h1_pos).symm
    have hsq_ne : (fnat (m + 1) : F) *ᶠ fnat (m + 1) ≠ Z0 := mul_ne_zero h1_ne h1_ne
    have hval : binomExp p (m + 1) (naiveVarEst (m + 1)) =
        (fnat m /ᶠ fnat (m + 1)) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
      unfold naiveVarEst
      rw [binomExp_div, binomExp_k_sub_k_succ p m]
      apply mul_right_cancel hsq_ne
      rw [div_mul_cancel hsq_ne,
          OrderedField.mul_assoc (fnat m /ᶠ fnat (m + 1)) (p *ᶠ (O1 -ᶠ p)),
          mul_left_comm (p *ᶠ (O1 -ᶠ p)),
          ← OrderedField.mul_assoc (fnat m /ᶠ fnat (m + 1)),
          div_mul_cancel h1_ne]
      calc (fnat (m + 1) *ᶠ fnat m) *ᶠ (p *ᶠ (O1 -ᶠ p))
          = (fnat m *ᶠ fnat (m + 1)) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by rw [OrderedField.mul_comm (fnat (m + 1)) (fnat m)]
        _ = fnat m *ᶠ (fnat (m + 1) *ᶠ (p *ᶠ (O1 -ᶠ p))) := OrderedField.mul_assoc ..
        _ = fnat m *ᶠ ((p *ᶠ (O1 -ᶠ p)) *ᶠ fnat (m + 1)) := by rw [OrderedField.mul_comm (fnat (m + 1))]
    have hbias : binomExp p (m + 1) (naiveVarEst (m + 1)) -ᶠ p *ᶠ (O1 -ᶠ p) =
        (⁻ᶠ (O1 /ᶠ fnat (m + 1))) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
      rw [hval]
      have hfactor : (fnat m /ᶠ fnat (m + 1)) *ᶠ (p *ᶠ (O1 -ᶠ p)) -ᶠ p *ᶠ (O1 -ᶠ p) =
          (fnat m /ᶠ fnat (m + 1) -ᶠ O1) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
        rw [right_distrib_sub, OrderedField.one_mul]
      rw [hfactor]
      congr 1
      apply mul_right_cancel h1_ne
      rw [right_distrib_sub, div_mul_cancel h1_ne, OrderedField.one_mul,
          neg_mul, div_mul_cancel h1_ne]
      dsimp [fnat]
      rw [sub_add_eq_sub_sub, sub_self, zero_sub]
    have hlt : Z0 <ᶠ p → p <ᶠ O1 → binomExp p (m + 1) (naiveVarEst (m + 1)) <ᶠ p *ᶠ (O1 -ᶠ p) := by
      intro hp0 hp1
      apply lt_of_sub_pos
      have hrev : p *ᶠ (O1 -ᶠ p) -ᶠ binomExp p (m + 1) (naiveVarEst (m + 1)) =
          (O1 /ᶠ fnat (m + 1)) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
        rw [← neg_sub (binomExp p (m + 1) (naiveVarEst (m + 1))), hbias, ← neg_mul, neg_neg]
      rw [hrev]
      exact OrderedField.mul_pos _ _ (div_pos zero_lt_one h1_pos)
        (OrderedField.mul_pos p (O1 -ᶠ p) hp0 (sub_pos_of_lt hp1))
    exact ⟨hval, hbias, hlt⟩
  -- Explicit n = 3
  have hn3_unb : binom3Sum p (unbiasedVarEst 3) = p *ᶠ (O1 -ᶠ p) := by
    rw [← binomExp_three]; exact hunb 3 (by decide)
  have hn3_all := hnaive 3 (by decide)
  have hn3_naive : binom3Sum p (naiveVarEst 3) = (ftwo /ᶠ fthree) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
    rw [← binomExp_three, hn3_all.1, fnat_two, fnat_three]
  have hn3_bias : binom3Sum p (naiveVarEst 3) -ᶠ p *ᶠ (O1 -ᶠ p) =
      (⁻ᶠ (O1 /ᶠ fthree)) *ᶠ (p *ᶠ (O1 -ᶠ p)) := by
    rw [← binomExp_three, hn3_all.2.1, fnat_three]
  have hn3_lt : Z0 <ᶠ p → p <ᶠ O1 → binom3Sum p (naiveVarEst 3) <ᶠ p *ᶠ (O1 -ᶠ p) := by
    rw [← binomExp_three]; exact hn3_all.2.2
  exact ⟨hunb, hnaive, ⟨hn3_unb, hn3_naive, hn3_bias, hn3_lt⟩⟩

def cantelliUpper (sig2 delta t : F) : F :=
  (sig2 +ᶠ t *ᶠ t) /ᶠ ((delta +ᶠ t) *ᶠ (delta +ᶠ t))

/-- Sharp distribution-free (2-point minimax) second-moment Cantelli failure bound
    `sigma^2 / (sigma^2 + Delta^2)`: worst-case `P(X <= 0)` over all distributions with
    mean `Delta >= 0` and variance `sigma^2 > 0`. Specific light-tailed distributions
    (e.g., Gaussian or Binomial) can have much smaller tail failure probability. -/
def cantelliWorstCaseFailBound (sig2 delta : F) : F :=
  sig2 /ᶠ (sig2 +ᶠ delta *ᶠ delta)

/-- Maximum win probability `Delta^2 / (sigma^2 + Delta^2)` certifiable by any
    distribution-free second-moment (mean + variance only) certificate. -/
def cantelliMaxCertifiableWinProb (sig2 delta : F) : F :=
  (delta *ᶠ delta) /ᶠ (sig2 +ᶠ delta *ᶠ delta)

/-- Distribution-free second-moment Cantelli minimax certificate under bounded headroom
    `0 <= delta <= eps_bf16`: proves that the sharp 2-point minimax Cantelli failure bound
    `sigma^2 / (sigma^2 + delta^2)` is strictly positive, so NO distribution-free
    second-moment certificate can certify `P(win) > delta^2 / (sigma^2 + delta^2)`
    (nor `100.0%` certainty). Specific light-tailed distributions (Gaussian/Binomial)
    can have much smaller tail failure probability than this worst-case bound. -/
theorem theorem16e_cantelli_saturation_win_ceiling
    (sig2 delta eps_bf16 : F)
    (hsig2 : Z0 <ᶠ sig2) (hdelta : Z0 ≤ᶠ delta) (heps : delta ≤ᶠ eps_bf16) :
    -- (1) Exact complementary identity: worst-case fail bound + max certifiable win prob = 1
    (cantelliWorstCaseFailBound sig2 delta +ᶠ cantelliMaxCertifiableWinProb sig2 delta = O1) ∧
    -- (2) Strictly positive distribution-free minimax failure bound & impossibility of
    --     certifying 100.0% win probability (< 1) from mean + variance alone
    (Z0 <ᶠ cantelliWorstCaseFailBound sig2 eps_bf16 ∧
     cantelliWorstCaseFailBound sig2 eps_bf16 ≤ᶠ cantelliWorstCaseFailBound sig2 delta ∧
     cantelliWorstCaseFailBound sig2 delta ≤ᶠ O1 ∧
     Z0 ≤ᶠ cantelliMaxCertifiableWinProb sig2 delta ∧
     cantelliMaxCertifiableWinProb sig2 delta ≤ᶠ cantelliMaxCertifiableWinProb sig2 eps_bf16 ∧
     cantelliMaxCertifiableWinProb sig2 eps_bf16 <ᶠ O1 ∧
     cantelliMaxCertifiableWinProb sig2 delta <ᶠ O1) ∧
    -- (3) Exact algebraic Cantelli completion-of-squares optimality & attainment at t* = sig2 / delta
    (Z0 <ᶠ delta →
      let t_star := sig2 /ᶠ delta
      cantelliUpper sig2 delta t_star = cantelliWorstCaseFailBound sig2 delta ∧
      (∀ t : F, delta +ᶠ t ≠ Z0 →
        cantelliUpper sig2 delta t -ᶠ cantelliWorstCaseFailBound sig2 delta =
          ((delta *ᶠ t -ᶠ sig2) *ᶠ (delta *ᶠ t -ᶠ sig2)) /ᶠ
          ((sig2 +ᶠ delta *ᶠ delta) *ᶠ ((delta +ᶠ t) *ᶠ (delta +ᶠ t))) ∧
        cantelliWorstCaseFailBound sig2 delta ≤ᶠ cantelliUpper sig2 delta t) ∧
      -- Sharp 2-point minimax zero-mean variance-sig2 tightness distribution achieving exact bound
      (let p_hit := cantelliWorstCaseFailBound sig2 delta
       let x_lo := ⁻ᶠ (sig2 /ᶠ delta)
       p_hit *ᶠ delta +ᶠ (O1 -ᶠ p_hit) *ᶠ x_lo = Z0 ∧
       p_hit *ᶠ (delta *ᶠ delta) +ᶠ (O1 -ᶠ p_hit) *ᶠ (x_lo *ᶠ x_lo) = sig2)) ∧
    -- (4) Exact finite-n Bernoulli variance specialization: strictly positive distribution-free
    --     minimax failure bound for all n >= 1
    (∀ (p : F) (n : Nat), 0 < n → Z0 <ᶠ p → p <ᶠ O1 →
      let sig_n2 := (p *ᶠ (O1 -ᶠ p)) /ᶠ fnat n
      Z0 <ᶠ sig_n2 ∧
      cantelliWorstCaseFailBound sig_n2 delta =
        (p *ᶠ (O1 -ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p) +ᶠ fnat n *ᶠ (delta *ᶠ delta)) ∧
      Z0 <ᶠ cantelliWorstCaseFailBound sig_n2 delta ∧
      cantelliMaxCertifiableWinProb sig_n2 delta <ᶠ O1) := by
  have heps_nn : Z0 ≤ᶠ eps_bf16 := OrderedField.le_trans Z0 delta eps_bf16 hdelta heps
  have hden_d_pos : Z0 <ᶠ sig2 +ᶠ delta *ᶠ delta := add_pos_of_pos_of_nonneg hsig2 (sq_nonneg delta)
  have hden_d_ne : sig2 +ᶠ delta *ᶠ delta ≠ Z0 := (ne_of_lt hden_d_pos).symm
  have hden_e_pos : Z0 <ᶠ sig2 +ᶠ eps_bf16 *ᶠ eps_bf16 :=
    add_pos_of_pos_of_nonneg hsig2 (sq_nonneg eps_bf16)
  -- (1) Complementary identity
  have hcomp : cantelliWorstCaseFailBound sig2 delta +ᶠ cantelliMaxCertifiableWinProb sig2 delta = O1 := by
    unfold cantelliWorstCaseFailBound cantelliMaxCertifiableWinProb
    rw [div_add_div_same, div_self hden_d_ne]
  -- (2) Minimax fail bound > 0 & max certifiable win prob < 1
  have hfloor_e_pos : Z0 <ᶠ cantelliWorstCaseFailBound sig2 eps_bf16 := div_pos hsig2 hden_e_pos
  have hsq_le : delta *ᶠ delta ≤ᶠ eps_bf16 *ᶠ eps_bf16 :=
    OrderedField.le_trans _ (delta *ᶠ eps_bf16) _
      (mul_le_mul_of_nonneg_left heps hdelta)
      (mul_le_mul_of_nonneg_right heps heps_nn)
  have hden_le : sig2 +ᶠ delta *ᶠ delta ≤ᶠ sig2 +ᶠ eps_bf16 *ᶠ eps_bf16 :=
    OrderedField.add_le_add_left _ _ sig2 hsq_le
  have hfloor_mono : cantelliWorstCaseFailBound sig2 eps_bf16 ≤ᶠ cantelliWorstCaseFailBound sig2 delta :=
    div_le_div_of_pos_left_denom (le_of_lt hsig2) hden_d_pos hden_le
  have hfloor_le1 : cantelliWorstCaseFailBound sig2 delta ≤ᶠ O1 := by
    apply div_le_one_of_le hden_d_pos
    have h := OrderedField.add_le_add_left Z0 (delta *ᶠ delta) sig2 (sq_nonneg delta)
    rwa [add_zero] at h
  have hwin_d_nn : Z0 ≤ᶠ cantelliMaxCertifiableWinProb sig2 delta :=
    div_nonneg (sq_nonneg delta) hden_d_pos
  have hcomp_e : cantelliWorstCaseFailBound sig2 eps_bf16 +ᶠ cantelliMaxCertifiableWinProb sig2 eps_bf16 = O1 := by
    unfold cantelliWorstCaseFailBound cantelliMaxCertifiableWinProb
    rw [div_add_div_same, div_self (ne_of_lt hden_e_pos).symm]
  have hwin_e_eq : cantelliMaxCertifiableWinProb sig2 eps_bf16 = O1 -ᶠ cantelliWorstCaseFailBound sig2 eps_bf16 := by
    rw [← hcomp_e, add_sub_cancel_left]
  have hwin_d_eq : cantelliMaxCertifiableWinProb sig2 delta = O1 -ᶠ cantelliWorstCaseFailBound sig2 delta := by
    rw [← hcomp, add_sub_cancel_left]
  have hwin_mono : cantelliMaxCertifiableWinProb sig2 delta ≤ᶠ cantelliMaxCertifiableWinProb sig2 eps_bf16 := by
    rw [hwin_d_eq, hwin_e_eq]
    apply le_of_sub_nonneg; rw [sub_sub_sub_cancel]; exact sub_nonneg_of_le hfloor_mono
  have hwin_e_lt1 : cantelliMaxCertifiableWinProb sig2 eps_bf16 <ᶠ O1 := by
    apply lt_of_sub_pos
    rw [hwin_e_eq, sub_sub_eq_add, sub_self, OrderedField.zero_add]
    exact hfloor_e_pos
  have hwin_d_lt1 : cantelliMaxCertifiableWinProb sig2 delta <ᶠ O1 :=
    lt_of_le_of_lt hwin_mono hwin_e_lt1
  -- (3) Cantelli completion of squares & 2-point minimax tightness
  have hcant : Z0 <ᶠ delta →
      let t_star := sig2 /ᶠ delta
      cantelliUpper sig2 delta t_star = cantelliWorstCaseFailBound sig2 delta ∧
      (∀ t : F, delta +ᶠ t ≠ Z0 →
        cantelliUpper sig2 delta t -ᶠ cantelliWorstCaseFailBound sig2 delta =
          ((delta *ᶠ t -ᶠ sig2) *ᶠ (delta *ᶠ t -ᶠ sig2)) /ᶠ
          ((sig2 +ᶠ delta *ᶠ delta) *ᶠ ((delta +ᶠ t) *ᶠ (delta +ᶠ t))) ∧
        cantelliWorstCaseFailBound sig2 delta ≤ᶠ cantelliUpper sig2 delta t) ∧
      (let p_hit := cantelliWorstCaseFailBound sig2 delta
       let x_lo := ⁻ᶠ (sig2 /ᶠ delta)
       p_hit *ᶠ delta +ᶠ (O1 -ᶠ p_hit) *ᶠ x_lo = Z0 ∧
       p_hit *ᶠ (delta *ᶠ delta) +ᶠ (O1 -ᶠ p_hit) *ᶠ (x_lo *ᶠ x_lo) = sig2) := by
    intro hd_pos
    intro t_star
    have hd_ne : delta ≠ Z0 := (ne_of_lt hd_pos).symm
    have hdiff : ∀ t : F, delta +ᶠ t ≠ Z0 →
        cantelliUpper sig2 delta t -ᶠ cantelliWorstCaseFailBound sig2 delta =
          ((delta *ᶠ t -ᶠ sig2) *ᶠ (delta *ᶠ t -ᶠ sig2)) /ᶠ
          ((sig2 +ᶠ delta *ᶠ delta) *ᶠ ((delta +ᶠ t) *ᶠ (delta +ᶠ t))) ∧
        cantelliWorstCaseFailBound sig2 delta ≤ᶠ cantelliUpper sig2 delta t := by
      intro t hdt_ne
      have hdt2_pos : Z0 <ᶠ (delta +ᶠ t) *ᶠ (delta +ᶠ t) := sq_pos_of_ne_zero hdt_ne
      have hdt2_ne : (delta +ᶠ t) *ᶠ (delta +ᶠ t) ≠ Z0 := (ne_of_lt hdt2_pos).symm
      have hid : cantelliUpper sig2 delta t -ᶠ cantelliWorstCaseFailBound sig2 delta =
          ((delta *ᶠ t -ᶠ sig2) *ᶠ (delta *ᶠ t -ᶠ sig2)) /ᶠ
          ((sig2 +ᶠ delta *ᶠ delta) *ᶠ ((delta +ᶠ t) *ᶠ (delta +ᶠ t))) := by
        unfold cantelliUpper cantelliWorstCaseFailBound
        rw [div_sub_div hdt2_ne hden_d_ne,
            OrderedField.mul_comm ((delta +ᶠ t) *ᶠ (delta +ᶠ t))]
        congr 1
        rw [right_distrib, OrderedField.left_distrib sig2, OrderedField.left_distrib (t *ᶠ t),
            sq_add delta t, OrderedField.left_distrib sig2, OrderedField.left_distrib sig2]
        have h1 : (t *ᶠ t) *ᶠ (delta *ᶠ delta) = (delta *ᶠ t) *ᶠ (delta *ᶠ t) := by
          rw [mul_sq_distrib, OrderedField.mul_comm (delta *ᶠ delta)]
        have h2 : sig2 *ᶠ (ftwo *ᶠ (delta *ᶠ t)) = ftwo *ᶠ ((delta *ᶠ t) *ᶠ sig2) := by
          rw [mul_left_comm sig2 ftwo, OrderedField.mul_comm sig2 (delta *ᶠ t)]
        have h3 : (delta *ᶠ t -ᶠ sig2) *ᶠ (delta *ᶠ t -ᶠ sig2) =
            ((delta *ᶠ t) *ᶠ (delta *ᶠ t) +ᶠ sig2 *ᶠ sig2) -ᶠ ftwo *ᶠ ((delta *ᶠ t) *ᶠ sig2) := by
          unfold fsub
          rw [sq_add (delta *ᶠ t) (⁻ᶠ sig2), neg_mul_neg, mul_neg, mul_neg,
              OrderedField.add_comm ((delta *ᶠ t) *ᶠ (delta *ᶠ t) +ᶠ ⁻ᶠ (ftwo *ᶠ ((delta *ᶠ t) *ᶠ sig2))),
              ← OrderedField.add_assoc, OrderedField.add_comm (sig2 *ᶠ sig2)]
        rw [h1, h2, h3]
        let S2 := sig2 *ᶠ sig2
        let SD2 := sig2 *ᶠ (delta *ᶠ delta)
        let ST2 := (t *ᶠ t) *ᶠ sig2
        let DT2 := (delta *ᶠ t) *ᶠ (delta *ᶠ t)
        let Cross := ftwo *ᶠ ((delta *ᶠ t) *ᶠ sig2)
        have hST_comm : sig2 *ᶠ (t *ᶠ t) = ST2 := OrderedField.mul_comm _ _
        rw [hST_comm]
        change ((S2 +ᶠ SD2) +ᶠ (ST2 +ᶠ DT2)) -ᶠ ((SD2 +ᶠ Cross) +ᶠ ST2) = (DT2 +ᶠ S2) -ᶠ Cross
        have hreL : (S2 +ᶠ SD2) +ᶠ (ST2 +ᶠ DT2) = (DT2 +ᶠ S2) +ᶠ (SD2 +ᶠ ST2) := by
          calc (S2 +ᶠ SD2) +ᶠ (ST2 +ᶠ DT2)
              = (S2 +ᶠ SD2) +ᶠ (DT2 +ᶠ ST2) := by rw [OrderedField.add_comm ST2 DT2]
            _ = (S2 +ᶠ DT2) +ᶠ (SD2 +ᶠ ST2) := by
                rw [OrderedField.add_assoc, add_left_comm SD2 DT2 ST2, ← OrderedField.add_assoc]
            _ = (DT2 +ᶠ S2) +ᶠ (SD2 +ᶠ ST2) := by rw [OrderedField.add_comm S2 DT2]
        have hreR : (SD2 +ᶠ Cross) +ᶠ ST2 = Cross +ᶠ (SD2 +ᶠ ST2) := by
          rw [OrderedField.add_comm SD2 Cross, OrderedField.add_assoc]
        rw [hreL, hreR, add_sub_add_right_cancel]
      have hle : cantelliWorstCaseFailBound sig2 delta ≤ᶠ cantelliUpper sig2 delta t := by
        apply le_of_sub_nonneg; rw [hid]
        exact div_nonneg (sq_nonneg _) (OrderedField.mul_pos _ _ hden_d_pos hdt2_pos)
      exact ⟨hid, hle⟩
    have ht_pos : Z0 <ᶠ t_star := div_pos hsig2 hd_pos
    have hdt_star_ne : delta +ᶠ t_star ≠ Z0 := (ne_of_lt (add_pos hd_pos ht_pos)).symm
    have hatt : cantelliUpper sig2 delta t_star = cantelliWorstCaseFailBound sig2 delta := by
      apply sub_eq_zero_iff.mp
      rw [(hdiff t_star hdt_star_ne).1]
      dsimp only [t_star]
      rw [mul_div_cancel hd_ne, sub_self, mul_zero, zero_div]
    refine ⟨hatt, hdiff, ?_⟩
    -- Sharp 2-point minimax tightness witness
    intro p_hit x_lo
    have h1mp : O1 -ᶠ p_hit = cantelliMaxCertifiableWinProb sig2 delta := hwin_d_eq.symm
    have hmean : p_hit *ᶠ delta +ᶠ (O1 -ᶠ p_hit) *ᶠ x_lo = Z0 := by
      rw [h1mp]
      dsimp only [p_hit, x_lo, cantelliWorstCaseFailBound, cantelliMaxCertifiableWinProb]
      rw [mul_neg, div_mul_eq_mul_div,
          mul_div_assoc (delta *ᶠ delta /ᶠ (sig2 +ᶠ delta *ᶠ delta)) sig2 delta,
          div_mul_eq_mul_div]
      have hsimp : (((delta *ᶠ delta) *ᶠ sig2) /ᶠ (sig2 +ᶠ delta *ᶠ delta)) /ᶠ delta =
          (sig2 *ᶠ delta) /ᶠ (sig2 +ᶠ delta *ᶠ delta) := by
        apply mul_right_cancel hd_ne
        rw [div_mul_cancel hd_ne, div_mul_eq_mul_div]
        congr 1
        rw [OrderedField.mul_comm (delta *ᶠ delta) sig2, OrderedField.mul_assoc]
      rw [hsimp, add_right_neg]
    have hvar : p_hit *ᶠ (delta *ᶠ delta) +ᶠ (O1 -ᶠ p_hit) *ᶠ (x_lo *ᶠ x_lo) = sig2 := by
      rw [h1mp]
      dsimp only [p_hit, x_lo, cantelliWorstCaseFailBound, cantelliMaxCertifiableWinProb]
      rw [neg_mul_neg, div_mul_eq_mul_div]
      have hx2 : (sig2 /ᶠ delta) *ᶠ (sig2 /ᶠ delta) = (sig2 *ᶠ sig2) /ᶠ (delta *ᶠ delta) := by
        apply mul_right_cancel (mul_ne_zero hd_ne hd_ne)
        rw [div_mul_cancel (mul_ne_zero hd_ne hd_ne)]
        calc ((sig2 /ᶠ delta) *ᶠ (sig2 /ᶠ delta)) *ᶠ (delta *ᶠ delta)
            = ((sig2 /ᶠ delta) *ᶠ delta) *ᶠ ((sig2 /ᶠ delta) *ᶠ delta) := by
              rw [OrderedField.mul_assoc (sig2 /ᶠ delta) (sig2 /ᶠ delta),
                  mul_left_comm (sig2 /ᶠ delta) delta delta,
                  ← OrderedField.mul_assoc (sig2 /ᶠ delta) delta]
          _ = sig2 *ᶠ sig2 := by rw [div_mul_cancel hd_ne]
      have hterm2 : ((delta *ᶠ delta) /ᶠ (sig2 +ᶠ delta *ᶠ delta)) *ᶠ
          ((sig2 *ᶠ sig2) /ᶠ (delta *ᶠ delta)) =
          (sig2 *ᶠ sig2) /ᶠ (sig2 +ᶠ delta *ᶠ delta) := by
        apply mul_right_cancel hden_d_ne
        rw [div_mul_cancel hden_d_ne,
            mul_right_comm ((delta *ᶠ delta) /ᶠ (sig2 +ᶠ delta *ᶠ delta)),
            div_mul_cancel hden_d_ne, mul_div_cancel (mul_ne_zero hd_ne hd_ne)]
      rw [hx2, hterm2, div_add_div_same, ← OrderedField.left_distrib sig2,
          OrderedField.add_comm (delta *ᶠ delta) sig2, ← mul_div_assoc,
          div_self hden_d_ne, mul_one]
    exact ⟨hmean, hvar⟩
  -- (4) Exact finite-n Bernoulli specialization
  have hbern : ∀ (p : F) (n : Nat), 0 < n → Z0 <ᶠ p → p <ᶠ O1 →
      let sig_n2 := (p *ᶠ (O1 -ᶠ p)) /ᶠ fnat n
      Z0 <ᶠ sig_n2 ∧
      cantelliWorstCaseFailBound sig_n2 delta =
        (p *ᶠ (O1 -ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p) +ᶠ fnat n *ᶠ (delta *ᶠ delta)) ∧
      Z0 <ᶠ cantelliWorstCaseFailBound sig_n2 delta ∧
      cantelliMaxCertifiableWinProb sig_n2 delta <ᶠ O1 := by
    intro p n hn hp0 hp1
    intro sig_n2
    have hn_pos : (Z0 : F) <ᶠ fnat n := fnat_pos_of_pos hn
    have hn_ne : (fnat n : F) ≠ Z0 := (ne_of_lt hn_pos).symm
    have hvar_pos : Z0 <ᶠ p *ᶠ (O1 -ᶠ p) := OrderedField.mul_pos p _ hp0 (sub_pos_of_lt hp1)
    have hsn_pos : Z0 <ᶠ sig_n2 := div_pos hvar_pos hn_pos
    have hden_sn_pos : Z0 <ᶠ sig_n2 +ᶠ delta *ᶠ delta :=
      add_pos_of_pos_of_nonneg hsn_pos (sq_nonneg delta)
    have hden_sn_ne : sig_n2 +ᶠ delta *ᶠ delta ≠ Z0 := (ne_of_lt hden_sn_pos).symm
    have hsimp : cantelliWorstCaseFailBound sig_n2 delta =
        (p *ᶠ (O1 -ᶠ p)) /ᶠ (p *ᶠ (O1 -ᶠ p) +ᶠ fnat n *ᶠ (delta *ᶠ delta)) := by
      unfold cantelliWorstCaseFailBound
      have hnum : fnat n *ᶠ sig_n2 = p *ᶠ (O1 -ᶠ p) := mul_div_cancel hn_ne
      have hden : fnat n *ᶠ (sig_n2 +ᶠ delta *ᶠ delta) =
          p *ᶠ (O1 -ᶠ p) +ᶠ fnat n *ᶠ (delta *ᶠ delta) := by
        rw [OrderedField.left_distrib, hnum]
      rw [← hden, ← hnum]
      exact (mul_div_mul_left hn_ne hden_sn_ne).symm
    have hfl_pos : Z0 <ᶠ cantelliWorstCaseFailBound sig_n2 delta := div_pos hsn_pos hden_sn_pos
    have hcomp_sn : cantelliWorstCaseFailBound sig_n2 delta +ᶠ cantelliMaxCertifiableWinProb sig_n2 delta = O1 := by
      unfold cantelliWorstCaseFailBound cantelliMaxCertifiableWinProb
      rw [div_add_div_same, div_self hden_sn_ne]
    have hwc_lt1 : cantelliMaxCertifiableWinProb sig_n2 delta <ᶠ O1 := by
      apply lt_of_sub_pos
      have heq : O1 -ᶠ cantelliMaxCertifiableWinProb sig_n2 delta = cantelliWorstCaseFailBound sig_n2 delta := by
        rw [← hcomp_sn, add_sub_cancel]
      rwa [heq]
    exact ⟨hsn_pos, hsimp, hfl_pos, hwc_lt1⟩
  exact ⟨hcomp, ⟨hfloor_e_pos, hfloor_mono, hfloor_le1, hwin_d_nn, hwin_mono, hwin_e_lt1, hwin_d_lt1⟩,
         hcant, hbern⟩

end FieldBasics

-- =========================================================================
-- THEOREM 16f: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations for T16a–T16e
-- =========================================================================

structure QRaw where
  num : Int
  den : Int
  den_pos : 0 < den

def qEquiv (a b : QRaw) : Prop := a.num * b.den = b.num * a.den

theorem qEquiv_refl (a : QRaw) : qEquiv a a := rfl
theorem qEquiv_symm {a b : QRaw} (h : qEquiv a b) : qEquiv b a := h.symm
theorem qEquiv_trans {a b c : QRaw} (h1 : qEquiv a b) (h2 : qEquiv b c) : qEquiv a c := by
  unfold qEquiv at *; have hdb := b.den_pos
  have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by
    calc (a.num * c.den) * b.den = (a.num * b.den) * c.den := by grind
      _ = (b.num * a.den) * c.den := by rw [h1]
      _ = (b.num * c.den) * a.den := by grind
      _ = (c.num * b.den) * a.den := by rw [h2]
      _ = (c.num * a.den) * b.den := by grind
  exact Int.eq_of_mul_eq_mul_right (Int.ne_of_gt hdb) hmul

instance qSetoid : Setoid QRaw where
  r := qEquiv
  iseqv := ⟨qEquiv_refl, qEquiv_symm, qEquiv_trans⟩

def QField : Type := Quotient qSetoid

namespace QField
def mk (n d : Int) (hd : 0 < d) : QField := Quotient.mk qSetoid ⟨n, d, hd⟩
def addRaw (a b : QRaw) : QRaw := ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def negRaw (a : QRaw) : QRaw := ⟨-a.num, a.den, a.den_pos⟩
def mulRaw (a b : QRaw) : QRaw := ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩
def invRaw (a : QRaw) : QRaw :=
  if hpos : 0 < a.num then ⟨a.den, a.num, hpos⟩
  else if hneg : a.num < 0 then ⟨-a.den, -a.num, by omega⟩
  else ⟨0, 1, by omega⟩

def qAdd : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (addRaw a b)) (fun a₁ b₁ a₂ b₂ ha hb => by
    apply Quotient.sound
    change qEquiv a₁ a₂ at ha; change qEquiv b₁ b₂ at hb; change qEquiv (addRaw a₁ b₁) (addRaw a₂ b₂)
    unfold qEquiv addRaw at *; dsimp
    have h1 : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by
      calc (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.den * b₂.den) := by grind
        _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by rw [ha]
        _ = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by grind
    have h2 : (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by
      calc (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₁.num * b₂.den) * (a₁.den * a₂.den) := by grind
        _ = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by rw [hb]
        _ = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by grind
    grind)

def qNeg : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qSetoid (negRaw a)) (fun a b hab => by
    apply Quotient.sound
    change qEquiv a b at hab; change qEquiv (negRaw a) (negRaw b)
    unfold qEquiv negRaw at *; dsimp; grind)

def qMul : QField → QField → QField :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (mulRaw a b)) (fun a₁ b₁ a₂ b₂ ha hb => by
    apply Quotient.sound
    change qEquiv a₁ a₂ at ha; change qEquiv b₁ b₂ at hb; change qEquiv (mulRaw a₁ b₁) (mulRaw a₂ b₂)
    unfold qEquiv mulRaw at *; dsimp
    calc (a₁.num * b₁.num) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.num * b₂.den) := by grind
      _ = (a₂.num * a₁.den) * (b₂.num * b₁.den) := by rw [ha, hb]
      _ = (a₂.num * b₂.num) * (a₁.den * b₁.den) := by grind)

def qInv : QField → QField :=
  Quotient.lift (fun a => Quotient.mk qSetoid (invRaw a)) (fun a b hab => by
    apply Quotient.sound
    change qEquiv a b at hab; change qEquiv (invRaw a) (invRaw b)
    unfold qEquiv invRaw at *
    have hda := a.den_pos; have hdb := b.den_pos
    by_cases hap : 0 < a.num
    · have hbp : 0 < b.num := by
        by_cases hb : 0 < b.num
        · exact hb
        · exfalso
          have hpos : 0 < a.num * b.den := Int.mul_pos hap hdb
          have hnp : b.num * a.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
          omega
      simp only [hap, hbp, ↓reduceDIte]; grind
    · by_cases han : a.num < 0
      · have hbn : b.num < 0 := by
          by_cases hb : b.num < 0
          · exact hb
          · exfalso
            have hpos : 0 < (-a.num) * b.den := Int.mul_pos (by omega) hdb
            have hnn : 0 ≤ b.num * a.den := Int.mul_nonneg (by omega) (by omega)
            have heq : (-a.num) * b.den = -(b.num * a.den) := by grind
            omega
        have hbp : ¬ 0 < b.num := by omega
        simp only [hap, han, hbp, hbn, ↓reduceDIte]; grind
      · have ha0 : a.num = 0 := by omega
        have hb0 : b.num = 0 := by
          have h0 : b.num * a.den = 0 := by rw [← hab, ha0]; simp
          rcases Int.mul_eq_zero.mp h0 with h | h
          · exact h
          · omega
        have hbp : ¬ 0 < b.num := by omega
        have hbn : ¬ b.num < 0 := by omega
        simp only [hap, han, hbp, hbn, ↓reduceDIte])

def qLe : QField → QField → Prop :=
  Quotient.lift₂ (fun a b => a.num * b.den ≤ b.num * a.den) (fun a₁ b₁ a₂ b₂ ha hb => by
    apply propext; change qEquiv a₁ a₂ at ha; change qEquiv b₁ b₂ at hb; unfold qEquiv at ha hb
    have hd1 := a₁.den_pos; have hd2 := b₁.den_pos; have hd3 := a₂.den_pos; have hd4 := b₂.den_pos
    have hp1 : 0 < a₂.den * b₂.den := Int.mul_pos hd3 hd4
    have hp2 : 0 < a₁.den * b₁.den := Int.mul_pos hd1 hd2
    have heqL : (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by
      calc (a₁.num * b₁.den) * (a₂.den * b₂.den) = (a₁.num * a₂.den) * (b₁.den * b₂.den) := by grind
        _ = (a₂.num * a₁.den) * (b₁.den * b₂.den) := by rw [ha]
        _ = (a₂.num * b₂.den) * (a₁.den * b₁.den) := by grind
    have heqR : (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by
      calc (b₁.num * a₁.den) * (a₂.den * b₂.den) = (b₁.num * b₂.den) * (a₁.den * a₂.den) := by grind
        _ = (b₂.num * b₁.den) * (a₁.den * a₂.den) := by rw [hb]
        _ = (b₂.num * a₂.den) * (a₁.den * b₁.den) := by grind
    constructor
    · intro h; have hm := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hp1)
      rw [heqL, heqR] at hm; exact Int.le_of_mul_le_mul_right hm hp2
    · intro h; have hm := Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hp2)
      rw [← heqL, ← heqR] at hm; exact Int.le_of_mul_le_mul_right hm hp1)

def qLt (x y : QField) : Prop := qLe x y ∧ ¬ qLe y x

instance instOrderedFieldQField : OrderedField QField where
  zero := mk 0 1 (by omega)
  one := mk 1 1 (by omega)
  add := qAdd
  neg := qNeg
  mul := qMul
  inv := qInv
  le := qLe
  lt := qLt
  add_comm := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    change qEquiv (addRaw a b) (addRaw b a); unfold qEquiv addRaw; dsimp; grind))
  add_assoc := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    change qEquiv (addRaw (addRaw a b) c) (addRaw a (addRaw b c)); unfold qEquiv addRaw; dsimp; grind))
  zero_add := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    change qEquiv (addRaw ⟨0, 1, by omega⟩ a) a; unfold qEquiv addRaw; dsimp; grind))
  add_left_neg := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    change qEquiv (addRaw (negRaw a) a) ⟨0, 1, by omega⟩; unfold qEquiv addRaw negRaw; dsimp; grind))
  mul_comm := fun x y => Quotient.inductionOn₂ x y (fun a b => Quotient.sound (by
    change qEquiv (mulRaw a b) (mulRaw b a); unfold qEquiv mulRaw; dsimp; grind))
  mul_assoc := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    change qEquiv (mulRaw (mulRaw a b) c) (mulRaw a (mulRaw b c)); unfold qEquiv mulRaw; dsimp; grind))
  one_mul := fun x => Quotient.inductionOn x (fun a => Quotient.sound (by
    change qEquiv (mulRaw ⟨1, 1, by omega⟩ a) a; unfold qEquiv mulRaw; dsimp; grind))
  left_distrib := fun x y z => Quotient.inductionOn₃ x y z (fun a b c => Quotient.sound (by
    change qEquiv (mulRaw a (addRaw b c)) (addRaw (mulRaw a b) (mulRaw a c))
    unfold qEquiv mulRaw addRaw; dsimp; grind))
  mul_inv_cancel := fun x hne => Quotient.inductionOn x (fun a hnea => by
    apply Quotient.sound
    change qEquiv (mulRaw a (invRaw a)) ⟨1, 1, by omega⟩
    unfold qEquiv mulRaw invRaw
    have hda := a.den_pos
    have ha0 : a.num ≠ 0 := by
      intro hz; apply hnea; apply Quotient.sound
      change qEquiv a ⟨0, 1, by omega⟩; unfold qEquiv; dsimp; rw [hz]; simp
    by_cases hp : 0 < a.num
    · simp only [hp, ↓reduceDIte]; grind
    · have hn : a.num < 0 := by omega
      simp only [hp, hn, ↓reduceDIte]; grind) hne
  zero_ne_one := by
    intro h; have heq := Quotient.exact h; change qEquiv ⟨0, 1, by omega⟩ ⟨1, 1, by omega⟩ at heq
    unfold qEquiv at heq; dsimp at heq; omega
  le_refl := fun x => Quotient.inductionOn x (fun a => Int.le_refl _)
  le_trans := fun x y z => Quotient.inductionOn₃ x y z (fun a b c hab hbc => by
    change a.num * b.den ≤ b.num * a.den at hab
    change b.num * c.den ≤ c.num * b.den at hbc
    change a.num * c.den ≤ c.num * a.den
    have hda := a.den_pos; have hdb := b.den_pos; have hdc := c.den_pos
    have h1 := Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hdc)
    have h2 := Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt hda)
    have ht : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
      have ha1 : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by grind
      have ha2 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by grind
      have ha3 : (c.num * b.den) * a.den = (c.num * a.den) * b.den := by grind
      omega
    exact Int.le_of_mul_le_mul_right ht hdb)
  le_antisymm := fun x y => Quotient.inductionOn₂ x y (fun a b hab hba => by
    apply Quotient.sound
    change a.num * b.den ≤ b.num * a.den at hab
    change b.num * a.den ≤ a.num * b.den at hba
    change qEquiv a b; unfold qEquiv; omega)
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  le_total := fun x y => Quotient.inductionOn₂ x y (fun a b => Int.le_total _ _)
  add_le_add_left := fun x y z => Quotient.inductionOn₃ x y z (fun a b c hab => by
    change a.num * b.den ≤ b.num * a.den at hab
    change (c.num * a.den + a.num * c.den) * (c.den * b.den) ≤
           (c.num * b.den + b.num * c.den) * (c.den * a.den)
    have hcc : 0 < c.den * c.den := Int.mul_pos c.den_pos c.den_pos
    have hmul := Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hcc)
    have hL : (c.num * a.den + a.num * c.den) * (c.den * b.den) =
              c.num * c.den * a.den * b.den + (a.num * b.den) * (c.den * c.den) := by grind
    have hR : (c.num * b.den + b.num * c.den) * (c.den * a.den) =
              c.num * c.den * a.den * b.den + (b.num * a.den) * (c.den * c.den) := by grind
    omega)
  mul_nonneg := fun x y => Quotient.inductionOn₂ x y (fun a b ha hb => by
    change 0 * a.den ≤ a.num * 1 at ha; change 0 * b.den ≤ b.num * 1 at hb
    change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
    have h1 : 0 ≤ a.num := by omega
    have h2 : 0 ≤ b.num := by omega
    have h3 : 0 ≤ a.num * b.num := Int.mul_nonneg h1 h2
    omega)
  mul_pos := fun x y => Quotient.inductionOn₂ x y (fun a b ha hb => by
    rcases ha with ⟨ha1, ha2⟩; rcases hb with ⟨hb1, hb2⟩
    change 0 * a.den ≤ a.num * 1 at ha1; change ¬ a.num * 1 ≤ 0 * a.den at ha2
    change 0 * b.den ≤ b.num * 1 at hb1; change ¬ b.num * 1 ≤ 0 * b.den at hb2
    have h1 : 0 < a.num := by omega
    have h2 : 0 < b.num := by omega
    have h3 : 0 < a.num * b.num := Int.mul_pos h1 h2
    refine ⟨by change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1; omega, ?_⟩
    change ¬ (a.num * b.num) * 1 ≤ 0 * (a.den * b.den); omega)

end QField

theorem theorem16f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, QField.instOrderedFieldQField, OrderedField.zero_ne_one⟩

-- Direct QField non-vacuity witnesses instantiating EVERY theorem T16a–T16e
section QFieldWitnesses

local infixl:65 " +ᶠ " => OrderedField.add
local infixl:65 " -ᶠ " => fsub
local infixl:70 " *ᶠ " => OrderedField.mul
local infixl:70 " /ᶠ " => fdiv
local infixl:50 " ≤ᶠ " => OrderedField.le
local infixl:50 " <ᶠ " => OrderedField.lt

private abbrev qmk (n d : Int) (hd : 0 < d := by decide) : QField := QField.mk n d hd

private theorem q_le {a b : QRaw} (h : a.num * b.den ≤ b.num * a.den) :
    OrderedField.le (F := QField) (Quotient.mk qSetoid a) (Quotient.mk qSetoid b) := h

private theorem q_lt {a b : QRaw} (h : a.num * b.den < b.num * a.den) :
    OrderedField.lt (F := QField) (Quotient.mk qSetoid a) (Quotient.mk qSetoid b) :=
  ⟨Int.le_of_lt h, fun hle => by change b.num * a.den ≤ a.num * b.den at hle; omega⟩

private theorem q_eq {a b : QRaw} (h : a.num * b.den = b.num * a.den) :
    (Quotient.mk qSetoid a : QField) = (Quotient.mk qSetoid b : QField) :=
  Quotient.sound h

theorem witness16a_e20_horizon_cliff_qfield :
    let p1 := qmk 682 781
    let p2 := qmk 99 781
    let a1 := qmk 679 682
    let a2 := qmk 86 99
    let g1 := qmk 2 682
    let m0 := qmk 1 20
    let c2 := qmk 7 101376
    let L_tr := qmk 1024 1
    let L_ev := qmk 2048 1
    let d_exit := exitPressure (qmk 1 1) (qmk 976 1000) (qmk 5 2) (qmk 3 2)
      (qmk 1 1) (qmk 10 1) (qmk 1 2) (qmk 26 100)
    -- Short horizon improves (679/682 -> 681/682), long horizon drops (86/99 -> 79/99),
    -- continuation margin crosses zero, and pooled accuracy strictly drops!
    Z0 <ᶠ d_exit ∧
    d_exit = (O1 : QField) ∧
    shortAcc a1 g1 Z0 <ᶠ shortAcc a1 g1 d_exit ∧
    longAcc a2 c2 L_tr L_ev d_exit <ᶠ longAcc a2 c2 L_tr L_ev Z0 ∧
    contMargin m0 c2 L_tr L_ev d_exit <ᶠ (Z0 : QField) ∧
    pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev d_exit <ᶠ
      pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev Z0 := by
  intro p1 p2 a1 a2 g1 m0 c2 L_tr L_ev d_exit
  have hdrv := theorem16a_oversharpening_exit_pressure
    (qmk 1 1) (qmk 976 1000) (qmk 5 2) (qmk 3 2) (qmk 1 1)
    (qmk 10 1) (qmk 1 2) (qmk 26 100) a1 a2 g1 c2 L_tr L_ev
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hd_eq : d_exit = (O1 : QField) := q_eq (by decide)
  have hmain := theorem16a_truncated_horizon_premature_exit_cliff
    p1 p2 a1 a2 g1 m0 c2 L_tr L_ev Z0 d_exit
    (q_le (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) hdrv.1
  have hshort_lt : shortAcc a1 g1 Z0 <ᶠ shortAcc a1 g1 d_exit :=
    hmain.1.2.mpr (q_lt (by decide))
  have hmarg_neg : contMargin m0 c2 L_tr L_ev d_exit <ᶠ (Z0 : QField) := by
    apply (hmain.2.2.1.2.1 d_exit).mpr
    rw [hd_eq]
    exact q_lt (by decide)
  have hpool_lt : pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev d_exit <ᶠ
      pooledAcc p1 p2 a1 a2 g1 c2 L_tr L_ev Z0 :=
    hmain.2.2.2.2.2.mpr (q_lt (by decide))
  exact ⟨hdrv.1, hd_eq, hshort_lt, hmain.2.1.2.2.1, hmarg_neg, hpool_lt⟩

theorem witness16b_bounded_jsd_and_kl_decomp_qfield :
    let lam := qmk 1 4
    let delta := qmk 1 1
    let tau0 := qmk 1 2
    let M := qmk 278 100
    let x1 := qmk 3 1
    let x2 := qmk 843 100
    let D_smooth : QField → QField := fun x => M *ᶠ (fpos x /ᶠ (fpos x +ᶠ O1))
    -- Exact 6-decimal ov_kl receipts (e20_stage3_v1/e20_tail_opkl_summary.json vs
    -- e19_stage23_v1/e19_tail_opkl_summary.json):
    -- E20 init 0.079449 -> final 0.066284 (gA_s3 = 0.013165),
    -- E19 init 0.077465 -> final 0.063493 (gB_s3 = 0.013972).
    let klA_s2 := qmk 79449 1000000
    let klB_s2 := qmk 77465 1000000
    let gA_s3 := qmk 13165 1000000
    let gB_s3 := qmk 13972 1000000
    let dTot := (klA_s2 -ᶠ gA_s3) -ᶠ (klB_s2 -ᶠ gB_s3)
    let dS2 := klA_s2 -ᶠ klB_s2
    -- (1) Smooth sub-ceiling bounded divergence D_smooth < M (modeling 4*JSD < 4 ln 2)
    --     has bounded-range secant decay strictly below Huber-FKL's lam * delta on [3.0, 8.43],
    --     cappedDiv M has zero restoring force, while Huber-FKL preserves exact 1/4 > 0
    secantForce (fun x => huberExcessLoss lam delta tau0 (D_smooth x)) x1 x2 ≤ᶠ
      (lam *ᶠ delta) *ᶠ ((M -ᶠ tau0) /ᶠ (x2 -ᶠ x1)) ∧
    secantForce (fun x => huberExcessLoss lam delta tau0 (D_smooth x)) x1 x2 <ᶠ lam *ᶠ delta ∧
    secantForce (fun x => huberExcessLoss lam delta tau0 (cappedDiv M x)) x1 x2 = (Z0 : QField) ∧
    secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 = lam *ᶠ delta ∧
    Z0 <ᶠ secantForce (fun x => huberExcessLoss lam delta tau0 x) x1 x2 ∧
    -- (2) E20 Stage-2 Plan A1 accounts for 1984/2791 = 71.086% > 71% of exact ov_kl deficit
    dS2 = qmk 1984 1000000 ∧
    dTot = qmk 2791 1000000 ∧
    qmk 71 100 <ᶠ dS2 /ᶠ dTot := by
  intro lam delta tau0 M x1 x2 D_smooth klA_s2 klB_s2 gA_s3 gB_s3 dTot dS2
  have hM_pos : (Z0 : QField) <ᶠ M := q_lt (by decide)
  have hD_ub : ∀ x : QField, D_smooth x ≤ᶠ M := by
    intro x
    have hp : Z0 ≤ᶠ fpos x := fpos_nonneg x
    have hden : Z0 <ᶠ fpos x +ᶠ O1 := add_pos_of_nonneg_of_pos hp zero_lt_one
    have hfrac : fpos x /ᶠ (fpos x +ᶠ O1) ≤ᶠ O1 := by
      apply div_le_one_of_le hden
      have h := OrderedField.add_le_add_left Z0 O1 (fpos x) (le_of_lt zero_lt_one)
      rwa [add_zero] at h
    have hm := mul_le_mul_of_nonneg_left hfrac (le_of_lt hM_pos)
    rw [mul_one] at hm
    exact hm
  have hsat := theorem16b_bounded_divergence_tail_saturation
    lam delta tau0 M D_smooth
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) hD_ub
  have hx1_nn : (Z0 : QField) ≤ᶠ x1 := q_le (by decide)
  have hx2_nn : (Z0 : QField) ≤ᶠ x2 := q_le (by decide)
  have hDx1 : D_smooth x1 = M *ᶠ (x1 /ᶠ (x1 +ᶠ O1)) := by
    dsimp only [D_smooth]; rw [fpos_eq_self hx1_nn]
  have hDx2 : D_smooth x2 = M *ᶠ (x2 /ᶠ (x2 +ᶠ O1)) := by
    dsimp only [D_smooth]; rw [fpos_eq_self hx2_nn]
  have hD1_ge : tau0 ≤ᶠ D_smooth x1 := by rw [hDx1]; exact q_le (by decide)
  have hD12 : D_smooth x1 ≤ᶠ D_smooth x2 := by rw [hDx1, hDx2]; exact q_le (by decide)
  have hdecay := hsat.1.1 x1 x2 (q_lt (by decide)) hD1_ge hD12
  have hdecay_le : secantForce (fun x => huberExcessLoss lam delta tau0 (D_smooth x)) x1 x2 ≤ᶠ
      (lam *ᶠ delta) *ᶠ ((M -ᶠ tau0) /ᶠ (x2 -ᶠ x1)) :=
    OrderedField.le_trans _ _ _ hdecay.1 hdecay.2.1
  have hdecay_lt : secantForce (fun x => huberExcessLoss lam delta tau0 (D_smooth x)) x1 x2 <ᶠ
      lam *ᶠ delta :=
    hdecay.2.2 (q_lt (by decide))
  have hbdd0 := hsat.2.1 x1 x2 (q_le (by decide)) (q_lt (by decide))
  have hunb := hsat.2.2.1 x1 x2 (q_le (by decide)) (q_lt (by decide))
  have hattr := theorem16b_stage2_stage3_kl_attribution klA_s2 klB_s2 gA_s3 gB_s3
  have hklA : klA_s2 -ᶠ gA_s3 = qmk 66284 1000000 := q_eq (by decide)
  have hklB : klB_s2 -ᶠ gB_s3 = qmk 63493 1000000 := q_eq (by decide)
  have hdS2_eq : dS2 = qmk 1984 1000000 := q_eq (by decide)
  have hdTot_eq : dTot = qmk 2791 1000000 := by
    dsimp only [dTot]; rw [hklA, hklB]; exact q_eq (by decide)
  have hshare : qmk 71 100 <ᶠ dS2 /ᶠ dTot := by
    have hdtot_pos : Z0 <ᶠ dTot := by rw [hdTot_eq]; exact q_lt (by decide)
    apply (hattr.2.2.1 hdtot_pos (qmk 71 100)).mpr
    change qmk 71 100 *ᶠ dTot <ᶠ dS2
    rw [hdTot_eq, hdS2_eq]
    exact q_lt (by decide)
  exact ⟨hdecay_le, hdecay_lt, hbdd0, hunb.2.1, hunb.2.2.2, hdS2_eq, hdTot_eq, hshare⟩

theorem witness16c_attn_q_pareto_inversion_qfield :
    let aKV := qmk 3 2
    let gQ := qmk 1 2
    let aKV_l := qmk 1 4
    let gQ_l := qmk 5 4
    let db := qmk 1 1
    let dShort := deltaE aKV gQ db
    let dLong := deltaE aKV_l gQ_l db
    let lam_star := paretoThreshold aKV gQ aKV_l gQ_l
    dShort <ᶠ (Z0 : QField) ∧
    (Z0 : QField) <ᶠ dLong ∧
    lam_star = qmk 1 2 ∧
    (∃ lam1 lam2 : QField,
      Z0 <ᶠ lam1 ∧ lam1 <ᶠ lam_star ∧ lam_star <ᶠ lam2 ∧ lam2 <ᶠ (O1 : QField) ∧
      mixDeltaE lam1 dShort dLong <ᶠ Z0 ∧ Z0 <ᶠ mixDeltaE lam2 dShort dLong) := by
  intro aKV gQ aKV_l gQ_l db dShort dLong lam_star
  have h := theorem16c_query_routing_horizon_tradeoff aKV gQ aKV_l gQ_l db (q_lt (by decide))
  have hinv := h.2.2.2 (q_lt (by decide)) (q_lt (by decide))
  have hls : lam_star = qmk 1 2 := q_eq (by decide)
  exact ⟨hinv.1.1, hinv.1.2, hls, hinv.2.2.2.2.2.2.1⟩

theorem witness16d_e21_saturation_antiproxy_qfield :
    -- Exact MMLU-STEM-200 avg@3 (600 total gens) partition:
    -- 78% non-Eng/CS (468 gens: U 48/468 err, E21-C2 43/468 err) +
    -- 22% Eng+CS (132 gens = 90 Eng + 42 CS: U 23/132 err [109/132], E21-C2 29/132 err [103/132])
    -- Total risk: U 71/600 (529/600) < E21-C2 72/600 (528/600)
    let w1 := qmk 78 100
    let w2 := qmk 22 100
    let r1_0 := qmk 48 468
    let r2_0 := qmk 23 132
    let r1_1 := qmk 43 468
    let r2_1 := qmk 29 132
    r1_1 <ᶠ r1_0 ∧
    weightedRisk w1 w2 r1_0 r2_0 = qmk 71 600 ∧
    weightedRisk w1 w2 r1_1 r2_1 = qmk 72 600 ∧
    weightedRisk w1 w2 r1_0 r2_0 <ᶠ weightedRisk w1 w2 r1_1 r2_1 := by
  intro w1 w2 r1_0 r2_0 r1_1 r2_1
  let r1_star := qmk 8 100
  let eps1 := qmk 25 1000
  have h := theorem16d_short_horizon_kl_antiproxy_under_saturation
    w1 w2 r1_star r1_0 r2_0 r1_1 r2_1 eps1
    (q_lt (by decide)) (q_lt (by decide))
    (q_le (by decide)) (q_le (by decide))
  have hbif := h.2.2.2.1 (q_lt (by decide)) (q_lt (by decide))
  have hR0 : weightedRisk w1 w2 r1_0 r2_0 = qmk 71 600 := q_eq (by decide)
  have hR1 : weightedRisk w1 w2 r1_1 r2_1 = qmk 72 600 := q_eq (by decide)
  exact ⟨hbif.1, hR0, hR1, hbif.2.2⟩

theorem witness16e_bernoulli_var_and_cantelli_qfield :
    -- se1 = 2897/10000 (0.2897 pp) is pooled single-model SE_1(3) (Unsloth single-model
    -- SE_1(3) = 0.292 pp; paired two-model difference SE is larger, ~sqrt(2) * SE_1,
    -- verified 0.35 pp in e20_vs_unsloth_paired_audit.json).
    let p := qmk 1 2
    let se1 := qmk 2897 10000
    let sig2 := se1 *ᶠ se1
    let eps_bf16 := qmk 99 100
    let delta := qmk 40 100
    -- (1) Exact n=3 unbiased variance & 2/3 naive underestimation
    binom3Sum p (unbiasedVarEst 3) = p *ᶠ (O1 -ᶠ p) ∧
    binom3Sum p (naiveVarEst 3) = (ftwo /ᶠ fthree) *ᶠ (p *ᶠ (O1 -ᶠ p)) ∧
    binom3Sum p (naiveVarEst 3) <ᶠ p *ᶠ (O1 -ᶠ p) ∧
    -- (2) Sharp distribution-free (2-point minimax) second-moment Cantelli failure bound > 0
    --     and max certifiable distribution-free win prob < 1 under BF16 headroom
    --     (light-tailed Gaussian/Binomial distributions can have smaller tail failure prob)
    Z0 <ᶠ cantelliWorstCaseFailBound sig2 eps_bf16 ∧
    qmk 78 1000 <ᶠ cantelliWorstCaseFailBound sig2 eps_bf16 ∧
    cantelliMaxCertifiableWinProb sig2 delta <ᶠ (O1 : QField) ∧
    cantelliMaxCertifiableWinProb sig2 eps_bf16 <ᶠ (O1 : QField) := by
  intro p se1 sig2 eps_bf16 delta
  have hb := theorem16e_unbiased_bernoulli_variance_and_n3_exact p
  have hc := theorem16e_cantelli_saturation_win_ceiling sig2 delta eps_bf16
    (q_lt (by decide)) (q_le (by decide)) (q_le (by decide))
  have hgt78 : qmk 78 1000 <ᶠ cantelliWorstCaseFailBound sig2 eps_bf16 := q_lt (by decide)
  exact ⟨hb.2.2.1, hb.2.2.2.1, hb.2.2.2.2.2 (q_lt (by decide)) (q_lt (by decide)),
         hc.2.1.1, hgt78, hc.2.1.2.2.2.2.2.2, hc.2.1.2.2.2.2.2.1⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 16g: Concrete Empirical & Rational Witnesses (0 Axioms via decide)
-- =========================================================================

theorem theorem16g_concrete_empirical_witnesses :
    -- (1) T16a E20 Over-Sharpening & Truncated-Horizon Cliff (Boundary Law #19):
    --     MATH <256: 681/682 > 679/682; MATH [1024,2048) paired: E20 79/99 < U 86/99 < E19 88/99;
    --     density ratio across 1024 boundary: 43/80 = 0.5375x < 55/100 on the E19-paired
    --     1,486-gen MATH subset (full 1,500-gen ratio is 49/82 = 0.598x);
    --     shortened losses: 25/29 > 86/100
    ((679 : Int) < 681 ∧
     (79 : Int) < 86 ∧ (86 : Int) < 88 ∧
     (43 : Int) * 100 < 55 * 80 ∧
     (86 : Int) * 29 < 25 * 100) ∧
    -- (2) T16b Bounded 4*JSD Tail Secant Decay & Stage-2 KV Leverage (Boundary Law #20):
    --     Exact 6-decimal ov_kl receipts (e20_stage3_v1/e20_tail_opkl_summary.json vs
    --     e19_stage23_v1/e19_tail_opkl_summary.json):
    --     E20 init 0.079449 -> final 0.066284, E19 init 0.077465 -> final 0.063493;
    --     E20 Stage-2 Plan A1 accounts for 1984/2791 = 71.086% > 71% of ov_kl deficit;
    --     fw_max ordering: E20 843/100 > E21-C2 774/100 > E19 716/100 > 278/100 (> 4 ln 2)
    ((71 : Int) * 2791 < 1984 * 100 ∧
     (278 : Int) < 716 ∧ (716 : Int) < 774 ∧ (774 : Int) < 843) ∧
    -- (3) T16c S2-18SWA Query-Routing Horizon Trade-Off (Boundary Law #21):
    --     Short/KL wins vs Unsloth: val_128 comp 143045 < 150222, fw_max 7946 < 8634,
    --     MBPP+ 59/64 > 56/64; YET Stage-2 donor drop & Stage-3 partial recovery on
    --     OOD AIME Math (e21_ood_s2_l23_v1: 43/64, e21_ood_s2_18swa_v1: 44/64,
    --     e21_ood_c2_v1: 45/64, e21_ood_unsloth_v1: 48/64): 43 < 44 < 45 < 48
    ((143045 : Int) < 150222 ∧
     (7946 : Int) < 8634 ∧
     (56 : Int) < 59 ∧
     (43 : Int) < 44 ∧ (44 : Int) < 45 ∧ (45 : Int) < 48) ∧
    -- (4) T16d E21-C2 Short-Horizon KL Anti-Proxy Under Saturation (Boundary Law #22):
    --     Non-long STEM 425/468 > 420/468 & short MATH 681/682 > 679/682,
    --     YET MATH >=2048 10/18 < 14/18, MMLU Eng 68/90 < 72/90,
    --     and exact 3-bench Macro avg@3 (LCM denom 369000):
    --     E21-C2 pess (348480) < E21-C2 opt (348980) < E20 (349222) < Unsloth (350829)
    ((420 : Int) < 425 ∧
     (679 : Int) < 681 ∧
     (10 : Int) < 14 ∧
     (68 : Int) < 72 ∧
     (1445 : Int) * 82 + 528 * 205 + 487 * 250 = 348480 ∧
     (1445 : Int) * 82 + 528 * 205 + 489 * 250 = 348980 ∧
     (1451 : Int) * 82 + 528 * 205 + 488 * 250 = 349222 ∧
     (1462 : Int) * 82 + 529 * 205 + 490 * 250 = 350829 ∧
     (348480 : Int) < 348980 ∧ (348980 : Int) < 349222 ∧ (349222 : Int) < 350829) ∧
    -- (5) T16e Finite-n Variance & Distribution-Free Minimax Cantelli Certificate:
    --     MMLU-200 variance share (782/3)^2 / 292^2 > 7/10 (0.292 pp is Unsloth's
    --     single-model SE_1(3));
    --     BF16 MMLU 175/200 (= 525/600) < U 529/600;
    --     pooled single-model SE_1(3) = 2897/10000 (0.2897 pp; paired two-model difference
    --     SE is larger, ~sqrt(2) * SE_1, verified 0.35 pp in e20_vs_unsloth_paired_audit.json)
    --     with BF16 headroom 99/100 gives sharp distribution-free (2-point minimax)
    --     second-moment Cantelli failure bound sigma^2/(sigma^2 + Delta^2) > 78/1000 > 0
    --     (no distribution-free second-moment certificate can certify P(win) > Delta^2/(sigma^2+Delta^2)
    --     nor 100.0%, while specific light-tailed Gaussian/Binomial distributions can have much
    --     smaller tail failure probability);
    --     naive plug-in at n=3 factor 2/3 < 1 (-33.3% bias)
    ((7 : Int) * 9 * (292 * 292) < 10 * (782 * 782) ∧
     (175 : Int) * 600 < 529 * 200 ∧
     (78 : Int) * (2897 * 2897 + 9900 * 9900) < 1000 * (2897 * 2897) ∧
     (2 : Int) < 3) := by
  decide

#print axioms theorem16a_truncated_horizon_premature_exit_cliff
#print axioms theorem16a_oversharpening_exit_pressure
#print axioms theorem16b_bounded_divergence_tail_saturation
#print axioms theorem16b_stage2_stage3_kl_attribution
#print axioms theorem16c_query_routing_horizon_tradeoff
#print axioms theorem16d_short_horizon_kl_antiproxy_under_saturation
#print axioms theorem16e_unbiased_bernoulli_variance_and_n3_exact
#print axioms theorem16e_cantelli_saturation_win_ceiling
#print axioms theorem16f_qfield_nonvacuity
#print axioms witness16a_e20_horizon_cliff_qfield
#print axioms witness16b_bounded_jsd_and_kl_decomp_qfield
#print axioms witness16c_attn_q_pareto_inversion_qfield
#print axioms witness16d_e21_saturation_antiproxy_qfield
#print axioms witness16e_bernoulli_var_and_cantelli_qfield
#print axioms theorem16g_concrete_empirical_witnesses

end Pillar16
