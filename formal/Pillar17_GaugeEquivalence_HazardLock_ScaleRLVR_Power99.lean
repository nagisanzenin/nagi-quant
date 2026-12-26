/-
  Pillar17_GaugeEquivalence_HazardLock_ScaleRLVR_Power99.lean
  Formal Verification of Stock-GGUF Exact Bilinear Gauge Invariance & Clipped AM-GM
  Optimal Balancing, Zero-Donor Monotone Upgrade Dominance & Two-Sided Adjoint-Weighted
  (G ⊗ H) Ranking Reversal, Exact Stopping-Hazard Chain-Rule Decomposition &
  Reasoning-Horizon Lock, Scale-Space Advantage-Weighted RLVR (GRPO-Scale) Breaking the
  Teacher Distillation Ceiling, and Two-Level Paired Variance Decomposition & Exact 99%
  Win-Probability Certification Law:

    T17a. Stock-GGUF Exact Bilinear Gauge Invariance & Closed-Form AM-GM Optimal Balancing:
          (i) SwiGLU Up <-> Down bilinear invariance (scalar & multi-channel sum), GGML Q4_K
              non-negative scale/min sign-orientation preservation for s > 0 (vs. sign flip
              for s < 0), exact sqrt-free completion-of-squares E(u) - 2m = (beta*u - m)^2/(beta*u),
              strict AM-GM gain at u = 1 iff alpha != beta, and clipped FP16 window
              [u_min, u_max] monotone convex improvement over unbalanced u = 1;
          (ii) GQA group-shared bilinear VO-gauge & Global-NoPE QK-gauge invariance across
               all G query heads sharing one KV head (general n-dim diagonal & 2x2 GL_2(F)),
               orthogonal VO-gauge KV-cache l2-norm preservation, exact RoPE centralizer
               characterization (A*J = J*A <-> A = M(a,b)), universal RoPE commutation, and
               pre-RoPE absorbed inner-product invariance under unit RoPE rotations.
    T17b. Zero-Donor Monotone Upgrade Dominance & Two-Sided Adjoint (G ⊗ H) Ranking Reversal:
          (i) Donor-funded upgrade risk change Delta_donor - Delta_KV (strict regression iff
              Delta_KV < Delta_donor, Law #21) vs. Zero-Donor Deployed-Stream Monotone Gating
              exact positive-gain decomposition, unconditional dominance <=, and strict < iff
              at least one upgraded/gauged block strictly improves;
          (ii) Myopic (G = I) vs. Two-Sided Adjoint (G = diag(g1, g2), 0 < g2 < g1) 2-channel
               CDQuant ranking reversal: exact necessary & sufficient window
               (g2 / g1) * Delta2 < Delta1 < Delta2, constructive non-emptiness, and exact
               end-to-end true-loss regret eliminated g1 * Delta1 - g2 * Delta2 > 0.
    T17c. Exact Stopping-Hazard Chain-Rule Decomposition & Reasoning-Horizon Collapse / Lock:
          Binary exit event h in (0, 1) + continuation weights summing to 1: exact joint
          probability normalization, exact additive log-ratio KL chain-rule split
          KL_Bern(h* || h) + (1 - h*) * KL_cont, exact rational Pearson chi^2 chain-rule
          split chi^2_Bern(h* || h) + ((1 - h*)^2 / (1 - h)) * chi^2_cont >= 0, strict
          geometric horizon 1/h & K-check survival (1 - h)^K collapse for h > h*, and
          simultaneous short + long horizon dominance under Hazard-Locked Forking Optimization
          (0 < h_lock <= h* < 1, A_short' >= A_short, Delta_verify' > Delta_verify > 0).
    T17d. Scale-Space Advantage-Weighted RLVR (GRPO-Scale) Breaking the Teacher Ceiling:
          (i) Pure teacher-distillation ceiling E_q[R] - R_bar <= sum |q_i - p_i|*|R_i - R_bar|,
              collapsing to R_bar at q = p;
          (ii) Verifiable advantage tilt pi_i = p_i * (1 + eta * (R_i - R_bar)) (eta > 0,
               1 + eta * (R_i - R_bar) >= 0): exact probability simplex validity (pi_i >= 0,
               sum pi_i = 1), exact variance-gain identity E_pi[R] - R_bar = eta * Var_p(R),
               strict breakthrough E_pi[R] > R_bar iff non-degenerate active reward variance,
               and binary pass/fail R in {0, 1} specialization E_pi[R] - p = eta * p * (1 - p) > 0.
    T17e. Two-Level Paired Variance Decomposition, Fixed-N Floor & Exact 99% Win-Probability Law:
          (i) V(N, K) = (sigma_b^2 + sigma_w^2 / K) / N: strict monotonicity in N and K,
              irreducible fixed-N asymptote sigma_b^2 / N <= V(N, K) (< iff sigma_w^2 > 0),
              finite-K impossibility whenever Delta^2 < z_alpha^2 * (sigma_b^2 / N), exact
              parametric Gaussian SNR (N and K) thresholds (z_{0.99} guard 233/100 -> 54289/10000),
              and exact distribution-free 2-point minimax Cantelli threshold
              cantelliWorstCaseFailBound(V(N,K), Delta) <= eps_fail <-> ((1-eps_fail)/eps_fail)*V <= Delta^2
              (specifically 99 * V(N, K) <= Delta^2 at eps_fail = 1/100);
          (ii) Exact 1/9-weighted 3-Benchmark Macro-Average Two-Level Variance decomposition
               under unequal prompt counts (N1, N2, N3) and uniform prompt-scale factor s_N.
    T17f. Non-Vacuity Certification on Exact Rationals (QField) + Direct QField Instantiations
          for all 5 Theorems (T17a–T17e).
    T17g. Concrete Empirical & Rational Witnesses (Zero-Donor +11.20 MiB vs -14.625 MiB Stage-2
          Byte Receipts, L0..3 VO-Gauge 4/4 MSE Reduction, E20 Stopping-Hazard & Verification
          Marker Drop, Paired Two-Level ANOVA & 99% Power Certification; 0 Axioms via `decide`).

  Zero external dependencies (pure Lean 4.37.1 core), zero unproved placeholders,
  zero custom axioms.
-/

set_option linter.unusedVariables true

namespace Pillar17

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

structure Vec2 (F : Type) where
  x : F
  y : F

structure Mat2 (F : Type) where
  m11 : F
  m12 : F
  m21 : F
  m22 : F

section FieldBasics
variable {F : Type} [OrderedField F]

notation "Z0" => OrderedField.zero
notation "O1" => OrderedField.one
def fsub (a b : F) : F := OrderedField.add a (OrderedField.neg b)
def fdiv (a b : F) : F := OrderedField.mul a (OrderedField.inv b)
def ftwo : F := OrderedField.add O1 O1
def fthree : F := OrderedField.add ftwo O1
def fnine : F := OrderedField.mul fthree fthree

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

def fpow (x : F) : Nat → F
  | 0 => O1
  | k + 1 => fpow x k *ᶠ x

open Classical in
noncomputable def fmax (a b : F) : F := if a ≤ᶠ b then b else a

open Classical in
noncomputable def fmin (a b : F) : F := if a ≤ᶠ b then a else b

noncomputable def fpos (a : F) : F := fmax Z0 a

noncomputable def fclip (lo hi x : F) : F := fmin hi (fmax lo x)

open Classical in
noncomputable def fabs (a : F) : F := if Z0 ≤ᶠ a then a else ⁻ᶠ a

-- -------------------------------------------------------------------------
-- Core Algebraic & Order Lemmas (All Internal Helpers Marked `private`)
-- -------------------------------------------------------------------------

private theorem add_zero (a : F) : a +ᶠ Z0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

private theorem add_right_neg (a : F) : a +ᶠ (⁻ᶠa) = Z0 := by
  rw [OrderedField.add_comm, OrderedField.add_left_neg]

private theorem mul_one (a : F) : a *ᶠ O1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

private theorem right_distrib (a b c : F) : (a +ᶠ b) *ᶠ c = a *ᶠ c +ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

private theorem add_left_comm (a b c : F) : a +ᶠ (b +ᶠ c) = b +ᶠ (a +ᶠ c) := by
  rw [← OrderedField.add_assoc, OrderedField.add_comm a b, OrderedField.add_assoc]

private theorem add_right_comm (a b c : F) : (a +ᶠ b) +ᶠ c = (a +ᶠ c) +ᶠ b := by
  rw [OrderedField.add_assoc, OrderedField.add_comm b c, ← OrderedField.add_assoc]

private theorem mul_left_comm (a b c : F) : a *ᶠ (b *ᶠ c) = b *ᶠ (a *ᶠ c) := by
  rw [← OrderedField.mul_assoc, OrderedField.mul_comm a b, OrderedField.mul_assoc]

private theorem mul_right_comm (a b c : F) : (a *ᶠ b) *ᶠ c = (a *ᶠ c) *ᶠ b := by
  rw [OrderedField.mul_assoc, OrderedField.mul_comm b c, ← OrderedField.mul_assoc]

private theorem add_left_cancel {a b c : F} (h : a +ᶠ b = a +ᶠ c) : b = c := by
  have h1 : (⁻ᶠa) +ᶠ (a +ᶠ b) = (⁻ᶠa) +ᶠ (a +ᶠ c) := congrArg (OrderedField.add (⁻ᶠa)) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
      OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

private theorem mul_zero (a : F) : a *ᶠ Z0 = Z0 := by
  have h : a *ᶠ Z0 +ᶠ a *ᶠ Z0 = a *ᶠ Z0 +ᶠ Z0 := by
    rw [← OrderedField.left_distrib, add_zero, add_zero]
  exact add_left_cancel h

private theorem zero_mul (a : F) : Z0 *ᶠ a = Z0 := by
  rw [OrderedField.mul_comm, mul_zero]

private theorem neg_eq_of_add_eq_zero {a b : F} (h : a +ᶠ b = Z0) : ⁻ᶠa = b :=
  add_left_cancel (by rw [add_right_neg, h])

private theorem neg_zero : (⁻ᶠ(Z0 : F)) = Z0 :=
  neg_eq_of_add_eq_zero (add_zero Z0)

private theorem neg_neg (a : F) : ⁻ᶠ(⁻ᶠa) = a :=
  neg_eq_of_add_eq_zero (OrderedField.add_left_neg a)

private theorem neg_add (a b : F) : ⁻ᶠ(a +ᶠ b) = ⁻ᶠa +ᶠ ⁻ᶠb := by
  apply neg_eq_of_add_eq_zero
  calc (a +ᶠ b) +ᶠ (⁻ᶠa +ᶠ ⁻ᶠb)
      = (a +ᶠ ⁻ᶠa) +ᶠ (b +ᶠ ⁻ᶠb) := by
        rw [OrderedField.add_assoc, add_left_comm b (⁻ᶠa) (⁻ᶠb), ← OrderedField.add_assoc]
    _ = Z0 +ᶠ Z0 := by rw [add_right_neg, add_right_neg]
    _ = Z0 := add_zero Z0

private theorem mul_neg (a b : F) : a *ᶠ (⁻ᶠb) = ⁻ᶠ(a *ᶠ b) := by
  symm; apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, add_right_neg, mul_zero]

private theorem neg_mul (a b : F) : (⁻ᶠa) *ᶠ b = ⁻ᶠ(a *ᶠ b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

private theorem neg_mul_neg (a b : F) : (⁻ᶠa) *ᶠ (⁻ᶠb) = a *ᶠ b := by
  rw [neg_mul, mul_neg, neg_neg]

private theorem left_distrib_sub (a b c : F) : a *ᶠ (b -ᶠ c) = a *ᶠ b -ᶠ a *ᶠ c := by
  unfold fsub; rw [OrderedField.left_distrib, mul_neg]

private theorem right_distrib_sub (a b c : F) : (a -ᶠ b) *ᶠ c = a *ᶠ c -ᶠ b *ᶠ c := by
  unfold fsub; rw [right_distrib, neg_mul]

private theorem sub_add_cancel (a b : F) : (a -ᶠ b) +ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]

private theorem add_sub_cancel (a b : F) : (a +ᶠ b) -ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, add_right_neg, add_zero]

private theorem add_sub_cancel_left (a b : F) : (a +ᶠ b) -ᶠ a = b := by
  rw [OrderedField.add_comm a b, add_sub_cancel]

private theorem sub_self (a : F) : a -ᶠ a = Z0 := add_right_neg a

private theorem sub_zero (a : F) : a -ᶠ Z0 = a := by
  unfold fsub; rw [neg_zero, add_zero]

private theorem zero_sub (a : F) : Z0 -ᶠ a = ⁻ᶠa := by
  unfold fsub; exact OrderedField.zero_add _

private theorem neg_sub (a b : F) : ⁻ᶠ(a -ᶠ b) = b -ᶠ a := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_comm]

private theorem sub_add_eq_sub_sub (a b c : F) : a -ᶠ (b +ᶠ c) = (a -ᶠ b) -ᶠ c := by
  unfold fsub; rw [neg_add, OrderedField.add_assoc]

private theorem sub_sub_eq_add (a b c : F) : a -ᶠ (b -ᶠ c) = (a -ᶠ b) +ᶠ c := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_assoc]

private theorem sub_eq_zero_iff {a b : F} : a -ᶠ b = Z0 ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (· +ᶠ b) h
    rwa [sub_add_cancel, OrderedField.zero_add] at h1
  · intro h; rw [h, sub_self]

private theorem sub_ne_zero_of_ne {a b : F} (h : a ≠ b) : a -ᶠ b ≠ Z0 :=
  fun h0 => h (sub_eq_zero_iff.mp h0)

private theorem sub_sub_sub_cancel (c a b : F) : (c -ᶠ a) -ᶠ (c -ᶠ b) = b -ᶠ a := by
  unfold fsub
  rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ c) b,
      ← OrderedField.add_assoc, add_right_comm c (⁻ᶠ a) b,
      OrderedField.add_assoc (c +ᶠ b), OrderedField.add_comm (⁻ᶠ a) (⁻ᶠ c),
      ← OrderedField.add_assoc (c +ᶠ b) (⁻ᶠ c), add_right_comm c b (⁻ᶠ c),
      add_right_neg, OrderedField.zero_add]

private theorem add_sub_add_left_cancel (c a b : F) : (c +ᶠ a) -ᶠ (c +ᶠ b) = a -ᶠ b := by
  unfold fsub
  rw [neg_add, OrderedField.add_comm c a, OrderedField.add_assoc a c,
      ← OrderedField.add_assoc c (⁻ᶠ c), add_right_neg, OrderedField.zero_add]

private theorem add_sub_add_right_cancel (a b c : F) : (a +ᶠ c) -ᶠ (b +ᶠ c) = a -ᶠ b := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_sub_add_left_cancel c a b

private theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

private theorem sq_add (x y : F) : (x +ᶠ y) *ᶠ (x +ᶠ y) = x *ᶠ x +ᶠ ftwo *ᶠ (x *ᶠ y) +ᶠ y *ᶠ y := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm y x, ftwo_mul,
      OrderedField.add_assoc (x *ᶠ x), ← OrderedField.add_assoc (x *ᶠ y) (x *ᶠ y),
      ← OrderedField.add_assoc (x *ᶠ x)]

private theorem sq_sub (x y : F) : (x -ᶠ y) *ᶠ (x -ᶠ y) = (x *ᶠ x +ᶠ y *ᶠ y) -ᶠ ftwo *ᶠ (x *ᶠ y) := by
  unfold fsub
  rw [sq_add x (⁻ᶠ y), neg_mul_neg, mul_neg, mul_neg,
      OrderedField.add_comm (x *ᶠ x +ᶠ ⁻ᶠ (ftwo *ᶠ (x *ᶠ y))),
      ← OrderedField.add_assoc, OrderedField.add_comm (y *ᶠ y)]

private theorem mul_sq_distrib (a b : F) : (a *ᶠ b) *ᶠ (a *ᶠ b) = (a *ᶠ a) *ᶠ (b *ᶠ b) := by
  calc (a *ᶠ b) *ᶠ (a *ᶠ b)
      = a *ᶠ (b *ᶠ (a *ᶠ b)) := OrderedField.mul_assoc a b (a *ᶠ b)
    _ = a *ᶠ (a *ᶠ (b *ᶠ b)) := by rw [mul_left_comm b a b]
    _ = (a *ᶠ a) *ᶠ (b *ᶠ b) := (OrderedField.mul_assoc a a (b *ᶠ b)).symm

private theorem le_of_lt {a b : F} (h : a <ᶠ b) : a ≤ᶠ b :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.1

private theorem not_le_of_lt {a b : F} (h : a <ᶠ b) : ¬ b ≤ᶠ a :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.2

private theorem lt_irrefl (a : F) : ¬ a <ᶠ a := fun h => not_le_of_lt h (OrderedField.le_refl a)

private theorem ne_of_lt {a b : F} (h : a <ᶠ b) : a ≠ b := fun heq => by
  subst heq; exact lt_irrefl a h

private theorem lt_of_le_of_lt {a b c : F} (h1 : a ≤ᶠ b) (h2 : b <ᶠ c) : a <ᶠ c := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.le_trans a b c h1 (le_of_lt h2), ?_⟩
  intro hca; exact not_le_of_lt h2 (OrderedField.le_trans c a b hca h1)

private theorem lt_of_lt_of_le {a b c : F} (h1 : a <ᶠ b) (h2 : b ≤ᶠ c) : a <ᶠ c := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.le_trans a b c (le_of_lt h1) h2, ?_⟩
  intro hca; exact not_le_of_lt h1 (OrderedField.le_trans b c a h2 hca)

private theorem lt_trans {a b c : F} (h1 : a <ᶠ b) (h2 : b <ᶠ c) : a <ᶠ c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

private theorem lt_of_le_of_ne {a b : F} (hle : a ≤ᶠ b) (hne : a ≠ b) : a <ᶠ b := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨hle, fun hba => hne (OrderedField.le_antisymm a b hle hba)⟩

private theorem lt_or_ge (a b : F) : a <ᶠ b ∨ b ≤ᶠ a := by
  rcases OrderedField.le_total a b with hab | hba
  · by_cases hba' : b ≤ᶠ a
    · exact Or.inr hba'
    · exact Or.inl ((OrderedField.lt_iff_le_not_le a b).mpr ⟨hab, hba'⟩)
  · exact Or.inr hba

private theorem add_le_add_right {a b : F} (h : a ≤ᶠ b) (c : F) : a +ᶠ c ≤ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left a b c h

private theorem add_le_add {a b c d : F} (h1 : a ≤ᶠ b) (h2 : c ≤ᶠ d) : a +ᶠ c ≤ᶠ b +ᶠ d :=
  OrderedField.le_trans _ _ _ (add_le_add_right h1 c) (OrderedField.add_le_add_left c d b h2)

private theorem add_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 ≤ᶠ a +ᶠ b := by
  have h := add_le_add ha hb
  rwa [add_zero] at h

private theorem add_lt_add_left {a b : F} (h : a <ᶠ b) (c : F) : c +ᶠ a <ᶠ c +ᶠ b := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨OrderedField.add_le_add_left a b c (le_of_lt h), ?_⟩
  intro hle
  have h1 := OrderedField.add_le_add_left (c +ᶠ b) (c +ᶠ a) (⁻ᶠc) hle
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc,
      OrderedField.add_left_neg, OrderedField.zero_add, OrderedField.zero_add] at h1
  exact not_le_of_lt h h1

private theorem add_lt_add_right {a b : F} (h : a <ᶠ b) (c : F) : a +ᶠ c <ᶠ b +ᶠ c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left h c

private theorem add_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := add_lt_add_left hb a
  rw [add_zero] at h
  exact lt_trans ha h

private theorem add_pos_of_pos_of_nonneg {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := OrderedField.add_le_add_left Z0 b a hb
  rw [add_zero] at h
  exact lt_of_lt_of_le ha h

private theorem add_pos_of_nonneg_of_pos {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  rw [OrderedField.add_comm]; exact add_pos_of_pos_of_nonneg hb ha

private theorem sub_pos_of_lt {a b : F} (h : b <ᶠ a) : Z0 <ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_lt_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

private theorem sub_nonneg_of_le {a b : F} (h : b ≤ᶠ a) : Z0 ≤ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_le_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

private theorem lt_of_sub_pos {a b : F} (h : Z0 <ᶠ a -ᶠ b) : b <ᶠ a := by
  have h1 := add_lt_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

private theorem le_of_sub_nonneg {a b : F} (h : Z0 ≤ᶠ a -ᶠ b) : b ≤ᶠ a := by
  have h1 := add_le_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

private theorem neg_pos_of_neg {a : F} (ha : a <ᶠ Z0) : Z0 <ᶠ ⁻ᶠa := by
  have h := sub_pos_of_lt ha; rwa [zero_sub] at h

private theorem neg_nonneg_of_nonpos {a : F} (ha : a ≤ᶠ Z0) : Z0 ≤ᶠ ⁻ᶠa := by
  have h := sub_nonneg_of_le ha; rwa [zero_sub] at h

private theorem mul_lt_mul_of_pos_left {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : c *ᶠ a <ᶠ c *ᶠ b := by
  apply lt_of_sub_pos
  rw [← left_distrib_sub]
  exact OrderedField.mul_pos c (b -ᶠ a) hc (sub_pos_of_lt h)

private theorem mul_lt_mul_of_pos_right {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : a *ᶠ c <ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

private theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : c *ᶠ a ≤ᶠ c *ᶠ b := by
  apply le_of_sub_nonneg
  rw [← left_distrib_sub]
  exact OrderedField.mul_nonneg c (b -ᶠ a) hc (sub_nonneg_of_le h)

private theorem mul_le_mul_of_nonneg_right {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : a *ᶠ c ≤ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

private theorem sq_nonneg (a : F) : Z0 ≤ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · exact OrderedField.mul_nonneg a a h h
  · have hneg : Z0 ≤ᶠ ⁻ᶠa := neg_nonneg_of_nonpos h
    have hmul := OrderedField.mul_nonneg (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hmul; exact hmul

private theorem sq_pos_of_ne_zero {a : F} (ha : a ≠ Z0) : Z0 <ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · have hpos : Z0 <ᶠ a := lt_of_le_of_ne h ha.symm
    exact OrderedField.mul_pos a a hpos hpos
  · have hlt : a <ᶠ Z0 := lt_of_le_of_ne h ha
    have hneg : Z0 <ᶠ ⁻ᶠa := neg_pos_of_neg hlt
    have hp := OrderedField.mul_pos (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hp; exact hp

private theorem zero_lt_one : (Z0 : F) <ᶠ O1 := by
  have hle : (Z0 : F) ≤ᶠ O1 := by have hsq := sq_nonneg (O1 : F); rw [mul_one] at hsq; exact hsq
  exact lt_of_le_of_ne hle OrderedField.zero_ne_one

private theorem ftwo_pos : (Z0 : F) <ᶠ ftwo := add_pos zero_lt_one zero_lt_one
private theorem fthree_pos : (Z0 : F) <ᶠ fthree := add_pos ftwo_pos zero_lt_one
private theorem fnine_pos : (Z0 : F) <ᶠ fnine := OrderedField.mul_pos fthree fthree fthree_pos fthree_pos

private theorem mul_left_cancel {a b c : F} (ha : a ≠ Z0) (h : a *ᶠ b = a *ᶠ c) : b = c := by
  have h1 := congrArg (OrderedField.inv a *ᶠ ·) h
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      OrderedField.mul_comm (OrderedField.inv a) a,
      OrderedField.mul_inv_cancel a ha, OrderedField.one_mul, OrderedField.one_mul] at h1
  exact h1

private theorem mul_right_cancel {a b c : F} (hc : c ≠ Z0) (h : a *ᶠ c = b *ᶠ c) : a = b := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c] at h
  exact mul_left_cancel hc h

private theorem mul_ne_zero {a b : F} (ha : a ≠ Z0) (hb : b ≠ Z0) : a *ᶠ b ≠ Z0 := by
  intro h0
  have h1 : a *ᶠ b = a *ᶠ Z0 := by rw [mul_zero]; exact h0
  exact hb (mul_left_cancel ha h1)

private theorem inv_pos {a : F} (ha : Z0 <ᶠ a) : Z0 <ᶠ OrderedField.inv a := by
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

private theorem pos_of_mul_pos_right {a b : F} (ha : Z0 <ᶠ a) (hab : Z0 <ᶠ a *ᶠ b) : Z0 <ᶠ b := by
  have h := mul_lt_mul_of_pos_left hab (inv_pos ha)
  rw [mul_zero, ← OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv a) a,
      OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, OrderedField.one_mul] at h
  exact h

private theorem pos_of_mul_pos_left {a b : F} (hb : Z0 <ᶠ b) (hab : Z0 <ᶠ a *ᶠ b) : Z0 <ᶠ a := by
  rw [OrderedField.mul_comm] at hab
  exact pos_of_mul_pos_right hb hab

private theorem div_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a /ᶠ b :=
  OrderedField.mul_pos a (OrderedField.inv b) ha (inv_pos hb)

private theorem div_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 ≤ᶠ a /ᶠ b :=
  OrderedField.mul_nonneg a (OrderedField.inv b) ha (le_of_lt (inv_pos hb))

private theorem zero_div (b : F) : Z0 /ᶠ b = Z0 := by
  unfold fdiv; exact zero_mul _

private theorem div_one (a : F) : a /ᶠ O1 = a := by
  have h1 : (O1 : F) ≠ Z0 := OrderedField.zero_ne_one.symm
  apply mul_right_cancel h1
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv O1) O1,
      OrderedField.mul_inv_cancel O1 h1, mul_one]

private theorem div_self {a : F} (ha : a ≠ Z0) : a /ᶠ a = O1 := OrderedField.mul_inv_cancel a ha

private theorem div_mul_cancel {a b : F} (hb : b ≠ Z0) : (a /ᶠ b) *ᶠ b = a := by
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) b,
      OrderedField.mul_inv_cancel b hb, mul_one]

private theorem mul_div_cancel {a b : F} (hb : b ≠ Z0) : b *ᶠ (a /ᶠ b) = a := by
  rw [OrderedField.mul_comm, div_mul_cancel hb]

private theorem div_mul_eq_mul_div (a b c : F) : (a /ᶠ b) *ᶠ c = (a *ᶠ c) /ᶠ b := by
  unfold fdiv; exact mul_right_comm a (OrderedField.inv b) c

private theorem mul_div_assoc (a b c : F) : a *ᶠ (b /ᶠ c) = (a *ᶠ b) /ᶠ c := by
  unfold fdiv; exact (OrderedField.mul_assoc a b (OrderedField.inv c)).symm

private theorem div_add_div_same (a b c : F) : a /ᶠ c +ᶠ b /ᶠ c = (a +ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib a b (OrderedField.inv c)).symm

private theorem div_sub_div_same (a b c : F) : a /ᶠ c -ᶠ b /ᶠ c = (a -ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib_sub a b (OrderedField.inv c)).symm

private theorem div_div_eq_div_mul {a b c : F} (hb : b ≠ Z0) (hc : c ≠ Z0) :
    (a /ᶠ b) /ᶠ c = a /ᶠ (b *ᶠ c) := by
  apply mul_right_cancel (mul_ne_zero hb hc)
  rw [div_mul_cancel (mul_ne_zero hb hc),
      ← OrderedField.mul_assoc ((a /ᶠ b) /ᶠ c) b c,
      OrderedField.mul_comm (((a /ᶠ b) /ᶠ c) *ᶠ b) c,
      ← OrderedField.mul_assoc c ((a /ᶠ b) /ᶠ c) b,
      mul_div_cancel hc, div_mul_cancel hb]

private theorem div_sub_div {a b c d : F} (hb : b ≠ Z0) (hd : d ≠ Z0) :
    a /ᶠ b -ᶠ c /ᶠ d = (a *ᶠ d -ᶠ c *ᶠ b) /ᶠ (b *ᶠ d) := by
  apply mul_right_cancel (mul_ne_zero hb hd)
  rw [right_distrib_sub, div_mul_cancel (mul_ne_zero hb hd)]
  have h1 : (a /ᶠ b) *ᶠ (b *ᶠ d) = a *ᶠ d := by
    rw [← OrderedField.mul_assoc, div_mul_cancel hb]
  have h2 : (c /ᶠ d) *ᶠ (b *ᶠ d) = c *ᶠ b := by
    rw [OrderedField.mul_comm b d, ← OrderedField.mul_assoc, div_mul_cancel hd]
  rw [h1, h2]

private theorem div_lt_div_of_pos_left_denom {a d1 d2 : F}
    (ha : Z0 <ᶠ a) (hd1 : Z0 <ᶠ d1) (h12 : d1 <ᶠ d2) :
    a /ᶠ d2 <ᶠ a /ᶠ d1 := by
  have hd2 : Z0 <ᶠ d2 := lt_trans hd1 h12
  apply lt_of_sub_pos
  rw [div_sub_div (ne_of_lt hd1).symm (ne_of_lt hd2).symm, ← left_distrib_sub]
  exact div_pos (OrderedField.mul_pos a (d2 -ᶠ d1) ha (sub_pos_of_lt h12))
                (OrderedField.mul_pos d1 d2 hd1 hd2)

private theorem div_le_div_of_pos_left_denom {a d1 d2 : F}
    (ha : Z0 ≤ᶠ a) (hd1 : Z0 <ᶠ d1) (h12 : d1 ≤ᶠ d2) :
    a /ᶠ d2 ≤ᶠ a /ᶠ d1 := by
  have hd2 : Z0 <ᶠ d2 := lt_of_lt_of_le hd1 h12
  apply le_of_sub_nonneg
  rw [div_sub_div (ne_of_lt hd1).symm (ne_of_lt hd2).symm, ← left_distrib_sub]
  exact div_nonneg (OrderedField.mul_nonneg a (d2 -ᶠ d1) ha (sub_nonneg_of_le h12))
                   (OrderedField.mul_pos d1 d2 hd1 hd2)

private theorem fmax_eq_right {a b : F} (h : a ≤ᶠ b) : fmax a b = b := by
  unfold fmax; simp only [h, ↓reduceIte]

private theorem fmax_eq_left {a b : F} (h : b ≤ᶠ a) : fmax a b = a := by
  unfold fmax
  by_cases h1 : a ≤ᶠ b
  · simp only [h1, ↓reduceIte]; exact OrderedField.le_antisymm b a h h1
  · simp only [h1, ↓reduceIte]

private theorem fmin_eq_left {a b : F} (h : a ≤ᶠ b) : fmin a b = a := by
  unfold fmin; simp only [h, ↓reduceIte]

private theorem fmin_eq_right {a b : F} (h : b ≤ᶠ a) : fmin a b = b := by
  unfold fmin
  by_cases h1 : a ≤ᶠ b
  · simp only [h1, ↓reduceIte]; exact OrderedField.le_antisymm a b h1 h
  · simp only [h1, ↓reduceIte]

private theorem fpos_nonneg (a : F) : Z0 ≤ᶠ fpos a := by
  unfold fpos fmax
  by_cases h : Z0 ≤ᶠ a
  · simp only [h, ↓reduceIte]
  · simp only [h, ↓reduceIte]; exact OrderedField.le_refl Z0

private theorem fabs_nonneg (a : F) : Z0 ≤ᶠ fabs a := by
  unfold fabs
  by_cases h : Z0 ≤ᶠ a
  · simp only [h, ↓reduceIte]
  · simp only [h, ↓reduceIte]
    rcases OrderedField.le_total Z0 a with h1 | h1
    · exact False.elim (h h1)
    · exact neg_nonneg_of_nonpos h1

private theorem fabs_zero : fabs (Z0 : F) = Z0 := by
  unfold fabs
  have h : (Z0 : F) ≤ᶠ Z0 := OrderedField.le_refl Z0
  simp only [h, ↓reduceIte]

private theorem le_fabs_mul (a b : F) : a *ᶠ b ≤ᶠ fabs a *ᶠ fabs b := by
  unfold fabs
  by_cases ha : Z0 ≤ᶠ a
  · by_cases hb : Z0 ≤ᶠ b
    · simp only [ha, hb, ↓reduceIte]; exact OrderedField.le_refl _
    · simp only [ha, hb, ↓reduceIte]
      rcases OrderedField.le_total Z0 b with hb' | hb'
      · exact False.elim (hb hb')
      · have hnb : Z0 ≤ᶠ ⁻ᶠ b := neg_nonneg_of_nonpos hb'
        have hrhs : Z0 ≤ᶠ a *ᶠ (⁻ᶠ b) := OrderedField.mul_nonneg a (⁻ᶠ b) ha hnb
        have hlhs : a *ᶠ b ≤ᶠ Z0 := by
          have h := mul_le_mul_of_nonneg_left hb' ha
          rwa [mul_zero] at h
        exact OrderedField.le_trans _ Z0 _ hlhs hrhs
  · rcases OrderedField.le_total Z0 a with ha' | ha'
    · exact False.elim (ha ha')
    · have hna : Z0 ≤ᶠ ⁻ᶠ a := neg_nonneg_of_nonpos ha'
      by_cases hb : Z0 ≤ᶠ b
      · simp only [ha, hb, ↓reduceIte]
        have hrhs : Z0 ≤ᶠ (⁻ᶠ a) *ᶠ b := OrderedField.mul_nonneg (⁻ᶠ a) b hna hb
        have hlhs : a *ᶠ b ≤ᶠ Z0 := by
          have h := mul_le_mul_of_nonneg_right ha' hb
          rwa [zero_mul] at h
        exact OrderedField.le_trans _ Z0 _ hlhs hrhs
      · simp only [ha, hb, ↓reduceIte]
        rw [neg_mul_neg]
        exact OrderedField.le_refl _

private theorem div_le_iff_le_mul {a b c : F} (hb : Z0 <ᶠ b) :
    a /ᶠ b ≤ᶠ c ↔ a ≤ᶠ c *ᶠ b := by
  have hb_ne : b ≠ Z0 := (ne_of_lt hb).symm
  constructor
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hb)
    rwa [div_mul_cancel hb_ne] at hm
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt (inv_pos hb))
    change a /ᶠ b ≤ᶠ (c *ᶠ b) *ᶠ OrderedField.inv b at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel b hb_ne, mul_one] at hm

private theorem le_div_iff_mul_le {a b c : F} (hc : Z0 <ᶠ c) :
    a ≤ᶠ b /ᶠ c ↔ a *ᶠ c ≤ᶠ b := by
  have hc_ne : c ≠ Z0 := (ne_of_lt hc).symm
  constructor
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt hc)
    rwa [div_mul_cancel hc_ne] at hm
  · intro hle
    have hm := mul_le_mul_of_nonneg_right hle (le_of_lt (inv_pos hc))
    change (a *ᶠ c) *ᶠ OrderedField.inv c ≤ᶠ b /ᶠ c at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c hc_ne, mul_one] at hm

private theorem fpow_nonneg {x : F} (hx : Z0 ≤ᶠ x) : ∀ n : Nat, Z0 ≤ᶠ fpow x n
  | 0 => le_of_lt zero_lt_one
  | k + 1 => OrderedField.mul_nonneg _ _ (fpow_nonneg hx k) hx

private theorem fpow_pos {x : F} (hx : Z0 <ᶠ x) : ∀ n : Nat, Z0 <ᶠ fpow x n
  | 0 => zero_lt_one
  | k + 1 => OrderedField.mul_pos _ _ (fpow_pos hx k) hx

private theorem fpow_strict_mono {x y : F} (hx : Z0 ≤ᶠ x) (hxy : x <ᶠ y) :
    ∀ {k : Nat}, 0 < k → fpow x k <ᶠ fpow y k
  | 0, hk => False.elim (Nat.lt_irrefl 0 hk)
  | 1, _ => by dsimp [fpow]; rw [OrderedField.one_mul, OrderedField.one_mul]; exact hxy
  | k + 2, _ => by
    have hy : Z0 <ᶠ y := lt_of_le_of_lt hx hxy
    have ih : fpow x (k + 1) <ᶠ fpow y (k + 1) := fpow_strict_mono hx hxy (Nat.zero_lt_succ k)
    have hxn : Z0 ≤ᶠ fpow x (k + 1) := fpow_nonneg hx (k + 1)
    dsimp [fpow]
    exact lt_of_le_of_lt
      (mul_le_mul_of_nonneg_left (le_of_lt hxy) hxn)
      (mul_lt_mul_of_pos_right ih hy)

private theorem fpow_mono {x y : F} (hx : Z0 ≤ᶠ x) (hxy : x ≤ᶠ y) :
    ∀ k : Nat, fpow x k ≤ᶠ fpow y k
  | 0 => OrderedField.le_refl O1
  | k + 1 => by
    have hy : Z0 ≤ᶠ y := OrderedField.le_trans Z0 x y hx hxy
    have ih := fpow_mono hx hxy k
    have hxn : Z0 ≤ᶠ fpow x k := fpow_nonneg hx k
    dsimp [fpow]
    exact OrderedField.le_trans _ (fpow x k *ᶠ y) _
      (mul_le_mul_of_nonneg_left hxy hxn)
      (mul_le_mul_of_nonneg_right ih hy)

-- =========================================================================
-- THEOREM 17a: Stock-GGUF Exact Bilinear Gauge Invariance &
--              Closed-Form Clipped AM-GM Optimal Balancing
-- =========================================================================

def swigluTerm (g u wd : F) : F := wd *ᶠ (g *ᶠ u)

def swigluGaugedTerm (g u wd s : F) : F := (wd /ᶠ s) *ᶠ (g *ᶠ (s *ᶠ u))

def swigluRawSum : List (F × F × F × F) → F
  | [] => Z0
  | (g, u, wd, _) :: rest => swigluTerm g u wd +ᶠ swigluRawSum rest

def swigluGaugedSum : List (F × F × F × F) → F
  | [] => Z0
  | (g, u, wd, s) :: rest => swigluGaugedTerm g u wd s +ᶠ swigluGaugedSum rest

def allScalesPos : List (F × F × F × F) → Prop
  | [] => True
  | (_, _, _, s) :: rest => Z0 <ᶠ s ∧ allScalesPos rest

def gaugeErrSq (alpha beta u : F) : F := alpha /ᶠ u +ᶠ beta *ᶠ u

def gaugeErr (alpha beta s : F) : F := gaugeErrSq alpha beta (s *ᶠ s)

private theorem swigluGaugedTerm_eq (g u wd s : F) (hs : s ≠ Z0) :
    swigluGaugedTerm g u wd s = swigluTerm g u wd := by
  unfold swigluGaugedTerm swigluTerm
  calc (wd /ᶠ s) *ᶠ (g *ᶠ (s *ᶠ u))
      = (wd /ᶠ s) *ᶠ (s *ᶠ (g *ᶠ u)) := by rw [mul_left_comm g s u]
    _ = ((wd /ᶠ s) *ᶠ s) *ᶠ (g *ᶠ u) := (OrderedField.mul_assoc _ _ _).symm
    _ = wd *ᶠ (g *ᶠ u) := by rw [div_mul_cancel hs]

private theorem swigluGaugedSum_eq :
    ∀ chs : List (F × F × F × F), allScalesPos chs → swigluGaugedSum chs = swigluRawSum chs
  | [], _ => rfl
  | (g, u, wd, s) :: rest, ⟨hs, hrest⟩ => by
    dsimp [swigluGaugedSum, swigluRawSum]
    rw [swigluGaugedTerm_eq g u wd s (ne_of_lt hs).symm, swigluGaugedSum_eq rest hrest]

private theorem gaugeErrSq_diff (alpha beta u_star u1 u2 : F)
    (hu1 : Z0 <ᶠ u1) (hu2 : Z0 <ᶠ u2)
    (hstar : alpha = beta *ᶠ (u_star *ᶠ u_star)) :
    gaugeErrSq alpha beta u2 -ᶠ gaugeErrSq alpha beta u1 =
      ((beta *ᶠ (u2 -ᶠ u1)) *ᶠ (u1 *ᶠ u2 -ᶠ u_star *ᶠ u_star)) /ᶠ (u1 *ᶠ u2) := by
  have hu1_ne : u1 ≠ Z0 := (ne_of_lt hu1).symm
  have hu2_ne : u2 ≠ Z0 := (ne_of_lt hu2).symm
  have hu12_ne : u1 *ᶠ u2 ≠ Z0 := mul_ne_zero hu1_ne hu2_ne
  apply mul_right_cancel hu12_ne
  rw [div_mul_cancel hu12_ne]
  unfold gaugeErrSq
  rw [right_distrib_sub]
  have hL : (alpha /ᶠ u2 +ᶠ beta *ᶠ u2) *ᶠ (u1 *ᶠ u2) =
      alpha *ᶠ u1 +ᶠ (beta *ᶠ u2) *ᶠ (u1 *ᶠ u2) := by
    rw [right_distrib]
    congr 1
    rw [OrderedField.mul_comm u1 u2, ← OrderedField.mul_assoc, div_mul_cancel hu2_ne]
  have hR : (alpha /ᶠ u1 +ᶠ beta *ᶠ u1) *ᶠ (u1 *ᶠ u2) =
      alpha *ᶠ u2 +ᶠ (beta *ᶠ u1) *ᶠ (u1 *ᶠ u2) := by
    rw [right_distrib]
    congr 1
    rw [← OrderedField.mul_assoc, div_mul_cancel hu1_ne]
  rw [hL, hR]
  have hre : (alpha *ᶠ u1 +ᶠ (beta *ᶠ u2) *ᶠ (u1 *ᶠ u2)) -ᶠ
      (alpha *ᶠ u2 +ᶠ (beta *ᶠ u1) *ᶠ (u1 *ᶠ u2)) =
      (beta *ᶠ (u2 -ᶠ u1)) *ᶠ (u1 *ᶠ u2) -ᶠ alpha *ᶠ (u2 -ᶠ u1) := by
    have h4 : ∀ A1 A2 B1 B2 : F, (A1 +ᶠ B2) -ᶠ (A2 +ᶠ B1) = (B2 -ᶠ B1) -ᶠ (A2 -ᶠ A1) := by
      intro A1 A2 B1 B2
      unfold fsub
      rw [neg_add, neg_add, neg_neg,
          OrderedField.add_comm A1 B2,
          OrderedField.add_assoc B2 A1 (⁻ᶠ A2 +ᶠ ⁻ᶠ B1),
          OrderedField.add_comm (⁻ᶠ A2) (⁻ᶠ B1),
          ← OrderedField.add_assoc A1 (⁻ᶠ B1) (⁻ᶠ A2),
          OrderedField.add_comm A1 (⁻ᶠ B1),
          OrderedField.add_assoc (⁻ᶠ B1) A1 (⁻ᶠ A2),
          ← OrderedField.add_assoc B2 (⁻ᶠ B1),
          OrderedField.add_comm A1 (⁻ᶠ A2)]
    rw [h4,
        ← right_distrib_sub (beta *ᶠ u2) (beta *ᶠ u1) (u1 *ᶠ u2),
        ← left_distrib_sub beta u2 u1,
        ← left_distrib_sub alpha u2 u1]
  rw [hre, hstar]
  have hterm2 : (beta *ᶠ (u_star *ᶠ u_star)) *ᶠ (u2 -ᶠ u1) =
      (beta *ᶠ (u2 -ᶠ u1)) *ᶠ (u_star *ᶠ u_star) := by
    rw [OrderedField.mul_assoc, OrderedField.mul_comm (u_star *ᶠ u_star) (u2 -ᶠ u1),
        ← OrderedField.mul_assoc]
  rw [hterm2, ← left_distrib_sub]

theorem theorem17a_swiglu_up_down_gauge_invariance_and_optimal_balance
    (alpha beta m u_min u_max : F)
    (halpha : Z0 <ᶠ alpha) (hbeta : Z0 <ᶠ beta) (hm_pos : Z0 <ᶠ m)
    (hm_sq : m *ᶠ m = alpha *ᶠ beta)
    (humin_pos : Z0 <ᶠ u_min) (humin_le1 : u_min ≤ᶠ O1) (humax_ge1 : O1 ≤ᶠ u_max) :
    let u_star := m /ᶠ beta
    let u_clip := fclip u_min u_max u_star
    -- (1) Exact SwiGLU Up <-> Down bilinear invariance (pointwise & multi-channel FFN sum)
    ((∀ g u wd s : F, s ≠ Z0 → swigluGaugedTerm g u wd s = swigluTerm g u wd) ∧
     (∀ chs : List (F × F × F × F), allScalesPos chs → swigluGaugedSum chs = swigluRawSum chs)) ∧
    -- (2) GGML Q4_K non-negative super-scale/min sign-orientation guard:
    --     s > 0 preserves d >= 0 on both Up (s*d) and Down (d/s), whereas s < 0 flips d > 0 negative
    ((∀ s d : F, Z0 <ᶠ s → Z0 ≤ᶠ d → Z0 ≤ᶠ s *ᶠ d ∧ Z0 ≤ᶠ d /ᶠ s) ∧
     (∀ s d : F, s <ᶠ Z0 → Z0 <ᶠ d → s *ᶠ d <ᶠ Z0)) ∧
    -- (3) Exact AM-GM optimal balance u_star = m / beta > 0 (beta * u_star^2 = alpha, E(u_star) = 2m)
    --     and exact sqrt-free completion-of-squares identity for ALL u > 0 and s != 0
    (Z0 <ᶠ u_star ∧
     beta *ᶠ (u_star *ᶠ u_star) = alpha ∧
     gaugeErrSq alpha beta u_star = ftwo *ᶠ m ∧
     (∀ u : F, Z0 <ᶠ u →
       Z0 <ᶠ gaugeErrSq alpha beta u ∧
       gaugeErrSq alpha beta u -ᶠ gaugeErrSq alpha beta u_star =
         ((beta *ᶠ u -ᶠ m) *ᶠ (beta *ᶠ u -ᶠ m)) /ᶠ (beta *ᶠ u) ∧
       gaugeErrSq alpha beta u_star ≤ᶠ gaugeErrSq alpha beta u ∧
       (gaugeErrSq alpha beta u_star <ᶠ gaugeErrSq alpha beta u ↔ u ≠ u_star)) ∧
     (∀ s : F, s ≠ Z0 →
       gaugeErr alpha beta s -ᶠ ftwo *ᶠ m =
         ((beta *ᶠ (s *ᶠ s) -ᶠ m) *ᶠ (beta *ᶠ (s *ᶠ s) -ᶠ m)) /ᶠ (beta *ᶠ (s *ᶠ s)))) ∧
    -- (4) Exact unbalanced u = 1 reduction E(1) - E(u_star) = alpha + beta - 2m = (beta - m)^2 / beta,
    --     strictly positive iff alpha != beta
    (gaugeErrSq alpha beta O1 -ᶠ gaugeErrSq alpha beta u_star = (alpha +ᶠ beta) -ᶠ ftwo *ᶠ m ∧
     (alpha +ᶠ beta) -ᶠ ftwo *ᶠ m = ((beta -ᶠ m) *ᶠ (beta -ᶠ m)) /ᶠ beta ∧
     (gaugeErrSq alpha beta u_star <ᶠ gaugeErrSq alpha beta O1 ↔ alpha ≠ beta)) ∧
    -- (5) FP16 Clipped AM-GM window [u_min, u_max] (0 < u_min <= 1 <= u_max):
    --     preserves safe bounds, NEVER regresses vs unbalanced u = 1, and STRICTLY improves
    --     whenever alpha != beta and u_min < 1 < u_max
    (u_min ≤ᶠ u_clip ∧ u_clip ≤ᶠ u_max ∧ Z0 <ᶠ u_clip ∧
     gaugeErrSq alpha beta u_clip ≤ᶠ gaugeErrSq alpha beta O1 ∧
     (u_min <ᶠ O1 → O1 <ᶠ u_max → alpha ≠ beta →
       gaugeErrSq alpha beta u_clip <ᶠ gaugeErrSq alpha beta O1)) := by
  intro u_star u_clip
  have hbeta_ne : beta ≠ Z0 := (ne_of_lt hbeta).symm
  have hu_star_pos : Z0 <ᶠ u_star := div_pos hm_pos hbeta
  have hu_star_ne : u_star ≠ Z0 := (ne_of_lt hu_star_pos).symm
  -- (2) Q4_K sign orientation
  have hq4k_pos : ∀ s d : F, Z0 <ᶠ s → Z0 ≤ᶠ d → Z0 ≤ᶠ s *ᶠ d ∧ Z0 ≤ᶠ d /ᶠ s := by
    intro s d hs hd
    exact ⟨OrderedField.mul_nonneg s d (le_of_lt hs) hd, div_nonneg hd hs⟩
  have hq4k_flip : ∀ s d : F, s <ᶠ Z0 → Z0 <ᶠ d → s *ᶠ d <ᶠ Z0 := by
    intro s d hs hd
    apply lt_of_sub_pos
    have heq : Z0 -ᶠ s *ᶠ d = (⁻ᶠ s) *ᶠ d := by rw [zero_sub, neg_mul]
    rw [heq]
    exact OrderedField.mul_pos (⁻ᶠ s) d (neg_pos_of_neg hs) hd
  -- (3) AM-GM optimum & completion of squares
  have hbeta_ustar : beta *ᶠ u_star = m := mul_div_cancel hbeta_ne
  have halpha_eq_mu : alpha = m *ᶠ u_star := by
    apply mul_right_cancel hbeta_ne
    rw [OrderedField.mul_assoc, div_mul_cancel hbeta_ne, hm_sq]
  have hbeta_ustar_sq : beta *ᶠ (u_star *ᶠ u_star) = alpha := by
    rw [← OrderedField.mul_assoc, hbeta_ustar, halpha_eq_mu]
  have hopt_val : gaugeErrSq alpha beta u_star = ftwo *ᶠ m := by
    unfold gaugeErrSq
    have hdiv_u : alpha /ᶠ u_star = m := by
      apply mul_right_cancel hu_star_ne
      rw [div_mul_cancel hu_star_ne, halpha_eq_mu]
    rw [hdiv_u, hbeta_ustar, ftwo_mul]
  have hcomp_u : ∀ u : F, Z0 <ᶠ u →
      Z0 <ᶠ gaugeErrSq alpha beta u ∧
      gaugeErrSq alpha beta u -ᶠ gaugeErrSq alpha beta u_star =
        ((beta *ᶠ u -ᶠ m) *ᶠ (beta *ᶠ u -ᶠ m)) /ᶠ (beta *ᶠ u) ∧
      gaugeErrSq alpha beta u_star ≤ᶠ gaugeErrSq alpha beta u ∧
      (gaugeErrSq alpha beta u_star <ᶠ gaugeErrSq alpha beta u ↔ u ≠ u_star) := by
    intro u hu
    have hu_ne : u ≠ Z0 := (ne_of_lt hu).symm
    have hbu_pos : Z0 <ᶠ beta *ᶠ u := OrderedField.mul_pos beta u hbeta hu
    have hbu_ne : beta *ᶠ u ≠ Z0 := (ne_of_lt hbu_pos).symm
    have herr_pos : Z0 <ᶠ gaugeErrSq alpha beta u :=
      add_pos (div_pos halpha hu) hbu_pos
    have hid : gaugeErrSq alpha beta u -ᶠ gaugeErrSq alpha beta u_star =
        ((beta *ᶠ u -ᶠ m) *ᶠ (beta *ᶠ u -ᶠ m)) /ᶠ (beta *ᶠ u) := by
      rw [hopt_val]
      apply mul_right_cancel hbu_ne
      rw [div_mul_cancel hbu_ne]
      unfold gaugeErrSq
      rw [right_distrib_sub, right_distrib]
      have h1 : (alpha /ᶠ u) *ᶠ (beta *ᶠ u) = m *ᶠ m := by
        rw [OrderedField.mul_comm beta u, ← OrderedField.mul_assoc, div_mul_cancel hu_ne, hm_sq]
      have h2 : (ftwo *ᶠ m) *ᶠ (beta *ᶠ u) = ftwo *ᶠ ((beta *ᶠ u) *ᶠ m) := by
        rw [OrderedField.mul_assoc, OrderedField.mul_comm m (beta *ᶠ u)]
      rw [h1, h2, OrderedField.add_comm (m *ᶠ m), ← sq_sub (beta *ᶠ u) m]
    have hle : gaugeErrSq alpha beta u_star ≤ᶠ gaugeErrSq alpha beta u := by
      apply le_of_sub_nonneg; rw [hid]
      exact div_nonneg (sq_nonneg _) hbu_pos
    have hiff : gaugeErrSq alpha beta u_star <ᶠ gaugeErrSq alpha beta u ↔ u ≠ u_star := by
      constructor
      · intro hlt heq
        subst heq; exact lt_irrefl _ hlt
      · intro hne
        have hbm_ne : beta *ᶠ u -ᶠ m ≠ Z0 := by
          intro h0
          have heq_bu : beta *ᶠ u = beta *ᶠ u_star := by
            rw [hbeta_ustar]; exact sub_eq_zero_iff.mp h0
          exact hne (mul_left_cancel hbeta_ne heq_bu)
        apply lt_of_sub_pos; rw [hid]
        exact div_pos (sq_pos_of_ne_zero hbm_ne) hbu_pos
    exact ⟨herr_pos, hid, hle, hiff⟩
  have hcomp_s : ∀ s : F, s ≠ Z0 →
      gaugeErr alpha beta s -ᶠ ftwo *ᶠ m =
        ((beta *ᶠ (s *ᶠ s) -ᶠ m) *ᶠ (beta *ᶠ (s *ᶠ s) -ᶠ m)) /ᶠ (beta *ᶠ (s *ᶠ s)) := by
    intro s hs
    unfold gaugeErr
    rw [← hopt_val]
    exact (hcomp_u (s *ᶠ s) (sq_pos_of_ne_zero hs)).2.1
  -- (4) Unbalanced u = 1 reduction
  have he1_val : gaugeErrSq alpha beta O1 = alpha +ᶠ beta := by
    unfold gaugeErrSq; rw [div_one, mul_one]
  have he1_diff : gaugeErrSq alpha beta O1 -ᶠ gaugeErrSq alpha beta u_star =
      (alpha +ᶠ beta) -ᶠ ftwo *ᶠ m := by
    rw [he1_val, hopt_val]
  have he1_sq : (alpha +ᶠ beta) -ᶠ ftwo *ᶠ m = ((beta -ᶠ m) *ᶠ (beta -ᶠ m)) /ᶠ beta := by
    rw [← he1_diff, (hcomp_u O1 zero_lt_one).2.1, mul_one]
  have he1_iff : gaugeErrSq alpha beta u_star <ᶠ gaugeErrSq alpha beta O1 ↔ alpha ≠ beta := by
    rw [(hcomp_u O1 zero_lt_one).2.2.2]
    constructor
    · intro hne hab
      apply hne
      apply mul_left_cancel hbeta_ne
      rw [mul_one, hbeta_ustar]
      have hmsq : m *ᶠ m = beta *ᶠ beta := by rw [hm_sq, hab]
      have hdiff0 : (m -ᶠ beta) *ᶠ (m +ᶠ beta) = Z0 := by
        rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib,
            OrderedField.mul_comm beta m, hmsq]
        unfold fsub
        rw [neg_add, OrderedField.add_assoc,
            ← OrderedField.add_assoc (m *ᶠ beta) (⁻ᶠ (m *ᶠ beta)),
            add_right_neg, OrderedField.zero_add, add_right_neg]
      have hsum_ne : m +ᶠ beta ≠ Z0 := (ne_of_lt (add_pos hm_pos hbeta)).symm
      have hsub0 : m -ᶠ beta = Z0 := by
        apply mul_right_cancel hsum_ne; rw [zero_mul]; exact hdiff0
      exact (sub_eq_zero_iff.mp hsub0).symm
    · intro hab heq1
      apply hab
      have hb_eq_m : beta = m := by
        calc beta = beta *ᶠ O1 := (mul_one beta).symm
          _ = beta *ᶠ u_star := by rw [heq1]
          _ = m := hbeta_ustar
      have hmsq : beta *ᶠ beta = alpha *ᶠ beta := by
        calc beta *ᶠ beta = m *ᶠ m := by rw [hb_eq_m]
          _ = alpha *ᶠ beta := hm_sq
      exact (mul_right_cancel hbeta_ne hmsq).symm
  -- (5) Clipped [u_min, u_max] monotone convex dominance
  have humin_le_umax : u_min ≤ᶠ u_max := OrderedField.le_trans u_min O1 u_max humin_le1 humax_ge1
  have hclip_all :
      u_min ≤ᶠ u_clip ∧ u_clip ≤ᶠ u_max ∧ Z0 <ᶠ u_clip ∧
      gaugeErrSq alpha beta u_clip ≤ᶠ gaugeErrSq alpha beta O1 ∧
      (u_min <ᶠ O1 → O1 <ᶠ u_max → alpha ≠ beta →
        gaugeErrSq alpha beta u_clip <ᶠ gaugeErrSq alpha beta O1) := by
    rcases lt_or_ge u_star u_min with h_lo | h_ge_min
    · -- Case A: u_star < u_min <= 1 <= u_max => u_clip = u_min
      have hclip_eq : u_clip = u_min := by
        dsimp only [u_clip, fclip]
        rw [fmax_eq_left (le_of_lt h_lo), fmin_eq_right humin_le_umax]
      rw [hclip_eq]
      have hustar_lt1 : u_star <ᶠ O1 := lt_of_lt_of_le h_lo humin_le1
      have hsq_lt_min : u_star *ᶠ u_star <ᶠ u_min *ᶠ O1 := by
        have h1 : u_star *ᶠ u_star <ᶠ u_star *ᶠ O1 := mul_lt_mul_of_pos_left hustar_lt1 hu_star_pos
        rw [mul_one] at h1
        rw [mul_one]
        exact lt_trans h1 h_lo
      have hdiff := gaugeErrSq_diff alpha beta u_star u_min O1 humin_pos zero_lt_one hbeta_ustar_sq.symm
      have hden_pos : Z0 <ᶠ u_min *ᶠ O1 := OrderedField.mul_pos u_min O1 humin_pos zero_lt_one
      have hle_e1 : gaugeErrSq alpha beta u_min ≤ᶠ gaugeErrSq alpha beta O1 := by
        apply le_of_sub_nonneg; rw [hdiff]
        exact div_nonneg
          (OrderedField.mul_nonneg _ _
            (OrderedField.mul_nonneg beta _ (le_of_lt hbeta) (sub_nonneg_of_le humin_le1))
            (le_of_lt (sub_pos_of_lt hsq_lt_min)))
          hden_pos
      have hlt_e1 : u_min <ᶠ O1 → O1 <ᶠ u_max → alpha ≠ beta →
          gaugeErrSq alpha beta u_min <ᶠ gaugeErrSq alpha beta O1 := by
        intro hmin_lt1 _ _
        apply lt_of_sub_pos; rw [hdiff]
        exact div_pos
          (OrderedField.mul_pos _ _
            (OrderedField.mul_pos beta _ hbeta (sub_pos_of_lt hmin_lt1))
            (sub_pos_of_lt hsq_lt_min))
          hden_pos
      exact ⟨OrderedField.le_refl u_min, humin_le_umax, humin_pos, hle_e1, hlt_e1⟩
    · rcases lt_or_ge u_max u_star with h_hi | h_le_max
      · -- Case C: u_min <= 1 <= u_max < u_star => u_clip = u_max
        have hclip_eq : u_clip = u_max := by
          dsimp only [u_clip, fclip]
          rw [fmax_eq_right h_ge_min, fmin_eq_left (le_of_lt h_hi)]
        rw [hclip_eq]
        have humax_pos : Z0 <ᶠ u_max := lt_of_lt_of_le humin_pos humin_le_umax
        have h1_lt_ustar : O1 <ᶠ u_star := lt_of_le_of_lt humax_ge1 h_hi
        have hmax_lt_sq : O1 *ᶠ u_max <ᶠ u_star *ᶠ u_star := by
          rw [OrderedField.one_mul]
          have h1 : u_star <ᶠ u_star *ᶠ u_star := by
            have hm := mul_lt_mul_of_pos_left h1_lt_ustar hu_star_pos
            rwa [mul_one] at hm
          exact lt_trans h_hi h1
        have hdiff := gaugeErrSq_diff alpha beta u_star u_max O1 humax_pos zero_lt_one hbeta_ustar_sq.symm
        have hden_pos : Z0 <ᶠ u_max *ᶠ O1 := OrderedField.mul_pos u_max O1 humax_pos zero_lt_one
        have hnum_eq : (beta *ᶠ (O1 -ᶠ u_max)) *ᶠ (u_max *ᶠ O1 -ᶠ u_star *ᶠ u_star) =
            (beta *ᶠ (u_max -ᶠ O1)) *ᶠ (u_star *ᶠ u_star -ᶠ O1 *ᶠ u_max) := by
          rw [OrderedField.mul_comm u_max O1,
              ← neg_sub u_max O1, mul_neg beta (u_max -ᶠ O1),
              ← neg_sub (u_star *ᶠ u_star) (O1 *ᶠ u_max), neg_mul_neg]
        have hle_e1 : gaugeErrSq alpha beta u_max ≤ᶠ gaugeErrSq alpha beta O1 := by
          apply le_of_sub_nonneg; rw [hdiff, hnum_eq]
          exact div_nonneg
            (OrderedField.mul_nonneg _ _
              (OrderedField.mul_nonneg beta _ (le_of_lt hbeta) (sub_nonneg_of_le humax_ge1))
              (le_of_lt (sub_pos_of_lt hmax_lt_sq)))
            hden_pos
        have hlt_e1 : u_min <ᶠ O1 → O1 <ᶠ u_max → alpha ≠ beta →
            gaugeErrSq alpha beta u_max <ᶠ gaugeErrSq alpha beta O1 := by
          intro _ h1_lt_max _
          apply lt_of_sub_pos; rw [hdiff, hnum_eq]
          exact div_pos
            (OrderedField.mul_pos _ _
              (OrderedField.mul_pos beta _ hbeta (sub_pos_of_lt h1_lt_max))
              (sub_pos_of_lt hmax_lt_sq))
            hden_pos
        exact ⟨humin_le_umax, OrderedField.le_refl u_max, humax_pos, hle_e1, hlt_e1⟩
      · -- Case B: u_min <= u_star <= u_max => u_clip = u_star
        have hclip_eq : u_clip = u_star := by
          dsimp only [u_clip, fclip]
          rw [fmax_eq_right h_ge_min, fmin_eq_right h_le_max]
        rw [hclip_eq]
        exact ⟨h_ge_min, h_le_max, hu_star_pos,
               (hcomp_u O1 zero_lt_one).2.2.1,
               fun _ _ hab => he1_iff.mpr hab⟩
  exact ⟨⟨swigluGaugedTerm_eq, swigluGaugedSum_eq⟩,
         ⟨hq4k_pos, hq4k_flip⟩,
         ⟨hu_star_pos, hbeta_ustar_sq, hopt_val, hcomp_u, hcomp_s⟩,
         ⟨he1_diff, he1_sq, he1_iff⟩,
         hclip_all⟩

-- -------------------------------------------------------------------------
-- T17a Part (ii): GQA Group-Shared Bilinear & 2D RoPE-Commuting Planar Gauge
-- -------------------------------------------------------------------------

def vec2Add (u v : Vec2 F) : Vec2 F := ⟨u.x +ᶠ v.x, u.y +ᶠ v.y⟩
def vec2Smul (a : F) (v : Vec2 F) : Vec2 F := ⟨a *ᶠ v.x, a *ᶠ v.y⟩
def vec2Dot (u v : Vec2 F) : F := u.x *ᶠ v.x +ᶠ u.y *ᶠ v.y

def mat2Id : Mat2 F := ⟨O1, Z0, Z0, O1⟩
def mat2Trans (M : Mat2 F) : Mat2 F := ⟨M.m11, M.m21, M.m12, M.m22⟩
def mat2Det (M : Mat2 F) : F := M.m11 *ᶠ M.m22 -ᶠ M.m12 *ᶠ M.m21

def mat2Inv (M : Mat2 F) : Mat2 F :=
  let d := mat2Det M
  ⟨M.m22 /ᶠ d, (⁻ᶠ M.m12) /ᶠ d, (⁻ᶠ M.m21) /ᶠ d, M.m11 /ᶠ d⟩

def mat2Mul (A B : Mat2 F) : Mat2 F :=
  ⟨A.m11 *ᶠ B.m11 +ᶠ A.m12 *ᶠ B.m21,
   A.m11 *ᶠ B.m12 +ᶠ A.m12 *ᶠ B.m22,
   A.m21 *ᶠ B.m11 +ᶠ A.m22 *ᶠ B.m21,
   A.m21 *ᶠ B.m12 +ᶠ A.m22 *ᶠ B.m22⟩

def mat2Vec (M : Mat2 F) (v : Vec2 F) : Vec2 F :=
  ⟨M.m11 *ᶠ v.x +ᶠ M.m12 *ᶠ v.y,
   M.m21 *ᶠ v.x +ᶠ M.m22 *ᶠ v.y⟩

def planarSim (a b : F) : Mat2 F := ⟨a, ⁻ᶠ b, b, a⟩
def permSwap2 : Mat2 F := ⟨Z0, O1, O1, Z0⟩
def vec2Map (sigma : F → F) (v : Vec2 F) : Vec2 F := ⟨sigma v.x, sigma v.y⟩

def gqaVoSum : List (F × Mat2 F) → Vec2 F → Vec2 F
  | [], _ => ⟨Z0, Z0⟩
  | (alpha_g, O_g) :: rest, v => vec2Add (vec2Smul alpha_g (mat2Vec O_g v)) (gqaVoSum rest v)

def dotRawN : List (F × F × F) → F
  | [] => Z0
  | (q, k, _) :: rest => q *ᶠ k +ᶠ dotRawN rest

def dotGaugedN : List (F × F × F) → F
  | [] => Z0
  | (q, k, s) :: rest => (q /ᶠ s) *ᶠ (s *ᶠ k) +ᶠ dotGaugedN rest

def allNonzero3 : List (F × F × F) → Prop
  | [] => True
  | (_, _, s) :: rest => s ≠ Z0 ∧ allNonzero3 rest

omit [OrderedField F] in
private theorem vec2_ext {u v : Vec2 F} (hx : u.x = v.x) (hy : u.y = v.y) : u = v := by
  cases u; cases v; dsimp at hx hy; subst hx; subst hy; rfl

omit [OrderedField F] in
private theorem mat2_ext {A B : Mat2 F}
    (h11 : A.m11 = B.m11) (h12 : A.m12 = B.m12)
    (h21 : A.m21 = B.m21) (h22 : A.m22 = B.m22) : A = B := by
  cases A; cases B; dsimp at h11 h12 h21 h22; subst h11; subst h12; subst h21; subst h22; rfl

private theorem mat2Vec_id (v : Vec2 F) : mat2Vec (mat2Id (F := F)) v = v := by
  apply vec2_ext
  · dsimp [mat2Vec, mat2Id]; rw [OrderedField.one_mul, zero_mul, add_zero]
  · dsimp [mat2Vec, mat2Id]; rw [zero_mul, OrderedField.one_mul, OrderedField.zero_add]

private theorem mat2_eq_of_vec_eq {A B : Mat2 F}
    (h : ∀ v : Vec2 F, mat2Vec A v = mat2Vec B v) : A = B := by
  have he1 := h ⟨O1, Z0⟩
  have he2 := h ⟨Z0, O1⟩
  have h11 : A.m11 = B.m11 := by
    have hx := congrArg Vec2.x he1
    dsimp [mat2Vec] at hx
    rwa [mul_one, mul_zero, add_zero, mul_one, mul_zero, add_zero] at hx
  have h21 : A.m21 = B.m21 := by
    have hy := congrArg Vec2.y he1
    dsimp [mat2Vec] at hy
    rwa [mul_one, mul_zero, add_zero, mul_one, mul_zero, add_zero] at hy
  have h12 : A.m12 = B.m12 := by
    have hx := congrArg Vec2.x he2
    dsimp [mat2Vec] at hx
    rwa [mul_zero, OrderedField.zero_add, mul_one, mul_zero, OrderedField.zero_add, mul_one] at hx
  have h22 : A.m22 = B.m22 := by
    have hy := congrArg Vec2.y he2
    dsimp [mat2Vec] at hy
    rwa [mul_zero, OrderedField.zero_add, mul_one, mul_zero, OrderedField.zero_add, mul_one] at hy
  exact mat2_ext h11 h12 h21 h22

private theorem mat2Vec_mul (A B : Mat2 F) (v : Vec2 F) :
    mat2Vec (mat2Mul A B) v = mat2Vec A (mat2Vec B v) := by
  apply vec2_ext <;> dsimp [mat2Vec, mat2Mul]
  · rw [right_distrib, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
        OrderedField.mul_assoc, OrderedField.mul_assoc, OrderedField.mul_assoc, OrderedField.mul_assoc]
    rw [OrderedField.add_assoc, add_left_comm (A.m12 *ᶠ (B.m21 *ᶠ v.x)), ← OrderedField.add_assoc]
  · rw [right_distrib, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
        OrderedField.mul_assoc, OrderedField.mul_assoc, OrderedField.mul_assoc, OrderedField.mul_assoc]
    rw [OrderedField.add_assoc, add_left_comm (A.m22 *ᶠ (B.m21 *ᶠ v.x)), ← OrderedField.add_assoc]

private theorem vec2Dot_trans (A : Mat2 F) (u v : Vec2 F) :
    vec2Dot (mat2Vec (mat2Trans A) u) v = vec2Dot u (mat2Vec A v) := by
  dsimp [vec2Dot, mat2Vec, mat2Trans]
  rw [right_distrib, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
  have h1 : (A.m11 *ᶠ u.x) *ᶠ v.x = u.x *ᶠ (A.m11 *ᶠ v.x) := by
    rw [OrderedField.mul_comm A.m11 u.x, OrderedField.mul_assoc]
  have h2 : (A.m21 *ᶠ u.y) *ᶠ v.x = u.y *ᶠ (A.m21 *ᶠ v.x) := by
    rw [OrderedField.mul_comm A.m21 u.y, OrderedField.mul_assoc]
  have h3 : (A.m12 *ᶠ u.x) *ᶠ v.y = u.x *ᶠ (A.m12 *ᶠ v.y) := by
    rw [OrderedField.mul_comm A.m12 u.x, OrderedField.mul_assoc]
  have h4 : (A.m22 *ᶠ u.y) *ᶠ v.y = u.y *ᶠ (A.m22 *ᶠ v.y) := by
    rw [OrderedField.mul_comm A.m22 u.y, OrderedField.mul_assoc]
  rw [h1, h2, h3, h4,
      OrderedField.add_assoc, add_left_comm (u.y *ᶠ (A.m21 *ᶠ v.x)), ← OrderedField.add_assoc]

private theorem mat2Mul_inv_right (M : Mat2 F) (hd : mat2Det M ≠ Z0) :
    mat2Mul M (mat2Inv M) = mat2Id := by
  apply mat2_ext <;> dsimp [mat2Mul, mat2Inv, mat2Id]
  · rw [mul_div_assoc, mul_div_assoc, div_add_div_same, mul_neg]
    change (mat2Det M) /ᶠ (mat2Det M) = O1
    exact div_self hd
  · rw [mul_div_assoc, mul_div_assoc, div_add_div_same, mul_neg,
        OrderedField.mul_comm M.m12 M.m11, OrderedField.add_left_neg, zero_div]
  · rw [mul_div_assoc, mul_div_assoc, div_add_div_same, mul_neg,
        OrderedField.mul_comm M.m21 M.m22, add_right_neg, zero_div]
  · rw [mul_div_assoc, mul_div_assoc, div_add_div_same, mul_neg,
        OrderedField.mul_comm M.m21 M.m12, OrderedField.mul_comm M.m22 M.m11,
        OrderedField.add_comm]
    change (mat2Det M) /ᶠ (mat2Det M) = O1
    exact div_self hd

private theorem mat2Mul_inv_left (M : Mat2 F) (hd : mat2Det M ≠ Z0) :
    mat2Mul (mat2Inv M) M = mat2Id := by
  apply mat2_ext <;> dsimp [mat2Mul, mat2Inv, mat2Id]
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_add_div_same, neg_mul,
        OrderedField.mul_comm M.m22 M.m11]
    change (mat2Det M) /ᶠ (mat2Det M) = O1
    exact div_self hd
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_add_div_same, neg_mul,
        OrderedField.mul_comm M.m22 M.m12, add_right_neg, zero_div]
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_add_div_same, neg_mul,
        OrderedField.mul_comm M.m11 M.m21, OrderedField.add_left_neg, zero_div]
  · rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_add_div_same, neg_mul,
        OrderedField.mul_comm M.m21 M.m12, OrderedField.add_comm]
    change (mat2Det M) /ᶠ (mat2Det M) = O1
    exact div_self hd

private theorem planarSim_det (a b : F) :
    mat2Det (planarSim a b) = a *ᶠ a +ᶠ b *ᶠ b := by
  unfold mat2Det planarSim fsub
  rw [neg_mul, neg_neg]

private theorem planarSim_mul (a b c d : F) :
    mat2Mul (planarSim a b) (planarSim c d) =
      planarSim (a *ᶠ c -ᶠ b *ᶠ d) (a *ᶠ d +ᶠ b *ᶠ c) := by
  apply mat2_ext <;> dsimp [mat2Mul, planarSim]
  · rw [neg_mul]; rfl
  · rw [mul_neg, neg_mul, ← neg_add, OrderedField.add_comm]
  · rw [OrderedField.add_comm]
  · rw [mul_neg, OrderedField.add_comm]; rfl

private theorem planarSim_comm (a b c d : F) :
    mat2Mul (planarSim a b) (planarSim c d) = mat2Mul (planarSim c d) (planarSim a b) := by
  rw [planarSim_mul, planarSim_mul,
      OrderedField.mul_comm a c, OrderedField.mul_comm b d,
      OrderedField.mul_comm a d, OrderedField.mul_comm b c,
      OrderedField.add_comm (d *ᶠ a) (c *ᶠ b)]

private theorem planarSim_inv_eq (a b : F) :
    mat2Inv (planarSim a b) =
      planarSim (a /ᶠ (a *ᶠ a +ᶠ b *ᶠ b)) ((⁻ᶠ b) /ᶠ (a *ᶠ a +ᶠ b *ᶠ b)) := by
  unfold mat2Inv
  rw [planarSim_det]
  apply mat2_ext
  · rfl
  · dsimp [planarSim]; unfold fdiv; rw [neg_neg, neg_mul, neg_neg]
  · rfl
  · rfl

private theorem dotGaugedN_eq :
    ∀ xs : List (F × F × F), allNonzero3 xs → dotGaugedN xs = dotRawN xs
  | [], _ => rfl
  | (q, k, s) :: rest, ⟨hs, hrest⟩ => by
    dsimp [dotGaugedN, dotRawN]
    have h1 : (q /ᶠ s) *ᶠ (s *ᶠ k) = q *ᶠ k := by
      rw [← OrderedField.mul_assoc, div_mul_cancel hs]
    rw [h1, dotGaugedN_eq rest hrest]

private theorem gqaVoSum_inv (M : Mat2 F) (hd : mat2Det M ≠ Z0) (v : Vec2 F) :
    ∀ heads : List (F × Mat2 F),
      gqaVoSum (heads.map (fun p => (p.1, mat2Mul p.2 (mat2Inv M)))) (mat2Vec M v) =
        gqaVoSum heads v
  | [] => rfl
  | (alpha_g, O_g) :: rest => by
    dsimp [List.map, gqaVoSum]
    have hvec : mat2Vec (mat2Mul O_g (mat2Inv M)) (mat2Vec M v) = mat2Vec O_g v := by
      rw [mat2Vec_mul, ← mat2Vec_mul (mat2Inv M) M v, mat2Mul_inv_left M hd, mat2Vec_id]
    rw [hvec, gqaVoSum_inv M hd v rest]

theorem theorem17a_gqa_shared_bilinear_and_rope2x2_invariance :
    -- (1) General n-dimensional coordinate bilinear QK/VO dot-product invariance
    (∀ xs : List (F × F × F), allNonzero3 xs → dotGaugedN xs = dotRawN xs) ∧
    -- (2) GQA Group-Shared 2x2 GL_2(F) Global-NoPE QK-Gauge & VO-Gauge across ALL G query heads
    --     sharing one KV head, plus general O(2) Orthogonal VO-Gauge KV-cache l2-norm preservation
    --     (covering BOTH rotations det = +1 and reflections det = -1!)
    (∀ (M : Mat2 F), mat2Det M ≠ Z0 →
      (∀ (qs : List (Vec2 F)) (k : Vec2 F),
        qs.map (fun q => vec2Dot (mat2Vec (mat2Trans (mat2Inv M)) q) (mat2Vec M k)) =
          qs.map (fun q => vec2Dot q k)) ∧
      (∀ (heads : List (F × Mat2 F)) (v : Vec2 F),
        gqaVoSum (heads.map (fun p => (p.1, mat2Mul p.2 (mat2Inv M)))) (mat2Vec M v) =
          gqaVoSum heads v) ∧
      (mat2Mul (mat2Trans M) M = mat2Id →
        mat2Inv M = mat2Trans M ∧
        ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v)) ∧
    -- (3) Exact 2D RoPE Centralizer Characterization: A commutes with 90-deg RoPE J = M(0,1)
    --     if and only if A is a planar similitude M(a, b)
    (∀ A : Mat2 F,
      mat2Mul A (planarSim Z0 O1) = mat2Mul (planarSim Z0 O1) A ↔
        A = planarSim A.m11 A.m21) ∧
    -- (4) Universal 2D RoPE Commutation & Pre-RoPE Absorbed Inner-Product Invariance:
    --     M(a,b) (a^2 + b^2 != 0), M(a,b)^T, and M(a,b)^{-1} commute with EVERY RoPE R(c,d);
    --     pre-RoPE absorbed inner product equals post-RoPE inner product = (c^2 + d^2) * (x^T y)
    --     (= x^T y when c^2 + d^2 = 1), and when M is orthogonal (a^2 + b^2 = 1),
    --     M^{-1} = M^T and ||M v||_2^2 = ||v||_2^2!
    (∀ a b c d : F, a *ᶠ a +ᶠ b *ᶠ b ≠ Z0 →
      let M := planarSim a b
      let R := planarSim c d
      mat2Mul M R = mat2Mul R M ∧
      (∀ x y : Vec2 F,
        mat2Vec R (mat2Vec (mat2Trans M) x) = mat2Vec (mat2Trans M) (mat2Vec R x) ∧
        mat2Vec R (mat2Vec (mat2Inv M) y) = mat2Vec (mat2Inv M) (mat2Vec R y) ∧
        vec2Dot (mat2Vec R (mat2Vec (mat2Trans M) x)) (mat2Vec R (mat2Vec (mat2Inv M) y)) =
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) ∧
        vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
          (c *ᶠ c +ᶠ d *ᶠ d) *ᶠ vec2Dot x y ∧
        (c *ᶠ c +ᶠ d *ᶠ d = O1 →
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
            vec2Dot x y)) ∧
      (a *ᶠ a +ᶠ b *ᶠ b = O1 →
        mat2Inv M = mat2Trans M ∧
        ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v)) ∧
    -- (5) Gated-GQA & QK-Norm Monomial Permutation Equivariance Guard:
    --     coordinate permutation permSwap2 commutes bit-exactly with ANY elementwise gate
    --     sigma : F -> F (e.g. sigmoid(w_gate * x)) and preserves QK-RMSNorm l2 denominators
    ((∀ (sigma : F → F) (v : Vec2 F),
        mat2Vec permSwap2 (vec2Map sigma v) = vec2Map sigma (mat2Vec permSwap2 v)) ∧
     (∀ v : Vec2 F, vec2Dot (mat2Vec permSwap2 v) (mat2Vec permSwap2 v) = vec2Dot v v)) := by
  -- (2) GQA shared QK & VO + general O(2) orthogonal norm preservation
  have hgqa : ∀ (M : Mat2 F), mat2Det M ≠ Z0 →
      (∀ (qs : List (Vec2 F)) (k : Vec2 F),
        qs.map (fun q => vec2Dot (mat2Vec (mat2Trans (mat2Inv M)) q) (mat2Vec M k)) =
          qs.map (fun q => vec2Dot q k)) ∧
      (∀ (heads : List (F × Mat2 F)) (v : Vec2 F),
        gqaVoSum (heads.map (fun p => (p.1, mat2Mul p.2 (mat2Inv M)))) (mat2Vec M v) =
          gqaVoSum heads v) ∧
      (mat2Mul (mat2Trans M) M = mat2Id →
        mat2Inv M = mat2Trans M ∧
        ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v) := by
    intro M hd
    have hqk_pt : ∀ (q k : Vec2 F),
        vec2Dot (mat2Vec (mat2Trans (mat2Inv M)) q) (mat2Vec M k) = vec2Dot q k := by
      intro q k
      rw [vec2Dot_trans, ← mat2Vec_mul, mat2Mul_inv_left M hd, mat2Vec_id]
    have hqk_list : ∀ (qs : List (Vec2 F)) (k : Vec2 F),
        qs.map (fun q => vec2Dot (mat2Vec (mat2Trans (mat2Inv M)) q) (mat2Vec M k)) =
          qs.map (fun q => vec2Dot q k) := by
      intro qs k
      induction qs with
      | nil => rfl
      | cons q rest ih => dsimp [List.map]; rw [hqk_pt q k, ih]
    have horth2 : mat2Mul (mat2Trans M) M = mat2Id →
        mat2Inv M = mat2Trans M ∧
        ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v := by
      intro hMTM
      have hinvT : mat2Inv M = mat2Trans M := by
        apply mat2_eq_of_vec_eq
        intro v
        calc mat2Vec (mat2Inv M) v
            = mat2Vec mat2Id (mat2Vec (mat2Inv M) v) := (mat2Vec_id _).symm
          _ = mat2Vec (mat2Mul (mat2Trans M) M) (mat2Vec (mat2Inv M) v) := by rw [hMTM]
          _ = mat2Vec (mat2Trans M) (mat2Vec M (mat2Vec (mat2Inv M) v)) := mat2Vec_mul ..
          _ = mat2Vec (mat2Trans M) (mat2Vec (mat2Mul M (mat2Inv M)) v) := by
              rw [← mat2Vec_mul M (mat2Inv M) v]
          _ = mat2Vec (mat2Trans M) v := by rw [mat2Mul_inv_right M hd, mat2Vec_id]
      have hnorm : ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v := by
        intro v
        have hTT : M = mat2Trans (mat2Trans M) := by cases M; rfl
        calc vec2Dot (mat2Vec M v) (mat2Vec M v)
            = vec2Dot (mat2Vec (mat2Trans (mat2Trans M)) v) (mat2Vec M v) := by
                conv => lhs; arg 1; rw [hTT]
          _ = vec2Dot v (mat2Vec (mat2Trans M) (mat2Vec M v)) := vec2Dot_trans ..
          _ = vec2Dot v (mat2Vec (mat2Mul (mat2Trans M) M) v) := by rw [← mat2Vec_mul]
          _ = vec2Dot v v := by rw [hMTM, mat2Vec_id]
      exact ⟨hinvT, hnorm⟩
    exact ⟨hqk_list, fun heads v => gqaVoSum_inv M hd v heads, horth2⟩
  -- (3) RoPE Centralizer characterization
  have hcent : ∀ A : Mat2 F,
      mat2Mul A (planarSim Z0 O1) = mat2Mul (planarSim Z0 O1) A ↔
        A = planarSim A.m11 A.m21 := by
    intro A
    constructor
    · intro hcomm
      have h11 : (mat2Mul A (planarSim Z0 O1)).m11 = (mat2Mul (planarSim Z0 O1) A).m11 :=
        congrArg Mat2.m11 hcomm
      have h21 : (mat2Mul A (planarSim Z0 O1)).m21 = (mat2Mul (planarSim Z0 O1) A).m21 :=
        congrArg Mat2.m21 hcomm
      dsimp [mat2Mul, planarSim] at h11 h21
      rw [mul_zero, OrderedField.zero_add, mul_one, zero_mul, OrderedField.zero_add,
          neg_mul, OrderedField.one_mul] at h11
      rw [mul_zero, OrderedField.zero_add, mul_one, OrderedField.one_mul,
          zero_mul, add_zero] at h21
      exact mat2_ext rfl h11 rfl h21
    · intro hA
      rw [hA]
      exact planarSim_comm A.m11 A.m21 Z0 O1
  -- (4) RoPE commutation, inner product, orthogonal norm preservation
  have hrope : ∀ a b c d : F, a *ᶠ a +ᶠ b *ᶠ b ≠ Z0 →
      let M := planarSim a b
      let R := planarSim c d
      mat2Mul M R = mat2Mul R M ∧
      (∀ x y : Vec2 F,
        mat2Vec R (mat2Vec (mat2Trans M) x) = mat2Vec (mat2Trans M) (mat2Vec R x) ∧
        mat2Vec R (mat2Vec (mat2Inv M) y) = mat2Vec (mat2Inv M) (mat2Vec R y) ∧
        vec2Dot (mat2Vec R (mat2Vec (mat2Trans M) x)) (mat2Vec R (mat2Vec (mat2Inv M) y)) =
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) ∧
        vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
          (c *ᶠ c +ᶠ d *ᶠ d) *ᶠ vec2Dot x y ∧
        (c *ᶠ c +ᶠ d *ᶠ d = O1 →
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
            vec2Dot x y)) ∧
      (a *ᶠ a +ᶠ b *ᶠ b = O1 →
        mat2Inv M = mat2Trans M ∧
        ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v) := by
    intro a b c d hdet_ne M R
    have hM_det : mat2Det M ≠ Z0 := by
      dsimp only [M]; rwa [planarSim_det]
    have hMT_eq : mat2Trans M = planarSim a (⁻ᶠ b) := by
      apply mat2_ext
      · rfl
      · dsimp [M, mat2Trans, planarSim]; exact (neg_neg b).symm
      · rfl
      · rfl
    have hMI_eq : mat2Inv M =
        planarSim (a /ᶠ (a *ᶠ a +ᶠ b *ᶠ b)) ((⁻ᶠ b) /ᶠ (a *ᶠ a +ᶠ b *ᶠ b)) :=
      planarSim_inv_eq a b
    have hR_norm : ∀ u v : Vec2 F,
        vec2Dot (mat2Vec R u) (mat2Vec R v) = (c *ᶠ c +ᶠ d *ᶠ d) *ᶠ vec2Dot u v := by
      intro u v
      have hRT : R = mat2Trans (planarSim c (⁻ᶠ d)) := by
        apply mat2_ext
        · rfl
        · rfl
        · dsimp [R, mat2Trans, planarSim]; exact (neg_neg d).symm
        · rfl
      have hRTR : mat2Mul (planarSim c (⁻ᶠ d)) R = planarSim (c *ᶠ c +ᶠ d *ᶠ d) Z0 := by
        dsimp only [R]
        rw [planarSim_mul]
        apply mat2_ext
        · dsimp [planarSim]; unfold fsub; rw [neg_mul, neg_neg]
        · dsimp [planarSim]; rw [neg_mul, OrderedField.mul_comm d c, add_right_neg, neg_zero]
        · dsimp [planarSim]; rw [neg_mul, OrderedField.mul_comm d c, add_right_neg]
        · dsimp [planarSim]; unfold fsub; rw [neg_mul, neg_neg]
      calc vec2Dot (mat2Vec R u) (mat2Vec R v)
          = vec2Dot (mat2Vec (mat2Trans (planarSim c (⁻ᶠ d))) u) (mat2Vec R v) := by
              conv => lhs; arg 1; rw [hRT]
        _ = vec2Dot u (mat2Vec (planarSim c (⁻ᶠ d)) (mat2Vec R v)) := vec2Dot_trans ..
        _ = vec2Dot u (mat2Vec (mat2Mul (planarSim c (⁻ᶠ d)) R) v) := by rw [← mat2Vec_mul]
        _ = vec2Dot u (mat2Vec (planarSim (c *ᶠ c +ᶠ d *ᶠ d) Z0) v) := by rw [hRTR]
        _ = (c *ᶠ c +ᶠ d *ᶠ d) *ᶠ vec2Dot u v := by
            dsimp [vec2Dot, mat2Vec, planarSim]
            rw [neg_zero, zero_mul, add_zero, zero_mul, OrderedField.zero_add,
                OrderedField.left_distrib, mul_left_comm u.x (c *ᶠ c +ᶠ d *ᶠ d) v.x,
                mul_left_comm u.y (c *ᶠ c +ᶠ d *ᶠ d) v.y]
    have hxy : ∀ x y : Vec2 F,
        mat2Vec R (mat2Vec (mat2Trans M) x) = mat2Vec (mat2Trans M) (mat2Vec R x) ∧
        mat2Vec R (mat2Vec (mat2Inv M) y) = mat2Vec (mat2Inv M) (mat2Vec R y) ∧
        vec2Dot (mat2Vec R (mat2Vec (mat2Trans M) x)) (mat2Vec R (mat2Vec (mat2Inv M) y)) =
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) ∧
        vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
          (c *ᶠ c +ᶠ d *ᶠ d) *ᶠ vec2Dot x y ∧
        (c *ᶠ c +ᶠ d *ᶠ d = O1 →
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
            vec2Dot x y) := by
      intro x y
      have hcT : mat2Vec R (mat2Vec (mat2Trans M) x) = mat2Vec (mat2Trans M) (mat2Vec R x) := by
        rw [← mat2Vec_mul, ← mat2Vec_mul, hMT_eq]
        dsimp only [R]; rw [planarSim_comm]
      have hcI : mat2Vec R (mat2Vec (mat2Inv M) y) = mat2Vec (mat2Inv M) (mat2Vec R y) := by
        rw [← mat2Vec_mul, ← mat2Vec_mul, hMI_eq]
        dsimp only [R]; rw [planarSim_comm]
      have hdot_eq :
          vec2Dot (mat2Vec R (mat2Vec (mat2Trans M) x)) (mat2Vec R (mat2Vec (mat2Inv M) y)) =
            vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) := by
        rw [hcT, hcI]
      have hdot_val :
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
            (c *ᶠ c +ᶠ d *ᶠ d) *ᶠ vec2Dot x y := by
        rw [vec2Dot_trans, ← mat2Vec_mul, mat2Mul_inv_right M hM_det, mat2Vec_id, hR_norm]
      have hunit : c *ᶠ c +ᶠ d *ᶠ d = O1 →
          vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
            vec2Dot x y := by
        intro hcd1; rw [hdot_val, hcd1, OrderedField.one_mul]
      exact ⟨hcT, hcI, hdot_eq, hdot_val, hunit⟩
    have horth : a *ᶠ a +ᶠ b *ᶠ b = O1 →
        mat2Inv M = mat2Trans M ∧
        ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v := by
      intro hab1
      have hinvT : mat2Inv M = mat2Trans M := by
        rw [hMI_eq, hab1, div_one, div_one, hMT_eq]
      have hnorm : ∀ v : Vec2 F, vec2Dot (mat2Vec M v) (mat2Vec M v) = vec2Dot v v := by
        intro v
        have hMTM : mat2Mul (mat2Trans M) M = mat2Id := by
          rw [← hinvT]; exact mat2Mul_inv_left M hM_det
        have hTT : M = mat2Trans (mat2Trans M) := by cases M; rfl
        calc vec2Dot (mat2Vec M v) (mat2Vec M v)
            = vec2Dot (mat2Vec (mat2Trans (mat2Trans M)) v) (mat2Vec M v) := by
                conv => lhs; arg 1; rw [hTT]
          _ = vec2Dot v (mat2Vec (mat2Trans M) (mat2Vec M v)) := vec2Dot_trans ..
          _ = vec2Dot v (mat2Vec (mat2Mul (mat2Trans M) M) v) := by rw [← mat2Vec_mul]
          _ = vec2Dot v v := by rw [hMTM, mat2Vec_id]
      exact ⟨hinvT, hnorm⟩
    exact ⟨planarSim_comm a b c d, hxy, horth⟩
  have hperm :
      (∀ (sigma : F → F) (v : Vec2 F),
        mat2Vec permSwap2 (vec2Map sigma v) = vec2Map sigma (mat2Vec permSwap2 v)) ∧
      (∀ v : Vec2 F, vec2Dot (mat2Vec permSwap2 v) (mat2Vec permSwap2 v) = vec2Dot v v) := by
    refine ⟨?_, ?_⟩
    · intro sigma v
      apply vec2_ext
      · dsimp [mat2Vec, permSwap2, vec2Map]
        rw [zero_mul, OrderedField.one_mul, OrderedField.zero_add,
            zero_mul, OrderedField.one_mul, OrderedField.zero_add]
      · dsimp [mat2Vec, permSwap2, vec2Map]
        rw [OrderedField.one_mul, zero_mul, add_zero,
            OrderedField.one_mul, zero_mul, add_zero]
    · intro v
      dsimp [vec2Dot, mat2Vec, permSwap2]
      rw [zero_mul, OrderedField.one_mul, OrderedField.zero_add,
          OrderedField.one_mul, zero_mul, add_zero, OrderedField.add_comm]
  exact ⟨dotGaugedN_eq, hgqa, hcent, hrope, hperm⟩

-- =========================================================================
-- THEOREM 17b: Zero-Donor Monotone Upgrade Dominance &
--              Two-Sided Adjoint-Weighted (G ⊗ H) Ranking Reversal
-- =========================================================================

def donorPlanRisk (r_base d_kv d_donor : F) : F := (r_base -ᶠ d_kv) +ᶠ d_donor

noncomputable def gatedBlockSum : List (F × F) → F
  | [] => Z0
  | (e_cand, e_base) :: rest => fmin e_cand e_base +ᶠ gatedBlockSum rest

def baseBlockSum : List (F × F) → F
  | [] => Z0
  | (_, e_base) :: rest => e_base +ᶠ baseBlockSum rest

noncomputable def blockGainSum : List (F × F) → F
  | [] => Z0
  | (e_cand, e_base) :: rest => fpos (e_base -ᶠ e_cand) +ᶠ blockGainSum rest

def anyStrictLt : List (F × F) → Prop
  | [] => False
  | (e_cand, e_base) :: rest => e_cand <ᶠ e_base ∨ anyStrictLt rest

private theorem base_sub_fmin_eq_fpos (ec eb : F) :
    eb -ᶠ fmin ec eb = fpos (eb -ᶠ ec) := by
  unfold fmin fpos fmax
  by_cases h : ec ≤ᶠ eb
  · have hnn : Z0 ≤ᶠ eb -ᶠ ec := sub_nonneg_of_le h
    simp only [h, hnn, ↓reduceIte]
  · have hnot : ¬ Z0 ≤ᶠ eb -ᶠ ec := fun hnn => h (le_of_sub_nonneg hnn)
    simp only [h, hnot, ↓reduceIte]
    exact sub_self eb

private theorem blockGainSum_decomp :
    ∀ blocks : List (F × F),
      baseBlockSum blocks -ᶠ gatedBlockSum blocks = blockGainSum blocks
  | [] => by dsimp [baseBlockSum, gatedBlockSum, blockGainSum]; exact sub_self Z0
  | (ec, eb) :: rest => by
    dsimp [baseBlockSum, gatedBlockSum, blockGainSum]
    rw [← blockGainSum_decomp rest, ← base_sub_fmin_eq_fpos ec eb]
    unfold fsub
    rw [neg_add, OrderedField.add_assoc eb,
        add_left_comm (baseBlockSum rest) (⁻ᶠ fmin ec eb) (⁻ᶠ gatedBlockSum rest),
        ← OrderedField.add_assoc eb]

private theorem blockGainSum_nonneg :
    ∀ blocks : List (F × F), Z0 ≤ᶠ blockGainSum blocks
  | [] => OrderedField.le_refl Z0
  | (ec, eb) :: rest => add_nonneg (fpos_nonneg (eb -ᶠ ec)) (blockGainSum_nonneg rest)

private theorem blockGainSum_pos_iff :
    ∀ blocks : List (F × F), Z0 <ᶠ blockGainSum blocks ↔ anyStrictLt blocks
  | [] => by
    dsimp [blockGainSum, anyStrictLt]
    exact ⟨fun h => lt_irrefl Z0 h, False.elim⟩
  | (ec, eb) :: rest => by
    dsimp [blockGainSum, anyStrictLt]
    constructor
    · intro hpos
      rcases lt_or_ge ec eb with hlt | hge
      · exact Or.inl hlt
      · right
        have hf0 : fpos (eb -ᶠ ec) = Z0 := by
          unfold fpos
          apply fmax_eq_left
          have hsub : eb -ᶠ ec ≤ᶠ Z0 := by
            have h1 := add_le_add_right hge (⁻ᶠ ec)
            rw [add_right_neg] at h1
            exact h1
          exact hsub
        rw [hf0, OrderedField.zero_add] at hpos
        exact (blockGainSum_pos_iff rest).mp hpos
    · intro hor
      rcases hor with hlt | hrest
      · have hfp_pos : Z0 <ᶠ fpos (eb -ᶠ ec) := by
          unfold fpos
          rw [fmax_eq_right (le_of_lt (sub_pos_of_lt hlt))]
          exact sub_pos_of_lt hlt
        exact add_pos_of_pos_of_nonneg hfp_pos (blockGainSum_nonneg rest)
      · exact add_pos_of_nonneg_of_pos (fpos_nonneg _) ((blockGainSum_pos_iff rest).mpr hrest)

theorem theorem17b_zero_donor_monotone_dominance
    (r_base d_kv d_donor : F) (blocks : List (F × F)) :
    -- (1) Donor-funded upgrade risk balance (Boundary Law #21):
    --     net risk delta is d_donor - d_kv, strictly regressing iff d_kv < d_donor
    (donorPlanRisk r_base d_kv d_donor -ᶠ r_base = d_donor -ᶠ d_kv ∧
     (r_base <ᶠ donorPlanRisk r_base d_kv d_donor ↔ d_kv <ᶠ d_donor)) ∧
    -- (2) Zero-Donor Deployed-Stream Monotone Gating exact positive-gain identity:
    --     sum E(Q_m^U) - sum min(E(Q_m^cand), E(Q_m^U)) = sum max(0, E(Q_m^U) - E(Q_m^cand))
    (baseBlockSum blocks -ᶠ gatedBlockSum blocks = blockGainSum blocks) ∧
    -- (3) Unconditional zero-regression dominance over EVERY block list
    (gatedBlockSum blocks ≤ᶠ baseBlockSum blocks) ∧
    -- (4) Strict global improvement iff at least one upgraded/gauged block strictly improves
    (gatedBlockSum blocks <ᶠ baseBlockSum blocks ↔ anyStrictLt blocks) := by
  have hdonor_diff : donorPlanRisk r_base d_kv d_donor -ᶠ r_base = d_donor -ᶠ d_kv := by
    unfold donorPlanRisk fsub
    rw [OrderedField.add_assoc r_base (⁻ᶠ d_kv) d_donor,
        OrderedField.add_comm (⁻ᶠ d_kv) d_donor,
        add_right_comm r_base (d_donor +ᶠ ⁻ᶠ d_kv) (⁻ᶠ r_base),
        add_right_neg, OrderedField.zero_add]
  have hdonor_iff : r_base <ᶠ donorPlanRisk r_base d_kv d_donor ↔ d_kv <ᶠ d_donor := by
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hdonor_diff] at hsp
      exact lt_of_sub_pos hsp
    · intro hlt
      apply lt_of_sub_pos
      rw [hdonor_diff]
      exact sub_pos_of_lt hlt
  have hdecomp := blockGainSum_decomp blocks
  have hle : gatedBlockSum blocks ≤ᶠ baseBlockSum blocks := by
    apply le_of_sub_nonneg; rw [hdecomp]; exact blockGainSum_nonneg blocks
  have hlt_iff : gatedBlockSum blocks <ᶠ baseBlockSum blocks ↔ anyStrictLt blocks := by
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hdecomp] at hsp
      exact (blockGainSum_pos_iff blocks).mp hsp
    · intro hany
      apply lt_of_sub_pos
      rw [hdecomp]
      exact (blockGainSum_pos_iff blocks).mpr hany
  exact ⟨⟨hdonor_diff, hdonor_iff⟩, hdecomp, hle, hlt_iff⟩

-- -------------------------------------------------------------------------
-- T17b Part (ii): Myopic (G = I) vs Two-Sided Adjoint (G ⊗ H) Ranking Reversal
-- -------------------------------------------------------------------------

def myopicLoss2 (h1 h2 e1 e2 : F) : F :=
  h1 *ᶠ (e1 *ᶠ e1) +ᶠ h2 *ᶠ (e2 *ᶠ e2)

def adjointLoss2 (g1 g2 h1 h2 e1 e2 : F) : F :=
  (g1 *ᶠ h1) *ᶠ (e1 *ᶠ e1) +ᶠ (g2 *ᶠ h2) *ᶠ (e2 *ᶠ e2)

theorem theorem17b_adjoint_vs_myopic_ranking_reversal
    (g1 g2 h1 h2 d1 d2 n1 n2 : F)
    (hh1 : Z0 <ᶠ h1) (hh2 : Z0 <ᶠ h2)
    (hg2 : Z0 <ᶠ g2) (hg21 : g2 <ᶠ g1) :
    let D1 := h1 *ᶠ (d1 *ᶠ d1 -ᶠ n1 *ᶠ n1)
    let D2 := h2 *ᶠ (n2 *ᶠ n2 -ᶠ d2 *ᶠ d2)
    let L_myo_A := myopicLoss2 h1 h2 d1 d2
    let L_myo_B := myopicLoss2 h1 h2 n1 n2
    let L_adj_A := adjointLoss2 g1 g2 h1 h2 d1 d2
    let L_adj_B := adjointLoss2 g1 g2 h1 h2 n1 n2
    -- (1) Exact myopic vs two-sided adjoint score-difference factorizations
    (L_myo_A -ᶠ L_myo_B = D1 -ᶠ D2 ∧
     L_adj_A -ᶠ L_adj_B = g1 *ᶠ D1 -ᶠ g2 *ᶠ D2) ∧
    -- (2) Exact channel squared-error sign equivalences (using h1 > 0, h2 > 0)
    ((Z0 <ᶠ D1 ↔ n1 *ᶠ n1 <ᶠ d1 *ᶠ d1) ∧
     (Z0 <ᶠ D2 ↔ d2 *ᶠ d2 <ᶠ n2 *ᶠ n2)) ∧
    -- (3) Exact Necessary & Sufficient Ranking-Reversal Equivalence:
    --     Myopic CDQuant strictly picks A while True Adjoint CDQuant strictly picks B
    --     iff (g2 / g1) * D2 < D1 < D2 (which forces D1 > 0 and D2 > 0!)
    ((L_myo_A <ᶠ L_myo_B ∧ L_adj_B <ᶠ L_adj_A) ↔
       ((g2 /ᶠ g1) *ᶠ D2 <ᶠ D1 ∧ D1 <ᶠ D2)) ∧
    ((L_myo_A <ᶠ L_myo_B ∧ L_adj_B <ᶠ L_adj_A) →
       (Z0 <ᶠ D1 ∧ Z0 <ᶠ D2 ∧ Z0 <ᶠ L_adj_A -ᶠ L_adj_B ∧
        L_adj_A -ᶠ L_adj_B = (g1 -ᶠ g2) *ᶠ D1 -ᶠ g2 *ᶠ (D2 -ᶠ D1))) ∧
    -- (4) Constructive non-emptiness of the reversal window for ANY D2 > 0
    (∀ x2 : F, Z0 <ᶠ x2 →
      ∃ x1 : F, (g2 /ᶠ g1) *ᶠ x2 <ᶠ x1 ∧ x1 <ᶠ x2) := by
  intro D1 D2 L_myo_A L_myo_B L_adj_A L_adj_B
  have hg1 : Z0 <ᶠ g1 := lt_trans hg2 hg21
  have hg1_ne : g1 ≠ Z0 := (ne_of_lt hg1).symm
  -- (1) Difference factorizations
  have hmyo_diff : L_myo_A -ᶠ L_myo_B = D1 -ᶠ D2 := by
    dsimp only [L_myo_A, L_myo_B, myopicLoss2, D1, D2]
    rw [left_distrib_sub, left_distrib_sub]
    unfold fsub
    rw [neg_add, neg_add, neg_neg,
        OrderedField.add_assoc (h1 *ᶠ (d1 *ᶠ d1)),
        add_left_comm (h2 *ᶠ (d2 *ᶠ d2)) (⁻ᶠ (h1 *ᶠ (n1 *ᶠ n1))) (⁻ᶠ (h2 *ᶠ (n2 *ᶠ n2))),
        ← OrderedField.add_assoc (h1 *ᶠ (d1 *ᶠ d1)),
        OrderedField.add_comm (h2 *ᶠ (d2 *ᶠ d2)) (⁻ᶠ (h2 *ᶠ (n2 *ᶠ n2)))]
  have hadj_diff : L_adj_A -ᶠ L_adj_B = g1 *ᶠ D1 -ᶠ g2 *ᶠ D2 := by
    dsimp only [L_adj_A, L_adj_B, adjointLoss2, D1, D2]
    rw [← OrderedField.mul_assoc g1 h1, ← OrderedField.mul_assoc g2 h2,
        left_distrib_sub, left_distrib_sub]
    unfold fsub
    rw [neg_add, neg_add, neg_neg,
        OrderedField.add_assoc ((g1 *ᶠ h1) *ᶠ (d1 *ᶠ d1)),
        add_left_comm ((g2 *ᶠ h2) *ᶠ (d2 *ᶠ d2)) (⁻ᶠ ((g1 *ᶠ h1) *ᶠ (n1 *ᶠ n1))),
        ← OrderedField.add_assoc ((g1 *ᶠ h1) *ᶠ (d1 *ᶠ d1)),
        OrderedField.add_comm ((g2 *ᶠ h2) *ᶠ (d2 *ᶠ d2)) (⁻ᶠ ((g2 *ᶠ h2) *ᶠ (n2 *ᶠ n2)))]
  -- (2) Channel error sign equivalences
  have hD1_iff : Z0 <ᶠ D1 ↔ n1 *ᶠ n1 <ᶠ d1 *ᶠ d1 := by
    dsimp only [D1]
    constructor
    · intro hp; exact lt_of_sub_pos (pos_of_mul_pos_right hh1 hp)
    · intro hlt; exact OrderedField.mul_pos h1 _ hh1 (sub_pos_of_lt hlt)
  have hD2_iff : Z0 <ᶠ D2 ↔ d2 *ᶠ d2 <ᶠ n2 *ᶠ n2 := by
    dsimp only [D2]
    constructor
    · intro hp; exact lt_of_sub_pos (pos_of_mul_pos_right hh2 hp)
    · intro hlt; exact OrderedField.mul_pos h2 _ hh2 (sub_pos_of_lt hlt)
  -- (3) Exact ranking-reversal equivalence
  have hmyo_lt_iff : L_myo_A <ᶠ L_myo_B ↔ D1 <ᶠ D2 := by
    have hrev : L_myo_B -ᶠ L_myo_A = D2 -ᶠ D1 := by
      rw [← neg_sub L_myo_A L_myo_B, hmyo_diff, neg_sub]
    constructor
    · intro hlt; have hsp := sub_pos_of_lt hlt; rw [hrev] at hsp; exact lt_of_sub_pos hsp
    · intro hlt; apply lt_of_sub_pos; rw [hrev]; exact sub_pos_of_lt hlt
  have hadj_lt_iff : L_adj_B <ᶠ L_adj_A ↔ (g2 /ᶠ g1) *ᶠ D2 <ᶠ D1 := by
    have heq : g1 *ᶠ (D1 -ᶠ (g2 /ᶠ g1) *ᶠ D2) = L_adj_A -ᶠ L_adj_B := by
      rw [hadj_diff, left_distrib_sub, ← OrderedField.mul_assoc g1 (g2 /ᶠ g1) D2,
          mul_div_cancel hg1_ne]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [← heq] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_right hg1 hsp)
    · intro hlt
      apply lt_of_sub_pos; rw [← heq]
      exact OrderedField.mul_pos g1 _ hg1 (sub_pos_of_lt hlt)
  have hrev_iff : (L_myo_A <ᶠ L_myo_B ∧ L_adj_B <ᶠ L_adj_A) ↔
      ((g2 /ᶠ g1) *ᶠ D2 <ᶠ D1 ∧ D1 <ᶠ D2) := by
    rw [hmyo_lt_iff, hadj_lt_iff]
    exact ⟨fun ⟨h1, h2⟩ => ⟨h2, h1⟩, fun ⟨h2, h1⟩ => ⟨h1, h2⟩⟩
  have hrev_imp : (L_myo_A <ᶠ L_myo_B ∧ L_adj_B <ᶠ L_adj_A) →
      (Z0 <ᶠ D1 ∧ Z0 <ᶠ D2 ∧ Z0 <ᶠ L_adj_A -ᶠ L_adj_B ∧
       L_adj_A -ᶠ L_adj_B = (g1 -ᶠ g2) *ᶠ D1 -ᶠ g2 *ᶠ (D2 -ᶠ D1)) := by
    intro hboth
    have hw := hrev_iff.mp hboth
    have hrat_lt : (g2 /ᶠ g1) *ᶠ D2 <ᶠ D2 := lt_trans hw.1 hw.2
    have hD2_pos : Z0 <ᶠ D2 := by
      have hm := mul_lt_mul_of_pos_left hrat_lt hg1
      rw [← OrderedField.mul_assoc g1 (g2 /ᶠ g1) D2, mul_div_cancel hg1_ne] at hm
      have hsp := sub_pos_of_lt hm
      rw [← right_distrib_sub g1 g2 D2] at hsp
      exact pos_of_mul_pos_right (sub_pos_of_lt hg21) hsp
    have hD1_pos : Z0 <ᶠ D1 := lt_trans (OrderedField.mul_pos _ _ (div_pos hg2 hg1) hD2_pos) hw.1
    have hregret_decomp : L_adj_A -ᶠ L_adj_B = (g1 -ᶠ g2) *ᶠ D1 -ᶠ g2 *ᶠ (D2 -ᶠ D1) := by
      rw [hadj_diff, right_distrib_sub, left_distrib_sub]
      unfold fsub
      rw [neg_add, neg_neg, OrderedField.add_assoc (g1 *ᶠ D1),
          OrderedField.add_comm (⁻ᶠ (g2 *ᶠ D2)) (g2 *ᶠ D1),
          ← OrderedField.add_assoc (⁻ᶠ (g2 *ᶠ D1)) (g2 *ᶠ D1) (⁻ᶠ (g2 *ᶠ D2)),
          OrderedField.add_left_neg, OrderedField.zero_add]
    exact ⟨hD1_pos, hD2_pos, sub_pos_of_lt hboth.2, hregret_decomp⟩
  -- (4) Constructive midpoint inside ((g2/g1)*x2, x2)
  have hnonempty : ∀ x2 : F, Z0 <ᶠ x2 →
      ∃ x1 : F, (g2 /ᶠ g1) *ᶠ x2 <ᶠ x1 ∧ x1 <ᶠ x2 := by
    intro x2 hx2
    have h2n : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
    let lo := (g2 /ᶠ g1) *ᶠ x2
    let mid := (lo +ᶠ x2) /ᶠ ftwo
    have hlo_lt : lo <ᶠ x2 := by
      apply lt_of_sub_pos
      have heq : x2 -ᶠ lo = ((g1 -ᶠ g2) /ᶠ g1) *ᶠ x2 := by
        dsimp only [lo]
        calc x2 -ᶠ (g2 /ᶠ g1) *ᶠ x2
            = O1 *ᶠ x2 -ᶠ (g2 /ᶠ g1) *ᶠ x2 := by rw [OrderedField.one_mul]
          _ = (O1 -ᶠ g2 /ᶠ g1) *ᶠ x2 := (right_distrib_sub O1 (g2 /ᶠ g1) x2).symm
          _ = (g1 /ᶠ g1 -ᶠ g2 /ᶠ g1) *ᶠ x2 := by rw [div_self hg1_ne]
          _ = ((g1 -ᶠ g2) /ᶠ g1) *ᶠ x2 := by rw [div_sub_div_same]
      rw [heq]
      exact OrderedField.mul_pos _ _ (div_pos (sub_pos_of_lt hg21) hg1) hx2
    have hmid_gt : lo <ᶠ mid := by
      apply lt_of_sub_pos
      have heq : mid -ᶠ lo = (x2 -ᶠ lo) /ᶠ ftwo := by
        apply mul_right_cancel h2n
        dsimp only [mid]
        rw [right_distrib_sub, div_mul_cancel h2n, div_mul_cancel h2n,
            OrderedField.mul_comm lo ftwo, ftwo_mul,
            OrderedField.add_comm lo x2, sub_add_eq_sub_sub, add_sub_cancel]
      rw [heq]
      exact div_pos (sub_pos_of_lt hlo_lt) ftwo_pos
    have hmid_lt : mid <ᶠ x2 := by
      apply lt_of_sub_pos
      have heq : x2 -ᶠ mid = (x2 -ᶠ lo) /ᶠ ftwo := by
        apply mul_right_cancel h2n
        dsimp only [mid]
        rw [right_distrib_sub, div_mul_cancel h2n, div_mul_cancel h2n,
            OrderedField.mul_comm x2 ftwo, ftwo_mul,
            OrderedField.add_comm lo x2, sub_add_eq_sub_sub, add_sub_cancel_left]
      rw [heq]
      exact div_pos (sub_pos_of_lt hlo_lt) ftwo_pos
    exact ⟨mid, hmid_gt, hmid_lt⟩
  exact ⟨⟨hmyo_diff, hadj_diff⟩, ⟨hD1_iff, hD2_iff⟩, hrev_iff, hrev_imp, hnonempty⟩

-- =========================================================================
-- THEOREM 17c: Exact Stopping-Hazard Chain-Rule Decomposition &
--              Reasoning-Horizon Collapse / Lock Theorem
-- =========================================================================

def sumF : List F → F
  | [] => Z0
  | x :: xs => x +ᶠ sumF xs

def scaleList (c : F) : List F → List F
  | [] => []
  | x :: xs => (c *ᶠ x) :: scaleList c xs

def linDivSum : List (F × F) → F
  | [] => Z0
  | (p, l) :: rest => p *ᶠ l +ᶠ linDivSum rest

def chi2ContSum : List (F × F) → F
  | [] => Z0
  | (p, q) :: rest => ((p -ᶠ q) *ᶠ (p -ᶠ q)) /ᶠ q +ᶠ chi2ContSum rest

def chi2FullJoint (h_star h : F) (pqs : List (F × F)) : F :=
  ((h_star -ᶠ h) *ᶠ (h_star -ᶠ h)) /ᶠ h +ᶠ
  chi2ContSum (pqs.map (fun pq => ((O1 -ᶠ h_star) *ᶠ pq.1, (O1 -ᶠ h) *ᶠ pq.2)))

def chi2Bern (h_star h : F) : F :=
  ((h_star -ᶠ h) *ᶠ (h_star -ᶠ h)) /ᶠ h +ᶠ
  (((O1 -ᶠ h_star) -ᶠ (O1 -ᶠ h)) *ᶠ ((O1 -ᶠ h_star) -ᶠ (O1 -ᶠ h))) /ᶠ (O1 -ᶠ h)

def allSndPos : List (F × F) → Prop
  | [] => True
  | (_, q) :: rest => Z0 <ᶠ q ∧ allSndPos rest

def fstSum : List (F × F) → F
  | [] => Z0
  | (p, _) :: rest => p +ᶠ fstSum rest

def sndSum : List (F × F) → F
  | [] => Z0
  | (_, q) :: rest => q +ᶠ sndSum rest

def horizonAcc (a_short h : F) (K : Nat) (d_verify : F) : F :=
  a_short +ᶠ fpow (O1 -ᶠ h) K *ᶠ d_verify

private theorem sumF_scale (c : F) : ∀ xs : List F, sumF (scaleList c xs) = c *ᶠ sumF xs
  | [] => by dsimp [scaleList, sumF]; exact (mul_zero c).symm
  | x :: xs => by
    dsimp [scaleList, sumF]
    rw [sumF_scale c xs, ← OrderedField.left_distrib]

private theorem linDivSum_chain (c l_cont : F) :
    ∀ pls : List (F × F),
      linDivSum (pls.map (fun pl => (c *ᶠ pl.1, l_cont +ᶠ pl.2))) =
        c *ᶠ (l_cont *ᶠ fstSum pls +ᶠ linDivSum pls)
  | [] => by dsimp [List.map, linDivSum, fstSum]; rw [mul_zero, add_zero, mul_zero]
  | (p, l) :: rest => by
    dsimp [List.map, linDivSum, fstSum]
    rw [linDivSum_chain c l_cont rest,
        OrderedField.left_distrib c (l_cont *ᶠ fstSum rest) (linDivSum rest),
        OrderedField.left_distrib (c *ᶠ p) l_cont l,
        OrderedField.left_distrib l_cont p (fstSum rest),
        OrderedField.left_distrib c (l_cont *ᶠ p +ᶠ l_cont *ᶠ fstSum rest) (p *ᶠ l +ᶠ linDivSum rest),
        OrderedField.left_distrib c (l_cont *ᶠ p) (l_cont *ᶠ fstSum rest),
        OrderedField.left_distrib c (p *ᶠ l) (linDivSum rest),
        OrderedField.mul_assoc c p l_cont,
        OrderedField.mul_comm p l_cont,
        OrderedField.mul_assoc c p l]
    let A1 := c *ᶠ (l_cont *ᶠ p)
    let B1 := c *ᶠ (p *ᶠ l)
    let A2 := c *ᶠ (l_cont *ᶠ fstSum rest)
    let B2 := c *ᶠ linDivSum rest
    change (A1 +ᶠ B1) +ᶠ (A2 +ᶠ B2) = (A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2)
    rw [OrderedField.add_assoc A1 B1, add_left_comm B1 A2 B2, ← OrderedField.add_assoc A1 A2]

private theorem chi2ContSum_nonneg :
    ∀ pqs : List (F × F), allSndPos pqs → Z0 ≤ᶠ chi2ContSum pqs
  | [], _ => OrderedField.le_refl Z0
  | (p, q) :: rest, ⟨hq, hrest⟩ => by
    dsimp [chi2ContSum]
    exact add_nonneg (div_nonneg (sq_nonneg (p -ᶠ q)) hq) (chi2ContSum_nonneg rest hrest)

private theorem chi2_scaled_sum (a b : F) (hb : Z0 <ᶠ b) :
    ∀ pqs : List (F × F),
      allSndPos pqs →
      chi2ContSum (pqs.map (fun pq => (a *ᶠ pq.1, b *ᶠ pq.2))) =
        (((a *ᶠ a) /ᶠ b) *ᶠ chi2ContSum pqs +ᶠ
         (((a -ᶠ b) *ᶠ (a -ᶠ b)) /ᶠ b) *ᶠ sndSum pqs) +ᶠ
        ((ftwo *ᶠ ((a *ᶠ (a -ᶠ b)) /ᶠ b)) *ᶠ (fstSum pqs -ᶠ sndSum pqs))
  | [], _ => by
    dsimp [List.map, chi2ContSum, sndSum, fstSum]
    rw [mul_zero, mul_zero, sub_self, mul_zero, add_zero, add_zero]
  | (p, q) :: rest, ⟨hq, hrest⟩ => by
    dsimp [List.map, chi2ContSum, sndSum, fstSum]
    rw [chi2_scaled_sum a b hb rest hrest]
    have hb_ne : b ≠ Z0 := (ne_of_lt hb).symm
    have hq_ne : q ≠ Z0 := (ne_of_lt hq).symm
    have hbq_ne : b *ᶠ q ≠ Z0 := mul_ne_zero hb_ne hq_ne
    have hhead : ((a *ᶠ p -ᶠ b *ᶠ q) *ᶠ (a *ᶠ p -ᶠ b *ᶠ q)) /ᶠ (b *ᶠ q) =
        (((a *ᶠ a) /ᶠ b) *ᶠ (((p -ᶠ q) *ᶠ (p -ᶠ q)) /ᶠ q) +ᶠ
         (((a -ᶠ b) *ᶠ (a -ᶠ b)) /ᶠ b) *ᶠ q) +ᶠ
        (ftwo *ᶠ ((a *ᶠ (a -ᶠ b)) /ᶠ b)) *ᶠ (p -ᶠ q) := by
      apply mul_right_cancel hbq_ne
      rw [div_mul_cancel hbq_ne]
      let dp := p -ᶠ q
      let da := a -ᶠ b
      have hsplit : a *ᶠ p -ᶠ b *ᶠ q = a *ᶠ dp +ᶠ da *ᶠ q := by
        dsimp only [dp, da]
        rw [left_distrib_sub, right_distrib_sub]
        unfold fsub
        rw [OrderedField.add_assoc (a *ᶠ p),
            ← OrderedField.add_assoc (⁻ᶠ (a *ᶠ q)) (a *ᶠ q) (⁻ᶠ (b *ᶠ q)),
            OrderedField.add_left_neg, OrderedField.zero_add]
      rw [hsplit, sq_add (a *ᶠ dp) (da *ᶠ q)]
      rw [right_distrib, right_distrib]
      have ht1 : (((a *ᶠ a) /ᶠ b) *ᶠ ((dp *ᶠ dp) /ᶠ q)) *ᶠ (b *ᶠ q) =
          (a *ᶠ dp) *ᶠ (a *ᶠ dp) := by
        calc (((a *ᶠ a) /ᶠ b) *ᶠ ((dp *ᶠ dp) /ᶠ q)) *ᶠ (b *ᶠ q)
            = (((a *ᶠ a) /ᶠ b) *ᶠ b) *ᶠ (((dp *ᶠ dp) /ᶠ q) *ᶠ q) := by
              rw [OrderedField.mul_assoc (((a *ᶠ a) /ᶠ b)),
                  mul_left_comm ((dp *ᶠ dp) /ᶠ q) b q,
                  ← OrderedField.mul_assoc (((a *ᶠ a) /ᶠ b)) b]
          _ = (a *ᶠ a) *ᶠ (dp *ᶠ dp) := by rw [div_mul_cancel hb_ne, div_mul_cancel hq_ne]
          _ = (a *ᶠ dp) *ᶠ (a *ᶠ dp) := (mul_sq_distrib a dp).symm
      have ht2 : ((((da *ᶠ da) /ᶠ b) *ᶠ q) *ᶠ (b *ᶠ q)) = (da *ᶠ q) *ᶠ (da *ᶠ q) := by
        calc (((da *ᶠ da) /ᶠ b) *ᶠ q) *ᶠ (b *ᶠ q)
            = (((da *ᶠ da) /ᶠ b) *ᶠ b) *ᶠ (q *ᶠ q) := by
              rw [OrderedField.mul_assoc ((da *ᶠ da) /ᶠ b) q,
                  mul_left_comm q b q,
                  ← OrderedField.mul_assoc ((da *ᶠ da) /ᶠ b) b]
          _ = (da *ᶠ da) *ᶠ (q *ᶠ q) := by rw [div_mul_cancel hb_ne]
          _ = (da *ᶠ q) *ᶠ (da *ᶠ q) := (mul_sq_distrib da q).symm
      have ht3 : ((ftwo *ᶠ ((a *ᶠ da) /ᶠ b)) *ᶠ dp) *ᶠ (b *ᶠ q) =
          ftwo *ᶠ ((a *ᶠ dp) *ᶠ (da *ᶠ q)) := by
        calc ((ftwo *ᶠ ((a *ᶠ da) /ᶠ b)) *ᶠ dp) *ᶠ (b *ᶠ q)
            = ftwo *ᶠ ((((a *ᶠ da) /ᶠ b) *ᶠ b) *ᶠ (dp *ᶠ q)) := by
              rw [OrderedField.mul_assoc ftwo ((a *ᶠ da) /ᶠ b) dp,
                  OrderedField.mul_assoc ftwo,
                  OrderedField.mul_assoc ((a *ᶠ da) /ᶠ b) dp (b *ᶠ q),
                  mul_left_comm dp b q,
                  ← OrderedField.mul_assoc ((a *ᶠ da) /ᶠ b) b]
          _ = ftwo *ᶠ ((a *ᶠ da) *ᶠ (dp *ᶠ q)) := by rw [div_mul_cancel hb_ne]
          _ = ftwo *ᶠ ((a *ᶠ dp) *ᶠ (da *ᶠ q)) := by
              congr 1
              rw [OrderedField.mul_assoc a da (dp *ᶠ q),
                  mul_left_comm da dp q,
                  ← OrderedField.mul_assoc a dp (da *ᶠ q)]
      rw [ht1, ht2, ht3]
      change ((a *ᶠ dp) *ᶠ (a *ᶠ dp) +ᶠ ftwo *ᶠ ((a *ᶠ dp) *ᶠ (da *ᶠ q))) +ᶠ (da *ᶠ q) *ᶠ (da *ᶠ q) =
             ((a *ᶠ dp) *ᶠ (a *ᶠ dp) +ᶠ (da *ᶠ q) *ᶠ (da *ᶠ q)) +ᶠ ftwo *ᶠ ((a *ᶠ dp) *ᶠ (da *ᶠ q))
      rw [OrderedField.add_assoc, OrderedField.add_comm (ftwo *ᶠ ((a *ᶠ dp) *ᶠ (da *ᶠ q))),
          ← OrderedField.add_assoc]
    rw [hhead]
    have hsub_split : (p +ᶠ fstSum rest) -ᶠ (q +ᶠ sndSum rest) =
        (p -ᶠ q) +ᶠ (fstSum rest -ᶠ sndSum rest) := by
      unfold fsub
      rw [neg_add, OrderedField.add_assoc p (fstSum rest),
          add_left_comm (fstSum rest) (⁻ᶠ q) (⁻ᶠ sndSum rest),
          ← OrderedField.add_assoc p (⁻ᶠ q)]
    rw [hsub_split,
        OrderedField.left_distrib ((a *ᶠ a) /ᶠ b),
        OrderedField.left_distrib (((a -ᶠ b) *ᶠ (a -ᶠ b)) /ᶠ b),
        OrderedField.left_distrib (ftwo *ᶠ ((a *ᶠ (a -ᶠ b)) /ᶠ b))]
    let A1 := ((a *ᶠ a) /ᶠ b) *ᶠ (((p -ᶠ q) *ᶠ (p -ᶠ q)) /ᶠ q)
    let B1 := (((a -ᶠ b) *ᶠ (a -ᶠ b)) /ᶠ b) *ᶠ q
    let C1 := (ftwo *ᶠ ((a *ᶠ (a -ᶠ b)) /ᶠ b)) *ᶠ (p -ᶠ q)
    let A2 := ((a *ᶠ a) /ᶠ b) *ᶠ chi2ContSum rest
    let B2 := (((a -ᶠ b) *ᶠ (a -ᶠ b)) /ᶠ b) *ᶠ sndSum rest
    let C2 := (ftwo *ᶠ ((a *ᶠ (a -ᶠ b)) /ᶠ b)) *ᶠ (fstSum rest -ᶠ sndSum rest)
    change ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2) =
           ((A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2)
    calc ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2)
        = ((A1 +ᶠ B1) +ᶠ (A2 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          rw [OrderedField.add_assoc, add_left_comm C1 (A2 +ᶠ B2) C2, ← OrderedField.add_assoc]
      _ = ((A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          congr 1
          rw [OrderedField.add_assoc, add_left_comm B1 A2 B2, ← OrderedField.add_assoc]

theorem theorem17c_stopping_hazard_chain_rule_and_horizon_lock
    (h_star h_infl h_lock l_exit l_cont : F)
    (pls pqs : List (F × F))
    (K : Nat) (a_short a_short' d_verify d_verify' : F)
    (hh_lock_pos : Z0 <ᶠ h_lock) (hh_lock_le : h_lock ≤ᶠ h_star)
    (hh_infl_gt : h_star <ᶠ h_infl) (hh_infl_lt1 : h_infl <ᶠ O1)
    (hpls_sum : fstSum pls = O1)
    (hpqs_pos : allSndPos pqs) (hpqs_fsum : fstSum pqs = O1) (hpqs_ssum : sndSum pqs = O1)
    (hK : 0 < K)
    (hashort : a_short ≤ᶠ a_short')
    (hdv_pos : Z0 <ᶠ d_verify) (hdv_gt : d_verify <ᶠ d_verify') :
    -- (1) Exact joint binary-exit + continuation probability normalization (= 1)
    (∀ (h : F) (ps : List F), sumF ps = O1 →
      h +ᶠ sumF (scaleList (O1 -ᶠ h) ps) = O1) ∧
    -- (2) Exact additive log-ratio KL Chain-Rule Decomposition:
    --     KL_full = (h* * l_exit + (1 - h*) * l_cont) + (1 - h*) * KL_cont
    (h_star *ᶠ l_exit +ᶠ
       linDivSum (pls.map (fun pl => ((O1 -ᶠ h_star) *ᶠ pl.1, l_cont +ᶠ pl.2))) =
     (h_star *ᶠ l_exit +ᶠ (O1 -ᶠ h_star) *ᶠ l_cont) +ᶠ
       (O1 -ᶠ h_star) *ᶠ linDivSum pls) ∧
    -- (3) Exact rational Pearson chi^2 Chain-Rule Decomposition (0 transcendental axioms!):
    --     chi^2_full(p* || q_infl) = chi^2_Bern(h* || h_infl) + ((1 - h*)^2 / (1 - h_infl)) * chi^2_cont
    (chi2FullJoint h_star h_infl pqs =
       chi2Bern h_star h_infl +ᶠ
         (((O1 -ᶠ h_star) *ᶠ (O1 -ᶠ h_star)) /ᶠ (O1 -ᶠ h_infl)) *ᶠ chi2ContSum pqs ∧
     Z0 <ᶠ chi2Bern h_star h_infl ∧
     chi2Bern h_star h_infl ≤ᶠ chi2FullJoint h_star h_infl pqs) ∧
    -- (4) Strict Reasoning-Horizon & K-Check Verification Collapse when h_infl > h* (Law #19/#22):
    --     1 / h_infl < 1 / h*, relative shrinkage = (h_infl - h*) / h_infl > 0,
    --     (1 - h_infl)^K < (1 - h*)^K, and horizonAcc drops at constant skill
    (O1 /ᶠ h_infl <ᶠ O1 /ᶠ h_star ∧
     ((O1 /ᶠ h_star -ᶠ O1 /ᶠ h_infl) /ᶠ (O1 /ᶠ h_star)) = (h_infl -ᶠ h_star) /ᶠ h_infl ∧
     fpow (O1 -ᶠ h_infl) K <ᶠ fpow (O1 -ᶠ h_star) K ∧
     horizonAcc a_short h_infl K d_verify <ᶠ horizonAcc a_short h_star K d_verify) ∧
    -- (5) Hazard-Locked Forking Optimization (0 < h_lock <= h* < 1, A_short' >= A_short,
    --     d_verify' > d_verify > 0): preserves/extends horizon 1/h* <= 1/h_lock, preserves/increases
    --     K-check survival, and STRICTLY improves total accuracy with exact 3-term >= 0 split!
    (O1 /ᶠ h_star ≤ᶠ O1 /ᶠ h_lock ∧
     fpow (O1 -ᶠ h_star) K ≤ᶠ fpow (O1 -ᶠ h_lock) K ∧
     horizonAcc a_short' h_lock K d_verify' -ᶠ horizonAcc a_short h_star K d_verify =
       ((a_short' -ᶠ a_short) +ᶠ
        (fpow (O1 -ᶠ h_lock) K -ᶠ fpow (O1 -ᶠ h_star) K) *ᶠ d_verify') +ᶠ
       fpow (O1 -ᶠ h_star) K *ᶠ (d_verify' -ᶠ d_verify) ∧
     horizonAcc a_short h_star K d_verify <ᶠ horizonAcc a_short' h_lock K d_verify') := by
  have hh_star_pos : Z0 <ᶠ h_star := lt_of_lt_of_le hh_lock_pos hh_lock_le
  have hh_star_lt1 : h_star <ᶠ O1 := lt_trans hh_infl_gt hh_infl_lt1
  have hh_infl_pos : Z0 <ᶠ h_infl := lt_trans hh_star_pos hh_infl_gt
  have h1m_infl_pos : Z0 <ᶠ O1 -ᶠ h_infl := sub_pos_of_lt hh_infl_lt1
  have h1m_star_pos : Z0 <ᶠ O1 -ᶠ h_star := sub_pos_of_lt hh_star_lt1
  -- (1) Joint normalization
  have hnorm : ∀ (h : F) (ps : List F), sumF ps = O1 →
      h +ᶠ sumF (scaleList (O1 -ᶠ h) ps) = O1 := by
    intro h ps hsum
    rw [sumF_scale, hsum, mul_one, OrderedField.add_comm, sub_add_cancel]
  -- (2) KL chain rule
  have hkl_chain : h_star *ᶠ l_exit +ᶠ
      linDivSum (pls.map (fun pl => ((O1 -ᶠ h_star) *ᶠ pl.1, l_cont +ᶠ pl.2))) =
      (h_star *ᶠ l_exit +ᶠ (O1 -ᶠ h_star) *ᶠ l_cont) +ᶠ
      (O1 -ᶠ h_star) *ᶠ linDivSum pls := by
    rw [linDivSum_chain (O1 -ᶠ h_star) l_cont pls, hpls_sum, mul_one,
        OrderedField.left_distrib (O1 -ᶠ h_star), OrderedField.add_assoc]
  -- (3) Pearson chi^2 chain rule
  have hchi2_eq : chi2FullJoint h_star h_infl pqs =
      chi2Bern h_star h_infl +ᶠ
        (((O1 -ᶠ h_star) *ᶠ (O1 -ᶠ h_star)) /ᶠ (O1 -ᶠ h_infl)) *ᶠ chi2ContSum pqs := by
    unfold chi2FullJoint chi2Bern
    rw [chi2_scaled_sum (O1 -ᶠ h_star) (O1 -ᶠ h_infl) h1m_infl_pos pqs hpqs_pos,
        hpqs_fsum, hpqs_ssum, sub_self, mul_zero, add_zero, mul_one]
    let E := ((h_star -ᶠ h_infl) *ᶠ (h_star -ᶠ h_infl)) /ᶠ h_infl
    let C := (((O1 -ᶠ h_star) *ᶠ (O1 -ᶠ h_star)) /ᶠ (O1 -ᶠ h_infl)) *ᶠ chi2ContSum pqs
    let B2 := (((O1 -ᶠ h_star) -ᶠ (O1 -ᶠ h_infl)) *ᶠ ((O1 -ᶠ h_star) -ᶠ (O1 -ᶠ h_infl))) /ᶠ (O1 -ᶠ h_infl)
    change E +ᶠ (C +ᶠ B2) = (E +ᶠ B2) +ᶠ C
    rw [OrderedField.add_comm C B2, ← OrderedField.add_assoc]
  have hchi2_bern_pos : Z0 <ᶠ chi2Bern h_star h_infl := by
    unfold chi2Bern
    have hexit_pos : Z0 <ᶠ ((h_star -ᶠ h_infl) *ᶠ (h_star -ᶠ h_infl)) /ᶠ h_infl :=
      div_pos (sq_pos_of_ne_zero (fun h0 => (ne_of_lt hh_infl_gt) (sub_eq_zero_iff.mp h0))) hh_infl_pos
    exact add_pos_of_pos_of_nonneg hexit_pos (div_nonneg (sq_nonneg _) h1m_infl_pos)
  have hchi2_le : chi2Bern h_star h_infl ≤ᶠ chi2FullJoint h_star h_infl pqs := by
    rw [hchi2_eq]
    have hcont_nn : Z0 ≤ᶠ (((O1 -ᶠ h_star) *ᶠ (O1 -ᶠ h_star)) /ᶠ (O1 -ᶠ h_infl)) *ᶠ chi2ContSum pqs :=
      OrderedField.mul_nonneg _ _
        (div_nonneg (sq_nonneg _) h1m_infl_pos)
        (chi2ContSum_nonneg pqs hpqs_pos)
    have h := OrderedField.add_le_add_left Z0 _ (chi2Bern h_star h_infl) hcont_nn
    rwa [add_zero] at h
  -- (4) Strict collapse when h_infl > h*
  have hlen_lt : O1 /ᶠ h_infl <ᶠ O1 /ᶠ h_star :=
    div_lt_div_of_pos_left_denom zero_lt_one hh_star_pos hh_infl_gt
  have hrel_shrink : ((O1 /ᶠ h_star -ᶠ O1 /ᶠ h_infl) /ᶠ (O1 /ᶠ h_star)) =
      (h_infl -ᶠ h_star) /ᶠ h_infl := by
    have hhs_ne : h_star ≠ Z0 := (ne_of_lt hh_star_pos).symm
    have hhi_ne : h_infl ≠ Z0 := (ne_of_lt hh_infl_pos).symm
    have h1hs_ne : O1 /ᶠ h_star ≠ Z0 := (ne_of_lt (div_pos zero_lt_one hh_star_pos)).symm
    apply mul_right_cancel h1hs_ne
    rw [div_mul_cancel h1hs_ne]
    apply mul_right_cancel (mul_ne_zero hhs_ne hhi_ne)
    rw [div_sub_div hhs_ne hhi_ne, OrderedField.one_mul, OrderedField.one_mul,
        div_mul_cancel (mul_ne_zero hhs_ne hhi_ne)]
    symm
    calc (((h_infl -ᶠ h_star) /ᶠ h_infl) *ᶠ (O1 /ᶠ h_star)) *ᶠ (h_star *ᶠ h_infl)
        = (((h_infl -ᶠ h_star) /ᶠ h_infl) *ᶠ h_infl) *ᶠ ((O1 /ᶠ h_star) *ᶠ h_star) := by
          rw [OrderedField.mul_assoc ((h_infl -ᶠ h_star) /ᶠ h_infl) (O1 /ᶠ h_star),
              OrderedField.mul_comm h_star h_infl,
              mul_left_comm (O1 /ᶠ h_star) h_infl h_star,
              ← OrderedField.mul_assoc ((h_infl -ᶠ h_star) /ᶠ h_infl) h_infl]
      _ = h_infl -ᶠ h_star := by rw [div_mul_cancel hhi_ne, div_mul_cancel hhs_ne, mul_one]
  have h1m_lt : O1 -ᶠ h_infl <ᶠ O1 -ᶠ h_star := by
    apply lt_of_sub_pos; rw [sub_sub_sub_cancel]; exact sub_pos_of_lt hh_infl_gt
  have hpow_lt : fpow (O1 -ᶠ h_infl) K <ᶠ fpow (O1 -ᶠ h_star) K :=
    fpow_strict_mono (le_of_lt h1m_infl_pos) h1m_lt hK
  have hacc_drop : horizonAcc a_short h_infl K d_verify <ᶠ horizonAcc a_short h_star K d_verify := by
    unfold horizonAcc
    exact add_lt_add_left (mul_lt_mul_of_pos_right hpow_lt hdv_pos) a_short
  -- (5) Hazard-locked dominance
  have hlen_lock : O1 /ᶠ h_star ≤ᶠ O1 /ᶠ h_lock :=
    div_le_div_of_pos_left_denom (le_of_lt zero_lt_one) hh_lock_pos hh_lock_le
  have h1m_lock_ge : O1 -ᶠ h_star ≤ᶠ O1 -ᶠ h_lock := by
    apply le_of_sub_nonneg; rw [sub_sub_sub_cancel]; exact sub_nonneg_of_le hh_lock_le
  have hpow_lock_ge : fpow (O1 -ᶠ h_star) K ≤ᶠ fpow (O1 -ᶠ h_lock) K :=
    fpow_mono (le_of_lt h1m_star_pos) h1m_lock_ge K
  have hacc_decomp : horizonAcc a_short' h_lock K d_verify' -ᶠ horizonAcc a_short h_star K d_verify =
      ((a_short' -ᶠ a_short) +ᶠ
       (fpow (O1 -ᶠ h_lock) K -ᶠ fpow (O1 -ᶠ h_star) K) *ᶠ d_verify') +ᶠ
      fpow (O1 -ᶠ h_star) K *ᶠ (d_verify' -ᶠ d_verify) := by
    unfold horizonAcc
    let P_l := fpow (O1 -ᶠ h_lock) K
    let P_s := fpow (O1 -ᶠ h_star) K
    change (a_short' +ᶠ P_l *ᶠ d_verify') -ᶠ (a_short +ᶠ P_s *ᶠ d_verify) =
           ((a_short' -ᶠ a_short) +ᶠ (P_l -ᶠ P_s) *ᶠ d_verify') +ᶠ P_s *ᶠ (d_verify' -ᶠ d_verify)
    have hsplit_prod : P_l *ᶠ d_verify' -ᶠ P_s *ᶠ d_verify =
        (P_l -ᶠ P_s) *ᶠ d_verify' +ᶠ P_s *ᶠ (d_verify' -ᶠ d_verify) := by
      rw [right_distrib_sub, left_distrib_sub]
      unfold fsub
      rw [OrderedField.add_assoc (P_l *ᶠ d_verify'),
          ← OrderedField.add_assoc (⁻ᶠ (P_s *ᶠ d_verify')) (P_s *ᶠ d_verify') (⁻ᶠ (P_s *ᶠ d_verify)),
          OrderedField.add_left_neg, OrderedField.zero_add]
    have hre : (a_short' +ᶠ P_l *ᶠ d_verify') -ᶠ (a_short +ᶠ P_s *ᶠ d_verify) =
        (a_short' -ᶠ a_short) +ᶠ (P_l *ᶠ d_verify' -ᶠ P_s *ᶠ d_verify) := by
      unfold fsub
      rw [neg_add, OrderedField.add_assoc a_short',
          add_left_comm (P_l *ᶠ d_verify') (⁻ᶠ a_short) (⁻ᶠ (P_s *ᶠ d_verify)),
          ← OrderedField.add_assoc a_short']
    rw [hre, hsplit_prod, OrderedField.add_assoc]
  have hacc_strict : horizonAcc a_short h_star K d_verify <ᶠ horizonAcc a_short' h_lock K d_verify' := by
    apply lt_of_sub_pos
    rw [hacc_decomp]
    have hdv'_pos : Z0 <ᶠ d_verify' := lt_trans hdv_pos hdv_gt
    have ht12_nn : Z0 ≤ᶠ (a_short' -ᶠ a_short) +ᶠ
        (fpow (O1 -ᶠ h_lock) K -ᶠ fpow (O1 -ᶠ h_star) K) *ᶠ d_verify' :=
      add_nonneg (sub_nonneg_of_le hashort)
        (OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hpow_lock_ge) (le_of_lt hdv'_pos))
    have ht3_pos : Z0 <ᶠ fpow (O1 -ᶠ h_star) K *ᶠ (d_verify' -ᶠ d_verify) :=
      OrderedField.mul_pos _ _ (fpow_pos h1m_star_pos K) (sub_pos_of_lt hdv_gt)
    exact add_pos_of_nonneg_of_pos ht12_nn ht3_pos
  exact ⟨hnorm, hkl_chain,
         ⟨hchi2_eq, hchi2_bern_pos, hchi2_le⟩,
         ⟨hlen_lt, hrel_shrink, hpow_lt, hacc_drop⟩,
         ⟨hlen_lock, hpow_lock_ge, hacc_decomp, hacc_strict⟩⟩

-- =========================================================================
-- THEOREM 17d: Scale-Space Advantage-Weighted RLVR (GRPO-Scale)
--              Breaking the Teacher Distillation Ceiling
-- =========================================================================

def allProbNonneg : List (F × F) → Prop
  | [] => True
  | (p, _) :: rest => Z0 ≤ᶠ p ∧ allProbNonneg rest

def probSum : List (F × F) → F
  | [] => Z0
  | (p, _) :: rest => p +ᶠ probSum rest

def expReward : List (F × F) → F
  | [] => Z0
  | (p, r) :: rest => p *ᶠ r +ᶠ expReward rest

def rewardVar (r_bar : F) : List (F × F) → F
  | [] => Z0
  | (p, r) :: rest => p *ᶠ ((r -ᶠ r_bar) *ᶠ (r -ᶠ r_bar)) +ᶠ rewardVar r_bar rest

def allTiltNonneg (eta r_bar : F) : List (F × F) → Prop
  | [] => True
  | (_, r) :: rest => Z0 ≤ᶠ O1 +ᶠ eta *ᶠ (r -ᶠ r_bar) ∧ allTiltNonneg eta r_bar rest

def grpoTiltList (eta r_bar : F) : List (F × F) → List (F × F)
  | [] => []
  | (p, r) :: rest => (p *ᶠ (O1 +ᶠ eta *ᶠ (r -ᶠ r_bar)), r) :: grpoTiltList eta r_bar rest

def hasActiveVariance (r_bar : F) : List (F × F) → Prop
  | [] => False
  | (p, r) :: rest => (Z0 <ᶠ p ∧ r ≠ r_bar) ∨ hasActiveVariance r_bar rest

def qSum3 : List (F × F × F) → F
  | [] => Z0
  | (q, _, _) :: rest => q +ᶠ qSum3 rest

def pSum3 : List (F × F × F) → F
  | [] => Z0
  | (_, p, _) :: rest => p +ᶠ pSum3 rest

def qExp3 : List (F × F × F) → F
  | [] => Z0
  | (q, _, r) :: rest => q *ᶠ r +ᶠ qExp3 rest

def pExp3 : List (F × F × F) → F
  | [] => Z0
  | (_, p, r) :: rest => p *ᶠ r +ᶠ pExp3 rest

def centeredDiffSum (r_bar : F) : List (F × F × F) → F
  | [] => Z0
  | (q, p, r) :: rest => (q -ᶠ p) *ᶠ (r -ᶠ r_bar) +ᶠ centeredDiffSum r_bar rest

noncomputable def absDiffBoundSum (r_bar : F) : List (F × F × F) → F
  | [] => Z0
  | (q, p, r) :: rest => fabs (q -ᶠ p) *ᶠ fabs (r -ᶠ r_bar) +ᶠ absDiffBoundSum r_bar rest

def allQEqP : List (F × F × F) → Prop
  | [] => True
  | (q, p, _) :: rest => q = p ∧ allQEqP rest

private theorem centeredDiffSum_eq (r_bar : F) :
    ∀ qprs : List (F × F × F),
      centeredDiffSum r_bar qprs =
        (qExp3 qprs -ᶠ pExp3 qprs) -ᶠ (qSum3 qprs -ᶠ pSum3 qprs) *ᶠ r_bar
  | [] => by
    dsimp [centeredDiffSum, qExp3, pExp3, qSum3, pSum3]
    rw [sub_self, zero_mul, sub_zero]
  | (q, p, r) :: rest => by
    dsimp [centeredDiffSum, qExp3, pExp3, qSum3, pSum3]
    rw [centeredDiffSum_eq r_bar rest]
    have hhead : (q -ᶠ p) *ᶠ (r -ᶠ r_bar) = (q *ᶠ r -ᶠ p *ᶠ r) -ᶠ (q -ᶠ p) *ᶠ r_bar := by
      rw [left_distrib_sub, right_distrib_sub]
    have hqexp : (q *ᶠ r +ᶠ qExp3 rest) -ᶠ (p *ᶠ r +ᶠ pExp3 rest) =
        (q *ᶠ r -ᶠ p *ᶠ r) +ᶠ (qExp3 rest -ᶠ pExp3 rest) := by
      unfold fsub
      rw [neg_add, OrderedField.add_assoc (q *ᶠ r),
          add_left_comm (qExp3 rest) (⁻ᶠ (p *ᶠ r)) (⁻ᶠ pExp3 rest),
          ← OrderedField.add_assoc (q *ᶠ r)]
    have hqsum : (q +ᶠ qSum3 rest) -ᶠ (p +ᶠ pSum3 rest) =
        (q -ᶠ p) +ᶠ (qSum3 rest -ᶠ pSum3 rest) := by
      unfold fsub
      rw [neg_add, OrderedField.add_assoc q,
          add_left_comm (qSum3 rest) (⁻ᶠ p) (⁻ᶠ pSum3 rest),
          ← OrderedField.add_assoc q]
    rw [hhead, hqexp, hqsum, right_distrib]
    let E1 := q *ᶠ r -ᶠ p *ᶠ r
    let S1 := (q -ᶠ p) *ᶠ r_bar
    let E2 := qExp3 rest -ᶠ pExp3 rest
    let S2 := (qSum3 rest -ᶠ pSum3 rest) *ᶠ r_bar
    change (E1 -ᶠ S1) +ᶠ (E2 -ᶠ S2) = (E1 +ᶠ E2) -ᶠ (S1 +ᶠ S2)
    unfold fsub
    rw [neg_add, OrderedField.add_assoc E1,
        add_left_comm (⁻ᶠ S1) E2 (⁻ᶠ S2),
        ← OrderedField.add_assoc E1]

private theorem centeredDiffSum_le_abs (r_bar : F) :
    ∀ qprs : List (F × F × F),
      centeredDiffSum r_bar qprs ≤ᶠ absDiffBoundSum r_bar qprs
  | [] => OrderedField.le_refl Z0
  | (q, p, r) :: rest => by
    dsimp [centeredDiffSum, absDiffBoundSum]
    exact add_le_add (le_fabs_mul (q -ᶠ p) (r -ᶠ r_bar)) (centeredDiffSum_le_abs r_bar rest)

private theorem centeredDiffSum_zero_of_eq (r_bar : F) :
    ∀ qprs : List (F × F × F), allQEqP qprs → centeredDiffSum r_bar qprs = Z0
  | [], _ => rfl
  | (q, p, _) :: rest, ⟨hqp, hrest⟩ => by
    dsimp [centeredDiffSum]
    rw [hqp, sub_self, zero_mul, OrderedField.zero_add]
    exact centeredDiffSum_zero_of_eq r_bar rest hrest

private theorem absDiffBoundSum_zero_of_eq (r_bar : F) :
    ∀ qprs : List (F × F × F), allQEqP qprs → absDiffBoundSum r_bar qprs = Z0
  | [], _ => rfl
  | (q, p, r) :: rest, ⟨hqp, hrest⟩ => by
    dsimp [absDiffBoundSum]
    rw [hqp, sub_self, fabs_zero, zero_mul, OrderedField.zero_add]
    exact absDiffBoundSum_zero_of_eq r_bar rest hrest

private theorem grpoTilt_nonneg (eta r_bar : F) :
    ∀ trajs : List (F × F),
      allProbNonneg trajs → allTiltNonneg eta r_bar trajs →
        allProbNonneg (grpoTiltList eta r_bar trajs)
  | [], _, _ => trivial
  | (p, r) :: rest, ⟨hp, hprest⟩, ⟨ht, htrest⟩ => by
    dsimp [grpoTiltList, allProbNonneg]
    exact ⟨OrderedField.mul_nonneg p _ hp ht, grpoTilt_nonneg eta r_bar rest hprest htrest⟩

private theorem sum_adv_eq (r_bar : F) :
    ∀ trajs : List (F × F),
      expReward trajs -ᶠ probSum trajs *ᶠ r_bar =
        linDivSum (trajs.map (fun pr => (pr.1, pr.2 -ᶠ r_bar)))
  | [] => by dsimp [expReward, probSum, List.map, linDivSum]; rw [zero_mul, sub_self]
  | (p, r) :: rest => by
    dsimp [expReward, probSum, List.map, linDivSum]
    rw [← sum_adv_eq r_bar rest, left_distrib_sub p r r_bar, right_distrib]
    unfold fsub
    rw [neg_add, OrderedField.add_assoc (p *ᶠ r),
        add_left_comm (expReward rest) (⁻ᶠ (p *ᶠ r_bar)) (⁻ᶠ (probSum rest *ᶠ r_bar)),
        ← OrderedField.add_assoc (p *ᶠ r)]

private theorem grpoTilt_probSum (eta r_bar : F) :
    ∀ trajs : List (F × F),
      probSum (grpoTiltList eta r_bar trajs) =
        probSum trajs +ᶠ eta *ᶠ (expReward trajs -ᶠ probSum trajs *ᶠ r_bar)
  | [] => by
    dsimp [grpoTiltList, probSum, expReward]
    rw [zero_mul, sub_self, mul_zero, add_zero]
  | (p, r) :: rest => by
    dsimp [grpoTiltList, probSum, expReward]
    rw [grpoTilt_probSum eta r_bar rest]
    have hhead : p *ᶠ (O1 +ᶠ eta *ᶠ (r -ᶠ r_bar)) = p +ᶠ eta *ᶠ (p *ᶠ r -ᶠ p *ᶠ r_bar) := by
      rw [OrderedField.left_distrib, mul_one, mul_left_comm p eta (r -ᶠ r_bar),
          left_distrib_sub p r r_bar]
    rw [hhead, right_distrib]
    have hsub : (p *ᶠ r +ᶠ expReward rest) -ᶠ (p *ᶠ r_bar +ᶠ probSum rest *ᶠ r_bar) =
        (p *ᶠ r -ᶠ p *ᶠ r_bar) +ᶠ (expReward rest -ᶠ probSum rest *ᶠ r_bar) := by
      unfold fsub
      rw [neg_add, OrderedField.add_assoc (p *ᶠ r),
          add_left_comm (expReward rest) (⁻ᶠ (p *ᶠ r_bar)) (⁻ᶠ (probSum rest *ᶠ r_bar)),
          ← OrderedField.add_assoc (p *ᶠ r)]
    rw [hsub, OrderedField.left_distrib eta]
    rw [OrderedField.add_assoc p,
        add_left_comm (eta *ᶠ (p *ᶠ r -ᶠ p *ᶠ r_bar)) (probSum rest),
        ← OrderedField.add_assoc p]

private theorem grpoTilt_expReward_raw (eta r_bar : F) :
    ∀ trajs : List (F × F),
      expReward (grpoTiltList eta r_bar trajs) =
        expReward trajs +ᶠ
        eta *ᶠ (rewardVar r_bar trajs +ᶠ r_bar *ᶠ (expReward trajs -ᶠ probSum trajs *ᶠ r_bar))
  | [] => by
    dsimp [grpoTiltList, expReward, rewardVar, probSum]
    rw [zero_mul, sub_self, mul_zero, add_zero, mul_zero, add_zero]
  | (p, r) :: rest => by
    dsimp [grpoTiltList, expReward, rewardVar, probSum]
    rw [grpoTilt_expReward_raw eta r_bar rest]
    have hhead : (p *ᶠ (O1 +ᶠ eta *ᶠ (r -ᶠ r_bar))) *ᶠ r =
        p *ᶠ r +ᶠ eta *ᶠ (p *ᶠ ((r -ᶠ r_bar) *ᶠ (r -ᶠ r_bar)) +ᶠ r_bar *ᶠ (p *ᶠ r -ᶠ p *ᶠ r_bar)) := by
      rw [OrderedField.left_distrib p O1, mul_one, right_distrib]
      congr 1
      have hr : (r -ᶠ r_bar) *ᶠ r = (r -ᶠ r_bar) *ᶠ (r -ᶠ r_bar) +ᶠ r_bar *ᶠ (r -ᶠ r_bar) := by
        rw [← right_distrib, sub_add_cancel, OrderedField.mul_comm r (r -ᶠ r_bar)]
      calc (p *ᶠ (eta *ᶠ (r -ᶠ r_bar))) *ᶠ r
          = eta *ᶠ (p *ᶠ ((r -ᶠ r_bar) *ᶠ r)) := by
            rw [mul_left_comm p eta (r -ᶠ r_bar), OrderedField.mul_assoc eta,
                OrderedField.mul_assoc p (r -ᶠ r_bar) r]
        _ = eta *ᶠ (p *ᶠ ((r -ᶠ r_bar) *ᶠ (r -ᶠ r_bar)) +ᶠ r_bar *ᶠ (p *ᶠ r -ᶠ p *ᶠ r_bar)) := by
            rw [hr, OrderedField.left_distrib p, mul_left_comm p r_bar (r -ᶠ r_bar),
                left_distrib_sub p r r_bar]
    rw [hhead, right_distrib]
    have hsub : (p *ᶠ r +ᶠ expReward rest) -ᶠ (p *ᶠ r_bar +ᶠ probSum rest *ᶠ r_bar) =
        (p *ᶠ r -ᶠ p *ᶠ r_bar) +ᶠ (expReward rest -ᶠ probSum rest *ᶠ r_bar) := by
      unfold fsub
      rw [neg_add, OrderedField.add_assoc (p *ᶠ r),
          add_left_comm (expReward rest) (⁻ᶠ (p *ᶠ r_bar)) (⁻ᶠ (probSum rest *ᶠ r_bar)),
          ← OrderedField.add_assoc (p *ᶠ r)]
    rw [hsub, OrderedField.left_distrib r_bar]
    let V1 := p *ᶠ ((r -ᶠ r_bar) *ᶠ (r -ᶠ r_bar))
    let M1 := r_bar *ᶠ (p *ᶠ r -ᶠ p *ᶠ r_bar)
    let V2 := rewardVar r_bar rest
    let M2 := r_bar *ᶠ (expReward rest -ᶠ probSum rest *ᶠ r_bar)
    have hcomb : eta *ᶠ (V1 +ᶠ M1) +ᶠ eta *ᶠ (V2 +ᶠ M2) =
        eta *ᶠ ((V1 +ᶠ V2) +ᶠ (M1 +ᶠ M2)) := by
      rw [← OrderedField.left_distrib eta]
      congr 1
      rw [OrderedField.add_assoc V1 M1, add_left_comm M1 V2 M2, ← OrderedField.add_assoc V1 V2]
    rw [OrderedField.add_assoc (p *ᶠ r),
        add_left_comm (eta *ᶠ (V1 +ᶠ M1)) (expReward rest),
        hcomb, ← OrderedField.add_assoc (p *ᶠ r)]

private theorem rewardVar_nonneg (r_bar : F) :
    ∀ trajs : List (F × F), allProbNonneg trajs → Z0 ≤ᶠ rewardVar r_bar trajs
  | [], _ => OrderedField.le_refl Z0
  | (p, r) :: rest, ⟨hp, hrest⟩ => by
    dsimp [rewardVar]
    exact add_nonneg (OrderedField.mul_nonneg p _ hp (sq_nonneg (r -ᶠ r_bar)))
      (rewardVar_nonneg r_bar rest hrest)

private theorem rewardVar_pos_iff (r_bar : F) :
    ∀ trajs : List (F × F), allProbNonneg trajs →
      (Z0 <ᶠ rewardVar r_bar trajs ↔ hasActiveVariance r_bar trajs)
  | [], _ => by
    dsimp [rewardVar, hasActiveVariance]
    exact ⟨fun h => lt_irrefl Z0 h, False.elim⟩
  | (p, r) :: rest, ⟨hp, hrest⟩ => by
    dsimp [rewardVar, hasActiveVariance]
    constructor
    · intro hpos
      by_cases hact : Z0 <ᶠ p ∧ r ≠ r_bar
      · exact Or.inl hact
      · right
        have hterm0 : p *ᶠ ((r -ᶠ r_bar) *ᶠ (r -ᶠ r_bar)) = Z0 := by
          by_cases hp0 : p = Z0
          · rw [hp0, zero_mul]
          · have hp_pos : Z0 <ᶠ p := lt_of_le_of_ne hp (Ne.symm hp0)
            have hr_eq : r = r_bar := by
              by_cases hne : r = r_bar
              · exact hne
              · exact False.elim (hact ⟨hp_pos, hne⟩)
            rw [hr_eq, sub_self, mul_zero, mul_zero]
        rw [hterm0, OrderedField.zero_add] at hpos
        exact (rewardVar_pos_iff r_bar rest hrest).mp hpos
    · intro hor
      rcases hor with ⟨hp_pos, hr_ne⟩ | hrest_act
      · exact add_pos_of_pos_of_nonneg
          (OrderedField.mul_pos p _ hp_pos (sq_pos_of_ne_zero (sub_ne_zero_of_ne hr_ne)))
          (rewardVar_nonneg r_bar rest hrest)
      · exact add_pos_of_nonneg_of_pos
          (OrderedField.mul_nonneg p _ hp (sq_nonneg _))
          ((rewardVar_pos_iff r_bar rest hrest).mpr hrest_act)

theorem theorem17d_scale_rlvr_breaks_teacher_ceiling
    (eta : F) (trajs : List (F × F))
    (heta : Z0 <ᶠ eta)
    (hp_nn : allProbNonneg trajs) (hp_sum : probSum trajs = O1)
    (htilt_nn : allTiltNonneg eta (expReward trajs) trajs) :
    let r_bar := expReward trajs
    let pi_trajs := grpoTiltList eta r_bar trajs
    -- (1) Pure Teacher-Distillation Ceiling: for ANY normalized student q and teacher p,
    --     E_q[R] - E_p[R] <= sum |q_i - p_i| * |R_i - R_bar|, collapsing to E_q[R] = E_p[R] at q = p
    (∀ qprs : List (F × F × F), qSum3 qprs = O1 → pSum3 qprs = O1 →
      qExp3 qprs -ᶠ pExp3 qprs = centeredDiffSum (pExp3 qprs) qprs ∧
      qExp3 qprs ≤ᶠ pExp3 qprs +ᶠ absDiffBoundSum (pExp3 qprs) qprs ∧
      (allQEqP qprs → qExp3 qprs = pExp3 qprs)) ∧
    -- (2) GRPO-Scale Advantage Tilt forms an EXACT valid probability distribution (pi_i >= 0, sum pi_i = 1)
    (allProbNonneg pi_trajs ∧ probSum pi_trajs = O1) ∧
    -- (3) Exact Variance-Gain Identity: E_pi[R] - R_bar = eta * Var_p(R) >= 0
    (expReward pi_trajs -ᶠ r_bar = eta *ᶠ rewardVar r_bar trajs ∧
     r_bar ≤ᶠ expReward pi_trajs) ∧
    -- (4) Strict Teacher-Ceiling Breakthrough iff non-degenerate active reward variance
    (r_bar <ᶠ expReward pi_trajs ↔ hasActiveVariance r_bar trajs) ∧
    -- (5) Explicit Binary Verifiable Pass/Fail (R in {0, 1}) Specialization:
    --     for 0 < p_pass < 1 and 0 < eta_b <= 1 / p_pass, 1 + eta_b*(R - p_pass) >= 0 on BOTH
    --     fail (R=0) and pass (R=1) rollouts, and E_pi[R] - p_pass = eta_b * p_pass * (1 - p_pass) > 0!
    (∀ p_pass eta_b : F,
      Z0 <ᶠ p_pass → p_pass <ᶠ O1 → Z0 <ᶠ eta_b → eta_b *ᶠ p_pass ≤ᶠ O1 →
      let b_trajs : List (F × F) := [(O1 -ᶠ p_pass, Z0), (p_pass, O1)]
      let b_rbar := expReward b_trajs
      let b_pi := grpoTiltList eta_b b_rbar b_trajs
      b_rbar = p_pass ∧
      allTiltNonneg eta_b b_rbar b_trajs ∧
      allProbNonneg b_pi ∧
      probSum b_pi = O1 ∧
      expReward b_pi -ᶠ p_pass = eta_b *ᶠ (p_pass *ᶠ (O1 -ᶠ p_pass)) ∧
      p_pass <ᶠ expReward b_pi) := by
  intro r_bar pi_trajs
  -- (1) Pure distillation ceiling
  have hceil : ∀ qprs : List (F × F × F), qSum3 qprs = O1 → pSum3 qprs = O1 →
      qExp3 qprs -ᶠ pExp3 qprs = centeredDiffSum (pExp3 qprs) qprs ∧
      qExp3 qprs ≤ᶠ pExp3 qprs +ᶠ absDiffBoundSum (pExp3 qprs) qprs ∧
      (allQEqP qprs → qExp3 qprs = pExp3 qprs) := by
    intro qprs hqs hps
    have hdiff_eq : qExp3 qprs -ᶠ pExp3 qprs = centeredDiffSum (pExp3 qprs) qprs := by
      rw [centeredDiffSum_eq (pExp3 qprs) qprs, hqs, hps, sub_self, zero_mul, sub_zero]
    have hle_bound : qExp3 qprs ≤ᶠ pExp3 qprs +ᶠ absDiffBoundSum (pExp3 qprs) qprs := by
      have h1 : qExp3 qprs -ᶠ pExp3 qprs ≤ᶠ absDiffBoundSum (pExp3 qprs) qprs := by
        rw [hdiff_eq]; exact centeredDiffSum_le_abs (pExp3 qprs) qprs
      have h2 := add_le_add_right h1 (pExp3 qprs)
      rw [sub_add_cancel, OrderedField.add_comm (absDiffBoundSum (pExp3 qprs) qprs)] at h2
      exact h2
    have heq_conv : allQEqP qprs → qExp3 qprs = pExp3 qprs := by
      intro hall
      apply sub_eq_zero_iff.mp
      rw [hdiff_eq, centeredDiffSum_zero_of_eq (pExp3 qprs) qprs hall]
    exact ⟨hdiff_eq, hle_bound, heq_conv⟩
  -- (2) GRPO-Scale simplex validity
  have hmean_cancel : expReward trajs -ᶠ probSum trajs *ᶠ r_bar = Z0 := by
    rw [hp_sum, OrderedField.one_mul]; exact sub_self r_bar
  have hpi_nn : allProbNonneg pi_trajs := grpoTilt_nonneg eta r_bar trajs hp_nn htilt_nn
  have hpi_sum : probSum pi_trajs = O1 := by
    dsimp only [pi_trajs]
    rw [grpoTilt_probSum eta r_bar trajs, hmean_cancel, mul_zero, add_zero, hp_sum]
  -- (3) Exact variance-gain identity
  have hvargain : expReward pi_trajs -ᶠ r_bar = eta *ᶠ rewardVar r_bar trajs := by
    dsimp only [pi_trajs]
    rw [grpoTilt_expReward_raw eta r_bar trajs, hmean_cancel, mul_zero, add_zero]
    exact add_sub_cancel_left r_bar (eta *ᶠ rewardVar r_bar trajs)
  have hge_rbar : r_bar ≤ᶠ expReward pi_trajs := by
    apply le_of_sub_nonneg; rw [hvargain]
    exact OrderedField.mul_nonneg eta _ (le_of_lt heta) (rewardVar_nonneg r_bar trajs hp_nn)
  -- (4) Strict breakthrough iff active variance
  have hstrict_iff : r_bar <ᶠ expReward pi_trajs ↔ hasActiveVariance r_bar trajs := by
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hvargain] at hsp
      exact (rewardVar_pos_iff r_bar trajs hp_nn).mp (pos_of_mul_pos_right heta hsp)
    · intro hact
      apply lt_of_sub_pos; rw [hvargain]
      exact OrderedField.mul_pos eta _ heta ((rewardVar_pos_iff r_bar trajs hp_nn).mpr hact)
  -- (5) Binary pass/fail specialization
  have hbin : ∀ p_pass eta_b : F,
      Z0 <ᶠ p_pass → p_pass <ᶠ O1 → Z0 <ᶠ eta_b → eta_b *ᶠ p_pass ≤ᶠ O1 →
      let b_trajs : List (F × F) := [(O1 -ᶠ p_pass, Z0), (p_pass, O1)]
      let b_rbar := expReward b_trajs
      let b_pi := grpoTiltList eta_b b_rbar b_trajs
      b_rbar = p_pass ∧
      allTiltNonneg eta_b b_rbar b_trajs ∧
      allProbNonneg b_pi ∧
      probSum b_pi = O1 ∧
      expReward b_pi -ᶠ p_pass = eta_b *ᶠ (p_pass *ᶠ (O1 -ᶠ p_pass)) ∧
      p_pass <ᶠ expReward b_pi := by
    intro p_pass eta_b hp0 hp1 hetab hetab_ub b_trajs b_rbar b_pi
    have h1mp_pos : Z0 <ᶠ O1 -ᶠ p_pass := sub_pos_of_lt hp1
    have hbr : b_rbar = p_pass := by
      dsimp only [b_rbar, b_trajs, expReward]
      rw [mul_zero, OrderedField.zero_add, mul_one, add_zero]
    have hbp_nn : allProbNonneg b_trajs :=
      ⟨le_of_lt h1mp_pos, le_of_lt hp0, trivial⟩
    have hbp_sum : probSum b_trajs = O1 := by
      dsimp only [b_trajs, probSum]
      rw [add_zero, sub_add_cancel]
    have hbtilt : allTiltNonneg eta_b b_rbar b_trajs := by
      dsimp only [b_trajs, allTiltNonneg]
      rw [hbr]
      have ht0 : Z0 ≤ᶠ O1 +ᶠ eta_b *ᶠ (Z0 -ᶠ p_pass) := by
        rw [zero_sub, mul_neg]
        exact sub_nonneg_of_le hetab_ub
      have ht1 : Z0 ≤ᶠ O1 +ᶠ eta_b *ᶠ (O1 -ᶠ p_pass) :=
        le_of_lt (add_pos zero_lt_one (OrderedField.mul_pos _ _ hetab h1mp_pos))
      exact ⟨ht0, ht1, trivial⟩
    have hbpi_nn : allProbNonneg b_pi := grpoTilt_nonneg eta_b b_rbar b_trajs hbp_nn hbtilt
    have hbmean0 : expReward b_trajs -ᶠ probSum b_trajs *ᶠ b_rbar = Z0 := by
      rw [hbp_sum, OrderedField.one_mul]; exact sub_self b_rbar
    have hbpi_sum : probSum b_pi = O1 := by
      dsimp only [b_pi]
      rw [grpoTilt_probSum eta_b b_rbar b_trajs, hbmean0, mul_zero, add_zero, hbp_sum]
    have hbvar : rewardVar b_rbar b_trajs = p_pass *ᶠ (O1 -ᶠ p_pass) := by
      dsimp only [b_trajs, rewardVar]
      rw [hbr, zero_sub, neg_mul_neg, add_zero]
      calc (O1 -ᶠ p_pass) *ᶠ (p_pass *ᶠ p_pass) +ᶠ p_pass *ᶠ ((O1 -ᶠ p_pass) *ᶠ (O1 -ᶠ p_pass))
          = (p_pass *ᶠ (O1 -ᶠ p_pass)) *ᶠ p_pass +ᶠ (p_pass *ᶠ (O1 -ᶠ p_pass)) *ᶠ (O1 -ᶠ p_pass) := by
            rw [← OrderedField.mul_assoc (O1 -ᶠ p_pass) p_pass p_pass,
                OrderedField.mul_comm (O1 -ᶠ p_pass) p_pass,
                ← OrderedField.mul_assoc p_pass (O1 -ᶠ p_pass) (O1 -ᶠ p_pass)]
        _ = (p_pass *ᶠ (O1 -ᶠ p_pass)) *ᶠ (p_pass +ᶠ (O1 -ᶠ p_pass)) := (OrderedField.left_distrib ..).symm
        _ = p_pass *ᶠ (O1 -ᶠ p_pass) := by
            rw [OrderedField.add_comm p_pass, sub_add_cancel, mul_one]
    have hbgain : expReward b_pi -ᶠ p_pass = eta_b *ᶠ (p_pass *ᶠ (O1 -ᶠ p_pass)) := by
      rw [← hbr]
      dsimp only [b_pi]
      rw [grpoTilt_expReward_raw eta_b b_rbar b_trajs, hbmean0, mul_zero, add_zero,
          add_sub_cancel_left]
      rw [hbvar, hbr]
    have hblt : p_pass <ᶠ expReward b_pi := by
      apply lt_of_sub_pos; rw [hbgain]
      exact OrderedField.mul_pos eta_b _ hetab (OrderedField.mul_pos p_pass _ hp0 h1mp_pos)
    exact ⟨hbr, hbtilt, hbpi_nn, hbpi_sum, hbgain, hblt⟩
  exact ⟨hceil, ⟨hpi_nn, hpi_sum⟩, ⟨hvargain, hge_rbar⟩, hstrict_iff, hbin⟩

-- =========================================================================
-- THEOREM 17e: Two-Level Paired Variance Decomposition, Fixed-N Irreducible
--              Floor & Exact 99% Win-Probability Certification Law
-- =========================================================================

def pairedMeanVar (sig_b2 sig_w2 N K : F) : F :=
  (sig_b2 +ᶠ sig_w2 /ᶠ K) /ᶠ N

def snrSq (V delta : F) : F :=
  (delta *ᶠ delta) /ᶠ V

def cantelliWorstCaseFailBound (sig2 delta : F) : F :=
  sig2 /ᶠ (sig2 +ᶠ delta *ᶠ delta)

def cantelliMaxCertifiableWinProb (sig2 delta : F) : F :=
  (delta *ᶠ delta) /ᶠ (sig2 +ᶠ delta *ᶠ delta)

def macro3Var (b1 w1 n1 b2 w2 n2 b3 w3 n3 K : F) : F :=
  (pairedMeanVar b1 w1 n1 K +ᶠ pairedMeanVar b2 w2 n2 K +ᶠ pairedMeanVar b3 w3 n3 K) /ᶠ fnine

theorem theorem17e_two_level_paired_variance_and_99pct_power
    (sig_b2 sig_w2 N K z_alpha delta eps_fail : F)
    (hsb : Z0 <ᶠ sig_b2) (hsw : Z0 ≤ᶠ sig_w2)
    (hN : Z0 <ᶠ N) (hK : Z0 <ᶠ K)
    (hz : Z0 <ᶠ z_alpha) (hdelta : Z0 <ᶠ delta)
    (heps0 : Z0 <ᶠ eps_fail) (heps1 : eps_fail <ᶠ O1) :
    let V := pairedMeanVar sig_b2 sig_w2 N K
    let z2 := z_alpha *ᶠ z_alpha
    let d2 := delta *ᶠ delta
    let c_mult := (O1 -ᶠ eps_fail) /ᶠ eps_fail
    -- (1) Strict positivity & monotone reduction in prompt count N and draw count K
    (Z0 <ᶠ V ∧
     (∀ N1 N2 : F, Z0 <ᶠ N1 → N1 <ᶠ N2 →
       pairedMeanVar sig_b2 sig_w2 N2 K <ᶠ pairedMeanVar sig_b2 sig_w2 N1 K) ∧
     (∀ K1 K2 : F, Z0 <ᶠ K1 → K1 <ᶠ K2 →
       pairedMeanVar sig_b2 sig_w2 N K1 -ᶠ pairedMeanVar sig_b2 sig_w2 N K2 =
         (sig_w2 *ᶠ (K2 -ᶠ K1)) /ᶠ (N *ᶠ (K1 *ᶠ K2)) ∧
       pairedMeanVar sig_b2 sig_w2 N K2 ≤ᶠ pairedMeanVar sig_b2 sig_w2 N K1 ∧
       (pairedMeanVar sig_b2 sig_w2 N K2 <ᶠ pairedMeanVar sig_b2 sig_w2 N K1 ↔ Z0 <ᶠ sig_w2))) ∧
    -- (2) Strict Fixed-N Irreducible Asymptote (K -> inf Barrier):
    --     sigma_b^2 / N <= V(N, K) (< iff sigma_w^2 > 0), and whenever d2 < z2 * (sigma_b^2 / N),
    --     NO finite draw count K' > 0 can EVER reach snrSq(V(N, K'), delta) >= z2!
    (V -ᶠ sig_b2 /ᶠ N = sig_w2 /ᶠ (N *ᶠ K) ∧
     sig_b2 /ᶠ N ≤ᶠ V ∧
     (sig_b2 /ᶠ N <ᶠ V ↔ Z0 <ᶠ sig_w2) ∧
     (d2 <ᶠ z2 *ᶠ (sig_b2 /ᶠ N) →
       ∀ K' : F, Z0 <ᶠ K' → snrSq (pairedMeanVar sig_b2 sig_w2 N K') delta <ᶠ z2)) ∧
    -- (3) Exact Parametric Gaussian / CLT SNR Certification Equivalences (N and K forms):
    --     z^2 <= snrSq(V, delta) <-> z^2 * V <= Delta^2 <-> z^2 * (sigma_b^2 + sigma_w^2 / K) / Delta^2 <= N,
    --     plus exact minimum K threshold when N * Delta^2 > z^2 * sigma_b^2
    ((z2 ≤ᶠ snrSq V delta ↔ z2 *ᶠ V ≤ᶠ d2) ∧
     (z2 *ᶠ V ≤ᶠ d2 ↔ (z2 *ᶠ (sig_b2 +ᶠ sig_w2 /ᶠ K)) /ᶠ d2 ≤ᶠ N) ∧
     (z2 *ᶠ sig_b2 <ᶠ N *ᶠ d2 →
       (z2 *ᶠ V ≤ᶠ d2 ↔ (z2 *ᶠ sig_w2) /ᶠ (N *ᶠ d2 -ᶠ z2 *ᶠ sig_b2) ≤ᶠ K))) ∧
    -- (4) Exact Distribution-Free 2-Point Minimax Cantelli Certification Equivalences:
    --     cantelliWorstCaseFailBound(V, delta) <= eps_fail
    --     <-> 1 - eps_fail <= cantelliMaxCertifiableWinProb(V, delta)
    --     <-> ((1 - eps_fail) / eps_fail) * V <= Delta^2
    --     <-> (((1 - eps_fail) / eps_fail) * (sigma_b^2 + sigma_w^2 / K)) / Delta^2 <= N
    (Z0 <ᶠ c_mult ∧
     (cantelliWorstCaseFailBound V delta ≤ᶠ eps_fail ↔
        O1 -ᶠ eps_fail ≤ᶠ cantelliMaxCertifiableWinProb V delta) ∧
     (cantelliWorstCaseFailBound V delta ≤ᶠ eps_fail ↔ c_mult *ᶠ V ≤ᶠ d2) ∧
     (c_mult *ᶠ V ≤ᶠ d2 ↔ (c_mult *ᶠ (sig_b2 +ᶠ sig_w2 /ᶠ K)) /ᶠ d2 ≤ᶠ N)) := by
  intro V z2 d2 c_mult
  have hN_ne : N ≠ Z0 := (ne_of_lt hN).symm
  have hK_ne : K ≠ Z0 := (ne_of_lt hK).symm
  have hd2_pos : Z0 <ᶠ d2 := OrderedField.mul_pos delta delta hdelta hdelta
  have hz2_pos : Z0 <ᶠ z2 := OrderedField.mul_pos z_alpha z_alpha hz hz
  have hcmult_pos : Z0 <ᶠ c_mult := div_pos (sub_pos_of_lt heps1) heps0
  have hnum_pos : Z0 <ᶠ sig_b2 +ᶠ sig_w2 /ᶠ K :=
    add_pos_of_pos_of_nonneg hsb (div_nonneg hsw hK)
  have hV_pos : Z0 <ᶠ V := div_pos hnum_pos hN
  -- (1) Monotonicity in N and K
  have hmono_N : ∀ N1 N2 : F, Z0 <ᶠ N1 → N1 <ᶠ N2 →
      pairedMeanVar sig_b2 sig_w2 N2 K <ᶠ pairedMeanVar sig_b2 sig_w2 N1 K := by
    intro N1 N2 hN1 hN12
    unfold pairedMeanVar
    exact div_lt_div_of_pos_left_denom hnum_pos hN1 hN12
  have hmono_K : ∀ K1 K2 : F, Z0 <ᶠ K1 → K1 <ᶠ K2 →
      pairedMeanVar sig_b2 sig_w2 N K1 -ᶠ pairedMeanVar sig_b2 sig_w2 N K2 =
        (sig_w2 *ᶠ (K2 -ᶠ K1)) /ᶠ (N *ᶠ (K1 *ᶠ K2)) ∧
      pairedMeanVar sig_b2 sig_w2 N K2 ≤ᶠ pairedMeanVar sig_b2 sig_w2 N K1 ∧
      (pairedMeanVar sig_b2 sig_w2 N K2 <ᶠ pairedMeanVar sig_b2 sig_w2 N K1 ↔ Z0 <ᶠ sig_w2) := by
    intro K1 K2 hK1 hK12
    have hK2 : Z0 <ᶠ K2 := lt_trans hK1 hK12
    have hK1_ne : K1 ≠ Z0 := (ne_of_lt hK1).symm
    have hK2_ne : K2 ≠ Z0 := (ne_of_lt hK2).symm
    have hK12_pos : Z0 <ᶠ K1 *ᶠ K2 := OrderedField.mul_pos K1 K2 hK1 hK2
    have hK12_ne : K1 *ᶠ K2 ≠ Z0 := (ne_of_lt hK12_pos).symm
    have hNK12_pos : Z0 <ᶠ N *ᶠ (K1 *ᶠ K2) := OrderedField.mul_pos N _ hN hK12_pos
    have hid : pairedMeanVar sig_b2 sig_w2 N K1 -ᶠ pairedMeanVar sig_b2 sig_w2 N K2 =
        (sig_w2 *ᶠ (K2 -ᶠ K1)) /ᶠ (N *ᶠ (K1 *ᶠ K2)) := by
      unfold pairedMeanVar
      rw [div_sub_div_same, add_sub_add_left_cancel,
          div_sub_div hK1_ne hK2_ne, ← left_distrib_sub,
          div_div_eq_div_mul hK12_ne hN_ne, OrderedField.mul_comm (K1 *ᶠ K2) N]
    have hle : pairedMeanVar sig_b2 sig_w2 N K2 ≤ᶠ pairedMeanVar sig_b2 sig_w2 N K1 := by
      apply le_of_sub_nonneg; rw [hid]
      exact div_nonneg (OrderedField.mul_nonneg sig_w2 _ hsw (le_of_lt (sub_pos_of_lt hK12))) hNK12_pos
    have hiff : pairedMeanVar sig_b2 sig_w2 N K2 <ᶠ pairedMeanVar sig_b2 sig_w2 N K1 ↔ Z0 <ᶠ sig_w2 := by
      constructor
      · intro hlt
        have hsp := sub_pos_of_lt hlt
        rw [hid] at hsp
        have hm := mul_lt_mul_of_pos_right hsp hNK12_pos
        rw [zero_mul, div_mul_cancel (ne_of_lt hNK12_pos).symm] at hm
        exact pos_of_mul_pos_left (sub_pos_of_lt hK12) hm
      · intro hsw_pos
        apply lt_of_sub_pos; rw [hid]
        exact div_pos (OrderedField.mul_pos sig_w2 _ hsw_pos (sub_pos_of_lt hK12)) hNK12_pos
    exact ⟨hid, hle, hiff⟩
  -- (2) Fixed-N irreducible asymptote
  have hasym_diff : V -ᶠ sig_b2 /ᶠ N = sig_w2 /ᶠ (N *ᶠ K) := by
    dsimp only [V, pairedMeanVar]
    rw [div_sub_div_same, add_sub_cancel_left, div_div_eq_div_mul hK_ne hN_ne,
        OrderedField.mul_comm K N]
  have hasym_le : sig_b2 /ᶠ N ≤ᶠ V := by
    apply le_of_sub_nonneg; rw [hasym_diff]
    exact div_nonneg hsw (OrderedField.mul_pos N K hN hK)
  have hasym_iff : sig_b2 /ᶠ N <ᶠ V ↔ Z0 <ᶠ sig_w2 := by
    have hNK_pos : Z0 <ᶠ N *ᶠ K := OrderedField.mul_pos N K hN hK
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hasym_diff] at hsp
      have hm := mul_lt_mul_of_pos_right hsp hNK_pos
      rwa [zero_mul, div_mul_cancel (ne_of_lt hNK_pos).symm] at hm
    · intro hsw_pos
      apply lt_of_sub_pos; rw [hasym_diff]
      exact div_pos hsw_pos hNK_pos
  have himposs : d2 <ᶠ z2 *ᶠ (sig_b2 /ᶠ N) →
      ∀ K' : F, Z0 <ᶠ K' → snrSq (pairedMeanVar sig_b2 sig_w2 N K') delta <ᶠ z2 := by
    intro hd2_small K' hK'
    let V' := pairedMeanVar sig_b2 sig_w2 N K'
    have hV'_pos : Z0 <ᶠ V' :=
      div_pos (add_pos_of_pos_of_nonneg hsb (div_nonneg hsw hK')) hN
    have hfloor_le : sig_b2 /ᶠ N ≤ᶠ V' := by
      apply le_of_sub_nonneg
      dsimp only [V', pairedMeanVar]
      rw [div_sub_div_same, add_sub_cancel_left]
      exact div_nonneg (div_nonneg hsw hK') hN
    have hlt_z2V' : d2 <ᶠ z2 *ᶠ V' :=
      lt_of_lt_of_le hd2_small (mul_le_mul_of_nonneg_left hfloor_le (le_of_lt hz2_pos))
    unfold snrSq
    have hm := mul_lt_mul_of_pos_right hlt_z2V' (inv_pos hV'_pos)
    change d2 /ᶠ V' <ᶠ (z2 *ᶠ V') *ᶠ OrderedField.inv V' at hm
    rwa [OrderedField.mul_assoc, OrderedField.mul_inv_cancel V' (ne_of_lt hV'_pos).symm,
         mul_one] at hm
  -- (3) Parametric Gaussian SNR equivalences
  have hsnr_iff1 : z2 ≤ᶠ snrSq V delta ↔ z2 *ᶠ V ≤ᶠ d2 := by
    unfold snrSq
    exact le_div_iff_mul_le hV_pos
  have hmul_N_iff : ∀ m_mult : F,
      m_mult *ᶠ V ≤ᶠ d2 ↔ (m_mult *ᶠ (sig_b2 +ᶠ sig_w2 /ᶠ K)) /ᶠ d2 ≤ᶠ N := by
    intro m_mult
    dsimp only [V, pairedMeanVar]
    rw [mul_div_assoc, div_le_iff_le_mul hN, div_le_iff_le_mul hd2_pos,
        OrderedField.mul_comm d2 N]
  have hK_thresh : z2 *ᶠ sig_b2 <ᶠ N *ᶠ d2 →
      (z2 *ᶠ V ≤ᶠ d2 ↔ (z2 *ᶠ sig_w2) /ᶠ (N *ᶠ d2 -ᶠ z2 *ᶠ sig_b2) ≤ᶠ K) := by
    intro hheadroom
    have hrem_pos : Z0 <ᶠ N *ᶠ d2 -ᶠ z2 *ᶠ sig_b2 := sub_pos_of_lt hheadroom
    have hstep1 : z2 *ᶠ V ≤ᶠ d2 ↔ (z2 *ᶠ sig_w2) /ᶠ K ≤ᶠ N *ᶠ d2 -ᶠ z2 *ᶠ sig_b2 := by
      dsimp only [V, pairedMeanVar]
      rw [mul_div_assoc, div_le_iff_le_mul hN, OrderedField.mul_comm d2 N,
          OrderedField.left_distrib, ← mul_div_assoc]
      constructor
      · intro hm
        have hs := add_le_add_right hm (⁻ᶠ (z2 *ᶠ sig_b2))
        change (z2 *ᶠ sig_b2 +ᶠ z2 *ᶠ (sig_w2 /ᶠ K)) -ᶠ z2 *ᶠ sig_b2 ≤ᶠ
               N *ᶠ d2 -ᶠ z2 *ᶠ sig_b2 at hs
        rwa [add_sub_cancel_left] at hs
      · intro hle
        have hs := add_le_add_right hle (z2 *ᶠ sig_b2)
        rwa [sub_add_cancel, OrderedField.add_comm (z2 *ᶠ (sig_w2 /ᶠ K))] at hs
    rw [hstep1, div_le_iff_le_mul hK, div_le_iff_le_mul hrem_pos,
        OrderedField.mul_comm (N *ᶠ d2 -ᶠ z2 *ᶠ sig_b2) K]
  -- (4) Distribution-free Cantelli equivalences
  have hden_vd_pos : Z0 <ᶠ V +ᶠ d2 := add_pos hV_pos hd2_pos
  have hden_vd_ne : V +ᶠ d2 ≠ Z0 := (ne_of_lt hden_vd_pos).symm
  have hcomp_vd : cantelliWorstCaseFailBound V delta +ᶠ cantelliMaxCertifiableWinProb V delta = O1 := by
    unfold cantelliWorstCaseFailBound cantelliMaxCertifiableWinProb
    rw [div_add_div_same, div_self hden_vd_ne]
  have hcant_iff1 : cantelliWorstCaseFailBound V delta ≤ᶠ eps_fail ↔
      O1 -ᶠ eps_fail ≤ᶠ cantelliMaxCertifiableWinProb V delta := by
    have hwin_eq : cantelliMaxCertifiableWinProb V delta = O1 -ᶠ cantelliWorstCaseFailBound V delta := by
      rw [← hcomp_vd, add_sub_cancel_left]
    rw [hwin_eq]
    constructor
    · intro hle; apply le_of_sub_nonneg; rw [sub_sub_sub_cancel]; exact sub_nonneg_of_le hle
    · intro hle; apply le_of_sub_nonneg; rw [← sub_sub_sub_cancel O1]; exact sub_nonneg_of_le hle
  have hcant_iff2 : cantelliWorstCaseFailBound V delta ≤ᶠ eps_fail ↔ c_mult *ᶠ V ≤ᶠ d2 := by
    unfold cantelliWorstCaseFailBound
    dsimp only [c_mult]
    rw [div_le_iff_le_mul hden_vd_pos, OrderedField.left_distrib,
        div_mul_eq_mul_div, div_le_iff_le_mul heps0,
        OrderedField.mul_comm d2 eps_fail, right_distrib_sub, OrderedField.one_mul]
    constructor
    · intro hm1
      have hs := add_le_add_right hm1 (⁻ᶠ (eps_fail *ᶠ V))
      change V -ᶠ eps_fail *ᶠ V ≤ᶠ (eps_fail *ᶠ V +ᶠ eps_fail *ᶠ d2) -ᶠ eps_fail *ᶠ V at hs
      rwa [add_sub_cancel_left] at hs
    · intro hle
      have hs := add_le_add_right hle (eps_fail *ᶠ V)
      rwa [sub_add_cancel, OrderedField.add_comm (eps_fail *ᶠ d2)] at hs
  exact ⟨⟨hV_pos, hmono_N, hmono_K⟩,
         ⟨hasym_diff, hasym_le, hasym_iff, himposs⟩,
         ⟨hsnr_iff1, hmul_N_iff z2, hK_thresh⟩,
         ⟨hcmult_pos, hcant_iff1, hcant_iff2, hmul_N_iff c_mult⟩⟩

theorem theorem17e_macro3_two_level_variance
    (b1 w1 n1 b2 w2 n2 b3 w3 n3 sN K : F)
    (hn1 : Z0 <ᶠ n1) (hn2 : Z0 <ᶠ n2) (hn3 : Z0 <ᶠ n3)
    (hsN : Z0 <ᶠ sN) (hK : Z0 <ᶠ K) :
    let B_macro := (b1 /ᶠ n1 +ᶠ b2 /ᶠ n2 +ᶠ b3 /ᶠ n3) /ᶠ fnine
    let W_macro := (w1 /ᶠ n1 +ᶠ w2 /ᶠ n2 +ᶠ w3 /ᶠ n3) /ᶠ fnine
    -- (1) Exact 1/9-weighted 3-Benchmark Macro-Average Two-Level Variance decomposition
    --     under arbitrary unequal prompt counts (N1, N2, N3)
    (macro3Var b1 w1 n1 b2 w2 n2 b3 w3 n3 K = B_macro +ᶠ W_macro /ᶠ K ∧
     macro3Var b1 w1 n1 b2 w2 n2 b3 w3 n3 K = pairedMeanVar B_macro W_macro O1 K) ∧
    -- (2) Uniform prompt-set expansion (N_j' = s_N * N_j) reduces directly to pairedMeanVar(B_macro, W_macro, s_N, K)
    (macro3Var b1 w1 (sN *ᶠ n1) b2 w2 (sN *ᶠ n2) b3 w3 (sN *ᶠ n3) K =
       pairedMeanVar B_macro W_macro sN K) := by
  intro B_macro W_macro
  have hn1_ne : n1 ≠ Z0 := (ne_of_lt hn1).symm
  have hn2_ne : n2 ≠ Z0 := (ne_of_lt hn2).symm
  have hn3_ne : n3 ≠ Z0 := (ne_of_lt hn3).symm
  have hsN_ne : sN ≠ Z0 := (ne_of_lt hsN).symm
  have hK_ne : K ≠ Z0 := (ne_of_lt hK).symm
  have h9_ne : (fnine : F) ≠ Z0 := (ne_of_lt fnine_pos).symm
  have hsplit1 : ∀ b w n : F, n ≠ Z0 →
      pairedMeanVar b w n K = b /ᶠ n +ᶠ (w /ᶠ n) /ᶠ K := by
    intro b w n hn_ne
    unfold pairedMeanVar
    rw [← div_add_div_same, div_div_eq_div_mul hK_ne hn_ne,
        div_div_eq_div_mul hn_ne hK_ne, OrderedField.mul_comm K n]
  have h1 : macro3Var b1 w1 n1 b2 w2 n2 b3 w3 n3 K = B_macro +ᶠ W_macro /ᶠ K := by
    unfold macro3Var
    rw [hsplit1 b1 w1 n1 hn1_ne, hsplit1 b2 w2 n2 hn2_ne, hsplit1 b3 w3 n3 hn3_ne]
    let A1 := b1 /ᶠ n1; let A2 := b2 /ᶠ n2; let A3 := b3 /ᶠ n3
    let C1 := w1 /ᶠ n1; let C2 := w2 /ᶠ n2; let C3 := w3 /ᶠ n3
    have hre : ((A1 +ᶠ C1 /ᶠ K) +ᶠ (A2 +ᶠ C2 /ᶠ K)) +ᶠ (A3 +ᶠ C3 /ᶠ K) =
        ((A1 +ᶠ A2) +ᶠ A3) +ᶠ ((C1 +ᶠ C2) +ᶠ C3) /ᶠ K := by
      have h12 : (A1 +ᶠ C1 /ᶠ K) +ᶠ (A2 +ᶠ C2 /ᶠ K) = (A1 +ᶠ A2) +ᶠ (C1 +ᶠ C2) /ᶠ K := by
        rw [OrderedField.add_assoc A1, add_left_comm (C1 /ᶠ K) A2 (C2 /ᶠ K),
            div_add_div_same, ← OrderedField.add_assoc A1 A2]
      rw [h12, OrderedField.add_assoc (A1 +ᶠ A2),
          add_left_comm ((C1 +ᶠ C2) /ᶠ K) A3 (C3 /ᶠ K),
          div_add_div_same, ← OrderedField.add_assoc (A1 +ᶠ A2) A3]
    rw [hre, ← div_add_div_same (((A1 +ᶠ A2) +ᶠ A3)) ((((C1 +ᶠ C2) +ᶠ C3) /ᶠ K)) fnine]
    congr 1
    rw [div_div_eq_div_mul hK_ne h9_ne, div_div_eq_div_mul h9_ne hK_ne,
        OrderedField.mul_comm K fnine]
  have h1_pmv : macro3Var b1 w1 n1 b2 w2 n2 b3 w3 n3 K = pairedMeanVar B_macro W_macro O1 K := by
    unfold pairedMeanVar; rw [div_one]; exact h1
  have hscale : macro3Var b1 w1 (sN *ᶠ n1) b2 w2 (sN *ᶠ n2) b3 w3 (sN *ᶠ n3) K =
      pairedMeanVar B_macro W_macro sN K := by
    have hpmv_s : ∀ b w n : F, n ≠ Z0 →
        pairedMeanVar b w (sN *ᶠ n) K = pairedMeanVar b w n K /ᶠ sN := by
      intro b w n hn_ne
      unfold pairedMeanVar
      rw [div_div_eq_div_mul hn_ne hsN_ne, OrderedField.mul_comm n sN]
    unfold macro3Var
    rw [hpmv_s b1 w1 n1 hn1_ne, hpmv_s b2 w2 n2 hn2_ne, hpmv_s b3 w3 n3 hn3_ne,
        div_add_div_same, div_add_div_same,
        div_div_eq_div_mul hsN_ne h9_ne, OrderedField.mul_comm sN fnine,
        ← div_div_eq_div_mul h9_ne hsN_ne]
    change macro3Var b1 w1 n1 b2 w2 n2 b3 w3 n3 K /ᶠ sN = pairedMeanVar B_macro W_macro sN K
    rw [h1]; rfl
  exact ⟨⟨h1, h1_pmv⟩, hscale⟩

end FieldBasics

-- =========================================================================
-- THEOREM 17f: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations for T17a–T17e
-- =========================================================================

structure QRaw where
  num : Int
  den : Int
  den_pos : 0 < den

def qEquiv (a b : QRaw) : Prop := a.num * b.den = b.num * a.den

private theorem qEquiv_refl (a : QRaw) : qEquiv a a := rfl
private theorem qEquiv_symm {a b : QRaw} (h : qEquiv a b) : qEquiv b a := h.symm
private theorem qEquiv_trans {a b c : QRaw} (h1 : qEquiv a b) (h2 : qEquiv b c) : qEquiv a c := by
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
  else if _hneg : a.num < 0 then ⟨-a.den, -a.num, by omega⟩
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
    have _hda := a.den_pos; have hdb := b.den_pos
    by_cases hap : 0 < a.num
    · have hbp : 0 < b.num := by
        by_cases hb : 0 < b.num
        · exact hb
        · exfalso
          have _hpos : 0 < a.num * b.den := Int.mul_pos hap hdb
          have _hnp : b.num * a.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
          omega
      simp only [hap, hbp, ↓reduceDIte]; grind
    · by_cases han : a.num < 0
      · have hbn : b.num < 0 := by
          by_cases hb : b.num < 0
          · exact hb
          · exfalso
            have _hpos : 0 < (-a.num) * b.den := Int.mul_pos (by omega) hdb
            have _hnn : 0 ≤ b.num * a.den := Int.mul_nonneg (by omega) (by omega)
            have _heq : (-a.num) * b.den = -(b.num * a.den) := by grind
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
    have _hda := a.den_pos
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
  le_refl := fun x => Quotient.inductionOn x (fun _ => Int.le_refl _)
  le_trans := fun x y z => Quotient.inductionOn₃ x y z (fun a b c hab hbc => by
    change a.num * b.den ≤ b.num * a.den at hab
    change b.num * c.den ≤ c.num * b.den at hbc
    change a.num * c.den ≤ c.num * a.den
    have hda := a.den_pos; have hdb := b.den_pos; have hdc := c.den_pos
    have _h1 := Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hdc)
    have _h2 := Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt hda)
    have ht : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
      have _ha1 : (a.num * c.den) * b.den = (a.num * b.den) * c.den := by grind
      have _ha2 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := by grind
      have _ha3 : (c.num * b.den) * a.den = (c.num * a.den) * b.den := by grind
      omega
    exact Int.le_of_mul_le_mul_right ht hdb)
  le_antisymm := fun x y => Quotient.inductionOn₂ x y (fun a b hab hba => by
    apply Quotient.sound
    change a.num * b.den ≤ b.num * a.den at hab
    change b.num * a.den ≤ a.num * b.den at hba
    change qEquiv a b; unfold qEquiv; omega)
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  le_total := fun x y => Quotient.inductionOn₂ x y (fun _ _ => Int.le_total _ _)
  add_le_add_left := fun x y z => Quotient.inductionOn₃ x y z (fun a b c hab => by
    change a.num * b.den ≤ b.num * a.den at hab
    change (c.num * a.den + a.num * c.den) * (c.den * b.den) ≤
           (c.num * b.den + b.num * c.den) * (c.den * a.den)
    have hcc : 0 < c.den * c.den := Int.mul_pos c.den_pos c.den_pos
    have _hmul := Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hcc)
    have _hL : (c.num * a.den + a.num * c.den) * (c.den * b.den) =
               c.num * c.den * a.den * b.den + (a.num * b.den) * (c.den * c.den) := by grind
    have _hR : (c.num * b.den + b.num * c.den) * (c.den * a.den) =
               c.num * c.den * a.den * b.den + (b.num * a.den) * (c.den * c.den) := by grind
    omega)
  mul_nonneg := fun x y => Quotient.inductionOn₂ x y (fun a b ha hb => by
    change 0 * a.den ≤ a.num * 1 at ha; change 0 * b.den ≤ b.num * 1 at hb
    change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1
    have h1 : 0 ≤ a.num := by omega
    have h2 : 0 ≤ b.num := by omega
    have _h3 : 0 ≤ a.num * b.num := Int.mul_nonneg h1 h2
    omega)
  mul_pos := fun x y => Quotient.inductionOn₂ x y (fun a b ha hb => by
    rcases ha with ⟨ha1, ha2⟩; rcases hb with ⟨hb1, hb2⟩
    change 0 * a.den ≤ a.num * 1 at ha1; change ¬ a.num * 1 ≤ 0 * a.den at ha2
    change 0 * b.den ≤ b.num * 1 at hb1; change ¬ b.num * 1 ≤ 0 * b.den at hb2
    have h1 : 0 < a.num := by omega
    have h2 : 0 < b.num := by omega
    have _h3 : 0 < a.num * b.num := Int.mul_pos h1 h2
    refine ⟨by change 0 * (a.den * b.den) ≤ (a.num * b.num) * 1; omega, ?_⟩
    change ¬ (a.num * b.num) * 1 ≤ 0 * (a.den * b.den); omega)

end QField

theorem theorem17f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, QField.instOrderedFieldQField, OrderedField.zero_ne_one⟩

-- Direct QField non-vacuity witnesses instantiating EVERY theorem T17a–T17e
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

private theorem q_ne {a b : QRaw} (h : a.num * b.den ≠ b.num * a.den) :
    (Quotient.mk qSetoid a : QField) ≠ (Quotient.mk qSetoid b : QField) :=
  fun heq => h (Quotient.exact heq)

private theorem q_fpos_sub {n1 n2 d : Int} (hd : 0 < d) (hle : n1 * d ≤ n2 * d) :
    fpos (qmk n2 d hd -ᶠ qmk n1 d hd) = qmk n2 d hd -ᶠ qmk n1 d hd :=
  fmax_eq_right (sub_nonneg_of_le (q_le (a := ⟨n1, d, hd⟩) (b := ⟨n2, d, hd⟩) hle))

theorem witness17a_swiglu_and_rope_gauge_qfield :
    -- Concrete SwiGLU outlier channel (alpha = 16, beta = 1 => m = 4, u_star = 4, s_star = 2,
    -- unbalanced E(1) = 17 -> optimal E(4) = 8, clipped [1/4, 3] gives E(3) = 25/3 < 17)
    -- plus Pythagorean 3-4-5 orthogonal 2D RoPE gauge (a = 3/5, b = 4/5; RoPE c = 5/13, d = 12/13)
    let alpha := qmk 16 1
    let beta := qmk 1 1
    let m := qmk 4 1
    let u_min := qmk 1 4
    let u_max := qmk 3 1
    let u_star := m /ᶠ beta
    let u_clip := fclip u_min u_max u_star
    let M := planarSim (qmk 3 5) (qmk 4 5)
    let M_refl : Mat2 QField := ⟨qmk 3 5, qmk 4 5, qmk 4 5, qmk (-3) 5⟩
    let R := planarSim (qmk 5 13) (qmk 12 13)
    let x : Vec2 QField := ⟨qmk 2 1, qmk (-1) 1⟩
    let y : Vec2 QField := ⟨qmk 3 1, qmk 5 1⟩
    swigluGaugedTerm (qmk 7 3) (qmk 5 2) (qmk 11 4) (qmk 2 1) =
      swigluTerm (qmk 7 3) (qmk 5 2) (qmk 11 4) ∧
    gaugeErrSq alpha beta u_star = qmk 8 1 ∧
    gaugeErrSq alpha beta (O1 : QField) = qmk 17 1 ∧
    gaugeErrSq alpha beta u_clip <ᶠ gaugeErrSq alpha beta (O1 : QField) ∧
    mat2Mul M R = mat2Mul R M ∧
    vec2Dot (mat2Vec (mat2Trans M) (mat2Vec R x)) (mat2Vec (mat2Inv M) (mat2Vec R y)) =
      vec2Dot x y ∧
    vec2Dot (mat2Vec M x) (mat2Vec M x) = vec2Dot x x ∧
    vec2Dot (mat2Vec M_refl x) (mat2Vec M_refl x) = vec2Dot x x := by
  intro alpha beta m u_min u_max u_star u_clip M M_refl R x y
  have h17a := theorem17a_swiglu_up_down_gauge_invariance_and_optimal_balance
    alpha beta m u_min u_max
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_eq (by decide))
    (q_lt (by decide)) (q_le (by decide)) (q_le (by decide))
  have hswiglu := h17a.1.1 (qmk 7 3) (qmk 5 2) (qmk 11 4) (qmk 2 1) (q_ne (by decide))
  have hopt8 : gaugeErrSq alpha beta u_star = qmk 8 1 := by
    rw [h17a.2.2.1.2.2.1]; exact q_eq (by decide)
  have he1_17 : gaugeErrSq alpha beta (O1 : QField) = qmk 17 1 := q_eq (by decide)
  have hclip_lt := h17a.2.2.2.2.2.2.2.2 (q_lt (by decide)) (q_lt (by decide)) (q_ne (by decide))
  have hrope_all := theorem17a_gqa_shared_bilinear_and_rope2x2_invariance (F := QField)
  have hab_ne : qmk 3 5 *ᶠ qmk 3 5 +ᶠ qmk 4 5 *ᶠ qmk 4 5 ≠ (Z0 : QField) := by
    have heq1 : qmk 3 5 *ᶠ qmk 3 5 +ᶠ qmk 4 5 *ᶠ qmk 4 5 = qmk 25 25 := q_eq (by decide)
    rw [heq1]; exact q_ne (by decide)
  have hr4 := hrope_all.2.2.2.1 (qmk 3 5) (qmk 4 5) (qmk 5 13) (qmk 12 13) hab_ne
  have hcd1 : qmk 5 13 *ᶠ qmk 5 13 +ᶠ qmk 12 13 *ᶠ qmk 12 13 = (O1 : QField) := q_eq (by decide)
  have hab1 : qmk 3 5 *ᶠ qmk 3 5 +ᶠ qmk 4 5 *ᶠ qmk 4 5 = (O1 : QField) := q_eq (by decide)
  have hrefl_det : mat2Det M_refl ≠ (Z0 : QField) := by
    have hd : mat2Det M_refl = qmk (-25) 25 := q_eq (by decide)
    rw [hd]; exact q_ne (by decide)
  have hrefl_orth : mat2Mul (mat2Trans M_refl) M_refl = (mat2Id (F := QField)) :=
    mat2_ext (q_eq (by decide)) (q_eq (by decide)) (q_eq (by decide)) (q_eq (by decide))
  have hrefl_norm := ((hrope_all.2.1 M_refl hrefl_det).2.2 hrefl_orth).2 x
  exact ⟨hswiglu, hopt8, he1_17, hclip_lt, hr4.1,
         (hr4.2.1 x y).2.2.2.2 hcd1, (hr4.2.2 hab1).2 x, hrefl_norm⟩

theorem witness17b_zero_donor_and_adjoint_qfield :
    -- Exact E21 S2-18SWA L0..3 VO-gauge MSE receipts (e21_s2_18swa_v1/e20_s2_summary.json):
    -- L0: 2549e-6 -> 2224e-6, L1: 6427e-6 -> 5344e-6, L2: 10294e-6 -> 8926e-6, L3: 4226e-6 -> 3336e-6
    -- Sum: 23496e-6 -> 19830e-6 (gain = 3666e-6 > 0);
    -- Plus 2-channel Adjoint (g1 = 10, g2 = 1) vs Myopic (G = I) ranking reversal witness!
    let blocks : List (QField × QField) :=
      [(qmk 2224 1000000, qmk 2549 1000000),
       (qmk 5344 1000000, qmk 6427 1000000),
       (qmk 8926 1000000, qmk 10294 1000000),
       (qmk 3336 1000000, qmk 4226 1000000)]
    let g1 := qmk 10 1
    let g2 := qmk 1 1
    let h1 := qmk 1 1
    let h2 := qmk 1 1
    let d1 := qmk 2 1
    let d2 := qmk 0 1
    let n1 := qmk 1 1
    let n2 := qmk 2 1
    -- D1 = 1*(4 - 1) = 3, D2 = 1*(4 - 0) = 4: myopic picks A (4 < 5), Adjoint picks B (14 < 40)!
    gatedBlockSum blocks <ᶠ baseBlockSum blocks ∧
    baseBlockSum blocks -ᶠ gatedBlockSum blocks = qmk 3666 1000000 ∧
    myopicLoss2 h1 h2 d1 d2 <ᶠ myopicLoss2 h1 h2 n1 n2 ∧
    adjointLoss2 g1 g2 h1 h2 n1 n2 <ᶠ adjointLoss2 g1 g2 h1 h2 d1 d2 ∧
    adjointLoss2 g1 g2 h1 h2 d1 d2 -ᶠ adjointLoss2 g1 g2 h1 h2 n1 n2 = qmk 26 1 := by
  intro blocks g1 g2 h1 h2 d1 d2 n1 n2
  have hdom := theorem17b_zero_donor_monotone_dominance (Z0 : QField) Z0 Z0 blocks
  have hany : anyStrictLt blocks := Or.inl (q_lt (by decide))
  have hstrict_blk : gatedBlockSum blocks <ᶠ baseBlockSum blocks := hdom.2.2.2.mpr hany
  have hgain_eq : baseBlockSum blocks -ᶠ gatedBlockSum blocks = qmk 3666 1000000 := by
    rw [hdom.2.1]
    dsimp only [blocks, blockGainSum]
    rw [q_fpos_sub (by decide) (by decide),
        q_fpos_sub (by decide) (by decide),
        q_fpos_sub (by decide) (by decide),
        q_fpos_sub (by decide) (by decide)]
    exact q_eq (by decide)
  have hadj := theorem17b_adjoint_vs_myopic_ranking_reversal g1 g2 h1 h2 d1 d2 n1 n2
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hrev := hadj.2.2.1.mpr ⟨q_lt (by decide), q_lt (by decide)⟩
  have hregret : adjointLoss2 g1 g2 h1 h2 d1 d2 -ᶠ adjointLoss2 g1 g2 h1 h2 n1 n2 = qmk 26 1 :=
    q_eq (by decide)
  exact ⟨hstrict_blk, hgain_eq, hrev.1, hrev.2, hregret⟩

theorem witness17c_stopping_hazard_lock_qfield :
    -- Exact MATH-500 [768, 1024) stopping-hazard receipts (01_forensics_report.md):
    -- Unsloth h* = 78/202 (0.3861) vs E20 inflated h_infl = 78/157 (0.4968, +28.67% spike),
    -- hazard-locked h_lock = 78/202, K = 3 self-verification checks
    let h_star := qmk 78 202
    let h_infl := qmk 78 157
    let h_lock := qmk 78 202
    let pls : List (QField × QField) := [(qmk 3 5, qmk 1 4), (qmk 2 5, qmk 1 2)]
    let pqs : List (QField × QField) := [(qmk 3 5, qmk 1 2), (qmk 2 5, qmk 1 2)]
    let a_s := qmk 80 100
    let a_s' := qmk 81 100
    let dv := qmk 10 100
    let dv' := qmk 12 100
    h_star *ᶠ qmk 1 5 +ᶠ
      linDivSum (pls.map (fun pl => (((O1 : QField) -ᶠ h_star) *ᶠ pl.1, qmk 1 10 +ᶠ pl.2))) =
      (h_star *ᶠ qmk 1 5 +ᶠ ((O1 : QField) -ᶠ h_star) *ᶠ qmk 1 10) +ᶠ
      ((O1 : QField) -ᶠ h_star) *ᶠ linDivSum pls ∧
    chi2FullJoint h_star h_infl pqs =
      chi2Bern h_star h_infl +ᶠ
        (((O1 -ᶠ h_star) *ᶠ (O1 -ᶠ h_star)) /ᶠ (O1 -ᶠ h_infl)) *ᶠ chi2ContSum pqs ∧
    (Z0 : QField) <ᶠ chi2Bern h_star h_infl ∧
    (O1 : QField) /ᶠ h_infl <ᶠ (O1 : QField) /ᶠ h_star ∧
    fpow ((O1 : QField) -ᶠ h_infl) 3 <ᶠ fpow ((O1 : QField) -ᶠ h_star) 3 ∧
    horizonAcc a_s h_infl 3 dv <ᶠ horizonAcc a_s h_star 3 dv ∧
    horizonAcc a_s h_star 3 dv <ᶠ horizonAcc a_s' h_lock 3 dv' := by
  intro h_star h_infl h_lock pls pqs a_s a_s' dv dv'
  have h := theorem17c_stopping_hazard_chain_rule_and_horizon_lock
    h_star h_infl h_lock (qmk 1 5) (qmk 1 10) pls pqs 3 a_s a_s' dv dv'
    (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_eq (by decide))
    ⟨q_lt (by decide), q_lt (by decide), trivial⟩
    (q_eq (by decide)) (q_eq (by decide))
    (by decide)
    (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide))
  exact ⟨h.2.1, h.2.2.1.1, h.2.2.1.2.1, h.2.2.2.1.1, h.2.2.2.1.2.2.1,
         h.2.2.2.1.2.2.2, h.2.2.2.2.2.2.2⟩

theorem witness17d_scale_rlvr_ceiling_break_qfield :
    -- Binary verifiable reward rollout group on Engineering/Math long CoT:
    -- base pass rate p_pass = 4/5 (80.0%, Unsloth MMLU Eng), step size eta = 1/2 <= 5/4:
    -- 1 + eta*(0 - 4/5) = 3/5 >= 0, 1 + eta*(1 - 4/5) = 11/10 >= 0,
    -- Var_p(R) = 4/25, E_pi[R] = 4/5 + (1/2)*(4/25) = 22/25 = 88.0% > 80.0%!
    let p_pass := qmk 4 5
    let eta := qmk 1 2
    let trajs : List (QField × QField) := [((O1 : QField) -ᶠ p_pass, Z0), (p_pass, O1)]
    let r_bar := expReward trajs
    let pi_trajs := grpoTiltList eta r_bar trajs
    r_bar = p_pass ∧
    allTiltNonneg eta r_bar trajs ∧
    allProbNonneg pi_trajs ∧
    probSum pi_trajs = (O1 : QField) ∧
    expReward pi_trajs = qmk 22 25 ∧
    r_bar <ᶠ expReward pi_trajs := by
  intro p_pass eta trajs r_bar pi_trajs
  have hp_nn : allProbNonneg trajs := ⟨q_le (by decide), q_le (by decide), trivial⟩
  have hp_sum : probSum trajs = (O1 : QField) := q_eq (by decide)
  have htilt : allTiltNonneg eta r_bar trajs := ⟨q_le (by decide), q_le (by decide), trivial⟩
  have h := theorem17d_scale_rlvr_breaks_teacher_ceiling eta trajs
    (q_lt (by decide)) hp_nn hp_sum htilt
  have hbin := h.2.2.2.2 p_pass eta
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_le (by decide))
  have hexp : expReward pi_trajs = qmk 22 25 := q_eq (by decide)
  have hrbar : r_bar = p_pass := q_eq (by decide)
  have hstrict : r_bar <ᶠ expReward pi_trajs :=
    h.2.2.2.1.mpr (Or.inl ⟨q_lt (by decide), q_ne (by decide)⟩)
  exact ⟨hrbar, htilt, h.2.1.1, h.2.1.2, hexp, hstrict⟩

theorem witness17e_two_level_power99_qfield :
    -- (A) Conservative Multi-Run Structural Envelope (`Profile B`, 01_forensics_report.md, pp^2 units):
    --     combines E18c vs U structural between-prompt floors on MATH (b1 = 147020/4491; E18c's own
    --     paired w1 = 940/3) and independent-draw MMLU (b2 = 50750/1791) with E20 vs U HE (b3 = 5000/60147)
    --     and E20 vs U paired within-prompt variances (w1 = 1060/3, w2 = 2000/3, w3 = 5000/41):
    --     => B_macro = 5085172919563 / 220391052414300 (~0.023073 pp^2),
    --        W_macro = 201031 / 378225 (~0.531512 pp^2).
    -- (B) Stratified Heteroscedastic Frontier Variance (`Regime IV-H1`, 04_redteam_audit.md, pp^2 units):
    --     accounts for ~88%-frontier Bernoulli expansion on 378 MBPP+ and 500 Hard Competition MATH:
    --     MATH-1000: (147020/4491, 510), MMLU-1000: (50750/1791, 2000/3),
    --     Code-542 (164 HE + 378 MBPP+): (1131022/53929, 136000/271),
    --     Balanced Code-1000 (164 HE + 836 MBPP+/LCB): (5450237/223875, 1732/3).
    -- z_{0.99,guard} = 233/100 (z^2 = 54289/10000 > 2.326348^2) vs Cantelli eps_fail = 1/100 (mult = 99)
    let b1 := qmk 147020 4491
    let w1 := qmk 1060 3
    let b2 := qmk 50750 1791
    let w2 := qmk 2000 3
    let b3 := qmk 5000 60147
    let w3 := qmk 5000 41
    let B_mac := qmk 5085172919563 220391052414300
    let W_mac := qmk 201031 378225
    let w1_H1 := qmk 510 1
    let b3_H1 := qmk 1131022 53929
    let w3_H1 := qmk 136000 271
    let b3_bal := qmk 5450237 223875
    let w3_bal := qmk 1732 3
    let z99 := qmk 233 100
    let eps_fail := qmk 1 100
    -- (1) Exact 1/9-weighted 3-Benchmark Macro decomposition matches B_mac and W_mac
    macro3Var b1 w1 (qmk 500 1) b2 w2 (qmk 200 1) b3 w3 (qmk 164 1) (qmk 3 1) =
      pairedMeanVar B_mac W_mac (O1 : QField) (qmk 3 1) ∧
    -- (2) Strict K-reduction on 1x (864 prompts) from K=3 to K=7
    pairedMeanVar B_mac W_mac (O1 : QField) (qmk 7 1) <ᶠ
      pairedMeanVar B_mac W_mac (O1 : QField) (qmk 3 1) ∧
    -- (3) Fixed-N (1x = 864 prompts) Irreducible Floor: for Delta = 35/100 pp (< 0.3539 pp),
    --     NO finite draw count K' > 0 can reach Gaussian 99% SNR z99^2!
    (∀ K' : QField, Z0 <ᶠ K' →
      snrSq (pairedMeanVar B_mac W_mac (O1 : QField) K') (qmk 35 100) <ᶠ z99 *ᶠ z99) ∧
    -- (4) Legacy 1x (864 prompts) at K=7 with Delta = 75/100 pp (> 0.7331 pp) CERTIFIES Gaussian 99%!
    z99 *ᶠ z99 ≤ᶠ snrSq (pairedMeanVar B_mac W_mac (O1 : QField) (qmk 7 1)) (qmk 75 100) ∧
    -- (5) Homogeneous Profile B Real-Expanded-A (500, 1000, 542) at K=5 certifies Delta = 50/100 pp
    z99 *ᶠ z99 ≤ᶠ
      snrSq (macro3Var b1 w1 (qmk 500 1) b2 w2 (qmk 1000 1) b3 w3 (qmk 542 1) (qmk 5 1))
            (qmk 50 100) ∧
    -- (6) Stratified Heteroscedastic Frontier Variance (`Regime IV-H1`):
    --     Gold-v2 (1000, 1000, 542) at K=5 falls below z99^2 at Delta = 55/100 pp (V = 0.057809 pp^2),
    --     whereas Gold-v2 (1000, 1000, 542) at K=7 (V = 919200303506 / 20674988040735 = 0.044460 pp^2)
    --     AND Balanced Gold-v2 (1000, 1000, 1000) at K=6 (V = 10549984597 / 251355656250 = 0.041972 pp^2)
    --     BOTH strictly certify Gaussian 99% (snrSq >= (233/100)^2) at Delta = 55/100 pp!
    snrSq (macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_H1 w3_H1 (qmk 542 1) (qmk 5 1))
          (qmk 55 100) <ᶠ z99 *ᶠ z99 ∧
    z99 *ᶠ z99 ≤ᶠ
      snrSq (macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_H1 w3_H1 (qmk 542 1) (qmk 7 1))
            (qmk 55 100) ∧
    z99 *ᶠ z99 ≤ᶠ
      snrSq (macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_bal w3_bal (qmk 1000 1) (qmk 6 1))
            (qmk 55 100) ∧
    -- (7) Distribution-Free 2-Point Minimax Cantelli 99% (eps_fail = 1/100, 99 * V <= Delta^2)
    --     certified at s_N = 10, K = 5, Delta = 115/100 pp
    cantelliWorstCaseFailBound (pairedMeanVar B_mac W_mac (qmk 10 1) (qmk 5 1)) (qmk 115 100) ≤ᶠ
      eps_fail ∧
    qmk 99 100 ≤ᶠ
      cantelliMaxCertifiableWinProb (pairedMeanVar B_mac W_mac (qmk 10 1) (qmk 5 1)) (qmk 115 100) := by
  intro b1 w1 b2 w2 b3 w3 B_mac W_mac w1_H1 b3_H1 w3_H1 b3_bal w3_bal z99 eps_fail
  have hmac := theorem17e_macro3_two_level_variance
    b1 w1 (qmk 500 1) b2 w2 (qmk 200 1) b3 w3 (qmk 164 1) (O1 : QField) (qmk 3 1)
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
    zero_lt_one (q_lt (by decide))
  have hB_eq : (b1 /ᶠ qmk 500 1 +ᶠ b2 /ᶠ qmk 200 1 +ᶠ b3 /ᶠ qmk 164 1) /ᶠ (fnine : QField) = B_mac :=
    q_eq (by decide)
  have hW_eq : (w1 /ᶠ qmk 500 1 +ᶠ w2 /ᶠ qmk 200 1 +ᶠ w3 /ᶠ qmk 164 1) /ᶠ (fnine : QField) = W_mac :=
    q_eq (by decide)
  have hmac_eq : macro3Var b1 w1 (qmk 500 1) b2 w2 (qmk 200 1) b3 w3 (qmk 164 1) (qmk 3 1) =
      pairedMeanVar B_mac W_mac (O1 : QField) (qmk 3 1) := by
    rw [hmac.1.2, hB_eq, hW_eq]
  have hbase := theorem17e_two_level_paired_variance_and_99pct_power
    B_mac W_mac (O1 : QField) (qmk 3 1) z99 (qmk 35 100) eps_fail
    (q_lt (by decide)) (q_le (by decide)) zero_lt_one (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hk_drop : pairedMeanVar B_mac W_mac (O1 : QField) (qmk 7 1) <ᶠ
      pairedMeanVar B_mac W_mac (O1 : QField) (qmk 3 1) :=
    (hbase.1.2.2 (qmk 3 1) (qmk 7 1) (q_lt (by decide)) (q_lt (by decide))).2.2.mpr (q_lt (by decide))
  have himp := hbase.2.1.2.2.2 (q_lt (by decide))
  have h1x7 := theorem17e_two_level_paired_variance_and_99pct_power
    B_mac W_mac (O1 : QField) (qmk 7 1) z99 (qmk 75 100) eps_fail
    (q_lt (by decide)) (q_le (by decide)) zero_lt_one (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have h1x7_ok : z99 *ᶠ z99 ≤ᶠ snrSq (pairedMeanVar B_mac W_mac (O1 : QField) (qmk 7 1)) (qmk 75 100) :=
    h1x7.2.2.1.1.mpr (q_le (by decide))
  have hexpA_eq : macro3Var b1 w1 (qmk 500 1) b2 w2 (qmk 1000 1) b3 w3 (qmk 542 1) (qmk 5 1) =
      qmk 334748541279113 7283655512716500 := q_eq (by decide)
  have hexpA_ok : z99 *ᶠ z99 ≤ᶠ
      snrSq (macro3Var b1 w1 (qmk 500 1) b2 w2 (qmk 1000 1) b3 w3 (qmk 542 1) (qmk 5 1))
            (qmk 50 100) := by
    rw [hexpA_eq]; exact q_le (by decide)
  have hH1_K5_eq :
      macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_H1 w3_H1 (qmk 542 1) (qmk 5 1) =
        qmk 8537182033717 147678486005250 := q_eq (by decide)
  have hH1_K5_short :
      snrSq (macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_H1 w3_H1 (qmk 542 1) (qmk 5 1))
            (qmk 55 100) <ᶠ z99 *ᶠ z99 := by
    rw [hH1_K5_eq]; exact q_lt (by decide)
  have hH1_K7_eq :
      macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_H1 w3_H1 (qmk 542 1) (qmk 7 1) =
        qmk 919200303506 20674988040735 := q_eq (by decide)
  have hH1_K7_ok :
      z99 *ᶠ z99 ≤ᶠ
        snrSq (macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_H1 w3_H1 (qmk 542 1) (qmk 7 1))
              (qmk 55 100) := by
    rw [hH1_K7_eq]; exact q_le (by decide)
  have hbal_K6_eq :
      macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_bal w3_bal (qmk 1000 1) (qmk 6 1) =
        qmk 10549984597 251355656250 := q_eq (by decide)
  have hbal_K6_ok :
      z99 *ᶠ z99 ≤ᶠ
        snrSq (macro3Var b1 w1_H1 (qmk 1000 1) b2 w2 (qmk 1000 1) b3_bal w3_bal (qmk 1000 1) (qmk 6 1))
              (qmk 55 100) := by
    rw [hbal_K6_eq]; exact q_le (by decide)
  have hcant := theorem17e_two_level_paired_variance_and_99pct_power
    B_mac W_mac (qmk 10 1) (qmk 5 1) z99 (qmk 115 100) eps_fail
    (q_lt (by decide)) (q_le (by decide)) (q_lt (by decide)) (q_lt (by decide))
    (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide)) (q_lt (by decide))
  have hcant_fail :
      cantelliWorstCaseFailBound (pairedMeanVar B_mac W_mac (qmk 10 1) (qmk 5 1)) (qmk 115 100) ≤ᶠ
        eps_fail :=
    hcant.2.2.2.2.2.1.mpr (q_le (by decide))
  have hcant_win : qmk 99 100 ≤ᶠ
      cantelliMaxCertifiableWinProb (pairedMeanVar B_mac W_mac (qmk 10 1) (qmk 5 1)) (qmk 115 100) := by
    have h1 := hcant.2.2.2.2.1.mp hcant_fail
    have heq99 : (O1 : QField) -ᶠ eps_fail = qmk 99 100 := q_eq (by decide)
    rwa [← heq99]
  exact ⟨hmac_eq, hk_drop, himp, h1x7_ok, hexpA_ok,
         hH1_K5_short, hH1_K7_ok, hbal_K6_ok, hcant_fail, hcant_win⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 17g: Concrete Empirical & Rational Witnesses (0 Axioms via decide)
-- =========================================================================

theorem theorem17g_concrete_empirical_witnesses :
    -- (1) Exact 731-Tensor Muse-Glimmer-1.5-30B Anatomy & Stage-2 Zero-Donor Byte Receipts
    --     (01_forensics_report.md & e21_s2_18swa_v1/e20_s2_summary.json):
    --     d_ff = 19,968 = 3 * 6,656 = 78 * 256 (SwiGLU Up<->Down DOFs: 52 * 19,968 = 1,038,336);
    --     Unsloth UD-IQ2_XXS = 10,740,580,128 B;
    --     30 KV + L3 Q8_0 Zero-Donor upgrade = +11,741,184 B = 5733/512 MiB (+11.197 MiB, ~+11.20 MiB);
    --     All 56 crushed KV -> Q4_K + L3 Q8_0 Zero-Donor = +19,701,760 B = 9620/512 MiB (+18.789 MiB);
    --     18 SWA attn_q Q4_K -> IQ4_XS donor raid = -15,335,424 B = -117/8 MiB (-14.625 MiB, ~-14.62 MiB);
    --     S2-18SWA net = 10,740,580,128 + 11,741,184 - 15,335,424 = 10,736,985,888 B
    ((3 : Int) * 6656 = 19968 ∧ (78 : Int) * 256 = 19968 ∧ (52 : Int) * 19968 = 1038336 ∧
     (11741184 : Int) * 512 = 5733 * 1048576 ∧
     (19701760 : Int) * 512 = 9620 * 1048576 ∧
     (15335424 : Int) * 8 = 117 * 1048576 ∧
     (10740580128 : Int) + 11741184 - 15335424 = 10736985888) ∧
    -- (2) Exact E21 S2-18SWA L0..3 VO-Gauge 4/4 MSE Reduction Receipts (e20_s2_summary.json):
    --     L0: 2224 < 2549 (-12.75%), L1: 5344 < 6427 (-16.85%),
    --     L2: 8926 < 10294 (-13.29%), L3: 3336 < 4226 (-21.06%);
    --     Total L0..3 MSE: 19830 < 23496 (-3666 / 23496 = -15.60% > 15% reduction!)
    ((2224 : Int) < 2549 ∧ (5344 : Int) < 6427 ∧ (8926 : Int) < 10294 ∧ (3336 : Int) < 4226 ∧
     (2224 : Int) + 5344 + 8926 + 3336 = 19830 ∧
     (2549 : Int) + 6427 + 10294 + 4226 = 23496 ∧
     (15 : Int) * 23496 < (23496 - 19830) * 100) ∧
    -- (3) Exact E20 Stopping-Hazard, Self-Verification Marker & Two-Layer Law #18 Censorship Receipts
    --     (01_forensics_report.md):
    --     MATH [768, 1024) hazard spike: 78/202 (0.3861) < 78/157 (0.4968), survivors 79 < 124;
    --     Reasoning chars: E20 971,932 < Unsloth 1,147,331 (-15.288% > 15.2% drop);
    --     Self-check markers (wait/check/verify/actually): 1,261 < 1,723 (-462/1,723 = -26.814% > 26.8% drop;
    --     regex 1,258 < 1,717 = -26.733%), and on 29 U > E20 losses: 66 < 117 (-51/117 = -43.59% > 33.1% drop!);
    --     Two-Layer Law #18 Uncensored Split:
    --       (a) Genuine 3/3-uncensored E19 wins: MATH [1024, 2048) 77/97 (E20) < 84/97 (U) < 87/97 (E19),
    --           and all-STEM 3/3-uncensored (187 prompts = 561 draws) 502/561 (U) < 508/561 (E19);
    --       (b) MMLU Eng two-layer survivorship inflation: full-suite fail-closed 72/90 (80.00%, U)
    --           < strictly 3/3-uncensored 4-way tie 54/63 (85.71%, U = E19 = E20 = E21-C2)
    --           < E19 common completed draws 63/72 (87.50%, fast-draw survivorship inflation!);
    --     Pointwise Draw-Level Nagi Oracle: (1486/1500 + 562/600 + 492/492)/3 = 4391/4500 = 97.5778%
    ((78 : Int) * 157 < 78 * 202 ∧ (79 : Int) < 124 ∧
     (152 : Int) * 1147331 < (1147331 - 971932) * 1000 ∧
     (268 : Int) * 1723 < (1723 - 1261) * 1000 ∧
     (267 : Int) * 1717 < (1717 - 1258) * 1000 ∧
     (331 : Int) * 117 < (117 - 66) * 1000 ∧
     (77 : Int) < 84 ∧ (84 : Int) < 87 ∧
     (502 : Int) < 508 ∧
     (72 : Int) * 63 < 54 * 90 ∧ (54 : Int) * 72 < 63 * 63 ∧
     (1486 : Int) * 2 + 562 * 5 + 3000 = 8782 ∧
     (8782 : Int) * 4500 = 4391 * 9000 ∧
     (9757 : Int) * 4500 < 4391 * 10000) ∧
    -- (4) Exact Single-Run & Multi-Run Paired Two-Level ANOVA Identities & Heteroscedastic 99.0% Power
    --     (01_forensics_report.md & 04_redteam_audit.md):
    --     E20 vs U single-run K=3 ANOVA identities:
    --       MATH: -181360/4491 + (1060/3)/3 = 38620/499,
    --       MMLU: -16450/199 + (2000/3)/3 = 249950/1791,
    --       HE:   5000/60147 + (5000/41)/3 = 2450000/60147;
    --     E18c vs U single-run K=3 MATH ANOVA identity:
    --       147020/4491 + (940/3)/3 = 205360/1497 (147020 + 940 * 499 = 205360 * 3);
    --     Multi-run structural envelope Profile B (B_macro = 5085172919563 / 220391052414300):
    --       Fixed-N=864 Cantelli 99% floor 99 * B_macro > (99/100)^2 (exceeds +0.99 pp BF16 ceiling!),
    --       Homogeneous Real-Expanded-A (500, 1000, 542) K=5: (233/100)^2 * V < (50/100)^2;
    --     Stratified Heteroscedastic Frontier Variance (`Regime IV-H1`) Gold-v2 (1000, 1000, 542):
    --       at K=5 (V = 8537182033717 / 147678486005250), (55/100)^2 < (233/100)^2 * V,
    --       whereas at K=7 (V = 919200303506 / 20674988040735) AND Balanced (1000,1000,1000) at K=6
    --       (V = 10549984597 / 251355656250), (233/100)^2 * V < (55/100)^2 (+0.55 pp CERTIFIED >= 99.0%!)
    ((-181360 : Int) + 1060 * 499 = 38620 * 9 ∧
     (-16450 : Int) * 9 + 2000 * 199 = 249950 ∧
     (5000 : Int) + 5000 * 489 = 2450000 ∧ (41 : Int) * 3 * 489 = 60147 ∧
     (147020 : Int) + 940 * 499 = 205360 * 3 ∧
     (99 : Int) * 99 * 220391052414300 < 99 * 10000 * 5085172919563 ∧
     (54289 : Int) * 334748541279113 < 2500 * 7283655512716500 ∧
     (3025 : Int) * 147678486005250 < 54289 * 8537182033717 ∧
     (54289 : Int) * 919200303506 < 3025 * 20674988040735 ∧
     (54289 : Int) * 10549984597 < 3025 * 251355656250) := by
  decide

#print axioms theorem17a_swiglu_up_down_gauge_invariance_and_optimal_balance
#print axioms theorem17a_gqa_shared_bilinear_and_rope2x2_invariance
#print axioms theorem17b_zero_donor_monotone_dominance
#print axioms theorem17b_adjoint_vs_myopic_ranking_reversal
#print axioms theorem17c_stopping_hazard_chain_rule_and_horizon_lock
#print axioms theorem17d_scale_rlvr_breaks_teacher_ceiling
#print axioms theorem17e_two_level_paired_variance_and_99pct_power
#print axioms theorem17e_macro3_two_level_variance
#print axioms theorem17f_qfield_nonvacuity
#print axioms witness17a_swiglu_and_rope_gauge_qfield
#print axioms witness17b_zero_donor_and_adjoint_qfield
#print axioms witness17c_stopping_hazard_lock_qfield
#print axioms witness17d_scale_rlvr_ceiling_break_qfield
#print axioms witness17e_two_level_power99_qfield
#print axioms theorem17g_concrete_empirical_witnesses

end Pillar17
