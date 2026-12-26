/-
  Pillar15_ScaleBypass_ExposureBifurcation_Censoring.lean
  Formal Verification of RMSNorm Directional-Contraction Bypass, Dual Mechanism of
  Domain-Selective Shrinkage & Scale-Invariant Cure, Sub-Block DC-Bias Pythagoras &
  sqrt-Free NoPE Repeated-Key Amplification, K-Step Autoregressive Attractor Trap
  Amplification, and Censored Straggler Survivorship Bias:

    T15a. RMSNorm Directional-Contraction Bypass (Law #15 Part I):
          Euclidean norm orthogonality + nullspace projection (sqrt-free via beta_eff^2 = a/(a+b)),
          bounds 0 < a/(a+b) <= 1, strict contraction iff b > 0, strict monotonicity in b,
          and isotropic scalar-rescaling invariance.
    T15b. Dual Mechanism of Domain-Selective Shrinkage & Scale-Invariant Cure (Law #15 Part II):
          (i) Asymmetric Pure-FKL Huber-Tail Shrinkage exact closed-form shift (< 0) vs.
              Symmetric Dual-Huber Invariance (beta_sym* = 1 identically);
          (ii) Flipped-Token Quadratic Margin Collapse (strictly increasing in beta, driving
              beta -> 0) vs. Exact Scale-Invariant Normalization (independent of beta).
    T15c. Sub-Block DC-Bias Pythagoras & sqrt-Free NoPE Repeated-Key Amplification (Law #17):
          (i) Finite-list Orthogonal Mean-Fluctuation Pythagoras identity & DC-bias lower bound
              (plus empirical-mean automatic zero-deviation corollary);
          (ii) Exact sqrt-free polynomial NoPE repeated-key excess mass identity, unconditional
              monotonicity of absolute mass A(m, r, Z), and exact threshold iff r * m1 * m2 < Z^2.
    T15d. K-Step Autoregressive Attractor Trap Amplification (Law #16):
          Inductive superlinear growth (p + delta)^K - p^K > K * p^(K-1) * delta for all K >= 2,
          with probability-semantics corollary for p + delta <= 1.
    T15e. Censored Straggler Survivorship Bias Identity (Law #18):
          Exact dual bias identities y_obs - y_all = (n_miss / (n_obs + n_miss)) * (y_obs - y_miss)
          = (n_miss / n_obs) * (y_all - y_miss) and strict inflation iff y_miss < y_obs.
    T15f. Non-Vacuity Certification on Exact Rationals (QField) + Direct QField Instantiations
          for all 5 Theorems (T15a–T15e).
    T15g. Concrete Empirical & Rational Witnesses (E19 Harmony Code, Huber/Margin Cure,
          DC-Bias Pythagoras, NoPE Regime Split, K=20 Attractor Trap, Unsloth MMLU Censoring;
          0 Axioms via `decide`).

  Zero external dependencies (pure Lean 4.37.1 core), zero unproved placeholders,
  zero custom axioms.
-/

namespace Pillar15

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

theorem sub_ne_zero_of_ne {a b : F} (h : a ≠ b) : a -ᶠ b ≠ Z0 :=
  fun h0 => h (sub_eq_zero_iff.mp h0)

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

theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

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

theorem add_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := add_lt_add_left hb a
  rw [add_zero] at h
  exact lt_trans ha h

theorem add_pos_of_pos_of_nonneg {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 ≤ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  have h := OrderedField.add_le_add_left Z0 b a hb
  rw [add_zero] at h
  exact lt_of_lt_of_le ha h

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

theorem fnat_pos_of_pos : ∀ {n : Nat}, 0 < n → (Z0 : F) <ᶠ fnat n
  | 0, h => False.elim (Nat.lt_irrefl 0 h)
  | 1, _ => by dsimp [fnat]; rw [OrderedField.zero_add]; exact zero_lt_one
  | k + 2, _ => by
    dsimp [fnat]
    exact add_pos (fnat_pos_of_pos (Nat.zero_lt_succ k)) zero_lt_one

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

theorem div_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a /ᶠ b :=
  OrderedField.mul_pos a (OrderedField.inv b) ha (inv_pos hb)

theorem div_neg_of_neg_of_pos {a b : F} (ha : a <ᶠ Z0) (hb : Z0 <ᶠ b) : a /ᶠ b <ᶠ Z0 := by
  apply lt_of_sub_pos
  have hpos : Z0 <ᶠ (⁻ᶠ a) /ᶠ b := div_pos (neg_pos_of_neg ha) hb
  have heq : Z0 -ᶠ a /ᶠ b = (⁻ᶠ a) /ᶠ b := by
    rw [zero_sub]; unfold fdiv; rw [neg_mul]
  rwa [heq]

theorem div_mul_cancel {a b : F} (hb : b ≠ Z0) : (a /ᶠ b) *ᶠ b = a := by
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) b,
      OrderedField.mul_inv_cancel b hb, mul_one]

theorem mul_div_cancel {a b : F} (hb : b ≠ Z0) : b *ᶠ (a /ᶠ b) = a := by
  rw [OrderedField.mul_comm, div_mul_cancel hb]

theorem div_mul_eq_mul_div (a b c : F) : (a /ᶠ b) *ᶠ c = (a *ᶠ c) /ᶠ b := by
  unfold fdiv; exact mul_right_comm a (OrderedField.inv b) c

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

theorem div_mul_div {a b c d : F} (hb : b ≠ Z0) (hd : d ≠ Z0) :
    (a /ᶠ b) *ᶠ (c /ᶠ d) = (a *ᶠ c) /ᶠ (b *ᶠ d) := by
  apply mul_right_cancel (mul_ne_zero hb hd)
  rw [div_mul_cancel (mul_ne_zero hb hd)]
  calc ((a /ᶠ b) *ᶠ (c /ᶠ d)) *ᶠ (b *ᶠ d)
      = ((a /ᶠ b) *ᶠ b) *ᶠ ((c /ᶠ d) *ᶠ d) := by
        rw [OrderedField.mul_assoc (a /ᶠ b) (c /ᶠ d),
            mul_left_comm (c /ᶠ d) b d,
            ← OrderedField.mul_assoc (a /ᶠ b) b]
    _ = a *ᶠ c := by rw [div_mul_cancel hb, div_mul_cancel hd]

theorem div_le_one_of_le {a b : F} (hb : Z0 <ᶠ b) (hab : a ≤ᶠ b) : a /ᶠ b ≤ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_le_mul_of_nonneg_right hab (le_of_lt (inv_pos hb))
  rwa [OrderedField.mul_inv_cancel b hbn] at h

theorem div_lt_one_of_lt {a b : F} (hb : Z0 <ᶠ b) (hab : a <ᶠ b) : a /ᶠ b <ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_lt_mul_of_pos_right hab (inv_pos hb)
  rwa [OrderedField.mul_inv_cancel b hbn] at h

theorem fpow_nonneg {x : F} (hx : Z0 ≤ᶠ x) : ∀ n : Nat, Z0 ≤ᶠ fpow x n
  | 0 => le_of_lt zero_lt_one
  | k + 1 => OrderedField.mul_nonneg _ _ (fpow_nonneg hx k) hx

theorem fpow_pos {x : F} (hx : Z0 <ᶠ x) : ∀ n : Nat, Z0 <ᶠ fpow x n
  | 0 => zero_lt_one
  | k + 1 => OrderedField.mul_pos _ _ (fpow_pos hx k) hx

theorem fpow_le_one {x : F} (hx0 : Z0 ≤ᶠ x) (hx1 : x ≤ᶠ O1) : ∀ n : Nat, fpow x n ≤ᶠ O1
  | 0 => OrderedField.le_refl O1
  | k + 1 => by
    dsimp [fpow]
    have h1 := mul_le_mul_of_nonneg_left hx1 (fpow_nonneg hx0 k)
    rw [mul_one] at h1
    exact OrderedField.le_trans _ _ _ h1 (fpow_le_one hx0 hx1 k)

-- =========================================================================
-- THEOREM 15a: RMSNorm Directional-Contraction Bypass (Law #15 Part I)
-- =========================================================================

def rmsNormEffSq (a b : F) : F := a /ᶠ (a +ᶠ b)

theorem theorem15a_rmsnorm_directional_contraction_bypass
    (a b norm_s_sq z_t z_s beta_eff : F)
    (ha : Z0 <ᶠ a) (hb : Z0 ≤ᶠ b)
    (h_orth : norm_s_sq = a +ᶠ b)
    (h_norm_scale : (beta_eff *ᶠ beta_eff) *ᶠ norm_s_sq = a)
    (h_null_proj : z_s = beta_eff *ᶠ z_t) :
    -- (0) Exact sqrt-free squared contraction ratio & logit variance contraction
    (beta_eff *ᶠ beta_eff = rmsNormEffSq a b ∧
     z_s *ᶠ z_s = rmsNormEffSq a b *ᶠ (z_t *ᶠ z_t)) ∧
    -- (1) Bounds: 0 < a / (a + b) <= 1
    (Z0 <ᶠ rmsNormEffSq a b ∧ rmsNormEffSq a b ≤ᶠ O1) ∧
    -- (2) Strict contraction iff orthogonal nullspace energy b > 0
    (rmsNormEffSq a b <ᶠ O1 ↔ Z0 <ᶠ b) ∧
    (z_t ≠ Z0 → (z_s *ᶠ z_s <ᶠ z_t *ᶠ z_t ↔ Z0 <ᶠ b)) ∧
    -- (3) Strictly decreasing in orthogonal nullspace energy b
    (∀ b1 b2 : F, Z0 ≤ᶠ b1 → b1 <ᶠ b2 → rmsNormEffSq a b2 <ᶠ rmsNormEffSq a b1) ∧
    -- (4) Exact isotropic scale invariance of RMSNorm (pure scalar rescaling cancels)
    (∀ s : F, s ≠ Z0 → rmsNormEffSq ((s *ᶠ s) *ᶠ a) ((s *ᶠ s) *ᶠ b) = rmsNormEffSq a b) := by
  have hab_pos : Z0 <ᶠ a +ᶠ b := add_pos_of_pos_of_nonneg ha hb
  have hab_ne : a +ᶠ b ≠ Z0 := (ne_of_lt hab_pos).symm
  have hbeta_sq : beta_eff *ᶠ beta_eff = rmsNormEffSq a b := by
    apply mul_right_cancel hab_ne
    unfold rmsNormEffSq
    rw [div_mul_cancel hab_ne, ← h_orth, h_norm_scale]
  have hzs_sq : z_s *ᶠ z_s = rmsNormEffSq a b *ᶠ (z_t *ᶠ z_t) := by
    rw [h_null_proj, mul_sq_distrib, hbeta_sq]
  have hpos : Z0 <ᶠ rmsNormEffSq a b := div_pos ha hab_pos
  have hle1 : rmsNormEffSq a b ≤ᶠ O1 := by
    apply div_le_one_of_le hab_pos
    have h := OrderedField.add_le_add_left Z0 b a hb
    rwa [add_zero] at h
  have hiff : rmsNormEffSq a b <ᶠ O1 ↔ Z0 <ᶠ b := by
    constructor
    · intro hlt
      have hm := mul_lt_mul_of_pos_right hlt hab_pos
      unfold rmsNormEffSq at hm
      rw [div_mul_cancel hab_ne, OrderedField.one_mul] at hm
      have hs := sub_pos_of_lt hm
      rwa [add_sub_cancel_left] at hs
    · intro hbpos
      apply div_lt_one_of_lt hab_pos
      have h := add_lt_add_left hbpos a
      rwa [add_zero] at h
  have hlogit_iff : z_t ≠ Z0 → (z_s *ᶠ z_s <ᶠ z_t *ᶠ z_t ↔ Z0 <ᶠ b) := by
    intro hzt
    have hzt2_pos : Z0 <ᶠ z_t *ᶠ z_t := sq_pos_of_ne_zero hzt
    have hzt2_ne : z_t *ᶠ z_t ≠ Z0 := (ne_of_lt hzt2_pos).symm
    rw [hzs_sq, ← hiff]
    constructor
    · intro hlt
      have hm := mul_lt_mul_of_pos_right hlt (inv_pos hzt2_pos)
      rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel (z_t *ᶠ z_t) hzt2_ne, mul_one] at hm
      exact hm
    · intro hlt
      have hm := mul_lt_mul_of_pos_right hlt hzt2_pos
      rwa [OrderedField.one_mul] at hm
  have hmono : ∀ b1 b2 : F, Z0 ≤ᶠ b1 → b1 <ᶠ b2 → rmsNormEffSq a b2 <ᶠ rmsNormEffSq a b1 := by
    intro b1 b2 hb1 hb12
    have hb2 : Z0 ≤ᶠ b2 := le_of_lt (lt_of_le_of_lt hb1 hb12)
    have hd1 : Z0 <ᶠ a +ᶠ b1 := add_pos_of_pos_of_nonneg ha hb1
    have hd2 : Z0 <ᶠ a +ᶠ b2 := add_pos_of_pos_of_nonneg ha hb2
    have hd1_ne : a +ᶠ b1 ≠ Z0 := (ne_of_lt hd1).symm
    have hd2_ne : a +ᶠ b2 ≠ Z0 := (ne_of_lt hd2).symm
    apply lt_of_sub_pos
    unfold rmsNormEffSq
    rw [div_sub_div hd1_ne hd2_ne, ← left_distrib_sub, add_sub_add_left_cancel]
    exact div_pos (OrderedField.mul_pos a (b2 -ᶠ b1) ha (sub_pos_of_lt hb12))
                  (OrderedField.mul_pos _ _ hd1 hd2)
  have hiso : ∀ s : F, s ≠ Z0 → rmsNormEffSq ((s *ᶠ s) *ᶠ a) ((s *ᶠ s) *ᶠ b) = rmsNormEffSq a b := by
    intro s hs
    unfold rmsNormEffSq
    rw [← OrderedField.left_distrib]
    exact mul_div_mul_left (mul_ne_zero hs hs) hab_ne
  exact ⟨⟨hbeta_sq, hzs_sq⟩, ⟨hpos, hle1⟩, hiff, hlogit_iff, hmono, hiso⟩

-- =========================================================================
-- THEOREM 15b: Dual Mechanism of Domain-Selective Shrinkage &
--              Scale-Invariant Cure (Law #15 Part II)
-- =========================================================================

def weightedQuad (w1 w2 x1 x2 x : F) : F :=
  w1 *ᶠ ((x -ᶠ x1) *ᶠ (x -ᶠ x1)) +ᶠ w2 *ᶠ ((x -ᶠ x2) *ᶠ (x -ᶠ x2))

theorem weightedQuad_completion
    (w1 w2 x1 x2 x : F) (hw : w1 +ᶠ w2 ≠ Z0) :
    let xs := (w1 *ᶠ x1 +ᶠ w2 *ᶠ x2) /ᶠ (w1 +ᶠ w2)
    weightedQuad w1 w2 x1 x2 x =
      weightedQuad w1 w2 x1 x2 xs +ᶠ (w1 +ᶠ w2) *ᶠ ((x -ᶠ xs) *ᶠ (x -ᶠ xs)) := by
  intro xs
  have h_stat : w1 *ᶠ (xs -ᶠ x1) +ᶠ w2 *ᶠ (xs -ᶠ x2) = Z0 := by
    apply mul_left_cancel hw
    rw [mul_zero, OrderedField.left_distrib]
    have h1 : (w1 +ᶠ w2) *ᶠ (w1 *ᶠ (xs -ᶠ x1)) = (w1 *ᶠ w2) *ᶠ (x2 -ᶠ x1) := by
      rw [mul_left_comm (w1 +ᶠ w2) w1 (xs -ᶠ x1), left_distrib_sub,
          mul_div_cancel hw, right_distrib, add_sub_add_left_cancel,
          ← left_distrib_sub, ← OrderedField.mul_assoc]
    have h2 : (w1 +ᶠ w2) *ᶠ (w2 *ᶠ (xs -ᶠ x2)) = (w1 *ᶠ w2) *ᶠ (x1 -ᶠ x2) := by
      rw [mul_left_comm (w1 +ᶠ w2) w2 (xs -ᶠ x2), left_distrib_sub,
          mul_div_cancel hw, right_distrib, add_sub_add_right_cancel,
          ← left_distrib_sub, ← OrderedField.mul_assoc, OrderedField.mul_comm w2 w1]
    rw [h1, h2, ← OrderedField.left_distrib]
    have h0 : (x2 -ᶠ x1) +ᶠ (x1 -ᶠ x2) = Z0 := by
      rw [← neg_sub x1 x2, OrderedField.add_left_neg]
    rw [h0, mul_zero]
  let d := x -ᶠ xs
  let u1 := xs -ᶠ x1
  let u2 := xs -ᶠ x2
  have hx1 : x -ᶠ x1 = u1 +ᶠ d := by
    change x -ᶠ x1 = (xs -ᶠ x1) +ᶠ (x -ᶠ xs)
    unfold fsub
    rw [OrderedField.add_comm (xs +ᶠ ⁻ᶠ x1), OrderedField.add_assoc,
        ← OrderedField.add_assoc (⁻ᶠ xs) xs, OrderedField.add_left_neg, OrderedField.zero_add]
  have hx2 : x -ᶠ x2 = u2 +ᶠ d := by
    change x -ᶠ x2 = (xs -ᶠ x2) +ᶠ (x -ᶠ xs)
    unfold fsub
    rw [OrderedField.add_comm (xs +ᶠ ⁻ᶠ x2), OrderedField.add_assoc,
        ← OrderedField.add_assoc (⁻ᶠ xs) xs, OrderedField.add_left_neg, OrderedField.zero_add]
  have hterm : ∀ w u : F,
      w *ᶠ ((u +ᶠ d) *ᶠ (u +ᶠ d)) =
        (w *ᶠ (u *ᶠ u) +ᶠ ftwo *ᶠ (d *ᶠ (w *ᶠ u))) +ᶠ w *ᶠ (d *ᶠ d) := by
    intro w u
    rw [sq_add u d, OrderedField.left_distrib, OrderedField.left_distrib]
    congr 1; congr 1
    calc w *ᶠ (ftwo *ᶠ (u *ᶠ d))
        = ftwo *ᶠ (w *ᶠ (u *ᶠ d)) := mul_left_comm w ftwo (u *ᶠ d)
      _ = ftwo *ᶠ (w *ᶠ (d *ᶠ u)) := by rw [OrderedField.mul_comm u d]
      _ = ftwo *ᶠ (d *ᶠ (w *ᶠ u)) := by rw [mul_left_comm w d u]
  unfold weightedQuad
  rw [hx1, hx2, hterm w1 u1, hterm w2 u2, right_distrib]
  have hlin0 : ftwo *ᶠ (d *ᶠ (w1 *ᶠ u1)) +ᶠ ftwo *ᶠ (d *ᶠ (w2 *ᶠ u2)) = Z0 := by
    rw [← OrderedField.left_distrib, ← OrderedField.left_distrib, h_stat, mul_zero, mul_zero]
  let A1 := w1 *ᶠ (u1 *ᶠ u1)
  let B1 := ftwo *ᶠ (d *ᶠ (w1 *ᶠ u1))
  let C1 := w1 *ᶠ (d *ᶠ d)
  let A2 := w2 *ᶠ (u2 *ᶠ u2)
  let B2 := ftwo *ᶠ (d *ᶠ (w2 *ᶠ u2))
  let C2 := w2 *ᶠ (d *ᶠ d)
  change ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2) = (A1 +ᶠ A2) +ᶠ (C1 +ᶠ C2)
  have hreg : ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2) =
      ((A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
    calc ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2)
        = ((A1 +ᶠ B1) +ᶠ (A2 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          rw [OrderedField.add_assoc, add_left_comm C1 (A2 +ᶠ B2) C2, ← OrderedField.add_assoc]
      _ = ((A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          congr 1
          rw [OrderedField.add_assoc, add_left_comm B1 A2 B2, ← OrderedField.add_assoc]
  rw [hreg, hlin0, add_zero]

def asymHuberBlendObj (aF aR bF bR lam c beta : F) : F :=
  weightedQuad (((O1 -ᶠ lam) +ᶠ c) *ᶠ aF) (lam *ᶠ aR) bF bR beta

def symHuberBlendObj (aF aR bF bR lam kappa beta : F) : F :=
  (O1 +ᶠ kappa) *ᶠ weightedQuad ((O1 -ᶠ lam) *ᶠ aF) (lam *ᶠ aR) bF bR beta

theorem theorem15b_asymmetric_huber_vs_symmetric_invariance
    (aF aR bF bR lam c kappa beta : F)
    (haF : Z0 <ᶠ aF) (haR : Z0 <ᶠ aR)
    (hbF : bF <ᶠ O1) (hbR : O1 <ᶠ bR)
    (hlam0 : Z0 <ᶠ lam) (hlam1 : lam <ᶠ O1)
    (hbal : (O1 -ᶠ lam) *ᶠ (aF *ᶠ (O1 -ᶠ bF)) = lam *ᶠ (aR *ᶠ (bR -ᶠ O1)))
    (hc : Z0 <ᶠ c) (hkap : Z0 <ᶠ O1 +ᶠ kappa) :
    let wF_asym := ((O1 -ᶠ lam) +ᶠ c) *ᶠ aF
    let wR := lam *ᶠ aR
    let beta_asym := (wF_asym *ᶠ bF +ᶠ wR *ᶠ bR) /ᶠ (wF_asym +ᶠ wR)
    let wF_sym := (O1 +ᶠ kappa) *ᶠ ((O1 -ᶠ lam) *ᶠ aF)
    let wR_sym := (O1 +ᶠ kappa) *ᶠ (lam *ᶠ aR)
    let beta_sym := (wF_sym *ᶠ bF +ᶠ wR_sym *ᶠ bR) /ᶠ (wF_sym +ᶠ wR_sym)
    -- (1) Exact closed-form asymmetric Huber-tail shift
    (beta_asym -ᶠ O1 = (c *ᶠ (aF *ᶠ (bF -ᶠ O1))) /ᶠ (wF_asym +ᶠ wR)) ∧
    -- (2) Strict shrinkage below 1 whenever pure-FKL tail weight c > 0
    (beta_asym -ᶠ O1 <ᶠ Z0 ∧ beta_asym <ᶠ O1) ∧
    -- (3) beta_asym uniquely minimizes the asymmetric Huber-tail objective
    (asymHuberBlendObj aF aR bF bR lam c beta =
       asymHuberBlendObj aF aR bF bR lam c beta_asym +ᶠ
       (wF_asym +ᶠ wR) *ᶠ ((beta -ᶠ beta_asym) *ᶠ (beta -ᶠ beta_asym)) ∧
     asymHuberBlendObj aF aR bF bR lam c beta_asym ≤ᶠ asymHuberBlendObj aF aR bF bR lam c beta ∧
     (beta ≠ beta_asym →
       asymHuberBlendObj aF aR bF bR lam c beta_asym <ᶠ asymHuberBlendObj aF aR bF bR lam c beta)) ∧
    -- (4) Symmetric Dual-Huber invariance: positive multiplier (1 + kappa) > 0 preserves beta_sym* = 1 identically
    (beta_sym = O1 ∧
     symHuberBlendObj aF aR bF bR lam kappa beta =
       symHuberBlendObj aF aR bF bR lam kappa O1 +ᶠ
       (wF_sym +ᶠ wR_sym) *ᶠ ((beta -ᶠ O1) *ᶠ (beta -ᶠ O1)) ∧
     symHuberBlendObj aF aR bF bR lam kappa O1 ≤ᶠ symHuberBlendObj aF aR bF bR lam kappa beta ∧
     (beta ≠ O1 →
       symHuberBlendObj aF aR bF bR lam kappa O1 <ᶠ symHuberBlendObj aF aR bF bR lam kappa beta)) := by
  intro wF_asym wR beta_asym wF_sym wR_sym beta_sym
  have _ := hbR
  have h1lam : Z0 <ᶠ O1 -ᶠ lam := sub_pos_of_lt hlam1
  have hDa_pos : Z0 <ᶠ wF_asym +ᶠ wR :=
    add_pos (OrderedField.mul_pos _ _ (add_pos h1lam hc) haF) (OrderedField.mul_pos _ _ hlam0 haR)
  have hDa_ne : wF_asym +ᶠ wR ≠ Z0 := (ne_of_lt hDa_pos).symm
  have hDs_pos : Z0 <ᶠ wF_sym +ᶠ wR_sym :=
    add_pos (OrderedField.mul_pos _ _ hkap (OrderedField.mul_pos _ _ h1lam haF))
            (OrderedField.mul_pos _ _ hkap (OrderedField.mul_pos _ _ hlam0 haR))
  have hDs_ne : wF_sym +ᶠ wR_sym ≠ Z0 := (ne_of_lt hDs_pos).symm
  have hbal_zero : (O1 -ᶠ lam) *ᶠ (aF *ᶠ (bF -ᶠ O1)) +ᶠ lam *ᶠ (aR *ᶠ (bR -ᶠ O1)) = Z0 := by
    have hneg : bF -ᶠ O1 = ⁻ᶠ (O1 -ᶠ bF) := (neg_sub O1 bF).symm
    rw [hneg, mul_neg, mul_neg, hbal, OrderedField.add_left_neg]
  have hshift_eq : beta_asym -ᶠ O1 = (c *ᶠ (aF *ᶠ (bF -ᶠ O1))) /ᶠ (wF_asym +ᶠ wR) := by
    apply mul_right_cancel hDa_ne
    rw [right_distrib_sub, div_mul_cancel hDa_ne, div_mul_cancel hDa_ne, OrderedField.one_mul]
    have hnum : (wF_asym *ᶠ bF +ᶠ wR *ᶠ bR) -ᶠ (wF_asym +ᶠ wR) =
        wF_asym *ᶠ (bF -ᶠ O1) +ᶠ wR *ᶠ (bR -ᶠ O1) := by
      rw [left_distrib_sub, left_distrib_sub, mul_one, mul_one]
      unfold fsub
      rw [neg_add, OrderedField.add_assoc, add_left_comm (wR *ᶠ bR) (⁻ᶠ wF_asym) (⁻ᶠ wR),
          ← OrderedField.add_assoc]
    rw [hnum]
    have hexpF : wF_asym *ᶠ (bF -ᶠ O1) =
        (O1 -ᶠ lam) *ᶠ (aF *ᶠ (bF -ᶠ O1)) +ᶠ c *ᶠ (aF *ᶠ (bF -ᶠ O1)) := by
      dsimp only [wF_asym]
      rw [right_distrib, right_distrib, OrderedField.mul_assoc, OrderedField.mul_assoc]
    have hexpR : wR *ᶠ (bR -ᶠ O1) = lam *ᶠ (aR *ᶠ (bR -ᶠ O1)) := OrderedField.mul_assoc _ _ _
    rw [hexpF, hexpR, add_right_comm, hbal_zero, OrderedField.zero_add]
  have hbf_neg : bF -ᶠ O1 <ᶠ Z0 := by
    apply lt_of_sub_pos
    rw [zero_sub, neg_sub]
    exact sub_pos_of_lt hbF
  have hnum_neg : c *ᶠ (aF *ᶠ (bF -ᶠ O1)) <ᶠ Z0 := by
    apply lt_of_sub_pos
    have hneg_pos : Z0 <ᶠ c *ᶠ (aF *ᶠ (O1 -ᶠ bF)) :=
      OrderedField.mul_pos c _ hc (OrderedField.mul_pos aF _ haF (sub_pos_of_lt hbF))
    have heq : Z0 -ᶠ c *ᶠ (aF *ᶠ (bF -ᶠ O1)) = c *ᶠ (aF *ᶠ (O1 -ᶠ bF)) := by
      rw [zero_sub, ← mul_neg, ← mul_neg, neg_sub]
    rwa [heq]
  have hshift_neg : beta_asym -ᶠ O1 <ᶠ Z0 := by
    rw [hshift_eq]; exact div_neg_of_neg_of_pos hnum_neg hDa_pos
  have hbeta_lt1 : beta_asym <ᶠ O1 := by
    apply lt_of_sub_pos
    have h := neg_pos_of_neg hshift_neg
    rwa [neg_sub] at h
  have hasym_comp : asymHuberBlendObj aF aR bF bR lam c beta =
      asymHuberBlendObj aF aR bF bR lam c beta_asym +ᶠ
      (wF_asym +ᶠ wR) *ᶠ ((beta -ᶠ beta_asym) *ᶠ (beta -ᶠ beta_asym)) :=
    weightedQuad_completion wF_asym wR bF bR beta hDa_ne
  have hasym_le : asymHuberBlendObj aF aR bF bR lam c beta_asym ≤ᶠ
      asymHuberBlendObj aF aR bF bR lam c beta := by
    rw [hasym_comp]
    have hnn := OrderedField.mul_nonneg _ _ (le_of_lt hDa_pos) (sq_nonneg (beta -ᶠ beta_asym))
    have h := OrderedField.add_le_add_left Z0 _ (asymHuberBlendObj aF aR bF bR lam c beta_asym) hnn
    rwa [add_zero] at h
  have hasym_strict : beta ≠ beta_asym →
      asymHuberBlendObj aF aR bF bR lam c beta_asym <ᶠ
      asymHuberBlendObj aF aR bF bR lam c beta := by
    intro hne
    rw [hasym_comp]
    have hpos := OrderedField.mul_pos _ _ hDa_pos (sq_pos_of_ne_zero (sub_ne_zero_of_ne hne))
    have h := add_lt_add_left hpos (asymHuberBlendObj aF aR bF bR lam c beta_asym)
    rwa [add_zero] at h
  have hbeta_sym_eq : beta_sym = O1 := by
    apply sub_eq_zero_iff.mp
    apply mul_right_cancel hDs_ne
    rw [zero_mul, right_distrib_sub, div_mul_cancel hDs_ne, OrderedField.one_mul]
    have hnum : (wF_sym *ᶠ bF +ᶠ wR_sym *ᶠ bR) -ᶠ (wF_sym +ᶠ wR_sym) =
        wF_sym *ᶠ (bF -ᶠ O1) +ᶠ wR_sym *ᶠ (bR -ᶠ O1) := by
      rw [left_distrib_sub, left_distrib_sub, mul_one, mul_one]
      unfold fsub
      rw [neg_add, OrderedField.add_assoc, add_left_comm (wR_sym *ᶠ bR) (⁻ᶠ wF_sym) (⁻ᶠ wR_sym),
          ← OrderedField.add_assoc]
    rw [hnum]
    dsimp only [wF_sym, wR_sym]
    rw [OrderedField.mul_assoc (O1 +ᶠ kappa), OrderedField.mul_assoc (O1 +ᶠ kappa),
        ← OrderedField.left_distrib (O1 +ᶠ kappa),
        OrderedField.mul_assoc (O1 -ᶠ lam), OrderedField.mul_assoc lam,
        hbal_zero, mul_zero]
  have hsym_eq_wq : ∀ x : F,
      symHuberBlendObj aF aR bF bR lam kappa x = weightedQuad wF_sym wR_sym bF bR x := by
    intro x
    unfold symHuberBlendObj weightedQuad
    dsimp only [wF_sym, wR_sym]
    rw [OrderedField.left_distrib,
        ← OrderedField.mul_assoc (O1 +ᶠ kappa) ((O1 -ᶠ lam) *ᶠ aF),
        ← OrderedField.mul_assoc (O1 +ᶠ kappa) (lam *ᶠ aR)]
  have hsym_comp : symHuberBlendObj aF aR bF bR lam kappa beta =
      symHuberBlendObj aF aR bF bR lam kappa O1 +ᶠ
      (wF_sym +ᶠ wR_sym) *ᶠ ((beta -ᶠ O1) *ᶠ (beta -ᶠ O1)) := by
    rw [hsym_eq_wq beta, hsym_eq_wq O1, ← hbeta_sym_eq]
    exact weightedQuad_completion wF_sym wR_sym bF bR beta hDs_ne
  have hsym_le : symHuberBlendObj aF aR bF bR lam kappa O1 ≤ᶠ
      symHuberBlendObj aF aR bF bR lam kappa beta := by
    rw [hsym_comp]
    have hnn := OrderedField.mul_nonneg _ _ (le_of_lt hDs_pos) (sq_nonneg (beta -ᶠ O1))
    have h := OrderedField.add_le_add_left Z0 _ (symHuberBlendObj aF aR bF bR lam kappa O1) hnn
    rwa [add_zero] at h
  have hsym_strict : beta ≠ O1 →
      symHuberBlendObj aF aR bF bR lam kappa O1 <ᶠ
      symHuberBlendObj aF aR bF bR lam kappa beta := by
    intro hne
    rw [hsym_comp]
    have hpos := OrderedField.mul_pos _ _ hDs_pos (sq_pos_of_ne_zero (sub_ne_zero_of_ne hne))
    have h := add_lt_add_left hpos (symHuberBlendObj aF aR bF bR lam kappa O1)
    rwa [add_zero] at h
  exact ⟨hshift_eq, ⟨hshift_neg, hbeta_lt1⟩, ⟨hasym_comp, hasym_le, hasym_strict⟩,
         ⟨hbeta_sym_eq, hsym_comp, hsym_le, hsym_strict⟩⟩

def rawMarginSqLoss (m_p m_q beta : F) : F :=
  (m_p -ᶠ beta *ᶠ m_q) *ᶠ (m_p -ᶠ beta *ᶠ m_q)

def normStudentMargin (m_q s_q s_p beta : F) : F :=
  ((beta *ᶠ m_q) /ᶠ (beta *ᶠ s_q)) *ᶠ s_p

def normMarginSqLoss (m_p m_q s_q s_p beta : F) : F :=
  (m_p -ᶠ normStudentMargin m_q s_q s_p beta) *ᶠ (m_p -ᶠ normStudentMargin m_q s_q s_p beta)

theorem rawMarginSqLoss_diff (m_p m_q b1 b2 : F) :
    rawMarginSqLoss m_p m_q b2 -ᶠ rawMarginSqLoss m_p m_q b1 =
      ((b2 -ᶠ b1) *ᶠ (⁻ᶠ m_q)) *ᶠ (ftwo *ᶠ m_p -ᶠ (b1 +ᶠ b2) *ᶠ m_q) := by
  unfold rawMarginSqLoss
  rw [← diff_sq]
  have hL : (m_p -ᶠ b2 *ᶠ m_q) -ᶠ (m_p -ᶠ b1 *ᶠ m_q) = (b2 -ᶠ b1) *ᶠ (⁻ᶠ m_q) := by
    rw [sub_sub_sub_cancel, ← right_distrib_sub, mul_neg, ← neg_mul, neg_sub]
  have hR : (m_p -ᶠ b2 *ᶠ m_q) +ᶠ (m_p -ᶠ b1 *ᶠ m_q) = ftwo *ᶠ m_p -ᶠ (b1 +ᶠ b2) *ᶠ m_q := by
    rw [ftwo_mul, right_distrib]
    unfold fsub
    rw [neg_add, OrderedField.add_comm (⁻ᶠ (b1 *ᶠ m_q)) (⁻ᶠ (b2 *ᶠ m_q)),
        OrderedField.add_assoc m_p (⁻ᶠ (b2 *ᶠ m_q)),
        add_left_comm (⁻ᶠ (b2 *ᶠ m_q)) m_p (⁻ᶠ (b1 *ᶠ m_q)),
        ← OrderedField.add_assoc m_p m_p]
  rw [hL, hR]

theorem theorem15b_flipped_margin_collapse_vs_scale_invariance
    (m_p m_q s_q s_p beta1 beta2 : F)
    (hmp : Z0 <ᶠ m_p) (hmq : m_q <ᶠ Z0)
    (hsq : Z0 <ᶠ s_q) (hsp : Z0 <ᶠ s_p)
    (hb1 : Z0 <ᶠ beta1) (hb12 : beta1 <ᶠ beta2) :
    -- (1) Exact algebraic difference on a flipped token (m_p > 0, m_q < 0)
    (rawMarginSqLoss m_p m_q beta2 -ᶠ rawMarginSqLoss m_p m_q beta1 =
      ((beta2 -ᶠ beta1) *ᶠ (⁻ᶠ m_q)) *ᶠ (ftwo *ᶠ m_p -ᶠ (beta1 +ᶠ beta2) *ᶠ m_q)) ∧
    -- (2) Strict monotone increase in beta (driving beta -> 0 on flipped tokens)
    (Z0 <ᶠ rawMarginSqLoss m_p m_q beta2 -ᶠ rawMarginSqLoss m_p m_q beta1 ∧
     rawMarginSqLoss m_p m_q beta1 <ᶠ rawMarginSqLoss m_p m_q beta2) ∧
    -- (3) Zero-scale collapse strictly beats every positive beta > 0
    (∀ beta : F, Z0 <ᶠ beta → rawMarginSqLoss m_p m_q Z0 <ᶠ rawMarginSqLoss m_p m_q beta) ∧
    -- (4) Exact scale-invariance of normalized student margin: independent of beta > 0
    (∀ beta : F, Z0 <ᶠ beta → normStudentMargin m_q s_q s_p beta = (m_q /ᶠ s_q) *ᶠ s_p) ∧
    -- (5) Exact scale-invariance of normalized quadratic margin loss: h_norm(beta2) = h_norm(beta1)
    (normMarginSqLoss m_p m_q s_q s_p beta2 = normMarginSqLoss m_p m_q s_q s_p beta1) := by
  have hneg_mq : Z0 <ᶠ ⁻ᶠ m_q := neg_pos_of_neg hmq
  have hb2 : Z0 <ᶠ beta2 := lt_trans hb1 hb12
  have hsq_ne : s_q ≠ Z0 := (ne_of_lt hsq).symm
  have _ := hsp
  have hdiff_id := rawMarginSqLoss_diff m_p m_q beta1 beta2
  have hfactor2_pos : Z0 <ᶠ ftwo *ᶠ m_p -ᶠ (beta1 +ᶠ beta2) *ᶠ m_q := by
    have heq : ftwo *ᶠ m_p -ᶠ (beta1 +ᶠ beta2) *ᶠ m_q =
        ftwo *ᶠ m_p +ᶠ (beta1 +ᶠ beta2) *ᶠ (⁻ᶠ m_q) := by
      unfold fsub; rw [mul_neg]
    rw [heq]
    exact add_pos (OrderedField.mul_pos ftwo m_p ftwo_pos hmp)
                  (OrderedField.mul_pos _ _ (add_pos hb1 hb2) hneg_mq)
  have hdiff_pos : Z0 <ᶠ rawMarginSqLoss m_p m_q beta2 -ᶠ rawMarginSqLoss m_p m_q beta1 := by
    rw [hdiff_id]
    exact OrderedField.mul_pos _ _
      (OrderedField.mul_pos _ _ (sub_pos_of_lt hb12) hneg_mq) hfactor2_pos
  have hzero_beats : ∀ beta : F, Z0 <ᶠ beta →
      rawMarginSqLoss m_p m_q Z0 <ᶠ rawMarginSqLoss m_p m_q beta := by
    intro beta hbeta
    apply lt_of_sub_pos
    rw [rawMarginSqLoss_diff m_p m_q Z0 beta, sub_zero, OrderedField.zero_add]
    have hf2 : Z0 <ᶠ ftwo *ᶠ m_p -ᶠ beta *ᶠ m_q := by
      have heq : ftwo *ᶠ m_p -ᶠ beta *ᶠ m_q = ftwo *ᶠ m_p +ᶠ beta *ᶠ (⁻ᶠ m_q) := by
        unfold fsub; rw [mul_neg]
      rw [heq]
      exact add_pos (OrderedField.mul_pos ftwo m_p ftwo_pos hmp)
                    (OrderedField.mul_pos beta (⁻ᶠ m_q) hbeta hneg_mq)
    exact OrderedField.mul_pos _ _ (OrderedField.mul_pos beta (⁻ᶠ m_q) hbeta hneg_mq) hf2
  have hinv_margin : ∀ beta : F, Z0 <ᶠ beta →
      normStudentMargin m_q s_q s_p beta = (m_q /ᶠ s_q) *ᶠ s_p := by
    intro beta hbeta
    unfold normStudentMargin
    rw [mul_div_mul_left (ne_of_lt hbeta).symm hsq_ne]
  have hinv_loss : normMarginSqLoss m_p m_q s_q s_p beta2 =
      normMarginSqLoss m_p m_q s_q s_p beta1 := by
    unfold normMarginSqLoss
    rw [hinv_margin beta2 hb2, hinv_margin beta1 hb1]
  exact ⟨hdiff_id, ⟨hdiff_pos, lt_of_sub_pos hdiff_pos⟩, hzero_beats, hinv_margin, hinv_loss⟩

-- =========================================================================
-- THEOREM 15c: Sub-Block DC-Bias Pythagoras & sqrt-Free NoPE Repeated-Key
--              Amplification (Law #17)
-- =========================================================================

def sumL : List (F × F) → F
  | [] => Z0
  | (w, _) :: ps => w +ᶠ sumL ps

def sumR : List (F × F) → F
  | [] => Z0
  | (_, wh) :: ps => wh +ᶠ sumR ps

def sumDevL (mu_w : F) : List (F × F) → F
  | [] => Z0
  | (w, _) :: ps => (w -ᶠ mu_w) +ᶠ sumDevL mu_w ps

def sumDevR (mu_wh : F) : List (F × F) → F
  | [] => Z0
  | (_, wh) :: ps => (wh -ᶠ mu_wh) +ᶠ sumDevR mu_wh ps

def sumSqDiff : List (F × F) → F
  | [] => Z0
  | (w, wh) :: ps => (w -ᶠ wh) *ᶠ (w -ᶠ wh) +ᶠ sumSqDiff ps

def sumFluctSq (mu_w mu_wh : F) : List (F × F) → F
  | [] => Z0
  | (w, wh) :: ps =>
      ((w -ᶠ mu_w) -ᶠ (wh -ᶠ mu_wh)) *ᶠ ((w -ᶠ mu_w) -ᶠ (wh -ᶠ mu_wh)) +ᶠ
      sumFluctSq mu_w mu_wh ps

theorem sumFluctSq_nonneg (mu_w mu_wh : F) : ∀ ps : List (F × F), Z0 ≤ᶠ sumFluctSq mu_w mu_wh ps
  | [] => OrderedField.le_refl Z0
  | (_, _) :: ps => add_nonneg (sq_nonneg _) (sumFluctSq_nonneg mu_w mu_wh ps)

theorem sumDevL_eq_sub_mul (mu_w : F) :
    ∀ ps : List (F × F), sumDevL mu_w ps = sumL ps -ᶠ fnat ps.length *ᶠ mu_w
  | [] => by dsimp [sumDevL, sumL, fnat]; rw [zero_mul, sub_zero]
  | (w, _) :: ps => by
    dsimp [sumDevL, sumL, List.length, fnat]
    rw [sumDevL_eq_sub_mul mu_w ps, right_distrib, OrderedField.one_mul]
    unfold fsub
    rw [neg_add, OrderedField.add_comm (⁻ᶠ (fnat ps.length *ᶠ mu_w)) (⁻ᶠ mu_w),
        OrderedField.add_assoc w (⁻ᶠ mu_w),
        add_left_comm (⁻ᶠ mu_w) (sumL ps) (⁻ᶠ (fnat ps.length *ᶠ mu_w)),
        ← OrderedField.add_assoc w (sumL ps)]

theorem sumDevR_eq_sub_mul (mu_wh : F) :
    ∀ ps : List (F × F), sumDevR mu_wh ps = sumR ps -ᶠ fnat ps.length *ᶠ mu_wh
  | [] => by dsimp [sumDevR, sumR, fnat]; rw [zero_mul, sub_zero]
  | (_, wh) :: ps => by
    dsimp [sumDevR, sumR, List.length, fnat]
    rw [sumDevR_eq_sub_mul mu_wh ps, right_distrib, OrderedField.one_mul]
    unfold fsub
    rw [neg_add, OrderedField.add_comm (⁻ᶠ (fnat ps.length *ᶠ mu_wh)) (⁻ᶠ mu_wh),
        OrderedField.add_assoc wh (⁻ᶠ mu_wh),
        add_left_comm (⁻ᶠ mu_wh) (sumR ps) (⁻ᶠ (fnat ps.length *ᶠ mu_wh)),
        ← OrderedField.add_assoc wh (sumR ps)]

theorem sumSqDiff_decomp (mu_w mu_wh : F) :
    ∀ ps : List (F × F),
      sumSqDiff ps =
        (fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) +ᶠ
         ftwo *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (sumDevL mu_w ps -ᶠ sumDevR mu_wh ps))) +ᶠ
        sumFluctSq mu_w mu_wh ps
  | [] => by
    dsimp [sumSqDiff, List.length, fnat, sumDevL, sumDevR, sumFluctSq]
    rw [zero_mul, sub_self, mul_zero, mul_zero, add_zero, add_zero]
  | (w, wh) :: ps => by
    dsimp [sumSqDiff, List.length, fnat, sumDevL, sumDevR, sumFluctSq]
    rw [sumSqDiff_decomp mu_w mu_wh ps]
    let dmu := mu_w -ᶠ mu_wh
    let dw := w -ᶠ mu_w
    let dwh := wh -ᶠ mu_wh
    let fl := dw -ᶠ dwh
    have hsplit : w -ᶠ wh = dmu +ᶠ fl := by
      dsimp only [dmu, fl, dw, dwh]
      unfold fsub
      rw [neg_add, neg_neg]
      calc w +ᶠ ⁻ᶠ wh
          = (mu_w +ᶠ (w +ᶠ ⁻ᶠ mu_w)) +ᶠ (⁻ᶠ mu_wh +ᶠ (⁻ᶠ wh +ᶠ mu_wh)) := by
            have h1 : mu_w +ᶠ (w +ᶠ ⁻ᶠ mu_w) = w := by
              rw [OrderedField.add_comm w (⁻ᶠ mu_w), ← OrderedField.add_assoc,
                  add_right_neg, OrderedField.zero_add]
            have h2 : ⁻ᶠ mu_wh +ᶠ (⁻ᶠ wh +ᶠ mu_wh) = ⁻ᶠ wh := by
              rw [OrderedField.add_comm (⁻ᶠ wh) mu_wh, ← OrderedField.add_assoc,
                  OrderedField.add_left_neg, OrderedField.zero_add]
            rw [h1, h2]
        _ = (mu_w +ᶠ ⁻ᶠ mu_wh) +ᶠ ((w +ᶠ ⁻ᶠ mu_w) +ᶠ (⁻ᶠ wh +ᶠ mu_wh)) := by
            rw [OrderedField.add_assoc, add_left_comm (w +ᶠ ⁻ᶠ mu_w) (⁻ᶠ mu_wh),
                ← OrderedField.add_assoc]
    have hsq : (w -ᶠ wh) *ᶠ (w -ᶠ wh) = (dmu *ᶠ dmu +ᶠ ftwo *ᶠ (dmu *ᶠ fl)) +ᶠ fl *ᶠ fl := by
      rw [hsplit, sq_add dmu fl]
    have hdev_split : (dw +ᶠ sumDevL mu_w ps) -ᶠ (dwh +ᶠ sumDevR mu_wh ps) =
        fl +ᶠ (sumDevL mu_w ps -ᶠ sumDevR mu_wh ps) := by
      dsimp only [fl]
      unfold fsub
      rw [neg_add, OrderedField.add_assoc dw (sumDevL mu_w ps),
          add_left_comm (sumDevL mu_w ps) (⁻ᶠ dwh) (⁻ᶠ sumDevR mu_wh ps),
          ← OrderedField.add_assoc dw (⁻ᶠ dwh)]
    rw [hsq, hdev_split, right_distrib, OrderedField.one_mul,
        OrderedField.left_distrib dmu fl, OrderedField.left_distrib ftwo]
    let A1 := dmu *ᶠ dmu
    let B1 := ftwo *ᶠ (dmu *ᶠ fl)
    let C1 := fl *ᶠ fl
    let A2 := fnat ps.length *ᶠ (dmu *ᶠ dmu)
    let B2 := ftwo *ᶠ (dmu *ᶠ (sumDevL mu_w ps -ᶠ sumDevR mu_wh ps))
    let C2 := sumFluctSq mu_w mu_wh ps
    change ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2) =
           ((A2 +ᶠ A1) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2)
    calc ((A1 +ᶠ B1) +ᶠ C1) +ᶠ ((A2 +ᶠ B2) +ᶠ C2)
        = ((A1 +ᶠ B1) +ᶠ (A2 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          rw [OrderedField.add_assoc, add_left_comm C1 (A2 +ᶠ B2) C2, ← OrderedField.add_assoc]
      _ = ((A1 +ᶠ A2) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          congr 1
          rw [OrderedField.add_assoc, add_left_comm B1 A2 B2, ← OrderedField.add_assoc]
      _ = ((A2 +ᶠ A1) +ᶠ (B1 +ᶠ B2)) +ᶠ (C1 +ᶠ C2) := by
          rw [OrderedField.add_comm A1 A2]

theorem theorem15c_dc_bias_pythagoras
    (ps : List (F × F)) (mu_w mu_wh : F)
    (hdevL : sumDevL mu_w ps = Z0)
    (hdevR : sumDevR mu_wh ps = Z0) :
    -- (1) Exact finite-sum Orthogonal Mean-Fluctuation Pythagoras identity
    (sumSqDiff ps =
      fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) +ᶠ sumFluctSq mu_w mu_wh ps) ∧
    -- (2) DC-bias lower bound: sum_i (w_i - w_hat_i)^2 >= n * (mu_w - mu_wh)^2
    (fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) ≤ᶠ sumSqDiff ps) ∧
    -- (3) Strict MSE floor when n > 0 and mu_w != mu_wh
    (0 < ps.length → mu_w ≠ mu_wh →
      Z0 <ᶠ fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) ∧
      (mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh) ≤ᶠ sumSqDiff ps /ᶠ fnat ps.length) := by
  have hpyth : sumSqDiff ps =
      fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) +ᶠ sumFluctSq mu_w mu_wh ps := by
    rw [sumSqDiff_decomp mu_w mu_wh ps, hdevL, hdevR, sub_self, mul_zero, mul_zero, add_zero]
  have hge : fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) ≤ᶠ sumSqDiff ps := by
    rw [hpyth]
    have h := OrderedField.add_le_add_left Z0 (sumFluctSq mu_w mu_wh ps)
      (fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)))
      (sumFluctSq_nonneg mu_w mu_wh ps)
    rwa [add_zero] at h
  refine ⟨hpyth, hge, ?_⟩
  intro hn hne
  have hn_pos : (Z0 : F) <ᶠ fnat ps.length := fnat_pos_of_pos hn
  have hn_ne : (fnat ps.length : F) ≠ Z0 := (ne_of_lt hn_pos).symm
  have hpos : Z0 <ᶠ fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) :=
    OrderedField.mul_pos _ _ hn_pos (sq_pos_of_ne_zero (sub_ne_zero_of_ne hne))
  have hmse : (mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh) ≤ᶠ sumSqDiff ps /ᶠ fnat ps.length := by
    have hm := mul_le_mul_of_nonneg_right hge (le_of_lt (inv_pos hn_pos))
    change (fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh))) /ᶠ fnat ps.length ≤ᶠ
           sumSqDiff ps /ᶠ fnat ps.length at hm
    have hcan : (fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh))) /ᶠ fnat ps.length =
        (mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh) := by
      unfold fdiv
      rw [OrderedField.mul_comm (fnat ps.length), OrderedField.mul_assoc,
          OrderedField.mul_inv_cancel (fnat ps.length) hn_ne, mul_one]
    rwa [hcan] at hm
  exact ⟨hpos, hmse⟩

theorem theorem15c_empirical_mean_pythagoras
    (ps : List (F × F)) (hn : 0 < ps.length) :
    let mu_w := sumL ps /ᶠ fnat ps.length
    let mu_wh := sumR ps /ᶠ fnat ps.length
    sumDevL mu_w ps = Z0 ∧
    sumDevR mu_wh ps = Z0 ∧
    sumSqDiff ps =
      fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) +ᶠ sumFluctSq mu_w mu_wh ps := by
  intro mu_w mu_wh
  have hn_pos : (Z0 : F) <ᶠ fnat ps.length := fnat_pos_of_pos hn
  have hn_ne : (fnat ps.length : F) ≠ Z0 := (ne_of_lt hn_pos).symm
  have hL : sumDevL mu_w ps = Z0 := by
    rw [sumDevL_eq_sub_mul, mul_div_cancel hn_ne, sub_self]
  have hR : sumDevR mu_wh ps = Z0 := by
    rw [sumDevR_eq_sub_mul, mul_div_cancel hn_ne, sub_self]
  exact ⟨hL, hR, (theorem15c_dc_bias_pythagoras ps mu_w mu_wh hL hR).1⟩

def nopeAttnMass (m r Z : F) : F := (m *ᶠ r) /ᶠ (Z +ᶠ m *ᶠ r)
def nopeExcess (m r Z : F) : F := nopeAttnMass m r Z -ᶠ nopeAttnMass m O1 Z

theorem nope_denom_poly (x r Z : F) :
    (Z +ᶠ x *ᶠ r) *ᶠ (Z +ᶠ x) = (Z *ᶠ Z +ᶠ (x *ᶠ Z) *ᶠ (r +ᶠ O1)) +ᶠ r *ᶠ (x *ᶠ x) := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
  have h1 : Z *ᶠ x +ᶠ (x *ᶠ r) *ᶠ Z = (x *ᶠ Z) *ᶠ (r +ᶠ O1) := by
    rw [OrderedField.left_distrib, mul_one, OrderedField.mul_comm Z x,
        mul_right_comm x r Z, OrderedField.add_comm]
  have h2 : (x *ᶠ r) *ᶠ x = r *ᶠ (x *ᶠ x) := by
    rw [OrderedField.mul_comm x r, OrderedField.mul_assoc]
  rw [OrderedField.add_assoc (Z *ᶠ Z), ← OrderedField.add_assoc (Z *ᶠ x), h1, h2,
      ← OrderedField.add_assoc (Z *ᶠ Z)]

theorem theorem15c_nope_repeated_key_amplification
    (m m1 m2 r Z : F)
    (hZ : Z0 <ᶠ Z) (hr : O1 <ᶠ r) (hm : Z0 <ᶠ m)
    (hm1 : Z0 <ᶠ m1) (hm12 : m1 <ᶠ m2) :
    -- (1) Exact closed-form excess & strict positivity
    (nopeExcess m r Z = (m *ᶠ (Z *ᶠ (r -ᶠ O1))) /ᶠ ((Z +ᶠ m *ᶠ r) *ᶠ (Z +ᶠ m)) ∧
     Z0 <ᶠ nopeExcess m r Z) ∧
    -- (2) Unconditional strict monotone increase of absolute mass A(m, r, Z) for ALL 0 < m1 < m2
    (nopeAttnMass m2 r Z -ᶠ nopeAttnMass m1 r Z =
       ((r *ᶠ Z) *ᶠ (m2 -ᶠ m1)) /ᶠ ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m1 *ᶠ r)) ∧
     nopeAttnMass m1 r Z <ᶠ nopeAttnMass m2 r Z) ∧
    -- (3) Exact sqrt-free polynomial difference identity for excess mass
    (nopeExcess m2 r Z -ᶠ nopeExcess m1 r Z =
       (((Z *ᶠ (r -ᶠ O1)) *ᶠ (m2 -ᶠ m1)) *ᶠ (Z *ᶠ Z -ᶠ r *ᶠ (m1 *ᶠ m2))) /ᶠ
       (((Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1)) *ᶠ ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2)))) ∧
    -- (4) Exact polynomial threshold iff (sqrt-free): Delta_A(m2) > Delta_A(m1) <-> r * m1 * m2 < Z^2
    (nopeExcess m1 r Z <ᶠ nopeExcess m2 r Z ↔ r *ᶠ (m1 *ᶠ m2) <ᶠ Z *ᶠ Z) := by
  have hr_pos : Z0 <ᶠ r := lt_trans zero_lt_one hr
  have hr1_pos : Z0 <ᶠ r -ᶠ O1 := sub_pos_of_lt hr
  have hm2 : Z0 <ᶠ m2 := lt_trans hm1 hm12
  have hexcess_formula : ∀ x : F, Z0 <ᶠ x →
      nopeExcess x r Z = (x *ᶠ (Z *ᶠ (r -ᶠ O1))) /ᶠ ((Z +ᶠ x *ᶠ r) *ᶠ (Z +ᶠ x)) ∧
      Z0 <ᶠ nopeExcess x r Z := by
    intro x hx
    have hd1 : Z0 <ᶠ Z +ᶠ x *ᶠ r := add_pos hZ (OrderedField.mul_pos x r hx hr_pos)
    have hd2 : Z0 <ᶠ Z +ᶠ x := add_pos hZ hx
    have hd1_ne : Z +ᶠ x *ᶠ r ≠ Z0 := (ne_of_lt hd1).symm
    have hd2_ne : Z +ᶠ x ≠ Z0 := (ne_of_lt hd2).symm
    have hform : nopeExcess x r Z = (x *ᶠ (Z *ᶠ (r -ᶠ O1))) /ᶠ ((Z +ᶠ x *ᶠ r) *ᶠ (Z +ᶠ x)) := by
      unfold nopeExcess nopeAttnMass
      rw [mul_one, div_sub_div hd1_ne hd2_ne]
      congr 1
      rw [OrderedField.left_distrib, OrderedField.left_distrib]
      have hsame : (x *ᶠ r) *ᶠ x = x *ᶠ (x *ᶠ r) := OrderedField.mul_comm (x *ᶠ r) x
      rw [hsame, add_sub_add_right_cancel, mul_right_comm x r Z,
          ← OrderedField.mul_assoc x Z (r -ᶠ O1), left_distrib_sub, mul_one]
    have hpos : Z0 <ᶠ nopeExcess x r Z := by
      rw [hform]
      exact div_pos (OrderedField.mul_pos x _ hx (OrderedField.mul_pos Z _ hZ hr1_pos))
                    (OrderedField.mul_pos _ _ hd1 hd2)
    exact ⟨hform, hpos⟩
  have hpart1 := hexcess_formula m hm
  have hdm1 : Z0 <ᶠ Z +ᶠ m1 *ᶠ r := add_pos hZ (OrderedField.mul_pos m1 r hm1 hr_pos)
  have hdm2 : Z0 <ᶠ Z +ᶠ m2 *ᶠ r := add_pos hZ (OrderedField.mul_pos m2 r hm2 hr_pos)
  have hpart2_id : nopeAttnMass m2 r Z -ᶠ nopeAttnMass m1 r Z =
      ((r *ᶠ Z) *ᶠ (m2 -ᶠ m1)) /ᶠ ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m1 *ᶠ r)) := by
    unfold nopeAttnMass
    rw [div_sub_div (ne_of_lt hdm2).symm (ne_of_lt hdm1).symm]
    congr 1
    rw [OrderedField.left_distrib, OrderedField.left_distrib]
    have hsame : (m2 *ᶠ r) *ᶠ (m1 *ᶠ r) = (m1 *ᶠ r) *ᶠ (m2 *ᶠ r) := OrderedField.mul_comm _ _
    rw [hsame, add_sub_add_right_cancel]
    have h1 : (m2 *ᶠ r) *ᶠ Z = (r *ᶠ Z) *ᶠ m2 := by
      rw [OrderedField.mul_comm m2 r, mul_right_comm r m2 Z]
    have h2 : (m1 *ᶠ r) *ᶠ Z = (r *ᶠ Z) *ᶠ m1 := by
      rw [OrderedField.mul_comm m1 r, mul_right_comm r m1 Z]
    rw [h1, h2, ← left_distrib_sub]
  have hpart2_lt : nopeAttnMass m1 r Z <ᶠ nopeAttnMass m2 r Z := by
    apply lt_of_sub_pos
    rw [hpart2_id]
    exact div_pos (OrderedField.mul_pos _ _ (OrderedField.mul_pos r Z hr_pos hZ) (sub_pos_of_lt hm12))
                  (OrderedField.mul_pos _ _ hdm2 hdm1)
  have hD1_pos : Z0 <ᶠ (Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1) :=
    OrderedField.mul_pos _ _ hdm1 (add_pos hZ hm1)
  have hD2_pos : Z0 <ᶠ (Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2) :=
    OrderedField.mul_pos _ _ hdm2 (add_pos hZ hm2)
  have hD1_ne : (Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1) ≠ Z0 := (ne_of_lt hD1_pos).symm
  have hD2_ne : (Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2) ≠ Z0 := (ne_of_lt hD2_pos).symm
  have hpart3 : nopeExcess m2 r Z -ᶠ nopeExcess m1 r Z =
      (((Z *ᶠ (r -ᶠ O1)) *ᶠ (m2 -ᶠ m1)) *ᶠ (Z *ᶠ Z -ᶠ r *ᶠ (m1 *ᶠ m2))) /ᶠ
      (((Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1)) *ᶠ ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2))) := by
    rw [(hexcess_formula m2 hm2).1, (hexcess_formula m1 hm1).1, div_sub_div hD2_ne hD1_ne,
        OrderedField.mul_comm ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2))]
    congr 1
    let c := Z *ᶠ (r -ᶠ O1)
    let D1 := (Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1)
    let D2 := (Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2)
    have hfactor_c : (m2 *ᶠ c) *ᶠ D1 -ᶠ (m1 *ᶠ c) *ᶠ D2 = c *ᶠ (m2 *ᶠ D1 -ᶠ m1 *ᶠ D2) := by
      rw [OrderedField.mul_comm m2 c, OrderedField.mul_comm m1 c,
          OrderedField.mul_assoc c m2 D1, OrderedField.mul_assoc c m1 D2,
          ← left_distrib_sub]
    rw [hfactor_c, OrderedField.mul_assoc c (m2 -ᶠ m1)]
    congr 1
    have hpoly : m2 *ᶠ D1 -ᶠ m1 *ᶠ D2 = (m2 -ᶠ m1) *ᶠ (Z *ᶠ Z -ᶠ r *ᶠ (m1 *ᶠ m2)) := by
      dsimp only [D1, D2]
      rw [nope_denom_poly m1 r Z, nope_denom_poly m2 r Z,
          OrderedField.left_distrib m2, OrderedField.left_distrib m2,
          OrderedField.left_distrib m1, OrderedField.left_distrib m1]
      have hmid1 : m2 *ᶠ ((m1 *ᶠ Z) *ᶠ (r +ᶠ O1)) = ((m1 *ᶠ m2) *ᶠ Z) *ᶠ (r +ᶠ O1) := by
        calc m2 *ᶠ ((m1 *ᶠ Z) *ᶠ (r +ᶠ O1))
            = (m2 *ᶠ (m1 *ᶠ Z)) *ᶠ (r +ᶠ O1) := (OrderedField.mul_assoc _ _ _).symm
          _ = ((m1 *ᶠ m2) *ᶠ Z) *ᶠ (r +ᶠ O1) := by
              rw [← OrderedField.mul_assoc m2 m1 Z, OrderedField.mul_comm m2 m1]
      have hmid2 : m1 *ᶠ ((m2 *ᶠ Z) *ᶠ (r +ᶠ O1)) = ((m1 *ᶠ m2) *ᶠ Z) *ᶠ (r +ᶠ O1) := by
        calc m1 *ᶠ ((m2 *ᶠ Z) *ᶠ (r +ᶠ O1))
            = (m1 *ᶠ (m2 *ᶠ Z)) *ᶠ (r +ᶠ O1) := (OrderedField.mul_assoc _ _ _).symm
          _ = ((m1 *ᶠ m2) *ᶠ Z) *ᶠ (r +ᶠ O1) := by rw [← OrderedField.mul_assoc m1 m2 Z]
      have htail1 : m2 *ᶠ (r *ᶠ (m1 *ᶠ m1)) = m1 *ᶠ (r *ᶠ (m1 *ᶠ m2)) := by
        calc m2 *ᶠ (r *ᶠ (m1 *ᶠ m1))
            = r *ᶠ (m2 *ᶠ (m1 *ᶠ m1)) := mul_left_comm m2 r (m1 *ᶠ m1)
          _ = r *ᶠ (m1 *ᶠ (m1 *ᶠ m2)) := by
              rw [OrderedField.mul_comm m2 (m1 *ᶠ m1), OrderedField.mul_assoc]
          _ = m1 *ᶠ (r *ᶠ (m1 *ᶠ m2)) := mul_left_comm r m1 (m1 *ᶠ m2)
      have htail2 : m1 *ᶠ (r *ᶠ (m2 *ᶠ m2)) = m2 *ᶠ (r *ᶠ (m1 *ᶠ m2)) := by
        calc m1 *ᶠ (r *ᶠ (m2 *ᶠ m2))
            = r *ᶠ (m1 *ᶠ (m2 *ᶠ m2)) := mul_left_comm m1 r (m2 *ᶠ m2)
          _ = r *ᶠ (m2 *ᶠ (m1 *ᶠ m2)) := by
              rw [mul_left_comm m1 m2 m2]
          _ = m2 *ᶠ (r *ᶠ (m1 *ᶠ m2)) := mul_left_comm r m2 (m1 *ᶠ m2)
      rw [hmid1, hmid2, htail1, htail2]
      let P1 := m2 *ᶠ (Z *ᶠ Z)
      let P2 := m1 *ᶠ (Z *ᶠ Z)
      let M := ((m1 *ᶠ m2) *ᶠ Z) *ᶠ (r +ᶠ O1)
      let Q1 := m1 *ᶠ (r *ᶠ (m1 *ᶠ m2))
      let Q2 := m2 *ᶠ (r *ᶠ (m1 *ᶠ m2))
      have hcancelM : ((P1 +ᶠ M) +ᶠ Q1) -ᶠ ((P2 +ᶠ M) +ᶠ Q2) = (P1 -ᶠ P2) -ᶠ (Q2 -ᶠ Q1) := by
        rw [add_right_comm P1 M Q1, add_right_comm P2 M Q2, add_sub_add_right_cancel]
        unfold fsub
        rw [neg_add, neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ Q2) Q1,
            OrderedField.add_assoc P1 Q1, add_left_comm Q1 (⁻ᶠ P2) (⁻ᶠ Q2),
            ← OrderedField.add_assoc P1 (⁻ᶠ P2)]
      rw [hcancelM]
      dsimp only [P1, P2, Q1, Q2]
      rw [← right_distrib_sub m2 m1 (Z *ᶠ Z), ← right_distrib_sub m2 m1 (r *ᶠ (m1 *ᶠ m2)),
          ← left_distrib_sub]
    rw [hpoly]
  have hpart4 : nopeExcess m1 r Z <ᶠ nopeExcess m2 r Z ↔ r *ᶠ (m1 *ᶠ m2) <ᶠ Z *ᶠ Z := by
    have hcoeff_pos : Z0 <ᶠ ((Z *ᶠ (r -ᶠ O1)) *ᶠ (m2 -ᶠ m1)) /ᶠ
        (((Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1)) *ᶠ ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2))) :=
      div_pos (OrderedField.mul_pos _ _ (OrderedField.mul_pos Z _ hZ hr1_pos) (sub_pos_of_lt hm12))
              (OrderedField.mul_pos _ _ hD1_pos hD2_pos)
    have hrew : nopeExcess m2 r Z -ᶠ nopeExcess m1 r Z =
        (((Z *ᶠ (r -ᶠ O1)) *ᶠ (m2 -ᶠ m1)) /ᶠ
          (((Z +ᶠ m1 *ᶠ r) *ᶠ (Z +ᶠ m1)) *ᶠ ((Z +ᶠ m2 *ᶠ r) *ᶠ (Z +ᶠ m2)))) *ᶠ
        (Z *ᶠ Z -ᶠ r *ᶠ (m1 *ᶠ m2)) := by
      rw [hpart3, div_mul_eq_mul_div]
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hrew] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_right hcoeff_pos hsp)
    · intro hlt
      apply lt_of_sub_pos
      rw [hrew]
      exact OrderedField.mul_pos _ _ hcoeff_pos (sub_pos_of_lt hlt)
  exact ⟨hpart1, ⟨hpart2_id, hpart2_lt⟩, hpart3, hpart4⟩

-- =========================================================================
-- THEOREM 15d: K-Step Autoregressive Attractor Trap Amplification (Law #16)
-- =========================================================================

theorem fpow_add_superlinear_succ
    (p delta : F) (hp : Z0 <ᶠ p) (hd : Z0 <ᶠ delta) :
    ∀ k : Nat,
      fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta) <ᶠ
      fpow (p +ᶠ delta) (k + 2) -ᶠ fpow p (k + 2)
  | 0 => by
    dsimp [fnat, fpow]
    rw [OrderedField.zero_add, OrderedField.one_mul, OrderedField.one_mul]
    have hsq : (p +ᶠ delta) *ᶠ (p +ᶠ delta) -ᶠ p *ᶠ p =
        (O1 +ᶠ O1) *ᶠ (p *ᶠ delta) +ᶠ delta *ᶠ delta := by
      rw [sq_add p delta, OrderedField.add_assoc (p *ᶠ p), add_sub_cancel_left]; rfl
    rw [hsq]
    have h := add_lt_add_left (OrderedField.mul_pos delta delta hd hd) ((O1 +ᶠ O1) *ᶠ (p *ᶠ delta))
    rwa [add_zero] at h
  | k + 1 => by
    have ih := fpow_add_superlinear_succ p delta hp hd k
    have ih_add : fpow p (k + 2) +ᶠ fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta) <ᶠ
        fpow (p +ᶠ delta) (k + 2) := by
      have h := add_lt_add_left ih (fpow p (k + 2))
      rwa [OrderedField.add_comm (fpow p (k + 2)) (fpow (p +ᶠ delta) (k + 2) -ᶠ fpow p (k + 2)),
           sub_add_cancel] at h
    have hmul := mul_lt_mul_of_pos_right ih_add (add_pos hp hd)
    have hstep_le : fpow p (k + 3) +ᶠ fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta) ≤ᶠ
        (fpow p (k + 2) +ᶠ fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ (p +ᶠ delta) := by
      rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
      have h1 : (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ p =
          fnat (k + 2) *ᶠ (fpow p (k + 2) *ᶠ delta) := by
        change (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ p =
               fnat (k + 2) *ᶠ ((fpow p (k + 1) *ᶠ p) *ᶠ delta)
        rw [OrderedField.mul_assoc, mul_right_comm (fpow p (k + 1)) delta p]
      have h2 : fpow p (k + 2) *ᶠ delta +ᶠ fnat (k + 2) *ᶠ (fpow p (k + 2) *ᶠ delta) =
          fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta) := by
        change fpow p (k + 2) *ᶠ delta +ᶠ fnat (k + 2) *ᶠ (fpow p (k + 2) *ᶠ delta) =
               (fnat (k + 2) +ᶠ O1) *ᶠ (fpow p (k + 2) *ᶠ delta)
        rw [right_distrib, OrderedField.one_mul, OrderedField.add_comm]
      have hre : (fpow p (k + 2) *ᶠ p +ᶠ fpow p (k + 2) *ᶠ delta) +ᶠ
          ((fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ p +ᶠ
           (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ delta) =
          (fpow p (k + 3) +ᶠ fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta)) +ᶠ
          (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ delta := by
        rw [h1]
        change (fpow p (k + 3) +ᶠ fpow p (k + 2) *ᶠ delta) +ᶠ
               (fnat (k + 2) *ᶠ (fpow p (k + 2) *ᶠ delta) +ᶠ
                (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ delta) =
               (fpow p (k + 3) +ᶠ fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta)) +ᶠ
               (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ delta
        rw [← OrderedField.add_assoc (fpow p (k + 3) +ᶠ fpow p (k + 2) *ᶠ delta),
            OrderedField.add_assoc (fpow p (k + 3)), h2]
      rw [hre]
      have hrem_nn : Z0 ≤ᶠ (fnat (k + 2) *ᶠ (fpow p (k + 1) *ᶠ delta)) *ᶠ delta :=
        le_of_lt (OrderedField.mul_pos _ _
          (OrderedField.mul_pos _ _ (fnat_pos_of_pos (Nat.succ_pos _))
            (OrderedField.mul_pos _ _ (fpow_pos hp (k + 1)) hd)) hd)
      have h := OrderedField.add_le_add_left Z0 _
        (fpow p (k + 3) +ᶠ fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta)) hrem_nn
      rwa [add_zero] at h
    have hcomb : fpow p (k + 3) +ᶠ fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta) <ᶠ
        fpow (p +ᶠ delta) (k + 3) := lt_of_le_of_lt hstep_le hmul
    have hsub := add_lt_add_right hcomb (⁻ᶠ fpow p (k + 3))
    change (fpow p (k + 3) +ᶠ fnat (k + 3) *ᶠ (fpow p (k + 2) *ᶠ delta)) -ᶠ fpow p (k + 3) <ᶠ
           fpow (p +ᶠ delta) (k + 3) -ᶠ fpow p (k + 3) at hsub
    rwa [add_sub_cancel_left] at hsub

theorem theorem15d_attractor_trap_amplification
    (p delta : F) (hp : Z0 <ᶠ p) (hd : Z0 <ᶠ delta) :
    -- (1) Strict superlinear amplification for every horizon K >= 2:
    --     (p + delta)^K - p^K > K * p^(K - 1) * delta
    (∀ K : Nat, 2 ≤ K →
      fnat K *ᶠ (fpow p (K - 1) *ᶠ delta) <ᶠ fpow (p +ᶠ delta) K -ᶠ fpow p K) ∧
    -- (2) Probability semantics corollary (p + delta <= 1):
    --     valid trap probabilities 0 < p^K < (p + delta)^K <= 1 and escape-rate drop > K p^(K-1) delta
    (p +ᶠ delta ≤ᶠ O1 →
      ∀ K : Nat, 2 ≤ K →
        (Z0 <ᶠ fpow p K ∧ fpow p K <ᶠ fpow (p +ᶠ delta) K ∧ fpow (p +ᶠ delta) K ≤ᶠ O1) ∧
        fnat K *ᶠ (fpow p (K - 1) *ᶠ delta) <ᶠ (O1 -ᶠ fpow p K) -ᶠ (O1 -ᶠ fpow (p +ᶠ delta) K)) := by
  have hsuper : ∀ K : Nat, 2 ≤ K →
      fnat K *ᶠ (fpow p (K - 1) *ᶠ delta) <ᶠ fpow (p +ᶠ delta) K -ᶠ fpow p K := by
    intro K hK
    obtain ⟨k, rfl⟩ : ∃ k, K = k + 2 := ⟨K - 2, by omega⟩
    exact fpow_add_superlinear_succ p delta hp hd k
  refine ⟨hsuper, ?_⟩
  intro hprob K hK
  have hgap := hsuper K hK
  have hlin_pos : Z0 <ᶠ fnat K *ᶠ (fpow p (K - 1) *ᶠ delta) :=
    OrderedField.mul_pos _ _ (fnat_pos_of_pos (by omega))
      (OrderedField.mul_pos _ _ (fpow_pos hp (K - 1)) hd)
  have hlt_pow : fpow p K <ᶠ fpow (p +ᶠ delta) K :=
    lt_of_sub_pos (lt_trans hlin_pos hgap)
  have hle1 : fpow (p +ᶠ delta) K ≤ᶠ O1 :=
    fpow_le_one (le_of_lt (add_pos hp hd)) hprob K
  have hesc : (O1 -ᶠ fpow p K) -ᶠ (O1 -ᶠ fpow (p +ᶠ delta) K) =
      fpow (p +ᶠ delta) K -ᶠ fpow p K := sub_sub_sub_cancel O1 _ _
  rw [hesc]
  exact ⟨⟨fpow_pos hp K, hlt_pow, hle1⟩, hgap⟩

-- =========================================================================
-- THEOREM 15e: Censored Straggler Survivorship Bias Identity (Law #18)
-- =========================================================================

def pooledMean (n_obs n_miss y_obs y_miss : F) : F :=
  (n_obs *ᶠ y_obs +ᶠ n_miss *ᶠ y_miss) /ᶠ (n_obs +ᶠ n_miss)

theorem theorem15e_censored_straggler_survivorship_bias
    (n_obs n_miss y_obs y_miss : F)
    (hobs : Z0 <ᶠ n_obs) (hmiss : Z0 <ᶠ n_miss) :
    let y_all := pooledMean n_obs n_miss y_obs y_miss
    -- (1) Exact bias in terms of observed vs missing mean gap
    (y_obs -ᶠ y_all = (n_miss /ᶠ (n_obs +ᶠ n_miss)) *ᶠ (y_obs -ᶠ y_miss)) ∧
    -- (2) Exact bias in terms of pooled vs missing mean gap
    (y_obs -ᶠ y_all = (n_miss /ᶠ n_obs) *ᶠ (y_all -ᶠ y_miss)) ∧
    -- (3) Exact directional equivalence: censoring strictly inflates reported mean iff stragglers underperform
    (y_all <ᶠ y_obs ↔ y_miss <ᶠ y_obs) := by
  intro y_all
  have hN_pos : Z0 <ᶠ n_obs +ᶠ n_miss := add_pos hobs hmiss
  have hN_ne : n_obs +ᶠ n_miss ≠ Z0 := (ne_of_lt hN_pos).symm
  have hobs_ne : n_obs ≠ Z0 := (ne_of_lt hobs).symm
  have hid1 : y_obs -ᶠ y_all = (n_miss /ᶠ (n_obs +ᶠ n_miss)) *ᶠ (y_obs -ᶠ y_miss) := by
    apply mul_right_cancel hN_ne
    dsimp only [y_all, pooledMean]
    rw [right_distrib_sub, div_mul_cancel hN_ne,
        mul_right_comm (n_miss /ᶠ (n_obs +ᶠ n_miss)) (y_obs -ᶠ y_miss) (n_obs +ᶠ n_miss),
        div_mul_cancel hN_ne,
        OrderedField.mul_comm y_obs (n_obs +ᶠ n_miss), right_distrib,
        add_sub_add_left_cancel, ← left_distrib_sub]
  have hall_sub_miss : y_all -ᶠ y_miss = (n_obs /ᶠ (n_obs +ᶠ n_miss)) *ᶠ (y_obs -ᶠ y_miss) := by
    apply mul_right_cancel hN_ne
    dsimp only [y_all, pooledMean]
    rw [right_distrib_sub, div_mul_cancel hN_ne,
        mul_right_comm (n_obs /ᶠ (n_obs +ᶠ n_miss)) (y_obs -ᶠ y_miss) (n_obs +ᶠ n_miss),
        div_mul_cancel hN_ne,
        OrderedField.mul_comm y_miss (n_obs +ᶠ n_miss), right_distrib,
        add_sub_add_right_cancel, ← left_distrib_sub]
  have hid2 : y_obs -ᶠ y_all = (n_miss /ᶠ n_obs) *ᶠ (y_all -ᶠ y_miss) := by
    rw [hall_sub_miss, ← OrderedField.mul_assoc, div_mul_div hobs_ne hN_ne,
        OrderedField.mul_comm n_miss n_obs, mul_div_mul_left hobs_ne hN_ne, ← hid1]
  have hiff : y_all <ᶠ y_obs ↔ y_miss <ᶠ y_obs := by
    have hf_pos : Z0 <ᶠ n_miss /ᶠ (n_obs +ᶠ n_miss) := div_pos hmiss hN_pos
    constructor
    · intro hlt
      have hsp := sub_pos_of_lt hlt
      rw [hid1] at hsp
      exact lt_of_sub_pos (pos_of_mul_pos_right hf_pos hsp)
    · intro hlt
      apply lt_of_sub_pos
      rw [hid1]
      exact OrderedField.mul_pos _ _ hf_pos (sub_pos_of_lt hlt)
  exact ⟨hid1, hid2, hiff⟩

end FieldBasics

-- =========================================================================
-- THEOREM 15f: Non-Vacuity Certification on Exact Rationals (QField) &
--              Direct QField Instantiations for T15a–T15e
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

theorem theorem15f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, QField.instOrderedFieldQField, OrderedField.zero_ne_one⟩

-- Direct QField non-vacuity witnesses instantiating EVERY theorem T15a–T15e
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

theorem witness15a_harmony_code_qfield :
    let a := qmk 923521 1
    let b := qmk 76479 1
    let norm_s_sq := qmk 1000000 1
    let beta_eff := qmk 961 1000
    norm_s_sq = a +ᶠ b ∧
    beta_eff *ᶠ beta_eff = rmsNormEffSq a b ∧
    rmsNormEffSq a b <ᶠ (O1 : QField) := by
  intro a b norm_s_sq beta_eff
  have horth : norm_s_sq = a +ᶠ b := q_eq (by decide)
  have h := theorem15a_rmsnorm_directional_contraction_bypass
    a b norm_s_sq (O1 : QField) beta_eff beta_eff
    (q_lt (by decide))
    (q_le (by decide))
    horth
    (q_eq (by decide))
    (q_eq (by decide))
  exact ⟨horth, h.1.1, h.2.2.1.mpr (q_lt (by decide))⟩

theorem witness15b_huber_and_margin_qfield :
    let aF := qmk 3 1
    let aR := qmk 2 1
    let bF := qmk 2 3
    let bR := qmk 3 2
    let lam := qmk 1 2
    let c := qmk 1 2
    let kappa := qmk 1 2
    let wF_asym := ((O1 -ᶠ lam) +ᶠ c) *ᶠ aF
    let wR := lam *ᶠ aR
    let beta_asym := (wF_asym *ᶠ bF +ᶠ wR *ᶠ bR) /ᶠ (wF_asym +ᶠ wR)
    let wF_sym := (O1 +ᶠ kappa) *ᶠ ((O1 -ᶠ lam) *ᶠ aF)
    let wR_sym := (O1 +ᶠ kappa) *ᶠ (lam *ᶠ aR)
    let beta_sym := (wF_sym *ᶠ bF +ᶠ wR_sym *ᶠ bR) /ᶠ (wF_sym +ᶠ wR_sym)
    (beta_asym <ᶠ (O1 : QField) ∧ beta_asym = qmk 7 8 ∧ beta_sym = (O1 : QField)) ∧
    (rawMarginSqLoss (qmk 2 1) (qmk (-1) 1) (qmk 1 2) <ᶠ
       rawMarginSqLoss (qmk 2 1) (qmk (-1) 1) (O1 : QField) ∧
     normMarginSqLoss (qmk 2 1) (qmk (-1) 1) (qmk 2 1) (qmk 3 1) (O1 : QField) =
       normMarginSqLoss (qmk 2 1) (qmk (-1) 1) (qmk 2 1) (qmk 3 1) (qmk 1 2)) := by
  intro aF aR bF bR lam c kappa wF_asym wR beta_asym wF_sym wR_sym beta_sym
  have h1 := theorem15b_asymmetric_huber_vs_symmetric_invariance
    aF aR bF bR lam c kappa (O1 : QField)
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_eq (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
  have h2 := theorem15b_flipped_margin_collapse_vs_scale_invariance
    (qmk 2 1) (qmk (-1) 1) (qmk 2 1) (qmk 3 1) (qmk 1 2) (O1 : QField)
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
  have hba_eq : beta_asym = qmk 7 8 := by
    have hs := h1.1
    have hrhs : (c *ᶠ (aF *ᶠ (bF -ᶠ O1))) /ᶠ (wF_asym +ᶠ wR) = qmk (-1) 8 :=
      q_eq (by decide)
    rw [hrhs] at hs
    have hadd := congrArg (· +ᶠ (O1 : QField)) hs
    rw [sub_add_cancel] at hadd
    exact hadd.trans (q_eq (by decide))
  exact ⟨⟨h1.2.1.2, hba_eq, h1.2.2.2.1⟩, ⟨h2.2.1.2, h2.2.2.2.2⟩⟩

theorem witness15c_pythagoras_and_nope_qfield :
    let ps : List (QField × QField) :=
      [(qmk 1 1, qmk 0 1), (qmk 3 1, qmk 2 1), (qmk 2 1, qmk 0 1), (qmk 6 1, qmk 2 1)]
    let mu_w := qmk 3 1
    let mu_wh := qmk 1 1
    (sumSqDiff ps = fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) +ᶠ sumFluctSq mu_w mu_wh ps ∧
     qmk 16 1 ≤ᶠ sumSqDiff ps) ∧
    (nopeExcess (qmk 1 1) (qmk 2 1) (qmk 10 1) <ᶠ nopeExcess (qmk 4 1) (qmk 2 1) (qmk 10 1) ∧
     nopeAttnMass (qmk 1 1) (qmk 2 1) (qmk 10 1) <ᶠ nopeAttnMass (qmk 4 1) (qmk 2 1) (qmk 10 1)) := by
  intro ps mu_w mu_wh
  have hpyth := theorem15c_dc_bias_pythagoras ps mu_w mu_wh
    (q_eq (by decide)) (q_eq (by decide))
  have hdc_eq : fnat ps.length *ᶠ ((mu_w -ᶠ mu_wh) *ᶠ (mu_w -ᶠ mu_wh)) = qmk 16 1 :=
    q_eq (by decide)
  have hge16 : qmk 16 1 ≤ᶠ sumSqDiff ps := by rw [← hdc_eq]; exact hpyth.2.1
  have hnope := theorem15c_nope_repeated_key_amplification
    (qmk 1 1) (qmk 1 1) (qmk 4 1) (qmk 2 1) (qmk 10 1)
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
    (q_lt (by decide))
  exact ⟨⟨hpyth.1, hge16⟩, ⟨hnope.2.2.2.mpr (q_lt (by decide)), hnope.2.1.2⟩⟩

theorem witness15d_attractor_trap_qfield :
    let p := qmk 17 20
    let delta := qmk 3 50
    fnat 20 *ᶠ (fpow p 19 *ᶠ delta) <ᶠ fpow (p +ᶠ delta) 20 -ᶠ fpow p 20 ∧
    fpow (p +ᶠ delta) 20 ≤ᶠ (O1 : QField) := by
  intro p delta
  have h := theorem15d_attractor_trap_amplification p delta
    (q_lt (by decide)) (q_lt (by decide))
  have hprob := h.2 (q_le (by decide)) 20 (by decide)
  exact ⟨h.1 20 (by decide), hprob.1.2.2⟩

theorem witness15e_unsloth_mmlu_censoring_qfield :
    let n_obs := qmk 576 1
    let n_miss := qmk 24 1
    let y_obs := qmk 513 576
    let y_miss := qmk 16 24
    let y_all := pooledMean n_obs n_miss y_obs y_miss
    y_all <ᶠ y_obs ∧ y_obs -ᶠ y_all = qmk 43 4800 := by
  intro n_obs n_miss y_obs y_miss y_all
  have h := theorem15e_censored_straggler_survivorship_bias n_obs n_miss y_obs y_miss
    (q_lt (by decide)) (q_lt (by decide))
  have hlt : y_all <ᶠ y_obs := h.2.2.mpr (q_lt (by decide))
  have hbias : y_obs -ᶠ y_all = qmk 43 4800 := by
    rw [h.1]
    exact q_eq (by decide)
  exact ⟨hlt, hbias⟩

end QFieldWitnesses

-- =========================================================================
-- THEOREM 15g: Concrete Empirical & Rational Witnesses (0 Axioms via decide)
-- =========================================================================

theorem theorem15g_concrete_empirical_witnesses :
    -- (1) T15a E19 Harmony Code RMSNorm bypass (beta_top10 = 0.9610):
    --     a = 961^2 = 923521, b = 76479 > 0, a + b = 1000000, a/(a+b) < 1
    ((961 : Int) * 961 = 923521 ∧
     (923521 : Int) + 76479 = 1000000 ∧
     (0 : Int) < 76479 ∧
     (923521 : Int) < 1000000) ∧
    -- (2) T15b (i) Asymmetric pure-FKL Huber shrinkage (beta_asym* = 7/8 < 1) vs symmetric (1)
    --     and (ii) Flipped-token margin collapse (h_raw(1/2) = 25/4 < 36/4 = h_raw(1)):
    ((1 : Int) * 3 * (3 - 2) * 2 = 1 * 2 * (3 - 2) * 3 ∧
     (7 : Int) < 8 ∧
     (25 : Int) < 36 ∧ (36 : Int) - 25 = 11) ∧
    -- (3) T15c (i) DC-Bias Pythagoras (16 + 6 = 22 >= 16)
    --     and (ii) NoPE amplification vs saturation regimes (Z = 10, r = 2):
    --     r * 1 * 4 = 8 < 100 = Z^2 (amplifies) vs r * 5 * 15 = 150 > 100 = Z^2 (saturates):
    ((16 : Int) + 6 = 22 ∧
     (2 : Int) * 1 * 4 < 10 * 10 ∧
     (10 : Int) * 10 < 2 * 5 * 15) ∧
    -- (4) T15d K=20 Autoregressive Attractor Trap (p = 85/100, delta = 6/100, p + delta = 91/100):
    --     superlinear gap (91/100)^20 - (85/100)^20 > 2 * (20 * (85/100)^19 * (6/100)) > linear!
    ((85 : Int) + 6 ≤ 100 ∧
     (20 : Int) * 6 * (85 ^ 19) < (91 ^ 20) - (85 ^ 20) ∧
     2 * ((20 : Int) * 6 * (85 ^ 19)) < (91 ^ 20) - (85 ^ 20)) ∧
    -- (5) T15e Unsloth MMLU Censored Straggler Survivorship Bias:
    --     n_obs = 576, n_miss = 24, y_obs = 513/576, y_miss = 16/24 =>
    --     y_all = 529/600, bias = 43/4800 in (+0.008958, +0.008959) > 0:
    ((576 : Int) + 24 = 600 ∧
     (513 : Int) + 16 = 529 ∧
     (513 : Int) * 600 - 529 * 576 = 3096 ∧
     (3096 : Int) * 4800 = 43 * (576 * 600) ∧
     (8958 : Int) * 4800 < 43 * 1000000 ∧
     (43 : Int) * 1000000 < 8959 * 4800) := by
  decide

#print axioms theorem15a_rmsnorm_directional_contraction_bypass
#print axioms theorem15b_asymmetric_huber_vs_symmetric_invariance
#print axioms theorem15b_flipped_margin_collapse_vs_scale_invariance
#print axioms theorem15c_dc_bias_pythagoras
#print axioms theorem15c_empirical_mean_pythagoras
#print axioms theorem15c_nope_repeated_key_amplification
#print axioms theorem15d_attractor_trap_amplification
#print axioms theorem15e_censored_straggler_survivorship_bias
#print axioms theorem15f_qfield_nonvacuity
#print axioms witness15a_harmony_code_qfield
#print axioms witness15b_huber_and_margin_qfield
#print axioms witness15c_pythagoras_and_nope_qfield
#print axioms witness15d_attractor_trap_qfield
#print axioms witness15e_unsloth_mmlu_censoring_qfield
#print axioms theorem15g_concrete_empirical_witnesses

end Pillar15
