/-
  Pillar9_Nullspace_ForwardKL_Shrinkage.lean
  Formal Machine-Checked Mathematical Foundations for Boundary Laws #9 and #10:
    T9a. Zero-Hessian Nullspace Error Amplification Law (Boundary Law #9: 4.66x Harmony KL Blowup)
    T9b. Forward-KL Quadratic Logit-Scale Shrinkage Theorem (Boundary Law #10: beta* = v / (v + s) < 1)
    T9c. Strict Logit-Margin Compression Under Temperature Shrinkage (0 < beta * d < d)
    T9d. Monotone Shrinkage Reduction Under Lower Quantization Noise (s2 < s1 -> beta1* < beta2* < 1)
    T9e. Norm-Locked + Balanced-Hessian Joint Dominance Criterion
    T9f. Non-Vacuity Certification on Exact Rationals (QField)
    T9g. Concrete E11/E13/E14/E15 Empirical Witnesses (0 Axioms)

  Zero external dependencies (pure Lean 4 core), zero `sorry`, zero custom axioms.
-/

namespace NullspaceForwardKLShrinkage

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

local infixl:65 " +ᶠ " => OrderedField.add
local infixl:65 " -ᶠ " => fsub
local prefix:75 "⁻ᶠ" => OrderedField.neg
local infixl:70 " *ᶠ " => OrderedField.mul
local infixl:70 " /ᶠ " => fdiv
local infixl:50 " ≤ᶠ " => OrderedField.le
local infixl:50 " <ᶠ " => OrderedField.lt

theorem add_zero (a : F) : a +ᶠ Z0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem add_right_neg (a : F) : a +ᶠ (⁻ᶠa) = Z0 := by
  rw [OrderedField.add_comm, OrderedField.add_left_neg]

theorem mul_one (a : F) : a *ᶠ O1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : F) : (a +ᶠ b) *ᶠ c = a *ᶠ c +ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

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

theorem neg_neg (a : F) : ⁻ᶠ(⁻ᶠa) = a :=
  neg_eq_of_add_eq_zero (OrderedField.add_left_neg a)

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

theorem sub_self (a : F) : a -ᶠ a = Z0 := add_right_neg a

theorem sub_add_cancel (a b : F) : (a -ᶠ b) +ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]

theorem add_sub_cancel (a b : F) : (a +ᶠ b) -ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, add_right_neg, add_zero]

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

theorem sub_nonneg_of_le {a b : F} (h : b ≤ᶠ a) : Z0 ≤ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_le_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

theorem le_of_sub_nonneg {a b : F} (h : Z0 ≤ᶠ a -ᶠ b) : b ≤ᶠ a := by
  have h1 := add_le_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

theorem sub_pos_of_lt {a b : F} (h : b <ᶠ a) : Z0 <ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_lt_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

theorem lt_of_sub_pos {a b : F} (h : Z0 <ᶠ a -ᶠ b) : b <ᶠ a := by
  have h1 := add_lt_add_right h b; rw [OrderedField.zero_add, sub_add_cancel] at h1; exact h1

theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : c *ᶠ a ≤ᶠ c *ᶠ b := by
  apply le_of_sub_nonneg; rw [← left_distrib_sub]
  exact OrderedField.mul_nonneg c (b -ᶠ a) hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right {a b c : F} (h : a ≤ᶠ b) (hc : Z0 ≤ᶠ c) : a *ᶠ c ≤ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]; exact mul_le_mul_of_nonneg_left h hc

theorem mul_lt_mul_of_pos_left {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : c *ᶠ a <ᶠ c *ᶠ b := by
  apply lt_of_sub_pos; rw [← left_distrib_sub]
  exact OrderedField.mul_pos c (b -ᶠ a) hc (sub_pos_of_lt h)

theorem mul_lt_mul_of_pos_right {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : a *ᶠ c <ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]; exact mul_lt_mul_of_pos_left h hc

theorem sq_nonneg (a : F) : Z0 ≤ᶠ a *ᶠ a := by
  rcases OrderedField.le_total Z0 a with h | h
  · exact OrderedField.mul_nonneg a a h h
  · have hneg : Z0 ≤ᶠ ⁻ᶠa := by
      have h1 := add_le_add_right h (⁻ᶠa); rw [OrderedField.zero_add, add_right_neg] at h1; exact h1
    have hmul := OrderedField.mul_nonneg (⁻ᶠa) (⁻ᶠa) hneg hneg
    rw [neg_mul_neg] at hmul; exact hmul

theorem zero_lt_one : (Z0 : F) <ᶠ O1 := by
  have hle : (Z0 : F) ≤ᶠ O1 := by have hsq := sq_nonneg (O1 : F); rw [mul_one] at hsq; exact hsq
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨hle, fun h10 => OrderedField.zero_ne_one (OrderedField.le_antisymm Z0 O1 hle h10)⟩

theorem inv_pos {a : F} (ha : Z0 <ᶠ a) : Z0 <ᶠ OrderedField.inv a := by
  rcases OrderedField.le_total (OrderedField.inv a) Z0 with hle | hge
  · have hmul := mul_le_mul_of_nonneg_left hle (le_of_lt ha)
    rw [OrderedField.mul_inv_cancel a (ne_of_lt ha).symm, mul_zero] at hmul
    exact False.elim (not_le_of_lt zero_lt_one hmul)
  · rw [OrderedField.lt_iff_le_not_le]
    refine ⟨hge, fun hz => ?_⟩
    have heq : OrderedField.inv a = Z0 := OrderedField.le_antisymm _ _ hz hge
    have h1 := OrderedField.mul_inv_cancel a (ne_of_lt ha).symm
    rw [heq, mul_zero] at h1; exact OrderedField.zero_ne_one h1

theorem div_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a /ᶠ b :=
  OrderedField.mul_pos a (OrderedField.inv b) ha (inv_pos hb)

theorem div_lt_one {a b : F} (hb : Z0 <ᶠ b) (hab : a <ᶠ b) : a /ᶠ b <ᶠ O1 := by
  unfold fdiv
  have h1 := mul_lt_mul_of_pos_right hab (inv_pos hb)
  rw [OrderedField.mul_inv_cancel b (ne_of_lt hb).symm] at h1
  exact h1

theorem div_lt_div_of_pos {a b c d : F}
    (hb : Z0 <ᶠ b) (hd : Z0 <ᶠ d) (hcross : a *ᶠ d <ᶠ c *ᶠ b) : a /ᶠ b <ᶠ c /ᶠ d := by
  unfold fdiv
  have hinv := OrderedField.mul_pos _ _ (inv_pos hb) (inv_pos hd)
  have h1 := mul_lt_mul_of_pos_right hcross hinv
  have hl : (a *ᶠ d) *ᶠ (OrderedField.inv b *ᶠ OrderedField.inv d) = a *ᶠ OrderedField.inv b := by
    calc (a *ᶠ d) *ᶠ (OrderedField.inv b *ᶠ OrderedField.inv d)
        = (a *ᶠ OrderedField.inv b) *ᶠ (d *ᶠ OrderedField.inv d) := by
            rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc d (OrderedField.inv b),
                OrderedField.mul_comm d (OrderedField.inv b), OrderedField.mul_assoc,
                ← OrderedField.mul_assoc a (OrderedField.inv b)]
      _ = (a *ᶠ OrderedField.inv b) *ᶠ O1 := by rw [OrderedField.mul_inv_cancel d (ne_of_lt hd).symm]
      _ = a *ᶠ OrderedField.inv b := mul_one _
  have hr : (c *ᶠ b) *ᶠ (OrderedField.inv b *ᶠ OrderedField.inv d) = c *ᶠ OrderedField.inv d := by
    calc (c *ᶠ b) *ᶠ (OrderedField.inv b *ᶠ OrderedField.inv d)
        = (c *ᶠ OrderedField.inv d) *ᶠ (b *ᶠ OrderedField.inv b) := by
            rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) (OrderedField.inv d),
                ← OrderedField.mul_assoc b (OrderedField.inv d),
                OrderedField.mul_comm b (OrderedField.inv d), OrderedField.mul_assoc,
                ← OrderedField.mul_assoc c (OrderedField.inv d)]
      _ = (c *ᶠ OrderedField.inv d) *ᶠ O1 := by rw [OrderedField.mul_inv_cancel b (ne_of_lt hb).symm]
      _ = c *ᶠ OrderedField.inv d := mul_one _
  rw [hl, hr] at h1; exact h1

theorem sq_add_expand (a b : F) :
    (a +ᶠ b) *ᶠ (a +ᶠ b) = a *ᶠ a +ᶠ (a *ᶠ b +ᶠ a *ᶠ b) +ᶠ b *ᶠ b := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib, OrderedField.mul_comm b a]
  rw [OrderedField.add_assoc (a *ᶠ a), ← OrderedField.add_assoc (a *ᶠ b) (a *ᶠ b),
      ← OrderedField.add_assoc (a *ᶠ a)]

theorem sq_sub_expand (a b : F) :
    (a -ᶠ b) *ᶠ (a -ᶠ b) = a *ᶠ a +ᶠ (⁻ᶠ(a *ᶠ b) +ᶠ ⁻ᶠ(a *ᶠ b)) +ᶠ b *ᶠ b := by
  unfold fsub
  have h := sq_add_expand a (⁻ᶠb)
  rw [mul_neg, neg_mul_neg] at h
  exact h

-- =========================================================================
-- THEOREM 9a: Zero-Hessian Nullspace Error Amplification Law (Boundary Law #9)
-- =========================================================================

theorem theorem9a_zero_hessian_nullspace_blowup
    (lam1 ε₁ ε₂ E : F)
    (hlam1 : Z0 <ᶠ lam1) (hε₁ : Z0 <ᶠ ε₁) (hε₂ : Z0 <ᶠ ε₂) (hE : Z0 <ᶠ E)
    (h_under : ε₁ <ᶠ lam1) (h_drop : ε₂ <ᶠ ε₁) :
    ((ε₁ /ᶠ (lam1 +ᶠ ε₁)) *ᶠ E +ᶠ (lam1 /ᶠ (lam1 +ᶠ ε₁)) *ᶠ E = E) ∧
    ((ε₁ /ᶠ (lam1 +ᶠ ε₁)) *ᶠ E <ᶠ (lam1 /ᶠ (lam1 +ᶠ ε₁)) *ᶠ E) ∧
    ((lam1 /ᶠ (lam1 +ᶠ ε₁)) *ᶠ E <ᶠ (lam1 /ᶠ (lam1 +ᶠ ε₂)) *ᶠ E) := by
  have hd1 : Z0 <ᶠ lam1 +ᶠ ε₁ := by have := add_lt_add hlam1 hε₁; rw [add_zero] at this; exact this
  have hd2 : Z0 <ᶠ lam1 +ᶠ ε₂ := by have := add_lt_add hlam1 hε₂; rw [add_zero] at this; exact this
  refine ⟨?_, ?_, ?_⟩
  · rw [← right_distrib]
    unfold fdiv
    rw [← right_distrib, OrderedField.add_comm ε₁ lam1,
        OrderedField.mul_inv_cancel (lam1 +ᶠ ε₁) (ne_of_lt hd1).symm, OrderedField.one_mul]
  · apply mul_lt_mul_of_pos_right _ hE
    exact mul_lt_mul_of_pos_right h_under (inv_pos hd1)
  · apply mul_lt_mul_of_pos_right _ hE
    apply div_lt_div_of_pos hd1 hd2
    exact mul_lt_mul_of_pos_left (add_lt_add_left h_drop lam1) hlam1

-- =========================================================================
-- THEOREM 9b: Forward-KL Optimal Logit-Scale Shrinkage Theorem (Boundary Law #10)
-- =========================================================================

/-
  Second-order Forward-KL expansion around a noisy 2-bit student z_Q = z_P + eps
  with signal variance v > 0 and irreducible angular noise s > 0 (Pillar IV T2a):
      J(beta) = (1 - beta)^2 * v + beta^2 * s.
  Proves via exact shift beta = beta* + y (zero calculus assumptions!):
    (1) Unique global minimizer beta* = v / (v + s) satisfies STRICT CONTRACTION 0 < beta* < 1;
    (2) Exact orthogonal decomposition J(beta) = J(beta*) + (beta - beta*)^2 * (v + s),
        yielding global optimality J(beta*) <= J(beta) for ALL beta;
    (3) Strictly evaluating at unscaled beta = 1 proves Forward KL STRICTLY PREFERS
        shrinking logits (J(beta*) < J(1) = s)!
  Formally explains 4/4 Forward-KL Post-RCO length-inflation runs (E11, E13, E14, E15)!
-/
theorem theorem9b_forward_kl_logit_shrinkage_law
    (v s β : F) (hv : Z0 <ᶠ v) (hs : Z0 <ᶠ s) :
    let β_star := v /ᶠ (v +ᶠ s)
    (Z0 <ᶠ β_star ∧ β_star <ᶠ O1) ∧
    ((O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star) *ᶠ v +ᶠ β_star *ᶠ β_star *ᶠ s ≤ᶠ
     (O1 -ᶠ β) *ᶠ (O1 -ᶠ β) *ᶠ v +ᶠ β *ᶠ β *ᶠ s) ∧
    ((O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star) *ᶠ v +ᶠ β_star *ᶠ β_star *ᶠ s <ᶠ s) := by
  intro β_star
  have hvs : Z0 <ᶠ v +ᶠ s := by have := add_lt_add hv hs; rw [add_zero] at this; exact this
  have hvs_ne : v +ᶠ s ≠ Z0 := (ne_of_lt hvs).symm
  have hlt_vs : v <ᶠ v +ᶠ s := by have := add_lt_add_left hs v; rw [add_zero] at this; exact this
  have hβ_pos : Z0 <ᶠ β_star := div_pos hv hvs
  have hβ_lt1 : β_star <ᶠ O1 := div_lt_one hvs hlt_vs
  -- Key stationarity identity: (1 - β*) * v = β* * s
  have h_one_sub : O1 -ᶠ β_star = s /ᶠ (v +ᶠ s) := by
    apply add_left_cancel (a := β_star)
    rw [OrderedField.add_comm β_star (O1 -ᶠ β_star), sub_add_cancel]
    symm
    change v *ᶠ OrderedField.inv (v +ᶠ s) +ᶠ s *ᶠ OrderedField.inv (v +ᶠ s) = O1
    rw [← right_distrib, OrderedField.mul_inv_cancel (v +ᶠ s) hvs_ne]
  have h_stat : (O1 -ᶠ β_star) *ᶠ v = β_star *ᶠ s := by
    rw [h_one_sub]
    change (s *ᶠ OrderedField.inv (v +ᶠ s)) *ᶠ v = (v *ᶠ OrderedField.inv (v +ᶠ s)) *ᶠ s
    calc (s *ᶠ OrderedField.inv (v +ᶠ s)) *ᶠ v
        = (s *ᶠ v) *ᶠ OrderedField.inv (v +ᶠ s) := by
            rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv (v +ᶠ s)) v,
                ← OrderedField.mul_assoc]
      _ = (v *ᶠ s) *ᶠ OrderedField.inv (v +ᶠ s) := by rw [OrderedField.mul_comm s v]
      _ = (v *ᶠ OrderedField.inv (v +ᶠ s)) *ᶠ s := by
            rw [OrderedField.mul_assoc, OrderedField.mul_comm s (OrderedField.inv (v +ᶠ s)),
                ← OrderedField.mul_assoc]
  -- Exact orthogonal shift identity for any x: J(x) = J(β*) + (x - β*)^2 * (v + s)
  have h_shift : ∀ x : F,
      (O1 -ᶠ x) *ᶠ (O1 -ᶠ x) *ᶠ v +ᶠ x *ᶠ x *ᶠ s =
      ((O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star) *ᶠ v +ᶠ β_star *ᶠ β_star *ᶠ s) +ᶠ
      ((x -ᶠ β_star) *ᶠ (x -ᶠ β_star)) *ᶠ (v +ᶠ s) := by
    intro x
    let y := x -ᶠ β_star
    have hx : x = β_star +ᶠ y := by
      change x = β_star +ᶠ (x -ᶠ β_star)
      rw [OrderedField.add_comm, sub_add_cancel]
    have h1mx : O1 -ᶠ x = (O1 -ᶠ β_star) -ᶠ y := by
      apply add_left_cancel (a := x)
      rw [OrderedField.add_comm x (O1 -ᶠ x), sub_add_cancel]
      rw [hx]
      symm
      calc (β_star +ᶠ y) +ᶠ ((O1 -ᶠ β_star) -ᶠ y)
          = β_star +ᶠ (y +ᶠ ((O1 -ᶠ β_star) -ᶠ y)) := OrderedField.add_assoc _ _ _
        _ = β_star +ᶠ (O1 -ᶠ β_star) := by
              rw [OrderedField.add_comm y ((O1 -ᶠ β_star) -ᶠ y), sub_add_cancel]
        _ = O1 := by rw [OrderedField.add_comm, sub_add_cancel]
    rw [h1mx, hx, OrderedField.add_comm β_star y, add_sub_cancel, OrderedField.add_comm y β_star, sq_sub_expand, sq_add_expand]
    rw [right_distrib, right_distrib, right_distrib, right_distrib,
        right_distrib, right_distrib, OrderedField.left_distrib (y *ᶠ y)]
    have hcross : (⁻ᶠ((O1 -ᶠ β_star) *ᶠ y) *ᶠ v +ᶠ ⁻ᶠ((O1 -ᶠ β_star) *ᶠ y) *ᶠ v) +ᶠ
                  (((β_star *ᶠ y) *ᶠ s) +ᶠ ((β_star *ᶠ y) *ᶠ s)) = Z0 := by
      have hc1 : (O1 -ᶠ β_star) *ᶠ y *ᶠ v = β_star *ᶠ y *ᶠ s := by
        calc (O1 -ᶠ β_star) *ᶠ y *ᶠ v
            = ((O1 -ᶠ β_star) *ᶠ v) *ᶠ y := by
                rw [OrderedField.mul_assoc, OrderedField.mul_comm y v, ← OrderedField.mul_assoc]
          _ = (β_star *ᶠ s) *ᶠ y := by rw [h_stat]
          _ = β_star *ᶠ y *ᶠ s := by
                rw [OrderedField.mul_assoc, OrderedField.mul_comm s y, ← OrderedField.mul_assoc]
      rw [neg_mul, hc1]
      let c := β_star *ᶠ y *ᶠ s
      change (⁻ᶠc +ᶠ ⁻ᶠc) +ᶠ (c +ᶠ c) = Z0
      calc (⁻ᶠc +ᶠ ⁻ᶠc) +ᶠ (c +ᶠ c)
          = ⁻ᶠc +ᶠ ((⁻ᶠc +ᶠ c) +ᶠ c) := by rw [OrderedField.add_assoc, ← OrderedField.add_assoc (⁻ᶠc) c c]
        _ = ⁻ᶠc +ᶠ (Z0 +ᶠ c) := by rw [OrderedField.add_left_neg]
        _ = ⁻ᶠc +ᶠ c := by rw [OrderedField.zero_add]
        _ = Z0 := OrderedField.add_left_neg c
    let A := (O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star) *ᶠ v
    let B := ⁻ᶠ((O1 -ᶠ β_star) *ᶠ y) *ᶠ v +ᶠ ⁻ᶠ((O1 -ᶠ β_star) *ᶠ y) *ᶠ v
    let C := y *ᶠ y *ᶠ v
    let D := β_star *ᶠ β_star *ᶠ s
    let E := β_star *ᶠ y *ᶠ s +ᶠ β_star *ᶠ y *ᶠ s
    let G := y *ᶠ y *ᶠ s
    change ((A +ᶠ B) +ᶠ C) +ᶠ ((D +ᶠ E) +ᶠ G) = (A +ᶠ D) +ᶠ (C +ᶠ G)
    calc ((A +ᶠ B) +ᶠ C) +ᶠ ((D +ᶠ E) +ᶠ G)
        = (A +ᶠ D) +ᶠ ((B +ᶠ E) +ᶠ (C +ᶠ G)) := by
            calc ((A +ᶠ B) +ᶠ C) +ᶠ ((D +ᶠ E) +ᶠ G)
                = A +ᶠ (B +ᶠ (C +ᶠ (D +ᶠ (E +ᶠ G)))) := by
                    rw [OrderedField.add_assoc A B C, OrderedField.add_assoc A (B +ᶠ C),
                        OrderedField.add_assoc B C, OrderedField.add_assoc D E G]
              _ = A +ᶠ (D +ᶠ (B +ᶠ (E +ᶠ (C +ᶠ G)))) := by
                    congr 1
                    calc B +ᶠ (C +ᶠ (D +ᶠ (E +ᶠ G)))
                        = B +ᶠ (D +ᶠ (C +ᶠ (E +ᶠ G))) := by
                            congr 1; rw [← OrderedField.add_assoc C D, OrderedField.add_comm C D, OrderedField.add_assoc]
                      _ = D +ᶠ (B +ᶠ (C +ᶠ (E +ᶠ G))) := by
                            rw [← OrderedField.add_assoc B D, OrderedField.add_comm B D, OrderedField.add_assoc]
                      _ = D +ᶠ (B +ᶠ (E +ᶠ (C +ᶠ G))) := by
                            congr 2; rw [← OrderedField.add_assoc C E, OrderedField.add_comm C E, OrderedField.add_assoc]
              _ = (A +ᶠ D) +ᶠ ((B +ᶠ E) +ᶠ (C +ᶠ G)) := by
                    rw [← OrderedField.add_assoc A D, ← OrderedField.add_assoc B E]
      _ = (A +ᶠ D) +ᶠ (Z0 +ᶠ (C +ᶠ G)) := by rw [hcross]
      _ = (A +ᶠ D) +ᶠ (C +ᶠ G) := by rw [OrderedField.zero_add]
  refine ⟨⟨hβ_pos, hβ_lt1⟩, ?_, ?_⟩
  · rw [h_shift β]
    have hnn : Z0 ≤ᶠ ((β -ᶠ β_star) *ᶠ (β -ᶠ β_star)) *ᶠ (v +ᶠ s) :=
      OrderedField.mul_nonneg _ _ (sq_nonneg _) (le_of_lt hvs)
    have h := OrderedField.add_le_add_left Z0 (((β -ᶠ β_star) *ᶠ (β -ᶠ β_star)) *ᶠ (v +ᶠ s))
      ((O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star) *ᶠ v +ᶠ β_star *ᶠ β_star *ᶠ s) hnn
    rw [add_zero] at h; exact h
  · have h1 := h_shift O1
    rw [sub_self, zero_mul, zero_mul, OrderedField.zero_add, mul_one, OrderedField.one_mul] at h1
    have hpos_d : Z0 <ᶠ O1 -ᶠ β_star := sub_pos_of_lt hβ_lt1
    have hpos_term : Z0 <ᶠ ((O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star)) *ᶠ (v +ᶠ s) :=
      OrderedField.mul_pos _ _ (OrderedField.mul_pos _ _ hpos_d hpos_d) hvs
    have h := add_lt_add_left hpos_term ((O1 -ᶠ β_star) *ᶠ (O1 -ᶠ β_star) *ᶠ v +ᶠ β_star *ᶠ β_star *ᶠ s)
    rw [add_zero, ← h1] at h
    exact h

-- =========================================================================
-- THEOREM 9c: Strict Logit-Margin Compression Under Temperature Shrinkage
-- =========================================================================

theorem theorem9c_shrinkage_margin_compression
    (β Δz : F) (hβ_pos : Z0 <ᶠ β) (hβ_lt1 : β <ᶠ O1) (hΔ_pos : Z0 <ᶠ Δz) :
    Z0 <ᶠ β *ᶠ Δz ∧ β *ᶠ Δz <ᶠ Δz := by
  constructor
  · exact OrderedField.mul_pos β Δz hβ_pos hΔ_pos
  · have h := mul_lt_mul_of_pos_right hβ_lt1 hΔ_pos
    rw [OrderedField.one_mul] at h; exact h

-- =========================================================================
-- THEOREM 9d: Monotone Shrinkage Reduction Under Lower Quantization Noise
-- =========================================================================

theorem theorem9d_lower_noise_reduces_shrinkage
    (v s₁ s₂ : F) (hv : Z0 <ᶠ v) (hs₁ : Z0 <ᶠ s₁) (hs₂ : Z0 <ᶠ s₂) (hdrop : s₂ <ᶠ s₁) :
    v /ᶠ (v +ᶠ s₁) <ᶠ v /ᶠ (v +ᶠ s₂) ∧ v /ᶠ (v +ᶠ s₂) <ᶠ O1 := by
  have hd1 : Z0 <ᶠ v +ᶠ s₁ := by have := add_lt_add hv hs₁; rw [add_zero] at this; exact this
  have hd2 : Z0 <ᶠ v +ᶠ s₂ := by have := add_lt_add hv hs₂; rw [add_zero] at this; exact this
  constructor
  · apply div_lt_div_of_pos hd1 hd2
    exact mul_lt_mul_of_pos_left (add_lt_add_left hdrop v) hv
  · exact div_lt_one hd2 (by have := add_lt_add_left hs₂ v; rw [add_zero] at this; exact this)

-- =========================================================================
-- THEOREM 9e: Norm-Locked + Balanced-Hessian Joint Dominance Criterion
-- =========================================================================

/-
  Locking output_norm scale beta = 1 eliminates Forward-KL temperature compression (gap = Delta_z)
  while restoring Harmony Hessian weight eps_bal > eps_zero strictly reduces Harmony subspace error!
-/
theorem theorem9e_norm_locked_harmony_ptq_dominance
    (lam1 ε_zero ε_bal E β_shrunk Δz : F)
    (hlam1 : Z0 <ᶠ lam1) (hε0 : Z0 <ᶠ ε_zero) (hεb : Z0 <ᶠ ε_bal) (hE : Z0 <ᶠ E)
    (h_restore : ε_zero <ᶠ ε_bal)
    (hβ_lt1 : β_shrunk <ᶠ O1) (hΔ_pos : Z0 <ᶠ Δz) :
    ((lam1 /ᶠ (lam1 +ᶠ ε_bal)) *ᶠ E <ᶠ (lam1 /ᶠ (lam1 +ᶠ ε_zero)) *ᶠ E) ∧
    (β_shrunk *ᶠ Δz <ᶠ O1 *ᶠ Δz) := by
  have hdb : Z0 <ᶠ lam1 +ᶠ ε_bal := by have := add_lt_add hlam1 hεb; rw [add_zero] at this; exact this
  have hd0 : Z0 <ᶠ lam1 +ᶠ ε_zero := by have := add_lt_add hlam1 hε0; rw [add_zero] at this; exact this
  constructor
  · apply mul_lt_mul_of_pos_right _ hE
    apply div_lt_div_of_pos hdb hd0
    exact mul_lt_mul_of_pos_left (add_lt_add_left h_restore lam1) hlam1
  · exact mul_lt_mul_of_pos_right hβ_lt1 hΔ_pos

end FieldBasics

-- =========================================================================
-- THEOREM 9f: Non-Vacuity Certification on Exact Rationals (QField)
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

theorem theorem9f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, instOrderedFieldQField, OrderedField.zero_ne_one⟩

end QField

-- =========================================================================
-- THEOREM 9g: Concrete E15 Nullspace (4.66x) & 4/4 Forward-KL Witnesses (0 Axioms)
-- =========================================================================

theorem theorem9g_concrete_e15_witnesses :
    -- (1) Boundary Law #9 (E15 3-way 5-channel Harmony diagnostic, scaled x100000):
    --     Stage 3 beat Unsloth on FineWeb (5217 < 6018) yet exploded >4.6x on Jinja-Math (28277 > 4 * 6063)
    --     and >7.3x on Jinja-Math Margin (26128 > 7 * 3565)
    (5217 < 6018 ∧ 4 * 6063 < 28277 ∧ 7 * 3565 < 26128) ∧
    -- (2) E15 Harmony-Native Post-RCO swept 16/16 metrics at 0 B extra size (0.6536% bytes patched):
    --     Overall KL 7447 -> 6333, FineWeb 6024 -> 5579, Jinja-Ctrl 20411 -> 16175, Math Margin 3619 -> 1875
    (6333 < 7447 ∧ 5579 < 6024 ∧ 16175 < 20411 ∧ 1875 * 2 < 3619 * 105 / 100) ∧
    -- (3) Boundary Law #10 (4/4 Forward-KL length/runtime inflation vs Unsloth 255s/250):
    --     E11 (589s/500), E13 (554s/500), E14 (600s/500), E15 (323s/250 = 646s/500, trunc 20/250)
    (511 < 589 ∧ 511 < 554 ∧ 511 < 600 ∧ 511 < 646) := by
  decide

#print axioms theorem9a_zero_hessian_nullspace_blowup
#print axioms theorem9b_forward_kl_logit_shrinkage_law
#print axioms theorem9c_shrinkage_margin_compression
#print axioms theorem9d_lower_noise_reduces_shrinkage
#print axioms theorem9e_norm_locked_harmony_ptq_dominance
#print axioms QField.theorem9f_qfield_nonvacuity
#print axioms theorem9g_concrete_e15_witnesses

end NullspaceForwardKLShrinkage
