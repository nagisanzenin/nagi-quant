/-
  Pillar13_SchurCDQ_DeployedOracle_ZeroLeak.lean
  Formal Verification of Schur-Block Coordinate-Descent Quantization (Schur-CDQ),
  Deployed-Stream Oracle Gating, FFN-Atomic Rollback, and 2D Q4_K Boundary-Face KKT:

    T13a. Exact 2x2 Block-Newton Completion of Squares & Unique Strict Global Optimality
    T13b. Universal Diagonal-Proxy Exact Energy Loss Law (||q_diag - q*||_H^2 = (b^2/(ac)) ||q*||_H^2)
    T13c. Schur-Complement Precision & Conditional Tightness Law (p_1 = (ac - b^2)/c <= a)
    T13d. Deployed-Stream (hv_q) vs Counterfactual (hv_u) Oracle Gating, FFN-Atomic Rollback
          Monotonicity, and Exact Same-QType Byte-Budget Preservation (Delta B = 0)
    T13e. Q4_K 2D Non-Negative Quadratic KKT Boundary-Face Optimality vs Naive Clamping
    T13f. Non-Vacuity Certification on Exact Rationals (QField)
    T13g. Concrete E18c Byte-Budget, File-Type, and Numerical Rational Witnesses (0 Axioms)

  Zero external dependencies (pure Lean 4.37.1 core), zero `sorry`, zero custom axioms.
-/

namespace SchurCDQDeployedOracle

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

theorem sub_self (a : F) : a -ᶠ a = Z0 := add_right_neg a

theorem sub_zero (a : F) : a -ᶠ Z0 = a := by
  unfold fsub; rw [neg_zero, add_zero]

theorem zero_sub (a : F) : Z0 -ᶠ a = ⁻ᶠa := by
  unfold fsub; exact OrderedField.zero_add _

theorem neg_sub (a b : F) : ⁻ᶠ(a -ᶠ b) = b -ᶠ a := by
  unfold fsub; rw [neg_add, neg_neg, OrderedField.add_comm]

theorem sub_eq_zero_iff {a b : F} : a -ᶠ b = Z0 ↔ a = b := by
  constructor
  · intro h
    have h1 := congrArg (· +ᶠ b) h
    rwa [sub_add_cancel, OrderedField.zero_add] at h1
  · intro h; rw [h, sub_self]

theorem sub_ne_zero_of_ne {a b : F} (h : a ≠ b) : a -ᶠ b ≠ Z0 :=
  fun h0 => h (sub_eq_zero_iff.mp h0)

theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

theorem sq_add (x y : F) : (x +ᶠ y) *ᶠ (x +ᶠ y) = x *ᶠ x +ᶠ ftwo *ᶠ (x *ᶠ y) +ᶠ y *ᶠ y := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm y x, ftwo_mul,
      OrderedField.add_assoc (x *ᶠ x), ← OrderedField.add_assoc (x *ᶠ y) (x *ᶠ y),
      ← OrderedField.add_assoc (x *ᶠ x)]

theorem sq_sub (x y : F) : (x -ᶠ y) *ᶠ (x -ᶠ y) = x *ᶠ x -ᶠ ftwo *ᶠ (x *ᶠ y) +ᶠ y *ᶠ y := by
  unfold fsub
  rw [sq_add x (⁻ᶠy), mul_neg, mul_neg, neg_mul_neg]

theorem mul_mul_sq (k z : F) : k *ᶠ (k *ᶠ (z *ᶠ z)) = (k *ᶠ z) *ᶠ (k *ᶠ z) := by
  calc k *ᶠ (k *ᶠ (z *ᶠ z))
      = (k *ᶠ k) *ᶠ (z *ᶠ z) := (OrderedField.mul_assoc k k (z *ᶠ z)).symm
    _ = k *ᶠ ((k *ᶠ z) *ᶠ z) := by rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc k z z]
    _ = k *ᶠ (z *ᶠ (k *ᶠ z)) := by rw [OrderedField.mul_comm (k *ᶠ z) z]
    _ = (k *ᶠ z) *ᶠ (k *ᶠ z) := (OrderedField.mul_assoc k z (k *ᶠ z)).symm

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

theorem add_pos_of_nonneg_of_pos {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a +ᶠ b := by
  rw [OrderedField.add_comm]; exact add_pos_of_pos_of_nonneg hb ha

theorem sub_pos_of_lt {a b : F} (h : b <ᶠ a) : Z0 <ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_lt_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

theorem sub_nonneg_of_le {a b : F} (h : b ≤ᶠ a) : Z0 ≤ᶠ a -ᶠ b := by
  unfold fsub; have h1 := add_le_add_right h (⁻ᶠb); rw [add_right_neg] at h1; exact h1

theorem sub_nonpos_of_le {a b : F} (h : a ≤ᶠ b) : a -ᶠ b ≤ᶠ Z0 := by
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

theorem mul_left_cancel {a b c : F} (ha : a ≠ Z0) (h : a *ᶠ b = a *ᶠ c) : b = c := by
  have h1 := congrArg (OrderedField.inv a *ᶠ ·) h
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      OrderedField.mul_comm (OrderedField.inv a) a,
      OrderedField.mul_inv_cancel a ha, OrderedField.one_mul, OrderedField.one_mul] at h1
  exact h1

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

theorem inv_ne_zero {a : F} (ha : a ≠ Z0) : OrderedField.inv a ≠ Z0 := by
  intro h0
  have h1 := OrderedField.mul_inv_cancel a ha
  rw [h0, mul_zero] at h1
  exact OrderedField.zero_ne_one h1

theorem div_pos {a b : F} (ha : Z0 <ᶠ a) (hb : Z0 <ᶠ b) : Z0 <ᶠ a /ᶠ b :=
  OrderedField.mul_pos a (OrderedField.inv b) ha (inv_pos hb)

theorem div_nonneg {a b : F} (ha : Z0 ≤ᶠ a) (hb : Z0 <ᶠ b) : Z0 ≤ᶠ a /ᶠ b :=
  OrderedField.mul_nonneg a (OrderedField.inv b) ha (le_of_lt (inv_pos hb))

theorem div_mul_cancel {a b : F} (hb : b ≠ Z0) : (a /ᶠ b) *ᶠ b = a := by
  unfold fdiv
  rw [OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv b) b,
      OrderedField.mul_inv_cancel b hb, mul_one]

theorem mul_div_cancel {a b : F} (hb : b ≠ Z0) : b *ᶠ (a /ᶠ b) = a := by
  rw [OrderedField.mul_comm, div_mul_cancel hb]

theorem div_self {a : F} (ha : a ≠ Z0) : a /ᶠ a = O1 := OrderedField.mul_inv_cancel a ha

theorem div_add_div_same (a b c : F) : a /ᶠ c +ᶠ b /ᶠ c = (a +ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib a b (OrderedField.inv c)).symm

theorem div_sub_div_same (a b c : F) : a /ᶠ c -ᶠ b /ᶠ c = (a -ᶠ b) /ᶠ c := by
  unfold fdiv; exact (right_distrib_sub a b (OrderedField.inv c)).symm

theorem one_div_div {c d : F} (hc : c ≠ Z0) (hd : d ≠ Z0) : O1 /ᶠ (c /ᶠ d) = d /ᶠ c := by
  have hcd : c /ᶠ d ≠ Z0 := mul_ne_zero hc (inv_ne_zero hd)
  apply mul_left_cancel hcd
  rw [mul_div_cancel hcd]
  symm
  calc (c /ᶠ d) *ᶠ (d /ᶠ c)
      = ((c /ᶠ d) *ᶠ d) *ᶠ OrderedField.inv c := (OrderedField.mul_assoc _ _ _).symm
    _ = c *ᶠ OrderedField.inv c := by rw [div_mul_cancel hd]
    _ = O1 := OrderedField.mul_inv_cancel c hc

theorem div_lt_one_of_lt {a b : F} (hb : Z0 <ᶠ b) (hab : a <ᶠ b) : a /ᶠ b <ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_lt_mul_of_pos_right hab (inv_pos hb)
  rwa [OrderedField.mul_inv_cancel b hbn] at h

-- =========================================================================
-- CORE 2x2 SPD QUADRATIC FORM & SCHUR DECOMPOSITION PRIMITIVES
-- =========================================================================

def quadForm (a b c x y : F) : F :=
  a *ᶠ (x *ᶠ x) +ᶠ ftwo *ᶠ (b *ᶠ (x *ᶠ y)) +ᶠ c *ᶠ (y *ᶠ y)

def bilinForm (a b c x1 y1 x2 y2 : F) : F :=
  (a *ᶠ x1 +ᶠ b *ᶠ y1) *ᶠ x2 +ᶠ (b *ᶠ x1 +ᶠ c *ᶠ y1) *ᶠ y2

def blockObj (a b c c1 c2 q1 q2 : F) : F :=
  quadForm a b c q1 q2 -ᶠ ftwo *ᶠ (c1 *ᶠ q1 +ᶠ c2 *ᶠ q2)

def fnat : Nat → F
  | 0 => Z0
  | k + 1 => fnat k +ᶠ O1

theorem quadForm_schur_identity (a b c x y : F) (hc : c ≠ Z0) :
    quadForm a b c x y =
      ((a *ᶠ c -ᶠ b *ᶠ b) /ᶠ c) *ᶠ (x *ᶠ x) +ᶠ
      c *ᶠ ((y +ᶠ (b /ᶠ c) *ᶠ x) *ᶠ (y +ᶠ (b /ᶠ c) *ᶠ x)) := by
  apply mul_left_cancel hc
  rw [OrderedField.left_distrib]
  have h1 : c *ᶠ (((a *ᶠ c -ᶠ b *ᶠ b) /ᶠ c) *ᶠ (x *ᶠ x)) =
      (a *ᶠ c) *ᶠ (x *ᶠ x) -ᶠ (b *ᶠ b) *ᶠ (x *ᶠ x) := by
    rw [← OrderedField.mul_assoc, mul_div_cancel hc, right_distrib_sub]
  have hcz : c *ᶠ (y +ᶠ (b /ᶠ c) *ᶠ x) = c *ᶠ y +ᶠ b *ᶠ x := by
    rw [OrderedField.left_distrib, ← OrderedField.mul_assoc, mul_div_cancel hc]
  have h2 : c *ᶠ (c *ᶠ ((y +ᶠ (b /ᶠ c) *ᶠ x) *ᶠ (y +ᶠ (b /ᶠ c) *ᶠ x))) =
      c *ᶠ (c *ᶠ (y *ᶠ y)) +ᶠ c *ᶠ (ftwo *ᶠ (b *ᶠ (x *ᶠ y))) +ᶠ (b *ᶠ b) *ᶠ (x *ᶠ x) := by
    rw [mul_mul_sq, hcz, sq_add]
    have hcy : (c *ᶠ y) *ᶠ (c *ᶠ y) = c *ᶠ (c *ᶠ (y *ᶠ y)) := (mul_mul_sq c y).symm
    have hbx : (b *ᶠ x) *ᶠ (b *ᶠ x) = (b *ᶠ b) *ᶠ (x *ᶠ x) := by
      rw [← mul_mul_sq b x, ← OrderedField.mul_assoc]
    have hmid : ftwo *ᶠ ((c *ᶠ y) *ᶠ (b *ᶠ x)) = c *ᶠ (ftwo *ᶠ (b *ᶠ (x *ᶠ y))) := by
      have hcybx : (c *ᶠ y) *ᶠ (b *ᶠ x) = c *ᶠ (b *ᶠ (x *ᶠ y)) := by
        calc (c *ᶠ y) *ᶠ (b *ᶠ x)
            = c *ᶠ (y *ᶠ (b *ᶠ x)) := OrderedField.mul_assoc _ _ _
          _ = c *ᶠ (b *ᶠ (y *ᶠ x)) := by rw [mul_left_comm y b x]
          _ = c *ᶠ (b *ᶠ (x *ᶠ y)) := by rw [OrderedField.mul_comm y x]
      rw [hcybx, mul_left_comm ftwo c]
    rw [hcy, hbx, hmid]
  rw [h1, h2]
  have hca : (a *ᶠ c) *ᶠ (x *ᶠ x) = c *ᶠ (a *ᶠ (x *ᶠ x)) := by
    rw [OrderedField.mul_comm a c, OrderedField.mul_assoc]
  rw [hca]
  unfold quadForm
  rw [OrderedField.left_distrib, OrderedField.left_distrib]
  -- Cancel -(b^2 x^2) against +(b^2 x^2) cleanly
  let A := c *ᶠ (a *ᶠ (x *ᶠ x))
  let B := c *ᶠ (ftwo *ᶠ (b *ᶠ (x *ᶠ y)))
  let C := c *ᶠ (c *ᶠ (y *ᶠ y))
  let D := (b *ᶠ b) *ᶠ (x *ᶠ x)
  change (A +ᶠ B) +ᶠ C = (A -ᶠ D) +ᶠ ((C +ᶠ B) +ᶠ D)
  calc (A +ᶠ B) +ᶠ C
      = A +ᶠ (B +ᶠ C) := OrderedField.add_assoc A B C
    _ = A +ᶠ (C +ᶠ B) := by rw [OrderedField.add_comm B C]
    _ = ((A -ᶠ D) +ᶠ D) +ᶠ (C +ᶠ B) := by rw [sub_add_cancel]
    _ = (A -ᶠ D) +ᶠ (D +ᶠ (C +ᶠ B)) := OrderedField.add_assoc (A -ᶠ D) D (C +ᶠ B)
    _ = (A -ᶠ D) +ᶠ ((C +ᶠ B) +ᶠ D) := by rw [OrderedField.add_comm D (C +ᶠ B)]

theorem quadForm_nonneg {a b c x y : F}
    (hc : Z0 <ᶠ c) (hdet : Z0 <ᶠ a *ᶠ c -ᶠ b *ᶠ b) :
    Z0 ≤ᶠ quadForm a b c x y := by
  rw [quadForm_schur_identity a b c x y (ne_of_lt hc).symm]
  exact add_nonneg
    (OrderedField.mul_nonneg _ _ (le_of_lt (div_pos hdet hc)) (sq_nonneg x))
    (OrderedField.mul_nonneg _ _ (le_of_lt hc) (sq_nonneg _))

theorem quadForm_pos_of_ne_zero {a b c x y : F}
    (hc : Z0 <ᶠ c) (hdet : Z0 <ᶠ a *ᶠ c -ᶠ b *ᶠ b)
    (hne : x ≠ Z0 ∨ y ≠ Z0) :
    Z0 <ᶠ quadForm a b c x y := by
  rw [quadForm_schur_identity a b c x y (ne_of_lt hc).symm]
  have hp1 : Z0 <ᶠ (a *ᶠ c -ᶠ b *ᶠ b) /ᶠ c := div_pos hdet hc
  rcases hne with hx | hy
  · exact add_pos_of_pos_of_nonneg
      (OrderedField.mul_pos _ _ hp1 (sq_pos_of_ne_zero hx))
      (OrderedField.mul_nonneg _ _ (le_of_lt hc) (sq_nonneg _))
  · by_cases hx0 : x = Z0
    · rw [hx0]
      simp only [mul_zero, add_zero, OrderedField.zero_add]
      exact OrderedField.mul_pos _ _ hc (sq_pos_of_ne_zero hy)
    · exact add_pos_of_pos_of_nonneg
        (OrderedField.mul_pos _ _ hp1 (sq_pos_of_ne_zero hx0))
        (OrderedField.mul_nonneg _ _ (le_of_lt hc) (sq_nonneg _))

theorem quadForm_shift_identity (a b c u v q1 q2 : F) :
    quadForm a b c (q1 -ᶠ u) (q2 -ᶠ v) =
      quadForm a b c q1 q2 -ᶠ ftwo *ᶠ bilinForm a b c u v q1 q2 +ᶠ quadForm a b c u v := by
  unfold quadForm bilinForm
  have hA : a *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u)) =
      a *ᶠ (q1 *ᶠ q1) -ᶠ ftwo *ᶠ ((a *ᶠ u) *ᶠ q1) +ᶠ a *ᶠ (u *ᶠ u) := by
    rw [sq_sub, OrderedField.left_distrib, left_distrib_sub]
    have h1 : a *ᶠ (ftwo *ᶠ (q1 *ᶠ u)) = ftwo *ᶠ ((a *ᶠ u) *ᶠ q1) := by
      calc a *ᶠ (ftwo *ᶠ (q1 *ᶠ u))
          = ftwo *ᶠ (a *ᶠ (q1 *ᶠ u)) := mul_left_comm a ftwo _
        _ = ftwo *ᶠ (a *ᶠ (u *ᶠ q1)) := by rw [OrderedField.mul_comm q1 u]
        _ = ftwo *ᶠ ((a *ᶠ u) *ᶠ q1) := by rw [OrderedField.mul_assoc]
    rw [h1]
  have hC : c *ᶠ ((q2 -ᶠ v) *ᶠ (q2 -ᶠ v)) =
      c *ᶠ (q2 *ᶠ q2) -ᶠ ftwo *ᶠ ((c *ᶠ v) *ᶠ q2) +ᶠ c *ᶠ (v *ᶠ v) := by
    rw [sq_sub, OrderedField.left_distrib, left_distrib_sub]
    have h1 : c *ᶠ (ftwo *ᶠ (q2 *ᶠ v)) = ftwo *ᶠ ((c *ᶠ v) *ᶠ q2) := by
      calc c *ᶠ (ftwo *ᶠ (q2 *ᶠ v))
          = ftwo *ᶠ (c *ᶠ (q2 *ᶠ v)) := mul_left_comm c ftwo _
        _ = ftwo *ᶠ (c *ᶠ (v *ᶠ q2)) := by rw [OrderedField.mul_comm q2 v]
        _ = ftwo *ᶠ ((c *ᶠ v) *ᶠ q2) := by rw [OrderedField.mul_assoc]
    rw [h1]
  have hB : ftwo *ᶠ (b *ᶠ ((q1 -ᶠ u) *ᶠ (q2 -ᶠ v))) =
      ftwo *ᶠ (b *ᶠ (q1 *ᶠ q2)) -ᶠ (ftwo *ᶠ ((b *ᶠ v) *ᶠ q1) +ᶠ ftwo *ᶠ ((b *ᶠ u) *ᶠ q2)) +ᶠ
      ftwo *ᶠ (b *ᶠ (u *ᶠ v)) := by
    have hmul : (q1 -ᶠ u) *ᶠ (q2 -ᶠ v) =
        q1 *ᶠ q2 -ᶠ (v *ᶠ q1 +ᶠ u *ᶠ q2) +ᶠ u *ᶠ v := by
      unfold fsub
      rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
          mul_neg, neg_mul, neg_mul_neg, OrderedField.mul_comm q1 v, neg_add,
          OrderedField.add_assoc (q1 *ᶠ q2), ← OrderedField.add_assoc (⁻ᶠ(v *ᶠ q1)) (⁻ᶠ(u *ᶠ q2)),
          ← OrderedField.add_assoc (q1 *ᶠ q2)]
    rw [hmul, OrderedField.left_distrib, left_distrib_sub, OrderedField.left_distrib,
        OrderedField.left_distrib, left_distrib_sub, OrderedField.left_distrib]
    have hbv : b *ᶠ (v *ᶠ q1) = (b *ᶠ v) *ᶠ q1 := (OrderedField.mul_assoc b v q1).symm
    have hbu : b *ᶠ (u *ᶠ q2) = (b *ᶠ u) *ᶠ q2 := (OrderedField.mul_assoc b u q2).symm
    rw [hbv, hbu]
  have hCross : ftwo *ᶠ ((a *ᶠ u +ᶠ b *ᶠ v) *ᶠ q1 +ᶠ (b *ᶠ u +ᶠ c *ᶠ v) *ᶠ q2) =
      (ftwo *ᶠ ((a *ᶠ u) *ᶠ q1) +ᶠ (ftwo *ᶠ ((b *ᶠ v) *ᶠ q1) +ᶠ ftwo *ᶠ ((b *ᶠ u) *ᶠ q2))) +ᶠ
      ftwo *ᶠ ((c *ᶠ v) *ᶠ q2) := by
    rw [right_distrib, right_distrib,
        OrderedField.left_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
        OrderedField.add_assoc (ftwo *ᶠ ((a *ᶠ u) *ᶠ q1)),
        ← OrderedField.add_assoc (ftwo *ᶠ ((b *ᶠ v) *ᶠ q1)) (ftwo *ᶠ ((b *ᶠ u) *ᶠ q2)),
        ← OrderedField.add_assoc (ftwo *ᶠ ((a *ᶠ u) *ᶠ q1))]
  rw [hA, hB, hC, hCross]
  -- Pure abelian-group regrouping: ((x1 - y1) + z1) + ((x2 - y2) + z2) + ((x3 - y3) + z3)
  --   = ((x1 + x2 + x3) - (y1 + y2 + y3)) + (z1 + z2 + z3)
  have hregroup : ∀ x1 y1 z1 x2 y2 z2 : F,
      ((x1 -ᶠ y1) +ᶠ z1) +ᶠ ((x2 -ᶠ y2) +ᶠ z2) = ((x1 +ᶠ x2) -ᶠ (y1 +ᶠ y2)) +ᶠ (z1 +ᶠ z2) := by
    intro x1 y1 z1 x2 y2 z2
    unfold fsub
    rw [neg_add]
    calc ((x1 +ᶠ ⁻ᶠy1) +ᶠ z1) +ᶠ ((x2 +ᶠ ⁻ᶠy2) +ᶠ z2)
        = ((x1 +ᶠ ⁻ᶠy1) +ᶠ (x2 +ᶠ ⁻ᶠy2)) +ᶠ (z1 +ᶠ z2) := by
          rw [OrderedField.add_assoc, add_left_comm z1 (x2 +ᶠ ⁻ᶠy2) z2, ← OrderedField.add_assoc]
      _ = ((x1 +ᶠ x2) +ᶠ (⁻ᶠy1 +ᶠ ⁻ᶠy2)) +ᶠ (z1 +ᶠ z2) := by
          congr 1
          rw [OrderedField.add_assoc, add_left_comm (⁻ᶠy1) x2 (⁻ᶠy2), ← OrderedField.add_assoc]
  rw [hregroup, hregroup]

-- =========================================================================
-- THEOREM 13a: Exact 2x2 Block-Newton Completion of Squares
-- =========================================================================

theorem theorem13a_exact_block_newton_completion_of_squares
    (a b c c1 c2 u v q1 q2 : F)
    (ha : Z0 <ᶠ a) (hc : Z0 <ᶠ c) (hdet : Z0 <ᶠ a *ᶠ c -ᶠ b *ᶠ b)
    (hc1 : c1 = a *ᶠ u +ᶠ b *ᶠ v) (hc2 : c2 = b *ᶠ u +ᶠ c *ᶠ v) :
    let det := a *ᶠ c -ᶠ b *ᶠ b
    -- (1) Exact closed-form block-Newton inverse q* = H^{-1} c_t
    (u = (c *ᶠ c1 -ᶠ b *ᶠ c2) /ᶠ det ∧ v = (a *ᶠ c2 -ᶠ b *ᶠ c1) /ᶠ det) ∧
    -- (2) Exact completion-of-squares identity Q(q) = ||q - q*||_H^2 - ||q*||_H^2
    (blockObj a b c c1 c2 q1 q2 =
      quadForm a b c (q1 -ᶠ u) (q2 -ᶠ v) -ᶠ quadForm a b c u v) ∧
    -- (3) Exact minimum value Q(q*) = -||q*||_H^2
    (blockObj a b c c1 c2 u v = ⁻ᶠ (quadForm a b c u v)) ∧
    -- (4) Global optimality Q(q*) <= Q(q) for EVERY q = (q1, q2)
    (blockObj a b c c1 c2 u v ≤ᶠ blockObj a b c c1 c2 q1 q2) ∧
    -- (5) Strict optimality Q(q*) < Q(q) whenever (q1, q2) != (u, v)
    ((q1 ≠ u ∨ q2 ≠ v) → blockObj a b c c1 c2 u v <ᶠ blockObj a b c c1 c2 q1 q2) := by
  intro det
  have _ := ha
  have hdetn : det ≠ Z0 := (ne_of_lt hdet).symm
  have hu_inv : u = (c *ᶠ c1 -ᶠ b *ᶠ c2) /ᶠ det := by
    apply mul_left_cancel hdetn
    rw [mul_div_cancel hdetn, hc1, hc2,
        OrderedField.left_distrib, OrderedField.left_distrib,
        right_distrib_sub]
    have h1 : (a *ᶠ c) *ᶠ u = c *ᶠ (a *ᶠ u) := by
      rw [OrderedField.mul_comm a c, OrderedField.mul_assoc]
    have h2 : (b *ᶠ b) *ᶠ u = b *ᶠ (b *ᶠ u) := OrderedField.mul_assoc b b u
    have h3 : c *ᶠ (b *ᶠ v) = b *ᶠ (c *ᶠ v) := mul_left_comm c b v
    rw [h1, h2, h3]
    unfold fsub
    rw [neg_add, OrderedField.add_assoc, add_left_comm (b *ᶠ (c *ᶠ v)) (⁻ᶠ(b *ᶠ (b *ᶠ u))),
        add_right_neg, add_zero]
  have hv_inv : v = (a *ᶠ c2 -ᶠ b *ᶠ c1) /ᶠ det := by
    apply mul_left_cancel hdetn
    rw [mul_div_cancel hdetn, hc1, hc2,
        OrderedField.left_distrib, OrderedField.left_distrib,
        right_distrib_sub]
    have h1 : (a *ᶠ c) *ᶠ v = a *ᶠ (c *ᶠ v) := OrderedField.mul_assoc a c v
    have h2 : (b *ᶠ b) *ᶠ v = b *ᶠ (b *ᶠ v) := OrderedField.mul_assoc b b v
    have h3 : a *ᶠ (b *ᶠ u) = b *ᶠ (a *ᶠ u) := mul_left_comm a b u
    rw [h1, h2, h3]
    unfold fsub
    rw [neg_add, OrderedField.add_comm (b *ᶠ (a *ᶠ u)) (a *ᶠ (c *ᶠ v)),
        OrderedField.add_assoc, add_left_comm (b *ᶠ (a *ᶠ u)) (⁻ᶠ(b *ᶠ (a *ᶠ u))),
        ← OrderedField.add_assoc (⁻ᶠ(b *ᶠ (a *ᶠ u))),
        OrderedField.add_left_neg, OrderedField.zero_add]
  have h_comp : ∀ x y : F,
      blockObj a b c c1 c2 x y =
      quadForm a b c (x -ᶠ u) (y -ᶠ v) -ᶠ quadForm a b c u v := by
    intro x y
    have hsh := quadForm_shift_identity a b c u v x y
    unfold blockObj
    have hbil : bilinForm a b c u v x y = c1 *ᶠ x +ᶠ c2 *ᶠ y := by
      unfold bilinForm; rw [hc1, hc2]
    rw [hbil] at hsh
    rw [hsh, add_sub_cancel]
  have h_min_val : blockObj a b c c1 c2 u v = ⁻ᶠ (quadForm a b c u v) := by
    rw [h_comp u v, sub_self, sub_self]
    unfold quadForm
    simp only [mul_zero, add_zero, zero_sub]
  have h_diff : blockObj a b c c1 c2 q1 q2 -ᶠ blockObj a b c c1 c2 u v =
      quadForm a b c (q1 -ᶠ u) (q2 -ᶠ v) := by
    rw [h_comp q1 q2, h_min_val]
    unfold fsub
    rw [neg_neg, OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]
  refine ⟨⟨hu_inv, hv_inv⟩, h_comp q1 q2, h_min_val, ?_, ?_⟩
  · apply le_of_sub_nonneg
    rw [h_diff]
    exact quadForm_nonneg hc hdet
  · intro hne
    apply lt_of_sub_pos
    rw [h_diff]
    have hne_sub : q1 -ᶠ u ≠ Z0 ∨ q2 -ᶠ v ≠ Z0 := by
      rcases hne with h1 | h2
      · exact Or.inl (sub_ne_zero_of_ne h1)
      · exact Or.inr (sub_ne_zero_of_ne h2)
    exact quadForm_pos_of_ne_zero hc hdet hne_sub

-- =========================================================================
-- THEOREM 13b: Universal Diagonal-Proxy Exact Energy Loss Law (Crown Jewel)
-- =========================================================================

theorem theorem13b_diagonal_proxy_exact_energy_loss_law
    (a b c u v : F)
    (ha : Z0 <ᶠ a) (hc : Z0 <ᶠ c) (hdet : Z0 <ᶠ a *ᶠ c -ᶠ b *ᶠ b) :
    let c1 := a *ᶠ u +ᶠ b *ᶠ v
    let c2 := b *ᶠ u +ᶠ c *ᶠ v
    let q_diag1 := c1 /ᶠ a
    let q_diag2 := c2 /ᶠ c
    let e1 := q_diag1 -ᶠ u
    let e2 := q_diag2 -ᶠ v
    let rho_sq := (b *ᶠ b) /ᶠ (a *ᶠ c)
    -- (1) Exact diagonal-proxy error coordinates e = ((b/a)*v, (b/c)*u)
    (e1 = (b /ᶠ a) *ᶠ v ∧ e2 = (b /ᶠ c) *ᶠ u) ∧
    -- (2) Correlation squared strictly bounded in [0, 1)
    (Z0 ≤ᶠ rho_sq ∧ rho_sq <ᶠ O1) ∧
    -- (3) Exact universal energy-loss miracle identity ||q_diag - q*||_H^2 = (b^2/(ac)) ||q*||_H^2
    (quadForm a b c e1 e2 = rho_sq *ᶠ quadForm a b c u v) ∧
    -- (4) Exact excess objective energy Q(q_diag) - Q(q*) = (b^2/(ac)) ||q*||_H^2
    (blockObj a b c c1 c2 q_diag1 q_diag2 -ᶠ blockObj a b c c1 c2 u v =
      rho_sq *ᶠ quadForm a b c u v) ∧
    -- (5) Strict energy loss > 0 whenever b != 0 and q* != (0, 0)
    (b ≠ Z0 → (u ≠ Z0 ∨ v ≠ Z0) →
      Z0 <ᶠ quadForm a b c e1 e2 ∧
      blockObj a b c c1 c2 u v <ᶠ blockObj a b c c1 c2 q_diag1 q_diag2) := by
  intro c1 c2 q_diag1 q_diag2 e1 e2 rho_sq
  have han : a ≠ Z0 := (ne_of_lt ha).symm
  have hcn : c ≠ Z0 := (ne_of_lt hc).symm
  have hac : Z0 <ᶠ a *ᶠ c := OrderedField.mul_pos a c ha hc
  have hacn : a *ᶠ c ≠ Z0 := (ne_of_lt hac).symm
  have he1 : e1 = (b /ᶠ a) *ᶠ v := by
    change (a *ᶠ u +ᶠ b *ᶠ v) /ᶠ a -ᶠ u = (b /ᶠ a) *ᶠ v
    rw [← div_add_div_same]
    have h1 : (a *ᶠ u) /ᶠ a = u := by
      unfold fdiv
      rw [OrderedField.mul_comm a u, OrderedField.mul_assoc,
          OrderedField.mul_inv_cancel a han, mul_one]
    have h2 : (b *ᶠ v) /ᶠ a = (b /ᶠ a) *ᶠ v := by
      unfold fdiv; exact mul_right_comm b v (OrderedField.inv a)
    rw [h1, h2, OrderedField.add_comm u, add_sub_cancel]
  have he2 : e2 = (b /ᶠ c) *ᶠ u := by
    change (b *ᶠ u +ᶠ c *ᶠ v) /ᶠ c -ᶠ v = (b /ᶠ c) *ᶠ u
    rw [← div_add_div_same]
    have h1 : (c *ᶠ v) /ᶠ c = v := by
      unfold fdiv
      rw [OrderedField.mul_comm c v, OrderedField.mul_assoc,
          OrderedField.mul_inv_cancel c hcn, mul_one]
    have h2 : (b *ᶠ u) /ᶠ c = (b /ᶠ c) *ᶠ u := by
      unfold fdiv; exact mul_right_comm b u (OrderedField.inv c)
    rw [h1, h2, add_sub_cancel]
  have h_ae1 : a *ᶠ e1 = b *ᶠ v := by
    rw [he1, ← OrderedField.mul_assoc, mul_div_cancel han]
  have h_ce2 : c *ᶠ e2 = b *ᶠ u := by
    rw [he2, ← OrderedField.mul_assoc, mul_div_cancel hcn]
  have h_miracle : quadForm a b c e1 e2 = rho_sq *ᶠ quadForm a b c u v := by
    apply mul_left_cancel hacn
    have hR : (a *ᶠ c) *ᶠ (rho_sq *ᶠ quadForm a b c u v) =
        (b *ᶠ b) *ᶠ quadForm a b c u v := by
      rw [← OrderedField.mul_assoc, mul_div_cancel hacn]
    rw [hR]
    unfold quadForm
    rw [OrderedField.left_distrib, OrderedField.left_distrib,
        OrderedField.left_distrib, OrderedField.left_distrib]
    have hT1 : (a *ᶠ c) *ᶠ (a *ᶠ (e1 *ᶠ e1)) = (b *ᶠ b) *ᶠ (c *ᶠ (v *ᶠ v)) := by
      calc (a *ᶠ c) *ᶠ (a *ᶠ (e1 *ᶠ e1))
          = c *ᶠ (a *ᶠ (a *ᶠ (e1 *ᶠ e1))) := by
            rw [OrderedField.mul_comm a c, OrderedField.mul_assoc]
        _ = c *ᶠ ((a *ᶠ e1) *ᶠ (a *ᶠ e1)) := by rw [mul_mul_sq]
        _ = c *ᶠ ((b *ᶠ v) *ᶠ (b *ᶠ v)) := by rw [h_ae1]
        _ = c *ᶠ ((b *ᶠ b) *ᶠ (v *ᶠ v)) := by rw [← mul_mul_sq b v, ← OrderedField.mul_assoc b b (v *ᶠ v)]
        _ = (b *ᶠ b) *ᶠ (c *ᶠ (v *ᶠ v)) := mul_left_comm c (b *ᶠ b) (v *ᶠ v)
    have hT2 : (a *ᶠ c) *ᶠ (ftwo *ᶠ (b *ᶠ (e1 *ᶠ e2))) =
        (b *ᶠ b) *ᶠ (ftwo *ᶠ (b *ᶠ (u *ᶠ v))) := by
      have hmid : (a *ᶠ c) *ᶠ (e1 *ᶠ e2) = (b *ᶠ b) *ᶠ (u *ᶠ v) := by
        calc (a *ᶠ c) *ᶠ (e1 *ᶠ e2)
            = (a *ᶠ e1) *ᶠ (c *ᶠ e2) := by
              calc (a *ᶠ c) *ᶠ (e1 *ᶠ e2)
                  = a *ᶠ (c *ᶠ (e1 *ᶠ e2)) := OrderedField.mul_assoc _ _ _
                _ = a *ᶠ (e1 *ᶠ (c *ᶠ e2)) := by rw [mul_left_comm c e1 e2]
                _ = (a *ᶠ e1) *ᶠ (c *ᶠ e2) := (OrderedField.mul_assoc _ _ _).symm
          _ = (b *ᶠ v) *ᶠ (b *ᶠ u) := by rw [h_ae1, h_ce2]
          _ = (b *ᶠ b) *ᶠ (u *ᶠ v) := by
              calc (b *ᶠ v) *ᶠ (b *ᶠ u)
                  = b *ᶠ (v *ᶠ (b *ᶠ u)) := OrderedField.mul_assoc _ _ _
                _ = b *ᶠ (b *ᶠ (v *ᶠ u)) := by rw [mul_left_comm v b u]
                _ = (b *ᶠ b) *ᶠ (u *ᶠ v) := by
                    rw [OrderedField.mul_comm v u, ← OrderedField.mul_assoc]
      calc (a *ᶠ c) *ᶠ (ftwo *ᶠ (b *ᶠ (e1 *ᶠ e2)))
          = ftwo *ᶠ (b *ᶠ ((a *ᶠ c) *ᶠ (e1 *ᶠ e2))) := by
            rw [mul_left_comm (a *ᶠ c) ftwo, mul_left_comm (a *ᶠ c) b]
        _ = ftwo *ᶠ (b *ᶠ ((b *ᶠ b) *ᶠ (u *ᶠ v))) := by rw [hmid]
        _ = (b *ᶠ b) *ᶠ (ftwo *ᶠ (b *ᶠ (u *ᶠ v))) := by
            rw [mul_left_comm b (b *ᶠ b), mul_left_comm ftwo (b *ᶠ b)]
    have hT3 : (a *ᶠ c) *ᶠ (c *ᶠ (e2 *ᶠ e2)) = (b *ᶠ b) *ᶠ (a *ᶠ (u *ᶠ u)) := by
      calc (a *ᶠ c) *ᶠ (c *ᶠ (e2 *ᶠ e2))
          = a *ᶠ (c *ᶠ (c *ᶠ (e2 *ᶠ e2))) := OrderedField.mul_assoc _ _ _
        _ = a *ᶠ ((c *ᶠ e2) *ᶠ (c *ᶠ e2)) := by rw [mul_mul_sq]
        _ = a *ᶠ ((b *ᶠ u) *ᶠ (b *ᶠ u)) := by rw [h_ce2]
        _ = a *ᶠ ((b *ᶠ b) *ᶠ (u *ᶠ u)) := by rw [← mul_mul_sq b u, ← OrderedField.mul_assoc b b (u *ᶠ u)]
        _ = (b *ᶠ b) *ᶠ (a *ᶠ (u *ᶠ u)) := mul_left_comm a (b *ᶠ b) (u *ᶠ u)
    rw [hT1, hT2, hT3]
    rw [OrderedField.add_comm ((b *ᶠ b) *ᶠ (c *ᶠ (v *ᶠ v))),
        OrderedField.add_assoc, OrderedField.add_comm ((b *ᶠ b) *ᶠ (c *ᶠ (v *ᶠ v))),
        ← OrderedField.add_assoc, OrderedField.add_comm ((b *ᶠ b) *ᶠ (ftwo *ᶠ (b *ᶠ (u *ᶠ v))))]
  have h_rho_nn : Z0 ≤ᶠ rho_sq := div_nonneg (sq_nonneg b) hac
  have h_rho_lt1 : rho_sq <ᶠ O1 := div_lt_one_of_lt hac (lt_of_sub_pos hdet)
  have h_obj_diff : blockObj a b c c1 c2 q_diag1 q_diag2 -ᶠ blockObj a b c c1 c2 u v =
      rho_sq *ᶠ quadForm a b c u v := by
    have h13a := theorem13a_exact_block_newton_completion_of_squares a b c c1 c2 u v q_diag1 q_diag2 ha hc hdet rfl rfl
    rcases h13a with ⟨_, hcomp, hmin, _, _⟩
    rw [hcomp, hmin]
    unfold fsub
    rw [neg_neg, OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]
    exact h_miracle
  refine ⟨⟨he1, he2⟩, ⟨h_rho_nn, h_rho_lt1⟩, h_miracle, h_obj_diff, ?_⟩
  intro hb hne
  have hpos : Z0 <ᶠ rho_sq *ᶠ quadForm a b c u v :=
    OrderedField.mul_pos _ _ (div_pos (sq_pos_of_ne_zero hb) hac)
      (quadForm_pos_of_ne_zero hc hdet hne)
  refine ⟨?_, ?_⟩
  · rwa [h_miracle]
  · apply lt_of_sub_pos
    rwa [h_obj_diff]

-- =========================================================================
-- THEOREM 13c: Schur-Complement Precision & Conditional Tightness
-- =========================================================================

theorem theorem13c_schur_precision_conditional_tightness
    (a b c u v q1 q2 : F)
    (hc : Z0 <ᶠ c) (hdet : Z0 <ᶠ a *ᶠ c -ᶠ b *ᶠ b) :
    let det := a *ᶠ c -ᶠ b *ᶠ b
    let p1 := det /ᶠ c
    let h_inv_11 := c /ᶠ det
    let q2_cond := v -ᶠ (b /ᶠ c) *ᶠ (q1 -ᶠ u)
    -- (1) Exact inverse-covariance identity p1 = 1 / (H^{-1})_{11}
    (O1 /ᶠ h_inv_11 = p1) ∧
    -- (2) Strict positivity and diagonal upper bound 0 < p1 <= a, strict when b != 0
    (Z0 <ᶠ p1 ∧ p1 ≤ᶠ a ∧ (b ≠ Z0 → p1 <ᶠ a)) ∧
    -- (3) Exact Schur decomposition of ||q - q*||_H^2
    (quadForm a b c (q1 -ᶠ u) (q2 -ᶠ v) =
      p1 *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u)) +ᶠ
      c *ᶠ (((q2 -ᶠ v) +ᶠ (b /ᶠ c) *ᶠ (q1 -ᶠ u)) *ᶠ ((q2 -ᶠ v) +ᶠ (b /ᶠ c) *ᶠ (q1 -ᶠ u)))) ∧
    -- (4) Exact conditional lower bound ||q - q*||_H^2 >= p1 * (q1 - u)^2
    (p1 *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u)) ≤ᶠ quadForm a b c (q1 -ᶠ u) (q2 -ᶠ v)) ∧
    -- (5) Tightness achieved at conditional minimizer q2_cond = v - (b/c)*(q1 - u)
    (quadForm a b c (q1 -ᶠ u) (q2_cond -ᶠ v) = p1 *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u))) := by
  intro det p1 h_inv_11 q2_cond
  have hcn : c ≠ Z0 := (ne_of_lt hc).symm
  have hdetn : det ≠ Z0 := (ne_of_lt hdet).symm
  have hp1_inv : O1 /ᶠ h_inv_11 = p1 := one_div_div hcn hdetn
  have hp1_pos : Z0 <ᶠ p1 := div_pos hdet hc
  have ha_sub_p1 : a -ᶠ p1 = (b *ᶠ b) /ᶠ c := by
    have ha_eq : a = (a *ᶠ c) /ᶠ c := by
      unfold fdiv; rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c hcn, mul_one]
    calc a -ᶠ p1 = (a *ᶠ c) /ᶠ c -ᶠ (a *ᶠ c -ᶠ b *ᶠ b) /ᶠ c := by rw [← ha_eq]
      _ = ((a *ᶠ c) -ᶠ (a *ᶠ c -ᶠ b *ᶠ b)) /ᶠ c := div_sub_div_same _ _ _
      _ = (b *ᶠ b) /ᶠ c := by
        congr 1
        unfold fsub
        rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ(a *ᶠ c)),
            ← OrderedField.add_assoc, OrderedField.add_comm (a *ᶠ c) (b *ᶠ b),
            OrderedField.add_assoc, add_right_neg, add_zero]
  have hp1_le_a : p1 ≤ᶠ a := by
    apply le_of_sub_nonneg
    rw [ha_sub_p1]
    exact div_nonneg (sq_nonneg b) hc
  have hp1_lt_a : b ≠ Z0 → p1 <ᶠ a := by
    intro hb
    apply lt_of_sub_pos
    rw [ha_sub_p1]
    exact div_pos (sq_pos_of_ne_zero hb) hc
  have h_schur := quadForm_schur_identity a b c (q1 -ᶠ u) (q2 -ᶠ v) hcn
  have h_lb : p1 *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u)) ≤ᶠ quadForm a b c (q1 -ᶠ u) (q2 -ᶠ v) := by
    rw [h_schur]
    have hnn := OrderedField.mul_nonneg c _ (le_of_lt hc)
      (sq_nonneg ((q2 -ᶠ v) +ᶠ (b /ᶠ c) *ᶠ (q1 -ᶠ u)))
    have h1 := OrderedField.add_le_add_left Z0 _ (p1 *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u))) hnn
    rwa [add_zero] at h1
  have h_tight : quadForm a b c (q1 -ᶠ u) (q2_cond -ᶠ v) = p1 *ᶠ ((q1 -ᶠ u) *ᶠ (q1 -ᶠ u)) := by
    rw [quadForm_schur_identity a b c (q1 -ᶠ u) (q2_cond -ᶠ v) hcn]
    have hzero : (q2_cond -ᶠ v) +ᶠ (b /ᶠ c) *ᶠ (q1 -ᶠ u) = Z0 := by
      let t := (b /ᶠ c) *ᶠ (q1 -ᶠ u)
      change ((v -ᶠ t) -ᶠ v) +ᶠ t = Z0
      unfold fsub
      rw [OrderedField.add_comm v (⁻ᶠt), OrderedField.add_assoc (⁻ᶠt) v (⁻ᶠv),
          add_right_neg, add_zero, OrderedField.add_left_neg]
    rw [hzero, zero_mul, mul_zero, add_zero]
  exact ⟨hp1_inv, ⟨hp1_pos, hp1_le_a, hp1_lt_a⟩, h_schur, h_lb, h_tight⟩

-- =========================================================================
-- THEOREM 13d: Deployed-Stream (hv_q) Oracle Gating & FFN-Atomic Rollback
-- =========================================================================

def sumListF : List F → F
  | [] => Z0
  | x :: xs => x +ᶠ sumListF xs

theorem multiblock_deployed_gate_monotone :
    ∀ (cands s2s outs : List F),
      cands.length = outs.length →
      s2s.length = outs.length →
      (∀ i (hc : i < cands.length) (hs : i < s2s.length) (ho : i < outs.length),
        (cands[i]'hc ≤ᶠ s2s[i]'hs ∧ outs[i]'ho = cands[i]'hc) ∨
        (s2s[i]'hs ≤ᶠ cands[i]'hc ∧ outs[i]'ho = s2s[i]'hs)) →
      sumListF outs ≤ᶠ sumListF cands ∧ sumListF outs ≤ᶠ sumListF s2s
  | [], [], [], _, _, _ => ⟨OrderedField.le_refl Z0, OrderedField.le_refl Z0⟩
  | c :: cs, s :: ss, o :: os, hlc, hls, hgate => by
    have hhead := hgate 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
    dsimp only [List.getElem_cons_zero] at hhead
    have htail := multiblock_deployed_gate_monotone cs ss os
      (Nat.succ.inj hlc) (Nat.succ.inj hls) (fun i hc hs ho =>
        hgate (i + 1) (Nat.succ_lt_succ hc) (Nat.succ_lt_succ hs) (Nat.succ_lt_succ ho))
    dsimp [sumListF]
    rcases hhead with ⟨hle, heq⟩ | ⟨hle, heq⟩
    · rw [heq]
      exact ⟨add_le_add (OrderedField.le_refl c) htail.1, add_le_add hle htail.2⟩
    · rw [heq]
      exact ⟨add_le_add hle htail.1, add_le_add (OrderedField.le_refl s) htail.2⟩
  | [], _, _ :: _, hlc, _, _ => by simp at hlc
  | _, [], _ :: _, _, hls, _ => by simp at hls
  | _ :: _, _, [], hlc, _, _ => by simp at hlc
  | _, _ :: _, [], _, hls, _ => by simp at hls

theorem theorem13d_deployed_stream_fallback_optimality
    (lq_cand lq_s2 lq_out : F)
    (h_deployed_gate :
      (lq_cand ≤ᶠ lq_s2 ∧ lq_out = lq_cand) ∨
      (lq_s2 ≤ᶠ lq_cand ∧ lq_out = lq_s2))
    (l_rest l_ffn_cand l_ffn_s2 l_ffn_out : F)
    (h_ffn_gate :
      (l_ffn_cand ≤ᶠ l_ffn_s2 ∧ l_ffn_out = l_ffn_cand) ∨
      (l_ffn_s2 ≤ᶠ l_ffn_cand ∧ l_ffn_out = l_ffn_s2))
    (b_rest b_g b_u b_d b_g' b_u' b_d' b_cap : F)
    (h_same_qtype : b_g' = b_g ∧ b_u' = b_u ∧ b_d' = b_d) :
    -- (1) Deployed-stream gate guarantees non-positive regret against BOTH candidate and S2
    (lq_out ≤ᶠ lq_cand ∧ lq_out ≤ᶠ lq_s2 ∧
     lq_out -ᶠ lq_cand ≤ᶠ Z0 ∧ lq_out -ᶠ lq_s2 ≤ᶠ Z0) ∧
    -- (2) Counterfactual (hv_u) gating universally admits strictly positive deployed regret
    --     (constructive witness: lq_cand = 10, lu_s2 = 9, lq_s2 = 14 => regret = +4 > 0)
    ((∀ lq_c lu_2 lq_2 : F, lu_2 <ᶠ lq_c → lq_c <ᶠ lq_2 → Z0 <ᶠ lq_2 -ᶠ lq_c) ∧
     (∃ lq_c lu_2 lq_2 : F,
       lu_2 <ᶠ lq_c ∧ lq_c <ᶠ lq_2 ∧ lq_2 -ᶠ lq_c = fnat 4 ∧ Z0 <ᶠ lq_2 -ᶠ lq_c)) ∧
    -- (3) FFN-atomic rollback monotonicity on total deployed loss
    (l_rest +ᶠ l_ffn_out ≤ᶠ l_rest +ᶠ l_ffn_cand ∧
     l_rest +ᶠ l_ffn_out ≤ᶠ l_rest +ᶠ l_ffn_s2) ∧
    -- (4) Exact byte-budget preservation (Delta B = 0) under same-qtype FFN rollback
    (((b_rest +ᶠ b_g' +ᶠ b_u' +ᶠ b_d') -ᶠ (b_rest +ᶠ b_g +ᶠ b_u +ᶠ b_d) = Z0) ∧
     (b_rest +ᶠ b_g +ᶠ b_u +ᶠ b_d ≤ᶠ b_cap → b_rest +ᶠ b_g' +ᶠ b_u' +ᶠ b_d' ≤ᶠ b_cap)) := by
  have h_dep : lq_out ≤ᶠ lq_cand ∧ lq_out ≤ᶠ lq_s2 := by
    rcases h_deployed_gate with ⟨hle, heq⟩ | ⟨hle, heq⟩
    · rw [heq]; exact ⟨OrderedField.le_refl _, hle⟩
    · rw [heq]; exact ⟨hle, OrderedField.le_refl _⟩
  have h_cf_gen : ∀ lq_c lu_2 lq_2 : F, lu_2 <ᶠ lq_c → lq_c <ᶠ lq_2 → Z0 <ᶠ lq_2 -ᶠ lq_c :=
    fun _ _ _ _ hlt => sub_pos_of_lt hlt
  have h_fnat_step : ∀ k : Nat, (fnat k : F) <ᶠ (fnat (k + 1) : F) := by
    intro k
    change (fnat k : F) <ᶠ (fnat k : F) +ᶠ O1
    have h := add_lt_add_left zero_lt_one (fnat k : F)
    rwa [add_zero] at h
  have h_fnat_add : ∀ m n : Nat, (fnat (m + n) : F) = (fnat m : F) +ᶠ (fnat n : F) := by
    intro m n
    induction n with
    | zero => dsimp [fnat]; rw [add_zero]
    | succ j ih =>
      change (fnat (m + j) : F) +ᶠ O1 = (fnat m : F) +ᶠ ((fnat j : F) +ᶠ O1)
      rw [ih, OrderedField.add_assoc]
  have h_fnat4_pos : (Z0 : F) <ᶠ fnat 4 := by
    have h01 := h_fnat_step 0
    have h12 := h_fnat_step 1
    have h23 := h_fnat_step 2
    have h34 := h_fnat_step 3
    exact lt_trans (lt_trans (lt_trans h01 h12) h23) h34
  have h_cf_wit : ∃ lq_c lu_2 lq_2 : F,
      lu_2 <ᶠ lq_c ∧ lq_c <ᶠ lq_2 ∧ lq_2 -ᶠ lq_c = fnat 4 ∧ Z0 <ᶠ lq_2 -ᶠ lq_c := by
    refine ⟨fnat 10, fnat 9, fnat 14, h_fnat_step 9, ?_, ?_, ?_⟩
    · exact lt_trans (lt_trans (lt_trans (h_fnat_step 10) (h_fnat_step 11)) (h_fnat_step 12)) (h_fnat_step 13)
    · have h14 : (fnat 14 : F) = fnat 10 +ᶠ fnat 4 := h_fnat_add 10 4
      rw [h14, OrderedField.add_comm (fnat 10) (fnat 4), add_sub_cancel]
    · have h14 : (fnat 14 : F) = fnat 10 +ᶠ fnat 4 := h_fnat_add 10 4
      rw [h14, OrderedField.add_comm (fnat 10) (fnat 4), add_sub_cancel]
      exact h_fnat4_pos
  have h_ffn : l_rest +ᶠ l_ffn_out ≤ᶠ l_rest +ᶠ l_ffn_cand ∧
               l_rest +ᶠ l_ffn_out ≤ᶠ l_rest +ᶠ l_ffn_s2 := by
    rcases h_ffn_gate with ⟨hle, heq⟩ | ⟨hle, heq⟩
    · rw [heq]
      exact ⟨OrderedField.le_refl _, OrderedField.add_le_add_left _ _ l_rest hle⟩
    · rw [heq]
      exact ⟨OrderedField.add_le_add_left _ _ l_rest hle, OrderedField.le_refl _⟩
  rcases h_same_qtype with ⟨hg, hu, hd⟩
  have h_bytes : b_rest +ᶠ b_g' +ᶠ b_u' +ᶠ b_d' = b_rest +ᶠ b_g +ᶠ b_u +ᶠ b_d := by
    rw [hg, hu, hd]
  exact ⟨⟨h_dep.1, h_dep.2, sub_nonpos_of_le h_dep.1, sub_nonpos_of_le h_dep.2⟩,
         ⟨h_cf_gen, h_cf_wit⟩,
         h_ffn,
         ⟨by rw [h_bytes, sub_self], fun hcap => by rwa [h_bytes]⟩⟩

-- =========================================================================
-- THEOREM 13e: Q4_K 2D Non-Negative Quadratic KKT Boundary-Face Optimality
-- =========================================================================

def q4kObj (p11 p12 p22 b1 b2 d m : F) : F :=
  p11 *ᶠ (d *ᶠ d) -ᶠ ftwo *ᶠ (p12 *ᶠ (d *ᶠ m)) +ᶠ p22 *ᶠ (m *ᶠ m) -ᶠ
  ftwo *ᶠ (b1 *ᶠ d +ᶠ b2 *ᶠ m)

theorem q4kObj_eq_blockObj (p11 p12 p22 b1 b2 d m : F) :
    q4kObj p11 p12 p22 b1 b2 d m = blockObj p11 (⁻ᶠ p12) p22 b1 b2 d m := by
  unfold q4kObj blockObj quadForm fsub
  rw [neg_mul, mul_neg]

theorem q4kObj_face_zero (p11 p12 p22 b1 b2 d : F) :
    q4kObj p11 p12 p22 b1 b2 d Z0 = p11 *ᶠ (d *ᶠ d) -ᶠ ftwo *ᶠ (b1 *ᶠ d) := by
  unfold q4kObj
  simp only [mul_zero, add_zero, sub_zero]

theorem theorem13e_q4k_2d_kkt_boundary_face_optimality
    (p11 p12 p22 b1 b2 d_u m_u d_face : F)
    (hp11 : Z0 <ᶠ p11) (hp22 : Z0 <ᶠ p22) (hdet : Z0 <ᶠ p11 *ᶠ p22 -ᶠ p12 *ᶠ p12)
    (h_stat1 : p11 *ᶠ d_u -ᶠ p12 *ᶠ m_u = b1)
    (h_stat2 : (⁻ᶠ p12) *ᶠ d_u +ᶠ p22 *ᶠ m_u = b2)
    (h_mu_neg : m_u <ᶠ Z0)
    (h_dface : (Z0 ≤ᶠ b1 /ᶠ p11 ∧ d_face = b1 /ᶠ p11) ∨ (b1 /ᶠ p11 ≤ᶠ Z0 ∧ d_face = Z0)) :
    -- (1) Primal feasibility d_face >= 0
    (Z0 ≤ᶠ d_face) ∧
    -- (2) Exact boundary-face optimality on m = 0 for ALL d >= 0
    (∀ d : F, Z0 ≤ᶠ d → q4kObj p11 p12 p22 b1 b2 d_face Z0 ≤ᶠ q4kObj p11 p12 p22 b1 b2 d Z0) ∧
    -- (3) Exact unconstrained-to-face displacement identity d_u - b1/p11 = (p12/p11)*m_u
    (d_u -ᶠ (b1 /ᶠ p11) = (p12 /ᶠ p11) *ᶠ m_u) ∧
    -- (4) When b1/p11 >= 0: exact excess formula, strict dominance over naive clamping (d_u, 0)
    --     for p12 != 0, AND global KKT optimality over the ENTIRE quadrant {d, m >= 0}!
    (Z0 ≤ᶠ b1 /ᶠ p11 →
      (q4kObj p11 p12 p22 b1 b2 d_u Z0 -ᶠ q4kObj p11 p12 p22 b1 b2 d_face Z0 =
        p11 *ᶠ ((d_u -ᶠ d_face) *ᶠ (d_u -ᶠ d_face))) ∧
      (p12 ≠ Z0 → q4kObj p11 p12 p22 b1 b2 d_face Z0 <ᶠ q4kObj p11 p12 p22 b1 b2 d_u Z0) ∧
      (Z0 <ᶠ (⁻ᶠ p12) *ᶠ d_face -ᶠ b2) ∧
      (∀ d m : F, Z0 ≤ᶠ m → q4kObj p11 p12 p22 b1 b2 d_face Z0 ≤ᶠ q4kObj p11 p12 p22 b1 b2 d m)) := by
  have hp11n : p11 ≠ Z0 := (ne_of_lt hp11).symm
  have hdet_neg : Z0 <ᶠ p11 *ᶠ p22 -ᶠ (⁻ᶠ p12) *ᶠ (⁻ᶠ p12) := by
    rwa [neg_mul_neg]
  have h_face_sq : ∀ x : F,
      q4kObj p11 p12 p22 b1 b2 x Z0 -ᶠ q4kObj p11 p12 p22 b1 b2 (b1 /ᶠ p11) Z0 =
      p11 *ᶠ ((x -ᶠ (b1 /ᶠ p11)) *ᶠ (x -ᶠ (b1 /ᶠ p11))) := by
    intro x
    let d0 := b1 /ᶠ p11
    have hd0 : p11 *ᶠ d0 = b1 := mul_div_cancel hp11n
    rw [q4kObj_face_zero, q4kObj_face_zero, sq_sub, OrderedField.left_distrib, left_distrib_sub]
    have hmid : p11 *ᶠ (ftwo *ᶠ (x *ᶠ d0)) = ftwo *ᶠ (b1 *ᶠ x) := by
      calc p11 *ᶠ (ftwo *ᶠ (x *ᶠ d0))
          = ftwo *ᶠ (p11 *ᶠ (d0 *ᶠ x)) := by
            rw [mul_left_comm p11 ftwo, OrderedField.mul_comm x d0]
        _ = ftwo *ᶠ ((p11 *ᶠ d0) *ᶠ x) := by rw [OrderedField.mul_assoc]
        _ = ftwo *ᶠ (b1 *ᶠ x) := by rw [hd0]
    have hval0 : p11 *ᶠ (d0 *ᶠ d0) -ᶠ ftwo *ᶠ (b1 *ᶠ d0) = ⁻ᶠ (p11 *ᶠ (d0 *ᶠ d0)) := by
      have hb1d0 : b1 *ᶠ d0 = p11 *ᶠ (d0 *ᶠ d0) := by
        rw [← hd0, OrderedField.mul_assoc]
      rw [hb1d0, ftwo_mul]
      unfold fsub
      rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
    rw [hmid, hval0]
    unfold fsub
    rw [neg_neg]
  have h_shift : d_u -ᶠ (b1 /ᶠ p11) = (p12 /ᶠ p11) *ᶠ m_u := by
    apply mul_left_cancel hp11n
    rw [left_distrib_sub, mul_div_cancel hp11n, ← OrderedField.mul_assoc, mul_div_cancel hp11n, ← h_stat1]
    unfold fsub
    rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ(p11 *ᶠ d_u)),
        ← OrderedField.add_assoc, OrderedField.add_comm (p11 *ᶠ d_u),
        OrderedField.add_assoc, add_right_neg, add_zero]
  have h_feas : Z0 ≤ᶠ d_face := by
    rcases h_dface with ⟨hge, heq⟩ | ⟨_, heq⟩
    · rw [heq]; exact hge
    · rw [heq]; exact OrderedField.le_refl Z0
  have h_face_opt : ∀ d : F, Z0 ≤ᶠ d →
      q4kObj p11 p12 p22 b1 b2 d_face Z0 ≤ᶠ q4kObj p11 p12 p22 b1 b2 d Z0 := by
    intro d hd
    rcases h_dface with ⟨_, heq⟩ | ⟨hle, heq⟩
    · rw [heq]
      apply le_of_sub_nonneg
      rw [h_face_sq d]
      exact OrderedField.mul_nonneg p11 _ (le_of_lt hp11) (sq_nonneg _)
    · rw [heq, q4kObj_face_zero, q4kObj_face_zero]
      rw [zero_mul, mul_zero, mul_zero, mul_zero, sub_zero]
      have hb1_le : b1 ≤ᶠ Z0 := by
        have hm := mul_le_mul_of_nonneg_left hle (le_of_lt hp11)
        rwa [mul_div_cancel hp11n, mul_zero] at hm
      have hneg_b1 : Z0 ≤ᶠ ⁻ᶠ b1 := neg_nonneg_of_nonpos hb1_le
      have hterm2 : Z0 ≤ᶠ ftwo *ᶠ ((⁻ᶠ b1) *ᶠ d) :=
        OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos) (OrderedField.mul_nonneg _ _ hneg_b1 hd)
      have heq_sub : p11 *ᶠ (d *ᶠ d) -ᶠ ftwo *ᶠ (b1 *ᶠ d) =
          p11 *ᶠ (d *ᶠ d) +ᶠ ftwo *ᶠ ((⁻ᶠ b1) *ᶠ d) := by
        unfold fsub; rw [neg_mul, mul_neg]
      rw [heq_sub]
      exact add_nonneg (OrderedField.mul_nonneg _ _ (le_of_lt hp11) (sq_nonneg d)) hterm2
  refine ⟨h_feas, h_face_opt, h_shift, ?_⟩
  intro hb1_nonneg
  have h_df_eq : d_face = b1 /ᶠ p11 := by
    rcases h_dface with ⟨_, heq⟩ | ⟨hle, heq⟩
    · exact heq
    · rw [heq]; exact OrderedField.le_antisymm _ _ hb1_nonneg hle
  have h_excess : q4kObj p11 p12 p22 b1 b2 d_u Z0 -ᶠ q4kObj p11 p12 p22 b1 b2 d_face Z0 =
      p11 *ᶠ ((d_u -ᶠ d_face) *ᶠ (d_u -ᶠ d_face)) := by
    rw [h_df_eq]; exact h_face_sq d_u
  have h_strict : p12 ≠ Z0 →
      q4kObj p11 p12 p22 b1 b2 d_face Z0 <ᶠ q4kObj p11 p12 p22 b1 b2 d_u Z0 := by
    intro hp12
    apply lt_of_sub_pos
    rw [h_excess, h_df_eq, h_shift]
    have hne : (p12 /ᶠ p11) *ᶠ m_u ≠ Z0 :=
      mul_ne_zero (mul_ne_zero hp12 (inv_ne_zero hp11n)) (ne_of_lt h_mu_neg)
    exact OrderedField.mul_pos p11 _ hp11 (sq_pos_of_ne_zero hne)
  have h_dual_eq : (⁻ᶠ p12) *ᶠ d_face -ᶠ b2 =
      ((p11 *ᶠ p22 -ᶠ p12 *ᶠ p12) /ᶠ p11) *ᶠ (⁻ᶠ m_u) := by
    apply mul_left_cancel hp11n
    rw [left_distrib_sub, ← OrderedField.mul_assoc p11 ((p11 *ᶠ p22 -ᶠ p12 *ᶠ p12) /ᶠ p11) (⁻ᶠ m_u),
        mul_div_cancel hp11n]
    have hd_face_mul : p11 *ᶠ ((⁻ᶠ p12) *ᶠ d_face) = (⁻ᶠ p12) *ᶠ b1 := by
      rw [h_df_eq, mul_left_comm p11 (⁻ᶠ p12), mul_div_cancel hp11n]
    rw [hd_face_mul, ← h_stat1, ← h_stat2]
    rw [left_distrib_sub, OrderedField.left_distrib,
        mul_neg, right_distrib_sub, neg_mul, neg_mul, neg_mul, mul_neg]
    have hc1 : p12 *ᶠ (p11 *ᶠ d_u) = p11 *ᶠ (p12 *ᶠ d_u) := mul_left_comm p12 p11 d_u
    have hc2 : p12 *ᶠ (p12 *ᶠ m_u) = (p12 *ᶠ p12) *ᶠ m_u := (OrderedField.mul_assoc p12 p12 m_u).symm
    have hc3 : p11 *ᶠ (p22 *ᶠ m_u) = (p11 *ᶠ p22) *ᶠ m_u := (OrderedField.mul_assoc p11 p22 m_u).symm
    rw [hc1, hc2, hc3]
    let A := p11 *ᶠ (p12 *ᶠ d_u)
    let B := (p12 *ᶠ p12) *ᶠ m_u
    let C := (p11 *ᶠ p22) *ᶠ m_u
    change (⁻ᶠA -ᶠ ⁻ᶠB) -ᶠ (⁻ᶠA +ᶠ C) = ⁻ᶠ(C -ᶠ B)
    unfold fsub
    rw [neg_neg, neg_add, neg_neg, neg_add, neg_neg]
    calc (⁻ᶠA +ᶠ B) +ᶠ (A +ᶠ ⁻ᶠC)
        = (⁻ᶠA +ᶠ A) +ᶠ (B +ᶠ ⁻ᶠC) := by
          rw [OrderedField.add_assoc, add_left_comm B A (⁻ᶠC), ← OrderedField.add_assoc]
      _ = Z0 +ᶠ (B +ᶠ ⁻ᶠC) := by rw [OrderedField.add_left_neg]
      _ = ⁻ᶠC +ᶠ B := by rw [OrderedField.zero_add, OrderedField.add_comm]
  have h_dual_pos : Z0 <ᶠ (⁻ᶠ p12) *ᶠ d_face -ᶠ b2 := by
    rw [h_dual_eq]
    exact OrderedField.mul_pos _ _ (div_pos hdet hp11) (neg_pos_of_neg h_mu_neg)
  have h_global : ∀ d m : F, Z0 ≤ᶠ m →
      q4kObj p11 p12 p22 b1 b2 d_face Z0 ≤ᶠ q4kObj p11 p12 p22 b1 b2 d m := by
    intro d m hm
    apply le_of_sub_nonneg
    have h_decomp : q4kObj p11 p12 p22 b1 b2 d m -ᶠ q4kObj p11 p12 p22 b1 b2 d_face Z0 =
        quadForm p11 (⁻ᶠ p12) p22 (d -ᶠ d_face) m +ᶠ
        ftwo *ᶠ (((⁻ᶠ p12) *ᶠ d_face -ᶠ b2) *ᶠ m) := by
      have hsh := quadForm_shift_identity p11 (⁻ᶠ p12) p22 d_face Z0 d m
      rw [sub_zero] at hsh
      have hd_face_b1 : p11 *ᶠ d_face = b1 := by rw [h_df_eq]; exact mul_div_cancel hp11n
      have hbil : bilinForm p11 (⁻ᶠ p12) p22 d_face Z0 d m =
          b1 *ᶠ d +ᶠ ((⁻ᶠ p12) *ᶠ d_face) *ᶠ m := by
        unfold bilinForm
        rw [mul_zero, mul_zero, add_zero, add_zero, hd_face_b1]
      have hq0 : quadForm p11 (⁻ᶠ p12) p22 d_face Z0 = p11 *ᶠ (d_face *ᶠ d_face) := by
        unfold quadForm
        simp only [mul_zero, add_zero]
      have hval0 : q4kObj p11 p12 p22 b1 b2 d_face Z0 = ⁻ᶠ (p11 *ᶠ (d_face *ᶠ d_face)) := by
        rw [q4kObj_face_zero]
        have hb1d : b1 *ᶠ d_face = p11 *ᶠ (d_face *ᶠ d_face) := by
          rw [← hd_face_b1, OrderedField.mul_assoc]
        rw [hb1d, ftwo_mul]
        unfold fsub
        rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
      rw [hbil, hq0] at hsh
      rw [hsh, q4kObj_eq_blockObj, hval0]
      unfold blockObj
      rw [right_distrib_sub, left_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib]
      let Q := quadForm p11 (⁻ᶠ p12) p22 d m
      let X := ftwo *ᶠ (b1 *ᶠ d)
      let Y := ftwo *ᶠ (((⁻ᶠ p12) *ᶠ d_face) *ᶠ m)
      let Z := ftwo *ᶠ (b2 *ᶠ m)
      let W := p11 *ᶠ (d_face *ᶠ d_face)
      change (Q -ᶠ (X +ᶠ Z)) -ᶠ (⁻ᶠ W) = ((Q -ᶠ (X +ᶠ Y)) +ᶠ W) +ᶠ (Y -ᶠ Z)
      unfold fsub
      rw [neg_neg, neg_add, neg_add]
      calc (Q +ᶠ (⁻ᶠX +ᶠ ⁻ᶠZ)) +ᶠ W
          = (Q +ᶠ ⁻ᶠX) +ᶠ (⁻ᶠZ +ᶠ W) := by
            rw [← OrderedField.add_assoc Q (⁻ᶠX) (⁻ᶠZ),
                OrderedField.add_assoc (Q +ᶠ ⁻ᶠX) (⁻ᶠZ) W]
        _ = (Q +ᶠ ⁻ᶠX) +ᶠ (W +ᶠ ⁻ᶠZ) := by rw [OrderedField.add_comm (⁻ᶠZ) W]
        _ = (Q +ᶠ ⁻ᶠX) +ᶠ (W +ᶠ ((⁻ᶠY +ᶠ Y) +ᶠ ⁻ᶠZ)) := by
            rw [OrderedField.add_left_neg, OrderedField.zero_add]
        _ = ((Q +ᶠ (⁻ᶠX +ᶠ ⁻ᶠY)) +ᶠ W) +ᶠ (Y +ᶠ ⁻ᶠZ) := by
            rw [OrderedField.add_assoc (⁻ᶠY) Y (⁻ᶠZ),
                add_left_comm W (⁻ᶠY) (Y +ᶠ ⁻ᶠZ),
                ← OrderedField.add_assoc (Q +ᶠ ⁻ᶠX) (⁻ᶠY),
                ← OrderedField.add_assoc (Q +ᶠ ⁻ᶠX +ᶠ ⁻ᶠY) W (Y +ᶠ ⁻ᶠZ),
                OrderedField.add_assoc Q (⁻ᶠX) (⁻ᶠY)]
    rw [h_decomp]
    exact add_nonneg
      (quadForm_nonneg hp22 hdet_neg)
      (OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos)
        (OrderedField.mul_nonneg _ _ (le_of_lt h_dual_pos) hm))
  exact ⟨h_excess, h_strict, h_dual_pos, h_global⟩

end FieldBasics

-- =========================================================================
-- THEOREM 13f: Non-Vacuity Certification on Exact Rationals (QField)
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

theorem theorem13f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, QField.instOrderedFieldQField, OrderedField.zero_ne_one⟩

-- =========================================================================
-- THEOREM 13g: Concrete E18c Byte-Budget, File-Type & Rational Witnesses (0 Axioms)
-- =========================================================================

def MOSTLY_IQ2_XXS : Nat := 19
def MOSTLY_BF16 : Nat := 32

theorem theorem13g_concrete_e18c_witnesses :
    -- (1) Exact E18c byte budget: strictly < 10.0000 GiB (10,737,418,240 B),
    --     residual = 153,888 B, savings = 5,963,776 <= 6,117,664 B:
    ((10735560416 : Int) - 5 * 851968 + 3 * 1703936 + 851968 = 10737264352 ∧
     (10737264352 : Int) < 10737418240 ∧
     (10737418240 : Int) - 10737264352 = 153888 ∧
     (5963776 : Int) ≤ 6117664 ∧
     (5963776 : Int) + 153888 = 6117664) ∧
    -- (2) GGUF file_type integrity: MOSTLY_IQ2_XXS (19) != MOSTLY_BF16 (32):
    (MOSTLY_IQ2_XXS = 19 ∧ MOSTLY_IQ2_XXS ≠ MOSTLY_BF16) ∧
    -- (3) Concrete rational witness for T13b & T13c:
    --     a = 10, b = 8, c = 10, u = 1, v = 1 => det = 36 > 0, rho^2 = b^2/(ac) = 64/100 = 16/25,
    --     ||q*||_H^2 = 36, e = (4/5, 4/5), 25*||e||_H^2 = 576 = 16 * 36, p1 = 36/10 < 10:
    ((10 : Int) * 10 - 8 * 8 = 36 ∧
     (8 : Int) * 8 * 25 = 16 * (10 * 10) ∧
     (10 : Int) * 1 * 1 + 2 * 8 * 1 * 1 + 10 * 1 * 1 = 36 ∧
     (10 : Int) * 4 * 4 + 2 * 8 * 4 * 4 + 10 * 4 * 4 = 16 * 36 ∧
     (36 : Int) < 10 * 10) ∧
    -- (4) Concrete counterfactual gating regret witness for T13d:
    --     lq_cand = 10, lu_s2 = 9, lq_s2 = 14 => lu_s2 < lq_cand yet regret = +4 > 0:
    ((9 : Int) < 10 ∧ (10 : Int) < 14 ∧ (14 : Int) - 10 = 4) ∧
    -- (5) Concrete Q4_K 2D KKT boundary-face win witness for T13e:
    --     p11 = 2, p12 = 1, p22 = 2, d_u = 1, m_u = -2 => b1 = 4, b2 = -5, d_face = 2,
    --     f(d_face, 0) = -8 < -6 = f(d_u, 0), excess = 2 = p11*(d_u - d_face)^2 > 0:
    ((2 : Int) * 2 - 1 * 1 = 3 ∧
     (2 : Int) * 1 - 1 * (-2) = 4 ∧
     (-1 : Int) * 1 + 2 * (-2) = -5 ∧
     (2 : Int) * 2 * 2 - 2 * 4 * 2 = -8 ∧
     (2 : Int) * 1 * 1 - 2 * 4 * 1 = -6 ∧
     (-6 : Int) - (-8) = 2 * (1 - 2) * (1 - 2)) := by
  decide

#print axioms theorem13a_exact_block_newton_completion_of_squares
#print axioms theorem13b_diagonal_proxy_exact_energy_loss_law
#print axioms theorem13c_schur_precision_conditional_tightness
#print axioms theorem13d_deployed_stream_fallback_optimality
#print axioms multiblock_deployed_gate_monotone
#print axioms theorem13e_q4k_2d_kkt_boundary_face_optimality
#print axioms theorem13f_qfield_nonvacuity
#print axioms theorem13g_concrete_e18c_witnesses

end SchurCDQDeployedOracle
