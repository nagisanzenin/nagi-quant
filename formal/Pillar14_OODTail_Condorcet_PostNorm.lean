/-
  Pillar14_OODTail_Condorcet_PostNorm.lean
  Formal Verification of Two-Domain OOD QEP & Ledoit-Wolf Shrinkage, Heavy-Tail Chain
  Survival Dispersion, Condorcet maj@3 Phase Transition & Frontier Compression,
  Finite-Sample Rockafellar-Uryasev CVaR / Bounded Huber-Tail / Zero-Shrinkage FKL-RKL
  Equilibrium, and Post-Norm / Sigmoid-Gate Rotation Obstruction vs Bilinear Gauges:

    T14a. Two-Domain QEP OOD Drift-Misalignment, Minimax Zero-QEP Optimality, and
          Ledoit-Wolf OOD Off-Diagonal Shrinkage Completion of Squares
    T14b. Heavy-Tail Chain Survival Dispersion Penalty & Inductive K-Pair Chain Theorem
    T14c. Condorcet maj@3 Phase Transition (p = 1/2) & Strict Near-Ceiling Frontier
          Gap Compression (p >= 5/6)
    T14d. Finite-List Rockafellar-Uryasev CVaR Variational Upper Bound (+ Tightness),
          Bounded Huber-Tail Slope Domination, and Zero-Shrinkage FKL/RKL Balance
    T14e. Exact 2x2 Post-Norm & Sigmoid-Gate Orthogonal-Diagonal Commutation Defect
          (||QD - DQ||_F^2 = 2 s^2 (g1 - g2)^2) & Exact Bilinear SwiGLU / GQA V<->O Gauges
    T14f. Non-Vacuity Certification on Exact Rationals (QField)
    T14g. Concrete Plan S1a Byte-Budget, gold_n3 Condorcet Compression, Huber-Tail vs
          CVaR Slope, and 18.1x SNR Jump Witnesses (0 Axioms via `decide`)

  Zero external dependencies (pure Lean 4.37.1 core), zero unproved placeholders,
  zero custom axioms.
-/

namespace Pillar14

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
def ffive : F := OrderedField.add fthree ftwo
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

def fpow (x : F) : Nat → F
  | 0 => O1
  | k + 1 => fpow x k *ᶠ x

noncomputable def fmax (a b : F) : F :=
  @ite F (a ≤ᶠ b) (Classical.propDecidable _) b a

noncomputable def fmin (a b : F) : F :=
  @ite F (a ≤ᶠ b) (Classical.propDecidable _) a b

noncomputable def fpos (x : F) : F := fmax Z0 x
noncomputable def fabs (x : F) : F := fmax x (⁻ᶠ x)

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

theorem ftwo_mul (a : F) : ftwo *ᶠ a = a +ᶠ a := by
  unfold ftwo; rw [right_distrib, OrderedField.one_mul]

theorem fthree_mul (a : F) : fthree *ᶠ a = ftwo *ᶠ a +ᶠ a := by
  unfold fthree; rw [right_distrib, OrderedField.one_mul]

theorem sq_add (x y : F) : (x +ᶠ y) *ᶠ (x +ᶠ y) = x *ᶠ x +ᶠ ftwo *ᶠ (x *ᶠ y) +ᶠ y *ᶠ y := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm y x, ftwo_mul,
      OrderedField.add_assoc (x *ᶠ x), ← OrderedField.add_assoc (x *ᶠ y) (x *ᶠ y),
      ← OrderedField.add_assoc (x *ᶠ x)]

theorem sq_sub (x y : F) : (x -ᶠ y) *ᶠ (x -ᶠ y) = x *ᶠ x -ᶠ ftwo *ᶠ (x *ᶠ y) +ᶠ y *ᶠ y := by
  unfold fsub
  rw [sq_add x (⁻ᶠy), mul_neg, mul_neg, neg_mul_neg]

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

theorem add_lt_add_of_le_of_lt {a b c d : F} (h1 : a ≤ᶠ b) (h2 : c <ᶠ d) : a +ᶠ c <ᶠ b +ᶠ d :=
  lt_of_le_of_lt (add_le_add_right h1 c) (add_lt_add_left h2 b)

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

theorem neg_nonpos_of_nonneg {a : F} (ha : Z0 ≤ᶠ a) : ⁻ᶠa ≤ᶠ Z0 := by
  have h := add_le_add_right ha (⁻ᶠa)
  rwa [OrderedField.zero_add, add_right_neg] at h

theorem sub_sub_sub_cancel (c a b : F) : (c -ᶠ a) -ᶠ (c -ᶠ b) = b -ᶠ a := by
  unfold fsub
  rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ c) b,
      ← OrderedField.add_assoc, add_right_comm c (⁻ᶠ a) b,
      OrderedField.add_assoc (c +ᶠ b), OrderedField.add_comm (⁻ᶠ a) (⁻ᶠ c),
      ← OrderedField.add_assoc (c +ᶠ b) (⁻ᶠ c), add_right_comm c b (⁻ᶠ c),
      add_right_neg, OrderedField.zero_add]

theorem sub_le_sub_left {a b : F} (c : F) (h : a ≤ᶠ b) : c -ᶠ b ≤ᶠ c -ᶠ a := by
  apply le_of_sub_nonneg
  rw [sub_sub_sub_cancel]
  exact sub_nonneg_of_le h

theorem sub_lt_sub_left {a b : F} (c : F) (h : a <ᶠ b) : c -ᶠ b <ᶠ c -ᶠ a := by
  apply lt_of_sub_pos
  rw [sub_sub_sub_cancel]
  exact sub_pos_of_lt h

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

theorem div_le_one_of_le {a b : F} (hb : Z0 <ᶠ b) (hab : a ≤ᶠ b) : a /ᶠ b ≤ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_le_mul_of_nonneg_right hab (le_of_lt (inv_pos hb))
  rwa [OrderedField.mul_inv_cancel b hbn] at h

theorem div_lt_one_of_lt {a b : F} (hb : Z0 <ᶠ b) (hab : a <ᶠ b) : a /ᶠ b <ᶠ O1 := by
  have hbn : b ≠ Z0 := (ne_of_lt hb).symm
  have h := mul_lt_mul_of_pos_right hab (inv_pos hb)
  rwa [OrderedField.mul_inv_cancel b hbn] at h

-- -------------------------------------------------------------------------
-- Lattice Primitives (fmax, fmin, fpos, fabs) & Power Lemmas
-- -------------------------------------------------------------------------

theorem fmax_eq_right {a b : F} (h : a ≤ᶠ b) : fmax a b = b := by
  unfold fmax; simp only [h, ↓reduceIte]

theorem fmax_eq_left {a b : F} (h : b ≤ᶠ a) : fmax a b = a := by
  unfold fmax
  by_cases hab : a ≤ᶠ b
  · simp only [hab, ↓reduceIte]; exact OrderedField.le_antisymm b a h hab
  · simp only [hab, ↓reduceIte]

theorem le_fmax_left (a b : F) : a ≤ᶠ fmax a b := by
  rcases OrderedField.le_total a b with h | h
  · rw [fmax_eq_right h]; exact h
  · rw [fmax_eq_left h]; exact OrderedField.le_refl a

theorem le_fmax_right (a b : F) : b ≤ᶠ fmax a b := by
  rcases OrderedField.le_total a b with h | h
  · rw [fmax_eq_right h]; exact OrderedField.le_refl b
  · rw [fmax_eq_left h]; exact h

theorem fmin_eq_left {a b : F} (h : a ≤ᶠ b) : fmin a b = a := by
  unfold fmin; simp only [h, ↓reduceIte]

theorem fmin_eq_right {a b : F} (h : b ≤ᶠ a) : fmin a b = b := by
  unfold fmin
  by_cases hab : a ≤ᶠ b
  · simp only [hab, ↓reduceIte]; exact OrderedField.le_antisymm a b hab h
  · simp only [hab, ↓reduceIte]

theorem fmin_le_left (a b : F) : fmin a b ≤ᶠ a := by
  rcases OrderedField.le_total a b with h | h
  · rw [fmin_eq_left h]; exact OrderedField.le_refl a
  · rw [fmin_eq_right h]; exact h

theorem fmin_le_right (a b : F) : fmin a b ≤ᶠ b := by
  rcases OrderedField.le_total a b with h | h
  · rw [fmin_eq_left h]; exact h
  · rw [fmin_eq_right h]; exact OrderedField.le_refl b

theorem le_fmin {a b c : F} (ha : c ≤ᶠ a) (hb : c ≤ᶠ b) : c ≤ᶠ fmin a b := by
  rcases OrderedField.le_total a b with h | h
  · rw [fmin_eq_left h]; exact ha
  · rw [fmin_eq_right h]; exact hb

theorem zero_le_fpos (x : F) : Z0 ≤ᶠ fpos x := le_fmax_left Z0 x
theorem le_fpos (x : F) : x ≤ᶠ fpos x := le_fmax_right Z0 x
theorem fpos_of_nonneg {x : F} (h : Z0 ≤ᶠ x) : fpos x = x := fmax_eq_right h
theorem fpos_of_nonpos {x : F} (h : x ≤ᶠ Z0) : fpos x = Z0 := fmax_eq_left h

theorem fabs_of_nonneg {x : F} (h : Z0 ≤ᶠ x) : fabs x = x := by
  unfold fabs
  exact fmax_eq_left (OrderedField.le_trans (⁻ᶠ x) Z0 x (neg_nonpos_of_nonneg h) h)

theorem fabs_of_nonpos {x : F} (h : x ≤ᶠ Z0) : fabs x = ⁻ᶠ x := by
  unfold fabs
  exact fmax_eq_right (OrderedField.le_trans x Z0 (⁻ᶠ x) h (neg_nonneg_of_nonpos h))

theorem fabs_zero : fabs (Z0 : F) = Z0 := fabs_of_nonneg (OrderedField.le_refl Z0)

theorem fabs_nonneg (x : F) : Z0 ≤ᶠ fabs x := by
  rcases OrderedField.le_total Z0 x with h | h
  · rw [fabs_of_nonneg h]; exact h
  · rw [fabs_of_nonpos h]; exact neg_nonneg_of_nonpos h

theorem fabs_pos_of_ne_zero {x : F} (hx : x ≠ Z0) : Z0 <ᶠ fabs x := by
  rcases OrderedField.le_total Z0 x with h | h
  · rw [fabs_of_nonneg h, OrderedField.lt_iff_le_not_le]
    exact ⟨h, fun hle => hx (OrderedField.le_antisymm x Z0 hle h)⟩
  · rw [fabs_of_nonpos h]
    apply neg_pos_of_neg
    rw [OrderedField.lt_iff_le_not_le]
    exact ⟨h, fun hle => hx (OrderedField.le_antisymm x Z0 h hle)⟩

theorem fpow_nonneg {x : F} (hx : Z0 ≤ᶠ x) : ∀ n : Nat, Z0 ≤ᶠ fpow x n
  | 0 => le_of_lt zero_lt_one
  | k + 1 => OrderedField.mul_nonneg _ _ (fpow_nonneg hx k) hx

theorem fpow_pos {x : F} (hx : Z0 <ᶠ x) : ∀ n : Nat, Z0 <ᶠ fpow x n
  | 0 => zero_lt_one
  | k + 1 => OrderedField.mul_pos _ _ (fpow_pos hx k) hx

theorem fpow_sq_eq_fpow_two_mul (x : F) : ∀ k : Nat, fpow (x *ᶠ x) k = fpow x (2 * k)
  | 0 => rfl
  | k + 1 => by
    change fpow (x *ᶠ x) k *ᶠ (x *ᶠ x) = (fpow x (2 * k) *ᶠ x) *ᶠ x
    rw [fpow_sq_eq_fpow_two_mul x k, OrderedField.mul_assoc]

theorem fpow_lt_fpow_of_nonneg_lt {a b : F} (ha : Z0 ≤ᶠ a) (hab : a <ᶠ b) :
    ∀ k : Nat, 1 ≤ k → fpow a k <ᶠ fpow b k
  | 0, h => False.elim (Nat.not_succ_le_zero 0 h)
  | 1, _ => by dsimp [fpow]; rw [OrderedField.one_mul, OrderedField.one_mul]; exact hab
  | k + 2, _ => by
    have ih := fpow_lt_fpow_of_nonneg_lt ha hab (k + 1) (Nat.succ_le_succ (Nat.zero_le k))
    have hb : Z0 <ᶠ b := lt_of_le_of_lt ha hab
    have hfa : Z0 ≤ᶠ fpow a (k + 1) := fpow_nonneg ha (k + 1)
    dsimp [fpow]
    exact lt_of_le_of_lt
      (mul_le_mul_of_nonneg_left (le_of_lt hab) hfa)
      (mul_lt_mul_of_pos_right ih hb)

-- =========================================================================
-- THEOREM 14a: Two-Domain QEP OOD Drift-Misalignment, Minimax Zero-QEP,
--              and Ledoit-Wolf OOD Off-Diagonal Shrinkage
-- =========================================================================

def eOod (e0 d_cal alpha c : F) : F :=
  e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal -ᶠ ftwo *ᶠ (alpha *ᶠ c)

theorem eOod_zero (e0 d_cal c : F) : eOod e0 d_cal Z0 c = e0 := by
  unfold eOod
  rw [zero_mul, zero_mul, add_zero, zero_mul, mul_zero, sub_zero]

theorem theorem14a_qep_ood_degradation_and_minimax_zero
    (e0 d_cal c_max : F)
    (hd : Z0 <ᶠ d_cal) (hcmax : Z0 <ᶠ c_max) :
    -- (a) Misaligned / orthogonal OOD drift (C <= 0): every alpha > 0 strictly degrades vs Zero-QEP
    (∀ alpha c : F, c ≤ᶠ Z0 → Z0 <ᶠ alpha →
      eOod e0 d_cal Z0 c <ᶠ eOod e0 d_cal alpha c) ∧
    -- (b) Weakly aligned OOD drift (0 < C and 2C < D_cal): full QEP (alpha = 1) strictly loses to Zero-QEP
    (∀ c : F, Z0 <ᶠ c → ftwo *ᶠ c <ᶠ d_cal →
      eOod e0 d_cal Z0 c <ᶠ eOod e0 d_cal O1 c) ∧
    -- (c) Minimax Zero-QEP Optimality over signed uncertainty C in {-c_max, +c_max}:
    --     exact worst-case formula E_0 + alpha^2 D_cal + 2 |alpha| c_max,
    --     value E_0 at alpha = 0, global optimality, and strict unique optimality at alpha* = 0
    (∀ alpha : F,
      fmax (eOod e0 d_cal alpha c_max) (eOod e0 d_cal alpha (⁻ᶠ c_max)) =
        e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ (fabs alpha *ᶠ c_max)) ∧
    (fmax (eOod e0 d_cal Z0 c_max) (eOod e0 d_cal Z0 (⁻ᶠ c_max)) = e0) ∧
    (∀ alpha : F,
      e0 ≤ᶠ fmax (eOod e0 d_cal alpha c_max) (eOod e0 d_cal alpha (⁻ᶠ c_max))) ∧
    (∀ alpha : F, alpha ≠ Z0 →
      e0 <ᶠ fmax (eOod e0 d_cal alpha c_max) (eOod e0 d_cal alpha (⁻ᶠ c_max))) := by
  have h_part_a : ∀ alpha c : F, c ≤ᶠ Z0 → Z0 <ᶠ alpha →
      eOod e0 d_cal Z0 c <ᶠ eOod e0 d_cal alpha c := by
    intro alpha c hc halpha
    rw [eOod_zero]
    apply lt_of_sub_pos
    have hdiff : eOod e0 d_cal alpha c -ᶠ e0 =
        (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ (alpha *ᶠ (⁻ᶠ c)) := by
      unfold eOod fsub
      rw [mul_neg, mul_neg,
          OrderedField.add_comm e0 ((alpha *ᶠ alpha) *ᶠ d_cal),
          OrderedField.add_assoc ((alpha *ᶠ alpha) *ᶠ d_cal) e0,
          OrderedField.add_assoc ((alpha *ᶠ alpha) *ᶠ d_cal),
          add_right_comm e0 (⁻ᶠ (ftwo *ᶠ (alpha *ᶠ c))) (⁻ᶠ e0),
          add_right_neg, OrderedField.zero_add]
    rw [hdiff]
    exact add_pos_of_pos_of_nonneg
      (OrderedField.mul_pos _ _ (OrderedField.mul_pos alpha alpha halpha halpha) hd)
      (OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos)
        (OrderedField.mul_nonneg _ _ (le_of_lt halpha) (neg_nonneg_of_nonpos hc)))
  have h_part_b : ∀ c : F, Z0 <ᶠ c → ftwo *ᶠ c <ᶠ d_cal →
      eOod e0 d_cal Z0 c <ᶠ eOod e0 d_cal O1 c := by
    intro c _ h2c
    rw [eOod_zero]
    apply lt_of_sub_pos
    have hdiff : eOod e0 d_cal O1 c -ᶠ e0 = d_cal -ᶠ ftwo *ᶠ c := by
      unfold eOod
      rw [OrderedField.one_mul, OrderedField.one_mul, OrderedField.one_mul]
      unfold fsub
      rw [OrderedField.add_comm e0 d_cal,
          OrderedField.add_assoc d_cal e0,
          OrderedField.add_assoc d_cal,
          add_right_comm e0 (⁻ᶠ (ftwo *ᶠ c)) (⁻ᶠ e0),
          add_right_neg, OrderedField.zero_add]
    rw [hdiff]
    exact sub_pos_of_lt h2c
  have h_wc_formula : ∀ alpha : F,
      fmax (eOod e0 d_cal alpha c_max) (eOod e0 d_cal alpha (⁻ᶠ c_max)) =
        e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ (fabs alpha *ᶠ c_max) := by
    intro alpha
    have hneg_ood : eOod e0 d_cal alpha (⁻ᶠ c_max) =
        e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ (alpha *ᶠ c_max) := by
      unfold eOod fsub
      rw [mul_neg, mul_neg, neg_neg]
    rcases OrderedField.le_total Z0 alpha with hge | hle
    · have hterm_nn : Z0 ≤ᶠ ftwo *ᶠ (alpha *ᶠ c_max) :=
        OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos)
          (OrderedField.mul_nonneg _ _ hge (le_of_lt hcmax))
      have hcmp : eOod e0 d_cal alpha c_max ≤ᶠ eOod e0 d_cal alpha (⁻ᶠ c_max) := by
        rw [hneg_ood]
        unfold eOod fsub
        exact OrderedField.add_le_add_left _ _ (e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal)
          (OrderedField.le_trans _ Z0 _ (neg_nonpos_of_nonneg hterm_nn) hterm_nn)
      rw [fmax_eq_right hcmp, hneg_ood, fabs_of_nonneg hge]
    · have hneg_a : Z0 ≤ᶠ ⁻ᶠ alpha := neg_nonneg_of_nonpos hle
      have hterm_nn : Z0 ≤ᶠ ftwo *ᶠ ((⁻ᶠ alpha) *ᶠ c_max) :=
        OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos)
          (OrderedField.mul_nonneg _ _ hneg_a (le_of_lt hcmax))
      have hpos_ood : eOod e0 d_cal alpha c_max =
          e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ ((⁻ᶠ alpha) *ᶠ c_max) := by
        unfold eOod fsub
        rw [neg_mul, mul_neg]
      have hneg_ood2 : eOod e0 d_cal alpha (⁻ᶠ c_max) =
          e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ⁻ᶠ (ftwo *ᶠ ((⁻ᶠ alpha) *ᶠ c_max)) := by
        rw [hneg_ood, neg_mul, mul_neg, neg_neg]
      have hcmp : eOod e0 d_cal alpha (⁻ᶠ c_max) ≤ᶠ eOod e0 d_cal alpha c_max := by
        rw [hpos_ood, hneg_ood2]
        exact OrderedField.add_le_add_left _ _ (e0 +ᶠ (alpha *ᶠ alpha) *ᶠ d_cal)
          (OrderedField.le_trans _ Z0 _ (neg_nonpos_of_nonneg hterm_nn) hterm_nn)
      rw [fmax_eq_left hcmp, hpos_ood, fabs_of_nonpos hle]
  have h_wc_zero : fmax (eOod e0 d_cal Z0 c_max) (eOod e0 d_cal Z0 (⁻ᶠ c_max)) = e0 := by
    rw [h_wc_formula Z0, fabs_zero, zero_mul, zero_mul, zero_mul, mul_zero, add_zero, add_zero]
  have h_wc_ge : ∀ alpha : F,
      e0 ≤ᶠ fmax (eOod e0 d_cal alpha c_max) (eOod e0 d_cal alpha (⁻ᶠ c_max)) := by
    intro alpha
    rw [h_wc_formula alpha, OrderedField.add_assoc]
    have hexcess : Z0 ≤ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ (fabs alpha *ᶠ c_max) :=
      add_nonneg
        (OrderedField.mul_nonneg _ _ (sq_nonneg alpha) (le_of_lt hd))
        (OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos)
          (OrderedField.mul_nonneg _ _ (fabs_nonneg alpha) (le_of_lt hcmax)))
    have h := OrderedField.add_le_add_left Z0 _ e0 hexcess
    rwa [add_zero] at h
  have h_wc_strict : ∀ alpha : F, alpha ≠ Z0 →
      e0 <ᶠ fmax (eOod e0 d_cal alpha c_max) (eOod e0 d_cal alpha (⁻ᶠ c_max)) := by
    intro alpha hne
    rw [h_wc_formula alpha, OrderedField.add_assoc]
    have hexcess : Z0 <ᶠ (alpha *ᶠ alpha) *ᶠ d_cal +ᶠ ftwo *ᶠ (fabs alpha *ᶠ c_max) :=
      add_pos
        (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hne) hd)
        (OrderedField.mul_pos _ _ ftwo_pos
          (OrderedField.mul_pos _ _ (fabs_pos_of_ne_zero hne) hcmax))
    have h := add_lt_add_left hexcess e0
    rwa [add_zero] at h
  exact ⟨h_part_a, h_part_b, h_wc_formula, h_wc_zero, h_wc_ge, h_wc_strict⟩

def oodShrinkRisk (s v rho eta : F) : F :=
  ((O1 -ᶠ eta -ᶠ rho) *ᶠ (O1 -ᶠ eta -ᶠ rho)) *ᶠ s +ᶠ ((O1 -ᶠ eta) *ᶠ (O1 -ᶠ eta)) *ᶠ v

theorem theorem14a_ledoit_wolf_ood_shrinkage
    (s v rho eta : F)
    (hs : Z0 <ᶠ s) (hv : Z0 <ᶠ v)
    (hrho0 : Z0 ≤ᶠ rho) (hrho1 : rho ≤ᶠ O1) :
    let eta_star := (v +ᶠ (O1 -ᶠ rho) *ᶠ s) /ᶠ (s +ᶠ v)
    -- (1) Optimal OOD shrinkage weight lies in (0, 1]
    (Z0 <ᶠ eta_star ∧ eta_star ≤ᶠ O1) ∧
    -- (2) Exact completion-of-squares identity R(eta) = R(eta*) + (S + V) (eta - eta*)^2
    (oodShrinkRisk s v rho eta =
      oodShrinkRisk s v rho eta_star +ᶠ (s +ᶠ v) *ᶠ ((eta -ᶠ eta_star) *ᶠ (eta -ᶠ eta_star))) ∧
    -- (3) Global optimality R(eta*) <= R(eta) for every eta
    (oodShrinkRisk s v rho eta_star ≤ᶠ oodShrinkRisk s v rho eta) ∧
    -- (4) Strictly beats unshrunk empirical Hessian (eta = 0) whenever V + (1 - rho) S > 0
    (Z0 <ᶠ v +ᶠ (O1 -ᶠ rho) *ᶠ s → oodShrinkRisk s v rho eta_star <ᶠ oodShrinkRisk s v rho Z0) ∧
    -- (5) Strictly beats pure diagonal (eta = 1) whenever OOD off-diagonal alignment rho > 0
    (Z0 <ᶠ rho → oodShrinkRisk s v rho eta_star <ᶠ oodShrinkRisk s v rho O1) := by
  intro eta_star
  have hsv_pos : Z0 <ᶠ s +ᶠ v := add_pos hs hv
  have hsv_ne : s +ᶠ v ≠ Z0 := (ne_of_lt hsv_pos).symm
  have hnum_pos : Z0 <ᶠ v +ᶠ (O1 -ᶠ rho) *ᶠ s :=
    add_pos_of_pos_of_nonneg hv
      (OrderedField.mul_nonneg _ _ (sub_nonneg_of_le hrho1) (le_of_lt hs))
  have heta_pos : Z0 <ᶠ eta_star := div_pos hnum_pos hsv_pos
  have hnum_le_den : v +ᶠ (O1 -ᶠ rho) *ᶠ s ≤ᶠ s +ᶠ v := by
    apply le_of_sub_nonneg
    have hdiff : (s +ᶠ v) -ᶠ (v +ᶠ (O1 -ᶠ rho) *ᶠ s) = rho *ᶠ s := by
      rw [right_distrib_sub, OrderedField.one_mul]
      unfold fsub
      rw [neg_add, neg_add, neg_neg, OrderedField.add_comm s v,
          OrderedField.add_assoc v s, add_left_comm s (⁻ᶠ v),
          ← OrderedField.add_assoc v (⁻ᶠ v), add_right_neg, OrderedField.zero_add,
          ← OrderedField.add_assoc s (⁻ᶠ s), add_right_neg, OrderedField.zero_add]
    rw [hdiff]
    exact OrderedField.mul_nonneg rho s hrho0 (le_of_lt hs)
  have heta_le_one : eta_star ≤ᶠ O1 := div_le_one_of_le hsv_pos hnum_le_den
  have h1_sub_eta : O1 -ᶠ eta_star = (rho *ᶠ s) /ᶠ (s +ᶠ v) := by
    apply mul_left_cancel hsv_ne
    rw [left_distrib_sub, mul_one, mul_div_cancel hsv_ne, mul_div_cancel hsv_ne,
        right_distrib_sub, OrderedField.one_mul]
    unfold fsub
    rw [neg_add, neg_add, neg_neg, OrderedField.add_comm s v,
        OrderedField.add_assoc v s, add_left_comm s (⁻ᶠ v),
        ← OrderedField.add_assoc v (⁻ᶠ v), add_right_neg, OrderedField.zero_add,
        ← OrderedField.add_assoc s (⁻ᶠ s), add_right_neg, OrderedField.zero_add]
  have h_cross_zero : (O1 -ᶠ eta_star -ᶠ rho) *ᶠ s +ᶠ (O1 -ᶠ eta_star) *ᶠ v = Z0 := by
    apply mul_left_cancel hsv_ne
    rw [mul_zero, OrderedField.left_distrib]
    have hA : (s +ᶠ v) *ᶠ ((O1 -ᶠ eta_star -ᶠ rho) *ᶠ s) = ⁻ᶠ ((rho *ᶠ v) *ᶠ s) := by
      have hsub_eq : (s +ᶠ v) *ᶠ (O1 -ᶠ eta_star -ᶠ rho) = ⁻ᶠ (rho *ᶠ v) := by
        rw [left_distrib_sub, h1_sub_eta, mul_div_cancel hsv_ne,
            right_distrib, OrderedField.mul_comm s rho, OrderedField.mul_comm v rho]
        unfold fsub
        rw [neg_add, ← OrderedField.add_assoc, add_right_neg, OrderedField.zero_add]
      rw [← OrderedField.mul_assoc, hsub_eq, neg_mul]
    have hB : (s +ᶠ v) *ᶠ ((O1 -ᶠ eta_star) *ᶠ v) = (rho *ᶠ s) *ᶠ v := by
      rw [← OrderedField.mul_assoc, h1_sub_eta, mul_div_cancel hsv_ne]
    rw [hA, hB]
    have hcomm : (rho *ᶠ v) *ᶠ s = (rho *ᶠ s) *ᶠ v := mul_right_comm rho v s
    rw [hcomm, OrderedField.add_left_neg]
  have h_comp : ∀ x : F,
      oodShrinkRisk s v rho x =
      oodShrinkRisk s v rho eta_star +ᶠ (s +ᶠ v) *ᶠ ((x -ᶠ eta_star) *ᶠ (x -ᶠ eta_star)) := by
    intro x
    let d := x -ᶠ eta_star
    let A := O1 -ᶠ eta_star -ᶠ rho
    let B := O1 -ᶠ eta_star
    have hBx : O1 -ᶠ x = B -ᶠ d := by
      change O1 -ᶠ x = (O1 -ᶠ eta_star) -ᶠ (x -ᶠ eta_star)
      unfold fsub
      rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ x) eta_star,
          OrderedField.add_assoc O1 (⁻ᶠ eta_star), ← OrderedField.add_assoc (⁻ᶠ eta_star) eta_star,
          OrderedField.add_left_neg, OrderedField.zero_add]
    have hAx : O1 -ᶠ x -ᶠ rho = A -ᶠ d := by
      change (O1 -ᶠ x) -ᶠ rho = (B -ᶠ rho) -ᶠ d
      rw [hBx]
      unfold fsub
      rw [OrderedField.add_assoc, OrderedField.add_comm (⁻ᶠ d) (⁻ᶠ rho), ← OrderedField.add_assoc]
    have hsqA : ((A -ᶠ d) *ᶠ (A -ᶠ d)) *ᶠ s =
        ((A *ᶠ A) *ᶠ s -ᶠ ftwo *ᶠ (A *ᶠ d) *ᶠ s) +ᶠ (d *ᶠ d) *ᶠ s := by
      rw [sq_sub A d, right_distrib, right_distrib_sub]
    have hsqB : ((B -ᶠ d) *ᶠ (B -ᶠ d)) *ᶠ v =
        ((B *ᶠ B) *ᶠ v -ᶠ ftwo *ᶠ (B *ᶠ d) *ᶠ v) +ᶠ (d *ᶠ d) *ᶠ v := by
      rw [sq_sub B d, right_distrib, right_distrib_sub]
    unfold oodShrinkRisk
    rw [hAx, hBx, hsqA, hsqB]
    have hlin : ftwo *ᶠ (A *ᶠ d) *ᶠ s +ᶠ ftwo *ᶠ (B *ᶠ d) *ᶠ v = Z0 := by
      have h1 : ftwo *ᶠ (A *ᶠ d) *ᶠ s = (ftwo *ᶠ d) *ᶠ (A *ᶠ s) := by
        calc ftwo *ᶠ (A *ᶠ d) *ᶠ s
            = (ftwo *ᶠ (d *ᶠ A)) *ᶠ s := by rw [OrderedField.mul_comm A d]
          _ = ((ftwo *ᶠ d) *ᶠ A) *ᶠ s := by rw [OrderedField.mul_assoc ftwo d A]
          _ = (ftwo *ᶠ d) *ᶠ (A *ᶠ s) := OrderedField.mul_assoc _ _ _
      have h2 : ftwo *ᶠ (B *ᶠ d) *ᶠ v = (ftwo *ᶠ d) *ᶠ (B *ᶠ v) := by
        calc ftwo *ᶠ (B *ᶠ d) *ᶠ v
            = (ftwo *ᶠ (d *ᶠ B)) *ᶠ v := by rw [OrderedField.mul_comm B d]
          _ = ((ftwo *ᶠ d) *ᶠ B) *ᶠ v := by rw [OrderedField.mul_assoc ftwo d B]
          _ = (ftwo *ᶠ d) *ᶠ (B *ᶠ v) := OrderedField.mul_assoc _ _ _
      rw [h1, h2, ← OrderedField.left_distrib, h_cross_zero, mul_zero]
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
    rw [hregroup, hlin, sub_zero, ← OrderedField.left_distrib (d *ᶠ d) s v,
        OrderedField.mul_comm (d *ᶠ d) (s +ᶠ v)]
  have h_opt : oodShrinkRisk s v rho eta_star ≤ᶠ oodShrinkRisk s v rho eta := by
    rw [h_comp eta]
    have hnn := OrderedField.mul_nonneg _ _ (le_of_lt hsv_pos) (sq_nonneg (eta -ᶠ eta_star))
    have h := OrderedField.add_le_add_left Z0 _ (oodShrinkRisk s v rho eta_star) hnn
    rwa [add_zero] at h
  have h_beat_zero : Z0 <ᶠ v +ᶠ (O1 -ᶠ rho) *ᶠ s →
      oodShrinkRisk s v rho eta_star <ᶠ oodShrinkRisk s v rho Z0 := by
    intro _
    rw [h_comp Z0]
    have hne : Z0 -ᶠ eta_star ≠ Z0 := sub_ne_zero_of_ne (ne_of_lt heta_pos)
    have hpos := OrderedField.mul_pos _ _ hsv_pos (sq_pos_of_ne_zero hne)
    have h := add_lt_add_left hpos (oodShrinkRisk s v rho eta_star)
    rwa [add_zero] at h
  have h_beat_one : Z0 <ᶠ rho →
      oodShrinkRisk s v rho eta_star <ᶠ oodShrinkRisk s v rho O1 := by
    intro hrho_pos
    rw [h_comp O1]
    have hpos_diff : Z0 <ᶠ O1 -ᶠ eta_star := by
      rw [h1_sub_eta]
      exact div_pos (OrderedField.mul_pos rho s hrho_pos hs) hsv_pos
    have hne : O1 -ᶠ eta_star ≠ Z0 := (ne_of_lt hpos_diff).symm
    have hpos := OrderedField.mul_pos _ _ hsv_pos (sq_pos_of_ne_zero hne)
    have h := add_lt_add_left hpos (oodShrinkRisk s v rho eta_star)
    rwa [add_zero] at h
  exact ⟨⟨heta_pos, heta_le_one⟩, h_comp eta, h_opt, h_beat_zero, h_beat_one⟩

-- =========================================================================
-- THEOREM 14b: Heavy-Tail Chain Survival Dispersion Penalty
-- =========================================================================

def pairSurv (p_bar delta : F) : F :=
  (O1 -ᶠ (p_bar +ᶠ delta)) *ᶠ (O1 -ᶠ (p_bar -ᶠ delta))

def chainSurvPairs (p_bar : F) : List F → F
  | [] => O1
  | d :: ds => pairSurv p_bar d *ᶠ chainSurvPairs p_bar ds

theorem pairSurv_identity (p_bar delta : F) :
    pairSurv p_bar delta = (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) -ᶠ delta *ᶠ delta := by
  unfold pairSurv
  rw [sub_add_eq_sub_sub, sub_sub_eq_add, diff_sq]

theorem pairSurv_le_unif (p_bar delta : F) :
    pairSurv p_bar delta ≤ᶠ (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) := by
  rw [pairSurv_identity]
  apply le_of_sub_nonneg
  have heq : (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) -ᶠ
      ((O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) -ᶠ delta *ᶠ delta) = delta *ᶠ delta := by
    rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
  rw [heq]; exact sq_nonneg delta

theorem pairSurv_lt_unif {p_bar delta : F} (hdelta : delta ≠ Z0) :
    pairSurv p_bar delta <ᶠ (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) := by
  rw [pairSurv_identity]
  apply lt_of_sub_pos
  have heq : (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) -ᶠ
      ((O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) -ᶠ delta *ᶠ delta) = delta *ᶠ delta := by
    rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
  rw [heq]; exact sq_pos_of_ne_zero hdelta

theorem chainSurvPairs_le_unif (p_bar : F) :
    ∀ ds : List F,
      (∀ d, d ∈ ds → Z0 ≤ᶠ pairSurv p_bar d) →
      Z0 ≤ᶠ chainSurvPairs p_bar ds ∧
      chainSurvPairs p_bar ds ≤ᶠ fpow ((O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar)) ds.length
  | [], _ => ⟨le_of_lt zero_lt_one, OrderedField.le_refl O1⟩
  | d :: ds, hvalid => by
    have hd : Z0 ≤ᶠ pairSurv p_bar d := hvalid d (List.mem_cons_self ..)
    have htail := chainSurvPairs_le_unif p_bar ds
      (fun x hx => hvalid x (List.mem_cons_of_mem d hx))
    dsimp [chainSurvPairs, List.length, fpow]
    have h1 := OrderedField.mul_nonneg _ _ hd htail.1
    have h2 := OrderedField.le_trans _ _ _
      (mul_le_mul_of_nonneg_left htail.2 hd)
      (mul_le_mul_of_nonneg_right (pairSurv_le_unif p_bar d)
        (fpow_nonneg (sq_nonneg (O1 -ᶠ p_bar)) ds.length))
    rw [OrderedField.mul_comm ((O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar))] at h2
    exact ⟨h1, h2⟩

theorem theorem14b_heterogeneous_kpair_chain_penalty (p_bar : F) :
    ∀ ds : List F,
      (∀ d, d ∈ ds → Z0 ≤ᶠ pairSurv p_bar d) →
      (∃ d, d ∈ ds ∧ d ≠ Z0) →
      chainSurvPairs p_bar ds <ᶠ fpow (O1 -ᶠ p_bar) (2 * ds.length)
  | [], _, ⟨_, hmem, _⟩ => by cases hmem
  | d :: ds, hvalid, ⟨dw, hmem, hdw⟩ => by
    rw [← fpow_sq_eq_fpow_two_mul]
    have hd_nn : Z0 ≤ᶠ pairSurv p_bar d := hvalid d (List.mem_cons_self ..)
    have htail_valid : ∀ x, x ∈ ds → Z0 ≤ᶠ pairSurv p_bar x :=
      fun x hx => hvalid x (List.mem_cons_of_mem d hx)
    have htail_le := chainSurvPairs_le_unif p_bar ds htail_valid
    have hu_pos : Z0 <ᶠ (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) :=
      lt_of_le_of_lt (hvalid dw hmem) (pairSurv_lt_unif hdw)
    dsimp [chainSurvPairs, List.length, fpow]
    rw [OrderedField.mul_comm (fpow _ ds.length)]
    by_cases hd0 : d = Z0
    · have hdw_tail : ∃ x, x ∈ ds ∧ x ≠ Z0 := by
        rcases List.mem_cons.mp hmem with rfl | hrest
        · exact False.elim (hdw hd0)
        · exact ⟨dw, hrest, hdw⟩
      have hih := theorem14b_heterogeneous_kpair_chain_penalty p_bar ds htail_valid hdw_tail
      rw [← fpow_sq_eq_fpow_two_mul] at hih
      have hpair_eq : pairSurv p_bar d = (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) := by
        rw [pairSurv_identity, hd0, mul_zero, sub_zero]
      rw [hpair_eq]
      exact mul_lt_mul_of_pos_left hih hu_pos
    · have hpair_lt : pairSurv p_bar d <ᶠ (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar) :=
        pairSurv_lt_unif hd0
      exact lt_of_le_of_lt
        (mul_le_mul_of_nonneg_left htail_le.2 hd_nn)
        (mul_lt_mul_of_pos_right hpair_lt (fpow_pos hu_pos ds.length))

theorem theorem14b_tail_dispersion_chain_penalty
    (p_bar delta : F) :
    let s_unif := (O1 -ᶠ p_bar) *ᶠ (O1 -ᶠ p_bar)
    let s_disp := pairSurv p_bar delta
    -- (1) Exact dispersion penalty identity (1 - (p + d))(1 - (p - d)) = (1 - p)^2 - d^2
    (s_disp = s_unif -ᶠ delta *ᶠ delta) ∧
    -- (2) Strict 2-step survival drop whenever delta != 0
    (delta ≠ Z0 → s_disp <ᶠ s_unif) ∧
    -- (3) Non-negative survival under valid probability bounds 0 <= p - d <= p + d <= 1
    (Z0 ≤ᶠ p_bar -ᶠ delta → p_bar -ᶠ delta ≤ᶠ p_bar +ᶠ delta → p_bar +ᶠ delta ≤ᶠ O1 →
      Z0 ≤ᶠ s_disp ∧ Z0 ≤ᶠ s_unif) ∧
    -- (4) Inductive K-pair (2K-step) chain survival penalty for every K >= 1
    (Z0 ≤ᶠ p_bar -ᶠ delta → p_bar -ᶠ delta ≤ᶠ p_bar +ᶠ delta → p_bar +ᶠ delta ≤ᶠ O1 →
      delta ≠ Z0 →
      ∀ K : Nat, 1 ≤ K →
        fpow s_disp K <ᶠ fpow s_unif K ∧
        fpow s_unif K = fpow (O1 -ᶠ p_bar) (2 * K)) := by
  intro s_unif s_disp
  have hid : s_disp = s_unif -ᶠ delta *ᶠ delta := pairSurv_identity p_bar delta
  have hlt : delta ≠ Z0 → s_disp <ᶠ s_unif := pairSurv_lt_unif
  have hnn : Z0 ≤ᶠ p_bar -ᶠ delta → p_bar -ᶠ delta ≤ᶠ p_bar +ᶠ delta → p_bar +ᶠ delta ≤ᶠ O1 →
      Z0 ≤ᶠ s_disp ∧ Z0 ≤ᶠ s_unif := by
    intro _ hord htop
    have h1 : Z0 ≤ᶠ O1 -ᶠ (p_bar +ᶠ delta) := sub_nonneg_of_le htop
    have h2 : Z0 ≤ᶠ O1 -ᶠ (p_bar -ᶠ delta) :=
      sub_nonneg_of_le (OrderedField.le_trans _ _ _ hord htop)
    exact ⟨OrderedField.mul_nonneg _ _ h1 h2, sq_nonneg (O1 -ᶠ p_bar)⟩
  refine ⟨hid, hlt, hnn, ?_⟩
  intro hlo hord htop hne K hK
  have hdisp_nn := (hnn hlo hord htop).1
  exact ⟨fpow_lt_fpow_of_nonneg_lt hdisp_nn (hlt hne) K hK,
         fpow_sq_eq_fpow_two_mul (O1 -ᶠ p_bar) K⟩

-- =========================================================================
-- THEOREM 14c: Condorcet maj@3 Phase Transition & Frontier Gap Compression
-- =========================================================================

def maj3 (p : F) : F :=
  fthree *ᶠ (p *ᶠ p) -ᶠ ftwo *ᶠ (p *ᶠ (p *ᶠ p))

theorem maj3_sub_self (p : F) :
    maj3 p -ᶠ p = p *ᶠ ((O1 -ᶠ p) *ᶠ (ftwo *ᶠ p -ᶠ O1)) := by
  unfold maj3
  rw [right_distrib_sub, OrderedField.one_mul,
      left_distrib_sub, left_distrib_sub, mul_one,
      left_distrib_sub]
  have h1 : p *ᶠ (ftwo *ᶠ p) = ftwo *ᶠ (p *ᶠ p) := mul_left_comm p ftwo p
  have h2 : p *ᶠ (p *ᶠ (ftwo *ᶠ p)) = ftwo *ᶠ (p *ᶠ (p *ᶠ p)) := by
    rw [mul_left_comm p ftwo p, mul_left_comm p ftwo (p *ᶠ p)]
  rw [h2, h1]
  have h3 : fthree *ᶠ (p *ᶠ p) = ftwo *ᶠ (p *ᶠ p) +ᶠ p *ᶠ p := fthree_mul (p *ᶠ p)
  rw [h3]
  let A := ftwo *ᶠ (p *ᶠ p)
  let B := p *ᶠ p
  let C := ftwo *ᶠ (p *ᶠ (p *ᶠ p))
  change ((A +ᶠ B) -ᶠ C) -ᶠ p = (A -ᶠ p) -ᶠ (C -ᶠ B)
  unfold fsub
  rw [neg_add, neg_neg]
  calc ((A +ᶠ B) +ᶠ ⁻ᶠ C) +ᶠ ⁻ᶠ p
      = (A +ᶠ ⁻ᶠ p) +ᶠ (B +ᶠ ⁻ᶠ C) := by
        rw [OrderedField.add_assoc (A +ᶠ B), OrderedField.add_comm (⁻ᶠ C) (⁻ᶠ p),
            OrderedField.add_assoc A B, add_left_comm B (⁻ᶠ p) (⁻ᶠ C),
            ← OrderedField.add_assoc A (⁻ᶠ p)]
    _ = (A +ᶠ ⁻ᶠ p) +ᶠ (⁻ᶠ C +ᶠ B) := by rw [OrderedField.add_comm B (⁻ᶠ C)]

theorem theorem14c_condorcet_phase_transition (p : F) :
    -- (1) Exact factorization M_3(p) - p = p (1 - p) (2p - 1)
    (maj3 p -ᶠ p = p *ᶠ ((O1 -ᶠ p) *ᶠ (ftwo *ᶠ p -ᶠ O1))) ∧
    -- (2) Bulk healing above phase boundary: 1/2 < p < 1 => M_3(p) > p
    (O1 /ᶠ ftwo <ᶠ p → p <ᶠ O1 → p <ᶠ maj3 p) ∧
    -- (3) Tail catastrophe amplification below phase boundary: 0 < p < 1/2 => M_3(p) < p
    (Z0 <ᶠ p → p <ᶠ O1 /ᶠ ftwo → maj3 p <ᶠ p) := by
  have h2n : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
  refine ⟨maj3_sub_self p, ?_, ?_⟩
  · intro hhalf hp1
    have hp0 : Z0 <ᶠ p := lt_trans (div_pos zero_lt_one ftwo_pos) hhalf
    have h1p : Z0 <ᶠ O1 -ᶠ p := sub_pos_of_lt hp1
    have h2p : Z0 <ᶠ ftwo *ᶠ p -ᶠ O1 := by
      apply sub_pos_of_lt
      have hm := mul_lt_mul_of_pos_left hhalf ftwo_pos
      rwa [mul_div_cancel h2n] at hm
    apply lt_of_sub_pos
    rw [maj3_sub_self]
    exact OrderedField.mul_pos _ _ hp0 (OrderedField.mul_pos _ _ h1p h2p)
  · intro hp0 hhalf
    have hp1 : p <ᶠ O1 := lt_trans hhalf (div_lt_one_of_lt ftwo_pos
      (by
        have h := add_lt_add_left zero_lt_one (O1 : F)
        rw [add_zero] at h; exact h))
    have h1p : Z0 <ᶠ O1 -ᶠ p := sub_pos_of_lt hp1
    have h1_2p : Z0 <ᶠ O1 -ᶠ ftwo *ᶠ p := by
      apply sub_pos_of_lt
      have hm := mul_lt_mul_of_pos_left hhalf ftwo_pos
      rwa [mul_div_cancel h2n] at hm
    apply lt_of_sub_pos
    have hneg : p -ᶠ maj3 p = p *ᶠ ((O1 -ᶠ p) *ᶠ (O1 -ᶠ ftwo *ᶠ p)) := by
      calc p -ᶠ maj3 p = ⁻ᶠ (maj3 p -ᶠ p) := (neg_sub (maj3 p) p).symm
        _ = ⁻ᶠ (p *ᶠ ((O1 -ᶠ p) *ᶠ (ftwo *ᶠ p -ᶠ O1))) := by rw [maj3_sub_self]
        _ = p *ᶠ ((O1 -ᶠ p) *ᶠ (⁻ᶠ (ftwo *ᶠ p -ᶠ O1))) := by rw [mul_neg, mul_neg]
        _ = p *ᶠ ((O1 -ᶠ p) *ᶠ (O1 -ᶠ ftwo *ᶠ p)) := by rw [neg_sub]
    rw [hneg]
    exact OrderedField.mul_pos _ _ hp0 (OrderedField.mul_pos _ _ h1p h1_2p)

theorem sub_cube (p q : F) :
    q *ᶠ (q *ᶠ q) -ᶠ p *ᶠ (p *ᶠ p) = (q -ᶠ p) *ᶠ (p *ᶠ p +ᶠ p *ᶠ q +ᶠ q *ᶠ q) := by
  rw [right_distrib_sub, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.left_distrib, OrderedField.left_distrib]
  have h1 : q *ᶠ (p *ᶠ p) = p *ᶠ (p *ᶠ q) := by
    rw [OrderedField.mul_comm q (p *ᶠ p), OrderedField.mul_assoc]
  have h2 : q *ᶠ (p *ᶠ q) = p *ᶠ (q *ᶠ q) := mul_left_comm q p q
  rw [h2, h1]
  let A := p *ᶠ (p *ᶠ q)
  let B := p *ᶠ (q *ᶠ q)
  let C := q *ᶠ (q *ᶠ q)
  let D := p *ᶠ (p *ᶠ p)
  change C -ᶠ D = ((A +ᶠ B) +ᶠ C) -ᶠ ((D +ᶠ A) +ᶠ B)
  unfold fsub
  rw [neg_add, neg_add]
  symm
  calc ((A +ᶠ B) +ᶠ C) +ᶠ ((⁻ᶠ D +ᶠ ⁻ᶠ A) +ᶠ ⁻ᶠ B)
      = ((A +ᶠ B) +ᶠ (⁻ᶠ A +ᶠ ⁻ᶠ B)) +ᶠ (C +ᶠ ⁻ᶠ D) := by
        rw [OrderedField.add_comm (⁻ᶠ D) (⁻ᶠ A),
            OrderedField.add_assoc (⁻ᶠ A) (⁻ᶠ D) (⁻ᶠ B),
            OrderedField.add_comm (⁻ᶠ D) (⁻ᶠ B),
            ← OrderedField.add_assoc (⁻ᶠ A) (⁻ᶠ B) (⁻ᶠ D),
            OrderedField.add_assoc (A +ᶠ B) C,
            add_left_comm C (⁻ᶠ A +ᶠ ⁻ᶠ B) (⁻ᶠ D),
            ← OrderedField.add_assoc (A +ᶠ B) (⁻ᶠ A +ᶠ ⁻ᶠ B)]
    _ = ((A +ᶠ ⁻ᶠ A) +ᶠ (B +ᶠ ⁻ᶠ B)) +ᶠ (C +ᶠ ⁻ᶠ D) := by
        congr 1
        rw [OrderedField.add_assoc A B, add_left_comm B (⁻ᶠ A) (⁻ᶠ B), ← OrderedField.add_assoc]
    _ = (Z0 +ᶠ Z0) +ᶠ (C +ᶠ ⁻ᶠ D) := by rw [add_right_neg, add_right_neg]
    _ = C +ᶠ ⁻ᶠ D := by rw [add_zero, OrderedField.zero_add]

theorem maj3_diff_identity (p q : F) :
    maj3 q -ᶠ maj3 p =
      (q -ᶠ p) *ᶠ (fthree *ᶠ (p +ᶠ q) -ᶠ ftwo *ᶠ (p *ᶠ p +ᶠ p *ᶠ q +ᶠ q *ᶠ q)) := by
  have hsq : q *ᶠ q -ᶠ p *ᶠ p = (q -ᶠ p) *ᶠ (p +ᶠ q) := by
    rw [OrderedField.add_comm p q, diff_sq]
  have hcb := sub_cube p q
  rw [left_distrib_sub,
      mul_left_comm (q -ᶠ p) fthree (p +ᶠ q),
      mul_left_comm (q -ᶠ p) ftwo (p *ᶠ p +ᶠ p *ᶠ q +ᶠ q *ᶠ q),
      ← hsq, ← hcb, left_distrib_sub, left_distrib_sub]
  unfold maj3 fsub
  rw [neg_add, neg_neg, neg_add, neg_neg]
  calc (fthree *ᶠ (q *ᶠ q) +ᶠ ⁻ᶠ (ftwo *ᶠ (q *ᶠ (q *ᶠ q)))) +ᶠ
          (⁻ᶠ (fthree *ᶠ (p *ᶠ p)) +ᶠ ftwo *ᶠ (p *ᶠ (p *ᶠ p)))
      = (fthree *ᶠ (q *ᶠ q) +ᶠ ⁻ᶠ (fthree *ᶠ (p *ᶠ p))) +ᶠ
          (⁻ᶠ (ftwo *ᶠ (q *ᶠ (q *ᶠ q))) +ᶠ ftwo *ᶠ (p *ᶠ (p *ᶠ p))) := by
        rw [OrderedField.add_assoc, add_left_comm (⁻ᶠ (ftwo *ᶠ (q *ᶠ (q *ᶠ q)))),
            ← OrderedField.add_assoc]

theorem maj3_one_sub (x : F) : maj3 (O1 -ᶠ x) = O1 -ᶠ maj3 x := by
  unfold maj3
  have hsq : (O1 -ᶠ x) *ᶠ (O1 -ᶠ x) = O1 -ᶠ ftwo *ᶠ x +ᶠ x *ᶠ x := by
    rw [sq_sub, OrderedField.one_mul, OrderedField.one_mul]
  have hcb : (O1 -ᶠ x) *ᶠ ((O1 -ᶠ x) *ᶠ (O1 -ᶠ x)) =
      O1 -ᶠ fthree *ᶠ x +ᶠ fthree *ᶠ (x *ᶠ x) -ᶠ x *ᶠ (x *ᶠ x) := by
    rw [hsq, right_distrib_sub, OrderedField.one_mul,
        OrderedField.left_distrib, left_distrib_sub, mul_one,
        mul_left_comm x ftwo x]
    have h3x : fthree *ᶠ x = ftwo *ᶠ x +ᶠ x := fthree_mul x
    have h3xx : fthree *ᶠ (x *ᶠ x) = x *ᶠ x +ᶠ ftwo *ᶠ (x *ᶠ x) := by
      rw [fthree_mul, OrderedField.add_comm]
    rw [h3x, h3xx]
    let B := ftwo *ᶠ x
    let C := x *ᶠ x
    let D := ftwo *ᶠ (x *ᶠ x)
    let E := x *ᶠ (x *ᶠ x)
    change ((O1 -ᶠ B) +ᶠ C) -ᶠ ((x -ᶠ D) +ᶠ E) =
           ((O1 -ᶠ (B +ᶠ x)) +ᶠ (C +ᶠ D)) -ᶠ E
    unfold fsub
    rw [neg_add, neg_add, neg_neg, neg_add]
    calc ((O1 +ᶠ ⁻ᶠ B) +ᶠ C) +ᶠ ((⁻ᶠ x +ᶠ D) +ᶠ ⁻ᶠ E)
        = (((O1 +ᶠ ⁻ᶠ B) +ᶠ C) +ᶠ (⁻ᶠ x +ᶠ D)) +ᶠ ⁻ᶠ E := (OrderedField.add_assoc _ _ _).symm
      _ = ((O1 +ᶠ (⁻ᶠ B +ᶠ ⁻ᶠ x)) +ᶠ (C +ᶠ D)) +ᶠ ⁻ᶠ E := by
          congr 1
          rw [OrderedField.add_assoc (O1 +ᶠ ⁻ᶠ B) C,
              add_left_comm C (⁻ᶠ x) D,
              ← OrderedField.add_assoc (O1 +ᶠ ⁻ᶠ B) (⁻ᶠ x),
              OrderedField.add_assoc O1 (⁻ᶠ B) (⁻ᶠ x)]
  rw [hcb, hsq]
  rw [OrderedField.left_distrib, left_distrib_sub, mul_one,
      left_distrib_sub, OrderedField.left_distrib, left_distrib_sub, mul_one]
  have h23 : ftwo *ᶠ (fthree *ᶠ x) = fthree *ᶠ (ftwo *ᶠ x) := mul_left_comm ftwo fthree x
  have h3_2 : (fthree : F) -ᶠ ftwo = O1 := by
    unfold fthree; rw [OrderedField.add_comm, add_sub_cancel]
  have h23sq : ftwo *ᶠ (fthree *ᶠ (x *ᶠ x)) = fthree *ᶠ (x *ᶠ x) +ᶠ fthree *ᶠ (x *ᶠ x) :=
    ftwo_mul (fthree *ᶠ (x *ᶠ x))
  rw [h23, h23sq]
  let U := fthree *ᶠ (ftwo *ᶠ x)
  let V := fthree *ᶠ (x *ᶠ x)
  let W := ftwo *ᶠ (x *ᶠ (x *ᶠ x))
  change ((fthree -ᶠ U) +ᶠ V) -ᶠ (((ftwo -ᶠ U) +ᶠ (V +ᶠ V)) -ᶠ W) = O1 -ᶠ (V -ᶠ W)
  unfold fsub
  rw [neg_add, neg_neg, neg_add, neg_add, neg_neg, neg_add, neg_add, neg_neg]
  calc ((fthree +ᶠ ⁻ᶠ U) +ᶠ V) +ᶠ (((⁻ᶠ ftwo +ᶠ U) +ᶠ (⁻ᶠ V +ᶠ ⁻ᶠ V)) +ᶠ W)
      = (((fthree +ᶠ ⁻ᶠ U) +ᶠ V) +ᶠ ((⁻ᶠ ftwo +ᶠ U) +ᶠ (⁻ᶠ V +ᶠ ⁻ᶠ V))) +ᶠ W :=
        (OrderedField.add_assoc _ _ _).symm
    _ = (((fthree +ᶠ ⁻ᶠ U) +ᶠ (⁻ᶠ ftwo +ᶠ U)) +ᶠ (V +ᶠ (⁻ᶠ V +ᶠ ⁻ᶠ V))) +ᶠ W := by
        congr 1
        rw [OrderedField.add_assoc (fthree +ᶠ ⁻ᶠ U) V,
            add_left_comm V (⁻ᶠ ftwo +ᶠ U) (⁻ᶠ V +ᶠ ⁻ᶠ V),
            ← OrderedField.add_assoc (fthree +ᶠ ⁻ᶠ U) (⁻ᶠ ftwo +ᶠ U)]
    _ = (((fthree +ᶠ ⁻ᶠ ftwo) +ᶠ (⁻ᶠ U +ᶠ U)) +ᶠ ((V +ᶠ ⁻ᶠ V) +ᶠ ⁻ᶠ V)) +ᶠ W := by
        congr 1; congr 1
        · rw [OrderedField.add_assoc fthree (⁻ᶠ U),
              add_left_comm (⁻ᶠ U) (⁻ᶠ ftwo) U,
              ← OrderedField.add_assoc fthree (⁻ᶠ ftwo)]
        · exact (OrderedField.add_assoc V (⁻ᶠ V) (⁻ᶠ V)).symm
    _ = ((fthree +ᶠ ⁻ᶠ ftwo) +ᶠ ((⁻ᶠ U +ᶠ U) +ᶠ (V +ᶠ ⁻ᶠ V))) +ᶠ (⁻ᶠ V +ᶠ W) := by
        rw [OrderedField.add_assoc ((fthree +ᶠ ⁻ᶠ ftwo) +ᶠ (⁻ᶠ U +ᶠ U)),
            OrderedField.add_assoc (V +ᶠ ⁻ᶠ V) (⁻ᶠ V) W,
            ← OrderedField.add_assoc ((fthree +ᶠ ⁻ᶠ ftwo) +ᶠ (⁻ᶠ U +ᶠ U)) (V +ᶠ ⁻ᶠ V),
            OrderedField.add_assoc (fthree +ᶠ ⁻ᶠ ftwo) (⁻ᶠ U +ᶠ U) (V +ᶠ ⁻ᶠ V)]
    _ = ((O1) +ᶠ (Z0 +ᶠ Z0)) +ᶠ (⁻ᶠ V +ᶠ W) := by
        rw [OrderedField.add_left_neg, add_right_neg]
        have h32 : fthree +ᶠ ⁻ᶠ ftwo = O1 := h3_2
        rw [h32]
    _ = O1 +ᶠ (⁻ᶠ V +ᶠ W) := by rw [add_zero, add_zero]

theorem theorem14c_frontier_gap_compression
    (p q : F) :
    let slope := fthree *ᶠ (p +ᶠ q) -ᶠ ftwo *ᶠ (p *ᶠ p +ᶠ p *ᶠ q +ᶠ q *ᶠ q)
    -- (1) Exact difference identity M_3(q) - M_3(p) = (q - p) * (3(p+q) - 2(p^2 + pq + q^2))
    (maj3 q -ᶠ maj3 p = (q -ᶠ p) *ᶠ slope) ∧
    -- (2) Near-ceiling strict gap compression: for 5/6 <= p < q <= 1, slope < 1 and M_3(q) - M_3(p) < q - p
    (ffive /ᶠ fsix ≤ᶠ p → p <ᶠ q → q ≤ᶠ O1 →
      slope <ᶠ O1 ∧ maj3 q -ᶠ maj3 p <ᶠ q -ᶠ p) := by
  intro slope
  refine ⟨maj3_diff_identity p q, ?_⟩
  intro hp56 hpq hq1
  let a := O1 -ᶠ p
  let b := O1 -ᶠ q
  have hqp_pos : Z0 <ᶠ q -ᶠ p := sub_pos_of_lt hpq
  have hqp_ne : q -ᶠ p ≠ Z0 := (ne_of_lt hqp_pos).symm
  have hab_eq : a -ᶠ b = q -ᶠ p := sub_sub_sub_cancel O1 p q
  have hsymm_diff : maj3 q -ᶠ maj3 p = maj3 a -ᶠ maj3 b := by
    have ha_eq : p = O1 -ᶠ a := by
      change p = O1 -ᶠ (O1 -ᶠ p); rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    have hb_eq : q = O1 -ᶠ b := by
      change q = O1 -ᶠ (O1 -ᶠ q); rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
    have hmp : maj3 p = O1 -ᶠ maj3 a := by rw [ha_eq, maj3_one_sub]
    have hmq : maj3 q = O1 -ᶠ maj3 b := by rw [hb_eq, maj3_one_sub]
    rw [hmq, hmp, sub_sub_sub_cancel]
  have hslope_eq : slope = fthree *ᶠ (a +ᶠ b) -ᶠ ftwo *ᶠ (a *ᶠ a +ᶠ a *ᶠ b +ᶠ b *ᶠ b) := by
    apply mul_left_cancel hqp_ne
    rw [← maj3_diff_identity p q, hsymm_diff, maj3_diff_identity b a, hab_eq,
        OrderedField.add_comm b a, OrderedField.mul_comm b a,
        OrderedField.add_assoc (b *ᶠ b), OrderedField.add_comm (b *ᶠ b),
        OrderedField.add_comm (a *ᶠ b) (a *ᶠ a)]
  have h6n : (fsix : F) ≠ Z0 := (ne_of_lt fsix_pos).symm
  have h1_56 : (O1 : F) -ᶠ ffive /ᶠ fsix = O1 /ᶠ fsix := by
    have h6_eq : (fsix : F) = ffive +ᶠ O1 := by
      unfold fsix ffive
      rw [OrderedField.add_assoc fthree ftwo O1]
      rfl
    calc O1 -ᶠ ffive /ᶠ fsix
        = fsix /ᶠ fsix -ᶠ ffive /ᶠ fsix := by rw [div_self h6n]
      _ = (fsix -ᶠ ffive) /ᶠ fsix := div_sub_div_same fsix ffive fsix
      _ = O1 /ᶠ fsix := by rw [h6_eq, OrderedField.add_comm ffive O1, add_sub_cancel]
  have ha_le : a ≤ᶠ O1 /ᶠ fsix := by
    rw [← h1_56]; exact sub_le_sub_left O1 hp56
  have hb_lt_a : b <ᶠ a := sub_lt_sub_left O1 hpq
  have hb_lt : b <ᶠ O1 /ᶠ fsix := lt_of_lt_of_le hb_lt_a ha_le
  have hab_lt : a +ᶠ b <ᶠ O1 /ᶠ fsix +ᶠ O1 /ᶠ fsix :=
    add_lt_add_of_le_of_lt ha_le hb_lt
  have h3_ab_lt1 : fthree *ᶠ (a +ᶠ b) <ᶠ O1 := by
    have h := mul_lt_mul_of_pos_left hab_lt fthree_pos
    have hrhs : (fthree : F) *ᶠ (O1 /ᶠ fsix +ᶠ O1 /ᶠ fsix) = O1 := by
      rw [div_add_div_same, ← ftwo_mul O1, mul_one]
      have h32 : (fthree : F) *ᶠ ftwo = fsix := by
        rw [OrderedField.mul_comm, ftwo_mul]; rfl
      unfold fdiv
      rw [← OrderedField.mul_assoc, h32, OrderedField.mul_inv_cancel fsix h6n]
    rwa [hrhs] at h
  have hb_nn : Z0 ≤ᶠ b := sub_nonneg_of_le hq1
  have ha_nn : Z0 ≤ᶠ a := le_of_lt (lt_of_le_of_lt hb_nn hb_lt_a)
  have hquad_nn : Z0 ≤ᶠ ftwo *ᶠ (a *ᶠ a +ᶠ a *ᶠ b +ᶠ b *ᶠ b) :=
    OrderedField.mul_nonneg _ _ (le_of_lt ftwo_pos)
      (add_nonneg (add_nonneg (sq_nonneg a) (OrderedField.mul_nonneg a b ha_nn hb_nn)) (sq_nonneg b))
  have hslope_lt1 : slope <ᶠ O1 := by
    rw [hslope_eq]
    have hle : fthree *ᶠ (a +ᶠ b) -ᶠ ftwo *ᶠ (a *ᶠ a +ᶠ a *ᶠ b +ᶠ b *ᶠ b) ≤ᶠ fthree *ᶠ (a +ᶠ b) := by
      apply le_of_sub_nonneg
      rw [sub_sub_eq_add, sub_self, OrderedField.zero_add]
      exact hquad_nn
    exact lt_of_le_of_lt hle h3_ab_lt1
  have hcompress : maj3 q -ᶠ maj3 p <ᶠ q -ᶠ p := by
    rw [maj3_diff_identity p q]
    have h := mul_lt_mul_of_pos_left hslope_lt1 hqp_pos
    rwa [mul_one] at h
  exact ⟨hslope_lt1, hcompress⟩

-- =========================================================================
-- THEOREM 14d: Finite-List Rockafellar-Uryasev CVaR Upper Bound,
--              Bounded Huber-Tail Slope, and Zero-Shrinkage FKL/RKL Balance
-- =========================================================================

def maskedSum : List F → List Bool → F
  | x :: xs, true :: ms => x +ᶠ maskedSum xs ms
  | _ :: xs, false :: ms => maskedSum xs ms
  | _, _ => Z0

def maskCount : List F → List Bool → Nat
  | _ :: xs, true :: ms => maskCount xs ms + 1
  | _ :: xs, false :: ms => maskCount xs ms
  | _, _ => 0

noncomputable def excessSum (tau : F) : List F → F
  | [] => Z0
  | x :: xs => fpos (x -ᶠ tau) +ᶠ excessSum tau xs

theorem excessSum_nonneg (tau : F) : ∀ xs : List F, Z0 ≤ᶠ excessSum tau xs
  | [] => OrderedField.le_refl Z0
  | x :: xs => add_nonneg (zero_le_fpos (x -ᶠ tau)) (excessSum_nonneg tau xs)

theorem maskedSum_le_ru (tau : F) :
    ∀ (xs : List F) (ms : List Bool),
      maskedSum xs ms ≤ᶠ fnat (maskCount xs ms) *ᶠ tau +ᶠ excessSum tau xs
  | [], _ => by
    dsimp [maskedSum, maskCount, fnat, excessSum]
    rw [zero_mul, add_zero]
    exact OrderedField.le_refl Z0
  | x :: xs, [] => by
    dsimp [maskedSum, maskCount, fnat]
    rw [zero_mul, OrderedField.zero_add]
    exact excessSum_nonneg tau (x :: xs)
  | x :: xs, false :: ms => by
    dsimp [maskedSum, maskCount, excessSum]
    have ih := maskedSum_le_ru tau xs ms
    have hge : excessSum tau xs ≤ᶠ fpos (x -ᶠ tau) +ᶠ excessSum tau xs := by
      have h := add_le_add_right (zero_le_fpos (x -ᶠ tau)) (excessSum tau xs)
      rwa [OrderedField.zero_add] at h
    exact OrderedField.le_trans _ _ _ ih
      (OrderedField.add_le_add_left _ _ (fnat (maskCount xs ms) *ᶠ tau) hge)
  | x :: xs, true :: ms => by
    dsimp [maskedSum, maskCount, fnat, excessSum]
    have ih := maskedSum_le_ru tau xs ms
    have hx : x ≤ᶠ tau +ᶠ fpos (x -ᶠ tau) := by
      have h := OrderedField.add_le_add_left (x -ᶠ tau) (fpos (x -ᶠ tau)) tau (le_fpos (x -ᶠ tau))
      rwa [OrderedField.add_comm tau (x -ᶠ tau), sub_add_cancel] at h
    have hsum := add_le_add hx ih
    have hrhs : (tau +ᶠ fpos (x -ᶠ tau)) +ᶠ (fnat (maskCount xs ms) *ᶠ tau +ᶠ excessSum tau xs) =
        (fnat (maskCount xs ms) +ᶠ O1) *ᶠ tau +ᶠ (fpos (x -ᶠ tau) +ᶠ excessSum tau xs) := by
      rw [right_distrib, OrderedField.one_mul]
      calc (tau +ᶠ fpos (x -ᶠ tau)) +ᶠ (fnat (maskCount xs ms) *ᶠ tau +ᶠ excessSum tau xs)
          = (tau +ᶠ fnat (maskCount xs ms) *ᶠ tau) +ᶠ (fpos (x -ᶠ tau) +ᶠ excessSum tau xs) := by
            rw [OrderedField.add_assoc, add_left_comm (fpos (x -ᶠ tau)), ← OrderedField.add_assoc]
        _ = (fnat (maskCount xs ms) *ᶠ tau +ᶠ tau) +ᶠ (fpos (x -ᶠ tau) +ᶠ excessSum tau xs) := by
            rw [OrderedField.add_comm tau]
    rwa [hrhs] at hsum

def isThresholdMask (tau : F) : List F → List Bool → Prop
  | [], [] => True
  | x :: xs, true :: ms => tau ≤ᶠ x ∧ isThresholdMask tau xs ms
  | x :: xs, false :: ms => x ≤ᶠ tau ∧ isThresholdMask tau xs ms
  | _, _ => False

theorem maskedSum_eq_ru_of_threshold (tau : F) :
    ∀ (xs : List F) (ms : List Bool),
      isThresholdMask tau xs ms →
      maskedSum xs ms = fnat (maskCount xs ms) *ᶠ tau +ᶠ excessSum tau xs
  | [], [], _ => by dsimp [maskedSum, maskCount, fnat, excessSum]; rw [zero_mul, add_zero]
  | x :: xs, true :: ms, ⟨hge, hrest⟩ => by
    dsimp [maskedSum, maskCount, fnat, excessSum]
    have ih := maskedSum_eq_ru_of_threshold tau xs ms hrest
    rw [ih, fpos_of_nonneg (sub_nonneg_of_le hge), right_distrib, OrderedField.one_mul]
    calc x +ᶠ (fnat (maskCount xs ms) *ᶠ tau +ᶠ excessSum tau xs)
        = (tau +ᶠ (x -ᶠ tau)) +ᶠ (fnat (maskCount xs ms) *ᶠ tau +ᶠ excessSum tau xs) := by
          rw [OrderedField.add_comm tau (x -ᶠ tau), sub_add_cancel]
      _ = (tau +ᶠ fnat (maskCount xs ms) *ᶠ tau) +ᶠ ((x -ᶠ tau) +ᶠ excessSum tau xs) := by
          rw [OrderedField.add_assoc, add_left_comm (x -ᶠ tau), ← OrderedField.add_assoc]
      _ = (fnat (maskCount xs ms) *ᶠ tau +ᶠ tau) +ᶠ ((x -ᶠ tau) +ᶠ excessSum tau xs) := by
          rw [OrderedField.add_comm tau]
  | x :: xs, false :: ms, ⟨hle, hrest⟩ => by
    dsimp [maskedSum, maskCount, excessSum]
    have ih := maskedSum_eq_ru_of_threshold tau xs ms hrest
    have hnp : x -ᶠ tau ≤ᶠ Z0 := by
      have h := add_le_add_right hle (⁻ᶠ tau); rwa [add_right_neg] at h
    rw [ih, fpos_of_nonpos hnp, OrderedField.zero_add]
  | [], _ :: _, h => False.elim h
  | _ :: _, [], h => False.elim h

theorem theorem14d_finite_cvar_upper_bound
    (xs : List F) (ms : List Bool) (tau : F)
    (hm : 0 < maskCount xs ms) :
    let m : F := fnat (maskCount xs ms)
    -- (1) Exact finite-sample Rockafellar-Uryasev sum upper bound for EVERY threshold tau
    (maskedSum xs ms ≤ᶠ m *ᶠ tau +ᶠ excessSum tau xs) ∧
    -- (2) Divided tail-mean CVaR variational upper bound (1/m) sum_{i in S} k_i <= tau + (1/m) sum max(0, k_i - tau)
    (maskedSum xs ms /ᶠ m ≤ᶠ tau +ᶠ excessSum tau xs /ᶠ m) ∧
    -- (3) Tightness equality when ms is an exact threshold mask at tau
    (isThresholdMask tau xs ms →
      maskedSum xs ms = m *ᶠ tau +ᶠ excessSum tau xs ∧
      maskedSum xs ms /ᶠ m = tau +ᶠ excessSum tau xs /ᶠ m) := by
  intro m
  have hm_pos : Z0 <ᶠ m := fnat_pos_of_pos hm
  have hm_ne : m ≠ Z0 := (ne_of_lt hm_pos).symm
  have hru := maskedSum_le_ru tau xs ms
  have hdiv : maskedSum xs ms /ᶠ m ≤ᶠ tau +ᶠ excessSum tau xs /ᶠ m := by
    have hmul := mul_le_mul_of_nonneg_right hru (le_of_lt (inv_pos hm_pos))
    change maskedSum xs ms /ᶠ m ≤ᶠ (m *ᶠ tau +ᶠ excessSum tau xs) /ᶠ m at hmul
    rw [← div_add_div_same] at hmul
    have hmt : (m *ᶠ tau) /ᶠ m = tau := by
      unfold fdiv
      rw [OrderedField.mul_comm m tau, OrderedField.mul_assoc,
          OrderedField.mul_inv_cancel m hm_ne, mul_one]
    rwa [hmt] at hmul
  refine ⟨hru, hdiv, ?_⟩
  intro hthr
  have heq := maskedSum_eq_ru_of_threshold tau xs ms hthr
  refine ⟨heq, ?_⟩
  rw [heq, ← div_add_div_same]
  have hmt : (m *ᶠ tau) /ᶠ m = tau := by
    unfold fdiv
    rw [OrderedField.mul_comm m tau, OrderedField.mul_assoc,
        OrderedField.mul_inv_cancel m hm_ne, mul_one]
  rw [hmt]

noncomputable def huberTailSlope (beta delta u : F) : F :=
  O1 +ᶠ beta *ᶠ fmin u delta

theorem theorem14d_huber_tail_slope_domination
    (beta delta u alpha : F)
    (hbeta : Z0 <ᶠ beta) (hdelta : Z0 <ᶠ delta) (hu : Z0 ≤ᶠ u) :
    -- (1) Uniform lower & upper bounds: 1 <= 1 + beta * min(u, delta) <= 1 + beta * delta
    (O1 ≤ᶠ huberTailSlope beta delta u ∧ huberTailSlope beta delta u ≤ᶠ O1 +ᶠ beta *ᶠ delta) ∧
    -- (2) Strictly below CVaR's 1/alpha multiplier whenever alpha > 0 and alpha * (1 + beta * delta) < 1
    (Z0 <ᶠ alpha → alpha *ᶠ (O1 +ᶠ beta *ᶠ delta) <ᶠ O1 →
      O1 +ᶠ beta *ᶠ delta <ᶠ O1 /ᶠ alpha ∧ huberTailSlope beta delta u <ᶠ O1 /ᶠ alpha) ∧
    -- (3) Strictly below unbounded quadratic slope 1 + 2 * beta * u for every tail outlier u > delta / 2
    (delta /ᶠ ftwo <ᶠ u →
      O1 +ᶠ beta *ᶠ delta <ᶠ O1 +ᶠ ftwo *ᶠ (beta *ᶠ u) ∧
      huberTailSlope beta delta u <ᶠ O1 +ᶠ ftwo *ᶠ (beta *ᶠ u)) := by
  have hmin_nn : Z0 ≤ᶠ fmin u delta := le_fmin hu (le_of_lt hdelta)
  have hlb : O1 ≤ᶠ huberTailSlope beta delta u := by
    unfold huberTailSlope
    have h := OrderedField.add_le_add_left Z0 _ O1
      (OrderedField.mul_nonneg _ _ (le_of_lt hbeta) hmin_nn)
    rwa [add_zero] at h
  have hub : huberTailSlope beta delta u ≤ᶠ O1 +ᶠ beta *ᶠ delta := by
    unfold huberTailSlope
    exact OrderedField.add_le_add_left _ _ O1
      (mul_le_mul_of_nonneg_left (fmin_le_right u delta) (le_of_lt hbeta))
  refine ⟨⟨hlb, hub⟩, ?_, ?_⟩
  · intro halpha hcvar
    have han : alpha ≠ Z0 := (ne_of_lt halpha).symm
    have hcap_lt : O1 +ᶠ beta *ᶠ delta <ᶠ O1 /ᶠ alpha := by
      have hm := mul_lt_mul_of_pos_left hcvar (inv_pos halpha)
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm (OrderedField.inv alpha) alpha,
          OrderedField.mul_inv_cancel alpha han, OrderedField.one_mul,
          OrderedField.mul_comm (OrderedField.inv alpha) O1] at hm
      exact hm
    exact ⟨hcap_lt, lt_of_le_of_lt hub hcap_lt⟩
  · intro hout
    have h2n : (ftwo : F) ≠ Z0 := (ne_of_lt ftwo_pos).symm
    have hd_lt_2u : delta <ᶠ ftwo *ᶠ u := by
      have hm := mul_lt_mul_of_pos_left hout ftwo_pos
      rwa [mul_div_cancel h2n] at hm
    have hcap_lt : O1 +ᶠ beta *ᶠ delta <ᶠ O1 +ᶠ ftwo *ᶠ (beta *ᶠ u) := by
      have hm := mul_lt_mul_of_pos_left hd_lt_2u hbeta
      rw [mul_left_comm beta ftwo u] at hm
      exact add_lt_add_left hm O1
    exact ⟨hcap_lt, lt_of_le_of_lt hub hcap_lt⟩

def fklRklBlendObj (aF aR betaF betaR lam beta : F) : F :=
  (O1 -ᶠ lam) *ᶠ (aF *ᶠ ((beta -ᶠ betaF) *ᶠ (beta -ᶠ betaF))) +ᶠ
  lam *ᶠ (aR *ᶠ ((beta -ᶠ betaR) *ᶠ (beta -ᶠ betaR)))

theorem theorem14d_zero_shrinkage_fkl_rkl_blend
    (aF aR betaF betaR beta : F)
    (haF : Z0 <ᶠ aF) (haR : Z0 <ᶠ aR)
    (hF : betaF <ᶠ O1) (hR : O1 <ᶠ betaR) :
    let p := aF *ᶠ (O1 -ᶠ betaF)
    let q := aR *ᶠ (betaR -ᶠ O1)
    let lam_star := p /ᶠ (p +ᶠ q)
    -- (1) Unique balancing weight strictly lies in (0, 1)
    (Z0 <ᶠ lam_star ∧ lam_star <ᶠ O1) ∧
    -- (2) Exact completion of squares centered at zero-shrinkage beta = 1
    (fklRklBlendObj aF aR betaF betaR lam_star beta =
      fklRklBlendObj aF aR betaF betaR lam_star O1 +ᶠ
      ((O1 -ᶠ lam_star) *ᶠ aF +ᶠ lam_star *ᶠ aR) *ᶠ ((beta -ᶠ O1) *ᶠ (beta -ᶠ O1))) ∧
    -- (3) Global optimality at beta = 1
    (fklRklBlendObj aF aR betaF betaR lam_star O1 ≤ᶠ
      fklRklBlendObj aF aR betaF betaR lam_star beta) ∧
    -- (4) Strict unique global minimizer at beta = 1 for every beta != 1
    (beta ≠ O1 →
      fklRklBlendObj aF aR betaF betaR lam_star O1 <ᶠ
      fklRklBlendObj aF aR betaF betaR lam_star beta) := by
  intro p q lam_star
  have hp_pos : Z0 <ᶠ p := OrderedField.mul_pos aF (O1 -ᶠ betaF) haF (sub_pos_of_lt hF)
  have hq_pos : Z0 <ᶠ q := OrderedField.mul_pos aR (betaR -ᶠ O1) haR (sub_pos_of_lt hR)
  have hpq_pos : Z0 <ᶠ p +ᶠ q := add_pos hp_pos hq_pos
  have hpq_ne : p +ᶠ q ≠ Z0 := (ne_of_lt hpq_pos).symm
  have hlam_pos : Z0 <ᶠ lam_star := div_pos hp_pos hpq_pos
  have hlam_lt1 : lam_star <ᶠ O1 := by
    apply div_lt_one_of_lt hpq_pos
    have h := add_lt_add_left hq_pos p; rwa [add_zero] at h
  have h1_sub_lam : O1 -ᶠ lam_star = q /ᶠ (p +ᶠ q) := by
    calc O1 -ᶠ lam_star
        = (p +ᶠ q) /ᶠ (p +ᶠ q) -ᶠ p /ᶠ (p +ᶠ q) := by rw [div_self hpq_ne]
      _ = ((p +ᶠ q) -ᶠ p) /ᶠ (p +ᶠ q) := div_sub_div_same _ _ _
      _ = q /ᶠ (p +ᶠ q) := by rw [OrderedField.add_comm p q, add_sub_cancel]
  have hbalance : (O1 -ᶠ lam_star) *ᶠ p -ᶠ lam_star *ᶠ q = Z0 := by
    rw [h1_sub_lam]
    have h1 : (q /ᶠ (p +ᶠ q)) *ᶠ p = (p *ᶠ q) /ᶠ (p +ᶠ q) := by
      unfold fdiv; rw [mul_right_comm q (OrderedField.inv (p +ᶠ q)) p, OrderedField.mul_comm q p]
    have h2 : (p /ᶠ (p +ᶠ q)) *ᶠ q = (p *ᶠ q) /ᶠ (p +ᶠ q) := by
      unfold fdiv; exact mul_right_comm p (OrderedField.inv (p +ᶠ q)) q
    rw [h1, h2, sub_self]
  have hcomp : fklRklBlendObj aF aR betaF betaR lam_star beta =
      fklRklBlendObj aF aR betaF betaR lam_star O1 +ᶠ
      ((O1 -ᶠ lam_star) *ᶠ aF +ᶠ lam_star *ᶠ aR) *ᶠ ((beta -ᶠ O1) *ᶠ (beta -ᶠ O1)) := by
    let d := beta -ᶠ O1
    let u := O1 -ᶠ betaF
    let v := betaR -ᶠ O1
    have hbf : beta -ᶠ betaF = u +ᶠ d := by
      change beta -ᶠ betaF = (O1 -ᶠ betaF) +ᶠ (beta -ᶠ O1)
      unfold fsub
      rw [OrderedField.add_comm (O1 +ᶠ ⁻ᶠ betaF), OrderedField.add_assoc,
          ← OrderedField.add_assoc (⁻ᶠ O1) O1, OrderedField.add_left_neg, OrderedField.zero_add]
    have hbr : beta -ᶠ betaR = d -ᶠ v := by
      change beta -ᶠ betaR = (beta -ᶠ O1) -ᶠ (betaR -ᶠ O1)
      unfold fsub
      rw [neg_add, neg_neg, OrderedField.add_comm (⁻ᶠ betaR) O1,
          OrderedField.add_assoc beta (⁻ᶠ O1), ← OrderedField.add_assoc (⁻ᶠ O1) O1,
          OrderedField.add_left_neg, OrderedField.zero_add]
    have hv_sq : (O1 -ᶠ betaR) *ᶠ (O1 -ᶠ betaR) = v *ᶠ v := by
      have hneg : O1 -ᶠ betaR = ⁻ᶠ v := (neg_sub betaR O1).symm
      rw [hneg, neg_mul_neg]
    have hF_term : (O1 -ᶠ lam_star) *ᶠ (aF *ᶠ ((beta -ᶠ betaF) *ᶠ (beta -ᶠ betaF))) =
        ((O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (u *ᶠ u)) +ᶠ
         ftwo *ᶠ (d *ᶠ ((O1 -ᶠ lam_star) *ᶠ p))) +ᶠ
        ((O1 -ᶠ lam_star) *ᶠ aF) *ᶠ (d *ᶠ d) := by
      rw [hbf, sq_add u d,
          OrderedField.left_distrib, OrderedField.left_distrib,
          OrderedField.left_distrib, OrderedField.left_distrib]
      have hmid : (O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (ftwo *ᶠ (u *ᶠ d))) =
          ftwo *ᶠ (d *ᶠ ((O1 -ᶠ lam_star) *ᶠ p)) := by
        change (O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (ftwo *ᶠ (u *ᶠ d))) =
          ftwo *ᶠ (d *ᶠ ((O1 -ᶠ lam_star) *ᶠ (aF *ᶠ u)))
        calc (O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (ftwo *ᶠ (u *ᶠ d)))
            = (O1 -ᶠ lam_star) *ᶠ (ftwo *ᶠ (aF *ᶠ (u *ᶠ d))) := by rw [mul_left_comm aF ftwo]
          _ = ftwo *ᶠ ((O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (u *ᶠ d))) := mul_left_comm (O1 -ᶠ lam_star) ftwo _
          _ = ftwo *ᶠ ((O1 -ᶠ lam_star) *ᶠ (d *ᶠ (aF *ᶠ u))) := by
                rw [OrderedField.mul_comm u d, mul_left_comm aF d u]
          _ = ftwo *ᶠ (d *ᶠ ((O1 -ᶠ lam_star) *ᶠ (aF *ᶠ u))) := by
                rw [mul_left_comm (O1 -ᶠ lam_star) d (aF *ᶠ u)]
      have hsqd : (O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (d *ᶠ d)) = ((O1 -ᶠ lam_star) *ᶠ aF) *ᶠ (d *ᶠ d) :=
        (OrderedField.mul_assoc _ _ _).symm
      rw [hmid, hsqd]
    have hR_term : lam_star *ᶠ (aR *ᶠ ((beta -ᶠ betaR) *ᶠ (beta -ᶠ betaR))) =
        (lam_star *ᶠ (aR *ᶠ (v *ᶠ v)) -ᶠ
         ftwo *ᶠ (d *ᶠ (lam_star *ᶠ q))) +ᶠ
        (lam_star *ᶠ aR) *ᶠ (d *ᶠ d) := by
      rw [hbr, sq_sub d v, OrderedField.add_comm (d *ᶠ d -ᶠ ftwo *ᶠ (d *ᶠ v)) (v *ᶠ v)]
      have hre : v *ᶠ v +ᶠ (d *ᶠ d -ᶠ ftwo *ᶠ (d *ᶠ v)) = (v *ᶠ v -ᶠ ftwo *ᶠ (d *ᶠ v)) +ᶠ d *ᶠ d := by
        unfold fsub
        rw [OrderedField.add_comm (d *ᶠ d), ← OrderedField.add_assoc]
      rw [hre, OrderedField.left_distrib, left_distrib_sub,
          OrderedField.left_distrib, left_distrib_sub]
      have hmid : lam_star *ᶠ (aR *ᶠ (ftwo *ᶠ (d *ᶠ v))) = ftwo *ᶠ (d *ᶠ (lam_star *ᶠ q)) := by
        change lam_star *ᶠ (aR *ᶠ (ftwo *ᶠ (d *ᶠ v))) = ftwo *ᶠ (d *ᶠ (lam_star *ᶠ (aR *ᶠ v)))
        calc lam_star *ᶠ (aR *ᶠ (ftwo *ᶠ (d *ᶠ v)))
            = lam_star *ᶠ (ftwo *ᶠ (aR *ᶠ (d *ᶠ v))) := by rw [mul_left_comm aR ftwo]
          _ = ftwo *ᶠ (lam_star *ᶠ (aR *ᶠ (d *ᶠ v))) := mul_left_comm lam_star ftwo _
          _ = ftwo *ᶠ (lam_star *ᶠ (d *ᶠ (aR *ᶠ v))) := by rw [mul_left_comm aR d v]
          _ = ftwo *ᶠ (d *ᶠ (lam_star *ᶠ (aR *ᶠ v))) := by rw [mul_left_comm lam_star d]
      have hsqd : lam_star *ᶠ (aR *ᶠ (d *ᶠ d)) = (lam_star *ᶠ aR) *ᶠ (d *ᶠ d) :=
        (OrderedField.mul_assoc _ _ _).symm
      rw [hmid, hsqd]
    unfold fklRklBlendObj
    rw [hF_term, hR_term, hv_sq, right_distrib]
    have hlin0 : ftwo *ᶠ (d *ᶠ ((O1 -ᶠ lam_star) *ᶠ p)) -ᶠ ftwo *ᶠ (d *ᶠ (lam_star *ᶠ q)) = Z0 := by
      rw [← left_distrib_sub, ← left_distrib_sub, hbalance, mul_zero, mul_zero]
    let X1 := (O1 -ᶠ lam_star) *ᶠ (aF *ᶠ (u *ᶠ u))
    let Y1 := ftwo *ᶠ (d *ᶠ ((O1 -ᶠ lam_star) *ᶠ p))
    let Z1 := ((O1 -ᶠ lam_star) *ᶠ aF) *ᶠ (d *ᶠ d)
    let X2 := lam_star *ᶠ (aR *ᶠ (v *ᶠ v))
    let Y2 := ftwo *ᶠ (d *ᶠ (lam_star *ᶠ q))
    let Z2 := (lam_star *ᶠ aR) *ᶠ (d *ᶠ d)
    change ((X1 +ᶠ Y1) +ᶠ Z1) +ᶠ ((X2 -ᶠ Y2) +ᶠ Z2) = (X1 +ᶠ X2) +ᶠ (Z1 +ᶠ Z2)
    have hre2 : ((X1 +ᶠ Y1) +ᶠ Z1) +ᶠ ((X2 -ᶠ Y2) +ᶠ Z2) =
        ((X1 +ᶠ X2) +ᶠ (Y1 -ᶠ Y2)) +ᶠ (Z1 +ᶠ Z2) := by
      unfold fsub
      calc ((X1 +ᶠ Y1) +ᶠ Z1) +ᶠ ((X2 +ᶠ ⁻ᶠ Y2) +ᶠ Z2)
          = ((X1 +ᶠ Y1) +ᶠ (X2 +ᶠ ⁻ᶠ Y2)) +ᶠ (Z1 +ᶠ Z2) := by
            rw [OrderedField.add_assoc, add_left_comm Z1 (X2 +ᶠ ⁻ᶠ Y2) Z2, ← OrderedField.add_assoc]
        _ = ((X1 +ᶠ X2) +ᶠ (Y1 +ᶠ ⁻ᶠ Y2)) +ᶠ (Z1 +ᶠ Z2) := by
            congr 1
            rw [OrderedField.add_assoc, add_left_comm Y1 X2 (⁻ᶠ Y2), ← OrderedField.add_assoc]
    rw [hre2, hlin0, add_zero]
  have hcurv_pos : Z0 <ᶠ (O1 -ᶠ lam_star) *ᶠ aF +ᶠ lam_star *ᶠ aR :=
    add_pos
      (OrderedField.mul_pos _ _ (sub_pos_of_lt hlam_lt1) haF)
      (OrderedField.mul_pos _ _ hlam_pos haR)
  have hopt : fklRklBlendObj aF aR betaF betaR lam_star O1 ≤ᶠ
      fklRklBlendObj aF aR betaF betaR lam_star beta := by
    rw [hcomp]
    have hnn := OrderedField.mul_nonneg _ _ (le_of_lt hcurv_pos) (sq_nonneg (beta -ᶠ O1))
    have h := OrderedField.add_le_add_left Z0 _ (fklRklBlendObj aF aR betaF betaR lam_star O1) hnn
    rwa [add_zero] at h
  have hstrict : beta ≠ O1 →
      fklRklBlendObj aF aR betaF betaR lam_star O1 <ᶠ
      fklRklBlendObj aF aR betaF betaR lam_star beta := by
    intro hne
    rw [hcomp]
    have hpos := OrderedField.mul_pos _ _ hcurv_pos (sq_pos_of_ne_zero (sub_ne_zero_of_ne hne))
    have h := add_lt_add_left hpos (fklRklBlendObj aF aR betaF betaR lam_star O1)
    rwa [add_zero] at h
  exact ⟨⟨hlam_pos, hlam_lt1⟩, hcomp, hopt, hstrict⟩

-- =========================================================================
-- THEOREM 14e: Post-Norm & Sigmoid-Gate Rotation Obstruction vs
--              Exact Bilinear SwiGLU & GQA V<->O Gauges
-- =========================================================================

structure Mat2 (F : Type) where
  m11 : F
  m12 : F
  m21 : F
  m22 : F

def mat2Mul (A B : Mat2 F) : Mat2 F :=
  ⟨A.m11 *ᶠ B.m11 +ᶠ A.m12 *ᶠ B.m21, A.m11 *ᶠ B.m12 +ᶠ A.m12 *ᶠ B.m22,
   A.m21 *ᶠ B.m11 +ᶠ A.m22 *ᶠ B.m21, A.m21 *ᶠ B.m12 +ᶠ A.m22 *ᶠ B.m22⟩

def mat2Sub (A B : Mat2 F) : Mat2 F :=
  ⟨A.m11 -ᶠ B.m11, A.m12 -ᶠ B.m12, A.m21 -ᶠ B.m21, A.m22 -ᶠ B.m22⟩

def mat2FrobSq (A : Mat2 F) : F :=
  A.m11 *ᶠ A.m11 +ᶠ A.m12 *ᶠ A.m12 +ᶠ A.m21 *ᶠ A.m21 +ᶠ A.m22 *ᶠ A.m22

def rot2 (c s : F) : Mat2 F := ⟨c, ⁻ᶠ s, s, c⟩
def diag2 (g1 g2 : F) : Mat2 F := ⟨g1, Z0, Z0, g2⟩

theorem theorem14e_orthogonal_diagonal_commutation_defect
    (c s g1 g2 : F) :
    let Q := rot2 c s
    let D := diag2 g1 g2
    let C := mat2Sub (mat2Mul Q D) (mat2Mul D Q)
    -- (1) Exact entrywise commutator Q D - D Q
    (C.m11 = Z0 ∧ C.m12 = s *ᶠ (g1 -ᶠ g2) ∧ C.m21 = s *ᶠ (g1 -ᶠ g2) ∧ C.m22 = Z0) ∧
    -- (2) Exact Frobenius commutation defect identity ||QD - DQ||_F^2 = 2 s^2 (g1 - g2)^2
    (mat2FrobSq C = ftwo *ᶠ ((s *ᶠ s) *ᶠ ((g1 -ᶠ g2) *ᶠ (g1 -ᶠ g2)))) ∧
    -- (3) Strict non-commutation obstruction whenever s != 0 and g1 != g2
    (s ≠ Z0 → g1 ≠ g2 →
      Z0 <ᶠ mat2FrobSq C ∧ mat2Mul Q D ≠ mat2Mul D Q) ∧
    -- (4) Exact orthogonality Q * Q^T = I whenever c^2 + s^2 = 1
    (c *ᶠ c +ᶠ s *ᶠ s = O1 → mat2Mul Q (rot2 c (⁻ᶠ s)) = diag2 O1 O1) := by
  intro Q D C
  have h11 : C.m11 = Z0 := by
    dsimp [C, Q, D, rot2, diag2, mat2Sub, mat2Mul]
    rw [mul_zero, add_zero, zero_mul, add_zero, OrderedField.mul_comm g1 c, sub_self]
  have h12 : C.m12 = s *ᶠ (g1 -ᶠ g2) := by
    dsimp [C, Q, D, rot2, diag2, mat2Sub, mat2Mul]
    rw [mul_zero, OrderedField.zero_add, zero_mul, add_zero,
        neg_mul, mul_neg, left_distrib_sub]
    unfold fsub
    rw [neg_neg, OrderedField.mul_comm g1 s, OrderedField.add_comm]
  have h21 : C.m21 = s *ᶠ (g1 -ᶠ g2) := by
    dsimp [C, Q, D, rot2, diag2, mat2Sub, mat2Mul]
    rw [mul_zero, add_zero, zero_mul, OrderedField.zero_add,
        OrderedField.mul_comm g2 s, left_distrib_sub]
  have h22 : C.m22 = Z0 := by
    dsimp [C, Q, D, rot2, diag2, mat2Sub, mat2Mul]
    rw [mul_zero, OrderedField.zero_add, zero_mul, OrderedField.zero_add,
        OrderedField.mul_comm g2 c, sub_self]
  have hfrob : mat2FrobSq C = ftwo *ᶠ ((s *ᶠ s) *ᶠ ((g1 -ᶠ g2) *ᶠ (g1 -ᶠ g2))) := by
    unfold mat2FrobSq
    rw [h11, h12, h21, h22, mul_zero, OrderedField.zero_add, add_zero,
        ← ftwo_mul, mul_sq_distrib]
  have hstrict : s ≠ Z0 → g1 ≠ g2 → Z0 <ᶠ mat2FrobSq C ∧ mat2Mul Q D ≠ mat2Mul D Q := by
    intro hs hne
    have hpos : Z0 <ᶠ mat2FrobSq C := by
      rw [hfrob]
      exact OrderedField.mul_pos _ _ ftwo_pos
        (OrderedField.mul_pos _ _ (sq_pos_of_ne_zero hs) (sq_pos_of_ne_zero (sub_ne_zero_of_ne hne)))
    refine ⟨hpos, ?_⟩
    intro heq
    have hc0 : mat2FrobSq C = Z0 := by
      have hm12 : C.m12 = Z0 := by
        change (mat2Mul Q D).m12 -ᶠ (mat2Mul D Q).m12 = Z0
        rw [heq, sub_self]
      have hm21 : C.m21 = Z0 := by
        change (mat2Mul Q D).m21 -ᶠ (mat2Mul D Q).m21 = Z0
        rw [heq, sub_self]
      unfold mat2FrobSq
      rw [h11, hm12, hm21, h22, mul_zero, add_zero, add_zero, add_zero]
    rw [hc0] at hpos
    exact lt_irrefl Z0 hpos
  have horth : c *ᶠ c +ᶠ s *ᶠ s = O1 → mat2Mul Q (rot2 c (⁻ᶠ s)) = diag2 O1 O1 := by
    intro hunit
    dsimp [Q, rot2, diag2, mat2Mul]
    rw [neg_mul_neg, neg_neg, mul_neg, neg_mul, OrderedField.mul_comm s c,
        add_right_neg, OrderedField.add_comm (s *ᶠ s), hunit]
  exact ⟨⟨h11, h12, h21, h22⟩, hfrob, hstrict, horth⟩

theorem inv_scale_cancel (w g s u : F) (hs : s ≠ Z0) :
    (w /ᶠ s) *ᶠ (g *ᶠ (s *ᶠ u)) = w *ᶠ (g *ᶠ u) := by
  calc (w /ᶠ s) *ᶠ (g *ᶠ (s *ᶠ u))
      = (w /ᶠ s) *ᶠ (s *ᶠ (g *ᶠ u)) := by rw [mul_left_comm g s u]
    _ = ((w /ᶠ s) *ᶠ s) *ᶠ (g *ᶠ u) := (OrderedField.mul_assoc _ _ _).symm
    _ = w *ᶠ (g *ᶠ u) := by rw [div_mul_cancel hs]

theorem theorem14e_exact_swiglu_and_gqa_vo_gauges
    (wd1 wd2 g1 g2 u1 u2 s1 s2 : F)
    (hs1 : s1 ≠ Z0) (hs2 : s2 ≠ Z0)
    (wo1 wo2 sig1 sig2 pa1 pb1 pa2 pb2 va vb s : F)
    (hs : s ≠ Z0) :
    -- (1) Exact bilinear SwiGLU down_proj <-> up_proj diagonal gauge invariance
    ((wd1 /ᶠ s1) *ᶠ (g1 *ᶠ (s1 *ᶠ u1)) +ᶠ (wd2 /ᶠ s2) *ᶠ (g2 *ᶠ (s2 *ᶠ u2)) =
      wd1 *ᶠ (g1 *ᶠ u1) +ᶠ wd2 *ᶠ (g2 *ᶠ u2)) ∧
    -- (2) Single-head GQA attn_v <-> attn_output diagonal gauge commuting with softmax AND sigmoid gate
    ((wo1 /ᶠ s) *ᶠ (sig1 *ᶠ (pa1 *ᶠ (s *ᶠ va) +ᶠ pb1 *ᶠ (s *ᶠ vb))) =
      wo1 *ᶠ (sig1 *ᶠ (pa1 *ᶠ va +ᶠ pb1 *ᶠ vb))) ∧
    -- (3) Multi-head GQA shared-KV diagonal gauge commuting across distinct query heads & sigmoid gates
    ((wo1 /ᶠ s) *ᶠ (sig1 *ᶠ (pa1 *ᶠ (s *ᶠ va) +ᶠ pb1 *ᶠ (s *ᶠ vb))) +ᶠ
     (wo2 /ᶠ s) *ᶠ (sig2 *ᶠ (pa2 *ᶠ (s *ᶠ va) +ᶠ pb2 *ᶠ (s *ᶠ vb))) =
      wo1 *ᶠ (sig1 *ᶠ (pa1 *ᶠ va +ᶠ pb1 *ᶠ vb)) +ᶠ
      wo2 *ᶠ (sig2 *ᶠ (pa2 *ᶠ va +ᶠ pb2 *ᶠ vb))) := by
  have hswiglu :
      (wd1 /ᶠ s1) *ᶠ (g1 *ᶠ (s1 *ᶠ u1)) +ᶠ (wd2 /ᶠ s2) *ᶠ (g2 *ᶠ (s2 *ᶠ u2)) =
      wd1 *ᶠ (g1 *ᶠ u1) +ᶠ wd2 *ᶠ (g2 *ᶠ u2) := by
    rw [inv_scale_cancel wd1 g1 s1 u1 hs1, inv_scale_cancel wd2 g2 s2 u2 hs2]
  have hgqa_head : ∀ wo sig pa pb : F,
      (wo /ᶠ s) *ᶠ (sig *ᶠ (pa *ᶠ (s *ᶠ va) +ᶠ pb *ᶠ (s *ᶠ vb))) =
      wo *ᶠ (sig *ᶠ (pa *ᶠ va +ᶠ pb *ᶠ vb)) := by
    intro wo sig pa pb
    have hfactor : pa *ᶠ (s *ᶠ va) +ᶠ pb *ᶠ (s *ᶠ vb) = s *ᶠ (pa *ᶠ va +ᶠ pb *ᶠ vb) := by
      rw [mul_left_comm pa s va, mul_left_comm pb s vb, ← OrderedField.left_distrib]
    rw [hfactor]
    exact inv_scale_cancel wo sig s (pa *ᶠ va +ᶠ pb *ᶠ vb) hs
  have h1 := hgqa_head wo1 sig1 pa1 pb1
  have h2 := hgqa_head wo2 sig2 pa2 pb2
  exact ⟨hswiglu, h1, by rw [h1, h2]⟩

end FieldBasics

-- =========================================================================
-- THEOREM 14f: Non-Vacuity Certification on Exact Rationals (QField)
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

theorem theorem14f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, QField.instOrderedFieldQField, OrderedField.zero_ne_one⟩

-- =========================================================================
-- THEOREM 14g: Concrete Empirical & Rational Witnesses (0 Axioms via decide)
-- =========================================================================

theorem theorem14g_concrete_empirical_witnesses :
    -- (1) Exact Plan S1a byte accounting: 10,736,838,368 B < 10.0000 GiB (10,737,418,240 B),
    --     579,872 B margin under 10 GiB, and -3,741,760 B vs Unsloth (10,740,580,128 B):
    ((10740565728 : Int) - 16 * 851968 +
      (8 * 412672 + 12 * 306176 + 4 * 306176 + 2 * 851968) = 10736838368 ∧
     (10736838368 : Int) < 10737418240 ∧
     (10737418240 : Int) - 10736838368 = 579872 ∧
     (10736838368 : Int) - 10740580128 = -3741760) ∧
    -- (2) Exact gold_n3 Condorcet frontier compression witness (p = 9653/10000, q = 9747/10000):
    --     5/6 <= p < q <= 1, and M_3(q) - M_3(p) < (q - p)/3 (in fact > 5x compression!):
    ((5 : Int) * 10000 ≤ 6 * 9653 ∧
     (9653 : Int) < 9747 ∧
     (9747 : Int) ≤ 10000 ∧
     3 * ((3 * 9747 * 9747 * 10000 - 2 * 9747 * 9747 * 9747) -
          (3 * 9653 * 9653 * 10000 - 2 * 9653 * 9653 * 9653)) <
       (9747 - 9653) * 10000 * 10000 ∧
     5 * ((3 * 9747 * 9747 * 10000 - 2 * 9747 * 9747 * 9747) -
          (3 * 9653 * 9653 * 10000 - 2 * 9653 * 9653 * 9653)) <
       (9747 - 9653) * 10000 * 10000) ∧
    -- (3) Exact Huber-Tail 1.5x < CVaR 50x slope bound (3/2 < 50, alpha*(1+beta*delta) = 3/100 < 1)
    --     and exact 18.1x (18.084x > 18) SNR jump witness:
    ((3 : Int) < 2 * 50 ∧
     (3 : Int) < 100 ∧
     (18 : Int) * (48345 * 226304) < 94343 * 2097152 ∧
     (1808 : Int) * (48345 * 226304) < 100 * (94343 * 2097152)) ∧
    -- (4) Concrete witnesses for T14a (Ledoit-Wolf), T14b (dispersion), T14d (FKL/RKL), T14e (rotation):
    --     (4a) Ledoit-Wolf S=4, V=2, rho=1/2 => eta* = 2/3, R(eta*) = 1/3 < R(0)=3, R(1)=1:
    ((2 * (4 + 2) = 3 * (2 + 2)) ∧
     (1 : Int) < 3 * 3 ∧ (1 : Int) < 3 * 1) ∧
    --     (4b) Tail dispersion p_bar=1/10, delta=1/20 => 9/10^2 = 81/100 > (17/20)*(19/20) = 323/400:
    ((17 : Int) * 19 < 4 * 81 ∧ (4 : Int) * 81 - 17 * 19 = 1) ∧
    --     (4c) Zero-shrinkage FKL/RKL balance aF=3, aR=2, betaF=2/3, betaR=3/2 => p=1, q=1, lam*=1/2:
    ((3 : Int) * (3 - 2) * 2 = 2 * (3 - 2) * 3) ∧
    --     (4d) 2x2 45-deg rotation vs diag(3, 1): 2 * (1/2) * (3 - 1)^2 = 4 > 0:
    ((2 : Int) * 1 * (3 - 1) * (3 - 1) = 8 ∧ (0 : Int) < 8) := by
  decide

#print axioms theorem14a_qep_ood_degradation_and_minimax_zero
#print axioms theorem14a_ledoit_wolf_ood_shrinkage
#print axioms theorem14b_tail_dispersion_chain_penalty
#print axioms theorem14b_heterogeneous_kpair_chain_penalty
#print axioms theorem14c_condorcet_phase_transition
#print axioms theorem14c_frontier_gap_compression
#print axioms theorem14d_finite_cvar_upper_bound
#print axioms theorem14d_huber_tail_slope_domination
#print axioms theorem14d_zero_shrinkage_fkl_rkl_blend
#print axioms theorem14e_orthogonal_diagonal_commutation_defect
#print axioms theorem14e_exact_swiglu_and_gqa_vo_gauges
#print axioms theorem14f_qfield_nonvacuity
#print axioms theorem14g_concrete_empirical_witnesses

end Pillar14
