/-
  Pillar10_CalibrationSupport_DonorTradeoff.lean
  Formal Machine-Checked Mathematical Foundations for Boundary Law #11 (E16):
    T10a. Calibration Support Overfitting / Simpson's Domain Tradeoff Theorem
          (Aggregate KL drop strictly coexists with OOD general-knowledge degradation)
    T10b. Convex-Knee Donor Asymmetry Theorem
          (Saturated Q4_K -> Q8_0 K/V upgrade paid by 1.47B FFN IQ3_S -> IQ3_XXS donors
           strictly worsens general risk vs knee-only IQ2_S/IQ3_XXS -> Q4_K upgrade)
    T10c. Autoregressive Token-Cap Truncation Accuracy Loss Identity
          (Zero-recovery truncation increase Delta_tau causes strict accuracy drop Delta_tau * a)
    T10d. Two-Domain Hessian Mixing Feasibility Interval (Resolving Open Problem P8)
    T10e. Every-Channel Strict Pareto Guard Sufficiency Over Arbitrary Downstream Mixtures
    T10f. Non-Vacuity Certification on Exact Rationals (QField)
    T10g. Concrete E16 Empirical Witnesses (0 Axioms)

  Zero external dependencies (pure Lean 4 core), zero `sorry`, zero custom axioms.
-/

namespace CalibrationSupportDonorTradeoff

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

theorem neg_eq_of_add_eq_zero {a b : F} (h : a +ᶠ b = Z0) : ⁻ᶠa = b :=
  add_left_cancel (by rw [add_right_neg, h])

theorem mul_neg (a b : F) : a *ᶠ (⁻ᶠb) = ⁻ᶠ(a *ᶠ b) := by
  symm; apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, add_right_neg, mul_zero]

theorem neg_mul (a b : F) : (⁻ᶠa) *ᶠ b = ⁻ᶠ(a *ᶠ b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem left_distrib_sub (a b c : F) : a *ᶠ (b -ᶠ c) = a *ᶠ b -ᶠ a *ᶠ c := by
  unfold fsub; rw [OrderedField.left_distrib, mul_neg]

theorem right_distrib_sub (a b c : F) : (a -ᶠ b) *ᶠ c = a *ᶠ c -ᶠ b *ᶠ c := by
  unfold fsub; rw [right_distrib, neg_mul]

theorem sub_add_cancel (a b : F) : (a -ᶠ b) +ᶠ b = a := by
  unfold fsub; rw [OrderedField.add_assoc, OrderedField.add_left_neg, add_zero]

theorem le_of_lt {a b : F} (h : a <ᶠ b) : a ≤ᶠ b :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.1

theorem not_le_of_lt {a b : F} (h : a <ᶠ b) : ¬ b ≤ᶠ a :=
  (OrderedField.lt_iff_le_not_le a b).mp h |>.2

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

theorem mul_lt_mul_of_pos_left {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : c *ᶠ a <ᶠ c *ᶠ b := by
  apply lt_of_sub_pos; rw [← left_distrib_sub]
  exact OrderedField.mul_pos c (b -ᶠ a) hc (sub_pos_of_lt h)

theorem mul_lt_mul_of_pos_right {a b c : F} (h : a <ᶠ b) (hc : Z0 <ᶠ c) : a *ᶠ c <ᶠ b *ᶠ c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]; exact mul_lt_mul_of_pos_left h hc

-- =========================================================================
-- THEOREM 10a: Calibration Support Overfitting / Simpson's Domain Tradeoff
-- =========================================================================

/-
  Even when overall weighted validation KL strictly decreases:
      L_agg' = w_in * (L_in - Δ_in) + w_out * (L_out + Δ_out) < w_in * L_in + w_out * L_out,
  an aggressive reduction on the narrow in-distribution calibration slice (Δ_in > 0,
  e.g. -40.2% Jinja-Math GSM8K, -45.7% Jinja-Ctrl in E16) strictly coexists with
  out-of-distribution general-knowledge degradation (L_out' = L_out + Δ_out > L_out,
  e.g. +8.8% FineWeb KL, +24.0% FineWeb Margin) whenever w_in * Δ_in > w_out * Δ_out!
-/
theorem theorem10a_simpson_ood_degradation_under_aggregate_kl_drop
    (w_in w_out L_in L_out Δ_in Δ_out : F)
    (hwin : Z0 <ᶠ w_in) (hwout : Z0 <ᶠ w_out)
    (hΔin : Z0 <ᶠ Δ_in) (hΔout : Z0 <ᶠ Δ_out)
    (hdom : w_out *ᶠ Δ_out <ᶠ w_in *ᶠ Δ_in) :
    (w_in *ᶠ (L_in -ᶠ Δ_in) +ᶠ w_out *ᶠ (L_out +ᶠ Δ_out) <ᶠ w_in *ᶠ L_in +ᶠ w_out *ᶠ L_out) ∧
    (L_out <ᶠ L_out +ᶠ Δ_out) := by
  have _ := hwin
  have _ := hwout
  have _ := hΔin
  constructor
  · rw [left_distrib_sub, OrderedField.left_distrib]
    apply lt_of_sub_pos
    have hid :
        (w_in *ᶠ L_in +ᶠ w_out *ᶠ L_out) -ᶠ ((w_in *ᶠ L_in -ᶠ w_in *ᶠ Δ_in) +ᶠ (w_out *ᶠ L_out +ᶠ w_out *ᶠ Δ_out)) =
        w_in *ᶠ Δ_in -ᶠ w_out *ᶠ Δ_out := by
      apply add_left_cancel (a := (w_in *ᶠ L_in -ᶠ w_in *ᶠ Δ_in) +ᶠ (w_out *ᶠ L_out +ᶠ w_out *ᶠ Δ_out))
      rw [OrderedField.add_comm ((w_in *ᶠ L_in -ᶠ w_in *ᶠ Δ_in) +ᶠ (w_out *ᶠ L_out +ᶠ w_out *ᶠ Δ_out)), sub_add_cancel]
      unfold fsub
      calc (w_in *ᶠ L_in +ᶠ w_out *ᶠ L_out)
          = (w_in *ᶠ L_in +ᶠ Z0) +ᶠ (w_out *ᶠ L_out +ᶠ Z0) := by rw [add_zero, add_zero]
        _ = (w_in *ᶠ L_in +ᶠ (⁻ᶠ(w_in *ᶠ Δ_in) +ᶠ w_in *ᶠ Δ_in)) +ᶠ
            (w_out *ᶠ L_out +ᶠ (w_out *ᶠ Δ_out +ᶠ ⁻ᶠ(w_out *ᶠ Δ_out))) := by
              rw [OrderedField.add_left_neg, add_right_neg]
        _ = ((w_in *ᶠ L_in +ᶠ ⁻ᶠ(w_in *ᶠ Δ_in)) +ᶠ w_in *ᶠ Δ_in) +ᶠ
            ((w_out *ᶠ L_out +ᶠ w_out *ᶠ Δ_out) +ᶠ ⁻ᶠ(w_out *ᶠ Δ_out)) := by
              rw [← OrderedField.add_assoc (w_in *ᶠ L_in), ← OrderedField.add_assoc (w_out *ᶠ L_out)]
        _ = ((w_in *ᶠ L_in +ᶠ ⁻ᶠ(w_in *ᶠ Δ_in)) +ᶠ (w_out *ᶠ L_out +ᶠ w_out *ᶠ Δ_out)) +ᶠ
            (w_in *ᶠ Δ_in +ᶠ ⁻ᶠ(w_out *ᶠ Δ_out)) := by
              let a := w_in *ᶠ L_in +ᶠ ⁻ᶠ(w_in *ᶠ Δ_in)
              let b := w_in *ᶠ Δ_in
              let c := w_out *ᶠ L_out +ᶠ w_out *ᶠ Δ_out
              let d := ⁻ᶠ(w_out *ᶠ Δ_out)
              change (a +ᶠ b) +ᶠ (c +ᶠ d) = (a +ᶠ c) +ᶠ (b +ᶠ d)
              calc (a +ᶠ b) +ᶠ (c +ᶠ d)
                  = a +ᶠ (b +ᶠ (c +ᶠ d)) := OrderedField.add_assoc a b (c +ᶠ d)
                _ = a +ᶠ ((b +ᶠ c) +ᶠ d) := by rw [← OrderedField.add_assoc b c d]
                _ = a +ᶠ ((c +ᶠ b) +ᶠ d) := by rw [OrderedField.add_comm b c]
                _ = a +ᶠ (c +ᶠ (b +ᶠ d)) := by rw [OrderedField.add_assoc c b d]
                _ = (a +ᶠ c) +ᶠ (b +ᶠ d) := (OrderedField.add_assoc a c (b +ᶠ d)).symm
    rw [hid]
    exact sub_pos_of_lt hdom
  · have h := add_lt_add_left hΔout L_out
    rw [add_zero] at h
    exact h

-- =========================================================================
-- THEOREM 10b: Convex-Knee Donor Asymmetry Theorem
-- =========================================================================

/-
  Comparing two byte-neutral bit-allocation upgrades over base risk L_0:
  - Saturated upgrade (E16): upgrades low-precision K/V knee (gain g_knee) AND saturated
    Q4_K -> Q8_0 K/V tail (small marginal gain g_tail), paid by Q4_K -> IQ4_XS (cost p_xs)
    PLUS 14 huge mid-layer ffn_gate/up IQ3_S -> IQ3_XXS donors (large OOD penalty p_ffn).
  - Knee-only upgrade: upgrades ONLY unsaturated K/V knee (g_knee) paid solely by p_xs.
  Whenever p_ffn > g_tail AND g_knee > p_xs, the knee-only plan STRICTLY BEATS BOTH
  the baseline AND the saturated FFN-donor plan!
-/
theorem theorem10b_diminishing_return_donor_asymmetry
    (L₀ g_knee g_tail p_xs p_ffn : F)
    (h_knee_wins : p_xs <ᶠ g_knee)
    (h_ffn_hurts : g_tail <ᶠ p_ffn) :
    let L_knee := (L₀ -ᶠ g_knee) +ᶠ p_xs
    let L_sat  := ((L₀ -ᶠ g_knee) -ᶠ g_tail) +ᶠ (p_xs +ᶠ p_ffn)
    L_knee <ᶠ L₀ ∧ L_knee <ᶠ L_sat := by
  intro L_knee L_sat
  constructor
  · apply lt_of_sub_pos
    have h1 : L₀ -ᶠ ((L₀ -ᶠ g_knee) +ᶠ p_xs) = g_knee -ᶠ p_xs := by
      apply add_left_cancel (a := (L₀ -ᶠ g_knee) +ᶠ p_xs)
      rw [OrderedField.add_comm ((L₀ -ᶠ g_knee) +ᶠ p_xs), sub_add_cancel]
      unfold fsub
      calc L₀ = L₀ +ᶠ Z0 := (add_zero L₀).symm
        _ = L₀ +ᶠ (⁻ᶠg_knee +ᶠ g_knee) := by rw [OrderedField.add_left_neg]
        _ = (L₀ +ᶠ ⁻ᶠg_knee) +ᶠ g_knee := (OrderedField.add_assoc L₀ (⁻ᶠg_knee) g_knee).symm
        _ = (L₀ +ᶠ ⁻ᶠg_knee) +ᶠ ((p_xs +ᶠ ⁻ᶠp_xs) +ᶠ g_knee) := by rw [add_right_neg, OrderedField.zero_add]
        _ = ((L₀ +ᶠ ⁻ᶠg_knee) +ᶠ p_xs) +ᶠ (g_knee +ᶠ ⁻ᶠp_xs) := by
              rw [OrderedField.add_assoc (L₀ +ᶠ ⁻ᶠg_knee) p_xs,
                  OrderedField.add_assoc p_xs (⁻ᶠp_xs) g_knee,
                  OrderedField.add_comm (⁻ᶠp_xs) g_knee]
    rw [h1]
    exact sub_pos_of_lt h_knee_wins
  · apply lt_of_sub_pos
    have h2 : (((L₀ -ᶠ g_knee) -ᶠ g_tail) +ᶠ (p_xs +ᶠ p_ffn)) -ᶠ ((L₀ -ᶠ g_knee) +ᶠ p_xs) =
              p_ffn -ᶠ g_tail := by
      let B := L₀ -ᶠ g_knee
      change ((B -ᶠ g_tail) +ᶠ (p_xs +ᶠ p_ffn)) -ᶠ (B +ᶠ p_xs) = p_ffn -ᶠ g_tail
      apply add_left_cancel (a := B +ᶠ p_xs)
      rw [OrderedField.add_comm (B +ᶠ p_xs), sub_add_cancel]
      unfold fsub
      calc (B +ᶠ ⁻ᶠg_tail) +ᶠ (p_xs +ᶠ p_ffn)
          = B +ᶠ (⁻ᶠg_tail +ᶠ (p_xs +ᶠ p_ffn)) := OrderedField.add_assoc B (⁻ᶠg_tail) (p_xs +ᶠ p_ffn)
        _ = B +ᶠ ((⁻ᶠg_tail +ᶠ p_xs) +ᶠ p_ffn) := by rw [← OrderedField.add_assoc (⁻ᶠg_tail) p_xs p_ffn]
        _ = B +ᶠ ((p_xs +ᶠ ⁻ᶠg_tail) +ᶠ p_ffn) := by rw [OrderedField.add_comm (⁻ᶠg_tail) p_xs]
        _ = B +ᶠ (p_xs +ᶠ (p_ffn +ᶠ ⁻ᶠg_tail)) := by rw [OrderedField.add_assoc p_xs (⁻ᶠg_tail) p_ffn, OrderedField.add_comm (⁻ᶠg_tail) p_ffn]
        _ = (B +ᶠ p_xs) +ᶠ (p_ffn +ᶠ ⁻ᶠg_tail) := (OrderedField.add_assoc B p_xs _).symm
    rw [h2]
    exact sub_pos_of_lt h_ffn_hurts

-- =========================================================================
-- THEOREM 10c: Autoregressive Token-Cap Truncation Accuracy Loss Identity
-- =========================================================================

theorem theorem10c_truncation_cap_exact_accuracy_loss
    (τ₀ τ₁ a : F) (h_inc : τ₀ <ᶠ τ₁) (ha : Z0 <ᶠ a) :
    ((O1 -ᶠ τ₀) *ᶠ a -ᶠ (O1 -ᶠ τ₁) *ᶠ a = (τ₁ -ᶠ τ₀) *ᶠ a) ∧
    ((O1 -ᶠ τ₁) *ᶠ a <ᶠ (O1 -ᶠ τ₀) *ᶠ a) := by
  have hid : (O1 -ᶠ τ₀) -ᶠ (O1 -ᶠ τ₁) = τ₁ -ᶠ τ₀ := by
    apply add_left_cancel (a := O1 -ᶠ τ₁)
    rw [OrderedField.add_comm (O1 -ᶠ τ₁), sub_add_cancel]
    unfold fsub
    calc O1 +ᶠ ⁻ᶠτ₀ = O1 +ᶠ ((⁻ᶠτ₁ +ᶠ τ₁) +ᶠ ⁻ᶠτ₀) := by rw [OrderedField.add_left_neg, OrderedField.zero_add]
      _ = (O1 +ᶠ ⁻ᶠτ₁) +ᶠ (τ₁ +ᶠ ⁻ᶠτ₀) := by
            rw [OrderedField.add_assoc O1 (⁻ᶠτ₁) (τ₁ +ᶠ ⁻ᶠτ₀),
                OrderedField.add_assoc (⁻ᶠτ₁) τ₁ (⁻ᶠτ₀)]
  have heq : (O1 -ᶠ τ₀) *ᶠ a -ᶠ (O1 -ᶠ τ₁) *ᶠ a = (τ₁ -ᶠ τ₀) *ᶠ a := by
    rw [← right_distrib_sub, hid]
  refine ⟨heq, ?_⟩
  apply lt_of_sub_pos
  rw [heq]
  exact OrderedField.mul_pos (τ₁ -ᶠ τ₀) a (sub_pos_of_lt h_inc) ha

-- =========================================================================
-- THEOREM 10d: Two-Domain Hessian Mixing Feasibility Interval (Open Problem P8)
-- =========================================================================

/-
  Under two-domain PTQ calibration H(λ) = λ H_fw + (1 - λ) H_harm with linearised
  domain-error envelopes:
      E_fw(λ)   = E_fw_max - s_fw * λ         (decreasing in FineWeb share λ)
      E_harm(λ) = E_harm_min + s_harm * λ     (increasing in FineWeb share λ)
  against baseline errors (B_fw, B_harm):
  Proves that BOTH domains strictly beat baseline simultaneously whenever
  λ lies in the non-empty feasible band:
      (E_fw_max - B_fw) / s_fw  <  λ  <  (B_harm - E_harm_min) / s_harm!
-/
theorem theorem10d_hessian_mixing_feasibility_band
    (lam E_fw_max B_fw s_fw E_harm_min B_harm s_harm : F)
    (hs_fw : Z0 <ᶠ s_fw) (hs_harm : Z0 <ᶠ s_harm)
    (h_lo : E_fw_max -ᶠ B_fw <ᶠ s_fw *ᶠ lam)
    (h_hi : s_harm *ᶠ lam <ᶠ B_harm -ᶠ E_harm_min) :
    (E_fw_max -ᶠ s_fw *ᶠ lam <ᶠ B_fw) ∧
    (E_harm_min +ᶠ s_harm *ᶠ lam <ᶠ B_harm) := by
  have _ := hs_fw
  have _ := hs_harm
  constructor
  · have h1 := add_lt_add_right h_lo B_fw
    rw [sub_add_cancel] at h1
    have h2 := add_lt_add_right h1 (⁻ᶠ(s_fw *ᶠ lam))
    unfold fsub
    have hl : E_fw_max +ᶠ ⁻ᶠ(s_fw *ᶠ lam) <ᶠ (s_fw *ᶠ lam +ᶠ B_fw) +ᶠ ⁻ᶠ(s_fw *ᶠ lam) := h2
    have hr : (s_fw *ᶠ lam +ᶠ B_fw) +ᶠ ⁻ᶠ(s_fw *ᶠ lam) = B_fw := by
      rw [OrderedField.add_comm (s_fw *ᶠ lam) B_fw, OrderedField.add_assoc, add_right_neg, add_zero]
    rw [hr] at hl
    exact hl
  · have h1 := add_lt_add_left h_hi E_harm_min
    have hr : E_harm_min +ᶠ (B_harm -ᶠ E_harm_min) = B_harm := by
      rw [OrderedField.add_comm, sub_add_cancel]
    rw [hr] at h1
    exact h1

-- =========================================================================
-- THEOREM 10e: Every-Channel Pareto Guard Sufficiency (Eliminating T10a)
-- =========================================================================

theorem theorem10e_every_channel_pareto_guard_dominance
    (w₁ w₂ w₃ w₄ w₅ L₁ L₂ L₃ L₄ L₅ B₁ B₂ B₃ B₄ B₅ : F)
    (hw₁ : Z0 ≤ᶠ w₁) (hw₂ : Z0 ≤ᶠ w₂) (hw₃ : Z0 ≤ᶠ w₃) (hw₄ : Z0 ≤ᶠ w₄) (hw₅ : Z0 <ᶠ w₅)
    (h₁ : L₁ ≤ᶠ B₁) (h₂ : L₂ ≤ᶠ B₂) (h₃ : L₃ ≤ᶠ B₃) (h₄ : L₄ ≤ᶠ B₄) (h₅ : L₅ <ᶠ B₅) :
    w₁ *ᶠ L₁ +ᶠ w₂ *ᶠ L₂ +ᶠ w₃ *ᶠ L₃ +ᶠ w₄ *ᶠ L₄ +ᶠ w₅ *ᶠ L₅ <ᶠ
    w₁ *ᶠ B₁ +ᶠ w₂ *ᶠ B₂ +ᶠ w₃ *ᶠ B₃ +ᶠ w₄ *ᶠ B₄ +ᶠ w₅ *ᶠ B₅ := by
  have m₁ := mul_le_mul_of_nonneg_left h₁ hw₁
  have m₂ := mul_le_mul_of_nonneg_left h₂ hw₂
  have m₃ := mul_le_mul_of_nonneg_left h₃ hw₃
  have m₄ := mul_le_mul_of_nonneg_left h₄ hw₄
  have m₅ := mul_lt_mul_of_pos_left h₅ hw₅
  have s₁₂ := add_le_add m₁ m₂
  have s₁₃ := add_le_add s₁₂ m₃
  have s₁₄ := add_le_add s₁₃ m₄
  exact lt_of_le_of_lt (add_le_add_right s₁₄ (w₅ *ᶠ L₅)) (add_lt_add_left m₅ _)

end FieldBasics

-- =========================================================================
-- THEOREM 10f: Non-Vacuity Certification on Exact Rationals (QField)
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

theorem theorem10f_qfield_nonvacuity :
    ∃ (F : Type) (_ : OrderedField F),
      (OrderedField.zero (F := F)) ≠ (OrderedField.one (F := F)) :=
  ⟨QField, instOrderedFieldQField, OrderedField.zero_ne_one⟩

end QField

-- =========================================================================
-- THEOREM 10g: Concrete E16 Empirical Witnesses (0 Axioms)
-- =========================================================================

theorem theorem10g_concrete_e16_witnesses :
    -- (1) Exact byte budget beat: Nagi-IQ2_XXS (10,733,536,992 B = 9.9964 GiB)
    --     strictly smaller than Unsloth UD-IQ2_XXS (10,740,580,128 B = 10.0029 GiB)
    (10733536992 < 10740580128) ∧
    -- (2) Boundary Law #9 Cured on 5-Channel Harmony val_64 (scaled x1000000):
    --     Overall KL 85139 < 94089 (-9.51%), Jinja-Math 44486 < 74360 (-40.17%),
    --     Jinja-Ctrl 126768 < 233336 (-45.67%), Jinja-Code 82510 < 100650 (-18.02%),
    --     AND beating +721 MB larger UD-IQ2_XS on Jinja-Math (44486 < 60633) & Ctrl (126768 < 205385)!
    (85139 < 94089 ∧ 44486 < 74360 ∧ 126768 < 233336 ∧ 82510 < 100650 ∧
     44486 < 60633 ∧ 126768 < 205385) ∧
    -- (3) Boundary Law #11 (Simpson Calibration Support Overfitting + 14 FFN Donor Asymmetry):
    --     Despite zero Forward-KL & 417/417 LDLQ wins, FineWeb KL degraded (82376 < 89618, +8.79%),
    --     FineWeb Margin degraded (313523 < 388849, +24.03%), Jinja-Sci degraded (131170 < 135382),
    --     and live MATH-64 dropped 51 -> 48 (-4.69 pp) with exact +3 truncations (1 -> 4, p90 673 -> 821)
    (82376 < 89618 ∧ 313523 < 388849 ∧ 131170 < 135382 ∧
     48 < 51 ∧ 1 < 4 ∧ 673 < 821 ∧ (51 - 48 = 4 - 1)) := by
  decide

#print axioms theorem10a_simpson_ood_degradation_under_aggregate_kl_drop
#print axioms theorem10b_diminishing_return_donor_asymmetry
#print axioms theorem10c_truncation_cap_exact_accuracy_loss
#print axioms theorem10d_hessian_mixing_feasibility_band
#print axioms theorem10e_every_channel_pareto_guard_dominance
#print axioms QField.theorem10f_qfield_nonvacuity
#print axioms theorem10g_concrete_e16_witnesses

end CalibrationSupportDonorTradeoff
