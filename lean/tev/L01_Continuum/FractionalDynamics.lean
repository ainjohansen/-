import Mathlib
import tev.L00_Basis.DeviatorAlgebra
import tev.L01_Continuum.VariationalPlasticity
import tev.L01_Continuum.SolenoidalC2

/-!
# СЛОЙ L01: ФРАКЦИОННАЯ ВЯЗКОУПРУГОСТЬ, ФУБИНИ IBP И РЕЛЯЦИОННАЯ ФАЗА
Объединяет `TevFractionalLagrangian`, `TevFractionalIBP` и `TevRelationalPhase`.
Единый объект `M_TEV_System` переведён на настоящие C²-потенциалы (`SolenoidalC2`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L01.FractionalDynamics

noncomputable section

open MeasureTheory
open Tev.L00 DeviatorAlgebra
open Tev.L01 VariationalPlasticity SolenoidalC2

-- ============================================================================
-- 1. Операторы Римана — Лиувилля и Капуто + вариационный принцип Риве
-- ============================================================================

def riemannLiouvilleLeft (α a : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  (1 / Real.Gamma α) * ∫ τ in a..t, (t - τ) ^ (α - 1) * f τ

def riemannLiouvilleRight (α b : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  (1 / Real.Gamma α) * ∫ τ in t..b, (τ - t) ^ (α - 1) * f τ

def caputoLeft (γ a : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  riemannLiouvilleLeft (1 - γ) a (deriv f) t

def caputoViscoelasticOrder (ε a : ℝ) (f : ℝ → ℝ) (t : ℝ) : ℝ :=
  riemannLiouvilleLeft ε a (deriv (deriv f)) t

theorem rl_left_at_start (α a : ℝ) (f : ℝ → ℝ) :
    riemannLiouvilleLeft α a f a = 0 := by
  dsimp [riemannLiouvilleLeft]; rw [intervalIntegral.integral_same, mul_zero]

theorem caputo_left_at_start (γ a : ℝ) (f : ℝ → ℝ) :
    caputoLeft γ a f a = 0 := by
  dsimp [caputoLeft]; exact rl_left_at_start (1 - γ) a (deriv f)

theorem rl_right_at_end (α b : ℝ) (f : ℝ → ℝ) :
    riemannLiouvilleRight α b f b = 0 := by
  dsimp [riemannLiouvilleRight]; rw [intervalIntegral.integral_same, mul_zero]

theorem rl_left_nonneg (α a t : ℝ) (f : ℝ → ℝ)
    (hα : 0 < α) (hat : a ≤ t)
    (hf : ∀ τ ∈ Set.Icc a t, 0 ≤ f τ) :
    0 ≤ riemannLiouvilleLeft α a f t := by
  dsimp [riemannLiouvilleLeft]
  have h_gam : 0 ≤ 1 / Real.Gamma α :=
    div_nonneg zero_le_one (le_of_lt (Real.Gamma_pos_of_pos hα))
  have h_int : 0 ≤ ∫ τ in a..t, (t - τ) ^ (α - 1) * f τ := by
    apply intervalIntegral.integral_nonneg hat
    intro τ hτ
    exact mul_nonneg (Real.rpow_nonneg (by linarith [hτ.2]) (α - 1)) (hf τ hτ)
  exact mul_nonneg h_gam h_int

theorem rl_left_add (α a t : ℝ) (f g : ℝ → ℝ)
    (hf : IntervalIntegrable (fun τ => (t - τ) ^ (α - 1) * f τ) volume a t)
    (hg : IntervalIntegrable (fun τ => (t - τ) ^ (α - 1) * g τ) volume a t) :
    riemannLiouvilleLeft α a (fun τ => f τ + g τ) t =
      riemannLiouvilleLeft α a f t + riemannLiouvilleLeft α a g t := by
  dsimp [riemannLiouvilleLeft]; simp_rw [mul_add]; rw [intervalIntegral.integral_add hf hg]; ring

theorem rl_left_smul (α a t c : ℝ) (f : ℝ → ℝ) :
    riemannLiouvilleLeft α a (fun τ => c * f τ) t =
      c * riemannLiouvilleLeft α a f t := by
  dsimp [riemannLiouvilleLeft]; simp_rw [mul_left_comm _ c]; rw [intervalIntegral.integral_const_mul]; ring

theorem caputo_left_add (γ a t : ℝ) (f g : ℝ → ℝ)
    (hf_diff : ∀ τ, DifferentiableAt ℝ f τ)
    (hg_diff : ∀ τ, DifferentiableAt ℝ g τ)
    (hIf : IntervalIntegrable (fun τ => (t - τ) ^ ((1 - γ) - 1) * deriv f τ) volume a t)
    (hIg : IntervalIntegrable (fun τ => (t - τ) ^ ((1 - γ) - 1) * deriv g τ) volume a t) :
    caputoLeft γ a (fun τ => f τ + g τ) t =
      caputoLeft γ a f t + caputoLeft γ a g t := by
  dsimp [caputoLeft]
  have h_deriv : deriv (fun τ => f τ + g τ) = fun τ => deriv f τ + deriv g τ := by
    ext τ; exact deriv_add (hf_diff τ) (hg_diff τ)
  rw [h_deriv]; exact rl_left_add (1 - γ) a t (deriv f) (deriv g) hIf hIg

theorem caputo_left_smul (γ a t c : ℝ) (f : ℝ → ℝ)
    (hf_diff : ∀ τ, DifferentiableAt ℝ f τ) :
    caputoLeft γ a (fun τ => c * f τ) t = c * caputoLeft γ a f t := by
  dsimp [caputoLeft]
  have h_deriv : deriv (fun τ => c * f τ) = fun τ => c * deriv f τ := by
    ext τ; exact deriv_const_mul c (hf_diff τ)
  rw [h_deriv]; exact rl_left_smul (1 - γ) a t c (deriv f)

def rieweAction (γ a b ρ₀ k_eff : ℝ) (u : ℝ → ℝ) : ℝ :=
  ∫ t in a..b, ((1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a u t) ^ 2 - (1 / 2 : ℝ) * k_eff * (u t) ^ 2)

def rieweFirstVariation (γ a b ρ₀ k_eff : ℝ) (u η : ℝ → ℝ) : ℝ :=
  ∫ t in a..b, (ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t - k_eff * u t * η t)

def rieweSecondVariation (γ a b ρ₀ k_eff : ℝ) (η : ℝ → ℝ) : ℝ :=
  ∫ t in a..b, ((1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a η t) ^ 2 - (1 / 2 : ℝ) * k_eff * (η t) ^ 2)

theorem riewe_action_variation_expansion (γ a b ρ₀ k_eff ε : ℝ) (u η : ℝ → ℝ)
    (h_lin : ∀ t, caputoLeft γ a (fun s => u s + ε * η s) t =
      caputoLeft γ a u t + ε * caputoLeft γ a η t)
    (hf0 : IntervalIntegrable (fun t =>
      (1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a u t) ^ 2 - (1 / 2 : ℝ) * k_eff * (u t) ^ 2) volume a b)
    (hf1 : IntervalIntegrable (fun t =>
      ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t - k_eff * u t * η t) volume a b)
    (hf2 : IntervalIntegrable (fun t =>
      (1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a η t) ^ 2 - (1 / 2 : ℝ) * k_eff * (η t) ^ 2) volume a b) :
    rieweAction γ a b ρ₀ k_eff (fun t => u t + ε * η t) =
      rieweAction γ a b ρ₀ k_eff u +
      ε * rieweFirstVariation γ a b ρ₀ k_eff u η +
      ε ^ 2 * rieweSecondVariation γ a b ρ₀ k_eff η := by
  let f0 : ℝ → ℝ := fun t => (1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a u t) ^ 2 - (1 / 2 : ℝ) * k_eff * (u t) ^ 2
  let f1 : ℝ → ℝ := fun t => ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t - k_eff * u t * η t
  let f2 : ℝ → ℝ := fun t => (1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a η t) ^ 2 - (1 / 2 : ℝ) * k_eff * (η t) ^ 2
  have h_integrand :
      (fun t => (1 / 2 : ℝ) * ρ₀ * (caputoLeft γ a (fun s => u s + ε * η s) t) ^ 2 -
        (1 / 2 : ℝ) * k_eff * (u t + ε * η t) ^ 2) =
      (fun t => (f0 t + ε * f1 t) + ε ^ 2 * f2 t) := by
    ext t; dsimp [f0, f1, f2]; rw [h_lin t]; ring
  dsimp [rieweAction, rieweFirstVariation, rieweSecondVariation]
  rw [h_integrand, intervalIntegral.integral_add (hf0.add (hf1.const_mul ε)) (hf2.const_mul (ε ^ 2)),
      intervalIntegral.integral_add hf0 (hf1.const_mul ε),
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]

theorem riewe_action_hasDerivAt_zero (γ a b ρ₀ k_eff : ℝ) (u η : ℝ → ℝ)
    (h_exp : ∀ ε : ℝ, rieweAction γ a b ρ₀ k_eff (fun t => u t + ε * η t) =
      rieweAction γ a b ρ₀ k_eff u +
      ε * rieweFirstVariation γ a b ρ₀ k_eff u η +
      ε ^ 2 * rieweSecondVariation γ a b ρ₀ k_eff η) :
    HasDerivAt (fun ε => rieweAction γ a b ρ₀ k_eff (fun t => u t + ε * η t))
      (rieweFirstVariation γ a b ρ₀ k_eff u η) 0 := by
  have h_fn : (fun ε => rieweAction γ a b ρ₀ k_eff (fun t => u t + ε * η t)) =
      (fun ε => rieweAction γ a b ρ₀ k_eff u +
        ε * rieweFirstVariation γ a b ρ₀ k_eff u η +
        ε ^ 2 * rieweSecondVariation γ a b ρ₀ k_eff η) := funext h_exp
  rw [h_fn]
  have h0 := hasDerivAt_const (0 : ℝ) (rieweAction γ a b ρ₀ k_eff u)
  have h1 := (hasDerivAt_id (0 : ℝ)).mul_const (rieweFirstVariation γ a b ρ₀ k_eff u η)
  have h2 := (hasDerivAt_pow 2 (0 : ℝ)).mul_const (rieweSecondVariation γ a b ρ₀ k_eff η)
  have h_sum := (h0.add h1).add h2
  have h_eq : (0 : ℝ) + 1 * rieweFirstVariation γ a b ρ₀ k_eff u η +
      ((2 : ℕ) : ℝ) * (0 : ℝ) ^ (2 - 1) * rieweSecondVariation γ a b ρ₀ k_eff η =
      rieweFirstVariation γ a b ρ₀ k_eff u η := by
    have h_pow : (0 : ℝ) ^ (2 - 1 : ℕ) = 0 := by norm_num
    rw [h_pow]; ring
  rw [h_eq] at h_sum
  exact h_sum

-- ============================================================================
-- 2. Дробное интегрирование по частям по Фубини — Тонелли и Эйлер — Лагранж
-- ============================================================================

lemma rpow_sub_left_integrable (α a t : ℝ) (hα : 0 < α) :
    IntervalIntegrable (fun τ => (t - τ) ^ (α - 1)) volume a t := by
  have h_rpow : IntervalIntegrable (fun u : ℝ => u ^ (α - 1)) volume 0 (t - a) :=
    intervalIntegral.intervalIntegrable_rpow' (by linarith)
  have h_comp := h_rpow.comp_sub_left t
  simp only [sub_zero, sub_sub_cancel] at h_comp
  exact h_comp.symm

lemma rpow_sub_left_integral (α a t : ℝ) (hα : 0 < α) :
    ∫ τ in a..t, (t - τ) ^ (α - 1) = (t - a) ^ α / α := by
  rw [intervalIntegral.integral_comp_sub_left (fun u : ℝ => u ^ (α - 1)) t (a := a) (b := t)]
  rw [sub_self, integral_rpow (Or.inl (by linarith : -1 < α - 1))]
  have h_exp : α - 1 + 1 = α := by ring
  rw [h_exp, Real.zero_rpow (ne_of_gt hα), sub_zero]

private lemma rl_left_inner_eq (α a b t : ℝ) (p q : ℝ → ℝ)
    (hα : 0 < α) (ht : t ∈ Set.Ioc a b) :
    ∫ τ in Set.Ioc a b, (if τ < t then p t * (t - τ) ^ (α - 1) * q τ else 0) =
      Real.Gamma α * (p t * riemannLiouvilleLeft α a q t) := by
  have h_ind : (fun τ => if τ < t then p t * (t - τ) ^ (α - 1) * q τ else 0) =
      (Set.Iio t).indicator (fun τ => p t * (t - τ) ^ (α - 1) * q τ) := rfl
  rw [h_ind, MeasureTheory.setIntegral_indicator measurableSet_Iio]
  have h_inter : Set.Ioc a b ∩ Set.Iio t = Set.Ioo a t := by
    ext τ; simp only [Set.mem_inter_iff, Set.mem_Ioc, Set.mem_Iio, Set.mem_Ioo]
    exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, le_trans (le_of_lt h.2) ht.2⟩, h.2⟩⟩
  rw [h_inter, MeasureTheory.setIntegral_congr_set Ioo_ae_eq_Ioc,
      ← intervalIntegral.integral_of_le (le_of_lt ht.1)]
  simp_rw [mul_assoc (p t)]; rw [intervalIntegral.integral_const_mul]
  dsimp [riemannLiouvilleLeft]
  have hΓ : Real.Gamma α ≠ 0 := ne_of_gt (Real.Gamma_pos_of_pos hα)
  calc
    p t * ∫ τ in a..t, (t - τ) ^ (α - 1) * q τ
      = (Real.Gamma α * (1 / Real.Gamma α)) * (p t * ∫ τ in a..t, (t - τ) ^ (α - 1) * q τ) := by
          rw [mul_one_div_cancel hΓ, one_mul]
    _ = Real.Gamma α * (p t * ((1 / Real.Gamma α) * ∫ τ in a..t, (t - τ) ^ (α - 1) * q τ)) := by
          ring

private lemma rl_right_inner_eq (α a b τ : ℝ) (p q : ℝ → ℝ)
    (hα : 0 < α) (hτ : τ ∈ Set.Ioc a b) :
    ∫ t in Set.Ioc a b, (if τ < t then p t * (t - τ) ^ (α - 1) * q τ else 0) =
      Real.Gamma α * (riemannLiouvilleRight α b p τ * q τ) := by
  have h_ind : (fun t => if τ < t then p t * (t - τ) ^ (α - 1) * q τ else 0) =
      (Set.Ioi τ).indicator (fun t => p t * (t - τ) ^ (α - 1) * q τ) := rfl
  rw [h_ind, MeasureTheory.setIntegral_indicator measurableSet_Ioi]
  have h_inter : Set.Ioc a b ∩ Set.Ioi τ = Set.Ioc τ b := by
    ext t; simp only [Set.mem_inter_iff, Set.mem_Ioc, Set.mem_Ioi]
    exact ⟨fun h => ⟨h.2, h.1.2⟩, fun h => ⟨⟨lt_trans hτ.1 h.1, h.2⟩, h.1⟩⟩
  rw [h_inter, ← intervalIntegral.integral_of_le hτ.2]
  have h_rew : (fun t => p t * (t - τ) ^ (α - 1) * q τ) =
      fun t => ((t - τ) ^ (α - 1) * p t) * q τ := by ext t; ring
  rw [h_rew, intervalIntegral.integral_mul_const]
  dsimp [riemannLiouvilleRight]
  have hΓ : Real.Gamma α ≠ 0 := ne_of_gt (Real.Gamma_pos_of_pos hα)
  calc
    (∫ t in τ..b, (t - τ) ^ (α - 1) * p t) * q τ
      = (Real.Gamma α * (1 / Real.Gamma α)) * ((∫ t in τ..b, (t - τ) ^ (α - 1) * p t) * q τ) := by
          rw [mul_one_div_cancel hΓ, one_mul]
    _ = Real.Gamma α * (((1 / Real.Gamma α) * ∫ t in τ..b, (t - τ) ^ (α - 1) * p t) * q τ) := by
          ring

theorem rl_fractional_ibp (α a b : ℝ) (hα : 0 < α) (hab : a ≤ b)
    (p q : ℝ → ℝ)
    (hp_cont : ContinuousOn p (Set.Icc a b))
    (hq_cont : ContinuousOn q (Set.Icc a b)) :
    ∫ t in a..b, p t * riemannLiouvilleLeft α a q t =
      ∫ τ in a..b, riemannLiouvilleRight α b p τ * q τ := by
  let μ : Measure ℝ := volume.restrict (Set.Ioc a b)
  have : IsFiniteMeasure μ := ⟨by dsimp [μ]; rw [Measure.restrict_apply_univ]; exact measure_Ioc_lt_top⟩
  obtain ⟨Mp0, hMp0⟩ := isCompact_Icc.exists_bound_of_continuousOn hp_cont
  obtain ⟨Mq0, hMq0⟩ := isCompact_Icc.exists_bound_of_continuousOn hq_cont
  let Mp : ℝ := max Mp0 0
  let Mq : ℝ := max Mq0 0
  have hMp_nonneg : 0 ≤ Mp := le_max_right _ _
  have hMq_nonneg : 0 ≤ Mq := le_max_right _ _
  have hp_bd : ∀ t ∈ Set.Icc a b, ‖p t‖ ≤ Mp := fun t ht => le_trans (hMp0 t ht) (le_max_left _ _)
  have hq_bd : ∀ τ ∈ Set.Icc a b, ‖q τ‖ ≤ Mq := fun τ hτ => le_trans (hMq0 τ hτ) (le_max_left _ _)
  let F : ℝ → ℝ → ℝ := fun t τ => if τ < t then p t * (t - τ) ^ (α - 1) * q τ else 0
  have hp_meas : AEStronglyMeasurable p μ :=
    (hp_cont.mono Set.Ioc_subset_Icc_self).aestronglyMeasurable measurableSet_Ioc
  have hq_meas : AEStronglyMeasurable q μ :=
    (hq_cont.mono Set.Ioc_subset_Icc_self).aestronglyMeasurable measurableSet_Ioc
  have hk_meas : AEStronglyMeasurable (fun z : ℝ × ℝ => (z.1 - z.2) ^ (α - 1)) (μ.prod μ) :=
    ((measurable_fst.sub measurable_snd).pow_const (α - 1)).aestronglyMeasurable
  have hF_meas : AEStronglyMeasurable (Function.uncurry F) (μ.prod μ) :=
    ((hp_meas.comp_fst.mul hk_meas).mul hq_meas.comp_snd).indicator
      (measurableSet_lt measurable_snd measurable_fst)
  have hK_int_of_mem : ∀ t ∈ Set.Ioc a b,
      Integrable (fun τ => if τ < t then (t - τ) ^ (α - 1) else 0) μ := by
    intro t ht
    have h_ind : (fun τ => if τ < t then (t - τ) ^ (α - 1) else 0) =
        (Set.Iio t).indicator (fun τ => (t - τ) ^ (α - 1)) := rfl
    rw [h_ind, integrable_indicator_iff measurableSet_Iio]
    dsimp [IntegrableOn, μ]
    rw [Measure.restrict_restrict measurableSet_Iio]
    have h_inter : Set.Iio t ∩ Set.Ioc a b = Set.Ioo a t := by
      ext τ; simp only [Set.mem_inter_iff, Set.mem_Iio, Set.mem_Ioc, Set.mem_Ioo]
      exact ⟨fun h => ⟨h.2.1, h.1⟩, fun h => ⟨h.2, ⟨h.1, le_trans (le_of_lt h.2) ht.2⟩⟩⟩
    rw [h_inter, Measure.restrict_congr_set Ioo_ae_eq_Ioc]
    exact (rpow_sub_left_integrable α a t hα).1
  have hK_integral_val : ∀ t ∈ Set.Ioc a b,
      ∫ τ, (if τ < t then (t - τ) ^ (α - 1) else 0) ∂μ = (t - a) ^ α / α := by
    intro t ht
    have h_ind : (fun τ => if τ < t then (t - τ) ^ (α - 1) else 0) =
        (Set.Iio t).indicator (fun τ => (t - τ) ^ (α - 1)) := rfl
    dsimp [μ]; rw [h_ind, MeasureTheory.setIntegral_indicator measurableSet_Iio]
    have h_inter : Set.Ioc a b ∩ Set.Iio t = Set.Ioo a t := by
      ext τ; simp only [Set.mem_inter_iff, Set.mem_Ioc, Set.mem_Iio, Set.mem_Ioo]
      exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, le_trans (le_of_lt h.2) ht.2⟩, h.2⟩⟩
    rw [h_inter, MeasureTheory.setIntegral_congr_set Ioo_ae_eq_Ioc,
        ← intervalIntegral.integral_of_le (le_of_lt ht.1)]
    exact rpow_sub_left_integral α a t hα
  have h_F_bound : ∀ t ∈ Set.Ioc a b, ∀ τ ∈ Set.Ioc a b,
      ‖F t τ‖ ≤ (Mp * Mq) * (if τ < t then (t - τ) ^ (α - 1) else 0) := by
    intro t ht τ hτ
    dsimp [F]
    by_cases hτt : τ < t
    · rw [ite_eq_left hτt, ite_eq_left hτt]
      have h_rpow_nonneg : 0 ≤ (t - τ) ^ (α - 1) := Real.rpow_nonneg (by linarith) _
      have hp_t : |p t| ≤ Mp := hp_bd t (Set.Ioc_subset_Icc_self ht)
      have hq_τ : |q τ| ≤ Mq := hq_bd τ (Set.Ioc_subset_Icc_self hτ)
      change |p t * (t - τ) ^ (α - 1) * q τ| ≤ Mp * Mq * (t - τ) ^ (α - 1)
      rw [abs_mul, abs_mul, abs_of_nonneg h_rpow_nonneg]
      calc
        |p t| * (t - τ) ^ (α - 1) * |q τ|
          ≤ Mp * (t - τ) ^ (α - 1) * Mq :=
              mul_le_mul (mul_le_mul_of_nonneg_right hp_t h_rpow_nonneg) hq_τ (abs_nonneg _)
                (mul_nonneg hMp_nonneg h_rpow_nonneg)
        _ = Mp * Mq * (t - τ) ^ (α - 1) := by ring
    · rw [ite_eq_right hτt, ite_eq_right hτt, abs_zero, mul_zero]
  have h_inner_of_mem : ∀ t ∈ Set.Ioc a b, Integrable (fun τ => F t τ) μ := by
    intro t ht
    have h_dom : Integrable (fun τ => (Mp * Mq) * (if τ < t then (t - τ) ^ (α - 1) else 0)) μ :=
      (hK_int_of_mem t ht).const_mul (Mp * Mq)
    have ht_meas : AEStronglyMeasurable (fun τ => F t τ) μ := by
      have hk_t : AEStronglyMeasurable (fun τ => (t - τ) ^ (α - 1)) μ :=
        ((measurable_const.sub measurable_id).pow_const (α - 1)).aestronglyMeasurable
      exact ((aestronglyMeasurable_const.mul hk_t).mul hq_meas).indicator measurableSet_Iio
    refine Integrable.mono' h_dom ht_meas ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with τ hτ
    exact h_F_bound t ht τ hτ
  have h_inner_int : ∀ᵐ t ∂μ, Integrable (fun τ => F t τ) μ := by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht; exact h_inner_of_mem t ht
  have h_outer_int : Integrable (fun t => ∫ τ, ‖F t τ‖ ∂μ) μ := by
    let C : ℝ := (Mp * Mq) * ((b - a) ^ α / α)
    refine Integrable.mono' (integrable_const C) hF_meas.norm.integral_prod_right' ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
    rw [Real.norm_of_nonneg (integral_nonneg (fun _ => norm_nonneg _))]
    have h_dom : Integrable (fun τ => (Mp * Mq) * (if τ < t then (t - τ) ^ (α - 1) else 0)) μ :=
      (hK_int_of_mem t ht).const_mul (Mp * Mq)
    have h_le_dom : ∫ τ, ‖F t τ‖ ∂μ ≤
        ∫ τ, (Mp * Mq) * (if τ < t then (t - τ) ^ (α - 1) else 0) ∂μ := by
      refine integral_mono_ae (h_inner_of_mem t ht).norm h_dom ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with τ hτ
      exact h_F_bound t ht τ hτ
    have h_eval_dom :
        (∫ τ, (Mp * Mq) * (if τ < t then (t - τ) ^ (α - 1) else 0) ∂μ) =
          (Mp * Mq) * ((t - a) ^ α / α) := by
      rw [integral_const_mul, hK_integral_val t ht]
    have h_pow_mono : (t - a) ^ α / α ≤ (b - a) ^ α / α :=
      div_le_div_of_nonneg_right
        (Real.rpow_le_rpow (by linarith [ht.1]) (by linarith [ht.2]) (le_of_lt hα)) (le_of_lt hα)
    have h_mul_mono : (Mp * Mq) * ((t - a) ^ α / α) ≤ C :=
      mul_le_mul_of_nonneg_left h_pow_mono (mul_nonneg hMp_nonneg hMq_nonneg)
    linarith
  have hF_prod : Integrable (Function.uncurry F) (μ.prod μ) :=
    (integrable_prod_iff hF_meas).mpr ⟨h_inner_int, h_outer_int⟩
  have h_swap := MeasureTheory.integral_integral_swap hF_prod
  have h_lhs_eq : (∫ t, ∫ τ, F t τ ∂μ ∂μ) =
      Real.Gamma α * ∫ t in a..b, p t * riemannLiouvilleLeft α a q t := by
    rw [intervalIntegral.integral_of_le hab, ← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioc (fun t ht => rl_left_inner_eq α a b t p q hα ht)
  have h_rhs_eq : (∫ τ, ∫ t, F t τ ∂μ ∂μ) =
      Real.Gamma α * ∫ τ in a..b, riemannLiouvilleRight α b p τ * q τ := by
    rw [intervalIntegral.integral_of_le hab, ← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioc (fun τ hτ => rl_right_inner_eq α a b τ p q hα hτ)
  rw [h_lhs_eq, h_rhs_eq] at h_swap
  exact mul_left_cancel₀ (ne_of_gt (Real.Gamma_pos_of_pos hα)) h_swap

def riemannLiouvilleDerivRight (γ b : ℝ) (p : ℝ → ℝ) (τ : ℝ) : ℝ :=
  - deriv (riemannLiouvilleRight (1 - γ) b p) τ

theorem caputo_left_ibp_with_rl_right (γ a b : ℝ)
    (hγ_lt : γ < 1) (hab : a ≤ b)
    (p η P' : ℝ → ℝ)
    (hp_cont : ContinuousOn p (Set.Icc a b))
    (hP_deriv : ∀ τ ∈ Set.uIcc a b,
      HasDerivAt (riemannLiouvilleRight (1 - γ) b p) (P' τ) τ)
    (hP'_int : IntervalIntegrable P' volume a b)
    (hη_diff : ∀ τ ∈ Set.uIcc a b, HasDerivAt η (deriv η τ) τ)
    (hη'_cont : ContinuousOn (deriv η) (Set.Icc a b))
    (ha : η a = 0) (hb : η b = 0) :
    ∫ t in a..b, p t * caputoLeft γ a η t =
      ∫ τ in a..b, riemannLiouvilleDerivRight γ b p τ * η τ := by
  have h1γ : 0 < 1 - γ := by linarith
  have h_rl := rl_fractional_ibp (1 - γ) a b h1γ hab p (deriv η) hp_cont hη'_cont
  change ∫ t in a..b, p t * caputoLeft γ a η t = _
  dsimp [caputoLeft]
  rw [h_rl]
  have hη'_int : IntervalIntegrable (deriv η) volume a b := hη'_cont.intervalIntegrable_of_Icc hab
  have h_ibp := intervalIntegral.integral_mul_deriv_eq_deriv_mul hP_deriv hη_diff hP'_int hη'_int
  rw [ha, hb, mul_zero, mul_zero, sub_zero, zero_sub] at h_ibp
  have h_eq : ∫ τ in a..b, riemannLiouvilleRight (1 - γ) b p τ * deriv η τ =
      ∫ τ in a..b, (- P' τ) * η τ := by
    rw [h_ibp, ← intervalIntegral.integral_neg]; congr 1; ext τ; ring
  rw [h_eq]
  refine intervalIntegral.integral_congr ?_
  intro τ hτ
  dsimp [riemannLiouvilleDerivRight]
  rw [(hP_deriv τ hτ).deriv]

theorem riewe_euler_lagrange_unconditional (γ a b ρ₀ k_eff : ℝ)
    (hγ_lt : γ < 1) (hab : a ≤ b)
    (u η P' : ℝ → ℝ)
    (hu_cap_cont : ContinuousOn (caputoLeft γ a u) (Set.Icc a b))
    (hP_deriv : ∀ τ ∈ Set.uIcc a b,
      HasDerivAt (riemannLiouvilleRight (1 - γ) b (caputoLeft γ a u)) (P' τ) τ)
    (hP'_int : IntervalIntegrable P' volume a b)
    (hη_diff : ∀ τ ∈ Set.uIcc a b, HasDerivAt η (deriv η τ) τ)
    (hη'_cont : ContinuousOn (deriv η) (Set.Icc a b))
    (ha : η a = 0) (hb : η b = 0)
    (h_stat : rieweFirstVariation γ a b ρ₀ k_eff u η = 0)
    (h_int1 : IntervalIntegrable (fun t => ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t) volume a b)
    (h_int2 : IntervalIntegrable (fun t => k_eff * u t * η t) volume a b)
    (h_int_adj : IntervalIntegrable (fun τ =>
      ρ₀ * riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ * η τ) volume a b) :
    ∫ τ in a..b, (ρ₀ * riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ - k_eff * u τ) * η τ = 0 := by
  have h_split : rieweFirstVariation γ a b ρ₀ k_eff u η =
      (∫ t in a..b, ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t) -
      (∫ t in a..b, k_eff * u t * η t) := by
    dsimp [rieweFirstVariation]; exact intervalIntegral.integral_sub h_int1 h_int2
  have h_ibp := caputo_left_ibp_with_rl_right γ a b hγ_lt hab
    (caputoLeft γ a u) η P' hu_cap_cont hP_deriv hP'_int hη_diff hη'_cont ha hb
  have h_dual :
      (∫ t in a..b, ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t) =
      (∫ τ in a..b, ρ₀ * riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ * η τ) := by
    have h_assoc1 : (fun t => ρ₀ * caputoLeft γ a u t * caputoLeft γ a η t) =
        (fun t => ρ₀ * (caputoLeft γ a u t * caputoLeft γ a η t)) := by ext t; ring
    have h_assoc2 : (fun τ => ρ₀ * riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ * η τ) =
        (fun τ => ρ₀ * (riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ * η τ)) := by
      ext τ; ring
    rw [h_assoc1, h_assoc2, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul, h_ibp]
  have h_sub_int :
      (∫ τ in a..b, ρ₀ * riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ * η τ) -
      (∫ t in a..b, k_eff * u t * η t) =
      ∫ τ in a..b, (ρ₀ * riemannLiouvilleDerivRight γ b (caputoLeft γ a u) τ - k_eff * u τ) * η τ := by
    rw [← intervalIntegral.integral_sub h_int_adj h_int2]; congr 1; ext τ; ring
  rw [← h_sub_int, ← h_dual, ← h_split]
  exact h_stat

-- ============================================================================
-- 3. Стрела времени, добротность Q(ε), реляционная фаза и полюса
-- ============================================================================

def fractionalTimeSymbol (ω ε : ℝ) : ℂ :=
  ((ω : ℂ) * Complex.I) ^ ((2 - ε : ℝ) : ℂ)

theorem fractional_symbol_polar_decomp (ω ε : ℝ) (hω : 0 < ω) :
    fractionalTimeSymbol ω ε =
      ((ω ^ (2 - ε) : ℝ) : ℂ) *
        (((- Real.cos (Real.pi * ε / 2) : ℝ) : ℂ) +
         ((Real.sin (Real.pi * ε / 2) : ℝ) : ℂ) * Complex.I) := by
  dsimp [fractionalTimeSymbol]
  have h_re : ((ω : ℂ) * Complex.I).re = 0 := by simp
  have h_im : 0 < ((ω : ℂ) * Complex.I).im := by simp [hω]
  have h_arg : ((ω : ℂ) * Complex.I).arg = Real.pi / 2 :=
    Complex.arg_eq_pi_div_two_iff.mpr ⟨h_re, h_im⟩
  have h_norm : ‖(ω : ℂ) * Complex.I‖ = ω := by
    rw [norm_mul, Complex.norm_real, Complex.norm_I, mul_one, Real.norm_of_nonneg (le_of_lt hω)]
  rw [Complex.cpow_ofReal, h_norm, h_arg]
  have h_ang : Real.pi / 2 * (2 - ε) = Real.pi - Real.pi * ε / 2 := by ring
  rw [h_ang, Real.cos_pi_sub, Real.sin_pi_sub]

theorem fractional_symbol_re (ω ε : ℝ) (hω : 0 < ω) :
    (fractionalTimeSymbol ω ε).re = - (ω ^ (2 - ε)) * Real.cos (Real.pi * ε / 2) := by
  rw [fractional_symbol_polar_decomp ω ε hω]
  simp only [Complex.mul_re, Complex.add_re, Complex.ofReal_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im]
  ring

theorem fractional_symbol_im (ω ε : ℝ) (hω : 0 < ω) :
    (fractionalTimeSymbol ω ε).im = (ω ^ (2 - ε)) * Real.sin (Real.pi * ε / 2) := by
  rw [fractional_symbol_polar_decomp ω ε hω]
  simp only [Complex.mul_im, Complex.add_im, Complex.mul_re, Complex.add_re,
    Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
  ring

theorem conservative_limit_at_eps_zero (ω : ℝ) (hω : 0 < ω) :
    (fractionalTimeSymbol ω 0).im = 0 ∧
    (fractionalTimeSymbol ω 0).re = - (ω ^ 2) := by
  rw [fractional_symbol_im ω 0 hω, fractional_symbol_re ω 0 hω]
  constructor
  · simp
  · have h_cos : Real.cos (Real.pi * 0 / 2) = 1 := by simp
    have h_pow : ω ^ (2 - (0 : ℝ)) = ω ^ 2 := by
      have : (2 - (0 : ℝ)) = ((2 : ℕ) : ℝ) := by norm_num
      rw [this, Real.rpow_natCast]
    rw [h_cos, h_pow]; ring

theorem arrow_of_time_strict_dissipation (ω ε : ℝ)
    (hω : 0 < ω) (hε_pos : 0 < ε) (hε_lt : ε < 1) :
    0 < (fractionalTimeSymbol ω ε).im ∧
    (fractionalTimeSymbol ω ε).re < 0 := by
  rw [fractional_symbol_im ω ε hω, fractional_symbol_re ω ε hω]
  have h_rpow : 0 < ω ^ (2 - ε) := Real.rpow_pos_of_pos hω (2 - ε)
  have hpi : 0 < Real.pi := Real.pi_pos
  have hθ_pos : 0 < Real.pi * ε / 2 := by positivity
  have hθ_half : Real.pi * ε / 2 < Real.pi / 2 := by nlinarith
  have h_sin : 0 < Real.sin (Real.pi * ε / 2) :=
    Real.sin_pos_of_pos_of_lt_pi hθ_pos (by linarith)
  have h_cos : 0 < Real.cos (Real.pi * ε / 2) :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith, hθ_half⟩
  exact ⟨mul_pos h_rpow h_sin, by linarith [mul_pos h_rpow h_cos]⟩

def fractionalQualityFactor (ε : ℝ) : ℝ :=
  Real.cos (Real.pi * ε / 2) / Real.sin (Real.pi * ε / 2)

theorem quality_factor_positive (ε : ℝ) (hε_pos : 0 < ε) (hε_lt : ε < 1) :
    0 < fractionalQualityFactor ε := by
  dsimp [fractionalQualityFactor]
  have hpi : 0 < Real.pi := Real.pi_pos
  have hθ_pos : 0 < Real.pi * ε / 2 := by positivity
  have hθ_half : Real.pi * ε / 2 < Real.pi / 2 := by nlinarith
  exact div_pos (Real.cos_pos_of_mem_Ioo ⟨by linarith, hθ_half⟩)
    (Real.sin_pos_of_pos_of_lt_pi hθ_pos (by linarith))

theorem quality_factor_from_symbol (ω ε : ℝ) (hω : 0 < ω) :
    - (fractionalTimeSymbol ω ε).re / (fractionalTimeSymbol ω ε).im =
      fractionalQualityFactor ε := by
  rw [fractional_symbol_re ω ε hω, fractional_symbol_im ω ε hω]
  dsimp [fractionalQualityFactor]
  have h_rpow_ne : ω ^ (2 - ε) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos hω (2 - ε))
  have h_neg : - (- (ω ^ (2 - ε)) * Real.cos (Real.pi * ε / 2)) =
      ω ^ (2 - ε) * Real.cos (Real.pi * ε / 2) := by ring
  rw [h_neg]
  exact mul_div_mul_left _ _ h_rpow_ne

abbrev WaveVector := EuclideanSpace ℝ (Fin 3)

def fracLaplacianSymbol (γ : ℝ) (k : WaveVector) : ℝ :=
  ‖k‖ ^ (2 * γ)

theorem fracLaplacianSymbol_nonneg (γ : ℝ) (k : WaveVector) :
    0 ≤ fracLaplacianSymbol γ k :=
  Real.rpow_nonneg (norm_nonneg k) (2 * γ)

theorem fracLaplacianSymbol_scaling (γ c : ℝ) (hc : 0 ≤ c) (k : WaveVector) :
    fracLaplacianSymbol γ (c • k) = c ^ (2 * γ) * fracLaplacianSymbol γ k := by
  dsimp [fracLaplacianSymbol]
  rw [norm_smul, Real.norm_of_nonneg hc]
  exact Real.mul_rpow hc (norm_nonneg k)

structure M_TEV_System where
  α : ℝ
  G₀ : ℝ
  ρ₀ : ℝ
  ε : ℝ
  γ_x : ℝ
  hα : 0 < α
  hG : 0 < G₀
  hρ : 0 < ρ₀
  hε_nonneg : 0 ≤ ε
  hε_lt : ε < 1
  hγ_pos : 0 < γ_x

/-- Замыкание единого объекта 𝔐_TEV на настоящих C²-потенциалах Намбу (без джетов) -/
theorem tev_unified_object_well_posed (sys : M_TEV_System)
    (H₁ H₂ : Space → ℝ) (h1 : ContDiff ℝ 2 H₁) (h2 : ContDiff ℝ 2 H₂) (x : Space)
    (σ : SymmetricStressTensor) (D : StrainRateTensor)
    (h_dx : D.dxx = fderiv ℝ (nambuVectorField H₁ H₂) x (e 0) 0)
    (h_dy : D.dyy = fderiv ℝ (nambuVectorField H₁ H₂) x (e 1) 1)
    (h_dz : D.dzz = fderiv ℝ (nambuVectorField H₁ H₂) x (e 2) 2)
    (s_trial : DeviatorSpace)
    (ω : ℝ) (hω : 0 < ω) (k : WaveVector) :
    (volumetric_strain_rate D = 0 ∧
      tensor_contract σ D = tensor_contract (deviator_tensor σ) D) ∧
    (∃! s_star, VariationalInequality (MisesAdmissibleCone sys.α sys.G₀) s_trial s_star) ∧
    ((sys.ε = 0 → (fractionalTimeSymbol ω sys.ε).im = 0) ∧
      (0 < sys.ε → 0 < (fractionalTimeSymbol ω sys.ε).im ∧ 0 < fractionalQualityFactor sys.ε)) ∧
    0 ≤ fracLaplacianSymbol sys.γ_x k := by
  have h_nm := nambu_c2_isochoric_mises_bridge H₁ H₂ h1 h2 x σ D h_dx h_dy h_dz
  have h_vi := tev_mises_plastic_relaxation_exists_unique
    sys.α sys.G₀ (le_of_lt sys.hα) (le_of_lt sys.hG) s_trial
  refine ⟨h_nm, h_vi, ⟨?_, ?_⟩, fracLaplacianSymbol_nonneg sys.γ_x k⟩
  · intro h_zero; rw [h_zero]; exact (conservative_limit_at_eps_zero ω hω).1
  · intro h_pos
    exact ⟨(arrow_of_time_strict_dissipation ω sys.ε hω h_pos sys.hε_lt).1,
           quality_factor_positive sys.ε h_pos sys.hε_lt⟩

-- ============================================================================
-- 4. Реляционная фаза (ликвидация t) и комплексные полюса резонансов
-- ============================================================================

structure CalibrationRuler where
  Mp : ℝ
  c : ℝ
  hbar : ℝ
  hMp : 0 < Mp
  hc : 0 < c
  hhbar : 0 < hbar

def protonRefFreq (r : CalibrationRuler) : ℝ := r.Mp * r.c ^ 2 / r.hbar

theorem protonRefFreq_pos (r : CalibrationRuler) : 0 < protonRefFreq r := by
  dsimp [protonRefFreq]; exact div_pos (mul_pos r.hMp (sq_pos_of_pos r.hc)) r.hhbar

def rescaleRuler (s : ℝ) (hs : 0 < s) (r : CalibrationRuler) : CalibrationRuler :=
  { Mp := s * r.Mp, c := r.c, hbar := r.hbar,
    hMp := mul_pos hs r.hMp, hc := r.hc, hhbar := r.hhbar }

def relationalPhase (r : CalibrationRuler) (t : ℝ) : ℝ := protonRefFreq r * t
def physicalFreq (r : CalibrationRuler) (Ω_k : ℝ) : ℝ := Ω_k * protonRefFreq r
def protonComptonLength (r : CalibrationRuler) : ℝ := r.hbar / (r.Mp * r.c)

theorem phase_evolution_eliminates_time (r : CalibrationRuler) (Ω_k t : ℝ) :
    physicalFreq r Ω_k * t = Ω_k * relationalPhase r t := by
  dsimp [physicalFreq, relationalPhase]; ring

theorem relational_spectrum_scale_invariant (r : CalibrationRuler)
    (s Ω_k : ℝ) (hs : 0 < s) :
    let r' := rescaleRuler s hs r
    physicalFreq r' Ω_k / protonRefFreq r' = Ω_k := by
  intro r'; dsimp [physicalFreq]
  exact mul_div_cancel_right₀ Ω_k (ne_of_gt (protonRefFreq_pos r'))

theorem spectral_ratio_ruler_independent (r : CalibrationRuler)
    (s Ω₁ Ω₂ : ℝ) (hs : 0 < s) :
    let r' := rescaleRuler s hs r
    physicalFreq r' Ω₁ / physicalFreq r' Ω₂ = Ω₁ / Ω₂ := by
  intro r'; dsimp [physicalFreq]
  exact mul_div_mul_right Ω₁ Ω₂ (ne_of_gt (protonRefFreq_pos r'))

theorem arc_length_phase_identity (r : CalibrationRuler) (s : ℝ) :
    relationalPhase r (s / r.c) = s / protonComptonLength r := by
  dsimp [relationalPhase, protonRefFreq, protonComptonLength]
  have hMp : r.Mp ≠ 0 := ne_of_gt r.hMp
  have hc : r.c ≠ 0 := ne_of_gt r.hc
  have hhb : r.hbar ≠ 0 := ne_of_gt r.hhbar
  have h_den : r.hbar / (r.Mp * r.c) ≠ 0 := div_ne_zero hhb (mul_ne_zero hMp hc)
  rw [eq_div_iff h_den]
  calc
    r.Mp * r.c ^ 2 / r.hbar * (s / r.c) * (r.hbar / (r.Mp * r.c))
      = s * (r.Mp / r.Mp) * (r.c / r.c) * (r.c / r.c) * (r.hbar / r.hbar) := by ring
    _ = s * 1 * 1 * 1 * 1 := by rw [div_self hMp, div_self hc, div_self hhb]
    _ = s := by ring

def complexPoleFreq (Ω_k Q_k : ℝ) : ℂ :=
  (Ω_k : ℂ) * (1 - Complex.I / (2 * (Q_k : ℂ)))

def stableAttractorFreq (Ω_k : ℝ) : ℂ := (Ω_k : ℂ)

lemma complexPole_decomp (Ω_k Q_k : ℝ) (hQ : Q_k ≠ 0) :
    complexPoleFreq Ω_k Q_k =
      (Ω_k : ℂ) + ((- (Ω_k / (2 * Q_k)) : ℝ) : ℂ) * Complex.I := by
  dsimp [complexPoleFreq]
  have hQ_c : (Q_k : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hQ
  have h2Q_c : (2 * (Q_k : ℂ)) ≠ 0 := mul_ne_zero (by norm_num) hQ_c
  apply mul_right_cancel₀ h2Q_c
  push_cast
  calc
    (↑Ω_k * (1 - Complex.I / (2 * ↑Q_k))) * (2 * ↑Q_k)
      = ↑Ω_k * (2 * ↑Q_k) - ↑Ω_k * (Complex.I / (2 * ↑Q_k) * (2 * ↑Q_k)) := by ring
    _ = ↑Ω_k * (2 * ↑Q_k) - ↑Ω_k * Complex.I := by rw [div_mul_cancel₀ _ h2Q_c]
    _ = (↑Ω_k + -(↑Ω_k / (2 * ↑Q_k)) * Complex.I) * (2 * ↑Q_k) := by
        calc
          ↑Ω_k * (2 * ↑Q_k) - ↑Ω_k * Complex.I
            = ↑Ω_k * (2 * ↑Q_k) - (↑Ω_k / (2 * ↑Q_k) * (2 * ↑Q_k)) * Complex.I := by
                rw [div_mul_cancel₀ _ h2Q_c]
          _ = (↑Ω_k + -(↑Ω_k / (2 * ↑Q_k)) * Complex.I) * (2 * ↑Q_k) := by ring

theorem complexPoleFreq_re (Ω_k Q_k : ℝ) (hQ : Q_k ≠ 0) :
    (complexPoleFreq Ω_k Q_k).re = Ω_k := by
  rw [complexPole_decomp Ω_k Q_k hQ]
  simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im]; ring

theorem complexPoleFreq_im (Ω_k Q_k : ℝ) (hQ : Q_k ≠ 0) :
    (complexPoleFreq Ω_k Q_k).im = - (Ω_k / (2 * Q_k)) := by
  rw [complexPole_decomp Ω_k Q_k hQ]
  simp only [Complex.add_im, Complex.ofReal_im, Complex.mul_im, Complex.ofReal_re,
    Complex.I_re, Complex.I_im]; ring

theorem causal_lower_half_plane_and_decay (Ω_k Q_k θ_p : ℝ)
    (hΩ : 0 < Ω_k) (hQ : 0 < Q_k) (hθ : 0 < θ_p) :
    (complexPoleFreq Ω_k Q_k).re = Ω_k ∧
    (complexPoleFreq Ω_k Q_k).im < 0 ∧
    Real.exp ((complexPoleFreq Ω_k Q_k).im * θ_p) < 1 := by
  have hQ_ne : Q_k ≠ 0 := ne_of_gt hQ
  rw [complexPoleFreq_re Ω_k Q_k hQ_ne, complexPoleFreq_im Ω_k Q_k hQ_ne]
  have h_im_neg : - (Ω_k / (2 * Q_k)) < 0 := by
    have h_pos_ratio : 0 < Ω_k / (2 * Q_k) := div_pos hΩ (mul_pos (by norm_num) hQ)
    linarith
  exact ⟨rfl, h_im_neg, Real.exp_lt_one_iff.mpr (mul_neg_of_neg_of_pos h_im_neg hθ)⟩

theorem stable_attractor_unitary (Ω_k θ_p : ℝ) :
    (stableAttractorFreq Ω_k).im = 0 ∧
    Real.exp ((stableAttractorFreq Ω_k).im * θ_p) = 1 := by
  dsimp [stableAttractorFreq]; simp

def resonanceDecayWidth (Ω_k Q_k : ℝ) : ℝ :=
  -2 * (complexPoleFreq Ω_k Q_k).im

theorem fractional_dissipation_sets_pole_width (Ω_k ε : ℝ)
    (hΩ : 0 < Ω_k) (hε_pos : 0 < ε) (hε_lt : ε < 1) :
    let Q := fractionalQualityFactor ε
    0 < Q ∧
    (complexPoleFreq Ω_k Q).im < 0 ∧
    resonanceDecayWidth Ω_k Q = Ω_k * Real.tan (Real.pi * ε / 2) := by
  intro Q
  have hQ_pos : 0 < Q := quality_factor_positive ε hε_pos hε_lt
  have hQ_ne : Q ≠ 0 := ne_of_gt hQ_pos
  have h_im_neg : (complexPoleFreq Ω_k Q).im < 0 := by
    rw [complexPoleFreq_im Ω_k Q hQ_ne]
    have h_pos_ratio : 0 < Ω_k / (2 * Q) := div_pos hΩ (mul_pos (by norm_num) hQ_pos)
    linarith
  refine ⟨hQ_pos, h_im_neg, ?_⟩
  dsimp [resonanceDecayWidth]
  rw [complexPoleFreq_im Ω_k Q hQ_ne]
  have h_width : -2 * - (Ω_k / (2 * Q)) = Ω_k / Q := by ring
  rw [h_width]
  dsimp [Q, fractionalQualityFactor]
  rw [Real.tan_eq_sin_div_cos, div_div_eq_mul_div, mul_comm Ω_k]
  ring

-- ============================================================================
-- 8. Вывод дробного порядка ε из добротности Q и связи с α (закрытие Пункта 4)
-- ============================================================================

/-- Модальное отображение: физическое отношение затухания γ = Γ/Ω ≥ 0 (либо γ = 1/Q)
    однозначно задаёт порядок наследственной памяти ε(γ) = (2/π) arctan(γ) -/
noncomputable def fractionalOrderFromDamping (γ : ℝ) : ℝ :=
  (2 / Real.pi) * Real.arctan γ

private lemma arctan_pos_of_pos {γ : ℝ} (hγ : 0 < γ) : 0 < Real.arctan γ := by
  by_contra h_le
  have h_le' : Real.arctan γ ≤ 0 := not_lt.mp h_le
  rcases eq_or_lt_of_le h_le' with h_eq | h_neg
  · have h_tan : γ = Real.tan 0 := by rw [← h_eq, Real.tan_arctan]
    rw [Real.tan_zero] at h_tan
    linarith
  · set θ : ℝ := - Real.arctan γ
    have hθ_pos : 0 < θ := neg_pos.mpr h_neg
    have hθ_lt_half : θ < Real.pi / 2 := by
      dsimp [θ]
      linarith [Real.neg_pi_div_two_lt_arctan γ]
    have hθ_lt_pi : θ < Real.pi := by linarith [Real.pi_pos]
    have hsin : 0 < Real.sin θ := Real.sin_pos_of_pos_of_lt_pi hθ_pos hθ_lt_pi
    have hcos : 0 < Real.cos θ :=
      Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], hθ_lt_half⟩
    have htan_pos : 0 < Real.tan θ := by
      rw [Real.tan_eq_sin_div_cos]
      exact div_pos hsin hcos
    have htan_neg : Real.tan θ = - γ := by
      dsimp [θ]
      rw [Real.tan_neg, Real.tan_arctan]
    linarith

/-- [КЛАСС I] Консервативный предел: при отсутствии утечки в континуум (γ = 0)
    дробный порядок тождественно равен 0 (унитарные стабильные аттракторы) -/
theorem fractional_order_zero_at_zero_damping :
    fractionalOrderFromDamping 0 = 0 := by
  dsimp [fractionalOrderFromDamping]
  rw [Real.arctan_zero, mul_zero]

/-- [КЛАСС I] Любое положительное затухание γ > 0 автоматически порождает
    допустимый порядок 0 < ε(γ) < 1 и точно воспроизводит добротность Q = 1/γ и ширину Ω·γ -/
theorem fractional_order_from_damping_exact (Ω γ : ℝ) (hγ : 0 < γ) :
    let ε := fractionalOrderFromDamping γ
    0 < ε ∧ ε < 1 ∧
    1 / Real.tan (Real.pi * ε / 2) = 1 / γ ∧
    Ω * Real.tan (Real.pi * ε / 2) = Ω * γ := by
  intro ε
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_ne : Real.pi ≠ 0 := Real.pi_ne_zero
  have harctan_pos : 0 < Real.arctan γ := arctan_pos_of_pos hγ
  have harctan_lt : Real.arctan γ < Real.pi / 2 := Real.arctan_lt_pi_div_two γ
  have h_eps_pos : 0 < ε := by
    dsimp [ε, fractionalOrderFromDamping]
    exact mul_pos (div_pos (by norm_num) hpi_pos) harctan_pos
  have h_eps_lt : ε < 1 := by
    dsimp [ε, fractionalOrderFromDamping]
    have h_mul := mul_lt_mul_of_pos_left harctan_lt (div_pos (by norm_num : (0 : ℝ) < 2) hpi_pos)
    have h_eq : (2 / Real.pi) * (Real.pi / 2) = 1 := by field_simp [hpi_ne]
    rw [h_eq] at h_mul
    exact h_mul
  have h_arg : Real.pi * ε / 2 = Real.arctan γ := by
    dsimp [ε, fractionalOrderFromDamping]
    field_simp [hpi_ne]
  refine ⟨h_eps_pos, h_eps_lt, ?_, ?_⟩
  · rw [h_arg, Real.tan_arctan]
  · rw [h_arg, Real.tan_arctan]

/-- [КЛАСС I + КЛАСС II] Следствие для граничной диссипации через порог α > 0:
    если мода связана со средой с эффективной проводимостью утечки γ = κ · α (κ > 0),
    то 0 < ε < 1 и диссипативный знак спектрального символа (sin(πε/2) > 0, cos(πε/2) > 0)
    следуют непосредственно из α > 0, не вводя второй константы среды -/
theorem arrow_of_time_induced_by_alpha_coupling (α κ : ℝ)
    (hα : 0 < α) (hκ : 0 < κ) :
    let ε := fractionalOrderFromDamping (κ * α)
    0 < ε ∧ ε < 1 ∧
    0 < Real.sin (Real.pi * ε / 2) ∧ 0 < Real.cos (Real.pi * ε / 2) := by
  intro ε
  have hγ : 0 < κ * α := mul_pos hκ hα
  rcases fractional_order_from_damping_exact 1 (κ * α) hγ with ⟨h0, h1, _, _⟩
  have h_pos_arg : 0 < Real.pi * ε / 2 := div_pos (mul_pos Real.pi_pos h0) (by norm_num)
  have h_lt_half : Real.pi * ε / 2 < Real.pi / 2 := by
    have h := mul_lt_mul_of_pos_left h1 Real.pi_pos
    linarith
  have h_lt_pi : Real.pi * ε / 2 < Real.pi := by linarith [Real.pi_pos]
  refine ⟨h0, h1, Real.sin_pos_of_pos_of_lt_pi h_pos_arg h_lt_pi,
    Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], h_lt_half⟩⟩

end

end Tev.L01.FractionalDynamics

/-! ## Поточечное уравнение Эйлера–Лагранжа (лемма Дюбуа–Реймона), вклад L08 -/

open Set MeasureTheory intervalIntegral

namespace Tev.L01.Continuum.DuBoisReymond

/-- **Основная лемма вариационного исчисления (Дюбуа–Реймон).** -/
theorem duBoisReymond_pointwise (a b : ℝ) (g : ℝ → ℝ)
    (hg : ContinuousOn g (Icc a b))
    (h : ∀ η : ℝ → ℝ, ContDiff ℝ (⊤ : ℕ∞) η → (∀ x, x ∉ Ioo a b → η x = 0) →
           ∫ t in a..b, g t * η t = 0) :
    ∀ x ∈ Ioo a b, g x = 0 := by
  intro x hx
  by_contra hx0
  have hab : a < b := lt_trans hx.1 hx.2
  have hcx : ContinuousAt g x := hg.continuousAt (Icc_mem_nhds hx.1 hx.2)
  have habs : 0 < |g x| := abs_pos.mpr hx0
  set ε : ℝ := |g x| / 2 with hεdef
  have hε : 0 < ε := by rw [hεdef]; linarith
  obtain ⟨δ, hδpos, hδ⟩ := Metric.continuousAt_iff.mp hcx ε hε
  have hxa : 0 < x - a := by linarith [hx.1]
  have hbx : 0 < b - x := by linarith [hx.2]
  set r : ℝ := min δ (min (x - a) (b - x)) with hrdef
  have hrpos : 0 < r := by rw [hrdef]; exact lt_min hδpos (lt_min hxa hbx)
  have hrδ : r ≤ δ := by rw [hrdef]; exact min_le_left _ _
  have hrxa : r ≤ x - a := le_trans (min_le_right _ _) (min_le_left _ _)
  have hrbx : r ≤ b - x := le_trans (min_le_right _ _) (min_le_right _ _)
  set φ : ContDiffBump x := ⟨r / 2, r, by linarith, by linarith⟩ with hφdef
  have hφsupp : Function.support φ = Metric.ball x r := by
    rw [show φ = (⟨r / 2, r, by linarith, by linarith⟩ : ContDiffBump x) from rfl]
    exact ContDiffBump.support_eq (f := (⟨r / 2, r, by linarith, by linarith⟩ : ContDiffBump x))
  have hsub : Function.support φ ⊆ Ioo a b := by
    intro y hy
    rw [hφsupp, Metric.mem_ball, Real.dist_eq] at hy
    have : |y - x| < r := hy
    rw [abs_lt] at this
    exact ⟨by linarith [this.1, hrxa], by linarith [this.2, hrbx]⟩
  have htest : ∀ y, y ∉ Ioo a b → φ y = 0 := by
    intro y hy
    have : y ∉ Function.support φ := fun hc => hy (hsub hc)
    simpa [Function.mem_support] using this
  have hzero := h φ (φ.contDiff : ContDiff ℝ (⊤ : ℕ∞) φ) htest
  have hφx : φ x = 1 := by
    apply ContDiffBump.one_of_mem_closedBall
    simp only [Metric.mem_closedBall, dist_self]
    positivity
  set s : ℝ := if 0 < g x then 1 else -1 with hsdef
  have hsg : s * g x = |g x| := by
    rcases lt_or_gt_of_ne hx0 with hneg | hpos
    · have : s = -1 := by rw [hsdef, ite_eq_right (not_lt.mpr hneg.le)]
      rw [this, abs_of_neg hneg]; ring
    · have : s = 1 := by rw [hsdef, ite_eq_left hpos]
      rw [this, abs_of_pos hpos]; ring
  have hsign_ball : ∀ t, |t - x| < r → s * g t = |g t| := by
    intro t ht
    have hd : dist t x < δ := by
      rw [Real.dist_eq]; exact lt_of_lt_of_le ht hrδ
    have hb : |g t - g x| < ε := by
      have := hδ hd; simpa [Real.dist_eq] using this
    have hb2 : |g t - g x| < |g x| / 2 := by rw [← hεdef]; exact hb
    rcases lt_or_gt_of_ne hx0 with hneg | hpos
    · have hsn : s = -1 := by rw [hsdef, ite_eq_right (not_lt.mpr hneg.le)]
      have htn : g t < 0 := by
        have h2 : g t - g x < |g x| / 2 := (abs_lt.mp hb2).2
        have h3 : |g x| / 2 = - (g x / 2) := by rw [abs_of_neg hneg]; ring
        linarith
      rw [hsn, abs_of_neg htn]; ring
    · have hsp : s = 1 := by rw [hsdef, ite_eq_left hpos]
      have htp : 0 < g t := by
        have h2 : -( |g x| / 2) < g t - g x := (abs_lt.mp hb2).1
        have h3 : |g x| / 2 = g x / 2 := by rw [abs_of_pos hpos]
        linarith
      rw [hsp, abs_of_pos htp]; ring
  set F : ℝ → ℝ := fun t => s * (g t * φ t) with hFdef
  have hFnonneg : ∀ t, 0 ≤ F t := by
    intro t
    rw [hFdef]; simp only
    by_cases ht : |t - x| < r
    · have hsgt : s * g t = |g t| := hsign_ball t ht
      have hφnn : 0 ≤ φ t := ContDiffBump.nonneg' φ t
      have : s * (g t * φ t) = (s * g t) * φ t := by ring
      rw [this, hsgt]
      positivity
    · have hnot : t ∉ Function.support φ := by
        rw [hφsupp, Metric.mem_ball, Real.dist_eq]; exact ht
      have : φ t = 0 := by simpa [Function.mem_support] using hnot
      rw [this, mul_zero, mul_zero]
  have hFcont : ContinuousOn F (Icc a b) := by
    apply ContinuousOn.mul continuousOn_const
    exact hg.mul ((φ.contDiff (n := (⊤ : ℕ∞))).continuous.continuousOn)
  have hFx : 0 < F x := by
    rw [hFdef]; simp only
    rw [hφx, mul_one, hsg]
    exact habs
  have hFpos : 0 < ∫ t in a..b, F t :=
    intervalIntegral.integral_pos hab hFcont (fun t _ => hFnonneg t)
      ⟨x, Ioo_subset_Icc_self hx, hFx⟩
  have hFs : ∫ t in a..b, F t = s * ∫ t in a..b, g t * φ t := by
    rw [hFdef]; simp only
    rw [← intervalIntegral.integral_const_mul]
  have hne : ∫ t in a..b, g t * φ t ≠ 0 := by
    intro h0
    rw [hFs, h0, mul_zero] at hFpos
    exact lt_irrefl _ hFpos
  exact hne hzero

/-- Поточечное уравнение Эйлера–Лагранжа для дробного вариационного принципа
Риве: если остаток `G τ = ρ₀ · RL-deriv τ - k_eff · u τ` непрерывен и его
интеграл против любой гладкой финитной пробной функции обращается в нуль
(что и даёт `riewe_euler_lagrange_unconditional` для каждого допустимого `η`),
то `G ≡ 0` поточечно. -/
theorem riewe_pointwise_equation
    (γ a b ρ₀ k_eff : ℝ) (u : ℝ → ℝ)
    (hG : ContinuousOn (fun τ =>
      ρ₀ * Tev.L01.FractionalDynamics.riemannLiouvilleDerivRight γ b
        (Tev.L01.FractionalDynamics.caputoLeft γ a u) τ - k_eff * u τ) (Icc a b))
    (h : ∀ η : ℝ → ℝ, ContDiff ℝ (⊤ : ℕ∞) η → (∀ x, x ∉ Ioo a b → η x = 0) →
      ∫ τ in a..b,
        (ρ₀ * Tev.L01.FractionalDynamics.riemannLiouvilleDerivRight γ b
          (Tev.L01.FractionalDynamics.caputoLeft γ a u) τ - k_eff * u τ) * η τ = 0) :
    ∀ τ ∈ Ioo a b,
      ρ₀ * Tev.L01.FractionalDynamics.riemannLiouvilleDerivRight γ b
        (Tev.L01.FractionalDynamics.caputoLeft γ a u) τ - k_eff * u τ = 0 :=
  duBoisReymond_pointwise a b _ hG h

/-- Усиление леммы Дюбуа–Реймона на весь замкнутый отрезок `[a, b]`
(не только внутренность): если `G` непрерывна на `[a, b]` и интегралы
против гладких финитных функций нулевые, то `G ≡ 0` на `[a, b]`. -/
theorem duBoisReymond_pointwise_Icc (a b : ℝ) (hab : a < b) (G : ℝ → ℝ)
    (hG : ContinuousOn G (Set.Icc a b))
    (h : ∀ η : ℝ → ℝ, ContDiff ℝ (⊤ : ℕ∞) η → (∀ x, x ∉ Set.Ioo a b → η x = 0) →
           ∫ t in a..b, G t * η t = 0) :
    ∀ x ∈ Set.Icc a b, G x = 0 := by
  have hIoo : Set.EqOn G (fun _ => 0) (Set.Ioo a b) :=
    fun x hx => duBoisReymond_pointwise a b G hG h x hx
  have hCIcc : Set.EqOn G (fun _ => 0) (Set.Icc a b) :=
    Set.EqOn.of_subset_closure hIoo hG continuousOn_const Set.Ioo_subset_Icc_self
      (by rw [closure_Ioo hab.ne])
  intro x hx
  exact hCIcc hx

/-! ## Поточечное уравнение Эйлера–Лагранжа из вариационного принципа для всех пробных -/

open Tev.L01.FractionalDynamics in
/-- Если вариация Риве обращается в нуль для **всех** гладких финитных пробных функций
(а сопутствующие интегрируемости выполнены), то остаток Эйлера–Лагранжа равен нулю
поточечно. Это усиление `riewe_euler_lagrange_unconditional`: интегральное тождество
применяется к каждой пробной функции, после чего работает лемма Дюбуа–Реймона. -/
theorem riewe_euler_lagrange_pointwise
    (γ a b ρ₀ k_eff : ℝ) (P' : ℝ → ℝ) (hγ : γ < 1) (hab : a ≤ b)
    (u : ℝ → ℝ)
    (hu_cap_cont : ContinuousOn (Tev.L01.FractionalDynamics.caputoLeft γ a u) (Set.Icc a b))
    (hP_deriv : ∀ τ ∈ Set.uIcc a b,
      HasDerivAt (Tev.L01.FractionalDynamics.riemannLiouvilleRight (1 - γ) b
        (Tev.L01.FractionalDynamics.caputoLeft γ a u)) (P' τ) τ)
    (hP'_int : IntervalIntegrable P' volume a b)
    (hG : ContinuousOn (fun τ =>
      ρ₀ * Tev.L01.FractionalDynamics.riemannLiouvilleDerivRight γ b
        (Tev.L01.FractionalDynamics.caputoLeft γ a u) τ - k_eff * u τ) (Set.Icc a b))
    (hint : ∀ η : ℝ → ℝ, ContDiff ℝ (⊤ : ℕ∞) η → (∀ x, x ∉ Set.Ioo a b → η x = 0) →
        IntervalIntegrable (fun t => ρ₀ *
          Tev.L01.FractionalDynamics.caputoLeft γ a u t *
          Tev.L01.FractionalDynamics.caputoLeft γ a η t) volume a b ∧
        IntervalIntegrable (fun t => k_eff * u t * η t) volume a b ∧
        IntervalIntegrable (fun τ =>
          ρ₀ * Tev.L01.FractionalDynamics.riemannLiouvilleDerivRight γ b
            (Tev.L01.FractionalDynamics.caputoLeft γ a u) τ * η τ) volume a b)
    (hstat : ∀ η : ℝ → ℝ, ContDiff ℝ (⊤ : ℕ∞) η → (∀ x, x ∉ Set.Ioo a b → η x = 0) →
        Tev.L01.FractionalDynamics.rieweFirstVariation γ a b ρ₀ k_eff u η = 0) :
    ∀ τ ∈ Set.Ioo a b,
      ρ₀ * Tev.L01.FractionalDynamics.riemannLiouvilleDerivRight γ b
        (Tev.L01.FractionalDynamics.caputoLeft γ a u) τ - k_eff * u τ = 0 := by
  apply riewe_pointwise_equation γ a b ρ₀ k_eff u hG
  intro η hη hsupp
  obtain ⟨hi1, hi2, hi3⟩ := hint η hη hsupp
  have hderiv : ∀ τ ∈ Set.uIcc a b, HasDerivAt η (deriv η τ) τ := fun τ _ =>
    ((hη.differentiable (by simp)).differentiableAt).hasDerivAt
  have hderivcont : ContinuousOn (deriv η) (Set.Icc a b) :=
    (hη.continuous_deriv (by simp)).continuousOn
  have ha : η a = 0 := hsupp a (by simp)
  have hb : η b = 0 := hsupp b (by simp)
  exact Tev.L01.FractionalDynamics.riewe_euler_lagrange_unconditional γ a b ρ₀ k_eff hγ hab
    u η P' hu_cap_cont hP_deriv hP'_int hderiv hderivcont ha hb (hstat η hη hsupp) hi1 hi2 hi3

/-! ## Непрерывность вольтеррова интеграла (основа непрерывности Caputo)

Ядро `(t-τ)^{p}` при `p > 0` ограничено на `[a,b]²`, поэтому параметрический
интеграл непрерывен по `t` (доминируемая сходимость
`continuousWithinAt_of_dominated_interval`). -/


lemma continuous_volterra (p : ℝ) (hp : 0 < p) (g : ℝ → ℝ) (hg : Continuous g)
    (a b : ℝ) (hab : a ≤ b) :
    ContinuousOn (fun t => ∫ τ in a..t, (t - τ) ^ p * g τ) (Icc a b) := by
  have hM0 : 0 ≤ b - a := by linarith
  have key : ∀ x₀ ∈ Icc a b,
      ContinuousWithinAt (fun t => ∫ τ in a..b, (max (t - τ) 0) ^ p * g τ) (Icc a b) x₀ := by
    intro x₀ hx₀
    apply continuousWithinAt_of_dominated_interval
    · filter_upwards with t
      exact (by fun_prop : Continuous fun τ => (max (t - τ) 0) ^ p * g τ).aestronglyMeasurable
    · filter_upwards [self_mem_nhdsWithin] with t ht
      filter_upwards with τ hτ
      rw [uIoc_of_le hab] at hτ
      rw [Real.norm_eq_abs, abs_mul]
      have hmax : max (t - τ) 0 ≤ b - a :=
        max_le (by linarith [ht.2, hτ.1.le]) hM0
      have hmaxnn : 0 ≤ max (t - τ) 0 := le_max_right _ _
      have hbnd : |(max (t - τ) 0) ^ p| ≤ (b - a) ^ p := by
        rw [abs_of_nonneg (Real.rpow_nonneg hmaxnn _)]
        exact Real.rpow_le_rpow hmaxnn hmax (le_of_lt hp)
      exact mul_le_mul_of_nonneg_right hbnd (abs_nonneg _)
    · exact (hg.abs.intervalIntegrable _ _).const_mul _
    · filter_upwards with τ _
      exact (by fun_prop : Continuous fun t => (max (t - τ) 0) ^ p * g τ).continuousAt.continuousWithinAt
  intro x hx
  have hval : ∀ t ∈ Icc a b, ∫ τ in a..b, (max (t - τ) 0) ^ p * g τ = ∫ τ in a..t, (t - τ) ^ p * g τ := by
    intro t ht
    have hcont_int : Continuous fun τ => (max (t - τ) 0) ^ p * g τ := by fun_prop
    have hleft : ∫ τ in a..t, (max (t - τ) 0) ^ p * g τ = ∫ τ in a..t, (t - τ) ^ p * g τ := by
      apply intervalIntegral.integral_congr
      intro τ hτ
      rw [uIcc_of_le ht.1] at hτ
      change max (t - τ) 0 ^ p * g τ = (t - τ) ^ p * g τ
      rw [max_eq_left (by linarith [hτ.2])]
    have hzero : ∫ τ in t..b, (max (t - τ) 0) ^ p * g τ = 0 := by
      rw [show (∫ τ in t..b, (max (t - τ) 0) ^ p * g τ) = ∫ τ in t..b, (0:ℝ) from ?_]
      · simp
      · apply intervalIntegral.integral_congr
        intro τ hτ
        rw [uIcc_of_le ht.2] at hτ
        change max (t - τ) 0 ^ p * g τ = 0
        rw [max_eq_right (by linarith [hτ.1]), Real.zero_rpow (ne_of_gt hp), zero_mul]
    rw [← hleft, ← intervalIntegral.integral_add_adjacent_intervals
      (hcont_int.intervalIntegrable _ _) (hcont_int.intervalIntegrable _ _), hzero, add_zero]
  have h_ident : (fun t => ∫ τ in a..b, (max (t - τ) 0) ^ p * g τ) =ᶠ[nhdsWithin x (Icc a b)]
      (fun t => ∫ τ in a..t, (t - τ) ^ p * g τ) := by
    filter_upwards [self_mem_nhdsWithin] with t ht
    exact hval t ht
  exact (key x hx).congr (fun y hy => (hval y hy).symm) (hval x hx).symm



/-! ## Оценка через теорему о среднем и предел `ψ` на диагонали -/

/-- MVT-оценка: если `‖(η')'‖ ≤ C` на `[lo, hi]`, то `|η'(y) − η'(x)| ≤ C|y − x|`. -/
lemma abs_deriv_sub_le {η : ℝ → ℝ} {C lo hi : ℝ}
    (hη' : ∀ z, DifferentiableAt ℝ (deriv η) z)
    (hC : ∀ z ∈ Set.Icc lo hi, ‖deriv (deriv η) z‖ ≤ C)
    {x y : ℝ} (hx : x ∈ Set.Icc lo hi) (hy : y ∈ Set.Icc lo hi) :
    |deriv η y - deriv η x| ≤ C * |y - x| := by
  have hs : Convex ℝ (Set.Icc lo hi) := convex_Icc _ _
  have h := Convex.norm_image_sub_le_of_norm_deriv_le (f := deriv η) (s := Set.Icc lo hi)
    (C := C) (fun z _ => hη' z) hC hs hx hy
  rwa [Real.norm_eq_abs, Real.norm_eq_abs] at h

/-- Предел ядра `ψ(t,τ) = (t−τ)_+^{−γ}·(η'(τ) − η'(t))` при `t → τ` равен нулю
(при `0 < γ < 1`), с оценкой `‖ψ‖ ≤ C·(t−τ)_+^{1−γ}`. -/
lemma tendsto_psi_at_diag (γ : ℝ) (hγ : γ < 1) (hγ0 : 0 < γ) (η : ℝ → ℝ)
    (hη' : ∀ z, DifferentiableAt ℝ (deriv η) z) (τ : ℝ)
    (C : ℝ) (_hC0 : 0 ≤ C) (hC : ∀ z ∈ Set.Icc (τ - 1) (τ + 1), ‖deriv (deriv η) z‖ ≤ C) :
    Filter.Tendsto
      (fun t => (max (t - τ) 0) ^ (-γ) * (deriv η τ - deriv η t))
      (nhds τ) (nhds 0) := by
  have hp : 0 < 1 - γ := by linarith
  have hbound : ∀ᶠ t in nhds τ,
      ‖(max (t - τ) 0) ^ (-γ) * (deriv η τ - deriv η t)‖ ≤
        C * (max (t - τ) 0) ^ (1 - γ) := by
    filter_upwards [Metric.ball_mem_nhds τ one_pos] with t ht
    rw [Metric.mem_ball, Real.dist_eq] at ht
    have ht1 : τ - 1 < t := by linarith [(abs_lt.mp ht).1]
    have ht2 : t < τ + 1 := by linarith [(abs_lt.mp ht).2]
    have hx : τ ∈ Set.Icc (τ - 1) (τ + 1) := ⟨by linarith, by linarith⟩
    have hy : t ∈ Set.Icc (τ - 1) (τ + 1) := ⟨by linarith, by linarith⟩
    have hmvt := abs_deriv_sub_le (C := C) (lo := τ - 1) (hi := τ + 1) (x := τ) (y := t)
      hη' hC hx hy
    have hsub : |deriv η τ - deriv η t| ≤ C * |t - τ| := by
      rw [abs_sub_comm]; exact hmvt
    have hmaxnn : 0 ≤ max (t - τ) 0 := le_max_right _ _
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg hmaxnn _)]
    by_cases htle : t ≤ τ
    · have hmax0 : max (t - τ) 0 = 0 := max_eq_right (by linarith)
      rw [hmax0, Real.zero_rpow (neg_ne_zero.mpr (ne_of_gt hγ0)),
        Real.zero_rpow (ne_of_gt hp), zero_mul, mul_zero]
    · have hmax : max (t - τ) 0 = t - τ := max_eq_left (by linarith)
      have hpos : 0 < t - τ := by linarith
      rw [hmax]
      calc (t - τ) ^ (-γ) * |deriv η τ - deriv η t|
          ≤ (t - τ) ^ (-γ) * (C * |t - τ|) :=
            mul_le_mul_of_nonneg_left hsub (Real.rpow_nonneg (le_of_lt hpos) _)
        _ = C * (t - τ) ^ (1 - γ) := by
            rw [abs_of_pos hpos]
            have hpow : (t - τ) ^ (1 - γ) = (t - τ) ^ (-γ) * (t - τ) := by
              rw [show (1:ℝ) - γ = -γ + 1 by ring, Real.rpow_add hpos, Real.rpow_one]
            calc (t - τ) ^ (-γ) * (C * (t - τ)) = C * ((t - τ) ^ (-γ) * (t - τ)) := by ring
              _ = C * (t - τ) ^ (1 - γ) := by rw [← hpow]
  have hto0 : Filter.Tendsto (fun t => C * (max (t - τ) 0) ^ (1 - γ)) (nhds τ) (nhds 0) := by
    have h1 : Filter.Tendsto (fun t => max (t - τ) 0) (nhds τ) (nhds 0) := by
      have hc : Continuous fun t : ℝ => max (t - τ) 0 := by fun_prop
      have h := hc.tendsto τ
      have h0 : max (τ - τ) 0 = 0 := by simp
      rwa [h0] at h
    have h2 : Filter.Tendsto (fun x : ℝ => x ^ (1 - γ)) (nhds 0) (nhds 0) := by
      have hcont : ContinuousAt (fun x : ℝ => x ^ (1 - γ)) 0 :=
        Real.continuousAt_rpow_const 0 (1 - γ) (Or.inr (le_of_lt hp))
      have := hcont.tendsto
      rwa [show (0:ℝ) ^ (1 - γ) = 0 by exact Real.zero_rpow (ne_of_gt hp)] at this
    have := h2.comp h1
    simpa using this.const_mul C
  have hpos : ∀ᶠ t in nhds τ,
      0 ≤ ‖(max (t - τ) 0) ^ (-γ) * (deriv η τ - deriv η t)‖ :=
    Filter.Eventually.of_forall (fun t => norm_nonneg _)
  have hnorm : Filter.Tendsto
      (fun t => ‖(max (t - τ) 0) ^ (-γ) * (deriv η τ - deriv η t)‖) (nhds τ) (nhds 0) :=
    tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hto0 hpos hbound
  rwa [tendsto_zero_iff_norm_tendsto_zero]

/-- Поточечная оценка ядра `ψ(t,τ) = (t−τ)_+^{−γ}(η'(τ)−η'(t))`:
`‖ψ‖ ≤ C·(t−τ)_+^{1−γ}` при `t, τ ∈ [lo, hi]`. -/
lemma abs_psi_le (γ : ℝ) (hγ : γ < 1) (hγ0 : 0 < γ) (η : ℝ → ℝ) {C lo hi : ℝ}
    (hη' : ∀ z, DifferentiableAt ℝ (deriv η) z)
    (hC : ∀ z ∈ Set.Icc lo hi, ‖deriv (deriv η) z‖ ≤ C)
    {t τ : ℝ} (ht : t ∈ Set.Icc lo hi) (hτ : τ ∈ Set.Icc lo hi) :
    |(max (t - τ) 0) ^ (-γ) * (deriv η τ - deriv η t)| ≤ C * (max (t - τ) 0) ^ (1 - γ) := by
  have hp : 0 < 1 - γ := by linarith
  have hmvt := abs_deriv_sub_le (C := C) hη' hC hτ ht
  have hsub : |deriv η τ - deriv η t| ≤ C * |t - τ| := by rw [abs_sub_comm]; exact hmvt
  have hmaxnn : 0 ≤ max (t - τ) 0 := le_max_right _ _
  rw [abs_mul, abs_of_nonneg (Real.rpow_nonneg hmaxnn _)]
  by_cases htle : t ≤ τ
  · have hmax0 : max (t - τ) 0 = 0 := max_eq_right (by linarith)
    rw [hmax0, Real.zero_rpow (neg_ne_zero.mpr (ne_of_gt hγ0)),
      Real.zero_rpow (ne_of_gt hp), zero_mul, mul_zero]
  · have hmax : max (t - τ) 0 = t - τ := max_eq_left (by linarith)
    have hpos : 0 < t - τ := by linarith
    rw [hmax]
    calc (t - τ) ^ (-γ) * |deriv η τ - deriv η t|
        ≤ (t - τ) ^ (-γ) * (C * |t - τ|) :=
          mul_le_mul_of_nonneg_left hsub (Real.rpow_nonneg (le_of_lt hpos) _)
      _ = C * (t - τ) ^ (1 - γ) := by
          rw [abs_of_pos hpos]
          have hpow : (t - τ) ^ (1 - γ) = (t - τ) ^ (-γ) * (t - τ) := by
            rw [show (1:ℝ) - γ = -γ + 1 by ring, Real.rpow_add hpos, Real.rpow_one]
          calc (t - τ) ^ (-γ) * (C * (t - τ)) = C * ((t - τ) ^ (-γ) * (t - τ)) := by ring
            _ = C * (t - τ) ^ (1 - γ) := by rw [← hpow]

/-- Непрерывность `t ↦ (t−τ)_+^{−γ}` в точке `x₀ ≠ τ` (при `γ > 0`). -/
lemma cont_rpow_max (γ : ℝ) (hγ0 : 0 < γ) (τ x₀ : ℝ) (h : x₀ ≠ τ) :
    ContinuousAt (fun t : ℝ => (max (t - τ) 0) ^ (-γ)) x₀ := by
  rcases lt_or_gt_of_ne h with hlt | hgt
  · have hev : ∀ᶠ t in nhds x₀, max (t - τ) 0 = 0 := by
      filter_upwards [Iio_mem_nhds hlt] with t ht
      rw [mem_Iio] at ht
      exact max_eq_right (by linarith)
    have hcongr : (fun t : ℝ => (max (t - τ) 0) ^ (-γ)) =ᶠ[nhds x₀] (fun _ => 0) := by
      filter_upwards [hev] with t ht
      rw [ht, Real.zero_rpow (neg_ne_zero.mpr (ne_of_gt hγ0))]
    exact (continuousAt_congr hcongr).mpr continuousAt_const
  · have hpos : 0 < x₀ - τ := by linarith
    have hcont : ContinuousAt (fun u : ℝ => u ^ (-γ)) (x₀ - τ) :=
      Real.continuousAt_rpow_const (x₀ - τ) (-γ) (Or.inl (ne_of_gt hpos))
    have hsub : ContinuousAt (fun t : ℝ => t - τ) x₀ := continuousAt_id.sub continuousAt_const
    have h1 : ContinuousAt (fun t : ℝ => (t - τ) ^ (-γ)) x₀ :=
      ContinuousAt.comp (g := fun u : ℝ => u ^ (-γ)) (f := fun t : ℝ => t - τ) (x := x₀) hcont hsub
    have hcongr : (fun t : ℝ => (t - τ) ^ (-γ)) =ᶠ[nhds x₀] (fun t => (max (t - τ) 0) ^ (-γ)) := by
      filter_upwards [Ioi_mem_nhds hgt] with t ht
      rw [mem_Ioi] at ht
      rw [max_eq_left (by linarith)]
    exact (continuousAt_congr hcongr).mp h1

end Tev.L01.Continuum.DuBoisReymond

