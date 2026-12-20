import Mathlib

/-!
# СЛОЙ L03: УНИВЕРСАЛЬНАЯ ТРИГОНОМЕТРИЯ КОИДЭ И ХЕЙГА — ВЕСТЕРГАРДА
1. Универсальные трёхфазные суммы cos и sin для произвольной фазы θ₀ ∈ ℝ.
2. Инвариантность формулы Коидэ Q = 2/3 и Q_ν = 8/15 для любой точки на окружности Лоде.
3. [КЛАСС I] Инварианты Коидэ как строгие константы движения:
   dQ/dθ ≡ 0 и dQ_ν/dθ ≡ 0 через `HasDerivAt` для всех θ ∈ ℝ.
4. Разложение сумм Хейга — Вестергарда через инварианты девиатора J₂ и среднее напряжение σ_m.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L03.KoideUniversal

noncomputable section

open scoped BigOperators

-- ============================================================================
-- 1. Точные значения тригонометрических фаз 2π/3 и 4π/3
-- ============================================================================

lemma cos_two_pi_div_three : Real.cos (2 * Real.pi / 3) = - (1 / 2 : ℝ) := by
  have h : 2 * Real.pi / 3 = Real.pi - Real.pi / 3 := by ring
  rw [h, Real.cos_pi_sub, Real.cos_pi_div_three]

lemma sin_two_pi_div_three : Real.sin (2 * Real.pi / 3) = Real.sqrt 3 / 2 := by
  have h : 2 * Real.pi / 3 = Real.pi - Real.pi / 3 := by ring
  rw [h, Real.sin_pi_sub, Real.sin_pi_div_three]

lemma cos_four_pi_div_three : Real.cos (4 * Real.pi / 3) = - (1 / 2 : ℝ) := by
  have h : 4 * Real.pi / 3 = Real.pi + Real.pi / 3 := by ring
  rw [h, Real.cos_add, Real.cos_pi, Real.sin_pi, Real.cos_pi_div_three]; ring

lemma sin_four_pi_div_three : Real.sin (4 * Real.pi / 3) = - (Real.sqrt 3 / 2) := by
  have h : 4 * Real.pi / 3 = Real.pi + Real.pi / 3 := by ring
  rw [h, Real.sin_add, Real.cos_pi, Real.sin_pi, Real.sin_pi_div_three]; ring

-- ============================================================================
-- 2. Универсальные трёхфазные тождества на окружности Лоде (cos и sin)
-- ============================================================================

theorem three_phase_cos_sum_universal (θ₀ : ℝ) :
    (∑ k : Fin 3, Real.cos (θ₀ + 2 * Real.pi * (k : ℝ) / 3)) = 0 := by
  rw [Fin.sum_univ_three]
  have h0 : θ₀ + 2 * Real.pi * ((0 : Fin 3) : ℝ) / 3 = θ₀ := by norm_num
  have h1 : θ₀ + 2 * Real.pi * ((1 : Fin 3) : ℝ) / 3 = θ₀ + 2 * Real.pi / 3 := by norm_num
  have h2 : θ₀ + 2 * Real.pi * ((2 : Fin 3) : ℝ) / 3 = θ₀ + 4 * Real.pi / 3 := by norm_num; ring
  rw [h0, h1, h2, Real.cos_add, Real.cos_add,
      cos_two_pi_div_three, sin_two_pi_div_three, cos_four_pi_div_three, sin_four_pi_div_three]
  ring

theorem three_phase_sin_sum_universal (θ₀ : ℝ) :
    (∑ k : Fin 3, Real.sin (θ₀ + 2 * Real.pi * (k : ℝ) / 3)) = 0 := by
  rw [Fin.sum_univ_three]
  have h0 : θ₀ + 2 * Real.pi * ((0 : Fin 3) : ℝ) / 3 = θ₀ := by norm_num
  have h1 : θ₀ + 2 * Real.pi * ((1 : Fin 3) : ℝ) / 3 = θ₀ + 2 * Real.pi / 3 := by norm_num
  have h2 : θ₀ + 2 * Real.pi * ((2 : Fin 3) : ℝ) / 3 = θ₀ + 4 * Real.pi / 3 := by norm_num; ring
  rw [h0, h1, h2, Real.sin_add, Real.sin_add,
      cos_two_pi_div_three, sin_two_pi_div_three, cos_four_pi_div_three, sin_four_pi_div_three]
  ring

theorem three_phase_cos_sq_sum_universal (θ₀ : ℝ) :
    (∑ k : Fin 3, (Real.cos (θ₀ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) = 3 / 2 := by
  rw [Fin.sum_univ_three]
  have h0 : θ₀ + 2 * Real.pi * ((0 : Fin 3) : ℝ) / 3 = θ₀ := by norm_num
  have h1 : θ₀ + 2 * Real.pi * ((1 : Fin 3) : ℝ) / 3 = θ₀ + 2 * Real.pi / 3 := by norm_num
  have h2 : θ₀ + 2 * Real.pi * ((2 : Fin 3) : ℝ) / 3 = θ₀ + 4 * Real.pi / 3 := by norm_num; ring
  rw [h0, h1, h2, Real.cos_add, Real.cos_add,
      cos_two_pi_div_three, sin_two_pi_div_three, cos_four_pi_div_three, sin_four_pi_div_three]
  have h_sq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have h_alg :
      (Real.cos θ₀) ^ 2 +
      (Real.cos θ₀ * -(1 / 2) - Real.sin θ₀ * (Real.sqrt 3 / 2)) ^ 2 +
      (Real.cos θ₀ * -(1 / 2) - Real.sin θ₀ * -(Real.sqrt 3 / 2)) ^ 2 =
      (3 / 2 : ℝ) * (Real.cos θ₀) ^ 2 + (1 / 2 : ℝ) * (Real.sqrt 3) ^ 2 * (Real.sin θ₀) ^ 2 := by
    ring
  rw [h_alg, h_sq3]
  calc
    (3 / 2 : ℝ) * (Real.cos θ₀) ^ 2 + (1 / 2 : ℝ) * 3 * (Real.sin θ₀) ^ 2
      = (3 / 2 : ℝ) * ((Real.cos θ₀) ^ 2 + (Real.sin θ₀) ^ 2) := by ring
    _ = (3 / 2 : ℝ) * 1 := by rw [Real.cos_sq_add_sin_sq θ₀]
    _ = 3 / 2 := by ring

-- ============================================================================
-- 3. Алгебраические инварианты Коидэ (точечная форма)
-- ============================================================================

theorem koide_exact_from_mises_balance
    (μ : ℝ) (hμ : μ ≠ 0) (c₁ c₂ c₃ : ℝ)
    (h_sum_zero : c₁ + c₂ + c₃ = 0)
    (h_sum_sq : c₁ ^ 2 + c₂ ^ 2 + c₃ ^ 2 = 3 / 2) :
    let r₁ := μ * (1 + Real.sqrt 2 * c₁)
    let r₂ := μ * (1 + Real.sqrt 2 * c₂)
    let r₃ := μ * (1 + Real.sqrt 2 * c₃)
    (r₁ ^ 2 + r₂ ^ 2 + r₃ ^ 2) / ((r₁ + r₂ + r₃) ^ 2) = 2 / 3 := by
  intro r₁ r₂ r₃
  have h_sum_r : r₁ + r₂ + r₃ = 3 * μ := by
    dsimp [r₁, r₂, r₃]
    calc
      μ * (1 + Real.sqrt 2 * c₁) + μ * (1 + Real.sqrt 2 * c₂) + μ * (1 + Real.sqrt 2 * c₃)
        = 3 * μ + μ * Real.sqrt 2 * (c₁ + c₂ + c₃) := by ring
      _ = 3 * μ + μ * Real.sqrt 2 * 0 := by rw [h_sum_zero]
      _ = 3 * μ := by ring
  have h_sqrt2_sq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have h_expand :
      (1 + Real.sqrt 2 * c₁) ^ 2 + (1 + Real.sqrt 2 * c₂) ^ 2 + (1 + Real.sqrt 2 * c₃) ^ 2 = 6 := by
    calc
      (1 + Real.sqrt 2 * c₁) ^ 2 + (1 + Real.sqrt 2 * c₂) ^ 2 + (1 + Real.sqrt 2 * c₃) ^ 2
        = 3 + 2 * Real.sqrt 2 * (c₁ + c₂ + c₃) +
            (Real.sqrt 2) ^ 2 * (c₁ ^ 2 + c₂ ^ 2 + c₃ ^ 2) := by ring
      _ = 3 + 2 * Real.sqrt 2 * 0 + 2 * (3 / 2) := by rw [h_sum_zero, h_sqrt2_sq, h_sum_sq]
      _ = 6 := by ring
  have h_sum_m : r₁ ^ 2 + r₂ ^ 2 + r₃ ^ 2 = 6 * μ ^ 2 := by
    dsimp [r₁, r₂, r₃]
    calc
      (μ * (1 + Real.sqrt 2 * c₁)) ^ 2 + (μ * (1 + Real.sqrt 2 * c₂)) ^ 2 +
      (μ * (1 + Real.sqrt 2 * c₃)) ^ 2
        = μ ^ 2 * ((1 + Real.sqrt 2 * c₁) ^ 2 + (1 + Real.sqrt 2 * c₂) ^ 2 +
                   (1 + Real.sqrt 2 * c₃) ^ 2) := by ring
      _ = μ ^ 2 * 6 := by rw [h_expand]
      _ = 6 * μ ^ 2 := by ring
  rw [h_sum_r, h_sum_m]
  have h_denom : 9 * μ ^ 2 ≠ 0 := mul_ne_zero (by norm_num) (pow_ne_zero 2 hμ)
  rw [show (3 * μ) ^ 2 = 9 * μ ^ 2 by ring, div_eq_iff h_denom]
  ring

theorem koide_2_div_3_universal (μ θ₀ : ℝ) (hμ : μ ≠ 0) :
    let c := fun k : Fin 3 => Real.cos (θ₀ + 2 * Real.pi * (k : ℝ) / 3)
    let r := fun k : Fin 3 => μ * (1 + Real.sqrt 2 * c k)
    (∑ k : Fin 3, (r k) ^ 2) / (∑ k : Fin 3, r k) ^ 2 = 2 / 3 := by
  intro c r
  rw [Fin.sum_univ_three, Fin.sum_univ_three]
  have h_sum := three_phase_cos_sum_universal θ₀
  have h_sq := three_phase_cos_sq_sum_universal θ₀
  rw [Fin.sum_univ_three] at h_sum h_sq
  exact koide_exact_from_mises_balance μ hμ (c 0) (c 1) (c 2) h_sum h_sq

theorem koide_neutrino_exact_for_any_angle
    (μ : ℝ) (hμ : μ ≠ 0) (c₁ c₂ c₃ : ℝ)
    (h_sum_zero : c₁ + c₂ + c₃ = 0)
    (h_sum_sq : c₁ ^ 2 + c₂ ^ 2 + c₃ ^ 2 = 3 / 2) :
    let r₁ := μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₁)
    let r₂ := μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₂)
    let r₃ := μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₃)
    (r₁ ^ 2 + r₂ ^ 2 + r₃ ^ 2) / ((r₁ + r₂ + r₃) ^ 2) = 8 / 15 := by
  intro r₁ r₂ r₃
  have h_sum_r : r₁ + r₂ + r₃ = 3 * μ := by
    dsimp [r₁, r₂, r₃]
    calc
      μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₁) + μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₂) +
      μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₃)
        = 3 * μ + μ * Real.sqrt (6 / 5 : ℝ) * (c₁ + c₂ + c₃) := by ring
      _ = 3 * μ + μ * Real.sqrt (6 / 5 : ℝ) * 0 := by rw [h_sum_zero]
      _ = 3 * μ := by ring
  have h_sqrt_sq : (Real.sqrt (6 / 5 : ℝ)) ^ 2 = 6 / 5 := Real.sq_sqrt (by norm_num)
  have h_expand :
      (1 + Real.sqrt (6 / 5 : ℝ) * c₁) ^ 2 + (1 + Real.sqrt (6 / 5 : ℝ) * c₂) ^ 2 +
      (1 + Real.sqrt (6 / 5 : ℝ) * c₃) ^ 2 = 24 / 5 := by
    calc
      (1 + Real.sqrt (6 / 5 : ℝ) * c₁) ^ 2 + (1 + Real.sqrt (6 / 5 : ℝ) * c₂) ^ 2 +
      (1 + Real.sqrt (6 / 5 : ℝ) * c₃) ^ 2
        = 3 + 2 * Real.sqrt (6 / 5 : ℝ) * (c₁ + c₂ + c₃) +
            (Real.sqrt (6 / 5 : ℝ)) ^ 2 * (c₁ ^ 2 + c₂ ^ 2 + c₃ ^ 2) := by ring
      _ = 3 + 2 * Real.sqrt (6 / 5 : ℝ) * 0 + (6 / 5 : ℝ) * (3 / 2) := by
          rw [h_sum_zero, h_sqrt_sq, h_sum_sq]
      _ = 24 / 5 := by ring
  have h_sum_m : r₁ ^ 2 + r₂ ^ 2 + r₃ ^ 2 = μ ^ 2 * (24 / 5) := by
    dsimp [r₁, r₂, r₃]
    calc
      (μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₁)) ^ 2 + (μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₂)) ^ 2 +
      (μ * (1 + Real.sqrt (6 / 5 : ℝ) * c₃)) ^ 2
        = μ ^ 2 * ((1 + Real.sqrt (6 / 5 : ℝ) * c₁) ^ 2 + (1 + Real.sqrt (6 / 5 : ℝ) * c₂) ^ 2 +
                   (1 + Real.sqrt (6 / 5 : ℝ) * c₃) ^ 2) := by ring
      _ = μ ^ 2 * (24 / 5) := by rw [h_expand]
  rw [h_sum_r, h_sum_m]
  have h_denom : 9 * μ ^ 2 ≠ 0 := mul_ne_zero (by norm_num) (pow_ne_zero 2 hμ)
  rw [show (3 * μ) ^ 2 = 9 * μ ^ 2 by ring, div_eq_iff h_denom]
  ring

theorem koide_neutrino_8_div_15_universal (μ θ₀ : ℝ) (hμ : μ ≠ 0) :
    let c := fun k : Fin 3 => Real.cos (θ₀ + 2 * Real.pi * (k : ℝ) / 3)
    let r := fun k : Fin 3 => μ * (1 + Real.sqrt (6 / 5 : ℝ) * c k)
    (∑ k : Fin 3, (r k) ^ 2) / (∑ k : Fin 3, r k) ^ 2 = 8 / 15 := by
  intro c r
  rw [Fin.sum_univ_three, Fin.sum_univ_three]
  have h_sum := three_phase_cos_sum_universal θ₀
  have h_sq := three_phase_cos_sq_sum_universal θ₀
  rw [Fin.sum_univ_three] at h_sum h_sq
  exact koide_neutrino_exact_for_any_angle μ hμ (c 0) (c 1) (c 2) h_sum h_sq

-- ============================================================================
-- 4. [КЛАСС I] КОНСТАНТЫ ДВИЖЕНИЯ И ЗАКОНЫ СОХРАНЕНИЯ: dQ/dθ ≡ 0
-- ============================================================================

/-- Сумма корней масс заряженных лептонов как функция непрерывного угла Лоде θ -/
def chargedLeptonSumSqrt (μ : ℝ) (θ : ℝ) : ℝ :=
  ∑ k : Fin 3, μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))

/-- Полная масса (упругая энергия девиатора) заряженных лептонов на орбите Лоде -/
def chargedLeptonSumMass (μ : ℝ) (θ : ℝ) : ℝ :=
  ∑ k : Fin 3, (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2

/-- Динамическое отношение Коидэ Q(θ) как функция угла Лоде -/
def koideChargedRatio (μ : ℝ) (θ : ℝ) : ℝ :=
  chargedLeptonSumMass μ θ / (chargedLeptonSumSqrt μ θ) ^ 2

theorem charged_lepton_sum_sqrt_const (μ θ : ℝ) :
    chargedLeptonSumSqrt μ θ = 3 * μ := by
  dsimp [chargedLeptonSumSqrt]
  have h_term : ∀ k : Fin 3,
      μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) =
      μ + (μ * Real.sqrt 2) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) := by
    intro k; ring
  simp_rw [h_term]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [three_phase_cos_sum_universal θ, mul_zero, add_zero]
  rw [Fin.sum_univ_three]
  ring

theorem charged_lepton_sum_mass_const (μ θ : ℝ) :
    chargedLeptonSumMass μ θ = 6 * μ ^ 2 := by
  dsimp [chargedLeptonSumMass]
  have h_sqrt2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have h_term : ∀ k : Fin 3,
      (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2 =
      μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
               2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by
    intro k
    calc
      (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2
        = μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by ring
      _ = μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
                   (Real.sqrt 2) ^ 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by ring
      _ = μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
                   2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by rw [h_sqrt2]
  simp_rw [h_term, ← Finset.mul_sum]
  have h_split : (∑ k : Fin 3,
      (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
       2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2)) = 6 := by
    have h_split_sum : (∑ k : Fin 3,
        (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
         2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2)) =
        (∑ k : Fin 3, (1 : ℝ)) +
        (2 * Real.sqrt 2) * (∑ k : Fin 3, Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) +
        2 * (∑ k : Fin 3, (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    rw [h_split_sum, three_phase_cos_sum_universal θ, three_phase_cos_sq_sum_universal θ]
    rw [Fin.sum_univ_three]
    ring
  rw [h_split]
  ring

theorem koide_charged_ratio_const (μ θ : ℝ) (hμ : μ ≠ 0) :
    koideChargedRatio μ θ = 2 / 3 := by
  dsimp [koideChargedRatio]
  rw [charged_lepton_sum_mass_const, charged_lepton_sum_sqrt_const]
  have h_den : (3 * μ) ^ 2 ≠ 0 := by
    have : 3 * μ ≠ 0 := mul_ne_zero (by norm_num) hμ
    positivity
  have h_alg : 6 * μ ^ 2 = (2 / 3 : ℝ) * (3 * μ) ^ 2 := by ring
  rw [h_alg, mul_div_cancel_right₀ (2 / 3 : ℝ) h_den]

/-- ТЕОРЕМА: Производная суммы корней масс по углу Лоде тождественно равна 0 -/
theorem charged_lepton_sum_sqrt_hasDerivAt (μ θ : ℝ) :
    HasDerivAt (chargedLeptonSumSqrt μ) 0 θ := by
  have h_fn : chargedLeptonSumSqrt μ = fun _ => 3 * μ := by
    ext t; exact charged_lepton_sum_sqrt_const μ t
  rw [h_fn]
  exact hasDerivAt_const θ (3 * μ)

/-- ТЕОРЕМА: Производная энергии девиатора по углу Лоде тождественно равна 0 -/
theorem charged_lepton_sum_mass_hasDerivAt (μ θ : ℝ) :
    HasDerivAt (chargedLeptonSumMass μ) 0 θ := by
  have h_fn : chargedLeptonSumMass μ = fun _ => 6 * μ ^ 2 := by
    ext t; exact charged_lepton_sum_mass_const μ t
  rw [h_fn]
  exact hasDerivAt_const θ (6 * μ ^ 2)

/-- ТЕОРЕМА (КОНСТАНТА ДВИЖЕНИЯ): Отношение Коидэ заряженных лептонов строго дифференциально
    инвариантно: dQ/dθ ≡ 0 для ВСЕХ углов Лоде θ ∈ ℝ -/
theorem koide_charged_ratio_hasDerivAt (μ θ : ℝ) (hμ : μ ≠ 0) :
    HasDerivAt (koideChargedRatio μ) 0 θ := by
  have h_fn : koideChargedRatio μ = fun _ => 2 / 3 := by
    ext t; exact koide_charged_ratio_const μ t hμ
  rw [h_fn]
  exact hasDerivAt_const θ (2 / 3)

-- ----------------------------------------------------------------------------
-- Нейтринные инварианты на окружности Лоде (Q_ν = 8/15)
-- ----------------------------------------------------------------------------

/-- Сумма корней масс нейтрино на орбите Лоде -/
def neutrinoSumSqrt (μ : ℝ) (θ : ℝ) : ℝ :=
  ∑ k : Fin 3, μ * (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))

/-- Полная масса нейтринного сектора на орбите Лоде -/
def neutrinoSumMass (μ : ℝ) (θ : ℝ) : ℝ :=
  ∑ k : Fin 3, (μ * (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2

/-- Динамическое отношение Коидэ нейтрино Q_ν(θ) -/
def koideNeutrinoRatio (μ : ℝ) (θ : ℝ) : ℝ :=
  neutrinoSumMass μ θ / (neutrinoSumSqrt μ θ) ^ 2

theorem neutrino_sum_sqrt_const (μ θ : ℝ) :
    neutrinoSumSqrt μ θ = 3 * μ := by
  dsimp [neutrinoSumSqrt]
  have h_term : ∀ k : Fin 3,
      μ * (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) =
      μ + (μ * Real.sqrt (6 / 5 : ℝ)) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) := by
    intro k; ring
  simp_rw [h_term]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [three_phase_cos_sum_universal θ, mul_zero, add_zero]
  rw [Fin.sum_univ_three]
  ring

theorem neutrino_sum_mass_const (μ θ : ℝ) :
    neutrinoSumMass μ θ = (24 / 5 : ℝ) * μ ^ 2 := by
  dsimp [neutrinoSumMass]
  have h_sqrt65 : (Real.sqrt (6 / 5 : ℝ)) ^ 2 = 6 / 5 := Real.sq_sqrt (by norm_num)
  have h_term : ∀ k : Fin 3,
      (μ * (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2 =
      μ ^ 2 * (1 + 2 * Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
               (6 / 5 : ℝ) * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by
    intro k
    calc
      (μ * (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2
        = μ ^ 2 * (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by ring
      _ = μ ^ 2 * (1 + 2 * Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
                   (Real.sqrt (6 / 5 : ℝ)) ^ 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by ring
      _ = μ ^ 2 * (1 + 2 * Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
                   (6 / 5 : ℝ) * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by rw [h_sqrt65]
  simp_rw [h_term, ← Finset.mul_sum]
  have h_split : (∑ k : Fin 3,
      (1 + 2 * Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
       (6 / 5 : ℝ) * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2)) = 24 / 5 := by
    have h_split_sum : (∑ k : Fin 3,
        (1 + 2 * Real.sqrt (6 / 5 : ℝ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) +
         (6 / 5 : ℝ) * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2)) =
        (∑ k : Fin 3, (1 : ℝ)) +
        (2 * Real.sqrt (6 / 5 : ℝ)) * (∑ k : Fin 3, Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) +
        (6 / 5 : ℝ) * (∑ k : Fin 3, (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    rw [h_split_sum, three_phase_cos_sum_universal θ, three_phase_cos_sq_sum_universal θ]
    rw [Fin.sum_univ_three]
    ring
  rw [h_split]
  ring

theorem koide_neutrino_ratio_const (μ θ : ℝ) (hμ : μ ≠ 0) :
    koideNeutrinoRatio μ θ = 8 / 15 := by
  dsimp [koideNeutrinoRatio]
  rw [neutrino_sum_mass_const, neutrino_sum_sqrt_const]
  have h_den : (3 * μ) ^ 2 ≠ 0 := by
    have : 3 * μ ≠ 0 := mul_ne_zero (by norm_num) hμ
    positivity
  have h_alg : (24 / 5 : ℝ) * μ ^ 2 = (8 / 15 : ℝ) * (3 * μ) ^ 2 := by ring
  rw [h_alg, mul_div_cancel_right₀ (8 / 15 : ℝ) h_den]

/-- ТЕОРЕМА (КОНСТАНТА ДВИЖЕНИЯ НЕЙТРИНО): dQ_ν/dθ ≡ 0 для ВСЕХ углов Лоде θ ∈ ℝ -/
theorem koide_neutrino_ratio_hasDerivAt (μ θ : ℝ) (hμ : μ ≠ 0) :
    HasDerivAt (koideNeutrinoRatio μ) 0 θ := by
  have h_fn : koideNeutrinoRatio μ = fun _ => 8 / 15 := by
    ext t; exact koide_neutrino_ratio_const μ t hμ
  rw [h_fn]
  exact hasDerivAt_const θ (8 / 15)

-- ============================================================================
-- 5. Суммы Хейга — Вестергарда через тензорные инварианты
-- ============================================================================

theorem haigh_westergaard_sums_universal (σ_m J₂ θ : ℝ) (hσ : σ_m ≠ 0) (hJ2 : 0 ≤ J₂) :
    let ξ := Real.sqrt 3 * σ_m
    let ρ := Real.sqrt (2 * J₂)
    let σ := fun k : Fin 3 =>
      σ_m * (1 + Real.sqrt 2 * (ρ / ξ) * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))
    (∑ k : Fin 3, σ k) = 3 * σ_m ∧
    (∑ k : Fin 3, (σ k) ^ 2) = 2 * J₂ + 3 * σ_m ^ 2 := by
  intro ξ ρ σ
  have h_c1 := three_phase_cos_sum_universal θ
  have h_c2 := three_phase_cos_sq_sum_universal θ
  set c := fun k : Fin 3 => Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
  set A := Real.sqrt 2 * (ρ / ξ)
  have h_sum1 : (∑ k : Fin 3, σ k) = 3 * σ_m := by
    dsimp [σ]; rw [Fin.sum_univ_three]; rw [Fin.sum_univ_three] at h_c1
    calc σ_m * (1 + A * c 0) + σ_m * (1 + A * c 1) + σ_m * (1 + A * c 2)
        = 3 * σ_m + σ_m * A * (c 0 + c 1 + c 2) := by ring
      _ = 3 * σ_m + σ_m * A * 0 := by rw [h_c1]
      _ = 3 * σ_m := by ring
  have h_A_sq : (σ_m * A) ^ 2 = (4 / 3 : ℝ) * J₂ := by
    dsimp [A, ρ, ξ]
    have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
    have hsq2J : (Real.sqrt (2 * J₂)) ^ 2 = 2 * J₂ := Real.sq_sqrt (by linarith)
    have h_mul : σ_m * (Real.sqrt 2 * (Real.sqrt (2 * J₂) / (Real.sqrt 3 * σ_m))) =
        (Real.sqrt 2 * Real.sqrt (2 * J₂)) / Real.sqrt 3 := by field_simp [hσ]
    rw [h_mul, div_pow, mul_pow, hsq2, hsq2J, hsq3]; ring
  have h_sum2 : (∑ k : Fin 3, (σ k) ^ 2) = 2 * J₂ + 3 * σ_m ^ 2 := by
    dsimp [σ]; rw [Fin.sum_univ_three]; rw [Fin.sum_univ_three] at h_c1 h_c2
    calc (σ_m * (1 + A * c 0)) ^ 2 + (σ_m * (1 + A * c 1)) ^ 2 + (σ_m * (1 + A * c 2)) ^ 2
        = 3 * σ_m ^ 2 + 2 * σ_m * (σ_m * A) * (c 0 + c 1 + c 2) +
            (σ_m * A) ^ 2 * ((c 0) ^ 2 + (c 1) ^ 2 + (c 2) ^ 2) := by ring
      _ = 3 * σ_m ^ 2 + 2 * σ_m * (σ_m * A) * 0 + ((4 / 3 : ℝ) * J₂) * (3 / 2) := by
          rw [h_c1, h_c2, h_A_sq]
      _ = 2 * J₂ + 3 * σ_m ^ 2 := by ring
  exact ⟨h_sum1, h_sum2⟩

-- ============================================================================
-- 6. Третий инвариант J₃(θ), вариационный вывод углов 2/9, π - 2/3 и δ_CP
-- ============================================================================

/-- [КЛАСС I] Точная формула третьего инварианта девиатора J₃(θ) = s₀ s₁ s₂
    в координатах Хейга — Вестергарда: в отличие от I₁ и J₂, именно J₃ зависит
    от угла Лоде как (1/4)(σ_m A)³ cos(3θ), снимая U(1)-вырождение окружности Лоде. -/
theorem haigh_westergaard_J3_exact (σ_m A θ : ℝ) :
    let s := fun k : Fin 3 => σ_m * A * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
    s 0 * s 1 * s 2 = (1 / 4 : ℝ) * (σ_m * A) ^ 3 * Real.cos (3 * θ) := by
  intro s
  have hs0 : s 0 = σ_m * A * Real.cos θ := by
    dsimp [s]; congr 2; simp only [Nat.cast_zero]; ring
  have hs1 : s 1 = σ_m * A * Real.cos (θ + 2 * Real.pi / 3) := by
    dsimp [s]; congr 2; simp only [Nat.cast_one]; ring
  have hs2 : s 2 = σ_m * A * Real.cos (θ + 4 * Real.pi / 3) := by
    dsimp [s]; congr 2; ring
  have h_cos3 : Real.cos (3 * θ) =
      (Real.cos θ) ^ 3 - 3 * Real.cos θ * (Real.sin θ) ^ 2 := by
    have ha : 3 * θ = 2 * θ + θ := by ring
    have hb : 2 * θ = θ + θ := by ring
    rw [ha, Real.cos_add, hb, Real.cos_add, Real.sin_add]
    ring
  have h_sq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  rw [hs0, hs1, hs2, Real.cos_add, Real.cos_add,
      cos_two_pi_div_three, sin_two_pi_div_three, cos_four_pi_div_three, sin_four_pi_div_three,
      h_cos3]
  have h_alg :
      (σ_m * A * Real.cos θ) *
      (σ_m * A * (Real.cos θ * -(1 / 2) - Real.sin θ * (Real.sqrt 3 / 2))) *
      (σ_m * A * (Real.cos θ * -(1 / 2) - Real.sin θ * -(Real.sqrt 3 / 2))) =
      (1 / 4 : ℝ) * (σ_m * A) ^ 3 *
        ((Real.cos θ) ^ 3 - (Real.sqrt 3) ^ 2 * Real.cos θ * (Real.sin θ) ^ 2) := by
    ring
  rw [h_alg, h_sq3]

/-- Вариационный функционал фазового кручения на плоском 2D-торе (жёсткость p², момент q) -/
def torusPhaseTwistEnergy (p q θ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * p ^ 2 * θ ^ 2 - q * θ

/-- [КЛАСС III: условная квадратичная параметризация] Минимум ВВЕДЁННОЙ ВРУЧНУЮ
    квадратичной энергии кручения на плоском 2D-торе: θ* = q / p² (= 2/9 при p=3, q=2).
    Это не вывод лептонного угла из протонного узла: вид энергии и значения (p,q)
    постулированы (Уровень Б). -/
theorem torus_phase_twist_variational_minimum (p q : ℝ) (hp : p ≠ 0) :
    (∀ θ : ℝ, HasDerivAt (torusPhaseTwistEnergy p q) (p ^ 2 * θ - q) θ) ∧
    (∀ θ : ℝ, deriv (torusPhaseTwistEnergy p q) θ = 0 ↔ θ = q / p ^ 2) ∧
    (∀ θ : ℝ, θ ≠ q / p ^ 2 →
      torusPhaseTwistEnergy p q (q / p ^ 2) < torusPhaseTwistEnergy p q θ) := by
  have hd : ∀ θ : ℝ, HasDerivAt (torusPhaseTwistEnergy p q) (p ^ 2 * θ - q) θ := by
    intro θ
    have h1 := (hasDerivAt_pow 2 θ).const_mul ((1 / 2 : ℝ) * p ^ 2)
    have h_pow : (2 : ℕ) - 1 = 1 := rfl
    rw [h_pow, pow_one] at h1
    push_cast at h1
    have h2 := (hasDerivAt_id θ).const_mul q
    have h_sub := h1.sub h2
    have h_eq : (1 / 2 : ℝ) * p ^ 2 * (2 * θ) - q * 1 = p ^ 2 * θ - q := by ring
    rw [h_eq] at h_sub
    exact h_sub
  refine ⟨hd, ?_, ?_⟩
  · intro θ
    rw [(hd θ).deriv]
    have hp2 : p ^ 2 ≠ 0 := pow_ne_zero 2 hp
    constructor
    · intro h0
      have h_mul : p ^ 2 * θ = q := sub_eq_zero.mp h0
      exact (eq_div_iff hp2).mpr (by linarith)
    · intro h_eq; rw [h_eq]; field_simp [hp2]; ring
  · intro θ hne
    have hp2_pos : 0 < p ^ 2 := sq_pos_of_ne_zero hp
    have hp2_ne : p ^ 2 ≠ 0 := ne_of_gt hp2_pos
    have h_diff_pos : 0 < (1 / 2 : ℝ) * p ^ 2 * (θ - q / p ^ 2) ^ 2 :=
      mul_pos (by linarith) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
    have h_id : torusPhaseTwistEnergy p q θ - torusPhaseTwistEnergy p q (q / p ^ 2) =
        (1 / 2 : ℝ) * p ^ 2 * (θ - q / p ^ 2) ^ 2 := by
      dsimp [torusPhaseTwistEnergy]
      field_simp [hp2_ne]
      ring
    linarith

/-- [КЛАСС III: условная квадратичная параметризация] Специализация предыдущего минимума
    при (p,q) = (3,2): число 2/9 не является доказанным лептонным углом (Уровень Б). -/
theorem trefoil_lode_angle_2_div_9_minimum :
    (∀ θ : ℝ, deriv (torusPhaseTwistEnergy 3 2) θ = 0 ↔ θ = 2 / 9) ∧
    (∀ θ : ℝ, θ ≠ 2 / 9 →
      torusPhaseTwistEnergy 3 2 (2 / 9) < torusPhaseTwistEnergy 3 2 θ) := by
  have h := torus_phase_twist_variational_minimum 3 2 (by norm_num)
  have h9 : (2 : ℝ) / (3 : ℝ) ^ 2 = 2 / 9 := by norm_num
  rw [h9] at h
  exact ⟨h.2.1, h.2.2⟩

/-- Вариационный функционал изгиба открытой 1D-нити нейтрино в противофазе (π - θ) -/
def filamentAntiphaseEnergy (p q θ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * p * (Real.pi - θ) ^ 2 - q * (Real.pi - θ)

/-- [КЛАСС I + КЛАСС II] Вариационный вывод нейтринного угла Лоде θ_ν^(0) = π - q/p (= π - 2/3):
    единственный глобальный минимум энергии изгиба открытой нити с жёсткостью p = 3. -/
theorem filament_antiphase_variational_minimum (p q : ℝ) (hp : 0 < p) :
    (∀ θ : ℝ, HasDerivAt (filamentAntiphaseEnergy p q) (- p * (Real.pi - θ) + q) θ) ∧
    (∀ θ : ℝ, deriv (filamentAntiphaseEnergy p q) θ = 0 ↔ θ = Real.pi - q / p) ∧
    (∀ θ : ℝ, θ ≠ Real.pi - q / p →
      filamentAntiphaseEnergy p q (Real.pi - q / p) < filamentAntiphaseEnergy p q θ) := by
  have hp_ne : p ≠ 0 := ne_of_gt hp
  have hd : ∀ θ : ℝ, HasDerivAt (filamentAntiphaseEnergy p q) (- p * (Real.pi - θ) + q) θ := by
    intro θ
    have h_arg : HasDerivAt (fun t : ℝ => Real.pi - t) (-1) θ := by
      have h := (hasDerivAt_const θ Real.pi).sub (hasDerivAt_id θ)
      have h_eq : (0 : ℝ) - 1 = -1 := by ring
      rw [h_eq] at h
      exact h
    have h1 := (h_arg.pow 2).const_mul ((1 / 2 : ℝ) * p)
    have h_pow : (2 : ℕ) - 1 = 1 := rfl
    rw [h_pow, pow_one] at h1
    push_cast at h1
    have h2 := h_arg.const_mul q
    have h_sub := h1.sub h2
    have h_eq : (1 / 2 : ℝ) * p * (2 * (Real.pi - θ) * (-1)) - q * (-1) =
        - p * (Real.pi - θ) + q := by ring
    rw [h_eq] at h_sub
    exact h_sub
  refine ⟨hd, ?_, ?_⟩
  · intro θ
    rw [(hd θ).deriv]
    constructor
    · intro h0
      have h_mul : p * (Real.pi - θ) = q := by linarith
      have h_pi : Real.pi - θ = q / p := (eq_div_iff hp_ne).mpr (by linarith)
      linarith
    · intro h_eq; rw [h_eq]; field_simp [hp_ne]; ring
  · intro θ hne
    have h_diff_pos : 0 < (1 / 2 : ℝ) * p * (θ - (Real.pi - q / p)) ^ 2 :=
      mul_pos (by linarith) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
    have h_id : filamentAntiphaseEnergy p q θ - filamentAntiphaseEnergy p q (Real.pi - q / p) =
        (1 / 2 : ℝ) * p * (θ - (Real.pi - q / p)) ^ 2 := by
      dsimp [filamentAntiphaseEnergy]
      field_simp [hp_ne]
      ring
    linarith

theorem neutrino_antiphase_angle_minimum :
    (∀ θ : ℝ, deriv (filamentAntiphaseEnergy 3 2) θ = 0 ↔ θ = Real.pi - 2 / 3) ∧
    (∀ θ : ℝ, θ ≠ Real.pi - 2 / 3 →
      filamentAntiphaseEnergy 3 2 (Real.pi - 2 / 3) < filamentAntiphaseEnergy 3 2 θ) :=
  ⟨(filament_antiphase_variational_minimum 3 2 (by norm_num)).2.1,
   (filament_antiphase_variational_minimum 3 2 (by norm_num)).2.2⟩

/-- Вариационный функционал наклона унитарного треугольника CKM на торе Клиффорда
    с радиусом R₀ = 1/√2 (тороидальная дуга L_tor = R₀ · q = q / √2) и полоидалью p -/
def cpTriangleSlopeEnergy (p q δ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * ((q / Real.sqrt 2) * Real.sin δ - p * Real.cos δ) ^ 2

/-- [КЛАСС I + КЛАСС II] Вариационный вывод фазы CP-нарушения матрицы CKM:
    минимум функционала баланса на торе Клиффорда (R₀ = 1/√2, p = 3, q = 2)
    фиксирует tan δ_CP = 3/√2 и tan² δ_CP = 9/2, а параметр Вольфенштейна
    определяется константой движения Коидэ A² = Q = 2/3. -/
theorem ckm_cp_phase_from_clifford_metric (δ : ℝ) (hcos : Real.cos δ ≠ 0) :
    (cpTriangleSlopeEnergy 3 2 δ = 0 ↔
      Real.tan δ = 3 / Real.sqrt 2 ∧ (Real.tan δ) ^ 2 = 9 / 2) ∧
    (∀ μ θ : ℝ, μ ≠ 0 → koideChargedRatio μ θ = 2 / 3) := by
  have hs2_ne : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  have h_arc : (2 : ℝ) / Real.sqrt 2 = Real.sqrt 2 := by
    rw [div_eq_iff hs2_ne, Real.mul_self_sqrt (by norm_num)]
  constructor
  · dsimp [cpTriangleSlopeEnergy]
    rw [mul_eq_zero, sq_eq_zero_iff, sub_eq_zero, or_iff_right (by norm_num), h_arc,
        Real.tan_eq_sin_div_cos]
    constructor
    · intro h_eq
      have h_tan : Real.sin δ / Real.cos δ = 3 / Real.sqrt 2 := by
        rw [div_eq_div_iff hcos hs2_ne]; linarith
      refine ⟨h_tan, ?_⟩
      rw [h_tan, div_pow, Real.sq_sqrt (by norm_num)]; norm_num
    · rintro ⟨h_tan, _⟩
      rw [div_eq_div_iff hcos hs2_ne] at h_tan
      linarith
  · intro μ θ hμ
    exact koide_charged_ratio_const μ θ hμ

end

-- ============================================================================
-- 7. Уровень Б: запрет изолированного сдвига и сохранение Q при повороте фазы
-- ============================================================================

/-- [КЛАСС I] Теорема Уровня Б (запрет изолированного сдвига электрона):
    если при фиксированных μ и τ добавить к безмассовому электрону изолированную
    амплитуду 0 < δ < 12μ, то инвариант Коидэ становится меньше 2/3 -/
theorem koide_isolated_electron_shift_breaks_Q (μ δ : ℝ)
    (hμ : 0 < μ) (hδ_pos : 0 < δ) (hδ_lt : δ < 12 * μ) :
    (6 * μ ^ 2 + δ ^ 2) / (3 * μ + δ) ^ 2 < 2 / 3 := by
  have h_num_neg : 3 * (6 * μ ^ 2 + δ ^ 2) - 2 * (3 * μ + δ) ^ 2 < 0 := by
    have h_id : 3 * (6 * μ ^ 2 + δ ^ 2) - 2 * (3 * μ + δ) ^ 2 = δ * (δ - 12 * μ) := by ring
    rw [h_id]
    exact mul_neg_of_pos_of_neg hδ_pos (sub_neg.mpr hδ_lt)
  rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
  linarith

/-- Сумма трёх фазовых амплитуд `= 3μ` (C₃). -/
private lemma amp_sum (μ θ : ℝ) :
    (∑ k : Fin 3, μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)))
      = 3 * μ := by
  have key : (∑ k : Fin 3, μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)))
      = μ * (∑ k : Fin 3, (1:ℝ))
        + μ * Real.sqrt 2 * (∑ k : Fin 3, Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [key, three_phase_cos_sum_universal]
  simp
  ring

/-- Сумма квадратов трёх фазовых амплитуд `= 6μ²` (C₃). -/
private lemma amp_sq_sum (μ θ : ℝ) :
    (∑ k : Fin 3, (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2)
      = 6 * μ ^ 2 := by
  have hcs := three_phase_cos_sum_universal θ
  have hcs2 := three_phase_cos_sq_sum_universal θ
  have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hexp : ∀ k : Fin 3,
      (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2
        = μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
          + 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by
    intro k
    have : (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2
        = 1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
          + 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by
      nlinarith [hsq2]
    calc (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2
        = μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by ring
      _ = μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
            + 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by rw [this]
      _ = μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
            + 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := rfl
  rw [Finset.sum_congr rfl (fun k _ => hexp k)]
  rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum, hcs, hcs2]
  simp only [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  ring

/-- [КЛАСС I] Поворот фазы θ сохраняет полную сумму масс 6μ² и инвариант Q = 2/3:
    возникновение m_e > 0 компенсируется перераспределением масс μ и τ (δm_e+δm_μ+δm_τ = 0) -/
theorem koide_phase_rotation_conserves_sum_and_Q (μ Δθ : ℝ) (hμ : μ ≠ 0) :
    let amp := fun φ (k : Fin 3) =>
      μ * (1 + Real.sqrt 2 * Real.cos (φ + 2 * Real.pi * (k : ℝ) / 3))
    let θ := Real.pi / 12 - Δθ
    (amp θ 0 ^ 2 + amp θ 1 ^ 2 + amp θ 2 ^ 2 = 6 * μ ^ 2) ∧
    (amp θ 0 ^ 2 + amp θ 1 ^ 2 + amp θ 2 ^ 2) /
      (amp θ 0 + amp θ 1 + amp θ 2) ^ 2 = 2 / 3 := by
  intro amp θ
  have h1 : amp θ 0 + amp θ 1 + amp θ 2 = 3 * μ :=
    (Fin.sum_univ_three (fun k => amp θ k)).symm.trans (amp_sum μ θ)
  have h2 : amp θ 0 ^ 2 + amp θ 1 ^ 2 + amp θ 2 ^ 2 = 6 * μ ^ 2 :=
    (Fin.sum_univ_three (fun k => amp θ k ^ 2)).symm.trans (amp_sq_sum μ θ)
  refine ⟨h2, ?_⟩
  rw [h2, h1]
  have hμ2 : μ ^ 2 ≠ 0 := pow_ne_zero 2 hμ
  field_simp
  norm_num

-- ============================================================================
-- 8. Уровень Б: общий эрмитов циркулянт R = a·I + h·C + h̄·C† (h = b + i c)
-- Собственные значения: r_k = a + 2·Re(h·ω^k) = a + 2b·cos(2πk/3) - 2c·sin(2πk/3).
-- ============================================================================

/-- Собственные значения эрмитова циркулянта `R = a·I + h·C + h̄·C†`, `h = b + i c`. -/
noncomputable def circulantAmp (a b c : ℝ) (k : Fin 3) : ℝ :=
  a + 2 * b * Real.cos (2 * Real.pi * (k : ℝ) / 3)
    - 2 * c * Real.sin (2 * Real.pi * (k : ℝ) / 3)

private lemma arg_one : (2:ℝ) * Real.pi * 1 / 3 = 2 * Real.pi / 3 := by ring
private lemma arg_two : (2:ℝ) * Real.pi * 2 / 3 = 4 * Real.pi / 3 := by ring

/-- [КЛАСС I] След циркулянта: `∑ r_k = 3a` для любых `b, c`. -/
theorem circulant_amp_sum (a b c : ℝ) :
    (∑ k : Fin 3, circulantAmp a b c k) = 3 * a := by
  simp only [circulantAmp, Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two,
    Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat, mul_zero, zero_div, Real.cos_zero, Real.sin_zero]
  rw [arg_one, arg_two, cos_two_pi_div_three, sin_two_pi_div_three,
    cos_four_pi_div_three, sin_four_pi_div_three]
  ring

/-- [КЛАСС I] Сумма квадратов: `∑ r_k² = 3a² + 6(b² + c²)` (вириальная C₃-структура). -/
theorem circulant_amp_sq_sum (a b c : ℝ) :
    (∑ k : Fin 3, circulantAmp a b c k ^ 2) = 3 * a ^ 2 + 6 * (b ^ 2 + c ^ 2) := by
  have hs : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  simp only [circulantAmp, Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two,
    Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat, mul_zero, zero_div, Real.cos_zero, Real.sin_zero]
  rw [arg_one, arg_two, cos_two_pi_div_three, sin_two_pi_div_three,
    cos_four_pi_div_three, sin_four_pi_div_three]
  nlinarith [hs]

/-- [КЛАСС I] Инвариант Коидэ циркулянта: `Q = 1/3 + (2/3)·|h|²/a²`. -/
theorem circulant_koide_ratio (a b c : ℝ) (ha : a ≠ 0) :
    (∑ k : Fin 3, circulantAmp a b c k ^ 2) /
      (∑ k : Fin 3, circulantAmp a b c k) ^ 2
      = 1 / 3 + (2 / 3) * (b ^ 2 + c ^ 2) / a ^ 2 := by
  have ha2 : a ^ 2 ≠ 0 := pow_ne_zero 2 ha
  rw [circulant_amp_sum, circulant_amp_sq_sum]
  field_simp [ha2]
  ring

/-- [КЛАСС I] Условие Коидэ `Q = 2/3` равносильно фиксации модуля перескока `|h| = a/√2`. -/
theorem circulant_koide_two_thirds_iff (a b c : ℝ) (ha : a ≠ 0) :
    (∑ k : Fin 3, circulantAmp a b c k ^ 2) /
      (∑ k : Fin 3, circulantAmp a b c k) ^ 2 = 2 / 3
      ↔ b ^ 2 + c ^ 2 = a ^ 2 / 2 := by
  rw [circulant_koide_ratio a b c ha]
  have ha2 : a ^ 2 ≠ 0 := pow_ne_zero 2 ha
  constructor
  · intro h
    field_simp [ha2] at h
    nlinarith
  · intro h
    rw [h]
    field_simp [ha2]
    ring

/-- [КЛАСС I] Единственное направление, сохраняющее `Q` в первом порядке при фиксированном
    масштабе `a`, --- поворот фазы `h ↦ h·e^{iφ}`, то есть `(δb, δc) ∥ (−c, b)`. -/
theorem circulant_Q_preserving_direction (b c δb δc : ℝ) (hbc : b ^ 2 + c ^ 2 ≠ 0) :
    b * δb + c * δc = 0 ↔ ∃ φ : ℝ, δb = -c * φ ∧ δc = b * φ := by
  constructor
  · intro h
    refine ⟨(b * δc - c * δb) / (b ^ 2 + c ^ 2), ?_, ?_⟩
    · field_simp [hbc]
      linear_combination b * h
    · field_simp [hbc]
      linear_combination c * h
  · rintro ⟨φ, rfl, rfl⟩
    ring

/-- [КЛАСС III / УРОВЕНЬ Б] Критическая точка безмассового электрона `θ_crit = π/12`:
    `1 + √2·cos(π/12 + 2π/3) = 0` и производная амплитуды в этой точке равна `-1`
    (что и даёт множитель `2R_0 = √2` при `R_0 = 1/√2`). -/
theorem koide_critical_zero_electron_pi_div_12 :
    (1 + Real.sqrt 2 * Real.cos (Real.pi / 12 + 2 * Real.pi / 3) = 0) ∧
    HasDerivAt (fun θ : ℝ => 1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3))
      (-1) (Real.pi / 12) := by
  have h_ang : Real.pi / 12 + 2 * Real.pi / 3 = Real.pi - Real.pi / 4 := by ring
  have h_cos34 : Real.cos (Real.pi / 12 + 2 * Real.pi / 3) = - (Real.sqrt 2 / 2) := by
    rw [h_ang, Real.cos_pi_sub, Real.cos_pi_div_four]
  have h_sin34 : Real.sin (Real.pi / 12 + 2 * Real.pi / 3) = Real.sqrt 2 / 2 := by
    rw [h_ang, Real.sin_pi_sub, Real.sin_pi_div_four]
  have h_sq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  constructor
  · rw [h_cos34]
    calc 1 + Real.sqrt 2 * -(Real.sqrt 2 / 2)
        = 1 - (Real.sqrt 2) ^ 2 / 2 := by ring
      _ = 1 - 2 / 2 := by rw [h_sq2]
      _ = 0 := by norm_num
  · have h_arg : HasDerivAt (fun θ : ℝ => θ + 2 * Real.pi / 3) 1 (Real.pi / 12) :=
      (hasDerivAt_id (Real.pi / 12)).add_const (2 * Real.pi / 3)
    have h_mul := ((h_arg.cos).const_mul (Real.sqrt 2)).const_add 1
    have h_val : Real.sqrt 2 * (-Real.sin (Real.pi / 12 + 2 * Real.pi / 3) * 1) = -1 := by
      rw [h_sin34]
      calc Real.sqrt 2 * (-(Real.sqrt 2 / 2) * 1)
          = - ((Real.sqrt 2) ^ 2 / 2) := by ring
        _ = - (2 / 2) := by rw [h_sq2]
        _ = -1 := by norm_num
    rw [h_val] at h_mul
    exact h_mul

-- ============================================================================
-- 9. Происхождение θ₀ = 2/9: свобода фазы в C₃-циркулянте и критичность J₃
-- ============================================================================

/-- Свобода фазы в C₃-циркулянте: для любого θ перескок
    `h = (a/√2)·(cos θ + i·sin θ)` сохраняет условие Коидэ `Q = 2/3`.
    Значит C₃-симметрия фиксирует МОДУЛЬ перескока `|h| = a/√2`, но НЕ фазу
    (согласовано с `circulant_Q_preserving_direction`: поворот фазы --- плоское
    направление `Q`). Поэтому `2/9` не выводится из одной C₃-симметрии. -/
theorem koide_phase_free (a θ : ℝ) (ha : a ≠ 0) :
    (∑ k : Fin 3,
        circulantAmp a (a / Real.sqrt 2 * Real.cos θ) (a / Real.sqrt 2 * Real.sin θ) k ^ 2) /
      (∑ k : Fin 3,
        circulantAmp a (a / Real.sqrt 2 * Real.cos θ) (a / Real.sqrt 2 * Real.sin θ) k) ^ 2
      = 2 / 3 := by
  rw [circulant_koide_two_thirds_iff a _ _ ha]
  have hsq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  calc (a / Real.sqrt 2 * Real.cos θ) ^ 2 + (a / Real.sqrt 2 * Real.sin θ) ^ 2
      = (a / Real.sqrt 2) ^ 2 * (Real.cos θ ^ 2 + Real.sin θ ^ 2) := by ring
    _ = (a / Real.sqrt 2) ^ 2 * 1 := by rw [Real.cos_sq_add_sin_sq]
    _ = a ^ 2 / 2 := by rw [div_pow, hsq]; ring

/-- Арифметическое разложение `2/9 = (2/3)·(1/3)`: множитель `2/3` --- инвариант
    Коидэ (раздел 8 при `|h|² = a²/2`), множитель `1/3` --- обратный ранг трёхфазного
    анзаца. Разложение верно, но не выводит выбор `p = 3` из спектра тора. -/
theorem lode_angle_eq_koide_mul_inv_three :
    (2 : ℝ) / 9 = (2 / 3) * (1 / 3) := by norm_num

/-- Производная третьего инварианта `J₃ ∝ cos(3θ)` в точке `θ = 2/9` равна
    `−3·sin(2/3)` (ср. `haigh_westergaard_J3_exact`). -/
theorem J3_hasDerivAt_lode :
    HasDerivAt (fun θ : ℝ => Real.cos (3 * θ)) (-3 * Real.sin (2 / 3)) (2 / 9) := by
  have hlin : HasDerivAt (fun θ : ℝ => 3 * θ) 3 (2 / 9) := by
    simpa using (hasDerivAt_id (2 / 9 : ℝ)).const_mul 3
  have h := hlin.cos
  have hval : 3 * (2 / 9 : ℝ) = 2 / 3 := by norm_num
  convert h using 1
  rw [hval]
  ring

/-- `sin(2/3) ≠ 0`, так как `0 < 2/3 < π`. -/
theorem sin_two_thirds_ne_zero : Real.sin (2 / 3) ≠ 0 := by
  apply ne_of_gt
  exact Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three])

/-- `θ = 2/9` не является критической точкой третьего инварианта `J₃ ∝ cos(3θ)`:
    производная там равна `−3·sin(2/3) ≠ 0`. Значит C₃-симметричная энергия
    девиатора Мизеса сама по себе не может зафиксировать `2/9`. -/
theorem lode_angle_not_critical_J3 :
    ¬ HasDerivAt (fun θ : ℝ => Real.cos (3 * θ)) 0 (2 / 9) := by
  intro h
  have hcontra : -3 * Real.sin (2 / 3) = 0 := J3_hasDerivAt_lode.unique h
  exact sin_two_thirds_ne_zero (by linarith)

/-- Утроенная фаза Лоде равна инварианту Коидэ: `3·(2/9) = 2/3 = Q`.
    Это тождество ВЫБОРА `θ₀ = 2/9`, а не вывод: `Q = 2/3` доказан для любого θ
    (`koide_charged_ratio_const`), поэтому равенство `3θ₀ = Q` характеризует именно θ₀. -/
theorem three_lode_eq_koide : 3 * (2 / 9) = 2 / 3 := by norm_num

/-- `cos(2/3) > 1/2`: точка `3θ₀ = 2/3` лежит в `[0, π/3)`. Следствие: `cos(3θ₀)`
    не равно `1/2`, то есть `J₃ ∝ cos(3θ)` не имеет в `θ₀` корня `3θ = π/3`. -/
theorem cos_two_thirds_gt_half : 1 / 2 < Real.cos (2 / 3) := by
  have h1 : 2 / 3 < Real.pi / 3 := by linarith [Real.pi_gt_three]
  have h2 : Real.cos (Real.pi / 3) < Real.cos (2 / 3) :=
    Real.cos_lt_cos_of_nonneg_of_le_pi (by norm_num) (by linarith [Real.pi_gt_three]) h1
  rwa [Real.cos_pi_div_three] at h2

/-- `3θ₀ = 2/3` не совпадает с точкой Уилмора `3θ_crit = π/4`. -/
theorem three_lode_ne_pi_div_four : 3 * (2 / 9) ≠ Real.pi / 4 := by
  intro h
  have hpi : Real.pi = 8 / 3 := by linarith
  linarith [Real.pi_gt_three]

/-- Редукция обструкции для C₃-потенциалов: если `P(cos 3θ)` критичен в `θ = 2/9`,
    то `P'(cos(2/3)) = 0` (цепное правило и `sin(2/3) ≠ 0`). Для многочлена с
    рациональными коэффициентами это означало бы алгебраичность `cos(2/3)`;
    по Линдеману--Вейерштрассу `cos(2/3)` трансцендентен, значит нетривиальный
    рациональный `P'` так не зануляется. Трансцендентность в Mathlib не
    формализована --- это явная граница ядра. -/
theorem c3_potential_critical_reduces (P : ℝ → ℝ) (P' : ℝ)
    (hP : HasDerivAt P P' (Real.cos (2 / 3)))
    (hcrit : HasDerivAt (fun θ : ℝ => P (Real.cos (3 * θ))) 0 (2 / 9)) :
    P' = 0 := by
  have hθ : (3:ℝ) * (2 / 9) = 2 / 3 := by norm_num
  have hcomp' : HasDerivAt (P ∘ fun θ : ℝ => Real.cos (3 * θ))
      (P' * (-3 * Real.sin (2 / 3))) (2 / 9) :=
    hP.comp_of_eq (2 / 9) J3_hasDerivAt_lode (by rw [hθ])
  have hcomp : HasDerivAt (fun θ : ℝ => P (Real.cos (3 * θ)))
      (P' * (-3 * Real.sin (2 / 3))) (2 / 9) := by
    simpa only [Function.comp_def] using hcomp'
  have hzero : P' * (-3 * Real.sin (2 / 3)) = 0 := (hcrit.unique hcomp).symm
  have h3 : (-3 : ℝ) * Real.sin (2 / 3) ≠ 0 :=
    mul_ne_zero (by norm_num) sin_two_thirds_ne_zero
  exact (mul_eq_zero.mp hzero).resolve_right h3

/-! ## Амплитуда электрона вблизи `θ_crit = π/12`: точное тождество и оценки -/

/-- Амплитуда легчайшего лептона на окружности Лоде. Это та же функция, что
    `Koide.koideElectronAmplitude` в `ChargedLeptons.lean` (он импортирует этот файл),
    продублированная здесь, чтобы не разрывать порядок импортов. -/
noncomputable def lodeElectronAmplitude (θ : ℝ) : ℝ :=
  1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)

/-- Точное тождество вблизи `θ_crit = π/12`: `r₁(π/12 − Δθ) = 1 − cos Δθ + sin Δθ`. -/
theorem lodeElectronAmplitude_pi_div_twelve_sub (Δθ : ℝ) :
    lodeElectronAmplitude (Real.pi / 12 - Δθ) = 1 - Real.cos Δθ + Real.sin Δθ := by
  dsimp [lodeElectronAmplitude]
  have h : Real.pi / 12 - Δθ + 2 * Real.pi / 3 = 3 * Real.pi / 4 - Δθ := by ring
  rw [h, Real.cos_sub]
  have hc : Real.cos (3 * Real.pi / 4) = - (Real.sqrt 2 / 2) := by
    have h2 : 3 * Real.pi / 4 = Real.pi - Real.pi / 4 := by ring
    rw [h2, Real.cos_pi_sub, Real.cos_pi_div_four]
  have hs : Real.sin (3 * Real.pi / 4) = Real.sqrt 2 / 2 := by
    have h2 : 3 * Real.pi / 4 = Real.pi - Real.pi / 4 := by ring
    rw [h2, Real.sin_pi_sub, Real.sin_pi_div_four]
  rw [hc, hs]
  have hsq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have h1 : Real.sqrt 2 * (Real.sqrt 2 / 2) = 1 := by nlinarith [hsq]
  linear_combination (-Real.cos Δθ + Real.sin Δθ) * h1

/-- Верхняя оценка (доказана): `r₁(π/12 − Δθ) ≤ Δθ + Δθ²/2` при `Δθ ≥ 0`. -/
theorem lode_amplitude_upper_bound (Δθ : ℝ) (h0 : 0 ≤ Δθ) :
    lodeElectronAmplitude (Real.pi / 12 - Δθ) ≤ Δθ + Δθ ^ 2 / 2 := by
  rw [lodeElectronAmplitude_pi_div_twelve_sub]
  have hsin : Real.sin Δθ ≤ Δθ := Real.sin_le h0
  have hcos : 1 - Real.cos Δθ ≤ Δθ ^ 2 / 2 := by
    have h := Real.sin_sq_le_sq (x := Δθ / 2)
    have h2 : Real.sin (Δθ / 2) ^ 2 = (1 - Real.cos Δθ) / 2 := by
      have h3 := Real.sin_sq_eq_half_sub (x := Δθ / 2)
      have h4 : 2 * (Δθ / 2) = Δθ := by ring
      rw [h4] at h3
      linarith
    nlinarith
  linarith

/-- Вспомогательная функция для оценок амплитуды: разность кубической тейлоровской
    границы и амплитуды. -/
noncomputable def lodeTailGap (x : ℝ) : ℝ :=
  x + x ^ 2 / 2 - x ^ 3 / 6 - (1 - Real.cos x + Real.sin x)

theorem lodeTailGap_deriv (t : ℝ) :
    deriv lodeTailGap t = 1 + t - t ^ 2 / 2 - Real.sin t - Real.cos t := by
  change deriv (fun x : ℝ => x + x ^ 2 / 2 - x ^ 3 / 6 - (1 - Real.cos x + Real.sin x)) t = _
  simp (disch := fun_prop)
  ring

theorem lodeTailGap_deriv_pos {x : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1) :
    0 < 1 + x - x ^ 2 / 2 - Real.sin x - Real.cos x := by
  have hxabs : |x| ≤ 1 := by rw [abs_of_pos hx0]; exact hx1
  have hcos := Real.cos_bound hxabs
  have hsin := Real.sin_bound hxabs
  have hcos' : x ^ 2 / 2 - 5 * x ^ 4 / 96 ≤ 1 - Real.cos x := by
    have h := (abs_sub_le_iff.mp hcos).1
    have hx4 : |x| ^ 4 = x ^ 4 := by rw [abs_of_pos hx0]
    rw [hx4] at h
    linarith
  have hsin' : x ^ 3 / 6 - x ^ 5 / 100 ≤ x - Real.sin x := by
    have h := (abs_sub_le_iff.mp hsin).1
    have hx5 : |x| ^ 5 = x ^ 5 := by rw [abs_of_pos hx0]
    rw [hx5] at h
    linarith
  have hcoef : 0 < 1 / 6 - x ^ 2 / 100 - 5 * x / 96 := by nlinarith
  have hx3 : 0 < x ^ 3 := by positivity
  nlinarith [mul_pos hx3 hcoef]

theorem lodeTailGap_mono : StrictMonoOn lodeTailGap (Set.Icc 0 1) := by
  apply strictMonoOn_of_deriv_pos (convex_Icc 0 1)
  · unfold lodeTailGap
    fun_prop
  · intro x hx
    rw [interior_Icc] at hx
    rw [lodeTailGap_deriv x]
    exact lodeTailGap_deriv_pos hx.1 (le_of_lt hx.2)

/-- Обратная кубическая оценка (доказана): при `0 < Δθ ≤ 1`
    `r₁(π/12 − Δθ) < Δθ + Δθ²/2 − Δθ³/6`. Это ОПРОВЕРГАЕТ запрошенную нижнюю
    оценку `Δθ + Δθ²/2 − Δθ³/6 ≤ r₁`: знак в действительности противоположен. -/
theorem lode_amplitude_lt_cubic (Δθ : ℝ) (h0 : 0 < Δθ) (h1 : Δθ ≤ 1) :
    lodeElectronAmplitude (Real.pi / 12 - Δθ) < Δθ + Δθ ^ 2 / 2 - Δθ ^ 3 / 6 := by
  rw [lodeElectronAmplitude_pi_div_twelve_sub]
  have hmem : Δθ ∈ Set.Icc (0 : ℝ) 1 := ⟨le_of_lt h0, h1⟩
  have h0mem : (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by norm_num
  have hgt : lodeTailGap 0 < lodeTailGap Δθ := lodeTailGap_mono h0mem hmem h0
  dsimp [lodeTailGap] at hgt
  simp at hgt
  linarith

/-- Исправленная нижняя оценка (доказана): `Δθ + Δθ²/2 − Δθ³/6 − Δθ⁴/24 ≤ r₁`
    при `0 ≤ Δθ ≤ 1`. Член `−Δθ⁴/24` обязателен: без него оценка ложна
    (`lode_amplitude_lt_cubic`). -/
theorem lode_amplitude_lower_bound_corrected (Δθ : ℝ) (h0 : 0 ≤ Δθ) (h1 : Δθ ≤ 1) :
    Δθ + Δθ ^ 2 / 2 - Δθ ^ 3 / 6 - Δθ ^ 4 / 24 ≤
      lodeElectronAmplitude (Real.pi / 12 - Δθ) := by
  rw [lodeElectronAmplitude_pi_div_twelve_sub]
  have hsin : Δθ - Δθ ^ 3 / 6 ≤ Real.sin Δθ := Real.sin_ge_sub_cube h0
  have ht0 : 0 ≤ Δθ / 2 - (Δθ / 2) ^ 3 / 6 := by
    have hfac : (0:ℝ) ≤ Δθ * (1 / 2 - Δθ ^ 2 / 48) := by
      apply mul_nonneg h0
      nlinarith
    have heq : Δθ / 2 - (Δθ / 2) ^ 3 / 6 = Δθ * (1 / 2 - Δθ ^ 2 / 48) := by ring
    rw [heq]
    exact hfac
  have ht := Real.sin_ge_sub_cube (div_nonneg h0 (by norm_num : (0:ℝ) ≤ 2))
  have hsq : (Δθ / 2 - (Δθ / 2) ^ 3 / 6) ^ 2 ≤ Real.sin (Δθ / 2) ^ 2 :=
    pow_le_pow_left₀ ht0 ht 2
  have h2 : Real.sin (Δθ / 2) ^ 2 = (1 - Real.cos Δθ) / 2 := by
    have h3 := Real.sin_sq_eq_half_sub (x := Δθ / 2)
    have h4 : 2 * (Δθ / 2) = Δθ := by ring
    rw [h4] at h3
    linarith
  nlinarith [hsq, sq_nonneg (Δθ ^ 3)]

end Tev.L03.KoideUniversal

