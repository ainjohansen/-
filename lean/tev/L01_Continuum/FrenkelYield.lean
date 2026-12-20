import Mathlib
import tev.L00_Basis.DeviatorAlgebra
import tev.L00_Basis.TrefoilVariational
import tev.L01_Continuum.VariationalPlasticity

/-!
# СЛОЙ L01: ПРЕДЕЛ ФРЕНКЕЛЯ СРЕДЫ → КОНУС МИЗЕСА α·G₀
Корень конститутивных соотношений среды и контурный баланс тороидального керна.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L01.FrenkelYield

noncomputable section

open Tev.L00 DeviatorAlgebra
open Tev.L01 VariationalPlasticity

def frenkelPotentialStress (τ_c γ : ℝ) : ℝ :=
  τ_c * Real.sin (2 * Real.pi * γ)

def frenkelLimit (G₀ : ℝ) : ℝ :=
  G₀ / (2 * Real.pi)

def macroYieldStress (α G₀ : ℝ) : ℝ :=
  α * G₀

theorem frenkel_hasDerivAt_zero (τ_c : ℝ) :
    HasDerivAt (frenkelPotentialStress τ_c) (2 * Real.pi * τ_c) 0 := by
  have h_arg : HasDerivAt (fun γ : ℝ => 2 * Real.pi * γ) (2 * Real.pi) 0 := by
    have h := (hasDerivAt_id (0 : ℝ)).const_mul (2 * Real.pi)
    rw [mul_one] at h
    exact h
  have h_sin : HasDerivAt (fun γ : ℝ => Real.sin (2 * Real.pi * γ))
      (Real.cos (2 * Real.pi * 0) * (2 * Real.pi)) 0 :=
    (Real.hasDerivAt_sin (2 * Real.pi * 0)).comp 0 h_arg
  have h_mul := h_sin.const_mul τ_c
  have h_eq : τ_c * (Real.cos (2 * Real.pi * 0) * (2 * Real.pi)) = 2 * Real.pi * τ_c := by
    rw [mul_zero, Real.cos_zero]
    ring
  rw [h_eq] at h_mul
  exact h_mul

theorem frenkel_hooke_matching (τ_c G₀ : ℝ)
    (h_hooke : deriv (frenkelPotentialStress τ_c) 0 = G₀) :
    τ_c = frenkelLimit G₀ := by
  rw [(frenkel_hasDerivAt_zero τ_c).deriv] at h_hooke
  dsimp [frenkelLimit]
  have hpi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero (by norm_num) (ne_of_gt Real.pi_pos)
  rw [eq_div_iff hpi]
  linarith

theorem frenkel_global_shear_bound (G₀ γ : ℝ) (hG : 0 ≤ G₀) :
    |frenkelPotentialStress (frenkelLimit G₀) γ| ≤ frenkelLimit G₀ := by
  dsimp [frenkelPotentialStress, frenkelLimit]
  have h_lim_nonneg : 0 ≤ G₀ / (2 * Real.pi) :=
    div_nonneg hG (mul_nonneg (by norm_num) (le_of_lt Real.pi_pos))
  rw [abs_mul, abs_of_nonneg h_lim_nonneg]
  have h_sin : |Real.sin (2 * Real.pi * γ)| ≤ 1 :=
    abs_le.mpr ⟨Real.neg_one_le_sin _, Real.sin_le_one _⟩
  calc
    (G₀ / (2 * Real.pi)) * |Real.sin (2 * Real.pi * γ)|
      ≤ (G₀ / (2 * Real.pi)) * 1 := mul_le_mul_of_nonneg_left h_sin h_lim_nonneg
    _ = G₀ / (2 * Real.pi) := mul_one _

theorem frenkel_peak_attained (G₀ : ℝ) :
    frenkelPotentialStress (frenkelLimit G₀) (1 / 4 : ℝ) = frenkelLimit G₀ := by
  dsimp [frenkelPotentialStress, frenkelLimit]
  have h_ang : 2 * Real.pi * (1 / 4 : ℝ) = Real.pi / 2 := by ring
  rw [h_ang, Real.sin_pi_div_two, mul_one]

theorem yield_to_frenkel_ratio (α G₀ : ℝ) (hG : G₀ ≠ 0) :
    macroYieldStress α G₀ / frenkelLimit G₀ = 2 * Real.pi * α := by
  dsimp [macroYieldStress, frenkelLimit]
  have hpi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero (by norm_num) (ne_of_gt Real.pi_pos)
  have h_den : G₀ / (2 * Real.pi) ≠ 0 := div_ne_zero hG hpi
  rw [div_eq_iff h_den]
  calc
    α * G₀ = α * G₀ * ((2 * Real.pi) / (2 * Real.pi)) := by rw [div_self hpi, mul_one]
    _ = 2 * Real.pi * α * (G₀ / (2 * Real.pi)) := by ring

theorem frenkel_root_fixes_mises_cone (α G₀ : ℝ)
    (hα : 0 < α) (hG : 0 < G₀)
    (s : SymmetricStressTensor)
    (s_trial : DeviatorSpace) :
    let σ_y := macroYieldStress α G₀
    0 < frenkelLimit G₀ ∧
    σ_y / frenkelLimit G₀ = 2 * Real.pi * α ∧
    (invariant_J2 s ≤ (1 / 3 : ℝ) * σ_y ^ 2 ↔
      frobenius_norm_sq s ≤ (2 / 3 : ℝ) * (α * G₀) ^ 2) ∧
    (∃! s_star, VariationalInequality (MisesAdmissibleCone α G₀) s_trial s_star) := by
  intro σ_y
  have h_frenkel_pos : 0 < frenkelLimit G₀ := by
    dsimp [frenkelLimit]
    exact div_pos hG (mul_pos (by norm_num) Real.pi_pos)
  have h_ratio : σ_y / frenkelLimit G₀ = 2 * Real.pi * α :=
    yield_to_frenkel_ratio α G₀ (ne_of_gt hG)
  have h_mises : invariant_J2 s ≤ (1 / 3 : ℝ) * σ_y ^ 2 ↔
      frobenius_norm_sq s ≤ (2 / 3 : ℝ) * (α * G₀) ^ 2 := by
    dsimp [σ_y, macroYieldStress]
    exact mises_yield_criterion_frob_equiv s α G₀
  have h_vi := tev_mises_plastic_relaxation_exists_unique
    α G₀ (le_of_lt hα) (le_of_lt hG) s_trial
  exact ⟨h_frenkel_pos, h_ratio, h_mises, h_vi⟩

def toroidalContourYieldStress (G₀ r₀ R_e : ℝ) : ℝ :=
  (1 / R_e) * ∫ _θ in (0 : ℝ)..(2 * Real.pi), frenkelLimit G₀ * r₀

theorem toroidal_core_contour_integral (G₀ r₀ R_e : ℝ) :
    toroidalContourYieldStress G₀ r₀ R_e = (r₀ / R_e) * G₀ := by
  dsimp [toroidalContourYieldStress, frenkelLimit]
  rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
  have hpi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero (by norm_num) (ne_of_gt Real.pi_pos)
  calc
    1 / R_e * (2 * Real.pi * (G₀ / (2 * Real.pi) * r₀))
      = (2 * Real.pi / (2 * Real.pi)) * ((r₀ / R_e) * G₀) := by ring
    _ = 1 * ((r₀ / R_e) * G₀) := by rw [div_self hpi]
    _ = (r₀ / R_e) * G₀ := by ring

theorem toroidal_aspect_ratio_from_frenkel_yield (G₀ r₀ R_e α : ℝ) (hG : G₀ ≠ 0)
    (h_balance : toroidalContourYieldStress G₀ r₀ R_e = macroYieldStress α G₀) :
    r₀ / R_e = α := by
  rw [toroidal_core_contour_integral] at h_balance
  dsimp [macroYieldStress] at h_balance
  exact mul_right_cancel₀ hG h_balance

-- ============================================================================
-- Связь спектра узла (L00), предела Френкеля и масштаба E₀ (закрытие Пункта 5)
-- ============================================================================

/-- Континуальный квант энергии E₀ через предел Френкеля τ_F = G_eff / (2π) и объём моды V₀:
    E₀ = 2π · τ_F(G_eff) · V₀ = G_eff · V₀ -/
noncomputable def continuumUnitEnergyFromFrenkel (G_eff V₀ : ℝ) : ℝ :=
  2 * Real.pi * frenkelLimit G_eff * V₀

theorem continuum_unit_energy_eq_shear_times_vol (G_eff V₀ : ℝ) :
    continuumUnitEnergyFromFrenkel G_eff V₀ = G_eff * V₀ := by
  dsimp [continuumUnitEnergyFromFrenkel, frenkelLimit]
  field_simp [Real.pi_ne_zero]

/-- Полная континуальная энергия допустимого узла T(p, q):
    произведение спектрального инварианта L00 на континуальный квант от предела Френкеля -/
noncomputable def knotContinuumEnergy (G_eff V₀ : ℝ) (p q : ℕ) : ℝ :=
  Tev.L00.TrefoilVariational.knotEnergy p q * continuumUnitEnergyFromFrenkel G_eff V₀

/-- [КЛАСС I] Континуальный минимум на трилистнике (3,2) наследуется из L00 при G_eff, V₀ > 0 -/
theorem trefoil_continuum_energy_minimum (G_eff V₀ : ℝ) (hG : 0 < G_eff) (hV : 0 < V₀)
    (p q : ℕ) (h_spec : Tev.L00.TrefoilVariational.knotEnergy 3 2 <
      Tev.L00.TrefoilVariational.knotEnergy p q) :
    knotContinuumEnergy G_eff V₀ 3 2 < knotContinuumEnergy G_eff V₀ p q := by
  dsimp [knotContinuumEnergy]
  rw [continuum_unit_energy_eq_shear_times_vol]
  exact mul_lt_mul_of_pos_right (Rat.cast_lt.mpr h_spec) (mul_pos hG hV)

/-- [КЛАСС I + КЛАСС II] Единая цепочка «спектр T(3,2) → предел Френкеля → порог Мизеса → E₀»:
    1) голая энергия трилистника M_p^bare = (67/5) · E₀;
    2) квант Намбу E₀ = (5/67) · M_p^bare;
    3) отношение энергии насыщения Мизеса (1/2) α² G_eff V₀ к кванту E₀ равно (1/2) α². -/
theorem spectrum_frenkel_mises_chain (G_eff V₀ α : ℝ) (hG : G_eff ≠ 0) (hV : V₀ ≠ 0) :
    let E₀ := continuumUnitEnergyFromFrenkel G_eff V₀
    let Mp_bare := knotContinuumEnergy G_eff V₀ 3 2
    let E_mises := (1 / 2 : ℝ) * α ^ 2 * G_eff * V₀
    Mp_bare = (67 / 5 : ℝ) * E₀ ∧
    (5 / 67 : ℝ) * Mp_bare = E₀ ∧
    E_mises / E₀ = (1 / 2 : ℝ) * α ^ 2 := by
  intro E₀ Mp_bare E_mises
  have hE₀ : E₀ = G_eff * V₀ := continuum_unit_energy_eq_shear_times_vol G_eff V₀
  have hI : ((Tev.L00.TrefoilVariational.knotEnergy 3 2 : ℚ) : ℝ) = (67 / 5 : ℝ) := by
    rw [Tev.L00.TrefoilVariational.trefoil_energy]
    norm_num
  have hMp : Mp_bare = (67 / 5 : ℝ) * E₀ := by
    dsimp [Mp_bare, knotContinuumEnergy]
    rw [hI]
  refine ⟨hMp, ?_, ?_⟩
  · rw [hMp]; ring
  · dsimp [E_mises]
    rw [hE₀]
    field_simp [hG, hV]

end

end Tev.L01.FrenkelYield
