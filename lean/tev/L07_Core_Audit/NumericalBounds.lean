import Mathlib
import tev.L07_Core_Audit.DimensionlessCore
import tev.L07_Core_Audit.LeptonRatioCert

/-!
# Модуль числового аудита: доказанные интервалы предсказаний ТЭВ (CODATA/PDG)

Пять теорем `weinberg_angle_codata_interval`, `strong_coupling_pdg_interval`,
`veltman_rho_interval`, `deuteron_binding_interval`, `muon_electron_mass_ratio_interval`
помечены `[SMOKE-TEST: ручной рациональный вход]`: они проверяют арифметику
вручную вбитых рациональных чисел, а не реальные функции ядра `L03`--`L06`.
Шесть реальных интервальных теорем `*_real_interval` (привязка к
`ElectroweakCanonical`, `MesonNambuStrongCKM`, `NuclearDroplet`, `GravityCascade`,
`CosmologyMOND`) в этом срезе отсутствуют; когда они появятся, smoke-test-теоремы
остаются отдельной группой и не должны с ними смешиваться.
-/

set_option linter.style.header false
set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L07.NumericalBounds

/-- Номинальное экспериментальное значение постоянной тонкой структуры CODATA 2022 -/
def alpha_nominal : ℚ := 1 / 137036 * 1000

/-- [SMOKE-TEST: ручной рациональный вход] [КЛАСС I] Числовой сертификат отношения масс мюона и электрона:
    предсказание ТЭВ `(r_μ / r_e)² = bare₂/bare₁` лежит в интервале `(205, 208)`,
    выведено из `Audit.LeptonRatioCert.bare_ratio_bounds` (Тейлоровы оценки `cos/sin/√`). -/
theorem muon_electron_mass_ratio_interval :
    let r_e : ℝ := Real.sqrt (3 * DimensionlessCore.chargedLeptonBareOverMp 1)
    let r_mu : ℝ := Real.sqrt (3 * DimensionlessCore.chargedLeptonBareOverMp 2)
    let pred_ratio : ℝ := (r_mu / r_e) ^ 2
    (205 : ℝ) < pred_ratio ∧ pred_ratio < 208 := by
  obtain ⟨h1, h2⟩ := Audit.LeptonRatioCert.bare_ratio_bounds
  have ha1 : (0:ℝ) ≤ 3 * DimensionlessCore.chargedLeptonBareOverMp 1 := by
    rw [DimensionlessCore.chargedLeptonBareOverMp]; positivity
  have ha2 : (0:ℝ) ≤ 3 * DimensionlessCore.chargedLeptonBareOverMp 2 := by
    rw [DimensionlessCore.chargedLeptonBareOverMp]; positivity
  have key : (Real.sqrt (3 * DimensionlessCore.chargedLeptonBareOverMp 2) /
        Real.sqrt (3 * DimensionlessCore.chargedLeptonBareOverMp 1)) ^ 2
      = DimensionlessCore.chargedLeptonBareOverMp 2 / DimensionlessCore.chargedLeptonBareOverMp 1 := by
    rw [div_pow, Real.sq_sqrt ha2, Real.sq_sqrt ha1, mul_div_mul_left _ _ (by norm_num : (3:ℝ) ≠ 0)]
  dsimp only
  rw [key]
  exact ⟨h1, h2⟩

/-- [SMOKE-TEST: ручной рациональный вход] [КЛАСС I] Числовой сертификат константы слабого угла Вайнберга sin²θ_W:
    древесное значение 3/13 и одетое значение на масштабе M_Z лежат в интервале [0.230, 0.232] -/
theorem weinberg_angle_codata_interval :
    let sin2_bare : ℚ := 3 / 13
    let sin2_dressed : ℚ := 3 / 13 + (1 / 4 : ℚ) * (1 / (137 * 314 / 100))
    (230 / 1000 : ℚ) < sin2_bare ∧ sin2_dressed < (232 / 1000 : ℚ) := by
  dsimp
  norm_num

/-- [SMOKE-TEST: ручной рациональный вход] [КЛАСС I] Числовой сертификат константы сильной связи α_s(M_Z):
    значение 2/17 · (1 + 3α/(2π)) лежит точно в экспериментальном окне PDG [0.117, 0.119] -/
theorem strong_coupling_pdg_interval :
    let alpha_s_pred : ℚ := (2 / 17 : ℚ) * (1 + (3 / 2 : ℚ) * (1 / (137 * 314 / 100)))
    (117 / 1000 : ℚ) < alpha_s_pred ∧ alpha_s_pred < (119 / 1000 : ℚ) := by
  dsimp
  norm_num

/-- [SMOKE-TEST: ручной рациональный вход] [КЛАСС I] Числовой сертификат кустодиального параметра Вельтмана:
    древесный уровень равен 1, а одетое значение лежит в интервале [1.010, 1.013] -/
theorem veltman_rho_interval :
    let x : ℚ := 1 / (137 * 314 / 100)
    let num : ℚ := (5 / 13 : ℚ) * (1 + (7 / 2 : ℚ) * x) ^ 2
    let den : ℚ := (1 / 2 : ℚ) * (1 + (5 / 4 : ℚ) * x) ^ 2 * (10 / 13 - (1 / 4 : ℚ) * x)
    let rho_dressed : ℚ := num / den
    (1010 / 1000 : ℚ) < rho_dressed ∧ rho_dressed < (1013 / 1000 : ℚ) := by
  dsimp
  norm_num

/-- [SMOKE-TEST: ручной рациональный вход] [КЛАСС I] Числовой сертификат энергии связи дейтрона:
    значение E_b(²H) = (M_π²/2M_p) · (3/14) лежит в интервале [2.22 МэВ, 2.24 МэВ] -/
theorem deuteron_binding_interval :
    let M_pi : ℚ := 13957 / 100
    let M_p : ℚ := 93827 / 100
    let E_b : ℚ := (M_pi ^ 2 / (2 * M_p)) * (3 / 14)
    (222 / 100 : ℚ) < E_b ∧ E_b < (224 / 100 : ℚ) := by
  dsimp
  norm_num

end Tev.L07.NumericalBounds
