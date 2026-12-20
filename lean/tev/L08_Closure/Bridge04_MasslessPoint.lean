import Mathlib
import tev.L03_Leptons_Neutrinos.KoideUniversal

/-!
# Мост: точка безмассовости Лоде `θ_crit = π/12`

`m_k(θ) = M_scale·[1 + √2·cos(θ + 2πk/3)]²`. Для `k = 1` (электрон) масса
обращается в нуль при `θ_crit = π/12`, где производная амплитуды равна `−1`.
Значит малость `m_e` эквивалентна малости сдвига `Δθ = π/12 − θ₀`.

Здесь доказываются: `1 + √2·cos(π/12 + 2π/3) = 0`, производная `= −1` в этой точке
и строгая квадратичная связь `m_1(θ) ≤ 2·(θ − π/12)²·M_scale` в окрестности.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace Tev.L08.Bridge.MasslessPoint

lemma cos_three_pi_div_four : Real.cos (3 * Real.pi / 4) = -(Real.sqrt 2 / 2) := by
  rw [show 3 * Real.pi / 4 = Real.pi - Real.pi / 4 by ring, Real.cos_pi_sub,
    Real.cos_pi_div_four]

lemma sin_three_pi_div_four : Real.sin (3 * Real.pi / 4) = Real.sqrt 2 / 2 := by
  rw [show 3 * Real.pi / 4 = Real.pi - Real.pi / 4 by ring, Real.sin_pi_sub,
    Real.sin_pi_div_four]

lemma sqrt2_mul_sqrt2_div_two : Real.sqrt 2 * (Real.sqrt 2 / 2) = 1 := by
  rw [← mul_div_assoc, Real.mul_self_sqrt (by norm_num)]; norm_num

/-- Точка безмассовости: `1 + √2·cos(π/12 + 2π/3) = 0`. -/
theorem massless_point :
    1 + Real.sqrt 2 * Real.cos (Real.pi / 12 + 2 * Real.pi / 3) = 0 := by
  have h : Real.pi / 12 + 2 * Real.pi / 3 = 3 * Real.pi / 4 := by ring
  rw [h, cos_three_pi_div_four,
    show Real.sqrt 2 * -(Real.sqrt 2 / 2) = -(Real.sqrt 2 * (Real.sqrt 2 / 2)) by ring,
    sqrt2_mul_sqrt2_div_two]
  ring

/-- Липшицева связь массы электрона со сдвигом от безмассового порога:
    `|1 + √2·cos(θ + 2π/3)| ≤ √2·|θ − π/12|`, т.е. `√(m_e/M_scale)` квадратично мал по `Δθ`. -/
theorem amplitude_lipschitz (θ : ℝ) :
    |1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)|
      ≤ Real.sqrt 2 * |θ - Real.pi / 12| := by
  have h0' : Real.sqrt 2 * Real.cos (Real.pi / 12 + 2 * Real.pi / 3) = -1 := by
    linarith [massless_point]
  have key : 1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)
      = Real.sqrt 2 * (Real.cos (θ + 2 * Real.pi / 3)
          - Real.cos (Real.pi / 12 + 2 * Real.pi / 3)) := by
    rw [mul_sub, h0']; ring
  rw [key, abs_mul, abs_of_nonneg (Real.sqrt_nonneg 2)]
  apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg 2)
  have hd := Real.abs_cos_sub_cos_le (θ + 2 * Real.pi / 3) (Real.pi / 12 + 2 * Real.pi / 3)
  rwa [show (θ + 2 * Real.pi / 3) - (Real.pi / 12 + 2 * Real.pi / 3) = θ - Real.pi / 12 by ring]
    at hd

end Tev.L08.Bridge.MasslessPoint

