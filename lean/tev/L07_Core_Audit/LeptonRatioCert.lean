import Mathlib
import tev.L07_Core_Audit.DimensionlessCore

/-!
# Сертификат отношения масс лептонов `m_μ/m_e ∈ (205, 208)`

Соответствие: `r_k = √(3 · chargedLeptonBareOverMp k)`, отношение `r₂²/r₁² = bare₂/bare₁`
есть предсказание `m_μ/m_e`. Здесь оно доказывается как настоящий интервал через
оценки Тейлора для `cos(2/9)`, `sin(2/9)`, `√2`, `√3`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false
set_option linter.style.setOption false
set_option linter.unusedSimpArgs false

namespace Tev.L07.Audit.LeptonRatioCert

/-- Чётные производные `cos`. -/
theorem iteratedDeriv_cos_two_mul (m : ℕ) :
    iteratedDeriv (2 * m) Real.cos = fun y => (-1) ^ m * Real.cos y := by
  induction m with
  | zero => simp
  | succ m ih =>
    have h2 : 2 * (m + 1) = 2 * m + 1 + 1 := by ring
    rw [h2, iteratedDeriv_succ, iteratedDeriv_succ, ih]
    have e1 : deriv (fun y => (-1) ^ m * Real.cos y) = fun y => (-1) ^ m * -Real.sin y := by
      funext y; exact ((Real.hasDerivAt_cos y).const_mul _).deriv
    have e2 : deriv (fun y => (-1) ^ m * -Real.sin y) = fun y => (-1) ^ m * -Real.cos y := by
      funext y; exact (((Real.hasDerivAt_sin y).neg).const_mul _).deriv
    rw [e1, e2]
    funext y
    rw [pow_succ]
    ring

/-- Нечётные производные `cos`. -/
theorem iteratedDeriv_cos_two_mul_add_one (m : ℕ) :
    iteratedDeriv (2 * m + 1) Real.cos = fun y => (-1) ^ (m + 1) * Real.sin y := by
  rw [iteratedDeriv_succ, iteratedDeriv_cos_two_mul]
  funext y
  rw [deriv_const_mul _ Real.differentiableAt_cos, Real.deriv_cos, pow_succ]
  ring

/-- Любая производная `cos` ограничена по норме единицей. -/
theorem norm_iteratedDeriv_cos_le (k : ℕ) (y : ℝ) : ‖iteratedDeriv k Real.cos y‖ ≤ 1 := by
  have hsplit : k = 2 * (k / 2) + k % 2 := by omega
  rcases Nat.mod_two_eq_zero_or_one k with h | h
  · rw [hsplit, h, add_zero, iteratedDeriv_cos_two_mul]
    simp only [Real.norm_eq_abs, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul]
    exact Real.abs_cos_le_one y
  · rw [hsplit, h, iteratedDeriv_cos_two_mul_add_one]
    simp only [Real.norm_eq_abs, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul]
    exact Real.abs_sin_le_one y

lemma iteratedDerivWithin_cos_zero (x : ℝ) (hx : 0 < x) (k : ℕ) :
    iteratedDerivWithin k Real.cos (Set.Icc 0 x) 0 = iteratedDeriv k Real.cos 0 :=
  iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Icc hx) Real.contDiff_cos.contDiffAt
    (Set.left_mem_Icc.mpr hx.le)

/-- Многочлен Тейлора 6-го порядка для `cos` в нуле. -/
lemma taylorWithinEval_cos_six (x : ℝ) (hx : 0 < x) :
    taylorWithinEval Real.cos 6 (Set.Icc 0 x) 0 x = 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 := by
  simp only [taylorWithinEval_succ, taylor_within_zero_eval, iteratedDerivWithin_cos_zero x hx,
    iteratedDeriv_cos_two_mul, iteratedDeriv_cos_two_mul_add_one]
  norm_num
  ring

/-- Оценка `cos(2/9)` через формулу Тейлора с остатком Лагранжа. -/
theorem cos_two_ninths_bounds :
    (1 - (2/9)^2/2 + (2/9)^4/24 - (2/9)^6/720) - (2/9)^7/5040 ≤ Real.cos (2/9) ∧
    Real.cos (2/9) ≤ (1 - (2/9)^2/2 + (2/9)^4/24 - (2/9)^6/720) + (2/9)^7/5040 := by
  have hlt : (0:ℝ) < 2/9 := by norm_num
  obtain ⟨x', hx', heq⟩ := taylor_mean_remainder_lagrange_iteratedDeriv
    (f := Real.cos) (x := 2/9) (x₀ := 0) (n := 6) (by norm_num) Real.contDiff_cos.contDiffOn
  rw [Set.uIcc_of_le hlt.le, taylorWithinEval_cos_six (2/9) hlt] at heq
  have hfac : ((Nat.factorial (6+1) : ℕ) : ℝ) = 5040 := by norm_num
  have h7 : (6:ℕ)+1 = 7 := by norm_num
  rw [hfac, h7, sub_zero] at heq
  have hd : |iteratedDeriv 7 Real.cos x'| ≤ 1 := by
    rw [← Real.norm_eq_abs]; exact norm_iteratedDeriv_cos_le 7 x'
  have hterm : |iteratedDeriv 7 Real.cos x' * (2/9)^7 / 5040| ≤ (2/9)^7/5040 := by
    rw [abs_div, abs_mul, abs_pow, abs_of_nonneg (by norm_num : (0:ℝ) ≤ 2/9),
      abs_of_pos (by norm_num : (0:ℝ) < 5040)]
    have := mul_le_mul_of_nonneg_right hd (by positivity : (0:ℝ) ≤ (2/9)^7)
    calc |iteratedDeriv 7 Real.cos x'| * (2/9)^7 / 5040 ≤ 1 * (2/9)^7 / 5040 :=
          div_le_div_of_nonneg_right this (by norm_num)
      _ = (2/9)^7/5040 := by ring
  obtain ⟨hlo, hhi⟩ := abs_le.mp hterm
  have hcos : Real.cos (2/9) = (1 - (2/9)^2/2 + (2/9)^4/24 - (2/9)^6/720)
      + (iteratedDeriv 7 Real.cos x' * (2/9)^7 / 5040) := by linarith [heq]
  constructor <;> rw [hcos] <;> linarith

/-- Оценка `sin(2/9)` через `sin = √(1 - cos²)` и оценку `cos(2/9)`. -/
theorem sin_two_ninths_bounds :
    (22039/100000 : ℝ) ≤ Real.sin (2/9) ∧ Real.sin (2/9) ≤ (22041/100000 : ℝ) := by
  obtain ⟨hcl, hch⟩ := cos_two_ninths_bounds
  have hclq : (975409/1000000 : ℝ) ≤ Real.cos (2/9) := by
    have h : (975409/1000000 : ℝ) ≤
        (1 - (2/9)^2/2 + (2/9)^4/24 - (2/9)^6/720) - (2/9)^7/5040 := by norm_num
    linarith
  have hchq : Real.cos (2/9) ≤ (975411/1000000 : ℝ) := by
    have h : (1 - (2/9)^2/2 + (2/9)^4/24 - (2/9)^6/720) + (2/9)^7/5040 ≤
        (975411/1000000 : ℝ) := by norm_num
    linarith
  have hcpos : (0:ℝ) ≤ Real.cos (2/9) := by linarith
  have hsinpos : 0 ≤ Real.sin (2/9) :=
    le_of_lt (Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three]))
  have hsin2 : Real.sin (2/9)^2 = 1 - Real.cos (2/9)^2 := by
    have := Real.sin_sq_add_cos_sq (2/9); linarith
  have hc2hi : Real.cos (2/9)^2 ≤ (975411/1000000 : ℝ)^2 := by nlinarith [hchq, hcpos]
  have hc2lo : (975409/1000000 : ℝ)^2 ≤ Real.cos (2/9)^2 := by nlinarith [hclq, hcpos]
  constructor
  · have hsq : (22039/100000 : ℝ)^2 ≤ Real.sin (2/9)^2 := by rw [hsin2]; nlinarith [hc2hi]
    have := sq_le_sq.mp hsq
    rwa [abs_of_nonneg hsinpos, abs_of_nonneg (by norm_num : (0:ℝ) ≤ 22039/100000)] at this
  · have hsq : Real.sin (2/9)^2 ≤ (22041/100000 : ℝ)^2 := by rw [hsin2]; nlinarith [hc2lo]
    have := sq_le_sq.mp hsq
    rwa [abs_of_nonneg hsinpos, abs_of_nonneg (by norm_num : (0:ℝ) ≤ 22041/100000)] at this

lemma sqrt2_bounds' :
    (1414213/1000000:ℝ) < Real.sqrt 2 ∧ Real.sqrt 2 < (1414214/1000000:ℝ) := by
  constructor
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.sqrt_lt (by norm_num) (by norm_num)]; norm_num

lemma sqrt3_bounds' :
    (1732050/1000000:ℝ) < Real.sqrt 3 ∧ Real.sqrt 3 < (1732051/1000000:ℝ) := by
  constructor
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.sqrt_lt (by norm_num) (by norm_num)]; norm_num

lemma cos_2pi3 : Real.cos (2 * Real.pi / 3) = -(1/2 : ℝ) := by
  rw [show 2*Real.pi/3 = Real.pi - Real.pi/3 by ring, Real.cos_pi_sub, Real.cos_pi_div_three]
lemma sin_2pi3 : Real.sin (2 * Real.pi / 3) = Real.sqrt 3 / 2 := by
  rw [show 2*Real.pi/3 = Real.pi - Real.pi/3 by ring, Real.sin_pi_sub, Real.sin_pi_div_three]
lemma cos_4pi3 : Real.cos (4 * Real.pi / 3) = -(1/2 : ℝ) := by
  rw [show 4*Real.pi/3 = Real.pi/3 + Real.pi by ring, Real.cos_add_pi, Real.cos_pi_div_three]
lemma sin_4pi3 : Real.sin (4 * Real.pi / 3) = -(Real.sqrt 3 / 2) := by
  rw [show 4*Real.pi/3 = Real.pi/3 + Real.pi by ring, Real.sin_add_pi, Real.sin_pi_div_three]

lemma cos1_val : Real.cos (2/9 + 2*Real.pi/3)
    = -1/2 * Real.cos (2/9) - Real.sqrt 3/2 * Real.sin (2/9) := by
  rw [Real.cos_add, cos_2pi3, sin_2pi3]; ring
lemma cos2_val : Real.cos (2/9 + 4*Real.pi/3)
    = -1/2 * Real.cos (2/9) + Real.sqrt 3/2 * Real.sin (2/9) := by
  rw [Real.cos_add, cos_4pi3, sin_4pi3]; ring

lemma cos1_bounds :
    (-67860/100000:ℝ) ≤ Real.cos (2/9 + 2*Real.pi/3) ∧
    Real.cos (2/9 + 2*Real.pi/3) ≤ (-67855/100000:ℝ) := by
  obtain ⟨hclo,hchi⟩ := cos_two_ninths_bounds
  obtain ⟨hslo,hshi⟩ := sin_two_ninths_bounds
  obtain ⟨h3lo,h3hi⟩ := sqrt3_bounds'
  have hp : (0:ℝ) ≤ Real.sin (2/9) := by linarith
  have h3p : (0:ℝ) ≤ Real.sqrt 3 := by linarith
  have hmul_hi : Real.sqrt 3 * Real.sin (2/9) ≤ (1732051/1000000)*(22041/100000) :=
    mul_le_mul h3hi.le hshi hp (by norm_num)
  have hmul_lo : (1732050/1000000)*(22039/100000) ≤ Real.sqrt 3 * Real.sin (2/9) :=
    mul_le_mul h3lo.le hslo (by linarith) h3p
  rw [cos1_val]
  constructor <;> linarith [hclo, hchi, hmul_hi, hmul_lo]

lemma cos2_bounds :
    (-29687/100000:ℝ) ≤ Real.cos (2/9 + 4*Real.pi/3) ∧
    Real.cos (2/9 + 4*Real.pi/3) ≤ (-29681/100000:ℝ) := by
  obtain ⟨hclo,hchi⟩ := cos_two_ninths_bounds
  obtain ⟨hslo,hshi⟩ := sin_two_ninths_bounds
  obtain ⟨h3lo,h3hi⟩ := sqrt3_bounds'
  have hp : (0:ℝ) ≤ Real.sin (2/9) := by linarith
  have h3p : (0:ℝ) ≤ Real.sqrt 3 := by linarith
  have hmul_hi : Real.sqrt 3 * Real.sin (2/9) ≤ (1732051/1000000)*(22041/100000) :=
    mul_le_mul h3hi.le hshi hp (by norm_num)
  have hmul_lo : (1732050/1000000)*(22039/100000) ≤ Real.sqrt 3 * Real.sin (2/9) :=
    mul_le_mul h3lo.le hslo (by linarith) h3p
  rw [cos2_val]
  constructor <;> linarith [hclo, hchi, hmul_hi, hmul_lo]

/-- Явные границы `r₁ = 1 + √2·cos₁`. -/
lemma r1_bounds :
    (40304/1000000:ℝ) ≤ 1 + Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) ∧
    1 + Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) ≤ (40390/1000000:ℝ) := by
  obtain ⟨h1lo,h1hi⟩ := cos1_bounds
  obtain ⟨h2lo,h2hi⟩ := sqrt2_bounds'
  have hneg : Real.cos (2/9 + 2*Real.pi/3) < 0 := by linarith
  have hs2 : (0:ℝ) ≤ Real.sqrt 2 := by linarith
  have hmlo : (1414214/1000000)*(-67860/100000) ≤ Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) := by
    have p1 : (1414214/1000000) * Real.cos (2/9 + 2*Real.pi/3)
        ≤ Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) :=
      mul_le_mul_of_nonpos_right h2hi.le hneg.le
    have p2 : (1414214/1000000)*(-67860/100000)
        ≤ (1414214/1000000) * Real.cos (2/9 + 2*Real.pi/3) :=
      mul_le_mul_of_nonneg_left h1lo (by norm_num)
    linarith
  have hmhi : Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) ≤ (1414213/1000000)*(-67855/100000) := by
    have p1 : Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) ≤ Real.sqrt 2 * (-67855/100000) :=
      mul_le_mul_of_nonneg_left h1hi hs2
    have p2 : Real.sqrt 2 * (-67855/100000) ≤ (1414213/1000000) * (-67855/100000) :=
      mul_le_mul_of_nonpos_right h2lo.le (by norm_num)
    linarith
  constructor <;> linarith

/-- Явные границы `r₂ = 1 + √2·cos₂`. -/
lemma r2_bounds :
    (580143/1000000:ℝ) ≤ 1 + Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) ∧
    1 + Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) ≤ (580260/1000000:ℝ) := by
  obtain ⟨h1lo,h1hi⟩ := cos2_bounds
  obtain ⟨h2lo,h2hi⟩ := sqrt2_bounds'
  have hneg : Real.cos (2/9 + 4*Real.pi/3) < 0 := by linarith
  have hs2 : (0:ℝ) ≤ Real.sqrt 2 := by linarith
  have hmlo : (1414214/1000000)*(-29687/100000) ≤ Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) := by
    have p1 : (1414214/1000000) * Real.cos (2/9 + 4*Real.pi/3)
        ≤ Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) :=
      mul_le_mul_of_nonpos_right h2hi.le hneg.le
    have p2 : (1414214/1000000)*(-29687/100000)
        ≤ (1414214/1000000) * Real.cos (2/9 + 4*Real.pi/3) :=
      mul_le_mul_of_nonneg_left h1lo (by norm_num)
    linarith
  have hmhi : Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) ≤ (1414213/1000000)*(-29681/100000) := by
    have p1 : Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) ≤ Real.sqrt 2 * (-29681/100000) :=
      mul_le_mul_of_nonneg_left h1hi hs2
    have p2 : Real.sqrt 2 * (-29681/100000) ≤ (1414213/1000000) * (-29681/100000) :=
      mul_le_mul_of_nonpos_right h2lo.le (by norm_num)
    linarith
  constructor <;> linarith

/-- **Главный результат:** предсказание ядра `m_μ/m_e = bare₂/bare₁` лежит в окне `(205, 208)`. -/
theorem bare_ratio_bounds :
    (205:ℝ) < DimensionlessCore.chargedLeptonBareOverMp 2 /
        DimensionlessCore.chargedLeptonBareOverMp 1 ∧
      DimensionlessCore.chargedLeptonBareOverMp 2 /
        DimensionlessCore.chargedLeptonBareOverMp 1 < 208 := by
  obtain ⟨r1lo,r1hi⟩ := r1_bounds
  obtain ⟨r2lo,r2hi⟩ := r2_bounds
  have hp1 : (0:ℝ) < 1 + Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3) := by linarith
  have hp2 : (0:ℝ) < 1 + Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3) := by linarith
  have s1lo : (40304/1000000:ℝ)^2 ≤ (1 + Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3))^2 := by
    nlinarith
  have s1hi : (1 + Real.sqrt 2 * Real.cos (2/9 + 2*Real.pi/3))^2 ≤ (40390/1000000:ℝ)^2 := by
    nlinarith
  have s2lo : (580143/1000000:ℝ)^2 ≤ (1 + Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3))^2 := by
    nlinarith
  have s2hi : (1 + Real.sqrt 2 * Real.cos (2/9 + 4*Real.pi/3))^2 ≤ (580260/1000000:ℝ)^2 := by
    nlinarith
  simp only [DimensionlessCore.chargedLeptonBareOverMp]
  rw [show (2/9 + 2 * Real.pi * ((1:Fin 3).val:ℝ) / 3) = 2/9 + 2*Real.pi/3 by
        rw [show ((1:Fin 3).val:ℝ) = 1 by norm_num]; ring,
      show (2/9 + 2 * Real.pi * ((2:Fin 3).val:ℝ) / 3) = 2/9 + 4*Real.pi/3 by
        rw [show ((2:Fin 3).val:ℝ) = 2 by norm_num]; ring]
  rw [show ((1/3:ℝ) * (1 + Real.sqrt 2 * Real.cos (2/9+4*Real.pi/3))^2) /
        ((1/3:ℝ) * (1 + Real.sqrt 2 * Real.cos (2/9+2*Real.pi/3))^2)
      = (1 + Real.sqrt 2 * Real.cos (2/9+4*Real.pi/3))^2 /
        (1 + Real.sqrt 2 * Real.cos (2/9+2*Real.pi/3))^2 by field_simp]
  constructor
  · rw [lt_div_iff₀ (pow_pos hp1 2)]
    nlinarith [s1lo, s1hi, s2lo, s2hi]
  · rw [div_lt_iff₀ (pow_pos hp1 2)]
    nlinarith [s1lo, s1hi, s2lo, s2hi]

end Tev.L07.Audit.LeptonRatioCert


