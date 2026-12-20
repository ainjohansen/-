import Mathlib

/-!
# СЛОЙ L00: ОБЩИЕ АНАЛИТИЧЕСКИЕ И СПИСОЧНЫЕ ЛЕММЫ
Централизованный модуль для исключения дубликатов:
1. Оценки тригонометрических функций (cos x ≥ 1 - x²/2, sin x ≥ x - x³/6).
2. Строгая верхняя оценка числа π < 3.24.
3. Общая лемма истинности предикатов на списках `all_true_mem`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace Tev.L00.RealAnalysisBounds

/-- Аналитическая квадратичная нижняя оценка косинуса: 1 - x²/2 ≤ cos x для x ≥ 0 -/
theorem one_sub_cos_le_half_sq (x : ℝ) (hx : 0 ≤ x) :
    1 - x ^ 2 / 2 ≤ Real.cos x := by
  have h_upper : Real.sin (x / 2) ≤ x / 2 := Real.sin_le (by linarith)
  have h_lower : - (x / 2) ≤ Real.sin (x / 2) := by
    by_cases h1 : 1 ≤ x / 2
    · exact le_trans (by linarith) (Real.neg_one_le_sin (x / 2))
    · have h0 : 0 ≤ Real.sin (x / 2) :=
        Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [Real.pi_gt_three])
      linarith
  have h_diff_eq : (x / 2) ^ 2 - (Real.sin (x / 2)) ^ 2 =
      (x / 2 - Real.sin (x / 2)) * (x / 2 + Real.sin (x / 2)) := by ring
  have h_prod : 0 ≤ (x / 2 - Real.sin (x / 2)) * (x / 2 + Real.sin (x / 2)) :=
    mul_nonneg (by linarith) (by linarith)
  have h_sq : (Real.sin (x / 2)) ^ 2 ≤ (x / 2) ^ 2 := by linarith
  have h_cos : Real.cos x = 1 - 2 * (Real.sin (x / 2)) ^ 2 := by
    nth_rw 1 [show x = x / 2 + x / 2 by ring]; rw [Real.cos_add]
    have h_sc := Real.cos_sq_add_sin_sq (x / 2)
    have h_sq_cos : Real.cos (x / 2) * Real.cos (x / 2) = (Real.cos (x / 2)) ^ 2 := by ring
    have h_sq_sin : Real.sin (x / 2) * Real.sin (x / 2) = (Real.sin (x / 2)) ^ 2 := by ring
    rw [h_sq_cos, h_sq_sin]; linarith
  linarith

/-- Аналитическая кубическая нижняя оценка синуса: x - x³/6 ≤ sin x для x ≥ 0 -/
theorem sin_ge_sub_cube_nonneg (x : ℝ) (hx : 0 ≤ x) :
    x - x ^ 3 / 6 ≤ Real.sin x := by
  have h_nn : ∀ t ∈ Set.Icc (0 : ℝ) x, 0 ≤ Real.cos t - (1 - t ^ 2 / 2) := by
    intro t ht; linarith [one_sub_cos_le_half_sq t ht.1]
  have h_int_nn : 0 ≤ ∫ t in (0 : ℝ)..x, (Real.cos t - (1 - t ^ 2 / 2)) :=
    intervalIntegral.integral_nonneg hx h_nn
  have h_deriv : ∀ t ∈ Set.uIcc (0 : ℝ) x,
      HasDerivAt (fun s : ℝ => Real.sin s - (s - s ^ 3 / 6)) (Real.cos t - (1 - t ^ 2 / 2)) t := by
    intro t _
    have h3 := (hasDerivAt_pow 3 t).div_const 6
    have h_eq : ((3 : ℕ) : ℝ) * t ^ (3 - 1) / 6 = t ^ 2 / 2 := by
      have hp : (3 : ℕ) - 1 = 2 := rfl; rw [hp]; push_cast; ring
    rw [h_eq] at h3
    exact (Real.hasDerivAt_sin t).sub ((hasDerivAt_id t).sub h3)
  have h_cont : ContinuousOn (fun t : ℝ => Real.cos t - (1 - t ^ 2 / 2)) (Set.uIcc 0 x) :=
    Real.continuousOn_cos.sub (continuousOn_const.sub ((continuousOn_id.pow 2).div_const 2))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable] at h_int_nn
  have h_eval0 : Real.sin 0 - ((0 : ℝ) - (0 : ℝ) ^ 3 / 6) = 0 := by rw [Real.sin_zero]; ring
  rw [h_eval0, sub_zero] at h_int_nn; linarith

/-- Строгая аналитическая верхняя граница числа пи: π < 3.24 -/
theorem pi_lt_324 : Real.pi < (324 / 100 : ℝ) := by
  have h_sin_lb := sin_ge_sub_cube_nonneg (54 / 100 : ℝ) (by norm_num)
  have h_gt_half : Real.sin (Real.pi / 6) < Real.sin (54 / 100 : ℝ) := by
    rw [Real.sin_pi_div_six]; linarith
  have h_lt : Real.pi / 6 < (54 / 100 : ℝ) := by
    by_contra h_not
    rcases eq_or_lt_of_le (not_lt.mp h_not) with h_eq | h_gt
    · rw [h_eq] at h_gt_half; exact lt_irrefl _ h_gt_half
    · have h_mono := Real.sin_lt_sin_of_lt_of_le_pi_div_two
        (by linarith [Real.pi_pos]) (by linarith [Real.pi_pos]) h_gt
      linarith
  linarith

/-- Общая лемма истинности предикатов на списках -/
theorem all_true_mem {α : Type} {p : α → Bool} :
    ∀ (xs : List α), xs.all p = true → ∀ x ∈ xs, p x = true
  | [], _, _, hx => by contradiction
  | a :: as, h, x, hx => by
      simp only [List.all_cons, Bool.and_eq_true] at h
      rcases List.mem_cons.mp hx with rfl | h_tail
      · exact h.1
      · exact all_true_mem as h.2 x h_tail

end Tev.L00.RealAnalysisBounds
