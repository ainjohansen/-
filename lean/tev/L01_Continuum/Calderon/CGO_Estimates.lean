import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.Alessandrini

/-!
# Фаза C.4b: вспомогательные факты для CGO (полная CGO-оценка НЕ построена)

Здесь нет синтаксических `sorry`, но и нет полной теории CGO. Доказаны:
* `shiftedLaplacian` — определение сдвинутого лапласиана;
* `shiftedLaplacian_linear` — линейность сдвинутого лапласиана по `u`;
* `cgo_residual_bound` — условная переупаковка оценки: если оценка остатка
  `bound ζ` дана гипотезой `hest`, то она не превосходит `1 / ‖ζ‖`;
* `cgo_asymptotic_vanishing` — из затухания L¹-норм остатков (при
  интегрируемости) остатки равны нулю почти всюду.

НЕ построено (открытый блок S5):
* весовые пространства `L²_δ(ℝ³)`, обращение `(Δ + 2ζ·∇)` при
  `ζ ∈ ℂ³`, `ζ·ζ = 0`, `|ζ| → ∞`, и оценка `‖r_ζ‖_{H¹} = O(|ζ|^{-1})`
  без гипотезы `hest`;
* действие сдвинутого лапласиана в преобразовании Фурье;
* оценки Карлемана и асимптотика Алессандрини для доказательства
  `MainClaim` (`GlobalUniqueness.lean`, фаза C.4c).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

set_option linter.style.setOption false
set_option linter.flexible false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators

/-- Комплексное трёхмерное волновое пространство CGO `ζ ∈ ℂ³`. -/
abbrev C3 := Fin 3 → ℂ

/-- Изотропный невакуумный CGO-вектор: `ζ·ζ = 0` и `ζ ≠ 0`. -/
def IsotropicCGO (ζ : C3) : Prop := (∑ i : Fin 3, ζ i ^ 2 = 0) ∧ ζ ≠ 0

/-- Комплексное скалярное произведение без сопряжения: `ζ·ξ = ∑ ζ_i ξ_i`. -/
def cgoDot (ζ ξ : C3) : ℂ := ∑ i : Fin 3, ζ i * ξ i

/-- Мотивация перехода к `ℂ³`: вещественный изотропный вектор в `ℝ³` только нулевой
(сумма квадратов неотрицательна), поэтому нетривиальных CGO-решений с вещественным
волновым вектором `ζ` не существует. -/
theorem zeta_eq_zero_of_isotropic (ζ : Fin 3 → ℝ) (h : ∑ i, ζ i ^ 2 = 0) : ζ = 0 := by
  funext i
  have hnn : ∀ j ∈ (Finset.univ : Finset (Fin 3)), 0 ≤ ζ j ^ 2 := fun j _ => sq_nonneg _
  have hi : ζ i ^ 2 = 0 := by
    have hnn_i : 0 ≤ ζ i ^ 2 := sq_nonneg _
    have := Finset.single_le_sum (f := fun j => ζ j ^ 2) hnn (Finset.mem_univ i)
    linarith
  exact sq_eq_zero_iff.mp hi

/-- Сдвинуемый лапласиан: `Δ + 2ζ·∇`. Здесь `u : X → ℝ`, поэтому
`∂ᵢu` и `∂ᵢ²u` — скаляры. -/
def shiftedLaplacian (ζ : X) (u : X → ℝ) (x : X) : ℝ :=
  (∑ i, fderiv ℝ (fun y => fderiv ℝ u y (coordVector i)) x (coordVector i))
  + 2 * (∑ i, (ζ i) * (fderiv ℝ u x (coordVector i)))

/-- Сдвигаемый лапласиан линейен по `u`:
`shiftedLaplacian ζ (a·u + b·v) = a·shiftedLaplacian ζ u + b·shiftedLaplacian ζ v`.
Доказательство: дифференцирование линейно (`fderiv_add`, `fderiv_const_smul_field`,
`fderiv_const_mul`), поэтому координатные производные первого и второго порядка
раскладываются покомпонентно, а суммы конечные. -/
theorem shiftedLaplacian_linear (ζ : X) (u v : X → ℝ) (a b : ℝ)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hv : ContDiff ℝ (⊤ : ℕ∞) v) :
    shiftedLaplacian ζ (a • u + b • v) =
      a • shiftedLaplacian ζ u + b • shiftedLaplacian ζ v := by
  funext x
  have hdu : Differentiable ℝ u := hu.differentiable (by simp)
  have hdv : Differentiable ℝ v := hv.differentiable (by simp)
  have hd1u : Differentiable ℝ (fderiv ℝ u) :=
    (hu.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).differentiable (by simp)
  have hd1v : Differentiable ℝ (fderiv ℝ v) :=
    (hv.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).differentiable (by simp)
  have hw : ∀ y, fderiv ℝ (a • u + b • v) y = a • fderiv ℝ u y + b • fderiv ℝ v y := by
    intro y
    rw [fderiv_add ((hdu y).const_smul a) ((hdv y).const_smul b),
      fderiv_const_smul_field, fderiv_const_smul_field]
    ext z
    simp only [add_apply, smul_apply]
    rfl
  have hgrad : ∑ i, ζ i * fderiv ℝ (a • u + b • v) x (coordVector i)
      = a * ∑ i, ζ i * fderiv ℝ u x (coordVector i)
        + b * ∑ i, ζ i * fderiv ℝ v x (coordVector i) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hw x]
    simp only [add_apply, smul_apply, smul_eq_mul]
    ring
  have hlap : ∑ i, fderiv ℝ (fun y => fderiv ℝ (a • u + b • v) y (coordVector i)) x
        (coordVector i)
      = a * ∑ i, fderiv ℝ (fun y => fderiv ℝ u y (coordVector i)) x (coordVector i)
        + b * ∑ i, fderiv ℝ (fun y => fderiv ℝ v y (coordVector i)) x (coordVector i) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hfun : (fun y => fderiv ℝ (a • u + b • v) y (coordVector i))
        = fun y => a * fderiv ℝ u y (coordVector i) + b * fderiv ℝ v y (coordVector i) := by
      funext y
      rw [hw y]
      simp
    have h1 : DifferentiableAt ℝ (fun y => (fderiv ℝ u y) (coordVector i)) x :=
      (hd1u x).clm_apply (differentiableAt_const _)
    have h2 : DifferentiableAt ℝ (fun y => (fderiv ℝ v y) (coordVector i)) x :=
      (hd1v x).clm_apply (differentiableAt_const _)
    rw [hfun, fderiv_fun_add (h1.const_mul a) (h2.const_mul b),
      fderiv_const_mul h1, fderiv_const_mul h2]
    simp
  simp only [shiftedLaplacian, Pi.add_apply, Pi.smul_apply, smul_eq_mul, hlap, hgrad]
  ring

/-- Оценка остатка CGO: при `ζ·ζ = 0` и `|ζ| → ∞` остаток `r_ζ` удовлетворяет
`‖r_ζ‖_{H¹} = O(|ζ|^{-1})`.

Формулировка исправлена: оценка относится к остатку конкретного CGO-решения
(а не к произвольной `r`), поэтому она принимается как явная гипотеза `hest`
о величине `bound ζ` для остатка `r ζ`. Само CGO-построение (весовые
пространства `L²_δ(ℝ³)`, обращение `(Δ + 2ζ·∇)^{-1}`, оценки Карлемана)
в этом репозитории отсутствует; ссылка на внешнюю библиотеку не является
доказательством. -/
theorem cgo_residual_bound
    (bound : C3 → ℝ) (r : C3 → X → ℝ)
    (hest : ∀ (ζ : C3), IsotropicCGO ζ →
      (∫ x, |r ζ x| ∂(volume.restrict (univ : Set X))) ≤ bound ζ)
    (hbound : ∀ (ζ : C3), ζ ≠ 0 → bound ζ ≤ 1 / ‖ζ‖)
    (ζ : C3) (hζ : IsotropicCGO ζ) :
    ∫ x, |r ζ x| ∂(volume.restrict (univ : Set X)) ≤ 1 / ‖ζ‖ :=
  (hest ζ hζ).trans (hbound ζ hζ.2)

/-- Асимптотика в тождестве Алессандрини: подстановка двух CGO-решений с
`ζ₁ + ζ₂ = 0` при `|ζ| → ∞` обнуляет остаточные члены.

Формулировка исправлена: без предположений об интегрируемости из
`∫ |r₁| + ∫ |r₂| = 0` нельзя вывести поточечное равенство (интеграл
Бохнера неае-измеримой функции равен нулю по определению, `integral_undef`).
При наличии `Integrable (fun x => |r x|)` и неотрицательности подынтегрального
выражения `integral_eq_zero_iff_of_nonneg` даёт `r =ᵐ 0` для каждого остатка. -/
theorem cgo_asymptotic_vanishing (ζ₁ ζ₂ : X) (_hsum : ζ₁ + ζ₂ = 0) :
    ∀ r₁ r₂ : X → ℝ,
      Integrable (fun x => |r₁ x|) (volume.restrict (univ : Set X)) →
      Integrable (fun x => |r₂ x|) (volume.restrict (univ : Set X)) →
      (∫ x, |r₁ x| ∂(volume.restrict (univ : Set X))) +
      (∫ x, |r₂ x| ∂(volume.restrict (univ : Set X))) = 0 →
      r₁ =ᵐ[volume.restrict (univ : Set X)] 0 ∧
      r₂ =ᵐ[volume.restrict (univ : Set X)] 0 := by
  intro r₁ r₂ hi1 hi2 h
  have hnn1 : 0 ≤ ∫ x, |r₁ x| ∂(volume.restrict (univ : Set X)) :=
    integral_nonneg fun x => abs_nonneg _
  have hnn2 : 0 ≤ ∫ x, |r₂ x| ∂(volume.restrict (univ : Set X)) :=
    integral_nonneg fun x => abs_nonneg _
  have h1 : ∫ x, |r₁ x| ∂(volume.restrict (univ : Set X)) = 0 := by linarith
  have h2 : ∫ x, |r₂ x| ∂(volume.restrict (univ : Set X)) = 0 := by linarith
  constructor
  · have hz := (integral_eq_zero_iff_of_nonneg (fun x => abs_nonneg _) hi1).mp h1
    filter_upwards [hz] with x hx
    exact abs_eq_zero.mp hx
  · have hz := (integral_eq_zero_iff_of_nonneg (fun x => abs_nonneg _) hi2).mp h2
    filter_upwards [hz] with x hx
    exact abs_eq_zero.mp hx


-- ============================================================================
-- Конструктивное существование пары Сильвестра--Ульмана в ℂ³
-- ============================================================================

/-- Комплексное тождество: `∑ (A_i + I B_i)^2 = (∑A² - ∑B²) + 2I ∑A_iB_i`. -/
theorem sum_sq_add_I_mul (A B : Fin 3 → ℝ) :
    ∑ i, ((A i : ℂ) + Complex.I * (B i)) ^ 2 =
      (((∑ i, A i ^ 2) - (∑ i, B i ^ 2) : ℝ) : ℂ) +
        (2 * Complex.I) * ((∑ i, A i * B i : ℝ) : ℂ) := by
  simp only [Fin.sum_univ_three]
  apply Complex.ext <;> simp [pow_two] <;> ring

private lemma norm_sq_eq_sum (a : V) : ‖a‖ ^ 2 = ∑ i, a i ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.norm_eq_abs, sq_abs]

/-- Единичный вектор, ортогональный данному ненулевому `k`. -/
theorem exists_unit_perp (k : V) (hk : k ≠ 0) :
    ∃ η : V, ‖η‖ = 1 ∧ (∑ i, η i * k i) = 0 := by
  by_cases h01 : k 0 = 0 ∧ k 1 = 0
  · have hk2 : k 2 ≠ 0 := by
      intro h2
      apply hk
      ext i
      fin_cases i <;> simp [h01.1, h01.2, h2]
    refine ⟨WithLp.toLp 2 (fun i : Fin 3 => if i = 0 then (1 : ℝ) else 0), ?_, ?_⟩
    · have h : ‖WithLp.toLp 2 (fun i : Fin 3 => if i = 0 then (1 : ℝ) else 0)‖ ^ 2 = 1 := by
        rw [norm_sq_eq_sum]
        simp
      nlinarith [norm_nonneg (WithLp.toLp 2 (fun i : Fin 3 => if i = 0 then (1 : ℝ) else 0))]
    · rw [Fin.sum_univ_three]
      simp [h01.1]
  · let u : V := WithLp.toLp 2 (fun i : Fin 3 => if i = 0 then k 1 else if i = 1 then -(k 0) else 0)
    have hu_ne : u ≠ 0 := by
      intro h
      have h0 : u 0 = 0 := by rw [h]; rfl
      have h1 : u 1 = 0 := by rw [h]; rfl
      simp [u] at h0 h1
      exact h01 ⟨h1, h0⟩
    refine ⟨(‖u‖⁻¹) • u, ?_, ?_⟩
    · rw [norm_smul, norm_inv, norm_norm]
      exact inv_mul_cancel₀ (norm_ne_zero_iff.mpr hu_ne)
    · rw [show (∑ i, ((‖u‖⁻¹) • u) i * k i) = ‖u‖⁻¹ * ∑ i, u i * k i by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl; intro i _
        rw [PiLp.smul_apply, smul_eq_mul]
        ring]
      have hdot : (∑ i, u i * k i) = 0 := by
        rw [Fin.sum_univ_three]
        simp [u]
        ring
      rw [hdot, mul_zero]

/-- [КЛАСС I] Существование невакуумной пары Сильвестра--Ульмана: для любого
`k : ℝ³` и `s > 0` с `‖k‖²/4 ≤ s²` найдутся изотропные ненулевые `ζ₁, ζ₂ ∈ ℂ³`
с `ζ₁ + ζ₂ = I·k`. -/
theorem exists_complex_cgo_pair (k : Fin 3 → ℝ) (s : ℝ)
    (hs : (∑ i, k i ^ 2) / 4 ≤ s ^ 2) (hs0 : 0 < s) :
    ∃ ζ₁ ζ₂ : C3, IsotropicCGO ζ₁ ∧ IsotropicCGO ζ₂ ∧
      (∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ)) := by
  by_cases hk : k = 0
  · subst hk
    refine ⟨fun i => (s : ℂ) * (if i = 0 then 1 else 0) + Complex.I * ((s : ℂ) * (if i = 1 then 1 else 0)),
      fun i => -((s : ℂ) * (if i = 0 then 1 else 0)) - Complex.I * ((s : ℂ) * (if i = 1 then 1 else 0)),
      ?_, ?_, ?_⟩
    · constructor
      · rw [Fin.sum_univ_three]
        norm_num
        rw [show (Complex.I * (s : ℂ)) ^ 2 = -((s : ℂ) ^ 2) by rw [mul_pow, Complex.I_sq]; ring]
        ring
      · intro h
        have h0 := congrFun h 0
        norm_num at h0
        exact (ne_of_gt hs0) h0
    · constructor
      · rw [Fin.sum_univ_three]
        norm_num
        rw [show (Complex.I * (s : ℂ)) ^ 2 = -((s : ℂ) ^ 2) by rw [mul_pow, Complex.I_sq]; ring]
        ring
      · intro h
        have h0 := congrFun h 0
        norm_num at h0
        exact (ne_of_gt hs0) h0
    · intro i
      fin_cases i <;> norm_num
  · let k' : V := WithLp.toLp 2 k
    have hk' : k' ≠ 0 := by
      intro h
      apply hk
      have := congrArg WithLp.ofLp h
      simpa [k'] using this
    obtain ⟨η, hη_norm, hη_perp⟩ := exists_unit_perp k' hk'
    have hk_norm_pos : 0 < ‖k'‖ := norm_pos_iff.mpr hk'
    let r : ℝ := ‖k'‖ / 2
    have hr_pos : 0 < r := by dsimp [r]; linarith
    have hη_sq : ∑ i, η i ^ 2 = 1 := by
      rw [← norm_sq_eq_sum, hη_norm]; norm_num
    have hk_sq : ∑ i, (k' i) ^ 2 = ‖k'‖ ^ 2 := (norm_sq_eq_sum k').symm
    have h1 : (∑ i, (r * η i) ^ 2) = r ^ 2 := by
      rw [show (∑ i, (r * η i) ^ 2) = r ^ 2 * ∑ i, η i ^ 2 by
        rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; ring]
      rw [hη_sq]; ring
    have h2 : (∑ i, (k' i / 2) ^ 2) = r ^ 2 := by
      rw [show (∑ i, (k' i / 2) ^ 2) = (∑ i, (k' i) ^ 2) / 4 by
        rw [Finset.sum_div]; apply Finset.sum_congr rfl; intro i _; ring]
      rw [hk_sq]; dsimp [r]; ring
    have h3 : (∑ i, (r * η i) * (k' i / 2)) = 0 := by
      rw [show (∑ i, (r * η i) * (k' i / 2)) = (r / 2) * ∑ i, η i * k' i by
        rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; ring]
      rw [hη_perp]; ring
    have hη0_of : ∀ (h : (fun i => (r * η i : ℂ) + Complex.I * ((k' i / 2 : ℝ) : ℂ)) = 0), η = 0 := by
      intro h
      ext i
      have h0 := congrFun h i
      have hre := congrArg Complex.re h0
      simp at hre
      rcases hre with h | h
      · exact absurd h (ne_of_gt hr_pos)
      · exact h
    refine ⟨fun i => (r * η i : ℂ) + Complex.I * ((k' i / 2 : ℝ) : ℂ),
      fun i => -((r * η i : ℂ)) + Complex.I * ((k' i / 2 : ℝ) : ℂ), ?_, ?_, ?_⟩
    · constructor
      · have hbeta : (fun i => (r * η i : ℂ) + Complex.I * ((k' i / 2 : ℝ) : ℂ)) =
            fun i => (((r * η i) : ℝ) : ℂ) + Complex.I * (((k' i / 2) : ℝ) : ℂ) := by
          funext i; push_cast; ring
        rw [hbeta, sum_sq_add_I_mul, h1, h2, h3]
        simp
      · intro h
        have hη0 := hη0_of h
        rw [hη0, norm_zero] at hη_norm
        norm_num at hη_norm
    · constructor
      · have hEq : (fun i => -((r * η i : ℂ)) + Complex.I * ((k' i / 2 : ℝ) : ℂ))
            = fun i => ((-(r * η i) : ℝ) : ℂ) + Complex.I * (((k' i / 2) : ℝ) : ℂ) := by
          funext i; push_cast; ring
        rw [hEq, sum_sq_add_I_mul]
        have hneg_sq : (∑ i, (-(r * η i)) ^ 2) = r ^ 2 := by
          rw [show (∑ i, (-(r * η i)) ^ 2) = ∑ i, (r * η i) ^ 2 by
            apply Finset.sum_congr rfl; intro i _; ring]
          exact h1
        have hneg_cross : (∑ i, (-(r * η i)) * (k' i / 2)) = 0 := by
          rw [show (∑ i, (-(r * η i)) * (k' i / 2)) = - ∑ i, (r * η i) * (k' i / 2) by
            rw [← Finset.sum_neg_distrib]
            apply Finset.sum_congr rfl; intro i _; ring]
          rw [h3]; ring
        rw [hneg_sq, h2, hneg_cross]
        simp
      · intro h
        have hη0 : η = 0 := by
          ext i
          have h0 := congrFun h i
          have hre := congrArg Complex.re h0
          simp at hre
          rcases hre with h | h
          · exact absurd h (ne_of_gt hr_pos)
          · exact h
        rw [hη0, norm_zero] at hη_norm
        norm_num at hη_norm
    · intro i
      change (r * η i : ℂ) + Complex.I * ((k' i / 2 : ℝ) : ℂ) +
        (-((r * η i : ℂ)) + Complex.I * ((k' i / 2 : ℝ) : ℂ)) = Complex.I * (k i : ℂ)
      rw [show k' i = k i from rfl]
      push_cast
      ring

end

end Tev.L01.Continuum.Calderon
