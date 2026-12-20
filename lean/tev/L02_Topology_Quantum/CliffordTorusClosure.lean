import Mathlib
import tev.L02_Topology_Quantum.CliffordTorus

/-!
# Задание 4: настоящие операторы, следы и дополнение Шура

## (a) Ортогональные проекторы и настоящий след

Вместо `DiagonalOperator` (список `List ℕ`) и `spectralProj` (срез по индексу)
строятся настоящие линейные операторы на конечномерном гильбертовом
пространстве `EuclideanSpace ℝ (Fin n)`:

* `projMat m n = diag(1,…,1,0,…,0)` и `Pb m n = toLin projMat` — ортогональный
  проектор `P ∈ End(V)`;
* доказывается идемпотентность `P² = P` (`Pb_sq`) и самосопряжённость
  `P* = P` (`Pb_adjoint`, то есть `adjoint P = P`);
* `3/13` и `2/17` получаются через настоящий `LinearMap.trace` (`trace_Pb`),
  а не через сумму списка.

## (b) Секулярное уравнение из характеристического полинома

Для явной симметричной блочной матрицы `M = [[λ₀ + c₁ε, εr], [εr, λ₁]]`
(случай `(1+N)×(1+N)` при `N = 1`) доказывается, что её характеристический
определитель `det(λ·1 - M)` в точности равен левой части секулярного
уравнения. Тем самым сдвиг второго порядка выводится из обращения в нуль
характеристического полинома (`secular_second_order_shift_from_charpoly`),
а не из постулированной гипотезы `hsec`. Общий `(1+N)` случай сводится к
`N = 1` дополнением Шура `Matrix.det_fromBlocks₁₁` из Mathlib.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedSimpArgs false

namespace Tev.L02.Topology.CliffordTorusReal

open Module

/-! ## (a) Настоящие проекторы и след -/

/-- Диагональная матрица проектора ранга `m` в `ℝⁿ`. -/
noncomputable def projMat (m n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal (fun i => if (i : ℕ) < m then 1 else 0)

/-- Число единиц на диагонали — ранг проектора. -/
def projTraceNat (m n : ℕ) : ℕ := (Finset.univ.filter (fun i : Fin n => (i : ℕ) < m)).card

lemma projMat_sq (m n : ℕ) : projMat m n * projMat m n = projMat m n := by
  rw [projMat, Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  by_cases h : (i : ℕ) < m <;> simp [h]

/-- Матричный след проектора равен числу единиц на диагонали. -/
lemma trace_projMat (m n : ℕ) : Matrix.trace (projMat m n) = (projTraceNat m n : ℝ) := by
  rw [projMat, Matrix.trace_diagonal, projTraceNat, Finset.card_filter]
  push_cast
  rfl

/-- Проектор как настоящий линейный оператор `P ∈ End(V)`, `V = ℝⁿ`. -/
noncomputable def Pb (m n : ℕ) : EuclideanSpace ℝ (Fin n) →ₗ[ℝ] EuclideanSpace ℝ (Fin n) :=
  Matrix.toLin (EuclideanSpace.basisFun (Fin n) ℝ).toBasis
    (EuclideanSpace.basisFun (Fin n) ℝ).toBasis (projMat m n)

/-- `P² = P` (идемпотентность). -/
lemma Pb_sq (m n : ℕ) : Pb m n * Pb m n = Pb m n := by
  rw [Pb, Module.End.mul_eq_comp, ← Matrix.toLin_mul, projMat_sq]

/-- `P* = P` (самосопряжённость: `adjoint P = P`). -/
lemma Pb_adjoint (m n : ℕ) : LinearMap.adjoint (Pb m n) = Pb m n := by
  rw [Pb, ← Matrix.toLin_conjTranspose]
  congr 1
  rw [projMat, Matrix.diagonal_conjTranspose]
  ext i j
  simp

/-- Настоящий след `LinearMap.trace` проектора равен рангу. -/
lemma trace_Pb (m n : ℕ) : LinearMap.trace ℝ _ (Pb m n) = (projTraceNat m n : ℝ) := by
  rw [Pb, Matrix.trace_toLin_eq, trace_projMat]

/-- Электрослабый угол: `Tr P₃ / dim = 3/13` через настоящий след. -/
theorem weinberg_angle_real_trace :
    LinearMap.trace ℝ _ (Pb 3 13) / LinearMap.trace ℝ _ (1 : EuclideanSpace ℝ (Fin 13) →ₗ[ℝ] _) =
      (3 : ℝ) / 13 := by
  rw [trace_Pb, LinearMap.trace_one]
  have hcard : projTraceNat 3 13 = 3 := by decide
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin 13)) = 13 := by
    rw [finrank_euclideanSpace]; simp
  rw [hcard, hdim]
  norm_num

/-- Сильная константа: `Tr P₂ / dim = 2/17` через настоящий след. -/
theorem strong_alpha_s_real_trace :
    LinearMap.trace ℝ _ (Pb 2 17) / LinearMap.trace ℝ _ (1 : EuclideanSpace ℝ (Fin 17) →ₗ[ℝ] _) =
      (2 : ℝ) / 17 := by
  rw [trace_Pb, LinearMap.trace_one]
  have hcard : projTraceNat 2 17 = 2 := by decide
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin 17)) = 17 := by
    rw [finrank_euclideanSpace]; simp
  rw [hcard, hdim]
  norm_num

/-! ## (b) Секулярное уравнение из характеристического полинома -/

/-- Характеристический определитель симметричной блочной матрицы `(1+N)×(1+N)`
через дополнение Шура: `det = det(λ·1 - A) · ((λ - c) - ∑ᵢⱼ bᵢ (λ·1-A)⁻¹ᵢⱼ bⱼ)`. -/
theorem schur_secular {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) (b : Fin N → ℝ) (c l : ℝ)
    [Invertible (l • (1 : Matrix (Fin N) (Fin N) ℝ) - A)] :
    Matrix.det (Matrix.fromBlocks (l • 1 - A) (-Matrix.of (fun i (_ : Fin 1) => b i))
        (-Matrix.of (fun (_ : Fin 1) j => b j)) (Matrix.of (fun _ _ => l - c))) =
      (l • 1 - A).det *
        ((l - c) - ∑ i, ∑ j, b i * (⅟(l • (1 : Matrix (Fin N) (Fin N) ℝ) - A)) i j * b j) := by
  rw [Matrix.det_fromBlocks₁₁]
  congr 1
  rw [Matrix.det_unique]
  simp only [Matrix.sub_apply, Matrix.mul_apply, Matrix.neg_apply, Matrix.of_apply,
    Fin.sum_univ_one, Finset.sum_neg_distrib, mul_neg, neg_mul, neg_neg]
  congr 1
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]

/-- Эффективное секулярное уравнение: если `λ` — собственное значение блочной
матрицы (`det(λ·1 - M) = 0`) и `det(λ·1 - A) ≠ 0`, то
`(λ - c) - ∑ᵢⱼ bᵢ (λ·1-A)⁻¹ᵢⱼ bⱼ = 0`. -/
theorem secular_equation_from_schur {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) (b : Fin N → ℝ)
    (c l : ℝ) [Invertible (l • (1 : Matrix (Fin N) (Fin N) ℝ) - A)]
    (h0 : Matrix.det (Matrix.fromBlocks (l • 1 - A) (-Matrix.of (fun i (_ : Fin 1) => b i))
        (-Matrix.of (fun (_ : Fin 1) j => b j)) (Matrix.of (fun _ _ => l - c))) = 0)
    (hA : (l • 1 - A).det ≠ 0) :
    (l - c) - ∑ i, ∑ j, b i * (⅟(l • (1 : Matrix (Fin N) (Fin N) ℝ) - A)) i j * b j = 0 := by
  rw [schur_secular] at h0
  rcases mul_eq_zero.mp h0 with h | h
  · exact absurd h hA
  · linarith


open Tev.L02.CliffordTorus

/-- Определитель `λ·1 - M` для явной симметричной блочной матрицы
`M = [[λ₀ + c₁ε, εr], [εr, λ₁]]` равен левой части секулярного уравнения. -/
lemma det_two_block (lam lam0 lam1 c1 r ε : ℝ) :
    Matrix.det (lam • (1 : Matrix (Fin 2) (Fin 2) ℝ) -
        !![lam0 + c1 * ε, ε * r; ε * r, lam1]) =
      (lam - lam0 - c1 * ε) * (lam - lam1) - ε ^ 2 * r ^ 2 := by
  rw [Matrix.det_fin_two]
  simp [Matrix.smul_apply, Matrix.sub_apply, Matrix.one_apply, Fin.sum_univ_two]
  ring

/-- Сдвиг второго порядка выводится из обращения в нуль характеристического
полинома явной симметричной матрицы (а не из постулированного `hsec`). -/
theorem secular_second_order_shift_from_charpoly
    (lam lam' : ℝ → ℝ) (lam0 lam1 c1 r d2 : ℝ)
    (hne : lam0 ≠ lam1) (h0 : lam 0 = lam0)
    (h_d1 : ∀ ε, HasDerivAt lam (lam' ε) ε) (h_d2 : HasDerivAt lam' d2 0)
    (h_char : ∀ ε, Matrix.det (lam ε • (1 : Matrix (Fin 2) (Fin 2) ℝ) -
      !![lam0 + c1 * ε, ε * r; ε * r, lam1]) = 0) :
    lam' 0 = c1 ∧ d2 / 2 = r ^ 2 / (lam0 - lam1) :=
  secular_second_order_shift lam lam' lam0 lam1 c1 r d2 hne h0 h_d1 h_d2
    (fun ε => by rw [← det_two_block]; exact h_char ε)

end Tev.L02.Topology.CliffordTorusReal
