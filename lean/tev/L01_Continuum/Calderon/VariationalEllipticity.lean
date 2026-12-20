import Mathlib
import tev.L01_Continuum.ElasticityBoundary

/-!
# Фаза C.2a: вариационная эллиптичность упругой энергии

Энергия упругости `energy Ω K₀ G₀ u v` из `ElasticityBoundary.lean` записана в
терминах координатных производных `u.val.2` (пары `Lp`-функций), а не в
классических пространствах Соболева. Здесь фиксируются три квадратичных
функционала:

* `gradNormSq Ω u = ∫_Ω |∇u|² dV`,
* `divNormSq Ω u = ∫_Ω (div u)² dV`,
* `strainNormSq Ω u = ∫_Ω ‖ε(u)‖_F² dV`.

Для `u ∈ H₀¹(Ω)` (нулевой след, `HasZeroTrace`) граничные члены при
интегрировании по частям исчезают, откуда следует первое неравенство Корна
`∫|∇u|² + ∫(div u)² = 2∫‖ε(u)‖²` и оценка `‖∇u‖² ≤ 2‖ε(u)‖²`.

Полное доказательство тождества Корна перенесено в `DivergenceKorn.lean`
(`korn_first_inequality`), а безусловная разрешимость задачи Дирихле —
в `DirichletSolvability.lean` (`dirichlet_existence_uniqueness`,
`dirichlet_minimization`) через `PoincareFriedrichs.lean`. В этом файле
остаются поточечная алгебра, L²-оценки и условное следствие
`korn_inequality_of_identity`; синтаксических `sorry` нет.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators

/-- Квадрат `L²(Ω)`-нормы градиента: `∫_Ω |∇u|² dV = ∑ᵢ ∑ₖ ∫_Ω (∂ᵢuₖ)² dV`,
записанный через координатные производные `u.val.2`. -/
def gradNormSq (Ω : Set X) (u : H1 Ω) : ℝ :=
  ∫ x, ∑ i, ∑ k, (u.val.2 i x) k * (u.val.2 i x) k ∂(volume.restrict Ω)

/-- Квадрат `L²(Ω)`-нормы дивергенции: `∫_Ω (div u)² dV`. -/
def divNormSq (Ω : Set X) (u : H1 Ω) : ℝ :=
  ∫ x, (div Ω u x) ^ 2 ∂(volume.restrict Ω)

/-- Квадрат нормы Фробениуса деформации: `∫_Ω ‖ε(u)‖_F² dV = ∑ᵢⱼ ∫_Ω εᵢⱼ² dV`. -/
def strainNormSq (Ω : Set X) (u : H1 Ω) : ℝ :=
  ∫ x, ∑ i, ∑ j, (strain Ω u x i j) ^ 2 ∂(volume.restrict Ω)

/-- Поточечная форма тождества Корна: для матрицы `a`
`2‖ε(a)‖² = |a|² + ∑ᵢⱼ aᵢⱼ aⱼᵢ`, где `ε(a) = (a + aᵀ)/2`.
Первый (алгебраический) шаг доказательства `korn_first_inequality`: после
интегрирования по частям член `∑ᵢⱼ aᵢⱼ aⱼᵢ` превращается в `∫(div u)²`. -/
theorem korn_identity_pointwise (a : Fin 3 → Fin 3 → ℝ) :
    2 * ∑ i, ∑ j, ((a i j + a j i) / 2) ^ 2
      = ∑ i, ∑ j, (a i j) ^ 2 + ∑ i, ∑ j, a i j * a j i := by
  simp only [Fin.sum_univ_three]
  ring

/-- Поточечная оценка Фробениуса: квадрат симметризованной матрицы не
превосходит квадрат исходной, `∑ᵢⱼ ((aᵢⱼ + aⱼᵢ)/2)² ≤ ∑ᵢⱼ aᵢⱼ²`
(каждое слагаемое оценивается через `(a+b)²/4 ≤ (a²+b²)/2`). -/
theorem strain_sq_sum_le_grad_sq_sum (a : Fin 3 → Fin 3 → ℝ) :
    ∑ i, ∑ j, ((a i j + a j i) / 2) ^ 2 ≤ ∑ i, ∑ j, (a i j) ^ 2 := by
  have hpt : ∀ i j : Fin 3, ((a i j + a j i) / 2) ^ 2 ≤ ((a i j) ^ 2 + (a j i) ^ 2) / 2 := by
    intro i j
    nlinarith [sq_nonneg (a i j - a j i)]
  have hsum : ∑ i, ∑ j, ((a i j + a j i) / 2) ^ 2
      ≤ ∑ i, ∑ j, ((a i j) ^ 2 + (a j i) ^ 2) / 2 :=
    Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
  have hhalf : ∑ i, ∑ j, ((a i j) ^ 2 + (a j i) ^ 2) / 2 = ∑ i, ∑ j, (a i j) ^ 2 := by
    have h : ∀ i j : Fin 3, ((a i j) ^ 2 + (a j i) ^ 2) / 2
        = (a i j) ^ 2 / 2 + (a j i) ^ 2 / 2 := fun i j => by ring
    have hcomm : ∑ i, ∑ j, (a j i) ^ 2 = ∑ i, ∑ j, (a i j) ^ 2 := Finset.sum_comm
    simp only [h, Finset.sum_add_distrib, div_eq_mul_inv, ← Finset.sum_mul]
    rw [hcomm]
    ring
  exact hsum.trans (le_of_eq hhalf)

/-- `k`-я координата `i`-й координатной производной лежит в `L²(Ω)`. -/
theorem memLp_component (Ω : Set X) (u : H1 Ω) (i k : Fin 3) :
    MemLp (fun x => (u.val.2 i x) k) 2 (volume.restrict Ω) :=
  (EuclideanSpace.proj (𝕜 := ℝ) k).comp_memLp (u.val.2 i)

/-- Компонента деформации `εᵢⱼ(u)` лежит в `L²(Ω)`. -/
theorem memLp_strain (Ω : Set X) (u : H1 Ω) (i j : Fin 3) :
    MemLp (fun x => strain Ω u x i j) 2 (volume.restrict Ω) := by
  have h := ((memLp_component Ω u j i).add (memLp_component Ω u i j)).const_mul
    (1 / 2 : ℝ)
  simpa only [strain, div_eq_mul_inv, one_mul, mul_comm, Pi.add_apply] using h

/-- Подынтегральное выражение `‖ε(u)‖_F²` интегрируемо. -/
theorem integrable_strain_sq (Ω : Set X) (u : H1 Ω) :
    Integrable (fun x => ∑ i, ∑ j, (strain Ω u x i j) ^ 2)
      (volume.restrict Ω) := by
  have h : Integrable (fun x => ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j)
      (volume.restrict Ω) :=
    integrable_finsetSum Finset.univ fun i _ =>
      integrable_finsetSum Finset.univ fun j _ =>
        (memLp_strain Ω u i j).integrable_mul (memLp_strain Ω u i j)
  simpa only [pow_two] using h

/-- Подынтегральное выражение `|∇u|²` интегрируемо. -/
theorem integrable_grad_sq (Ω : Set X) (u : H1 Ω) :
    Integrable (fun x => ∑ i, ∑ k, (u.val.2 i x) k * (u.val.2 i x) k)
      (volume.restrict Ω) :=
  integrable_finsetSum Finset.univ fun i _ =>
    integrable_finsetSum Finset.univ fun k _ =>
      (memLp_component Ω u i k).integrable_mul (memLp_component Ω u i k)

/-- Обратное (поточечное) неравенство: `‖ε(u)‖_F ≤ |∇u|`, поэтому
`strainNormSq Ω u ≤ gradNormSq Ω u`. -/
theorem strainNormSq_le_gradNormSq (Ω : Set X) (u : H1 Ω) :
    strainNormSq Ω u ≤ gradNormSq Ω u := by
  apply integral_mono_ae (integrable_strain_sq Ω u) (integrable_grad_sq Ω u)
  filter_upwards with x
  have h := strain_sq_sum_le_grad_sq_sum (fun i j => (u.val.2 j x) i)
  have h1 : ∑ i, ∑ j, (strain Ω u x i j) ^ 2
      = ∑ i, ∑ j, (((fun i j => (u.val.2 j x) i) i j +
          (fun i j => (u.val.2 j x) i) j i) / 2) ^ 2 := by
    simp only [strain]
  have h2 : ∑ i, ∑ j, ((fun i j => (u.val.2 j x) i) i j) ^ 2
      = ∑ i, ∑ k, (u.val.2 i x) k * (u.val.2 i x) k := by
    simp only [pow_two]
    rw [Finset.sum_comm]
  calc ∑ i, ∑ j, (strain Ω u x i j) ^ 2
      = ∑ i, ∑ j, (((fun i j => (u.val.2 j x) i) i j +
          (fun i j => (u.val.2 j x) i) j i) / 2) ^ 2 := h1
    _ ≤ ∑ i, ∑ j, ((fun i j => (u.val.2 j x) i) i j) ^ 2 := h
    _ = ∑ i, ∑ k, (u.val.2 i x) k * (u.val.2 i x) k := h2

/-- Следствие из первого неравенства Корна: если интегральное тождество
`‖∇u‖² + ‖div u‖² = 2‖ε(u)‖²` выполнено, то `‖∇u‖² ≤ 2‖ε(u)‖²`, поскольку
`‖div u‖² ≥ 0`. -/
theorem korn_inequality_of_identity (Ω : Set X) (u : H1 Ω)
    (h : gradNormSq Ω u + divNormSq Ω u = 2 * strainNormSq Ω u) :
    gradNormSq Ω u ≤ 2 * strainNormSq Ω u := by
  have hdiv : 0 ≤ divNormSq Ω u := by
    dsimp only [divNormSq]
    exact integral_nonneg fun x => sq_nonneg _
  linarith

end

end Tev.L01.Continuum.Calderon
