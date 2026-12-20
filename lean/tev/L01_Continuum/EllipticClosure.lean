import Mathlib
import tev.L01_Continuum.ElasticityBoundary

/-!
# Задание 5: существование и единственность слабого решения

Абстрактная формулировка задачи Дирихле для эллиптического оператора в
слабом виде на замкнутом подпространстве `H₀¹(Ω)` (моделируемом произвольным
полным вещественным гильбертовым пространством `V`):

  найти `u ∈ V` такое, что `B u v = f v` для всех пробных `v ∈ V`,

где `B` — непрерывная билинейная форма, удовлетворяющая неравенству
коэрцитивности (эллиптичность/Корн), а `f` — непрерывный линейный функционал.

Доказательство опирается на теорему Лакса–Мильграма
(`IsCoercive.range_eq_top`, `IsCoercive.ker_eq_bot`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.EllipticWeak

open InnerProductSpace
open scoped RealInnerProductSpace

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [CompleteSpace V]

/-- Слабое решение задачи Дирихле: удовлетворяет вариационному уравнению
для всех пробных функций. -/
def WeakSolution (B : V →L[ℝ] V →L[ℝ] ℝ) (f : V →L[ℝ] ℝ) (u : V) : Prop :=
  ∀ v : V, B u v = f v

/-- **Теорема Лакса–Мильграма (слабая форма).** Для непрерывной коэрцитивной
билинейной формулы `B` и любого непрерывного линейного `f` существует
единственное слабое решение. -/
theorem weakSolution_exists_unique
    (B : V →L[ℝ] V →L[ℝ] ℝ) (hB : IsCoercive B) (f : V →L[ℝ] ℝ) :
    ∃! u : V, WeakSolution B f u := by
  set T : V →L[ℝ] V := InnerProductSpace.continuousLinearMapOfBilin B with hT
  have hTapp : ∀ v w, ⟪T v, w⟫_ℝ = B v w := fun v w =>
    InnerProductSpace.continuousLinearMapOfBilin_apply B v w
  obtain ⟨g, rfl⟩ : ∃ g, f = InnerProductSpace.toDual ℝ V g :=
    ⟨(InnerProductSpace.toDual ℝ V).symm f, by rw [LinearIsometryEquiv.apply_symm_apply]⟩
  have hrange : T.range = ⊤ := hB.range_eq_top
  have hg : g ∈ T.range := by rw [hrange]; trivial
  obtain ⟨u, hu⟩ := hg
  have huT : T u = g := hu
  refine ⟨u, ?_, ?_⟩
  · intro v
    show B u v = ((InnerProductSpace.toDual ℝ V) g) v
    calc B u v = ⟪T u, v⟫_ℝ := (hTapp u v).symm
      _ = ⟪g, v⟫_ℝ := by rw [huT]
      _ = ((InnerProductSpace.toDual ℝ V) g) v := rfl
  · intro u' hu'
    have hu'g : T u' = g := by
      apply ext_inner_right ℝ
      intro v
      rw [hTapp]
      exact (hu' v).trans (InnerProductSpace.toDual_apply_apply)
    have h0 : T (u - u') = 0 := by rw [map_sub, huT, hu'g, sub_self]
    have hker : u - u' ∈ T.ker := h0
    rw [hB.ker_eq_bot] at hker
    exact (sub_eq_zero.mp (by simpa using hker)).symm

/-- Решение Дирихле как выбранное слабое решение (без заглушки
`if h : ∃ u ... else f.out`). -/
noncomputable def dirichletSolution
    (B : V →L[ℝ] V →L[ℝ] ℝ) (hB : IsCoercive B) (f : V →L[ℝ] ℝ) : V :=
  (weakSolution_exists_unique B hB f).exists.choose

/-- Выбранное решение действительно решает вариационное уравнение. -/
theorem dirichletSolution_spec
    (B : V →L[ℝ] V →L[ℝ] ℝ) (hB : IsCoercive B) (f : V →L[ℝ] ℝ) :
    WeakSolution B f (dirichletSolution B hB f) :=
  (weakSolution_exists_unique B hB f).exists.choose_spec

/-- Единственность решения Дирихле. -/
theorem dirichletSolution_unique
    (B : V →L[ℝ] V →L[ℝ] ℝ) (hB : IsCoercive B) (f : V →L[ℝ] ℝ)
    {u : V} (hu : WeakSolution B f u) : u = dirichletSolution B hB f :=
  (weakSolution_exists_unique B hB f).unique hu (dirichletSolution_spec B hB f)

/-- Корректность (устойчивость) слабого решения: при коэрцитивности решение
непрерывно зависит от данных `f` — существует `C > 0` с `‖u‖ ≤ C ‖f‖`. -/
theorem dirichletSolution_norm_bound
    (B : V →L[ℝ] V →L[ℝ] ℝ) (hB : IsCoercive B) :
    ∃ C, 0 < C ∧ ∀ f : V →L[ℝ] ℝ, ‖dirichletSolution B hB f‖ ≤ C * ‖f‖ := by
  have hBkeep : IsCoercive B := hB
  obtain ⟨C, hCpos, hC⟩ := hB
  refine ⟨C⁻¹, inv_pos.mpr hCpos, fun f => ?_⟩
  let u := dirichletSolution B hBkeep f
  have hu : ∀ v, B u v = f v := dirichletSolution_spec B hBkeep f
  have h1 : C * ‖u‖ * ‖u‖ ≤ f u := by rw [← hu u]; exact hC u
  have h2 : f u ≤ ‖f‖ * ‖u‖ := by
    have := ContinuousLinearMap.le_opNorm f u
    rw [Real.norm_eq_abs] at this
    exact (le_abs_self _).trans this
  have h3 : C * ‖u‖ * ‖u‖ ≤ ‖f‖ * ‖u‖ := le_trans h1 h2
  rcases eq_or_lt_of_le (norm_nonneg u) with h | h
  · rw [← h]; exact mul_nonneg (le_of_lt (inv_pos.mpr hCpos)) (norm_nonneg f)
  · have h4 : C * ‖u‖ ≤ ‖f‖ := le_of_mul_le_mul_right h3 h
    calc ‖u‖ = C⁻¹ * (C * ‖u‖) := by field_simp
      _ ≤ C⁻¹ * ‖f‖ := by gcongr

end Tev.L01.Continuum.EllipticWeak
