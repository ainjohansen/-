import Mathlib
import tev.L03_Leptons_Neutrinos.KoideUniversal
import Mathlib.Analysis.InnerProductSpace.Spectrum
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# КТП-мост: спектр масс → инвариант Коидэ

Масса в модели есть частота процесса (собственное значение оператора среды).
Блок «динамический КТП-мост» формализует то звено, которое выводимо строго:
если амплитуды `√m_k` образуют окружность Коидэ `μ(1+√2 cos(θ+2πk/3))`
(это результат фазового вращения вектора амплитуд в плоскости, ортогональной
`(1,1,1)`), то инвариант Коидэ `Q = 2/3` следует тождественно.
Оставшийся шаг моста (почему спектр гессиана эффективного действия лежит
на этой окружности) фиксируется как гипотеза, а не выводится.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace Tev.L08.QFTBridge

open Tev.L03.KoideUniversal

/-- Инвариант Коидэ из спектра масс. -/
noncomputable def koideQ (m : Fin 3 → ℝ) : ℝ :=
  (∑ k, m k) / (∑ k, Real.sqrt (m k)) ^ 2

/-- Если `√m_k = μ(1+√2 cos(θ+2πk/3))` неотрицательны, то `Q = 2/3`.
    Это ядро КТП-моста: спектр на окружности Коидэ даёт инвариант `2/3`. -/
theorem koideQ_of_amplitude (μ θ : ℝ) (hμ : μ ≠ 0)
    (hnonneg : ∀ k : Fin 3, 0 ≤ μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) :
    koideQ (fun k => (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2)
      = 2 / 3 := by
  have h := koide_2_div_3_universal μ θ hμ
  simp only at h
  unfold koideQ
  have hsum : (∑ k : Fin 3,
        Real.sqrt ((μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2))
      = ∑ k : Fin 3, μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) := by
    apply Finset.sum_congr rfl
    intro k _
    rw [Real.sqrt_sq (hnonneg k)]
  rw [hsum]
  exact h

open scoped RealInnerProductSpace in
/-- **Спектр масс из гессиана.** Если оператор масс `T` (гессиан эффективного действия
    в BPS-минимуме) симметричен, то у него есть вещественный спектр `μ : Fin 3 → ℝ`
    и ортонормированный базис собственных состояний (`b i`): `T (b i) = μ i • b i`.
    Это формализует «масса = собственное значение оператора массы» для трёх мод
    (основная + две возбуждённые) из спектральной теоремы Mathlib. -/
theorem exists_real_mass_spectrum
    (T : EuclideanSpace ℝ (Fin 3) →ₗ[ℝ] EuclideanSpace ℝ (Fin 3)) (hT : T.IsSymmetric) :
    ∃ μ : Fin 3 → ℝ, ∃ b : OrthonormalBasis (Fin 3) ℝ (EuclideanSpace ℝ (Fin 3)),
      ∀ i, T (b i) = μ i • b i := by
  have hn : Module.finrank ℝ (EuclideanSpace ℝ (Fin 3)) = 3 := by
    rw [finrank_euclideanSpace_fin]
  exact ⟨hT.eigenvalues hn, hT.eigenvectorBasis hn,
    fun i => (hT.hasEigenvector_eigenvectorBasis hn i).apply_eq_smul⟩

end Tev.L08.QFTBridge
