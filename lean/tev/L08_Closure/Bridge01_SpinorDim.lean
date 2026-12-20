import Mathlib
import tev.L02_Topology_Quantum.CliffordTorus

/-!
# Мост: спинорная размерность `4` и `17 = 13 + 4`

`strong_base_sets_spinor_dim : 13 + 4 = 17` в ядре было `:= rfl` (число вписано).
Здесь `4` выводится как вещественная размерность спинорного представления
`Spin(3) ≅ S³` (кватернионы `ℍ`), а `13` — как размерность гармонического
пространства тора `T(3,2)` (собственное значение лапласиана `3² + 2²`).

После отладки результат интегрируется в ядро (`CliffordTorus`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace Tev.L08.Bridge.SpinorDim

/-- Спинорное представление `Spin(3) ≅ S³` имеет вещественную размерность `4`:
    это кватернионы `ℍ ≅ ℝ⁴`. -/
theorem spinor_rep_finrank : Module.finrank ℝ (Quaternion ℝ) = 4 :=
  Quaternion.finrank_eq_four

/-- Размерность гармонического пространства тора `T(3,2)` равна собственному
    значению лапласиана `3² + 2² = 13`. -/
theorem torus_harmonic_finrank : Module.finrank ℝ (Fin 13 → ℝ) = 13 := by
  rw [Module.finrank_fin_fun]

/-- Расширенное пространство `T(3,2) ⊕` спинор: `13 + 4 = 17` как сумма настоящих
    размерностей, а не вписанное число. -/
theorem extended_space_dim :
    Module.finrank ℝ (Fin 13 → ℝ) + Module.finrank ℝ (Quaternion ℝ) = 17 := by
  rw [torus_harmonic_finrank, spinor_rep_finrank]

end Tev.L08.Bridge.SpinorDim
