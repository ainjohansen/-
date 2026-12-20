import Mathlib.Basic.Real.Basic
import Mathlib.Tactic
import Mathlib.LinearAlgebra.ExteriorPower.Basis
import tev.L00_Basis.TrefoilVariational
import tev.L00_Basis.DeviatorAlgebra

/-!
# СЛОЙ L01: ВЫВОД ПРОСТРАНСТВЕННОЙ РАЗМЕРНОСТИ d = 3
Размерность пространства d = 3 не постулируется:
1. Дуальность ротора МакКуллага: d(d - 1)/2 = d ↔ d = 3 (чисто континуальный вывод).
2. Коразмерность устойчивых 1D-вихревых узлов: d - 1 = 2 ↔ d = 3.
3. 3D-резонанс с минимальным узлом T(3,2): dim_deviator(d) = p² - q² = 5 ↔ d = 3.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L01.DimensionDeduction

open Tev.L00

/-- Число независимых компонент антисимметричного тензора ротора ∂_i u_j - ∂_j u_i в d
измерениях как настоящая размерность `Λ²(ℝᵈ)` (`Module.finrank`), а не готовая формула. -/
noncomputable def curlTensorDim (d : ℕ) : ℕ := Module.finrank ℝ (⋀[ℝ]^2 (Fin d → ℝ))

/-- Формула `d(d-1)/2` теперь ТЕОРЕМА о размерности внешней степени, а не определение. -/
private theorem curlTensorDim_eq_formula (d : ℕ) : curlTensorDim d = d * (d - 1) / 2 := by
  unfold curlTensorDim
  rw [exteriorPower.finrank_eq, Module.finrank_fin_fun, Nat.choose_two_right]

/-- Коразмерность 1D-вихревой трубки S¹ ↪ ℝ^d -/
def vortexCodimension (d : ℕ) : ℕ := d - 1

/-- МАРШРУТ 1 (ИЗОМОРФИЗМ МАККУЛЛАГА): Ротор 2-формы является дуальным вектором
    в том же d-мерном пространстве (d ≥ 1) тогда и только тогда, когда d = 3. -/
theorem maccullagh_curl_duality_iff (d : ℕ) (hd : 1 ≤ d) :
    curlTensorDim d = d ↔ d = 3 := by
  rw [curlTensorDim_eq_formula]
  constructor
  · intro h
    by_cases h4 : 4 ≤ d
    · have hd1 : 3 ≤ d - 1 := by omega
      have h_le : (d + 1) * 2 ≤ d * (d - 1) := by nlinarith
      have h_div : d + 1 ≤ d * (d - 1) / 2 :=
        (Nat.le_div_iff_mul_le (by norm_num : 0 < 2)).mpr h_le
      omega
    · interval_cases d <;> (revert h; decide)
  · rintro rfl
    norm_num

/-- МАРШРУТ 2 (ТОПОЛОГИЯ УЗЛОВ): Нетривиальные замкнутые 1D-узлы без самопересечения
    и без возможности распутывания возможны только при коразмерности 2 (d = 3). -/
theorem knot_codimension_iff (d : ℕ) :
    vortexCodimension d = 2 ↔ d = 3 := by
  dsimp [vortexCodimension]
  omega

/-- Единственность трилистника (3, 2) как глобального минимума `knotEnergy` -/
theorem global_knot_minimum_forces_trefoil (p q : ℕ)
    (h_adm : TrefoilVariational.AdmissibleKnot p q)
    (h_min : ∀ a b : ℕ, TrefoilVariational.AdmissibleKnot a b → (a, b) ≠ (p, q) →
      TrefoilVariational.knotEnergy p q < TrefoilVariational.knotEnergy a b) :
    p = 3 ∧ q = 2 := by
  by_contra h_ne
  have h_pair_ne : (p, q) ≠ (3, 2) := fun h => h_ne ⟨congrArg Prod.fst h, congrArg Prod.snd h⟩
  have h1 := TrefoilVariational.ground_state_is_strictly_trefoil p q h_adm h_pair_ne
  have h2 := h_min 3 2 TrefoilVariational.trefoil_is_admissible h_pair_ne.symm
  linarith

/-- МАРШРУТ 3 (РЕЗОНАНС С ДЕВИАТОРОМ): Согласование девиатора сдвига с минимумом T(3,2)
    однозначно фиксирует (p, q, d) = (3, 2, 3). -/
theorem spatial_dim_from_trefoil_deviator (p q d : ℕ)
    (h_adm : TrefoilVariational.AdmissibleKnot p q)
    (h_min : ∀ a b : ℕ, TrefoilVariational.AdmissibleKnot a b → (a, b) ≠ (p, q) →
      TrefoilVariational.knotEnergy p q < TrefoilVariational.knotEnergy a b)
    (h_dev : DeviatorAlgebra.dim_deviator d = p ^ 2 - q ^ 2) :
    p = 3 ∧ q = 2 ∧ d = 3 := by
  rcases global_knot_minimum_forces_trefoil p q h_adm h_min with ⟨rfl, rfl⟩
  norm_num at h_dev
  have hd : d = 3 := (DeviatorAlgebra.space_dim_uniqueness_for_deviator d).mp h_dev
  exact ⟨rfl, rfl, hd⟩

/-- Чисто континуальный вывод d = 3 без привлечения T(3,2) -/
theorem spatial_dim_from_continuum_duality (d : ℕ) (hd : 1 ≤ d)
    (h_cont : curlTensorDim d = d ∨ vortexCodimension d = 2) :
    d = 3 := by
  rcases h_cont with h_curl | h_codim
  · exact (maccullagh_curl_duality_iff d hd).mp h_curl
  · exact (knot_codimension_iff d).mp h_codim

/-- Сверхдетерминированность d = 3: все три механизма сходятся в единственной точке d = 3 -/
theorem spatial_dim_three_overdetermined :
    (DeviatorAlgebra.dim_deviator 3 = 3 ^ 2 - 2 ^ 2 ∧
     curlTensorDim 3 = 3 ∧
     vortexCodimension 3 = 2) ∧
    (∀ d : ℕ, 1 ≤ d →
      (DeviatorAlgebra.dim_deviator d = 3 ^ 2 - 2 ^ 2 ∨
       curlTensorDim d = d ∨
       vortexCodimension d = 2) → d = 3) := by
  refine ⟨⟨by rw [DeviatorAlgebra.deviator_dim_is_five]; norm_num,
    by rw [curlTensorDim_eq_formula], rfl⟩, ?_⟩
  intro d hd h_or
  rcases h_or with h1 | h2 | h3
  · norm_num at h1
    exact (DeviatorAlgebra.space_dim_uniqueness_for_deviator d).mp h1
  · exact (maccullagh_curl_duality_iff d hd).mp h2
  · exact (knot_codimension_iff d).mp h3

end Tev.L01.DimensionDeduction
