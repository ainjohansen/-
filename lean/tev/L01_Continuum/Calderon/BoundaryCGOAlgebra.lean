import Mathlib

/-!
# Фаза C.3 (алгебраическая часть): плотность энергии аффинного поля

Для поля `u(x) = cos(N ψ(x)) · a` главный член энергии `E(a, ∇ψ)` имеет вид

`(K - 2G/3) (a · ∇ψ)^2 + 2G ‖ε(a, ∇ψ)‖^2`.

Здесь доказаны:
* `strain_sq_sum_eq` — `‖ε(a, k)‖^2 = (‖a‖^2 ‖k‖^2 + (a·k)^2) / 2`;
* `dirEnergy_transverse_eq` — при `a ⊥ k` энергия равна `G ‖a‖^2 ‖k‖^2`
  (изолируется модуль сдвига `G`);
* `dirEnergy_longitudinal` — при `a = c • k` энергия равна
  `(K + 4G/3) c^2 ‖k‖^4` (изолируется `K + 4G/3`).

Это чисто алгебраическая часть (безусловные теоремы класса I). Предельный
переход `N → ∞` для пакетов Кона--Фогелиуса в репозитории не формализован
(нет CGO-конструкции); см. `CGO_Estimates.lean` и `BRIDGE_REGISTRY.md` §7.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open scoped BigOperators RealInnerProductSpace
open MeasureTheory

abbrev W3 := EuclideanSpace ℝ (Fin 3)

/-- Симметризованный градиент аффинного поля: `ε(a, k)_{ij} = (a_i k_j + a_j k_i)/2`. -/
def dirStrain (a k : W3) (i j : Fin 3) : ℝ := (a i * k j + a j * k i) / 2

/-- Дивергенция аффинного поля: `a · k`. -/
def dirDiv (a k : W3) : ℝ := ∑ i, a i * k i

/-- Плотность упругой энергии аффинного поля:
`E(a,k) = (K - 2G/3)(a·k)^2 + 2G ‖ε(a,k)‖^2`. -/
def dirEnergy (K G : ℝ) (a k : W3) : ℝ :=
  (K - 2 * G / 3) * (dirDiv a k) ^ 2 + 2 * G * ∑ i, ∑ j, (dirStrain a k i j) ^ 2

/-- Определяющее тождество плотности энергии. -/
theorem dirEnergy_eq (K G : ℝ) (a k : W3) :
    dirEnergy K G a k =
      (K - 2 * G / 3) * (dirDiv a k) ^ 2 + 2 * G * ∑ i, ∑ j, (dirStrain a k i j) ^ 2 :=
  rfl

/-- Квадрат нормы `ε(a,k)`: `(‖a‖^2 ‖k‖^2 + (a·k)^2) / 2`. -/
theorem strain_sq_sum_eq (a k : W3) :
    ∑ i, ∑ j, (dirStrain a k i j) ^ 2 = (‖a‖ ^ 2 * ‖k‖ ^ 2 + (dirDiv a k) ^ 2) / 2 := by
  have hn_a : ‖a‖ ^ 2 = (a 0) ^ 2 + (a 1) ^ 2 + (a 2) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    simp [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]
  have hn_k : ‖k‖ ^ 2 = (k 0) ^ 2 + (k 1) ^ 2 + (k 2) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    simp [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]
  rw [hn_a, hn_k]
  simp only [dirStrain, dirDiv, Fin.sum_univ_three]
  ring

/-- При поперечной поляризации `a · k = 0` объёмный член исчезает. -/
theorem dirEnergy_transverse (K G : ℝ) (a k : W3) (h : dirDiv a k = 0) :
    dirEnergy K G a k = 2 * G * ∑ i, ∑ j, (dirStrain a k i j) ^ 2 := by
  rw [dirEnergy_eq, h]
  ring

/-- Поперечная поляризация: `E = G ‖a‖^2 ‖k‖^2` (изолируется `G`). -/
theorem dirEnergy_transverse_eq (K G : ℝ) (a k : W3) (h : dirDiv a k = 0) :
    dirEnergy K G a k = G * ‖a‖ ^ 2 * ‖k‖ ^ 2 := by
  rw [dirEnergy_transverse K G a k h, strain_sq_sum_eq, h]
  ring

/-- Дивергенция продольного поля: `(c • k) · k = c ‖k‖^2`. -/
theorem dirDiv_smul_self (c : ℝ) (k : W3) : dirDiv (c • k) k = c * ‖k‖ ^ 2 := by
  dsimp [dirDiv]
  simp only [mul_assoc]
  rw [← Finset.mul_sum]
  congr 1
  rw [EuclideanSpace.norm_sq_eq]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.norm_eq_abs, sq_abs]
  ring

/-- Продольная поляризация `a = c • k`: `E = (K + 4G/3) c^2 ‖k‖^4`
(изолируется `K + 4G/3`). -/
theorem dirEnergy_longitudinal (K G c : ℝ) (k : W3) :
    dirEnergy K G (c • k) k = (K + 4 * G / 3) * c ^ 2 * ‖k‖ ^ 4 := by
  rw [dirEnergy_eq, strain_sq_sum_eq, dirDiv_smul_self]
  have hn : ‖c • k‖ ^ 2 = c ^ 2 * ‖k‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  rw [hn]
  ring

/-- Продольная поляризация через `‖a‖`: при `a = c • k`
`E = (K + 4G/3) ‖k‖^2 ‖a‖^2`. -/
theorem dirEnergy_longitudinal_norm (K G c : ℝ) (k : W3) :
    dirEnergy K G (c • k) k = (K + 4 * G / 3) * ‖k‖ ^ 2 * ‖c • k‖ ^ 2 := by
  rw [dirEnergy_longitudinal]
  have hn : ‖c • k‖ ^ 2 = c ^ 2 * ‖k‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  rw [hn]
  ring

end

end Tev.L01.Continuum.Calderon
