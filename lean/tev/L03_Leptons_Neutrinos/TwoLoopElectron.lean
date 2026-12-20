import Mathlib
import tev.L02_Topology_Quantum.CliffordTorus
import tev.L03_Leptons_Neutrinos.ChargedLeptons

/-!
# СЛОЙ L03: ДВУХПЕТЛЕВОЙ ОСТАТОК МАССЫ ЭЛЕКТРОНА И C₂-КОМБИНАЦИЯ 36/5

Остаток массы электрона `+19.8 эВ ≈ 7.18 (α/π)² m_e` сопоставляется с комбинацией
доказанных в ядре коэффициентов C₂:

* мюонный канал: `C₂^μ = 27/5` (`muon_secular_27_div_5_from_matrix`, `C2_coeff`);
* канал сферической оболочки: `C₂^shell = 9/10`
  (`neutron_shell_secular_9_div_10_from_matrix`, `neutron_shell_spectral_reduction`).

Арифметически `27/5 + 2·(9/10) = 36/5`, но множитель `2` перед оболочкой в ядре
не выведен, а формула `(p q)² / N_3D` для электрона (`p q = 1`) даёт `1/5`, не `36/5`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false

namespace Tev.L03.TwoLoopElectron

noncomputable section

open Tev.L03.ChargedLeptons

/-- C₂ мюонного канала --- значение ядра (`C2_coeff = 27/5`). -/
def C2_muon : ℚ := 27 / 5

/-- C₂ канала сферической оболочки --- значение ядра (`neutron_shell_spectral_reduction`). -/
def C2_shell : ℚ := 9 / 10

/-- Согласование с вещественным коэффициентом `C2_coeff` из `ChargedLeptons`. -/
theorem C2_muon_eq_coeff : (C2_muon : ℝ) = C2_coeff := by
  dsimp [C2_muon, C2_coeff]; norm_num

/-- `C2_shell` есть отношение `C2_muon / (3 · λ₁(S²))` при `λ₁(S²) = 2`:
    тот же спектральный механизм, что в `neutron_shell_spectral_reduction`. -/
theorem C2_shell_eq_muon_over_dipole_gap :
    C2_shell = C2_muon /
      ((3 : ℚ) * (Tev.L02.CliffordTorus.sphereLaplacianEigenvalue 1 : ℚ)) := by
  have h := (Tev.L02.CliffordTorus.neutron_shell_spectral_reduction).1
  dsimp [C2_shell, C2_muon]
  exact h.symm

/-- Арифметическое тождество: `C₂^μ + 2·C₂^shell = 36/5`. -/
theorem C2_muon_add_two_shell : C2_muon + 2 * C2_shell = 36 / 5 := by
  dsimp [C2_muon, C2_shell]; norm_num

/-- Одной оболочки недостаточно: `C₂^μ + C₂^shell = 63/10`. -/
theorem C2_muon_add_one_shell : C2_muon + C2_shell = 63 / 10 := by
  dsimp [C2_muon, C2_shell]; norm_num

theorem one_shell_ne_thirty_six_fifths : C2_muon + C2_shell ≠ 36 / 5 := by
  rw [C2_muon_add_one_shell]; norm_num

/-- Размерность пространства бесследовых симметричных тензоров: `d(d+1)/2 - 1`. -/
def deviatorDim (d : ℕ) : ℕ := d * (d + 1) / 2 - 1

theorem deviatorDim_three : deviatorDim 3 = 5 := by decide

/-- Формула `(p q)² / N_3D` на мюонных числах намотки `(3, 2)`: `36/5`. -/
theorem muon_pq_sq_over_N3D :
    (torusPhaseCells 2 : ℚ) ^ 2 / (deviatorDim 3 : ℚ) = 36 / 5 := by
  norm_num [deviatorDim, torusPhaseCells, turns_along, turns_across]

/-- Та же формула на электронных числах намотки `(1, 1)`: `1/5`, а не `36/5`. -/
theorem electron_pq_sq_over_N3D :
    (torusPhaseCells 1 : ℚ) ^ 2 / (deviatorDim 3 : ℚ) = 1 / 5 := by
  norm_num [deviatorDim, torusPhaseCells, turns_along, turns_across]

/-- Значит отождествление `36/5 = (p q)²/N_3D` неявно использует мюонные числа, не электронные. -/
theorem electron_pq_sq_ne_thirty_six_fifths :
    (torusPhaseCells 1 : ℚ) ^ 2 / (deviatorDim 3 : ℚ) ≠ 36 / 5 := by
  rw [electron_pq_sq_over_N3D]; norm_num

/-- Измеренное отношение остатка `19.8 эВ / ((α/π)² m_e) ≈ 7.18 = 359/50`. -/
def measuredTwoLoopRatio : ℚ := 359 / 50

theorem measuredTwoLoopRatio_real : (measuredTwoLoopRatio : ℝ) = 359 / 50 := by
  dsimp [measuredTwoLoopRatio]; norm_num

/-- Кандидат `36/5` превышает измеренное отношение на `1/50`. -/
theorem candidate_minus_measured : (36 / 5 : ℚ) - measuredTwoLoopRatio = 1 / 50 := by
  dsimp [measuredTwoLoopRatio]; norm_num

/-- Относительное расхождение `(36/5 - 359/50)/(359/50) = 1/359 ≈ 0.0028`. -/
theorem relative_gap :
    ((36 / 5 : ℚ) - measuredTwoLoopRatio) / measuredTwoLoopRatio = 1 / 359 := by
  dsimp [measuredTwoLoopRatio]; norm_num

/-- Точное разложение: при измеренном коэффициенте `359/50` кандидат `36/5` даёт
    ровно на `(1/50)(α/π)² m_e` больше. -/
theorem two_loop_remainder_split (α m_e R : ℝ)
    (hR : R = (359 / 50 : ℝ) * (α / Real.pi) ^ 2 * m_e) :
    (36 / 5 : ℝ) * (α / Real.pi) ^ 2 * m_e =
      R + (1 / 50 : ℝ) * (α / Real.pi) ^ 2 * m_e := by
  rw [hR]; ring

-- ============================================================================
-- 2. Электронный канал (1, 1) и неоднозначность комбинаций
-- ============================================================================

/-- Оболочечный канал электрона: амплитуда `p = 1`, удвоенная щель `2·5 = 10` дают `1/10`. -/
theorem electron_shell_pq_over_N3D :
    (torusPhaseCells 1 : ℚ) ^ 2 / (2 * deviatorDim 3 : ℚ) = 1 / 10 := by
  norm_num [deviatorDim, torusPhaseCells, turns_along, turns_across]

/-- Разные комбинации малых чисел ядра дают одно и то же `36/5`:
    `(d·N_rev)²/N_3D` и `N_spin·p²/N_3D`. Совпадение не выделяет одну «выводящую» формулу. -/
theorem thirty_six_fifths_multiple_readings :
    ((3 : ℚ) * 2) ^ 2 / 5 = 36 / 5 ∧ (4 : ℚ) * 3 ^ 2 / 5 = 36 / 5 := by
  constructor <;> norm_num

/-- Формула `(p q)²/N_3D` не совпадает с доказанным мюонным `C₂^μ = 27/5`
    (она даёт `36/5`), то есть это не та же величина, что выводит секулярный механизм. -/
theorem pq_sq_over_N3D_ne_C2_muon :
    (torusPhaseCells 2 : ℚ) ^ 2 / (deviatorDim 3 : ℚ) ≠ C2_muon := by
  rw [muon_pq_sq_over_N3D, C2_muon]; norm_num

/-- В том же секулярном механизме электронный канал (все координаты вектора связи
    не больше 1 по модулю, электронная амплитуда `p = 1`) при щели `≥ 5` даёт сдвиг
    `‖v‖²/щель ≤ 1`: `36/5` в нём невозможно. -/
theorem electron_channel_shift_le_one (v : Fin 5 → ℝ) (gap : ℝ)
    (hv : ∀ i, |v i| ≤ 1) (hgap : 5 ≤ gap) :
    Tev.L02.CliffordTorus.dotProduct v v / gap ≤ 1 := by
  have hnorm : Tev.L02.CliffordTorus.dotProduct v v ≤ 5 := by
    dsimp [Tev.L02.CliffordTorus.dotProduct]
    have hterm : ∀ i : Fin 5, v i * v i ≤ 1 := by
      intro i
      have h := hv i
      nlinarith [abs_nonneg (v i), sq_abs (v i)]
    calc ∑ i, v i * v i ≤ ∑ _i : Fin 5, (1 : ℝ) := Finset.sum_le_sum (fun i _ => hterm i)
      _ = 5 := by norm_num
  have hpos : 0 < gap := by linarith
  rw [div_le_one hpos]
  linarith

theorem electron_channel_shift_ne_thirty_six_fifths (v : Fin 5 → ℝ) (gap : ℝ)
    (hv : ∀ i, |v i| ≤ 1) (hgap : 5 ≤ gap) :
    Tev.L02.CliffordTorus.dotProduct v v / gap ≠ 36 / 5 := by
  have h := electron_channel_shift_le_one v gap hv hgap
  intro hcon
  rw [hcon] at h
  norm_num at h

-- ============================================================================
-- 3. δm_e/δθ: поворот по окружности Коидэ при фиксированной сумме масс
-- ============================================================================

/-- Массовая форма k-го поколения Коидэ: `m_k(θ) = μ²·r_k(θ)²`,
    `r_k(θ) = 1 + √2·cos(θ + 2πk/3)`. -/
def koideMassShape (μ : ℝ) (k : Fin 3) (θ : ℝ) : ℝ :=
  (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2

/-- Электронная массовая форма совпадает с квадратом ядровой амплитуды Лоде (k = 1). -/
theorem electron_shape_eq_amplitude (μ θ : ℝ) :
    koideMassShape μ 1 θ = (μ * Tev.L03.ChargedLeptons.Koide.koideElectronAmplitude θ) ^ 2 := by
  dsimp [koideMassShape, Tev.L03.ChargedLeptons.Koide.koideElectronAmplitude]
  norm_num

/-- Производная массовой формы по углу Лоде:
    `d/dθ m_k = −2μ²·r_k(θ)·√2·sin(θ + 2πk/3)`. -/
theorem koideMassShape_hasDerivAt (μ : ℝ) (k : Fin 3) (θ : ℝ) :
    HasDerivAt (fun t => koideMassShape μ k t)
      (-(2 * μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) *
        Real.sqrt 2 * Real.sin (θ + 2 * Real.pi * (k : ℝ) / 3))) θ := by
  have h1 : HasDerivAt (fun t : ℝ => t + 2 * Real.pi * (k : ℝ) / 3) 1 θ :=
    (hasDerivAt_id θ).add_const _
  have h2 : HasDerivAt (fun t : ℝ => Real.cos (t + 2 * Real.pi * (k : ℝ) / 3))
      (- Real.sin (θ + 2 * Real.pi * (k : ℝ) / 3)) θ := by
    simpa using h1.cos
  have h3 : HasDerivAt (fun t : ℝ => 1 + Real.sqrt 2 * Real.cos (t + 2 * Real.pi * (k : ℝ) / 3))
      (Real.sqrt 2 * - Real.sin (θ + 2 * Real.pi * (k : ℝ) / 3)) θ := by
    have h := (h2.const_mul (Real.sqrt 2)).const_add 1
    simpa using h
  have h4 := (h3.const_mul μ).pow 2
  have h4' : HasDerivAt
      (fun t : ℝ => (μ * (1 + Real.sqrt 2 * Real.cos (t + 2 * Real.pi * (k : ℝ) / 3))) ^ 2)
      (-(2 * μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) *
        Real.sqrt 2 * Real.sin (θ + 2 * Real.pi * (k : ℝ) / 3))) θ := by
    convert h4 using 1
    norm_num
    ring
  exact h4'

/-- Отношение сдвигов мюона и электрона при повороте по окружности Коидэ
    (общие множители сокращаются): `(dm_μ/dθ)/(dm_e/dθ) = (r₂·sin₂)/(r₁·sin₁)`.
    Численное значение при `θ = 2/9` равно `−18.7` (отчёт): фиксируя остаток
    электрона, поворот сдвигает мюон в 18.7 раза сильнее. -/
theorem muon_electron_shift_ratio (μ θ : ℝ) (hμ : μ ≠ 0)
    (hr : 1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3) ≠ 0)
    (hs : Real.sin (θ + 2 * Real.pi / 3) ≠ 0) :
    (-(2 * μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 4 * Real.pi / 3)) * Real.sqrt 2 *
        Real.sin (θ + 4 * Real.pi / 3))) /
      (-(2 * μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)) * Real.sqrt 2 *
        Real.sin (θ + 2 * Real.pi / 3))) =
      ((1 + Real.sqrt 2 * Real.cos (θ + 4 * Real.pi / 3)) * Real.sin (θ + 4 * Real.pi / 3)) /
      ((1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)) * Real.sin (θ + 2 * Real.pi / 3)) := by
  have h1 : (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)) *
      Real.sin (θ + 2 * Real.pi / 3) ≠ 0 := mul_ne_zero hr hs
  field_simp

-- ============================================================================
-- 4. Фальсификация мюонного канала
-- ============================================================================

/-- Если применить `36/5` к мюону вместо доказанного `27/5`, лишняя поправка
    равна `(9/5)(α/π)²`. -/
theorem muon_excess_is_nine_fifths (α : ℝ) :
    ((36 / 5 : ℝ) - 27 / 5) * (α / Real.pi) ^ 2 = (9 / 5 : ℝ) * (α / Real.pi) ^ 2 := by
  norm_num

/-- Численная граница: при `1/138 ≤ α ≤ 1/137` лишняя мюонная поправка
    `10⁶·(9/5)(α/π)²` лежит между 9 и 10 ppm (использованы `3.1415 < π < 3.1416`;
    `1/434` и `1/430` --- грубые границы для `α/π`). -/
theorem muon_excess_ppm_bounds (α : ℝ) (hα1 : 1 / 138 ≤ α) (hα2 : α ≤ 1 / 137) :
    9 < (9 / 5) * (α / Real.pi) ^ 2 * 10 ^ 6 ∧
      (9 / 5) * (α / Real.pi) ^ 2 * 10 ^ 6 < 10 := by
  have hp1 : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hp2 : Real.pi < (3.1416 : ℝ) := Real.pi_lt_d4
  have hp : 0 < Real.pi := Real.pi_pos
  have hαpos : 0 < α := lt_of_lt_of_le (by norm_num) hα1
  have hx_pos : 0 < α / Real.pi := div_pos hαpos hp
  have hx_lo : (1 : ℝ) / 434 < α / Real.pi := by
    rw [lt_div_iff₀ hp]
    have h1 : (1 / 434 : ℝ) * Real.pi < (1 / 434) * 3.1416 :=
      mul_lt_mul_of_pos_left hp2 (by norm_num)
    have h2 : (1 / 434 : ℝ) * 3.1416 < (1 / 138 : ℝ) := by norm_num
    linarith
  have hx_hi : α / Real.pi < (1 : ℝ) / 430 := by
    rw [div_lt_iff₀ hp]
    have h1 : (1 / 430 : ℝ) * 3.1415 < (1 / 430) * Real.pi :=
      mul_lt_mul_of_pos_left hp1 (by norm_num)
    have h2 : (1 / 137 : ℝ) < (1 / 430) * 3.1415 := by norm_num
    linarith
  have hsq_lo : (1 / 434 : ℝ) ^ 2 < (α / Real.pi) ^ 2 := by nlinarith
  have hsq_hi : (α / Real.pi) ^ 2 < (1 / 430 : ℝ) ^ 2 := by nlinarith
  constructor
  · have hmono : (9 / 5 : ℝ) * (1 / 434) ^ 2 * 10 ^ 6 <
        (9 / 5) * (α / Real.pi) ^ 2 * 10 ^ 6 := by
      have hc : (0 : ℝ) < (9 / 5) * 10 ^ 6 := by norm_num
      nlinarith
    have hnum : (9 : ℝ) < (9 / 5) * (1 / 434) ^ 2 * 10 ^ 6 := by norm_num
    linarith
  · have hmono : (9 / 5 : ℝ) * (α / Real.pi) ^ 2 * 10 ^ 6 <
        (9 / 5) * (1 / 430) ^ 2 * 10 ^ 6 := by
      have hc : (0 : ℝ) < (9 / 5) * 10 ^ 6 := by norm_num
      nlinarith
    have hnum : (9 / 5 : ℝ) * (1 / 430) ^ 2 * 10 ^ 6 < 10 := by norm_num
    linarith

-- ============================================================================
-- 5. Классификация свидетельства
-- ============================================================================

/-- Статус отождествления `36/5` с двухпетлевым остатком электрона: не выведено. -/
def twoLoop36_5Evidence : EvidenceClass := EvidenceClass.ansatzOrEffectiveClosure

theorem twoLoop36_5_not_derived : twoLoop36_5Evidence ≠ EvidenceClass.kernelDerived := by
  decide

end

end Tev.L03.TwoLoopElectron
