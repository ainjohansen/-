import Mathlib
import tev.L01_Continuum.ElasticityBoundary

/-!
# Фаза C.2b: тождество Алессандрини и монотонная единственность ТЭВ

Для двух наборов модулей `(K₁, G₁)`, `(K₂, G₂)` и двух полей `u₁, u₂ ∈ H¹(Ω)`
разность энергий раскрывается в интеграл от разности подынтегральных
выражений. Поскольку

`energy Ω K G u v = ∫_Ω [(K - 2G/3)(div u)(div v) + 2G ∑ᵢⱼ εᵢⱼ(u) εᵢⱼ(v)] dV`,

точная разность содержит объёмную поправку:

`energy Ω K₁ G₁ u₁ u₂ - energy Ω K₂ G₂ u₁ u₂ =
  ∫_Ω [(K₁ - K₂)(div u₁)(div u₂) + 2(G₁ - G₂)(∑ᵢⱼ εᵢⱼ(u₁) εᵢⱼ(u₂) - (div u₁)(div u₂)/3)] dV`.

Если поле `u₁` или `u₂` соленоидально (`div = 0`), поправка исчезает и
получается формула без члена `(div u₁)(div u₂)/3`
(`alessandrini_identity_of_div_eq_zero`). Это чисто интегральное тождество:
оно не требует слабой формулировки `DN` и доказывается как
`∫ A - ∫ B = ∫ (A - B)` с помощью `integral_sub` и поточечного `ring`.
Интегрируемость подынтегральных выражений энергии следует из `Admissible`
(коэффициенты непрерывны на компактном `closure Ω`, значит ограничены) и из
того, что `div u`, `εᵢⱼ(u)` являются конечными суммами `L²`-функций
(произведение двух `L²`-функций интегрируемо по неравенству Гёльдера).

Из тождества и монотонности `K₁ ≤ K₂`, `G₁ ≤ G₂` выводится энергетическое
неравенство `energy Ω K₁ G₁ u u ≤ energy Ω K₂ G₂ u u`, а равенство энергий
даёт нулевой интеграл от неотрицательной разности (девиаторная часть
deформации неотрицательна: `∑ᵢⱼ εᵢⱼ² - (tr ε)²/3 ≥ 0`). Финальный шаг —
вывод `K₁ = K₂` и `G₁ = G₂` из равенства `DN` для двух произвольных наборов
модулей принимает глобальную единственность `hM : MainClaim` явной гипотезой;
в этом репозитории `MainClaim` не доказан. Безусловный частный случай
`monotone_cavity_against_uniform_vacuum` (каверна против однородного вакуума)
доказан в `DirichletSolvability.lean`.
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

/-- Подынтегральное выражение энергии упругости в точке `x`. -/
def energyIntegrand (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω) (x : X) : ℝ :=
  (K0 x - 2 * G0 x / 3) * div Ω u x * div Ω v x +
    2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j

/-- Энергия есть интеграл от `energyIntegrand` (по определению). -/
theorem energy_eq_integral (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω) :
    energy Ω K0 G0 u v =
      ∫ x, energyIntegrand Ω K0 G0 u v x ∂(volume.restrict Ω) := rfl

/-- `k`-я координата `i`-й координатной производной лежит в `L²(Ω)`:
это композиция `Lp`-функции с непрерывным линейным функционалом
`EuclideanSpace.proj k`. -/
theorem memLp_component (Ω : Set X) (u : H1 Ω) (i k : Fin 3) :
    MemLp (fun x => (u.val.2 i x) k) 2 (volume.restrict Ω) := by
  exact (EuclideanSpace.proj (𝕜 := ℝ) k).comp_memLp (u.val.2 i)

/-- Дивергенция `div u = ∑ᵢ ∂ᵢuᵢ` лежит в `L²(Ω)`. -/
theorem memLp_div (Ω : Set X) (u : H1 Ω) :
    MemLp (div Ω u) 2 (volume.restrict Ω) :=
  memLp_finsetSum Finset.univ fun i _ => memLp_component Ω u i i

/-- Компонента деформации `εᵢⱼ(u) = (∂ⱼuᵢ + ∂ᵢuⱼ)/2` лежит в `L²(Ω)`. -/
theorem memLp_strain (Ω : Set X) (u : H1 Ω) (i j : Fin 3) :
    MemLp (fun x => strain Ω u x i j) 2 (volume.restrict Ω) := by
  have h := ((memLp_component Ω u j i).add (memLp_component Ω u i j)).const_mul
    (1 / 2 : ℝ)
  simpa only [strain, div_eq_mul_inv, one_mul, mul_comm, Pi.add_apply] using h

/-- Произведение дивергенций интегрируемо (произведение двух `L²`-функций). -/
theorem integrable_div_mul_div (Ω : Set X) (u v : H1 Ω) :
    Integrable (fun x => div Ω u x * div Ω v x) (volume.restrict Ω) :=
  (memLp_div Ω u).integrable_mul (memLp_div Ω v)

/-- Свёртка деформаций `∑ᵢⱼ εᵢⱼ(u) εᵢⱼ(v)` интегрируема. -/
theorem integrable_strain_mul_strain (Ω : Set X) (u v : H1 Ω) :
    Integrable (fun x => ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j)
      (volume.restrict Ω) :=
  integrable_finsetSum Finset.univ fun i _ =>
    integrable_finsetSum Finset.univ fun j _ =>
      (memLp_strain Ω u i j).integrable_mul (memLp_strain Ω v i j)

/-- `SmoothUpTo` даёт непрерывность коэффициентов на `closure Ω`. -/
theorem continuousOn_of_admissible (Ω : Set X) {K G : X → ℝ}
    (h : Admissible Ω K G) :
    ContinuousOn K (closure Ω) ∧ ContinuousOn G (closure Ω) := by
  obtain ⟨⟨U, hU, hUc, hKU⟩, ⟨W, hW, hWc, hGW⟩, -⟩ := h
  exact ⟨hKU.continuousOn.mono hUc, hGW.continuousOn.mono hWc⟩

/-- Допустимые модули ограничены на ограниченной области: `closure Ω` компактен,
а коэффициенты непрерывны на нём. -/
theorem exists_bound_of_admissible (Ω : Set X) (hΩ : Domain Ω) {K G : X → ℝ}
    (h : Admissible Ω K G) : ∃ C, ∀ x ∈ Ω, |K x| ≤ C ∧ |G x| ≤ C := by
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω h
  obtain ⟨CK, hCK⟩ := hΩ.2.2.1.isCompact_closure.exists_bound_of_continuousOn hKc
  obtain ⟨CG, hCG⟩ := hΩ.2.2.1.isCompact_closure.exists_bound_of_continuousOn hGc
  refine ⟨max CK CG, fun x hx => ⟨?_, ?_⟩⟩
  · have h1 : ‖K x‖ ≤ CK := hCK x (subset_closure hx)
    rw [Real.norm_eq_abs] at h1
    exact h1.trans (le_max_left _ _)
  · have h1 : ‖G x‖ ≤ CG := hCG x (subset_closure hx)
    rw [Real.norm_eq_abs] at h1
    exact h1.trans (le_max_right _ _)

/-- Подынтегральное выражение энергии интегрируемо при допустимых модулях. -/
theorem integrable_energyIntegrand (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hK : ContinuousOn K (closure Ω)) (hG : ContinuousOn G (closure Ω)) (u v : H1 Ω) :
    Integrable (energyIntegrand Ω K G u v) (volume.restrict Ω) := by
  obtain ⟨CK, hCK⟩ := hΩ.2.2.1.isCompact_closure.exists_bound_of_continuousOn hK
  obtain ⟨CG, hCG⟩ := hΩ.2.2.1.isCompact_closure.exists_bound_of_continuousOn hG
  have hKmeas : AEStronglyMeasurable K (volume.restrict Ω) :=
    (hK.mono subset_closure).aestronglyMeasurable hΩ.1.measurableSet
  have hGmeas : AEStronglyMeasurable G (volume.restrict Ω) :=
    (hG.mono subset_closure).aestronglyMeasurable hΩ.1.measurableSet
  have hmem : ∀ᵐ x ∂(volume.restrict Ω), x ∈ Ω := ae_restrict_mem hΩ.1.measurableSet
  set C := max CK CG with hCdef
  have hKle : ∀ x ∈ Ω, |K x| ≤ C := by
    intro x hx
    have h1 : ‖K x‖ ≤ CK := hCK x (subset_closure hx)
    rw [Real.norm_eq_abs] at h1
    exact h1.trans (le_max_left _ _)
  have hGle : ∀ x ∈ Ω, |G x| ≤ C := by
    intro x hx
    have h1 : ‖G x‖ ≤ CG := hCG x (subset_closure hx)
    rw [Real.norm_eq_abs] at h1
    exact h1.trans (le_max_right _ _)
  have hcoefK : AEStronglyMeasurable (fun x => K x - 2 * G x / 3)
      (volume.restrict Ω) := by
    have h := hKmeas.sub (hGmeas.const_mul (2 / 3 : ℝ))
    convert h using 1
    ext x
    simp only [Pi.sub_apply]
    ring
  have hboundK : ∀ᵐ x ∂(volume.restrict Ω), ‖K x - 2 * G x / 3‖ ≤ 5 * C / 3 := by
    filter_upwards [hmem] with x hx
    have h1 := hKle x hx
    have h2 := hGle x hx
    rw [Real.norm_eq_abs]
    have h4 : |K x - 2 * G x / 3| ≤ |K x| + |2 * G x / 3| := abs_sub _ _
    have h5 : |2 * G x / 3| = 2 / 3 * |G x| := by
      rw [abs_div, abs_mul, abs_of_pos (show (0 : ℝ) < 3 by norm_num)]
      ring_nf
    rw [h5] at h4
    nlinarith
  have hcoefG : AEStronglyMeasurable (fun x => 2 * G x) (volume.restrict Ω) :=
    hGmeas.const_mul 2
  have hboundG : ∀ᵐ x ∂(volume.restrict Ω), ‖2 * G x‖ ≤ 2 * C := by
    filter_upwards [hmem] with x hx
    rw [Real.norm_eq_abs, abs_mul]
    have h2 := hGle x hx
    have : |(2 : ℝ)| = 2 := by norm_num
    rw [this]
    nlinarith
  have h1 : Integrable (fun x => (K x - 2 * G x / 3) * (div Ω u x * div Ω v x))
      (volume.restrict Ω) :=
    (integrable_div_mul_div Ω u v).bdd_mul hcoefK hboundK
  have h2 : Integrable
      (fun x => (2 * G x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j))
      (volume.restrict Ω) :=
    (integrable_strain_mul_strain Ω u v).bdd_mul hcoefG hboundG
  have h12 := h1.add h2
  convert h12 using 1
  ext x
  simp only [energyIntegrand, Pi.add_apply]
  ring

/-- **Тождество Алессандрини** (точная форма для энергии `(K, G)`):
разность энергий двух наборов модулей на паре полей равна интегралу от
разности подынтегральных выражений, включая объёмную поправку
`-(2/3)(G₁ - G₂)(div u₁)(div u₂)`. -/
theorem alessandrini_identity (Ω : Set X) (hΩ : Domain Ω) (K1 G1 K2 G2 : X → ℝ)
    (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2) (u1 u2 : H1 Ω) :
    energy Ω K1 G1 u1 u2 - energy Ω K2 G2 u1 u2 =
      ∫ x, ((K1 x - K2 x) * div Ω u1 x * div Ω u2 x +
        2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u1 x i j * strain Ω u2 x i j -
          div Ω u1 x * div Ω u2 x / 3)) ∂(volume.restrict Ω) := by
  obtain ⟨hK1, hG1⟩ := continuousOn_of_admissible Ω h1
  obtain ⟨hK2, hG2⟩ := continuousOn_of_admissible Ω h2
  have hI1 := integrable_energyIntegrand Ω hΩ K1 G1 hK1 hG1 u1 u2
  have hI2 := integrable_energyIntegrand Ω hΩ K2 G2 hK2 hG2 u1 u2
  rw [energy_eq_integral, energy_eq_integral, ← integral_sub hI1 hI2]
  congr 1
  ext x
  simp only [energyIntegrand]
  ring

/-- Форма тождества Алессандрини из постановки задачи: если `u₁` (или `u₂`)
соленоидально, объёмная поправка исчезает и разность энергий равна
`∫ [(K₁ - K₂)(div u₁)(div u₂) + 2(G₁ - G₂) ∑ᵢⱼ εᵢⱼ(u₁)εᵢⱼ(u₂)] dV`. -/
theorem alessandrini_identity_of_div_eq_zero (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (u1 u2 : H1 Ω) (hdiv : ∀ x, div Ω u1 x = 0) :
    energy Ω K1 G1 u1 u2 - energy Ω K2 G2 u1 u2 =
      ∫ x, ((K1 x - K2 x) * div Ω u1 x * div Ω u2 x +
        2 * (G1 x - G2 x) * ∑ i, ∑ j, strain Ω u1 x i j * strain Ω u2 x i j)
        ∂(volume.restrict Ω) := by
  rw [alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u1 u2]
  congr 1
  ext x
  rw [hdiv x]
  ring

/-- Девиаторная часть деформации неотрицательна:
`∑ᵢⱼ aᵢⱼ² - (∑ᵢ aᵢᵢ)²/3 = ∑ᵢⱼ (aᵢⱼ - (1/3)(tr a)δᵢⱼ)² ≥ 0`. -/
theorem deviatoric_sq_nonneg (a : Fin 3 → Fin 3 → ℝ) :
    0 ≤ ∑ i, ∑ j, (a i j) ^ 2 - (∑ i, a i i) ^ 2 / 3 := by
  have h : ∑ i, ∑ j, (a i j) ^ 2 - (∑ i, a i i) ^ 2 / 3
      = ∑ i, ∑ j, (a i j - (1 / 3) * (∑ k, a k k) * if i = j then 1 else 0) ^ 2 := by
    simp only [Fin.sum_univ_three]
    norm_num [Fin.ext_iff]
    ring
  rw [h]
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _

/-- Дивергенция есть след деформации: `div u = ∑ᵢ εᵢᵢ(u)`. -/
theorem div_eq_sum_strain (Ω : Set X) (u : H1 Ω) (x : X) :
    div Ω u x = ∑ i, strain Ω u x i i := by
  simp only [div, strain]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **Энергетическое неравенство монотонности**: если `K₁ ≤ K₂` и `G₁ ≤ G₂`
на `Ω`, то энергия на одном и том же поле не больше для большего набора
модулей. -/
theorem energy_le_of_monotone (Ω : Set X) (hΩ : Domain Ω) (K1 G1 K2 G2 : X → ℝ)
    (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (hK : ∀ x ∈ Ω, K1 x ≤ K2 x) (hG : ∀ x ∈ Ω, G1 x ≤ G2 x) (u : H1 Ω) :
    energy Ω K1 G1 u u ≤ energy Ω K2 G2 u u := by
  have hid := alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u u
  have hle : energy Ω K1 G1 u u - energy Ω K2 G2 u u ≤ 0 := by
    rw [hid]
    apply integral_nonpos_of_ae
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
    simp only [Pi.zero_apply]
    have hKx : K1 x - K2 x ≤ 0 := by linarith [hK x hx]
    have hGx : G1 x - G2 x ≤ 0 := by linarith [hG x hx]
    have hd : 0 ≤ (div Ω u x) ^ 2 := sq_nonneg _
    have hdev : 0 ≤ ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
        div Ω u x * div Ω u x / 3 := by
      have htr : div Ω u x = ∑ i, strain Ω u x i i := div_eq_sum_strain Ω u x
      have h2 := deviatoric_sq_nonneg (fun i j => strain Ω u x i j)
      have hsq : ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
          = ∑ i, ∑ j, (strain Ω u x i j) ^ 2 := by
        simp only [pow_two]
      rw [hsq, htr]
      simpa only [pow_two] using h2
    have hsplit : (K1 x - K2 x) * div Ω u x * div Ω u x +
        2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
          div Ω u x * div Ω u x / 3)
        = (K1 x - K2 x) * (div Ω u x) ^ 2 +
          2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
            div Ω u x * div Ω u x / 3) := by
      simp only [pow_two]
      ring
    rw [hsplit]
    have h1' : (K1 x - K2 x) * (div Ω u x) ^ 2 ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg hKx hd
    have h2' : 2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
        div Ω u x * div Ω u x / 3) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by linarith) hdev
    linarith
  linarith

/-- Если вдобавок энергии на поле `u` совпадают, то интеграл от
неотрицательной разности
`(K₂ - K₁)(div u)² + 2(G₂ - G₁)(‖ε(u)‖² - (div u)²/3)` равен нулю. -/
theorem energy_gap_integral_eq_zero (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (u : H1 Ω) (hE : energy Ω K1 G1 u u = energy Ω K2 G2 u u) :
    ∫ x, ((K2 x - K1 x) * (div Ω u x) ^ 2 +
        2 * (G2 x - G1 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
          div Ω u x * div Ω u x / 3))
      ∂(volume.restrict Ω) = 0 := by
  have hid := alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u u
  have hF : ∫ x, ((K1 x - K2 x) * div Ω u x * div Ω u x +
      2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
        div Ω u x * div Ω u x / 3))
      ∂(volume.restrict Ω) = 0 := by
    rw [← hid, hE, sub_self]
  calc ∫ x, ((K2 x - K1 x) * (div Ω u x) ^ 2 +
        2 * (G2 x - G1 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
          div Ω u x * div Ω u x / 3))
        ∂(volume.restrict Ω)
      = ∫ x, -((K1 x - K2 x) * div Ω u x * div Ω u x +
          2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
            div Ω u x * div Ω u x / 3))
          ∂(volume.restrict Ω) := by
        congr 1
        ext x
        simp only [pow_two]
        ring
    _ = -(∫ x, ((K1 x - K2 x) * div Ω u x * div Ω u x +
          2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j -
            div Ω u x * div Ω u x / 3))
          ∂(volume.restrict Ω)) := integral_neg _
    _ = 0 := by rw [hF, neg_zero]

/-- **Монотонная единственность ТЭВ**: если `G₁ ≤ G₂` и `K₁ ≤ K₂` поточечно,
а операторы Дирихле–Неймана совпадают, то `K₁ = K₂` и `G₁ = G₂` на `Ω`.

Условная теорема: следует из глобальной единственности `MainClaim` (которая
в этом репозитории не доказана) и принимает её явной гипотезой `hM`.
Содержательная энергетическая часть доказана: `energy_le_of_monotone`,
`energy_gap_integral_eq_zero`. Безусловная версия для каверны относительно
однородного вакуума находится в `DirichletSolvability.lean`
(`monotone_cavity_against_uniform_vacuum`).
-/
theorem conditional_monotone_cavity_uniqueness (hM : MainClaim) (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (_hK : ∀ x ∈ Ω, K1 x ≤ K2 x) (_hG : ∀ x ∈ Ω, G1 x ≤ G2 x)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2) :
    (∀ x ∈ Ω, K1 x = K2 x) ∧ (∀ x ∈ Ω, G1 x = G2 x) :=
  hM Ω hΩ K1 G1 K2 G2 h1 h2 hDN

end

end Tev.L01.Continuum.Calderon
