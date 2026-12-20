import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.ComplexAlessandrini
import tev.L01_Continuum.Calderon.CGO_Estimates
import tev.L01_Continuum.Calderon.TorusScalarCGO
import tev.L01_Continuum.Calderon.LameCoupledSystem

/-!
# Шаг 4D-3: линеаризованная глобальная единственность Кальдерона в однородном вакууме

Этот файл доказывает инъективность первой вариации (производной Фреше) оператора
Дирихле--Неймана в постоянном фоне `(K₀, G₀)`: если возмущения `(δK, δG)`
дают нулевую линеаризованную форму Алессандрини на всех комплексных слабых
решениях однородного вакуума, то `δK = 0` и `δG = 0`.

## Структура

* `divC`, `strainC` — комплексные дивергенция и деформация поля `H1C Ω`,
  определённые покомпонентно через вещественные `div` и `strain`;
* `linearizedAlessandrini` — линеаризованная форма Алессандрини и её
  согласование с `complexAlessandriniIntegrand` при `δK = K₁ - K₂`,
  `δG = G₁ - G₂`;
* поперечная проба: пара изотропных CGO-векторов `ζ₁ + ζ₂ = I k` и вектор
  `a ⟂ ζ₁, ζ₂` дают `∫_Ω δG · exp (I k·x) = 0` для всех `k ≠ 0`;
* продольная проба Папковича--Нейбера с `a = conj ζ` даёт `∫_Ω δK · exp (I k·x) = 0`;
* инъективность преобразования Фурье (`scalar_cgo_uniqueness`) завершает
  восстановление `δG = 0` и `δK = 0`.

Все интегралы берутся по `volume.restrict Ω`; поля `H1C Ω` сравниваются
почти всюду, поскольку `Lp`-классы определены почти всюду.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.setOption false
set_option linter.style.multiGoal false
set_option linter.style.haveILetI false
set_option maxHeartbeats 4000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ## 1. Комплексные дивергенция и деформация на `H1C Ω` -/

/-- Комплексная дивергенция: `divC u = div u.re + I · div u.im`. -/
def divC (Ω : Set X) (u : H1C Ω) (x : X) : ℂ :=
  (div Ω u.re x : ℂ) + Complex.I * (div Ω u.im x : ℂ)

/-- Комплексная деформация: `strainC u i j = strain u.re i j + I · strain u.im i j`. -/
def strainC (Ω : Set X) (u : H1C Ω) (x : X) (i j : Fin 3) : ℂ :=
  (strain Ω u.re x i j : ℂ) + Complex.I * (strain Ω u.im x i j : ℂ)

@[simp] lemma divC_re (Ω : Set X) (u : H1C Ω) (x : X) : (divC Ω u x).re = div Ω u.re x := by
  simp [divC]

@[simp] lemma divC_im (Ω : Set X) (u : H1C Ω) (x : X) : (divC Ω u x).im = div Ω u.im x := by
  simp [divC]

@[simp] lemma strainC_re (Ω : Set X) (u : H1C Ω) (x : X) (i j : Fin 3) :
    (strainC Ω u x i j).re = strain Ω u.re x i j := by
  simp [strainC]

@[simp] lemma strainC_im (Ω : Set X) (u : H1C Ω) (x : X) (i j : Fin 3) :
    (strainC Ω u x i j).im = strain Ω u.im x i j := by
  simp [strainC]

/-- Произведение комплексных дивергенций в вещественных координатах. -/
lemma divC_mul (Ω : Set X) (u v : H1C Ω) (x : X) :
    divC Ω u x * divC Ω v x =
      Complex.mk (div Ω u.re x * div Ω v.re x - div Ω u.im x * div Ω v.im x)
        (div Ω u.re x * div Ω v.im x + div Ω u.im x * div Ω v.re x) := by
  apply Complex.ext <;> simp [divC, Complex.mul_re, Complex.mul_im]

/-- Свёртка комплексных деформаций в вещественных координатах. -/
lemma strainC_contract (Ω : Set X) (u v : H1C Ω) (x : X) :
    ∑ i, ∑ j, strainC Ω u x i j * strainC Ω v x i j =
      Complex.mk
        ((∑ i, ∑ j, strain Ω u.re x i j * strain Ω v.re x i j)
          - (∑ i, ∑ j, strain Ω u.im x i j * strain Ω v.im x i j))
        ((∑ i, ∑ j, strain Ω u.re x i j * strain Ω v.im x i j)
          + (∑ i, ∑ j, strain Ω u.im x i j * strain Ω v.re x i j)) := by
  apply Complex.ext
  · calc (∑ i, ∑ j, strainC Ω u x i j * strainC Ω v x i j).re
        = ∑ i, ∑ j, (strainC Ω u x i j * strainC Ω v x i j).re := by simp
      _ = ∑ i, ∑ j, (strain Ω u.re x i j * strain Ω v.re x i j
            - strain Ω u.im x i j * strain Ω v.im x i j) := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro j _
          simp [strainC, Complex.mul_re]
      _ = (∑ i, ∑ j, strain Ω u.re x i j * strain Ω v.re x i j)
            - (∑ i, ∑ j, strain Ω u.im x i j * strain Ω v.im x i j) := by
          simp only [Finset.sum_sub_distrib]
  · calc (∑ i, ∑ j, strainC Ω u x i j * strainC Ω v x i j).im
        = ∑ i, ∑ j, (strainC Ω u x i j * strainC Ω v x i j).im := by simp
      _ = ∑ i, ∑ j, (strain Ω u.re x i j * strain Ω v.im x i j
            + strain Ω u.im x i j * strain Ω v.re x i j) := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro j _
          simp [strainC, Complex.mul_im]
      _ = (∑ i, ∑ j, strain Ω u.re x i j * strain Ω v.im x i j)
            + (∑ i, ∑ j, strain Ω u.im x i j * strain Ω v.re x i j) := by
          simp only [Finset.sum_add_distrib]

/-! ## 2. Линеаризованная форма Алессандрини -/

/-- Линеаризованная форма Алессандрини на `H1C Ω`:
`∫_Ω [(δK - 2δG/3) divC u divC v + 2δG ∑ᵢⱼ strainC u ᵢⱼ strainC v ᵢⱼ]`. -/
def linearizedAlessandrini (Ω : Set X) (δK δG : X → ℝ) (u v : H1C Ω) : ℂ :=
  ∫ x, ((δK x - 2 * δG x / 3) * divC Ω u x * divC Ω v x
    + 2 * δG x * ∑ i, ∑ j, strainC Ω u x i j * strainC Ω v x i j)
    ∂(volume.restrict Ω)

/-- Подынтегральное выражение линеаризованной формы Алессандрини. -/
def linearizedAlessandriniIntegrand (Ω : Set X) (δK δG : X → ℝ) (u v : H1C Ω)
    (x : X) : ℂ :=
  (δK x - 2 * δG x / 3) * divC Ω u x * divC Ω v x
    + 2 * δG x * ∑ i, ∑ j, strainC Ω u x i j * strainC Ω v x i j

lemma linearizedAlessandrini_eq_integral (Ω : Set X) (δK δG : X → ℝ) (u v : H1C Ω) :
    linearizedAlessandrini Ω δK δG u v =
      ∫ x, linearizedAlessandriniIntegrand Ω δK δG u v x ∂(volume.restrict Ω) := rfl

/-- Поточечное согласование: при `δK = K₁ - K₂`, `δG = G₁ - G₂`
подынтегральное выражение линеаризованной формы совпадает с
`complexAlessandriniIntegrand`. -/
lemma linearizedAlessandriniIntegrand_eq_complexAlessandriniIntegrand (Ω : Set X)
    (K1 G1 K2 G2 δK δG : X → ℝ) (hK : ∀ x, δK x = K1 x - K2 x)
    (hG : ∀ x, δG x = G1 x - G2 x) (u v : H1C Ω) (x : X) :
    linearizedAlessandriniIntegrand Ω δK δG u v x
      = complexAlessandriniIntegrand Ω K1 G1 K2 G2 u v x := by
  have h1 : (δK x - 2 * δG x / 3) * divC Ω u x * divC Ω v x
      = (δK x - 2 * δG x / 3) * (divC Ω u x * divC Ω v x) := by ring
  rw [linearizedAlessandriniIntegrand, h1, hK x, hG x, divC_mul, strainC_contract]
  simp only [complexAlessandriniIntegrand, alessandriniDefectIntegrand]
  push_cast
  apply Complex.ext <;> simp <;> ring

/-- **Согласование с комплексным тождеством Алессандрини**: при
`δK = K₁ - K₂` и `δG = G₁ - G₂` линеаризованная форма равна интегралу от
`complexAlessandriniIntegrand`. -/
theorem linearizedAlessandrini_eq_complexAlessandrini_of_sub (Ω : Set X)
    (K1 G1 K2 G2 δK δG : X → ℝ) (hK : ∀ x, δK x = K1 x - K2 x)
    (hG : ∀ x, δG x = G1 x - G2 x) (u v : H1C Ω) :
    linearizedAlessandrini Ω δK δG u v =
      ∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 u v x
        ∂(volume.restrict Ω) := by
  rw [linearizedAlessandrini_eq_integral]
  apply integral_congr_ae
  filter_upwards with x
  exact linearizedAlessandriniIntegrand_eq_complexAlessandriniIntegrand Ω K1 G1 K2 G2
    δK δG hK hG u v x

/-! ## 3. Почти всюду представления `divC`, `strainC` для CGO-волн -/

lemma div_toH1_ae (Ω : Set X) (f : X → V) (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcd : ContDiff ℝ (⊤ : ℕ∞) f) :
    div Ω (toH1 Ω f hf hd hcd) =ᵐ[volume.restrict Ω] divV f := by
  have h : ∀ i : Fin 3, (fun x => ((toH1 Ω f hf hd hcd).val.2 i x) i)
      =ᵐ[volume.restrict Ω] (fun x => (coordDeriv f i x) i) := by
    intro i
    have h1 : (toH1 Ω f hf hd hcd).val.2 i = (hd i).toLp (coordDeriv f i) := rfl
    rw [h1]
    filter_upwards [(hd i).coeFn_toLp] with x hx
    rw [hx]
  filter_upwards [Filter.eventually_all.mpr h] with x hx
  simp only [div, divV]
  exact Finset.sum_congr rfl fun i _ => hx i

lemma strain_toH1_ae (Ω : Set X) (f : X → V) (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcd : ContDiff ℝ (⊤ : ℕ∞) f) (i j : Fin 3) :
    (fun x => strain Ω (toH1 Ω f hf hd hcd) x i j)
      =ᵐ[volume.restrict Ω]
      fun x => ((coordDeriv f j x) i + (coordDeriv f i x) j) / 2 := by
  have h : ∀ i : Fin 3, (fun x => (toH1 Ω f hf hd hcd).val.2 i x)
      =ᵐ[volume.restrict Ω] coordDeriv f i := by
    intro i
    have h1 : (toH1 Ω f hf hd hcd).val.2 i = (hd i).toLp (coordDeriv f i) := rfl
    rw [h1]
    exact (hd i).coeFn_toLp
  filter_upwards [h i, h j] with x hi hj
  simp only [strain]
  rw [hi, hj]

/-- Комплексная дивергенция поперечной CGO-волны совпадает почти всюду с
`divVC` её гладкого представителя. -/
lemma divC_transverseH1C_ae (Ω : Set X) (hΩ : Domain Ω) (ζ a : C3) :
    divC Ω (transverseH1C Ω hΩ ζ a) =ᵐ[volume.restrict Ω] divVC (transverseC ζ a) := by
  have hre : div Ω (transverseH1C Ω hΩ ζ a).re
      =ᵐ[volume.restrict Ω] divV (toField Complex.reCLM (transverseC ζ a)) :=
    div_toH1_ae Ω (toField Complex.reCLM (transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (contDiff_toField _ _ (contDiff_transverseC ζ a))
  have him : div Ω (transverseH1C Ω hΩ ζ a).im
      =ᵐ[volume.restrict Ω] divV (toField Complex.imCLM (transverseC ζ a)) :=
    div_toH1_ae Ω (toField Complex.imCLM (transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (contDiff_toField _ _ (contDiff_transverseC ζ a))
  filter_upwards [hre, him] with x hxre hxim
  rw [divC, hxre, hxim, divV_toField _ _ x (contDiff_transverseC ζ a),
    divV_toField _ _ x (contDiff_transverseC ζ a)]
  simp only [Complex.reCLM_apply, Complex.imCLM_apply]
  have h := Complex.re_add_im (divVC (transverseC ζ a) x)
  rw [mul_comm] at h
  exact h

/-- Комплексная дивергенция волны Папковича--Нейбера совпадает почти всюду с
`divVC` её гладкого представителя. -/
lemma divC_papkovichH1C_ae (Ω : Set X) (hΩ : Domain Ω) (ζ a b : C3) :
    divC Ω (papkovichH1C Ω hΩ ζ a b) =ᵐ[volume.restrict Ω] divVC (papkovichC ζ a b) := by
  have hre : div Ω (papkovichH1C Ω hΩ ζ a b).re
      =ᵐ[volume.restrict Ω] divV (toField Complex.reCLM (papkovichC ζ a b)) :=
    div_toH1_ae Ω (toField Complex.reCLM (papkovichC ζ a b))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b) i)
      (contDiff_toField _ _ (contDiff_papkovichC ζ a b))
  have him : div Ω (papkovichH1C Ω hΩ ζ a b).im
      =ᵐ[volume.restrict Ω] divV (toField Complex.imCLM (papkovichC ζ a b)) :=
    div_toH1_ae Ω (toField Complex.imCLM (papkovichC ζ a b))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b) i)
      (contDiff_toField _ _ (contDiff_papkovichC ζ a b))
  filter_upwards [hre, him] with x hxre hxim
  rw [divC, hxre, hxim, divV_toField _ _ x (contDiff_papkovichC ζ a b),
    divV_toField _ _ x (contDiff_papkovichC ζ a b)]
  simp only [Complex.reCLM_apply, Complex.imCLM_apply]
  have h := Complex.re_add_im (divVC (papkovichC ζ a b) x)
  rw [mul_comm] at h
  exact h

/-- Сложение вещественной и мнимой частей: `↑z.re / 2 + I · ↑z.im / 2 = z / 2`. -/
lemma ofReal_div_two_add_I (z : ℂ) :
    (((z.re / 2 : ℝ)) : ℂ) + Complex.I * (((z.im / 2 : ℝ)) : ℂ) = z / 2 := by
  rw [show z / 2 = z * (1 / 2 : ℂ) by ring]
  apply Complex.ext <;> simp [div_eq_mul_inv]

/-- Комплексная деформация поперечной CGO-волны:
`strainC U x i j = expCGO ζ x · (ζᵢ aⱼ + ζⱼ aᵢ)/2` почти всюду. -/
lemma strainC_transverseH1C_ae (Ω : Set X) (hΩ : Domain Ω) (ζ a : C3) (i j : Fin 3) :
    (fun x => strainC Ω (transverseH1C Ω hΩ ζ a) x i j)
      =ᵐ[volume.restrict Ω] fun x => expCGO ζ x * (ζ i * a j + ζ j * a i) / 2 := by
  have hre : (fun x => strain Ω (transverseH1C Ω hΩ ζ a).re x i j)
      =ᵐ[volume.restrict Ω]
      fun x => ((coordDeriv (toField Complex.reCLM (transverseC ζ a)) j x) i
        + (coordDeriv (toField Complex.reCLM (transverseC ζ a)) i x) j) / 2 :=
    strain_toH1_ae Ω (toField Complex.reCLM (transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (contDiff_toField _ _ (contDiff_transverseC ζ a)) i j
  have him : (fun x => strain Ω (transverseH1C Ω hΩ ζ a).im x i j)
      =ᵐ[volume.restrict Ω]
      fun x => ((coordDeriv (toField Complex.imCLM (transverseC ζ a)) j x) i
        + (coordDeriv (toField Complex.imCLM (transverseC ζ a)) i x) j) / 2 :=
    strain_toH1_ae Ω (toField Complex.imCLM (transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (contDiff_toField _ _ (contDiff_transverseC ζ a)) i j
  have h1 : ∀ (φ : ℂ →L[ℝ] ℝ) (p q : Fin 3) (y : X),
      (coordDeriv (toField φ (transverseC ζ a)) q y) p
        = φ (expCGO ζ y * ζ q * a p) := by
    intro φ p q y
    rw [coordDeriv_toField _ _ y (contDiff_transverseC ζ a) q]
    have hfd : (WithLp.toLp 2 fun k => φ ((fderiv ℝ (transverseC ζ a) y) (coordVector q) k)).ofLp p
        = φ ((fderiv ℝ (transverseC ζ a) y) (coordVector q) p) := rfl
    rw [hfd]
    rw [← fderiv_coordC (transverseC ζ a) y
      ((contDiff_transverseC ζ a).differentiable (by simp)).differentiableAt p (coordVector q)]
    exact congrArg φ (fderiv_transverseC ζ a y p q)
  filter_upwards [hre, him] with x hxre hxim
  rw [strainC, hxre, hxim, h1 _ _ _ x, h1 _ _ _ x, h1 _ _ _ x, h1 _ _ _ x]
  simp only [Complex.reCLM_apply, Complex.imCLM_apply]
  have hz := ofReal_div_two_add_I (expCGO ζ x * ζ j * a i + expCGO ζ x * ζ i * a j)
  simp only [Complex.add_re, Complex.add_im] at hz
  rw [hz]
  congr 1
  ring

/-! ## 4. Явная пара CGO-векторов и поперечный вектор -/

/-- Векторное произведение в координатах `ℝ³`. -/
def cross3 (a b : Fin 3 → ℝ) : Fin 3 → ℝ :=
  ![a 1 * b 2 - a 2 * b 1, a 2 * b 0 - a 0 * b 2, a 0 * b 1 - a 1 * b 0]

lemma cross3_dot_left (a b : Fin 3 → ℝ) : ∑ i, cross3 a b i * a i = 0 := by
  simp [cross3, Fin.sum_univ_three]
  ring

lemma cross3_dot_right (a b : Fin 3 → ℝ) : ∑ i, cross3 a b i * b i = 0 := by
  simp [cross3, Fin.sum_univ_three]
  ring

/-- Тождество Лагранжа: `‖a × b‖² = ‖a‖² ‖b‖² - (a·b)²`. -/
lemma cross3_norm_sq (a b : Fin 3 → ℝ) :
    ∑ i, cross3 a b i ^ 2
      = (∑ i, a i ^ 2) * (∑ i, b i ^ 2) - (∑ i, a i * b i) ^ 2 := by
  simp [cross3, Fin.sum_univ_three]
  ring

/-- Норма в `V = ℝ³` через сумму квадратов координат. -/
lemma norm_sq_eq_sum_V (a : V) : ‖a‖ ^ 2 = ∑ i, a i ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.norm_eq_abs, sq_abs]

/-- Сумма квадратов координат ненулевого вектора положительна. -/
lemma sum_sq_pos_of_ne_zero (k : Fin 3 → ℝ) (hk : k ≠ 0) : 0 < ∑ i, k i ^ 2 := by
  have hnn : ∀ i ∈ Finset.univ, 0 ≤ k i ^ 2 := fun i _ => sq_nonneg _
  rcases lt_or_eq_of_le (Finset.sum_nonneg hnn) with h | h
  · exact h
  · exfalso
    apply hk
    funext i
    have h1 := Finset.single_le_sum hnn (Finset.mem_univ i)
    have h2 := hnn i (Finset.mem_univ i)
    have hi : k i ^ 2 = 0 := by linarith
    exact sq_eq_zero_iff.mp hi

/-- Сумма квадратов норм ненулевого комплексного вектора положительна. -/
lemma sum_norm_sq_pos (ζ : C3) (hζ : ζ ≠ 0) : 0 < ∑ i, ‖ζ i‖ ^ 2 := by
  have hnn : ∀ i ∈ Finset.univ, 0 ≤ ‖ζ i‖ ^ 2 := fun i _ => sq_nonneg _
  rcases lt_or_eq_of_le (Finset.sum_nonneg hnn) with h | h
  · exact h
  · exfalso
    apply hζ
    funext i
    have h1 := Finset.single_le_sum hnn (Finset.mem_univ i)
    have h2 := hnn i (Finset.mem_univ i)
    have hi : ‖ζ i‖ ^ 2 = 0 := by linarith
    exact norm_eq_zero.mp (sq_eq_zero_iff.mp hi)

/-- Скалярное произведение `cgoDot` аддитивно по второму аргументу. -/
lemma cgoDot_add_right (a ζ ξ : C3) : cgoDot a (ζ + ξ) = cgoDot a ζ + cgoDot a ξ := by
  simp only [cgoDot, Pi.add_apply, mul_add, Finset.sum_add_distrib]

/-- Скалярное произведение `cgoDot` аддитивно по первому аргументу. -/
lemma cgoDot_add_left (a b ζ : C3) : cgoDot (a + b) ζ = cgoDot a ζ + cgoDot b ζ := by
  simp only [cgoDot, Pi.add_apply, add_mul, Finset.sum_add_distrib]

/-- Постоянный множитель выносится из `cgoDot` по второму аргументу. -/
lemma cgoDot_const_mul_right (a : C3) (c : ℂ) (ζ : C3) :
    cgoDot a (fun i => c * ζ i) = c * cgoDot a ζ := by
  simp only [cgoDot, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Постоянный множитель выносится из `cgoDot` по первому аргументу. -/
lemma cgoDot_const_mul_left (c : ℂ) (ζ ξ : C3) :
    cgoDot (fun i => c * ζ i) ξ = c * cgoDot ζ ξ := by
  simp only [cgoDot, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- `cgoDot` на диагонали есть сумма квадратов координат. -/
lemma cgoDot_self (ζ : C3) : cgoDot ζ ζ = ∑ i, ζ i ^ 2 := by
  simp only [cgoDot]
  apply Finset.sum_congr rfl
  intro i _
  rw [sq]

/-- `cgoDot` двух вещественных векторов есть комплексная сумма произведений. -/
lemma cgoDot_ofReal_ofReal (a b : Fin 3 → ℝ) :
    cgoDot (fun i => (a i : ℂ)) (fun i => (b i : ℂ)) = ((∑ i, a i * b i : ℝ) : ℂ) := by
  simp only [cgoDot]
  push_cast
  rfl

/-- Данные Сильвестра--Ульмана для `k ≠ 0`: изотропные `ζ₁, ζ₂` с
`ζ₁ + ζ₂ = I k` и поперечный вектор `a` (`a ⟂ ζ₁, ζ₂`, `‖a‖² = ‖k‖²`). -/
theorem exists_cgo_data (k : Fin 3 → ℝ) (hk : k ≠ 0) :
    ∃ (a ζ₁ ζ₂ : C3),
      (∑ i, a i ^ 2 = ((∑ i, k i ^ 2 : ℝ) : ℂ)) ∧
      cgoDot a ζ₁ = 0 ∧ cgoDot a ζ₂ = 0 ∧
      IsotropicCGO ζ₁ ∧ IsotropicCGO ζ₂ ∧
      (∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ)) := by
  let k' : V := WithLp.toLp 2 k
  have hk' : k' ≠ 0 := by
    intro h
    apply hk
    have := congrArg WithLp.ofLp h
    simpa [k'] using this
  obtain ⟨η, hη_norm, hη_perp⟩ := exists_unit_perp k' hk'
  have hη_sq : ∑ i, η i ^ 2 = 1 := by
    rw [← norm_sq_eq_sum_V, hη_norm]
    norm_num
  have hηk : ∑ i, η i * k i = 0 := by
    simpa [k'] using hη_perp
  have hk_sq : ∑ i, k i ^ 2 = ‖k'‖ ^ 2 := by
    rw [norm_sq_eq_sum_V]
  let r : ℝ := ‖k'‖ / 2
  have hr_pos : 0 < r := by
    have h0 : 0 < ‖k'‖ := norm_pos_iff.mpr hk'
    dsimp [r]
    linarith
  have hr_sq : r ^ 2 = (∑ i, k i ^ 2) / 4 := by
    dsimp [r]
    rw [div_pow, hk_sq]
    norm_num
  have hcross_sq : ∑ i, cross3 (fun j => η j) k i ^ 2 = ∑ i, k i ^ 2 := by
    rw [cross3_norm_sq, hη_sq, hηk]
    ring
  have hcross_left : ∑ i, cross3 (fun j => η j) k i * η i = 0 := cross3_dot_left _ _
  have hcross_right : ∑ i, cross3 (fun j => η j) k i * k i = 0 := cross3_dot_right _ _
  have h1 : ∑ i, (r * η i) ^ 2 = r ^ 2 := by
    rw [show ∑ i, (r * η i) ^ 2 = r ^ 2 * ∑ i, η i ^ 2 by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring]
    rw [hη_sq, mul_one]
  have h2 : ∑ i, (k i / 2) ^ 2 = r ^ 2 := by
    rw [show ∑ i, (k i / 2) ^ 2 = (∑ i, k i ^ 2) / 4 by
      rw [Finset.sum_div]
      apply Finset.sum_congr rfl
      intro i _
      ring]
    rw [hr_sq]
  have h3 : ∑ i, (r * η i) * (k i / 2) = 0 := by
    rw [show ∑ i, (r * η i) * (k i / 2) = (r / 2) * ∑ i, η i * k i by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring]
    rw [hηk, mul_zero]
  have h3' : ∑ i, (-(r * η i)) * (k i / 2) = 0 := by
    rw [show ∑ i, (-(r * η i)) * (k i / 2) = -(∑ i, (r * η i) * (k i / 2)) by
      rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring]
    rw [h3, neg_zero]
  have h1' : ∑ i, (-(r * η i)) ^ 2 = r ^ 2 := by
    rw [show ∑ i, (-(r * η i)) ^ 2 = ∑ i, (r * η i) ^ 2 by
      apply Finset.sum_congr rfl
      intro i _
      ring]
    exact h1
  refine ⟨fun i => ((cross3 (fun j => η j) k i : ℝ) : ℂ),
    fun i => ((r * η i : ℝ) : ℂ) + Complex.I * ((k i / 2 : ℝ) : ℂ),
    fun i => (-(r * η i) : ℝ) + Complex.I * ((k i / 2 : ℝ) : ℂ),
    ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- сумма квадратов поперечного вектора
    rw [show ∑ i, (((cross3 (fun j => η j) k i : ℝ)) : ℂ) ^ 2
        = ((∑ i, cross3 (fun j => η j) k i ^ 2 : ℝ) : ℂ) by
      push_cast
      rfl]
    rw [hcross_sq]
  · -- a ⟂ ζ₁
    show cgoDot (fun i => ((cross3 (fun j => η j) k i : ℝ) : ℂ))
      (fun i => ((r * η i : ℝ) : ℂ) + Complex.I * ((k i / 2 : ℝ) : ℂ)) = 0
    have hsplit : (fun i => ((r * η i : ℝ) : ℂ) + Complex.I * ((k i / 2 : ℝ) : ℂ))
        = (fun i => ((r * η i : ℝ) : ℂ))
          + (fun i => Complex.I * ((k i / 2 : ℝ) : ℂ)) := rfl
    have hhalf : ∑ i, cross3 (fun j => η j) k i * (k i / 2) = 0 := by
      rw [show ∑ i, cross3 (fun j => η j) k i * (k i / 2)
          = (1 / 2) * ∑ i, cross3 (fun j => η j) k i * k i by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        ring]
      rw [hcross_right, mul_zero]
    have hrsum : ∑ i, cross3 (fun j => η j) k i * (r * η i)
        = r * ∑ i, cross3 (fun j => η j) k i * η i := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hsplit, cgoDot_add_right, cgoDot_const_mul_right, cgoDot_ofReal_ofReal,
      cgoDot_ofReal_ofReal, hrsum, hhalf, hcross_left]
    simp
  · -- a ⟂ ζ₂
    show cgoDot (fun i => ((cross3 (fun j => η j) k i : ℝ) : ℂ))
      (fun i => (-(r * η i) : ℝ) + Complex.I * ((k i / 2 : ℝ) : ℂ)) = 0
    have hsplit : (fun i => (-(r * η i) : ℝ) + Complex.I * ((k i / 2 : ℝ) : ℂ))
        = (fun i => ((-(r * η i) : ℝ) : ℂ))
          + (fun i => Complex.I * ((k i / 2 : ℝ) : ℂ)) := rfl
    have hhalf : ∑ i, cross3 (fun j => η j) k i * (k i / 2) = 0 := by
      rw [show ∑ i, cross3 (fun j => η j) k i * (k i / 2)
          = (1 / 2) * ∑ i, cross3 (fun j => η j) k i * k i by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        ring]
      rw [hcross_right, mul_zero]
    have hrsum : ∑ i, cross3 (fun j => η j) k i * (-(r * η i))
        = -(∑ i, cross3 (fun j => η j) k i * (r * η i)) := by
      rw [← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    have hrsum0 : ∑ i, cross3 (fun j => η j) k i * (r * η i) = 0 := by
      rw [show ∑ i, cross3 (fun j => η j) k i * (r * η i)
          = r * ∑ i, cross3 (fun j => η j) k i * η i by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        ring]
      rw [hcross_left, mul_zero]
    rw [hsplit, cgoDot_add_right, cgoDot_const_mul_right, cgoDot_ofReal_ofReal,
      cgoDot_ofReal_ofReal, hrsum, hrsum0, hhalf]
    simp
  · -- ζ₁ изотропен
    refine ⟨?_, ?_⟩
    · have h := sum_sq_add_I_mul (fun i => r * η i) (fun i => k i / 2)
      have hzero : ((∑ i, (r * η i) ^ 2) - (∑ i, (k i / 2) ^ 2) : ℝ) = 0 := by
        rw [h1, h2]
        ring
      rw [hzero, h3] at h
      simpa using h
    · intro hzero
      have hre : ∀ i, r * η i = 0 := by
        intro i
        have h0 : ((r * η i : ℝ) : ℂ) + Complex.I * ((k i / 2 : ℝ) : ℂ) = 0 := by
          have := congrFun hzero i
          simpa using this
        have h1 := congrArg Complex.re h0
        rw [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re,
          Complex.ofReal_im, mul_zero, sub_zero, Complex.zero_re] at h1
        linarith
      have hη0 : ∀ i, η i = 0 := by
        intro i
        rcases mul_eq_zero.mp (hre i) with h | h
        · exact absurd h (ne_of_gt hr_pos)
        · exact h
      have hcontra : (1 : ℝ) = 0 := by
        rw [← hη_sq]
        simp [hη0]
      norm_num at hcontra
  · -- ζ₂ изотропен
    refine ⟨?_, ?_⟩
    · have h := sum_sq_add_I_mul (fun i => -(r * η i)) (fun i => k i / 2)
      have hzero : ((∑ i, (-(r * η i)) ^ 2) - (∑ i, (k i / 2) ^ 2) : ℝ) = 0 := by
        rw [h1', h2]
        ring
      rw [hzero, h3'] at h
      simpa using h
    · intro hzero
      have hre : ∀ i, r * η i = 0 := by
        intro i
        have h0 : ((-(r * η i) : ℝ) : ℂ) + Complex.I * ((k i / 2 : ℝ) : ℂ) = 0 := by
          have := congrFun hzero i
          simpa using this
        have h1 := congrArg Complex.re h0
        rw [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re,
          Complex.ofReal_im, mul_zero, sub_zero, Complex.zero_re] at h1
        linarith
      have hη0 : ∀ i, η i = 0 := by
        intro i
        rcases mul_eq_zero.mp (hre i) with h | h
        · exact absurd h (ne_of_gt hr_pos)
        · exact h
      have hcontra : (1 : ℝ) = 0 := by
        rw [← hη_sq]
        simp [hη0]
      norm_num at hcontra
  · -- сумма ζ₁ + ζ₂ = I k
    intro i
    simp only
    push_cast
    ring

/-- Экспоненты складываются: `expCGO ζ · expCGO ξ = expCGO (ζ + ξ)`. -/
lemma expCGO_add (ζ ξ : C3) (x : X) :
    expCGO ζ x * expCGO ξ x = expCGO (ζ + ξ) x := by
  simp only [expCGO, Pi.add_apply]
  rw [← Complex.exp_add]
  congr 1
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- `expCGO (I k) = exp (I k·x)` — плоская волна. -/
lemma expCGO_I_mul_eq_cgoWaveMod (k : Fin 3 → ℝ) (x : X) :
    expCGO (fun i => Complex.I * (k i : ℂ)) x = cgoWaveMod k x := by
  simp only [expCGO, cgoWaveMod]
  congr 1
  rw [show ∑ i, Complex.I * (k i : ℂ) * (x i : ℂ)
      = Complex.I * ∑ i, (k i : ℂ) * (x i : ℂ) by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring]
  congr 1
  push_cast
  rfl

/-- Произведение экспонент пары `ζ₁ + ζ₂ = I k` есть плоская волна. -/
lemma expCGO_mul_eq_cgoWaveMod (k : Fin 3 → ℝ) (ζ₁ ζ₂ : C3)
    (hsum : ∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ)) (x : X) :
    expCGO ζ₁ x * expCGO ζ₂ x = cgoWaveMod k x := by
  rw [expCGO_add]
  have h : ζ₁ + ζ₂ = fun i => Complex.I * (k i : ℂ) := funext hsum
  rw [h, expCGO_I_mul_eq_cgoWaveMod]

/-- Скалярное произведение пары изотропных векторов с суммой `I k`:
`ζ₁·ζ₂ = - ‖k‖²/2`. -/
lemma cgoDot_eq_neg_half_of_isotropic_pair (k : Fin 3 → ℝ) (ζ₁ ζ₂ : C3)
    (hζ₁ : IsotropicCGO ζ₁) (hζ₂ : IsotropicCGO ζ₂)
    (hsum : ∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ)) :
    cgoDot ζ₁ ζ₂ = -(((∑ i, k i ^ 2 : ℝ)) : ℂ) / 2 := by
  have h1 : cgoDot (ζ₁ + ζ₂) (ζ₁ + ζ₂) = 2 * cgoDot ζ₁ ζ₂ := by
    rw [cgoDot_add_left, cgoDot_add_right, cgoDot_add_right, cgoDot_self, cgoDot_self,
      hζ₁.1, hζ₂.1, cgoDot_comm ζ₂ ζ₁]
    ring
  have h2 : cgoDot (ζ₁ + ζ₂) (ζ₁ + ζ₂) = -(((∑ i, k i ^ 2 : ℝ)) : ℂ) := by
    have h : ζ₁ + ζ₂ = fun i => Complex.I * (k i : ℂ) := funext hsum
    rw [h]
    have hpull :
        cgoDot (fun i => Complex.I * (k i : ℂ)) (fun i => Complex.I * (k i : ℂ))
          = (Complex.I * Complex.I) * cgoDot (fun i => (k i : ℂ)) (fun i => (k i : ℂ)) := by
      rw [cgoDot_const_mul_left, cgoDot_const_mul_right]
      ring
    rw [hpull, cgoDot_ofReal_ofReal]
    rw [show ((∑ i, k i * k i : ℝ)) = ∑ i, k i ^ 2 by
      apply Finset.sum_congr rfl
      intro i _
      rw [sq]]
    rw [show Complex.I * Complex.I = -1 by rw [← sq, Complex.I_sq]]
    ring
  rw [h1] at h2
  linear_combination (1 / 2) * h2

/-! ## 5. Свёртка деформаций поперечной пары -/

/-- Алгебраическое тождество для свёртки симметризованных тензоров
`ε(a, ζ)ᵢⱼ = (aᵢ ζⱼ + aⱼ ζᵢ)/2`. -/
lemma strain_contraction_eq (a ζ₁ ζ₂ : C3) :
    ∑ i, ∑ j, ((ζ₁ i * a j + ζ₁ j * a i) / 2) * ((ζ₂ i * a j + ζ₂ j * a i) / 2)
      = (1 / 2 : ℂ) * (∑ i, a i ^ 2) * cgoDot ζ₁ ζ₂
        + (1 / 2) * cgoDot a ζ₁ * cgoDot a ζ₂ := by
  simp only [cgoDot, Fin.sum_univ_three]
  ring

/-- Свёртка комплексных деформаций двух поперечных волн с общим вектором `a`:
почти всюду равна `-(1/4) ‖k‖⁴ · exp (I k·x)`. -/
lemma strainC_contract_transverse_ae (Ω : Set X) (hΩ : Domain Ω)
    (k : Fin 3 → ℝ) (ζ₁ ζ₂ a : C3)
    (hsum : ∀ i, ζ₁ i + ζ₂ i = Complex.I * (k i : ℂ))
    (hζ₁ : IsotropicCGO ζ₁) (hζ₂ : IsotropicCGO ζ₂)
    (haζ₁ : cgoDot a ζ₁ = 0) (haζ₂ : cgoDot a ζ₂ = 0)
    (ha_sq : ∑ i, a i ^ 2 = ((∑ i, k i ^ 2 : ℝ) : ℂ)) :
    (fun x => ∑ i, ∑ j, strainC Ω (transverseH1C Ω hΩ ζ₁ a) x i j
        * strainC Ω (transverseH1C Ω hΩ ζ₂ a) x i j)
      =ᵐ[volume.restrict Ω]
      fun x => (-(1 / 4 : ℂ) * ((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2) * cgoWaveMod k x := by
  have hpair : ∀ᵐ x ∂(volume.restrict Ω), ∀ i j : Fin 3,
      strainC Ω (transverseH1C Ω hΩ ζ₁ a) x i j
          = expCGO ζ₁ x * (ζ₁ i * a j + ζ₁ j * a i) / 2 ∧
      strainC Ω (transverseH1C Ω hΩ ζ₂ a) x i j
          = expCGO ζ₂ x * (ζ₂ i * a j + ζ₂ j * a i) / 2 := by
    rw [Filter.eventually_all]
    intro i
    rw [Filter.eventually_all]
    intro j
    filter_upwards [strainC_transverseH1C_ae Ω hΩ ζ₁ a i j,
      strainC_transverseH1C_ae Ω hΩ ζ₂ a i j] with x h1 h2
    exact ⟨h1, h2⟩
  have hcontraction :
      ∑ i, ∑ j, ((ζ₁ i * a j + ζ₁ j * a i) / 2) * ((ζ₂ i * a j + ζ₂ j * a i) / 2)
        = (1 / 2 : ℂ) * (∑ i, k i ^ 2 : ℝ) * cgoDot ζ₁ ζ₂ := by
    rw [strain_contraction_eq, haζ₁, haζ₂, ha_sq]
    ring
  have hdot : cgoDot ζ₁ ζ₂ = -(((∑ i, k i ^ 2 : ℝ)) : ℂ) / 2 :=
    cgoDot_eq_neg_half_of_isotropic_pair k ζ₁ ζ₂ hζ₁ hζ₂ hsum
  have hexp : ∀ x, expCGO ζ₁ x * expCGO ζ₂ x = cgoWaveMod k x :=
    fun x => expCGO_mul_eq_cgoWaveMod k ζ₁ ζ₂ hsum x
  filter_upwards [hpair] with x hx
  calc ∑ i, ∑ j, strainC Ω (transverseH1C Ω hΩ ζ₁ a) x i j
        * strainC Ω (transverseH1C Ω hΩ ζ₂ a) x i j
      = ∑ i, ∑ j, (expCGO ζ₁ x * (ζ₁ i * a j + ζ₁ j * a i) / 2)
          * (expCGO ζ₂ x * (ζ₂ i * a j + ζ₂ j * a i) / 2) := by
        apply Finset.sum_congr rfl
        intro i _
        apply Finset.sum_congr rfl
        intro j _
        rw [(hx i j).1, (hx i j).2]
    _ = expCGO ζ₁ x * expCGO ζ₂ x
          * ∑ i, ∑ j, ((ζ₁ i * a j + ζ₁ j * a i) / 2)
            * ((ζ₂ i * a j + ζ₂ j * a i) / 2) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j _
        ring
    _ = (-(1 / 4 : ℂ) * ((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2) * cgoWaveMod k x := by
        rw [hcontraction, hexp x, hdot]
        ring

/-! ## 6. Восстановление `δG` поперечной пробой -/

/-- Плоская волна непрерывна по волновому вектору при фиксированной точке. -/
lemma continuous_cgoWaveMod_apply (x : X) :
    Continuous fun k : Fin 3 → ℝ => cgoWaveMod k x := by
  unfold cgoWaveMod
  apply Complex.continuous_exp.comp
  apply Continuous.mul continuous_const
  apply Complex.continuous_ofReal.comp
  apply continuous_finsetSum
  intro i _
  exact (continuous_apply i).mul continuous_const

/-- Непрерывность интеграла Фурье по волновому вектору: мажоранта `‖δq‖`
(ограничена сходящейся доминантой `‖cgoWaveMod‖ = 1`). -/
lemma continuous_fourierIntegral (Ω : Set X) (δq : X → ℝ)
    (hint : Integrable (fun x => (δq x : ℂ)) (volume.restrict Ω)) :
    Continuous fun k : Fin 3 → ℝ => ∫ x in Ω, (δq x : ℂ) * cgoWaveMod k x := by
  rw [continuous_iff_continuousAt]
  intro k₀
  have h := tendsto_integral_filter_of_dominated_convergence
    (μ := volume.restrict Ω) (l := 𝓝 k₀)
    (F := fun k x => (δq x : ℂ) * cgoWaveMod k x)
    (f := fun x => (δq x : ℂ) * cgoWaveMod k₀ x)
    (fun x => ‖(δq x : ℂ)‖)
    (by
      filter_upwards with k
      exact hint.aestronglyMeasurable.mul (continuous_cgoWaveMod k).aestronglyMeasurable)
    (by
      filter_upwards with k
      filter_upwards with x
      rw [norm_mul, norm_cgoWaveMod, mul_one])
    hint.norm
    (by
      filter_upwards with x
      simpa using (continuous_cgoWaveMod_apply x).tendsto k₀ |>.const_mul ((δq x : ℂ)))
  exact h

/-- Непрерывная функция, равная нулю на `{k | k ≠ 0}`, равна нулю в нуле. -/
lemma eq_zero_of_forall_ne_zero {F : (Fin 3 → ℝ) → ℂ} (hcont : Continuous F)
    (h : ∀ k ≠ 0, F k = 0) : F 0 = 0 := by
  haveI : PerfectSpace (Fin 3 → ℝ) := perfectSpace_of_module ℝ _
  have hdense : Dense ({k : Fin 3 → ℝ | k ≠ 0}) := dense_compl_singleton 0
  have hclosed : IsClosed {k : Fin 3 → ℝ | F k = 0} := isClosed_eq hcont continuous_const
  exact hclosed.closure_subset_iff.mpr (fun k hk => h k hk) (hdense 0)

/-- Интеграл Фурье от `δG` обращается в нуль для всех `k ≠ 0` на поперечной пробе. -/
theorem fourierIntegral_eq_zero_of_linearized_transverse
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (δK δG : X → ℝ)
    (horth : ∀ u₁ u₂ : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₁ →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₂ →
      linearizedAlessandrini Ω δK δG u₁ u₂ = 0)
    (k : Fin 3 → ℝ) (hk : k ≠ 0) :
    ∫ x in Ω, (δG x : ℂ) * cgoWaveMod k x = 0 := by
  obtain ⟨a, ζ₁, ζ₂, ha_sq, haζ₁, haζ₂, hζ₁, hζ₂, hsum⟩ := exists_cgo_data k hk
  have hws₁ : WeakSolutionC Ω (fun _ => K0) (fun _ => G0) (transverseH1C Ω hΩ ζ₁ a) :=
    (constant_lame_transverse_cgo K0 G0 hK hG ζ₁ a hζ₁ haζ₁ Ω hΩ).2.2.1
  have hws₂ : WeakSolutionC Ω (fun _ => K0) (fun _ => G0) (transverseH1C Ω hΩ ζ₂ a) :=
    (constant_lame_transverse_cgo K0 G0 hK hG ζ₂ a hζ₂ haζ₂ Ω hΩ).2.2.1
  have hdiv₁ : divC Ω (transverseH1C Ω hΩ ζ₁ a) =ᵐ[volume.restrict Ω] 0 := by
    filter_upwards [divC_transverseH1C_ae Ω hΩ ζ₁ a] with x hx
    rw [hx]
    exact divVC_transverseC_eq_zero ζ₁ a x hζ₁ haζ₁
  have hdiv₂ : divC Ω (transverseH1C Ω hΩ ζ₂ a) =ᵐ[volume.restrict Ω] 0 := by
    filter_upwards [divC_transverseH1C_ae Ω hΩ ζ₂ a] with x hx
    rw [hx]
    exact divVC_transverseC_eq_zero ζ₂ a x hζ₂ haζ₂
  have hcontr := strainC_contract_transverse_ae Ω hΩ k ζ₁ ζ₂ a hsum hζ₁ hζ₂ haζ₁ haζ₂ ha_sq
  have h0 := horth _ _ hws₁ hws₂
  rw [linearizedAlessandrini_eq_integral] at h0
  have hInt : (fun x => linearizedAlessandriniIntegrand Ω δK δG
        (transverseH1C Ω hΩ ζ₁ a) (transverseH1C Ω hΩ ζ₂ a) x)
      =ᵐ[volume.restrict Ω]
      fun x => (-(((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2)) * ((δG x : ℂ) * cgoWaveMod k x) := by
    filter_upwards [hdiv₁, hdiv₂, hcontr] with x hx1 hx2 hx3
    simp only [Pi.zero_apply] at hx1 hx2
    rw [linearizedAlessandriniIntegrand, hx1, hx2, hx3]
    ring
  rw [show ∫ x in Ω, linearizedAlessandriniIntegrand Ω δK δG
        (transverseH1C Ω hΩ ζ₁ a) (transverseH1C Ω hΩ ζ₂ a) x
      = ∫ x in Ω, (-(((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2))
          * ((δG x : ℂ) * cgoWaveMod k x) from integral_congr_ae hInt] at h0
  rw [integral_const_mul] at h0
  have hksq : 0 < ∑ i, k i ^ 2 := sum_sq_pos_of_ne_zero k hk
  have hC : (((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2) ≠ 0 := by
    have h1 : ((∑ i, k i ^ 2 : ℝ) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (ne_of_gt hksq)
    exact div_ne_zero (pow_ne_zero 2 h1) (by norm_num)
  have hneg : (-(((∑ i, k i ^ 2 : ℝ) : ℂ) ^ 2 / 2)) ≠ 0 := neg_ne_zero.mpr hC
  exact (mul_eq_zero.mp h0).resolve_left hneg

/-- **Восстановление `δG`**: при гладком финитном `δG` с носителем в `Ω`
поперечная проба и инъективность Фурье дают `δG = 0` на `Ω`. -/
theorem deltaG_eq_zero_of_linearized
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (δK δG : X → ℝ)
    (hδG : ContDiff ℝ (⊤ : ℕ∞) δG) (hδGsupp : HasCompactSupport δG)
    (hδGsub : Function.support δG ⊆ Ω)
    (horth : ∀ u₁ u₂ : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₁ →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₂ →
      linearizedAlessandrini Ω δK δG u₁ u₂ = 0) :
    ∀ x ∈ Ω, δG x = 0 := by
  have hint : Integrable (fun x => (δG x : ℂ)) (volume.restrict Ω) := by
    have hcont : Continuous fun x => (δG x : ℂ) := Complex.continuous_ofReal.comp hδG.continuous
    have hsupp : HasCompactSupport fun x => (δG x : ℂ) :=
      hδGsupp.comp_left (g := fun r : ℝ => (r : ℂ)) (by simp)
    exact (hcont.integrable_of_hasCompactSupport hsupp).mono_measure Measure.restrict_le_self
  have hFcont : Continuous fun k : Fin 3 → ℝ => ∫ x in Ω, (δG x : ℂ) * cgoWaveMod k x :=
    continuous_fourierIntegral Ω δG hint
  have hall : ∀ k : Fin 3 → ℝ, ∫ x in Ω, (δG x : ℂ) * cgoWaveMod k x = 0 := by
    intro k
    rcases eq_or_ne k 0 with rfl | hk
    · exact eq_zero_of_forall_ne_zero hFcont fun k hk =>
        fourierIntegral_eq_zero_of_linearized_transverse Ω hΩ K0 G0 hK hG δK δG horth k hk
    · exact fourierIntegral_eq_zero_of_linearized_transverse Ω hΩ K0 G0 hK hG δK δG horth k hk
  exact scalar_cgo_uniqueness Ω δG hδG hδGsupp hδGsub hall

/-! ## 7. Восстановление `δK` продольной пробой Папковича--Нейбера -/

/-- Вектор `b` калибровки Папковича--Нейбера, пропорциональный `a`. -/
def papkovichB (K0 G0 : ℝ) (a : C3) : C3 :=
  fun i => (-(((K0 - 2 * G0 / 3) + G0) / ((K0 - 2 * G0 / 3) + 3 * G0) : ℝ) : ℂ) * a i

/-- Калибровка Папковича--Нейбера для `b = papkovichB K0 G0 a`. -/
lemma papkovichB_calibration (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0) (ζ a : C3) :
    2 * (G0 : ℂ) * cgoDot (papkovichB K0 G0 a) ζ
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ)
        * (cgoDot a ζ + cgoDot (papkovichB K0 G0 a) ζ) = 0 := by
  have hden : (K0 - 2 * G0 / 3) + 3 * G0 ≠ 0 := by linarith
  have hbz : cgoDot (papkovichB K0 G0 a) ζ
      = (-(((K0 - 2 * G0 / 3) + G0) / ((K0 - 2 * G0 / 3) + 3 * G0) : ℝ) : ℂ)
        * cgoDot a ζ := by
    simp only [papkovichB, cgoDot, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    push_cast
    ring
  rw [hbz]
  have hbracket : 2 * (G0 : ℂ)
      * (-(((K0 - 2 * G0 / 3) + G0) / ((K0 - 2 * G0 / 3) + 3 * G0) : ℝ) : ℂ)
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ)
        * (1 + (-(((K0 - 2 * G0 / 3) + G0) / ((K0 - 2 * G0 / 3) + 3 * G0) : ℝ) : ℂ)) = 0 := by
    have hML : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)
        - (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ) = 2 * (G0 : ℂ) := by
      rw [← Complex.ofReal_sub]
      push_cast
      ring
    have hM : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ) ≠ 0 := by
      apply Complex.ofReal_ne_zero.mpr
      linarith
    have hM'' : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)
        * ((((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ))⁻¹ = 1 :=
      mul_inv_cancel₀ hM
    rw [Complex.ofReal_div]
    linear_combination
      (↑((K0 - 2 * G0 / 3) + G0) : ℂ) / ↑((K0 - 2 * G0 / 3) + 3 * G0) * hML
      - ↑((K0 - 2 * G0 / 3) + G0) * hM''
  linear_combination cgoDot a ζ * hbracket

/-- `cgoDot` сопряжённого вектора с самим собой: сумма квадратов норм. -/
lemma cgoDot_conj_self (ζ : C3) :
    cgoDot (fun i => star (ζ i)) ζ = (((∑ i, ‖ζ i‖ ^ 2) : ℝ) : ℂ) := by
  simp only [cgoDot]
  have hterm : ∀ i : Fin 3, star (ζ i) * ζ i = ((‖ζ i‖ ^ 2 : ℝ) : ℂ) := by
    intro i
    rw [RCLike.star_def]
    simpa [Complex.ofReal_pow] using Complex.conj_mul' (ζ i)
  rw [show ∑ i, star (ζ i) * ζ i = ((∑ i, ‖ζ i‖ ^ 2 : ℝ) : ℂ) by
    rw [show ((∑ i, ‖ζ i‖ ^ 2 : ℝ) : ℂ) = ∑ i, ((‖ζ i‖ ^ 2 : ℝ) : ℂ) by
      push_cast
      rfl]
    exact Finset.sum_congr rfl fun i _ => hterm i]

/-- Интеграл Фурье от `δK` обращается в нуль для всех `k ≠ 0` на продольной пробе. -/
theorem fourierIntegral_eq_zero_of_linearized_papkovich
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (δK δG : X → ℝ) (hδG : ∀ x ∈ Ω, δG x = 0)
    (horth : ∀ u₁ u₂ : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₁ →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₂ →
      linearizedAlessandrini Ω δK δG u₁ u₂ = 0)
    (k : Fin 3 → ℝ) (hk : k ≠ 0) :
    ∫ x in Ω, (δK x : ℂ) * cgoWaveMod k x = 0 := by
  obtain ⟨-, ζ₁, ζ₂, -, -, -, hζ₁, hζ₂, hsum⟩ := exists_cgo_data k hk
  let a₁ : C3 := fun i => star (ζ₁ i)
  let a₂ : C3 := fun i => star (ζ₂ i)
  let b₁ : C3 := papkovichB K0 G0 a₁
  let b₂ : C3 := papkovichB K0 G0 a₂
  have hcal₁ : 2 * (G0 : ℂ) * cgoDot b₁ ζ₁
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ) * (cgoDot a₁ ζ₁ + cgoDot b₁ ζ₁) = 0 :=
    papkovichB_calibration K0 G0 hK hG ζ₁ a₁
  have hcal₂ : 2 * (G0 : ℂ) * cgoDot b₂ ζ₂
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ) * (cgoDot a₂ ζ₂ + cgoDot b₂ ζ₂) = 0 :=
    papkovichB_calibration K0 G0 hK hG ζ₂ a₂
  have hws₁ : WeakSolutionC Ω (fun _ => K0) (fun _ => G0) (papkovichH1C Ω hΩ ζ₁ a₁ b₁) :=
    (constant_lame_papkovich_cgo K0 G0 hK hG ζ₁ a₁ b₁ hζ₁ hcal₁ Ω hΩ).2.2.1
  have hws₂ : WeakSolutionC Ω (fun _ => K0) (fun _ => G0) (papkovichH1C Ω hΩ ζ₂ a₂ b₂) :=
    (constant_lame_papkovich_cgo K0 G0 hK hG ζ₂ a₂ b₂ hζ₂ hcal₂ Ω hΩ).2.2.1
  let c₁ : ℂ := (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a₁ ζ₁
  let c₂ : ℂ := (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a₂ ζ₂
  have hden : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (by linarith)
  have ha₁ : cgoDot a₁ ζ₁ ≠ 0 := by
    rw [show cgoDot a₁ ζ₁ = (((∑ i, ‖ζ₁ i‖ ^ 2) : ℝ) : ℂ) from cgoDot_conj_self ζ₁]
    exact Complex.ofReal_ne_zero.mpr (ne_of_gt (sum_norm_sq_pos ζ₁ hζ₁.2))
  have ha₂ : cgoDot a₂ ζ₂ ≠ 0 := by
    rw [show cgoDot a₂ ζ₂ = (((∑ i, ‖ζ₂ i‖ ^ 2) : ℝ) : ℂ) from cgoDot_conj_self ζ₂]
    exact Complex.ofReal_ne_zero.mpr (ne_of_gt (sum_norm_sq_pos ζ₂ hζ₂.2))
  have hc₁ : c₁ ≠ 0 := by
    apply mul_ne_zero (div_ne_zero ?_ hden) ha₁
    exact mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr (ne_of_gt hG))
  have hc₂ : c₂ ≠ 0 := by
    apply mul_ne_zero (div_ne_zero ?_ hden) ha₂
    exact mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr (ne_of_gt hG))
  have hdiv₁ : divC Ω (papkovichH1C Ω hΩ ζ₁ a₁ b₁)
      =ᵐ[volume.restrict Ω] fun x => c₁ * expCGO ζ₁ x := by
    filter_upwards [divC_papkovichH1C_ae Ω hΩ ζ₁ a₁ b₁] with x hx
    rw [hx, divVC_papkovichC_eq K0 G0 hK hG ζ₁ a₁ b₁ hζ₁ hcal₁ x]
  have hdiv₂ : divC Ω (papkovichH1C Ω hΩ ζ₂ a₂ b₂)
      =ᵐ[volume.restrict Ω] fun x => c₂ * expCGO ζ₂ x := by
    filter_upwards [divC_papkovichH1C_ae Ω hΩ ζ₂ a₂ b₂] with x hx
    rw [hx, divVC_papkovichC_eq K0 G0 hK hG ζ₂ a₂ b₂ hζ₂ hcal₂ x]
  have h0 := horth _ _ hws₁ hws₂
  rw [linearizedAlessandrini_eq_integral] at h0
  have hInt : (fun x => linearizedAlessandriniIntegrand Ω δK δG
        (papkovichH1C Ω hΩ ζ₁ a₁ b₁) (papkovichH1C Ω hΩ ζ₂ a₂ b₂) x)
      =ᵐ[volume.restrict Ω]
      fun x => (δK x : ℂ) * (c₁ * c₂ * cgoWaveMod k x) := by
    filter_upwards [hdiv₁, hdiv₂, ae_restrict_mem hΩ.1.measurableSet] with x hx1 hx2 hxΩ
    rw [linearizedAlessandriniIntegrand, hx1, hx2, hδG x hxΩ]
    have hexp : expCGO ζ₁ x * expCGO ζ₂ x = cgoWaveMod k x :=
      expCGO_mul_eq_cgoWaveMod k ζ₁ ζ₂ hsum x
    rw [mul_assoc]
    rw [show c₁ * expCGO ζ₁ x * (c₂ * expCGO ζ₂ x) = c₁ * c₂ * cgoWaveMod k x by
      rw [← hexp]
      ring]
    simp only [Complex.ofReal_zero, zero_mul, mul_zero, add_zero]
    ring
  rw [show ∫ x in Ω, linearizedAlessandriniIntegrand Ω δK δG
        (papkovichH1C Ω hΩ ζ₁ a₁ b₁) (papkovichH1C Ω hΩ ζ₂ a₂ b₂) x
      = ∫ x in Ω, (δK x : ℂ) * (c₁ * c₂ * cgoWaveMod k x) from integral_congr_ae hInt] at h0
  have hrearr : ∫ x in Ω, (δK x : ℂ) * (c₁ * c₂ * cgoWaveMod k x)
      = (c₁ * c₂) * ∫ x in Ω, (δK x : ℂ) * cgoWaveMod k x := by
    rw [show (fun x => (δK x : ℂ) * (c₁ * c₂ * cgoWaveMod k x))
        = fun x => (c₁ * c₂) * ((δK x : ℂ) * cgoWaveMod k x) from by
      funext x
      ring]
    rw [integral_const_mul]
  rw [hrearr] at h0
  exact (mul_eq_zero.mp h0).resolve_left (mul_ne_zero hc₁ hc₂)

/-- **Восстановление `δK`**: при `δG = 0` на `Ω` продольная проба Папковича--Нейбера
и инъективность Фурье дают `δK = 0` на `Ω`. -/
theorem deltaK_eq_zero_of_linearized
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (δK δG : X → ℝ) (hδG : ∀ x ∈ Ω, δG x = 0)
    (hδK : ContDiff ℝ (⊤ : ℕ∞) δK) (hδKsupp : HasCompactSupport δK)
    (hδKsub : Function.support δK ⊆ Ω)
    (horth : ∀ u₁ u₂ : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₁ →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₂ →
      linearizedAlessandrini Ω δK δG u₁ u₂ = 0) :
    ∀ x ∈ Ω, δK x = 0 := by
  have hint : Integrable (fun x => (δK x : ℂ)) (volume.restrict Ω) := by
    have hcont : Continuous fun x => (δK x : ℂ) := Complex.continuous_ofReal.comp hδK.continuous
    have hsupp : HasCompactSupport fun x => (δK x : ℂ) :=
      hδKsupp.comp_left (g := fun r : ℝ => (r : ℂ)) (by simp)
    exact (hcont.integrable_of_hasCompactSupport hsupp).mono_measure Measure.restrict_le_self
  have hFcont : Continuous fun k : Fin 3 → ℝ => ∫ x in Ω, (δK x : ℂ) * cgoWaveMod k x :=
    continuous_fourierIntegral Ω δK hint
  have hall : ∀ k : Fin 3 → ℝ, ∫ x in Ω, (δK x : ℂ) * cgoWaveMod k x = 0 := by
    intro k
    rcases eq_or_ne k 0 with rfl | hk
    · exact eq_zero_of_forall_ne_zero hFcont fun k hk =>
        fourierIntegral_eq_zero_of_linearized_papkovich Ω hΩ K0 G0 hK hG δK δG hδG horth k hk
    · exact fourierIntegral_eq_zero_of_linearized_papkovich Ω hΩ K0 G0 hK hG δK δG hδG horth k hk
  exact scalar_cgo_uniqueness Ω δK hδK hδKsupp hδKsub hall

/-! ## 8. Итоговая теорема -/

/-- **Линеаризованная глобальная единственность Кальдерона в однородном вакууме**:
если первая вариация формы Алессандрини с возмущением `(δK, δG)` обращается в нуль
на всех комплексных слабых решениях однородного фона `(K₀, G₀)`, то
`δK = δG = 0` на `Ω`.

Технические гипотезы: `Ω` — ограниченная область с гладкой границей (`Domain Ω`),
`K₀ G₀ > 0`, а `δK, δG` гладки (`ContDiff ℝ ⊤`) с компактным носителем внутри `Ω`
(это даёт интегрируемость и инъективность Фурье через `scalar_cgo_uniqueness`). -/
theorem linearized_calderon_cgo_uniqueness
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (δK δG : X → ℝ)
    (hδK : ContDiff ℝ (⊤ : ℕ∞) δK) (hδG : ContDiff ℝ (⊤ : ℕ∞) δG)
    (hδKsupp : HasCompactSupport δK) (hδGsupp : HasCompactSupport δG)
    (hδKsub : Function.support δK ⊆ Ω) (hδGsub : Function.support δG ⊆ Ω)
    (horth : ∀ u₁ u₂ : H1C Ω, WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₁ →
      WeakSolutionC Ω (fun _ => K0) (fun _ => G0) u₂ →
      linearizedAlessandrini Ω δK δG u₁ u₂ = 0) :
    ∀ x ∈ Ω, δK x = 0 ∧ δG x = 0 := by
  have hG0 : ∀ x ∈ Ω, δG x = 0 :=
    deltaG_eq_zero_of_linearized Ω hΩ K0 G0 hK hG δK δG hδG hδGsupp hδGsub horth
  have hKz : ∀ x ∈ Ω, δK x = 0 :=
    deltaK_eq_zero_of_linearized Ω hΩ K0 G0 hK hG δK δG hG0
      hδK hδKsupp hδKsub horth
  exact fun x hx => ⟨hKz x hx, hG0 x hx⟩

end

end Tev.L01.Continuum.Calderon

