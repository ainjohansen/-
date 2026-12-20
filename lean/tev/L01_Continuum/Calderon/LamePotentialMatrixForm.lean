import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.LamePotentialSystem
import tev.L01_Continuum.Calderon.TorusWeightedL1CGO
import tev.L01_Continuum.Calderon.WKBTransportChain
import tev.L01_Continuum.Calderon.SmoothExtension

/-!
# Фаза C.4l: 4-компонентная матричная форма потенциальной системы Ламэ

Потенциальная система `(PotentialSystemV, PotentialSystemPhi)` из
`LamePotentialSystem.lean` записывается как матричное уравнение на
`W : X → (Fin 4 → ℝ)` с `W ⱼ = v ⱼ` (`j < 3`) и `W ₃ = φ`:

`Δ W_k + ∑ᵢ ∑ⱼ A₁(i,k,j) ∂ᵢ Wⱼ + ∑ⱼ M₀(k,j) Wⱼ = 0`.

Здесь построены:

* `lameCoordDerivS` --- координатная производная скалярного поля;
* `potVec`, `potVecC`, `vecOfPot`, `phiOfPot` --- упаковка `(v, φ)` в 4-вектор
  (вещественный и комплексный варианты);
* `lameA1Phi`, `lameM0Phi` --- коэффициенты `φ`-строки матрицы `A₁`, `M₀`;
* `phiRow` и `potentialPhi_eq_phiRow`: точное тождество
  `PotentialSystemPhi = ((λ+2μ) μ^{1/2}) · φ-строка`, откуда
  `potentialPhi_eq_zero_iff_phiRow`;
* `epsScale` и арифметика константы масштабирования `ε₀ = 1/(2^s · 32 (|c₀|+1))`
  с общим неравенством `2^s (ε₀ |c₀|) ≤ 1/32`;
* `support_lameA1Phi_sub_const`, `support_lameM0Phi_sub_const` --- носитель
  разности коэффициентов с постоянным фоном лежит там, где профиль отличается
  от фона;
* `contDiff_lameA1Phi_sub_const`, `contDiff_lameM0Phi_sub_const` --- гладкость
  `C^∞` этих разностей;
* `wPerS`-арифметика и `fourierCoeffCube_mem_WA1` --- принадлежность
  коэффициентов Фурье весу `WA1` (через
  `SmoothExtension.fourierCoeffCube_mem_WPerS`);
* компонентная инфраструктура для `v`-строк: `laplaceV_apply_eq_laplaceS'`,
  `Q0_apply`, `hessMulGrad_apply`, линейность `Q₀` и `dotGrad` по полю,
  базисное разложение `∑ vⱼ eⱼ = v`.

Финальная сборка 4×4 формы: `matrixRow_last` (φ-строка есть `phiRow`),
`potentialV_eq_vRow` (`v`-строка без подстановки равна `V_k - c_k Δφ`),
`matrixRow_castSucc` (после подстановки `Δφ` из φ-уравнения `v`-строка равна
`V_k - c_k phiRow`) и `lame_potential_system_eq_matrix4` --- эквивалентность
матричного уравнения потенциальной системе `(V, Φ) = (0, 0)`.

Никаких `sorry` и пользовательских аксиом: всё выводится из Mathlib и ядра.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false
-- Лимит heartbeat (и linter.flexible) нужен всему файлу, поэтому задан на уровне
-- файла, а не на отдельном объявлении.
set_option linter.style.setOption false
set_option maxHeartbeats 8000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

-- ============================================================================
-- Шаг 1: координатная производная и 4-компонентный вектор потенциалов
-- ============================================================================

/-- Координатная производная скалярного поля: `∂ᵢ f = Df(eᵢ)`. -/
def lameCoordDerivS (f : X → ℝ) (i : Fin 3) (x : X) : ℝ := fderiv ℝ f x (coordVector i)

/-- 4-компонентный вектор потенциалов: `W ⱼ = v ⱼ` для `j < 3`, `W ₃ = φ`. -/
def potVec (v : X → V) (φ : X → ℝ) (x : X) : Fin 4 → ℝ :=
  Fin.lastCases (φ x) (fun i => v x i)

/-- Комплексный аналог `potVec`. -/
def potVecC (v : X → Fin 3 → ℂ) (φ : X → ℂ) (x : X) : Fin 4 → ℂ :=
  Fin.lastCases (φ x) (fun i => v x i)

@[simp] theorem potVec_last (v : X → V) (φ : X → ℝ) (x : X) :
    potVec v φ x (Fin.last 3) = φ x :=
  Fin.lastCases_last

@[simp] theorem potVec_castSucc (v : X → V) (φ : X → ℝ) (x : X) (i : Fin 3) :
    potVec v φ x i.castSucc = v x i :=
  Fin.lastCases_castSucc i

@[simp] theorem potVecC_last (v : X → Fin 3 → ℂ) (φ : X → ℂ) (x : X) :
    potVecC v φ x (Fin.last 3) = φ x :=
  Fin.lastCases_last

@[simp] theorem potVecC_castSucc (v : X → Fin 3 → ℂ) (φ : X → ℂ) (x : X) (i : Fin 3) :
    potVecC v φ x i.castSucc = v x i :=
  Fin.lastCases_castSucc i

/-- Обратная упаковка: векторная часть `v`. -/
def vecOfPot (W : X → Fin 4 → ℝ) (x : X) : V := WithLp.toLp 2 fun i : Fin 3 => W x i.castSucc

/-- Обратная упаковка: скалярная часть `φ`. -/
def phiOfPot (W : X → Fin 4 → ℝ) (x : X) : ℝ := W x 3

@[simp] theorem vecOfPot_potVec (v : X → V) (φ : X → ℝ) (x : X) :
    vecOfPot (potVec v φ) x = v x := by
  apply withLp_ext_coord
  intro i
  rw [show (vecOfPot (potVec v φ) x).ofLp i = potVec v φ x i.castSucc from by
    rw [vecOfPot, WithLp.ofLp_toLp]]
  simp

@[simp] theorem phiOfPot_potVec (v : X → V) (φ : X → ℝ) (x : X) :
    phiOfPot (potVec v φ) x = φ x :=
  potVec_last v φ x

/-- Производная компоненты поля по `i`-й координате: `∂ᵢ vⱼ = (∂ᵢ v)ⱼ`. -/
theorem coordDerivS_apply (v : X → V) (i : Fin 3) (x : X) (hv : DifferentiableAt ℝ v x) :
    lameCoordDerivS (fun y => v y i) i x = coordDeriv v i x i := by
  rw [lameCoordDerivS, coordDeriv]
  conv_lhs =>
    rw [show (fun y : X => v y i) = (fun w : V => w i) ∘ v from rfl]
  rw [show (fun w : V => w i) = PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 3 => ℝ) i from rfl]
  rw [fderiv_comp (x := x)]
  · rw [ContinuousLinearMap.fderiv]
    rfl
  · exact (PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 3 => ℝ) i).differentiableAt
  · exact hv

-- ============================================================================
-- Шаг 2: коэффициенты φ-строки матричной формы
-- ============================================================================

/-- Сумма `∑ j, (if j = a then c else 0) * f j`. -/
theorem sum_ite_mul (a : Fin 4) (c : ℝ) (f : Fin 4 → ℝ) :
    ∑ j, (if j = a then c else 0) * f j = c * f a := by
  rw [Finset.sum_eq_single a]
  · rw [ite_eq_left rfl]
  · intro j _ hja
    rw [ite_eq_right hja, zero_mul]
  · intro ha
    exact absurd (Finset.mem_univ a) ha

/-- Коэффициенты при `∂ᵢWⱼ` в `φ`-строке матричной формы. -/
def lameA1Phi (lam mu : X → ℝ) (i : Fin 3) (j : Fin 4) (x : X) : ℝ :=
  (if j = Fin.last 3 then (2 / (lam x + 2 * mu x)) * lameCoordDerivS mu i x else 0)
    + (if j = Fin.castSucc i then
        ((lam x + mu x) / (lam x + 2 * mu x)) * muInvSqrt mu x else 0)

/-- Коэффициенты при `Wⱼ` в `φ`-строке матричной формы. -/
def lameM0Phi (lam mu : X → ℝ) (j : Fin 4) (x : X) : ℝ :=
  ∑ i : Fin 3, if j = (i.castSucc : Fin 4) then
    ((mu x - lam x) / (2 * (lam x + 2 * mu x))) * (muInvSqrt mu x / mu x)
      * lameCoordDerivS mu i x
  else 0

/-- `φ`-строка матричной формы потенциальной системы. -/
def phiRow (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) : ℝ :=
  laplaceS φ x
    + ∑ i, ∑ j, lameA1Phi lam mu i j x * lameCoordDerivS (fun y => potVec v φ y j) i x
    + ∑ j, lameM0Phi lam mu j x * potVec v φ x j

-- ============================================================================
-- Шаг 3: разложение div(μ^{-1/2} v) и v·∇ln μ
-- ============================================================================

/-- `div(μ^{-1/2} v) = μ^{-1/2} div v - (1/2)(μ^{-1/2}/μ) (∇μ · v)`. -/
theorem divV_muInvSqrt_smul (mu : X → ℝ) (v : X → V) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 1 v) :
    divV (fun y => muInvSqrt mu y • v y) x
      = muInvSqrt mu x * divV v x
        - (1 / 2) * (muInvSqrt mu x / mu x) * dotGrad mu v x := by
  have hγ : DifferentiableAt ℝ (muInvSqrt mu) x :=
    (contDiff_muInvSqrt mu hm hmu).differentiable (by norm_num) x
  have hv' : DifferentiableAt ℝ v x := (hv.differentiable one_ne_zero) x
  rw [divV_smul _ _ _ hγ hv']
  congr 1
  have hsum : ∑ k, fderiv ℝ (muInvSqrt mu) x (coordVector k) * v x k
      = -(1 / 2) * (muInvSqrt mu x / mu x)
          * ∑ k, fderiv ℝ mu x (coordVector k) * v x k := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hk := congrArg (fun F : V => F k) (gradS_muInvSqrt mu x hm hmu)
    simp only [gradS_apply, PiLp.smul_apply, smul_eq_mul] at hk
    rw [hk]
    ring
  rw [hsum, dotGrad]
  ring

/-- `v · ∇ln μ = μ⁻¹ (∇μ · v)`. -/
theorem dotGrad_logMu (mu : X → ℝ) (v : X → V) (x : X)
    (hm : ContDiff ℝ 1 mu) (hmu : ∀ y, 0 < mu y) :
    dotGrad (logMu mu) v x = (mu x)⁻¹ * dotGrad mu v x := by
  unfold dotGrad
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [fderiv_logMu_coord mu hm hmu x k]
  ring

-- ============================================================================
-- Шаг 4: φ-строка как развёрнутая форма PotentialSystemPhi
-- ============================================================================

/-- **Тождество φ-строки**: `PotentialSystemPhi = ((λ+2μ) μ^{1/2}) · φ-строка`
при `μ > 0` и `λ + 2μ ≠ 0`. -/
theorem potentialPhi_eq_phiRow (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 1 v)
    (hL : lam x + 2 * mu x ≠ 0) :
    PotentialSystemPhi lam mu v φ x
      = ((lam x + 2 * mu x) * muInvSqrt mu x) * phiRow lam mu v φ x := by
  have hdiv := divV_muInvSqrt_smul mu v x hm hmu hv
  have hlog := dotGrad_logMu mu v x (hm.of_le (by norm_num)) hmu
  have hA1 : ∀ i : Fin 3,
      ∑ j : Fin 4, lameA1Phi lam mu i j x * lameCoordDerivS (fun y => potVec v φ y j) i x
        = (2 / (lam x + 2 * mu x)) * lameCoordDerivS mu i x * lameCoordDerivS φ i x
          + ((lam x + mu x) / (lam x + 2 * mu x)) * muInvSqrt mu x
            * coordDeriv v i x i := by
    intro i
    have hlast : lameCoordDerivS (fun y => potVec v φ y (Fin.last 3)) i x = lameCoordDerivS φ i x := by
      rw [show (fun y => potVec v φ y (Fin.last 3)) = φ from funext fun y => potVec_last v φ y]
    have hcast : lameCoordDerivS (fun y => potVec v φ y (Fin.castSucc i)) i x
        = coordDeriv v i x i := by
      rw [show (fun y => potVec v φ y (Fin.castSucc i)) = fun y => v y i from
        funext fun y => potVec_castSucc v φ y i]
      exact coordDerivS_apply v i x ((hv.differentiable one_ne_zero) x)
    unfold lameA1Phi
    refine Eq.trans (Finset.sum_congr rfl (fun j _ => add_mul _ _ _)) ?_
    rw [Finset.sum_add_distrib, sum_ite_mul, sum_ite_mul, hlast, hcast]
  have hM0 : ∑ j : Fin 4, lameM0Phi lam mu j x * potVec v φ x j
      = ∑ i : Fin 3, ((mu x - lam x) / (2 * (lam x + 2 * mu x)))
          * (muInvSqrt mu x / mu x) * lameCoordDerivS mu i x * v x i := by
    unfold lameM0Phi
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [sum_ite_mul]
    rw [potVec_castSucc]
  unfold PotentialSystemPhi S_pot phiRow
  rw [hdiv, hlog]
  rw [Finset.sum_congr rfl (fun i _ => hA1 i)]
  rw [hM0]
  repeat rw [Finset.sum_add_distrib]
  rw [show ∑ i : Fin 3, (2 / (lam x + 2 * mu x)) * lameCoordDerivS mu i x * lameCoordDerivS φ i x
      = (2 / (lam x + 2 * mu x)) * dotGrad mu (gradS φ) x from by
    rw [dotGrad, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show (gradS φ x) i = fderiv ℝ φ x (coordVector i) from gradS_apply φ x i]
    rw [lameCoordDerivS]
    field_simp
    ring_nf
    rw [lameCoordDerivS]
  ]
  rw [show ∑ i : Fin 3, ((lam x + mu x) / (lam x + 2 * mu x)) * muInvSqrt mu x
        * coordDeriv v i x i
      = ((lam x + mu x) / (lam x + 2 * mu x)) * muInvSqrt mu x * divV v x from by
    rw [divV]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [coordDeriv]]
  rw [show ∑ i : Fin 3, ((mu x - lam x) / (2 * (lam x + 2 * mu x)))
        * (muInvSqrt mu x / mu x) * lameCoordDerivS mu i x * v x i
      = ((mu x - lam x) / (2 * (lam x + 2 * mu x)))
          * (muInvSqrt mu x / mu x) * dotGrad mu v x from by
    rw [dotGrad, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [lameCoordDerivS]; ring]
  set g : ℝ := muInvSqrt mu x
  have hg2 : g * g = (mu x)⁻¹ := muInvSqrt_mul_self mu x (hmu x)
  have hmu0 : (0 : ℝ) < mu x := hmu x
  rw [← hg2]
  field_simp
  ring

/-- **Эквивалентность**: `PotentialSystemPhi = 0` тогда и только тогда, когда
`φ`-строка матричной формы равна нулю. -/
theorem potentialPhi_eq_zero_iff_phiRow (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 1 v)
    (hL : lam x + 2 * mu x ≠ 0) :
    (PotentialSystemPhi lam mu v φ x = 0) ↔ (phiRow lam mu v φ x = 0) := by
  rw [potentialPhi_eq_phiRow lam mu v φ x hm hmu hv hL]
  have hγ : muInvSqrt mu x ≠ 0 := muInvSqrt_ne_zero mu x (hmu x)
  constructor
  · intro h
    exact (mul_eq_zero.mp h).resolve_left (mul_ne_zero hL hγ)
  · intro h
    rw [h, mul_zero]

-- ============================================================================
-- Шаг 5: константа масштабирования ε₀
-- ============================================================================

/-- Масштаб `ε₀ = 1/(2^s · 32 · (|c₀|+1))` для веса `lameWPerS s 0 = 2^s`. -/
def epsScale (s c : ℝ) : ℝ := 1 / (2 ^ s * 32 * (|c| + 1))

/-- Константа масштабирования положительна. -/
theorem epsScale_pos (s c : ℝ) : 0 < epsScale s c := by
  unfold epsScale
  have h1 : (0 : ℝ) < 2 ^ s := Real.rpow_pos_of_pos (by norm_num) _
  have h2 : (0 : ℝ) < |c| + 1 := by positivity
  positivity

/-- Основное равенство: `2^s · 32 (|c₀|+1) · ε₀ = 1`. -/
theorem two_pow_mul_epsScale (s c : ℝ) :
    2 ^ s * 32 * (|c| + 1) * epsScale s c = 1 := by
  unfold epsScale
  have h1 : (2 : ℝ) ^ s ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos (by norm_num) _)
  have h2 : (|c| + 1) ≠ 0 := by positivity
  field_simp

/-- **Общее неравенство**: `2^s (ε₀ |c₀|) ≤ 1/32`. -/
theorem two_pow_mul_epsScale_mul_abs_le (s c : ℝ) :
    2 ^ s * (epsScale s c * |c|) ≤ 1 / 32 := by
  have h1 : (0 : ℝ) < 2 ^ s := Real.rpow_pos_of_pos (by norm_num) _
  have h2 : (0 : ℝ) < |c| + 1 := by positivity
  have h3 : |c| ≤ |c| + 1 := by linarith [abs_nonneg c]
  have h4 : 2 ^ s * 32 * (|c| + 1) * epsScale s c = 1 := two_pow_mul_epsScale s c
  nlinarith [epsScale_pos s c, h1, h2, h3, h4]

/-- Для любого `K` с `|K| ≤ |c₀| + 1`: `2^s (ε₀ |K|) ≤ 1/32`. -/
theorem two_pow_mul_epsScale_mul_le_of_abs_le (s c K : ℝ) (hK : |K| ≤ |c| + 1) :
    2 ^ s * (epsScale s c * |K|) ≤ 1 / 32 := by
  have h1 : (0 : ℝ) < 2 ^ s := Real.rpow_pos_of_pos (by norm_num) _
  have h3 : epsScale s c * |K| ≤ epsScale s c * (|c| + 1) :=
    mul_le_mul_of_nonneg_left hK (epsScale_pos s c).le
  calc 2 ^ s * (epsScale s c * |K|) ≤ 2 ^ s * (epsScale s c * (|c| + 1)) :=
        mul_le_mul_of_nonneg_left h3 h1.le
    _ = 1 / 32 := by
        have h4 : 2 ^ s * 32 * (|c| + 1) * epsScale s c = 1 := two_pow_mul_epsScale s c
        linarith

-- ============================================================================
-- Шаг 6: носитель разности коэффициентов с постоянным фоном
-- ============================================================================

/-- Вне замкнутого множества `S`, где профиль равен постоянному фону, градиент
профиля равен нулю. -/
theorem fderiv_eq_zero_of_eqOn_compl (f : X → ℝ) (c : ℝ) (S : Set X) (hS : IsClosed S)
    {x : X} (hx : x ∉ S) (hf : ∀ y ∉ S, f y = c) : fderiv ℝ f x = 0 := by
  have hloc : f =ᶠ[𝓝 x] (fun _ => c) := by
    filter_upwards [hS.isOpen_compl.mem_nhds hx] with z hz
    exact hf z hz
  rw [hloc.fderiv_eq]
  rw [show (fun _ : X => c) = Function.const X c from rfl, fderiv_const]
  rfl

/-- Носитель разности `A₁^φ(λ,μ) - A₁^φ(λ₀,μ₀)` лежит в `S`. -/
theorem support_lameA1Phi_sub_const (lam mu : X → ℝ) (lam0 mu0 : ℝ) (S : Set X)
    (hS : IsClosed S) (hlam : ∀ x ∉ S, lam x = lam0) (hmu : ∀ x ∉ S, mu x = mu0)
    (i : Fin 3) (j : Fin 4) :
    Function.support (fun x => lameA1Phi lam mu i j x
      - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x) ⊆ S := by
  intro x hx
  by_contra hxS
  apply hx
  have hlamx : lam x = lam0 := hlam x hxS
  have hmux : mu x = mu0 := hmu x hxS
  have hderiv : fderiv ℝ mu x = 0 := fderiv_eq_zero_of_eqOn_compl mu mu0 S hS hxS hmu
  have hderiv0 : fderiv ℝ (fun _ : X => mu0) x = 0 := by
    rw [show (fun _ : X => mu0) = Function.const X mu0 from rfl, fderiv_const]
    rfl
  have hcoord : lameCoordDerivS mu i x = 0 := by rw [lameCoordDerivS, hderiv]; rfl
  have hcoord0 : lameCoordDerivS (fun _ : X => mu0) i x = 0 := by
    rw [lameCoordDerivS, hderiv0]
    rfl
  unfold lameA1Phi muInvSqrt
  dsimp only
  rw [hlamx, hmux, hcoord, hcoord0]
  ring

/-- Носитель разности `M₀^φ(λ,μ) - M₀^φ(λ₀,μ₀)` лежит в `S`. -/
theorem support_lameM0Phi_sub_const (lam mu : X → ℝ) (lam0 mu0 : ℝ) (S : Set X)
    (hS : IsClosed S) (hlam : ∀ x ∉ S, lam x = lam0) (hmu : ∀ x ∉ S, mu x = mu0)
    (j : Fin 4) :
    Function.support (fun x => lameM0Phi lam mu j x
      - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x) ⊆ S := by
  intro x hx
  by_contra hxS
  apply hx
  have hlamx : lam x = lam0 := hlam x hxS
  have hmux : mu x = mu0 := hmu x hxS
  have hderiv : fderiv ℝ mu x = 0 := fderiv_eq_zero_of_eqOn_compl mu mu0 S hS hxS hmu
  have hderiv0 : fderiv ℝ (fun _ : X => mu0) x = 0 := by
    rw [show (fun _ : X => mu0) = Function.const X mu0 from rfl, fderiv_const]
    rfl
  have hcoord : ∀ i : Fin 3, lameCoordDerivS mu i x = 0 := by
    intro i
    rw [lameCoordDerivS, hderiv]
    rfl
  have hcoord0 : ∀ i : Fin 3, lameCoordDerivS (fun _ : X => mu0) i x = 0 := by
    intro i
    rw [lameCoordDerivS, hderiv0]
    rfl
  have hA : lameM0Phi lam mu j x = 0 := by
    unfold lameM0Phi muInvSqrt
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [hlamx, hmux, hcoord i]
    split <;> simp
  have hB : lameM0Phi (fun _ => lam0) (fun _ => mu0) j x = 0 := by
    unfold lameM0Phi muInvSqrt
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [hcoord0 i]
    split <;> simp
  show lameM0Phi lam mu j x - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x = 0
  rw [hA, hB, sub_zero]

-- ============================================================================
-- Шаг 7: весовое пространство Фурье `lameWPerS` и условная принадлежность
-- ============================================================================

/-- Однопараметрический вес `2^s (1 + ‖p‖²)^s`; `lameWPerS s 0 = 2^s`. -/
def lameWPerS (s : ℝ) (p : Z3) : ℝ := 2 ^ s * (1 + ∑ i, pVec p i ^ 2) ^ s

/-- Значение веса в нуле: `lameWPerS s 0 = 2^s`. -/
theorem lameWPerS_zero (s : ℝ) : lameWPerS s 0 = 2 ^ s := by
  unfold lameWPerS
  have h : (∑ i : Fin 3, pVec 0 i ^ 2) = 0 := by
    rw [Fin.sum_univ_three, pVec_zero, pVec_one, pVec_two]
    norm_num
  rw [h, add_zero, Real.one_rpow, mul_one]

/-- Вес третьей степени из Шага 5 совпадает с `lameWPerS 3`. -/
theorem wPerS_three_eq_wPer3 (p : Z3) : lameWPerS 3 p = wPer3 p := by
  unfold lameWPerS wPer3
  norm_num

/-- Вес `wPer` не превосходит `lameWPerS 3`. -/
theorem wPer_le_wPerS_three (p : Z3) : wPer p ≤ lameWPerS 3 p := by
  rw [wPerS_three_eq_wPer3]
  unfold wPer wPer3
  have h : (0 : ℝ) ≤ 1 + ∑ i, pVec p i ^ 2 := by
    have := Finset.sum_nonneg (fun i (_ : i ∈ Finset.univ) => sq_nonneg (pVec p i))
    linarith
  have h0 : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg (pVec p i)
  have h2 : (0 : ℝ) ≤ 1 + 2 * ∑ i, pVec p i ^ 2 := by linarith
  have h3 : (0 : ℝ) ≤ (1 + ∑ i, pVec p i ^ 2) ^ 2 := sq_nonneg _
  nlinarith [mul_nonneg h3 h2]

/-- Из суммируемости с весом `lameWPerS 3` следует весовая суммируемость `WA1`:
для коэффициентов Фурье `c p = fourierCoeffCube f p` из `SmoothExtension.lean`
это даёт `Summable (wPer p * ‖fourierCoeffCube f p‖)`. -/
theorem summable_wPer_of_summable_wPerS_three {c : Z3 → ℂ}
    (h : Summable fun p : Z3 => lameWPerS 3 p * ‖c p‖) :
    Summable fun p : Z3 => wPer p * ‖c p‖ :=
  Summable.of_nonneg_of_le
    (fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
    (fun p => mul_le_mul_of_nonneg_right (wPer_le_wPerS_three p) (norm_nonneg _)) h

-- ============================================================================
-- Шаг 8: гладкость коэффициентов и коэффициенты Фурье
-- ============================================================================

/-- Вес `wPer` не превосходит `wPerS 3` из `SmoothExtension.lean`. -/
theorem wPer_le_wPerS_three' (p : Z3) : wPer p ≤ wPerS 3 p := by
  unfold wPer wPerS pSq
  have h0 : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 :=
    Finset.sum_nonneg fun i _ => sq_nonneg (pVec p i)
  have h2 : (0 : ℝ) ≤ 1 + 2 * ∑ i, pVec p i ^ 2 := by linarith
  have h3 : (0 : ℝ) ≤ (1 + ∑ i, pVec p i ^ 2) ^ 2 := sq_nonneg _
  norm_num
  nlinarith [mul_nonneg h3 h2]

/-- **Принадлежность коэффициентов Фурье весу `WA1`** для гладкого финитного
поля (следствие `SmoothExtension.fourierCoeffCube_mem_WPerS`). -/
theorem fourierCoeffCube_mem_WA1 (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) :
    Summable fun p : Z3 => wPer p * ‖fourierCoeffCube g p‖ :=
  Summable.of_nonneg_of_le
    (fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
    (fun p => mul_le_mul_of_nonneg_right (wPer_le_wPerS_three' p) (norm_nonneg _))
    (fourierCoeffCube_mem_WPerS 3 g hg hc)

/-- `μ^{-1/2}` гладкая при гладкой положительной `μ`. -/
theorem contDiff_muInvSqrt_top (mu : X → ℝ) (hm : ContDiff ℝ (⊤ : ℕ∞) mu)
    (hmu : ∀ x, 0 < mu x) : ContDiff ℝ (⊤ : ℕ∞) (muInvSqrt mu) := by
  unfold muInvSqrt
  exact hm.rpow_const_of_ne (fun x => ne_of_gt (hmu x))

/-- Координатная производная гладкого поля гладка. -/
theorem contDiff_lameCoordDerivS (mu : X → ℝ) (hm : ContDiff ℝ (⊤ : ℕ∞) mu) (i : Fin 3) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => lameCoordDerivS mu i x) := by
  have h1 : ContDiff ℝ (⊤ : ℕ∞) (fderiv ℝ mu) :=
    hm.fderiv_right (m := (⊤ : ℕ∞)) (by simp)
  have h2 : ContDiff ℝ (⊤ : ℕ∞) (fun _ : X => coordVector i) := contDiff_const
  have h3 := h1.clm_apply h2
  simpa [lameCoordDerivS] using h3

/-- Гладкость `A₁^φ`. -/
theorem contDiff_lameA1Phi (lam mu : X → ℝ) (hl : ContDiff ℝ (⊤ : ℕ∞) lam)
    (hm : ContDiff ℝ (⊤ : ℕ∞) mu) (hmu : ∀ x, 0 < mu x)
    (hL : ∀ x, lam x + 2 * mu x ≠ 0) (i : Fin 3) (j : Fin 4) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => lameA1Phi lam mu i j x) := by
  unfold lameA1Phi
  have h2mu : ContDiff ℝ (⊤ : ℕ∞) (fun x : X => (2 : ℝ) * mu x) :=
    contDiff_const.mul hm
  refine ContDiff.add ?_ ?_
  · split_ifs
    · have h1 : ContDiff ℝ (⊤ : ℕ∞) (fun x => (2 : ℝ) * (lam x + 2 * mu x)⁻¹) :=
        contDiff_const.mul ((hl.add h2mu).inv hL)
      have h2 := contDiff_lameCoordDerivS mu hm i
      exact h1.mul h2
    · exact contDiff_const
  · split_ifs
    · have h1 : ContDiff ℝ (⊤ : ℕ∞) (fun x => (lam x + mu x) / (lam x + 2 * mu x)) :=
        (hl.add hm).div (hl.add h2mu) hL
      exact h1.mul (contDiff_muInvSqrt_top mu hm hmu)
    · exact contDiff_const

/-- Гладкость `M₀^φ`. -/
theorem contDiff_lameM0Phi (lam mu : X → ℝ) (hl : ContDiff ℝ (⊤ : ℕ∞) lam)
    (hm : ContDiff ℝ (⊤ : ℕ∞) mu) (hmu : ∀ x, 0 < mu x)
    (hL : ∀ x, lam x + 2 * mu x ≠ 0) (j : Fin 4) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => lameM0Phi lam mu j x) := by
  unfold lameM0Phi
  refine ContDiff.sum fun i _ => ?_
  split_ifs
  · have h1 : ContDiff ℝ (⊤ : ℕ∞)
        (fun x => (mu x - lam x) / (2 * (lam x + 2 * mu x))) :=
      (hm.sub hl).div (contDiff_const.mul (hl.add (contDiff_const.mul hm)))
        (fun x => mul_ne_zero two_ne_zero (hL x))
    have h2 : ContDiff ℝ (⊤ : ℕ∞) (fun x => muInvSqrt mu x / mu x) :=
      (contDiff_muInvSqrt_top mu hm hmu).div hm (fun x => ne_of_gt (hmu x))
    have h3 := contDiff_lameCoordDerivS mu hm i
    exact h1.mul h2 |>.mul h3
  · exact contDiff_const

/-- **Гладкость разности `A₁^φ - A₁^φ(λ₀,μ₀)`** при постоянном фоне. -/
theorem contDiff_lameA1Phi_sub_const (lam mu : X → ℝ) (lam0 mu0 : ℝ)
    (hl : ContDiff ℝ (⊤ : ℕ∞) lam) (hm : ContDiff ℝ (⊤ : ℕ∞) mu)
    (hmu : ∀ x, 0 < mu x) (hL : ∀ x, lam x + 2 * mu x ≠ 0)
    (hmu0 : 0 < mu0) (hL0 : lam0 + 2 * mu0 ≠ 0) (i : Fin 3) (j : Fin 4) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => lameA1Phi lam mu i j x
      - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x) :=
  (contDiff_lameA1Phi lam mu hl hm hmu hL i j).sub
    (contDiff_lameA1Phi (fun _ => lam0) (fun _ => mu0) contDiff_const contDiff_const
      (fun _ => hmu0) (fun _ => hL0) i j)

/-- **Гладкость разности `M₀^φ - M₀^φ(λ₀,μ₀)`** при постоянном фоне. -/
theorem contDiff_lameM0Phi_sub_const (lam mu : X → ℝ) (lam0 mu0 : ℝ)
    (hl : ContDiff ℝ (⊤ : ℕ∞) lam) (hm : ContDiff ℝ (⊤ : ℕ∞) mu)
    (hmu : ∀ x, 0 < mu x) (hL : ∀ x, lam x + 2 * mu x ≠ 0)
    (hmu0 : 0 < mu0) (hL0 : lam0 + 2 * mu0 ≠ 0) (j : Fin 4) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => lameM0Phi lam mu j x
      - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x) :=
  (contDiff_lameM0Phi lam mu hl hm hmu hL j).sub
    (contDiff_lameM0Phi (fun _ => lam0) (fun _ => mu0) contDiff_const contDiff_const
      (fun _ => hmu0) (fun _ => hL0) j)

-- ============================================================================
-- Шаг 9: покомпонентные и линейные леммы для `v`-строк
-- ============================================================================

/-- Базисное разложение поля: `∑ vⱼ eⱼ = v`. -/
theorem sum_smul_coordVector_full (v : V) :
    ∑ j : Fin 3, v j • coordVector j = v := by
  apply withLp_ext_coord
  intro k
  rw [WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
  · rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_left rfl, mul_one]
  · intro j _ hjk
    rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_right (fun h => hjk h.symm),
      mul_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

/-- Производная компоненты: `∂ᵢ uₖ = (∂ᵢ u)ₖ`. -/
theorem coordDeriv_apply (u : X → V) (i k : Fin 3) (x : X)
    (hu : DifferentiableAt ℝ u x) :
    lameCoordDerivS (fun y => u y k) i x = (fderiv ℝ u x (coordVector i)) k := by
  rw [lameCoordDerivS]
  conv_lhs =>
    rw [show (fun y : X => u y k) = (fun w : V => w k) ∘ u from rfl]
  rw [show (fun w : V => w k) = PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 3 => ℝ) k from rfl]
  rw [fderiv_comp (x := x)]
  · rw [ContinuousLinearMap.fderiv]
    rfl
  · exact (PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 3 => ℝ) k).differentiableAt
  · exact hu

/-- Компонента векторного лапласиана есть скалярный лапласиан компоненты. -/
theorem laplaceV_apply_eq_laplaceS' (u : X → V) (hu: ContDiff ℝ 2 u) (x : X) (k : Fin 3) :
    laplaceV u x k = laplaceS (fun y => u y k) x := by
  have hcomp : laplaceV u x k
      = ∑ i, fderiv ℝ (fun y => fderiv ℝ u y (coordVector i) k) x (coordVector i) := by
    unfold laplaceV
    rw [WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
    · rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_left rfl, mul_one]
    · intro j _ hjk
      rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_right (fun h => hjk h.symm),
        mul_zero]
    · intro hk
      exact absurd (Finset.mem_univ k) hk
  rw [hcomp]
  unfold laplaceS
  refine Finset.sum_congr rfl fun i _ => ?_
  have hfun : (fun y => fderiv ℝ u y (coordVector i) k)
      = fun y => fderiv ℝ (fun y => u y k) y (coordVector i) := by
    funext y
    exact (coordDeriv_apply u i k y (hu.differentiable (by norm_num) y)).symm
  rw [hfun]

/-- `dotGrad` аддитивен по полю. -/
theorem dotGrad_field_add (f : X → ℝ) (v w : X → V) (x : X) :
    dotGrad f (v + w) x = dotGrad f v x + dotGrad f w x := by
  unfold dotGrad
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun k _ => by rw [Pi.add_apply, PiLp.add_apply]; ring

/-- `dotGrad` однороден по полю. -/
theorem dotGrad_field_smul (f : X → ℝ) (c : ℝ) (v : X → V) (x : X) :
    dotGrad f (c • v) x = c * dotGrad f v x := by
  unfold dotGrad
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by rw [Pi.smul_apply, PiLp.smul_apply, smul_eq_mul]; ring

/-- `Q₀` аддитивен по полю. -/
theorem Q0_add (mu : X → ℝ) (v w : X → V) (x : X) :
    Q0 mu (v + w) x = Q0 mu v x + Q0 mu w x := by
  apply withLp_ext_coord
  intro k
  unfold Q0
  rw [dotGrad_field_add]
  simp only [Pi.add_apply, PiLp.add_apply, add_smul, smul_add]
  abel

/-- `Q₀` однороден по полю. -/
theorem Q0_smul (mu : X → ℝ) (c : ℝ) (v : X → V) (x : X) :
    Q0 mu (c • v) x = c • Q0 mu v x := by
  apply withLp_ext_coord
  intro k
  unfold Q0
  rw [dotGrad_field_smul]
  simp only [Pi.smul_apply, PiLp.smul_apply, smul_eq_mul]
  simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  ring

-- ============================================================================
-- Шаг 10: `v`-строка матричной формы
-- ============================================================================

/-- Коэффициент `c_k` при `Δφ` в `v`-строке. -/
def lameCk (lam mu : X → ℝ) (k : Fin 3) (x : X) : ℝ :=
  ((lam x + 2 * mu x) / (2 * mu x) - 2) * muInvSqrt mu x * lameCoordDerivS mu k x

/-- `A₁` `v`-строк (без вычитания `φ`-строки). -/
def lameA1V (lam mu : X → ℝ) (i : Fin 3) (k : Fin 3) (j : Fin 4) (x : X) : ℝ :=
  (if j = Fin.last 3 then
      (muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
        - 2 * muInvSqrt mu x
            * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i)
    else 0)
  + (if j = Fin.castSucc i then
      ((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x
    else 0)

/-- `M₀` `v`-строк (без вычитания `φ`-строки). -/
def lameM0V (lam mu : X → ℝ) (k : Fin 3) (j : Fin 4) (x : X) : ℝ :=
  Fin.lastCases 0 (fun j' =>
    muInvSqrt mu x
        * ((mu x * laplaceS (muInvSqrt mu) x + dotGrad mu (gradS (muInvSqrt mu)) x)
            * (if k = j' then 1 else 0)
          + lameCoordDerivS (muInvSqrt mu) k x * lameCoordDerivS mu j' x)
      - fderiv ℝ (fderiv ℝ (logMu mu)) x (coordVector k) (coordVector j')
      + ((lam x - mu x) / (2 * mu x)) * muInvSqrt mu x * lameCoordDerivS mu k x
          * lameCoordDerivS (muInvSqrt mu) j' x) j

/-- Компонента `Q₀` в координатах:
`Q₀(μ,v)ₖ = (μ Δμ^{-1/2} + ∇μ·∇μ^{-1/2}) vₖ + (∇μ·v) ∂ₖμ^{-1/2}`. -/
theorem Q0_apply (mu : X → ℝ) (v : X → V) (x : X) (k : Fin 3) :
    Q0 mu v x k = (mu x * laplaceS (muInvSqrt mu) x
        + dotGrad mu (gradS (muInvSqrt mu)) x) * v x k
      + (dotGrad mu v x) * lameCoordDerivS (muInvSqrt mu) k x := by
  unfold Q0
  rw [PiLp.add_apply, PiLp.add_apply, PiLp.smul_apply, PiLp.smul_apply, PiLp.smul_apply,
    smul_eq_mul, smul_eq_mul, smul_eq_mul]
  rw [gradS_apply, lameCoordDerivS]
  ring

/-- Вторая производная скалярной функции: `d/dw [∂ᵥ f] = (D²f).flip v`. -/
theorem lameFderivApplyHess (f : X → ℝ) (hf : ContDiff ℝ 2 f) (v x : X) :
    fderiv ℝ (fun w => fderiv ℝ f w v) x = (fderiv ℝ (fderiv ℝ f) x).flip v := by
  have hc : DifferentiableAt ℝ (fderiv ℝ f) x :=
    (hf.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num) _
  have hclm : DifferentiableAt ℝ (ContinuousLinearMap.apply ℝ ℝ v) ((fderiv ℝ f) x) :=
    ContinuousLinearMap.differentiableAt _
  have hfun : (fun w => fderiv ℝ f w v)
      = (ContinuousLinearMap.apply ℝ ℝ v) ∘ (fderiv ℝ f) := rfl
  rw [hfun, fderiv_comp (x := x) (g := ContinuousLinearMap.apply ℝ ℝ v) hclm hc]
  rw [ContinuousLinearMap.fderiv]
  rfl

/-- Компонента `hessMulGrad` в координатах: `(∇²f w)ₖ = ∑ⱼ ∂ₖ∂ⱼf wⱼ`. -/
theorem hessMulGrad_apply (f : X → ℝ) (hf : ContDiff ℝ 2 f) (w : X → V) (x : X)
    (k : Fin 3) :
    hessMulGrad f w x k
      = ∑ j, fderiv ℝ (fderiv ℝ f) x (coordVector k) (coordVector j) * w x j := by
  unfold hessMulGrad
  rw [sum_smul_coordVector_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [lameFderivApplyHess f hf]
  rfl

-- ============================================================================
-- Шаг 11: сборочная v-строка
-- ============================================================================

/-- Вспомогательное: `A₁ᵛ`-вклад при фиксированном `i`. -/
theorem sum_lameA1V_apply (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) (k i : Fin 3) :
    ∑ j : Fin 4, lameA1V lam mu i k j x * lameCoordDerivS (fun y => potVec v φ y j) i x
      = ((muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
          - 2 * muInvSqrt mu x
              * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i))
          * lameCoordDerivS φ i x
        + (((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x)
            * lameCoordDerivS (fun y => v y i) i x := by
  unfold lameA1V
  rw [show (fun j : Fin 4 => ((if j = Fin.last 3 then
        (muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
          - 2 * muInvSqrt mu x * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i)
      else 0)
      + (if j = Fin.castSucc i then
          ((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x
        else 0)) * lameCoordDerivS (fun y => potVec v φ y j) i x)
      = fun j : Fin 4 =>
        (if j = Fin.last 3 then
          (muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
            - 2 * muInvSqrt mu x * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i)
        else 0) * lameCoordDerivS (fun y => potVec v φ y j) i x
        + (if j = Fin.castSucc i then
            ((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x
          else 0) * lameCoordDerivS (fun y => potVec v φ y j) i x from
    funext fun j => add_mul _ _ _]
  rw [Finset.sum_add_distrib]
  rw [show (∑ j : Fin 4, (if j = Fin.last 3 then
          (muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
            - 2 * muInvSqrt mu x * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i)
        else 0) * lameCoordDerivS (fun y => potVec v φ y j) i x)
      = ((muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
            - 2 * muInvSqrt mu x
              * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i))
          * lameCoordDerivS φ i x from by
    rw [show ((muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
            - 2 * muInvSqrt mu x
              * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i))
          * lameCoordDerivS φ i x
        = ((muInvSqrt mu x / mu x) * lameCoordDerivS mu k x * lameCoordDerivS mu i x
            - 2 * muInvSqrt mu x
              * fderiv ℝ (fderiv ℝ mu) x (coordVector k) (coordVector i))
          * lameCoordDerivS (fun y => potVec v φ y (Fin.last 3)) i x from by
      rw [show (fun y => potVec v φ y (Fin.last 3)) = φ from funext fun y => potVec_last v φ y]]
    exact sum_ite_mul _ _ _]
  rw [show (∑ j : Fin 4, (if j = Fin.castSucc i then
            ((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x
          else 0) * lameCoordDerivS (fun y => potVec v φ y j) i x)
      = (((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x)
          * lameCoordDerivS (fun y => v y i) i x from by
    rw [show (((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x)
          * lameCoordDerivS (fun y => v y i) i x
        = (((lam x - mu x) / (2 * mu x)) * (muInvSqrt mu x) ^ 2 * lameCoordDerivS mu k x)
          * lameCoordDerivS (fun y => potVec v φ y (Fin.castSucc i)) i x from by
      rw [show (fun y => potVec v φ y (Fin.castSucc i)) = (fun y => v y i) from
        funext fun y => potVec_castSucc v φ y i]]
    exact sum_ite_mul _ _ _]

/-- Вспомогательное: `M₀ᵛ`-вклад. -/
theorem sum_lameM0V_apply (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (_hv : ContDiff ℝ 2 v) (k : Fin 3) :
    ∑ j : Fin 4, lameM0V lam mu k j x * potVec v φ x j
      = muInvSqrt mu x * (mu x * laplaceS (muInvSqrt mu) x
          + dotGrad mu (gradS (muInvSqrt mu)) x) * v x k
        + muInvSqrt mu x * lameCoordDerivS (muInvSqrt mu) k x * dotGrad mu v x
        - hessMulGrad (logMu mu) v x k
        + ((lam x - mu x) / (2 * mu x)) * muInvSqrt mu x * lameCoordDerivS mu k x
            * dotGrad (muInvSqrt mu) v x := by
  have hlog : ContDiff ℝ 2 (logMu mu) := by
    unfold logMu
    exact hm.log (fun y => ne_of_gt (hmu y))
  have hcast : ∀ jj : Fin 3,
      lameM0V lam mu k (Fin.castSucc jj) x * potVec v φ x (Fin.castSucc jj)
        = (muInvSqrt mu x * (mu x * laplaceS (muInvSqrt mu) x
              + dotGrad mu (gradS (muInvSqrt mu)) x)) * ((if k = jj then 1 else 0) * v x jj)
          + (muInvSqrt mu x * lameCoordDerivS (muInvSqrt mu) k x)
              * (fderiv ℝ mu x (coordVector jj) * v x jj)
          - fderiv ℝ (fderiv ℝ (logMu mu)) x (coordVector k) (coordVector jj) * v x jj
          + (((lam x - mu x) / (2 * mu x)) * muInvSqrt mu x * lameCoordDerivS mu k x)
              * (fderiv ℝ (muInvSqrt mu) x (coordVector jj) * v x jj) := by
    intro jj
    rw [lameM0V, Fin.lastCases_castSucc, potVec_castSucc]
    simp only [lameCoordDerivS]
    ring
  have hlast : lameM0V lam mu k (Fin.last 3) x * potVec v φ x (Fin.last 3) = 0 := by
    rw [lameM0V, Fin.lastCases_last, potVec_last, zero_mul]
  rw [Fin.sum_univ_castSucc, Finset.sum_congr rfl (fun jj _ => hcast jj), hlast, add_zero]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib]
  have hdelta : ∑ jj : Fin 3,
        (muInvSqrt mu x * (mu x * laplaceS (muInvSqrt mu) x
            + dotGrad mu (gradS (muInvSqrt mu)) x)) * ((if k = jj then 1 else 0) * v x jj)
      = muInvSqrt mu x * (mu x * laplaceS (muInvSqrt mu) x
          + dotGrad mu (gradS (muInvSqrt mu)) x) * v x k := by
    rw [Finset.sum_eq_single k]
    · rw [ite_eq_left rfl, one_mul]
    · intro jj _ hjk
      rw [ite_eq_right (fun h : k = jj => hjk h.symm), zero_mul, mul_zero]
    · intro hk
      exact absurd (Finset.mem_univ k) hk
  have hmu : ∑ jj : Fin 3,
        (muInvSqrt mu x * lameCoordDerivS (muInvSqrt mu) k x)
          * (fderiv ℝ mu x (coordVector jj) * v x jj)
      = muInvSqrt mu x * lameCoordDerivS (muInvSqrt mu) k x * dotGrad mu v x := by
    rw [dotGrad, ← Finset.mul_sum]
  have hlogsum : ∑ jj : Fin 3,
        fderiv ℝ (fderiv ℝ (logMu mu)) x (coordVector k) (coordVector jj) * v x jj
      = hessMulGrad (logMu mu) v x k := by
    rw [hessMulGrad_apply (logMu mu) hlog v x k]
  have hgamma : ∑ jj : Fin 3,
        (((lam x - mu x) / (2 * mu x)) * muInvSqrt mu x * lameCoordDerivS mu k x)
          * (fderiv ℝ (muInvSqrt mu) x (coordVector jj) * v x jj)
      = ((lam x - mu x) / (2 * mu x)) * muInvSqrt mu x * lameCoordDerivS mu k x
          * dotGrad (muInvSqrt mu) v x := by
    rw [dotGrad, ← Finset.mul_sum]
  rw [hdelta, hmu, hlogsum, hgamma]

-- ============================================================================
-- Шаг 12: 4-компонентный вектор `W = (v₀, v₁, v₂, φ)` и финальная 4×4 форма
-- ============================================================================

/-- 4-компонентный вектор потенциалов: `W ⱼ = v ⱼ` для `j < 3`, `W ₃ = φ`. -/
def W (v : X → V) (φ : X → ℝ) (y : X) (k : Fin 4) : ℝ :=
  Fin.lastCases (φ y) (fun i => v y i) k

/-- `W` совпадает с упаковкой `potVec`. -/
theorem W_eq_potVec (v : X → V) (φ : X → ℝ) (y : X) : W v φ y = potVec v φ y := rfl

@[simp] theorem W_castSucc (v : X → V) (φ : X → ℝ) (y : X) (i : Fin 3) :
    W v φ y i.castSucc = v y i :=
  Fin.lastCases_castSucc i

@[simp] theorem W_last (v : X → V) (φ : X → ℝ) (y : X) :
    W v φ y (Fin.last 3) = φ y :=
  Fin.lastCases_last

/-- Хвост `φ`-строки без лапласиана: `phiRow = Δφ + phiRowTail`. -/
def phiRowTail (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) : ℝ :=
  ∑ i : Fin 3, ∑ j : Fin 4, lameA1Phi lam mu i j x * lameCoordDerivS (fun y => potVec v φ y j) i x +
  ∑ j : Fin 4, lameM0Phi lam mu j x * potVec v φ x j

/-- Разложение `φ`-строки: `phiRow = Δφ + phiRowTail`. -/
theorem phiRow_eq_laplace_add_tail (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) :
    phiRow lam mu v φ x = laplaceS φ x + phiRowTail lam mu v φ x := by
  unfold phiRow phiRowTail
  ring

/-- Обобщенный коэффициент `A₁`: `lameA1(i,k,j)` собирает `lameA1Phi` для `k = 3`
и `lameA1V` для `k < 3`. В `v`-строках (`k = castSucc k'`) вычтена доля `φ`-строки
с множителем `c_{k'}`: это и есть подстановка `Δφ` из `φ`-уравнения, после которой
`v`-строка равна `PotentialSystemV` (с точностью до кратного `phiRow`). -/
def lameA1 (lam mu : X → ℝ) (i : Fin 3) (k : Fin 4) (j : Fin 4) (x : X) : ℝ :=
  Fin.lastCases
    (lameA1Phi lam mu i j x)
    (fun k' => lameA1V lam mu i k' j x - lameCk lam mu k' x * lameA1Phi lam mu i j x)
    k

/-- Обобщенный коэффициент `M₀`: `lameM0(k,j)` собирает `lameM0Phi` для `k = 3`
и `lameM0V` для `k < 3`; в `v`-строках вычтена доля `φ`-строки с множителем `c_{k'}`. -/
def lameM0 (lam mu : X → ℝ) (k : Fin 4) (j : Fin 4) (x : X) : ℝ :=
  Fin.lastCases
    (lameM0Phi lam mu j x)
    (fun k' => lameM0V lam mu k' j x - lameCk lam mu k' x * lameM0Phi lam mu j x)
    k

/-- `k = 3`: матричная строка есть `phiRow`. -/
theorem matrixRow_last (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) :
    laplaceS (fun y => W v φ y (Fin.last 3)) x +
      ∑ i : Fin 3, ∑ j : Fin 4, lameA1 lam mu i (Fin.last 3) j x *
        lameCoordDerivS (fun y => W v φ y j) i x +
      ∑ j : Fin 4, lameM0 lam mu (Fin.last 3) j x * W v φ x j
    = phiRow lam mu v φ x := by
  have hW : (fun y => W v φ y (Fin.last 3)) = φ := funext fun y => W_last v φ y
  rw [hW]
  simp only [W_eq_potVec, lameA1, lameM0, Fin.lastCases_last, phiRow]

/-- Координата градиента `μ^{-1/2}` через `∇μ` (без степени `μ^{-3/2}`). -/
theorem fderiv_muInvSqrt_coord' (mu : X → ℝ) (x : X) (hm : ContDiff ℝ 2 mu)
    (hmu : ∀ y, 0 < mu y) (j : Fin 3) :
    fderiv ℝ (muInvSqrt mu) x (coordVector j)
      = -(1 / 2) * (muInvSqrt mu x / mu x) * fderiv ℝ mu x (coordVector j) := by
  have h := gradS_muInvSqrt mu x hm hmu
  have h2 := congrArg (fun w : V => w j) h
  simpa only [gradS_apply, PiLp.smul_apply, smul_eq_mul] using h2

/-- Дивергенция как сумма производных компонент:
`∑ᵢ ∂ᵢvᵢ = div v`. -/
theorem sum_fderiv_component_eq_divV (v : X → V) (x : X) (hv : DifferentiableAt ℝ v x) :
    ∑ i : Fin 3, (fderiv ℝ (fun y => v y i) x) (coordVector i) = divV v x := by
  rw [divV]
  refine Finset.sum_congr rfl fun i _ => ?_
  simpa only [lameCoordDerivS] using (coordDeriv_apply v i i x hv)

/-- **v-строка без подстановки**: компонента `k` матричной `v`-строки равна
`PotentialSystemV k - c_k Δφ`. -/
theorem potentialV_eq_vRow (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 2 v) (k : Fin 3) :
    laplaceS (fun y => v y k) x +
      ∑ i : Fin 3, ∑ j : Fin 4, lameA1V lam mu i k j x * lameCoordDerivS (fun y => potVec v φ y j) i x +
      ∑ j : Fin 4, lameM0V lam mu k j x * potVec v φ x j
    = PotentialSystemV lam mu v φ x k - lameCk lam mu k x * laplaceS φ x := by
  rw [Finset.sum_congr rfl (fun i _ => sum_lameA1V_apply lam mu v φ x k i)]
  rw [sum_lameM0V_apply lam mu v φ x hm hmu hv k]
  rw [← laplaceV_apply_eq_laplaceS' v hv x k]
  have hlog : ContDiff ℝ 2 (logMu mu) := by
    unfold logMu
    exact hm.log (fun y => ne_of_gt (hmu y))
  have hA1 : ∑ i : Fin 3,
        (((muInvSqrt mu x / mu x * lameCoordDerivS mu k x * lameCoordDerivS mu i x
              - 2 * muInvSqrt mu x * ((fderiv ℝ (fderiv ℝ mu) x) (coordVector k)) (coordVector i)) *
            lameCoordDerivS φ i x)
          + (lam x - mu x) / (2 * mu x) * muInvSqrt mu x ^ 2 * lameCoordDerivS mu k x *
              lameCoordDerivS (fun y => (v y).ofLp i) i x)
      = (muInvSqrt mu x / mu x * lameCoordDerivS mu k x) * dotGrad mu (gradS φ) x
        - 2 * muInvSqrt mu x * hessMulGrad mu (gradS φ) x k
        + ((lam x - mu x) / (2 * mu x) * muInvSqrt mu x ^ 2 * lameCoordDerivS mu k x)
            * divV v x := by
    rw [Finset.sum_add_distrib]
    have h1 : ∑ i : Fin 3,
          (muInvSqrt mu x / mu x * lameCoordDerivS mu k x * lameCoordDerivS mu i x
              - 2 * muInvSqrt mu x * ((fderiv ℝ (fderiv ℝ mu) x) (coordVector k)) (coordVector i)) *
            lameCoordDerivS φ i x
        = (muInvSqrt mu x / mu x * lameCoordDerivS mu k x) * dotGrad mu (gradS φ) x
          - 2 * muInvSqrt mu x * hessMulGrad mu (gradS φ) x k := by
      rw [show ∑ i : Fin 3,
          (muInvSqrt mu x / mu x * lameCoordDerivS mu k x * lameCoordDerivS mu i x
              - 2 * muInvSqrt mu x * ((fderiv ℝ (fderiv ℝ mu) x) (coordVector k)) (coordVector i)) *
            lameCoordDerivS φ i x
        = ∑ i : Fin 3,
          ((muInvSqrt mu x / mu x * lameCoordDerivS mu k x) * (lameCoordDerivS mu i x * lameCoordDerivS φ i x)
            - (2 * muInvSqrt mu x) * (((fderiv ℝ (fderiv ℝ mu) x) (coordVector k)) (coordVector i) * lameCoordDerivS φ i x))
        from Finset.sum_congr rfl (fun i _ => by ring)]
      rw [Finset.sum_sub_distrib]
      congr 1
      · rw [← Finset.mul_sum]
        congr 1
        rw [dotGrad]
        exact Finset.sum_congr rfl fun i _ => by simp only [lameCoordDerivS, gradS_apply]
      · rw [← Finset.mul_sum]
        congr 1
        rw [hessMulGrad_apply mu hm (gradS φ) x k]
        exact Finset.sum_congr rfl fun i _ => by simp only [lameCoordDerivS, gradS_apply]
    have h2 : ∑ i : Fin 3,
          (lam x - mu x) / (2 * mu x) * muInvSqrt mu x ^ 2 * lameCoordDerivS mu k x *
              lameCoordDerivS (fun y => (v y).ofLp i) i x
        = ((lam x - mu x) / (2 * mu x) * muInvSqrt mu x ^ 2 * lameCoordDerivS mu k x)
            * divV v x := by
      rw [← Finset.mul_sum]
      congr 1
      exact sum_fderiv_component_eq_divV v x (hv.differentiable (by norm_num) x)
    rw [h1, h2]
  rw [hA1]
  have h3 : dotGrad (muInvSqrt mu) v x
      = -(1 / 2) * (muInvSqrt mu x / mu x) * dotGrad mu v x := by
    rw [dotGrad, dotGrad, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [fderiv_muInvSqrt_coord' mu x hm hmu]
    ring
  rw [h3]
  rw [PotentialSystemV]
  simp only [WithLp.ofLp_add, WithLp.ofLp_sub, Pi.add_apply, Pi.sub_apply,
    WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul]
  rw [Q0_apply, hessMulGrad_apply (logMu mu) hlog v x k, hessMulGrad_apply mu hm (gradS φ) x k]
  rw [divV_muInvSqrt_smul mu v x hm hmu (hv.of_le (by norm_num))]
  simp only [dotGrad, gradS_apply, lameCk, lameCoordDerivS]
  rw [fderiv_muInvSqrt_coord' mu x hm hmu]
  ring

/-- **v-строка с подстановкой**: после вычитания доли `φ`-строки `v`-строка равна
`PotentialSystemV k - c_k phiRow`. -/
theorem matrixRow_castSucc (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 2 v) (k : Fin 3) :
    laplaceS (fun y => W v φ y (Fin.castSucc k)) x +
      ∑ i : Fin 3, ∑ j : Fin 4, lameA1 lam mu i (Fin.castSucc k) j x *
        lameCoordDerivS (fun y => W v φ y j) i x +
      ∑ j : Fin 4, lameM0 lam mu (Fin.castSucc k) j x * W v φ x j
    = PotentialSystemV lam mu v φ x k - lameCk lam mu k x * phiRow lam mu v φ x := by
  have hA : ∑ i : Fin 3, ∑ j : Fin 4,
        (lameA1V lam mu i k j x - lameCk lam mu k x * lameA1Phi lam mu i j x) *
          lameCoordDerivS (fun y => potVec v φ y j) i x
      = (∑ i : Fin 3, ∑ j : Fin 4, lameA1V lam mu i k j x * lameCoordDerivS (fun y => potVec v φ y j) i x)
        - lameCk lam mu k x *
          (∑ i : Fin 3, ∑ j : Fin 4, lameA1Phi lam mu i j x * lameCoordDerivS (fun y => potVec v φ y j) i x) := by
    simp only [Finset.mul_sum]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hM : ∑ j : Fin 4, (lameM0V lam mu k j x - lameCk lam mu k x * lameM0Phi lam mu j x) * potVec v φ x j
      = (∑ j : Fin 4, lameM0V lam mu k j x * potVec v φ x j)
        - lameCk lam mu k x * (∑ j : Fin 4, lameM0Phi lam mu j x * potVec v φ x j) := by
    simp only [Finset.mul_sum]
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hrow : (laplaceS (fun y => W v φ y (Fin.castSucc k)) x +
      ∑ i : Fin 3, ∑ j : Fin 4, lameA1 lam mu i (Fin.castSucc k) j x *
        lameCoordDerivS (fun y => W v φ y j) i x +
      ∑ j : Fin 4, lameM0 lam mu (Fin.castSucc k) j x * W v φ x j)
      = (laplaceS (fun y => v y k) x +
          ∑ i : Fin 3, ∑ j : Fin 4, lameA1V lam mu i k j x * lameCoordDerivS (fun y => potVec v φ y j) i x +
          ∑ j : Fin 4, lameM0V lam mu k j x * potVec v φ x j)
        - lameCk lam mu k x * phiRowTail lam mu v φ x := by
    simp only [lameA1, lameM0, Fin.lastCases_castSucc, W_eq_potVec]
    rw [hA, hM]
    rw [show laplaceS (fun y => potVec v φ y (Fin.castSucc k)) x = laplaceS (fun y => v y k) x from by
      rw [show (fun y => potVec v φ y (Fin.castSucc k)) = (fun y => v y k) from funext fun y => potVec_castSucc v φ y k]]
    simp only [phiRowTail]
    ring
  rw [hrow, potentialV_eq_vRow lam mu v φ x hm hmu hv k]
  have hphi := phiRow_eq_laplace_add_tail lam mu v φ x
  rw [hphi]
  ring

/-- **Финальная сборка**: 4×4 матричная форма потенциальной системы Ламэ
эквивалентна паре `(PotentialSystemV, PotentialSystemPhi) = (0, 0)`.
`φ`-строка матрицы есть `phiRow`, `v`-строки --- `PotentialSystemV k - c_k phiRow`;
подстановка `Δφ` из `φ`-уравнения (`hS : S_pot = 0`) вложена в коэффициенты
`lameA1`, `lameM0`. -/
theorem lame_potential_system_eq_matrix4 {lam mu : X → ℝ} {v : X → V} {φ : X → ℝ} {x : X}
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 2 v)
    (hL : lam x + 2 * mu x ≠ 0) (hS : S_pot lam mu v φ x = 0) :
    (PotentialSystemV lam mu v φ x = 0 ∧ PotentialSystemPhi lam mu v φ x = 0) ↔
    ∀ k : Fin 4, laplaceS (fun y => W v φ y k) x +
      ∑ i : Fin 3, ∑ j : Fin 4, lameA1 lam mu i k j x * lameCoordDerivS (fun y => W v φ y j) i x +
      ∑ j : Fin 4, lameM0 lam mu k j x * W v φ x j = 0 := by
  have hphi : phiRow lam mu v φ x = 0 :=
    (potentialPhi_eq_zero_iff_phiRow lam mu v φ x hm hmu (hv.of_le (by norm_num)) hL).mp hS
  constructor
  · rintro ⟨hV, -⟩
    intro k
    induction k using Fin.lastCases with
    | last =>
        rw [matrixRow_last]
        exact hphi
    | cast k' =>
        rw [matrixRow_castSucc lam mu v φ x hm hmu hv k']
        have hk : PotentialSystemV lam mu v φ x k' = 0 := by
          have := congrArg (fun w : V => w k') hV
          simpa using this
        rw [hk, hphi]
        ring
  · intro h
    have h3 : phiRow lam mu v φ x = 0 := by
      have := h (Fin.last 3)
      rwa [matrixRow_last] at this
    have hV : PotentialSystemV lam mu v φ x = 0 := by
      apply withLp_ext_coord
      intro k
      have hk := h (Fin.castSucc k)
      rw [matrixRow_castSucc lam mu v φ x hm hmu hv k, h3] at hk
      simpa using hk
    exact ⟨hV, (potentialPhi_eq_zero_iff_phiRow lam mu v φ x hm hmu (hv.of_le (by norm_num)) hL).mpr h3⟩

-- ============================================================================
-- Шаг 13: постоянная часть потенциала и масштабирование в `WPerS 6`
-- ============================================================================

/-- Весовая `ℓ¹`-норма коэффициентов `‖c‖_{WPerS s} = ∑ p, wPerS s p ‖c p‖`. -/
def wPerSNorm (s : ℕ) (c : Z3 → ℂ) : ℝ := ∑' p, wPerS s p * ‖c p‖

theorem pWave_zero (x : X) : pWave 0 x = 1 := by
  rw [pWave]
  have h : (∑ i : Fin 3, pVec 0 i * x i) = 0 := by
    rw [Fin.sum_univ_three]
    simp only [pVec_zero, pVec_one, pVec_two]
    norm_num
  rw [h]
  simp

theorem pi_single_apply_ne {c : ℂ} {p : Z3} (hp : p ≠ 0) :
    (Pi.single (0 : Z3) c : Z3 → ℂ) p = 0 := by
  simp [Pi.single, Function.update_of_ne hp]

theorem evalPerSeries_single (c : ℂ) (x : X) :
    evalPerSeries (Pi.single (0 : Z3) c) x = c := by
  rw [evalPerSeries]
  rw [tsum_eq_single 0]
  · rw [Pi.single_eq_same, pWave_zero, mul_one]
  · intro p hp
    rw [pi_single_apply_ne hp, zero_mul]

theorem wPerS_six_zero : wPerS 6 0 = 64 := by
  rw [wPerS]
  have h : pSq 0 = 0 := by
    rw [pSq, Fin.sum_univ_three]
    simp
  rw [h]
  norm_num

theorem wPerSNorm_single (s : ℕ) (c : ℂ) :
    wPerSNorm s (Pi.single (0 : Z3) c) = wPerS s 0 * ‖c‖ := by
  rw [wPerSNorm, tsum_eq_single 0]
  · rw [Pi.single_eq_same]
  · intro p hp
    rw [pi_single_apply_ne hp, norm_zero, mul_zero]

/-- Масштаб нулевой моды: `ε₀ = 1/(4096 (|c₀|+1))`. -/
def epsScale6 (c : ℝ) : ℝ := 1 / (4096 * (|c| + 1))

theorem epsScale6_pos (c : ℝ) : 0 < epsScale6 c := by
  unfold epsScale6
  positivity

/-- **Оценка постоянной моды.** При `|K| ≤ |c₀|+1` и `ε₀ = 1/(4096 (|c₀|+1))`
весовая норма постоянной моды удовлетворяет `4 ‖A₁^const‖ ≤ 1/16`
(вес нулевой моды `2^6 = 64`). -/
theorem four_mul_wPerSNorm_single_six_le (c0 K : ℝ) (hK : |K| ≤ |c0| + 1) :
    4 * wPerSNorm 6 (Pi.single (0 : Z3) (epsScale6 c0 * K : ℂ)) ≤ 1 / 16 := by
  rw [wPerSNorm_single, wPerS_six_zero]
  have hc0 : (0 : ℝ) < |c0| + 1 := by positivity
  have hε : 0 < epsScale6 c0 := epsScale6_pos c0
  have hnorm : ‖(epsScale6 c0 : ℂ) * (K : ℂ)‖ = epsScale6 c0 * |K| := by
    rw [← Complex.ofReal_mul, Complex.norm_real, Real.norm_eq_abs, abs_mul, abs_of_pos hε]
  rw [hnorm]
  have h1 : epsScale6 c0 * |K| ≤ epsScale6 c0 * (|c0| + 1) :=
    mul_le_mul_of_nonneg_left hK hε.le
  have h2 : epsScale6 c0 * (|c0| + 1) = 1 / 4096 := by
    unfold epsScale6
    field_simp
  nlinarith [h1, h2, hc0]

/-- **L1.2.** Постоянная мода плюс гладкое компактное возмущение с носителем в
кубе лежат в `WPerS s`, и периодический ряд с теми же коэффициентами совпадает
с `c + (2π)³ g` на кубе. -/
theorem const_add_pert_mem_WPerS (s : ℕ) (c : ℂ) (g : X → ℝ)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hsupp : tsupport g ⊆ Q_pi) :
    Summable (fun p => wPerS s p * ‖(Pi.single (0 : Z3) c : Z3 → ℂ) p + fourierCoeffCube g p‖) ∧
    ∀ x ∈ Q_pi, evalPerSeries (fun p => (Pi.single (0 : Z3) c : Z3 → ℂ) p + fourierCoeffCube g p) x
      = c + ((2 * Real.pi) ^ 3 : ℂ) * (g x : ℂ) := by
  have hc : HasCompactSupport g := hasCompactSupport_of_tsupport_subset_Q_pi hsupp
  have hgW : Summable fun p => wPerS s p * ‖fourierCoeffCube g p‖ :=
    fourierCoeffCube_mem_WPerS s g hg hc
  have hsingle : Summable fun p => wPerS s p * ‖(Pi.single (0 : Z3) c : Z3 → ℂ) p‖ :=
    summable_of_ne_finset_zero (s := {0}) fun p hp => by
      rw [Finset.mem_singleton] at hp
      rw [pi_single_apply_ne hp, norm_zero, mul_zero]
  constructor
  · refine Summable.of_nonneg_of_le (fun p => mul_nonneg (wPerS_pos s p).le (norm_nonneg _))
      (fun p => ?_) (hsingle.add hgW)
    calc wPerS s p * ‖(Pi.single (0 : Z3) c : Z3 → ℂ) p + fourierCoeffCube g p‖
        ≤ wPerS s p * (‖(Pi.single (0 : Z3) c : Z3 → ℂ) p‖ + ‖fourierCoeffCube g p‖) :=
          mul_le_mul_of_nonneg_left (norm_add_le _ _) (wPerS_pos s p).le
      _ = wPerS s p * ‖(Pi.single (0 : Z3) c : Z3 → ℂ) p‖ + wPerS s p * ‖fourierCoeffCube g p‖ := by ring
  · intro x hx
    have hsingle_n : Summable fun p => ‖(Pi.single (0 : Z3) c : Z3 → ℂ) p‖ :=
      summable_norm_of_wPerS hsingle
    have hg_n : Summable fun p => ‖fourierCoeffCube g p‖ := summable_norm_of_wPerS hgW
    change evalPerSeries ((Pi.single (0 : Z3) c : Z3 → ℂ) + fourierCoeffCube g) x
      = c + ((2 * Real.pi) ^ 3 : ℂ) * (g x : ℂ)
    rw [evalPerSeries_add hsingle_n hg_n x, evalPerSeries_single,
      eval_per_series_fourierCoeffCube_eq g hg hsupp hx]

/-- Масштабированная φ-строка `A₁`: постоянная мода `p = 0` плюс компактное
возмущение `ε (A₁^φ(λ,μ) - A₁^φ(λ₀,μ₀))`. -/
def lameA1_scaled (ε : ℝ) (lam mu : X → ℝ) (lam0 mu0 : ℝ) (i : Fin 3) (j : Fin 4) :
    Z3 → ℂ :=
  fun p => (Pi.single (0 : Z3) (ε * lameA1Phi (fun _ => lam0) (fun _ => mu0) i j 0 : ℂ) : Z3 → ℂ) p
    + fourierCoeffCube (fun x => ε * (lameA1Phi lam mu i j x
        - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x)) p

/-- Масштабированная φ-строка `M₀`. -/
def lameM0_scaled (ε : ℝ) (lam mu : X → ℝ) (lam0 mu0 : ℝ) (j : Fin 4) : Z3 → ℂ :=
  fun p => (Pi.single (0 : Z3) (ε * lameM0Phi (fun _ => lam0) (fun _ => mu0) j 0 : ℂ) : Z3 → ℂ) p
    + fourierCoeffCube (fun x => ε * (lameM0Phi lam mu j x
        - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x)) p

theorem ball_subset_Q_pi : Metric.ball (0 : X) (Real.pi / 2) ⊆ Q_pi := by
  intro x hx
  rw [Metric.mem_ball, dist_zero_right] at hx
  rw [mem_Q_pi]
  intro i
  have h : ‖x i‖ ≤ ‖x‖ := PiLp.norm_apply_le x i
  rw [Real.norm_eq_abs] at h
  have hpi : Real.pi / 2 < Real.pi := by linarith [Real.pi_pos]
  linarith

theorem lameA1_scaled_mem_WPerS6 (ε : ℝ) (lam mu : X → ℝ) (lam0 mu0 : ℝ)
    (hl : ContDiff ℝ (⊤ : ℕ∞) lam) (hm : ContDiff ℝ (⊤ : ℕ∞) mu)
    (hmu : ∀ x, 0 < mu x) (hL : ∀ x, lam x + 2 * mu x ≠ 0)
    (hmu0 : 0 < mu0) (hL0 : lam0 + 2 * mu0 ≠ 0)
    (S : Set X) (hS : IsClosed S) (hlam : ∀ x ∉ S, lam x = lam0) (hmu' : ∀ x ∉ S, mu x = mu0)
    (hSball : S ⊆ Metric.ball (0 : X) (Real.pi / 2)) (i : Fin 3) (j : Fin 4) :
    Summable (fun p => wPerS 6 p * ‖lameA1_scaled ε lam mu lam0 mu0 i j p‖) ∧
    ∀ x ∈ Q_pi, evalPerSeries (lameA1_scaled ε lam mu lam0 mu0 i j) x
      = (ε * lameA1Phi (fun _ => lam0) (fun _ => mu0) i j 0 : ℂ)
        + ((2 * Real.pi) ^ 3 : ℂ)
          * ((fun x => ε * (lameA1Phi lam mu i j x
              - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x)) x : ℂ) := by
  have hsupp0 : Function.support (fun x => ε * (lameA1Phi lam mu i j x
      - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x)) ⊆ S := by
    intro x hx
    rw [Function.mem_support] at hx
    by_cases hε : ε = 0
    · rw [hε, zero_mul] at hx
      exact absurd rfl hx
    · apply support_lameA1Phi_sub_const lam mu lam0 mu0 S hS hlam hmu' i j
      rw [Function.mem_support]
      intro h0
      exact hx (by rw [h0, mul_zero])
  have hsupp : tsupport (fun x => ε * (lameA1Phi lam mu i j x
      - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x)) ⊆ Q_pi :=
    (closure_minimal hsupp0 hS).trans (hSball.trans ball_subset_Q_pi)
  have hg : ContDiff ℝ (⊤ : ℕ∞) (fun x => ε * (lameA1Phi lam mu i j x
      - lameA1Phi (fun _ => lam0) (fun _ => mu0) i j x)) :=
    (contDiff_lameA1Phi_sub_const lam mu lam0 mu0 hl hm hmu hL hmu0 hL0 i j).const_smul ε
  exact const_add_pert_mem_WPerS 6 _ _ hg hsupp

theorem lameM0_scaled_mem_WPerS6 (ε : ℝ) (lam mu : X → ℝ) (lam0 mu0 : ℝ)
    (hl : ContDiff ℝ (⊤ : ℕ∞) lam) (hm : ContDiff ℝ (⊤ : ℕ∞) mu)
    (hmu : ∀ x, 0 < mu x) (hL : ∀ x, lam x + 2 * mu x ≠ 0)
    (hmu0 : 0 < mu0) (hL0 : lam0 + 2 * mu0 ≠ 0)
    (S : Set X) (hS : IsClosed S) (hlam : ∀ x ∉ S, lam x = lam0) (hmu' : ∀ x ∉ S, mu x = mu0)
    (hSball : S ⊆ Metric.ball (0 : X) (Real.pi / 2)) (j : Fin 4) :
    Summable (fun p => wPerS 6 p * ‖lameM0_scaled ε lam mu lam0 mu0 j p‖) ∧
    ∀ x ∈ Q_pi, evalPerSeries (lameM0_scaled ε lam mu lam0 mu0 j) x
      = (ε * lameM0Phi (fun _ => lam0) (fun _ => mu0) j 0 : ℂ)
        + ((2 * Real.pi) ^ 3 : ℂ)
          * ((fun x => ε * (lameM0Phi lam mu j x
              - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x)) x : ℂ) := by
  have hsupp0 : Function.support (fun x => ε * (lameM0Phi lam mu j x
      - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x)) ⊆ S := by
    intro x hx
    rw [Function.mem_support] at hx
    by_cases hε : ε = 0
    · rw [hε, zero_mul] at hx
      exact absurd rfl hx
    · apply support_lameM0Phi_sub_const lam mu lam0 mu0 S hS hlam hmu' j
      rw [Function.mem_support]
      intro h0
      exact hx (by rw [h0, mul_zero])
  have hsupp : tsupport (fun x => ε * (lameM0Phi lam mu j x
      - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x)) ⊆ Q_pi :=
    (closure_minimal hsupp0 hS).trans (hSball.trans ball_subset_Q_pi)
  have hg : ContDiff ℝ (⊤ : ℕ∞) (fun x => ε * (lameM0Phi lam mu j x
      - lameM0Phi (fun _ => lam0) (fun _ => mu0) j x)) :=
    (contDiff_lameM0Phi_sub_const lam mu lam0 mu0 hl hm hmu hL hmu0 hL0 j).const_smul ε
  exact const_add_pert_mem_WPerS 6 _ _ hg hsupp

end

end Tev.L01.Continuum.Calderon
