import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.DirichletSolvability
import tev.L01_Continuum.Calderon.BoundaryAsymptotics
import tev.L01_Continuum.Calderon.BoundaryPullback
import tev.L01_Continuum.Calderon.BoundaryPacketRecovery
import tev.L01_Continuum.Calderon.BoundaryCGOAlgebra
import tev.L01_Continuum.Calderon.ExponentialPoincare
import tev.L01_Continuum.Calderon.DivergenceKorn
import tev.L01_Continuum.Calderon.OscillatoryIntegrals
import tev.L01_Continuum.Calderon.LameOperatorIdentities

/-!
# Фаза C.3, шаг 2D-2a: поперечная волна и восстановление модуля сдвига на границе

Модуль развивает шаг 2D-1 (`BoundaryPacketRecovery`) в направлении шага 2D-2a
(восстановление модуля сдвига `G` на границе). Сделано в этом модуле:

* `orthoChart` и его свойства `orthoChart_comp`, `orthoChart_comp_norm`,
  `orthoChart_first` — ортонормировка дифференциала карты `SmoothBoundary`
  постоянной обратимой линейной заменой координат `L₀`: композиция `L₀ ∘ A`
  изометрична (`A = fderiv e x₀`), а первая координата `L₀` пропорциональна
  первой координате карты с положительным множителем `‖Aᵀ e₀‖⁻¹`, поэтому знак
  `e y 0` сохраняется;
* `chartExt`, `chartExt_contDiff`, `chartExt_hasCompactSupport` — гладкое
  продолжение координатного пакета `ξ (e x) • a` нулём вне `e.source` и
  финитность его носителя;
* `packetH1` — поперечный пакет как элемент `H1 Ω` (через `MemLp` гладкого
  финитного продолжения и его координатных производных);
* `classStrain`, `energy_packetH1_eq_integral` — энергия пакета равна
  классическому интегралу по `Ω` от плотности энергии гладкого поля
  (совпадение `L²`-струй с классическими производными почти всюду);
* `packetBump`, `laplace_marginal_packetBump`, `integral_packetBump_scale`,
  `transverseModelEnergy_tendsto` — конкретная срезка `ξ` и точный предел
  ведущего члена энергии при постоянных коэффициентах и плоской метрике:
  `‖a‖² G c² (∫₀^δ ξ² e^{−2ct}) ε² (∫ξ²)² → ‖a‖² G (1/2) (∫ξ²)²`,
  `ε = c^{−1/2}`;
* `tendsto_integral_cos_sq_mul_atTop`, `integral_tangent_window_sq`,
  `Cgeom_pos` — безусловная осцилляторная оценка `∫ Φ cos²(M·) → (1/2)∫Φ`
  (из `OscillatoryIntegrals.tendsto_integral_mul_cos_atTop`), точное
  двумерное масштабирование касательного окна и положительность
  геометрического множителя;
* `boundary_shear_modulus_unique_of_asymptotic` — точное сведение:
  если пакет даёт `DN`-асимптотику `C x₀ * G x₀` с одним геометрическим
  множителем `C x₀ > 0` для каждого допустимого материала, то `DN₁ = DN₂`
  влечёт `G₁ = G₂` на `frontier Ω`.

Добавлено в этом срезе:
* `gradSqAt`, `gradWeightSq` и оценка разности энергий с замороженными
  коэффициентами `abs_energy_sub_const_le` через весовой момент
  `∫_Ω ‖x − x₀‖² |∇u|²`;
* `packet_weighted_grad_le` — весовой момент пакета при сжатом нормальном окне
  (`packetScale c ≤ δp ≤ 2 * packetScale c`) есть `O(c⁻¹)`;
* `packet_energy_diff_le` — A3 с константой `C c^(-1/2) √(gradNormSq Ω φ)`;
* `packet_coordDeriv_integral_le` — покоординатная версия A2;
* `packetCutExp` и его свойства, `integral_box_prod` (Фубини по полуцилиндру),
  `integral_box_norm_sq_moment_le` (момент `c⁻⁴ + 4 c⁻³`) и
  `chartExtExp_weighted_grad_integral_le` (весовой момент экспоненциального
  пакета `O(c⁻¹)` при `c ≥ 1`);
* `energy_transversePacket_residual_of_frozen` — сборка невязки из разности
  коэффициентов и невязки замороженной части;
* A4: `integral_coordDeriv_mul_coordDeriv_eq_neg` (скалярное ИПЧ из
  `integral_div_eq_zero`), `integral_classStrain_mul_eq_neg_half`
  (`∫ ε(u):ε(φ) = −(1/2)∫ u·(Δφ + ∇div φ)`), `integral_div_mul_eq_neg_gradDiv`;
* A4b: `laplaceS_exp_mul_cos`, `laplaceS_exp_mul_sin` — гармоничность
  экспоненциально-осциллирующих мод, и `lameOperator_harmonic_transverse` —
  уничтожение главного члена оператором Ламэ;
* `u_c_exp` и его `H¹`-бухгалтерия: `u_c_exp_gradWeightSq_eq`,
  `u_c_exp_weighted_grad_integral_le` (весовой момент `O(c⁻¹)`),
  `u_c_exp_norm_sq_le` (`L²`-часть `O(c⁻¹)`), `u_c_exp_gradNormSq_le`
  (градиент `O(1)`).

Осталось (не сделано): точная асимптотика `energy Ω K G (packetH1 ...) ...` (учёт
якобиана карты, вариации `K, G`, вклада `∇χ_c`) и оценка невязки в `H⁻¹`.
Модельный предел ведущего члена при постоянных коэффициентах доказан
(`transverseModelEnergy_tendsto`). Для пакета с фиксированным нормальным окном
скорость `c^(-1/2)` в A3 не достигается (касательная производная даёт массу
`O(1)` при весе нормальной координаты); нужен экспоненциальный множитель
`exp(−c y₀)`, для которого весовой момент ещё не собран. Полная асимптотика
требует CGO-оценок, которых в Mathlib4 нет; подробнее см. отчёт к шагу.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.unusedVariables false
set_option linter.style.setOption false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology InnerProduct RealInnerProductSpace

/-! ## 1. Отражение в гиперплоскости и ортонормировка карты -/

/-- Отражение `w ↦ w - (2/‖u‖²) ⟪u, w⟫ u` в гиперплоскости, ортогональной `u`. -/
def reflectCLM (u : X) : X →L[ℝ] X :=
  ContinuousLinearMap.id ℝ X - (2 / ‖u‖ ^ 2) • (innerSL ℝ u).smulRight u

lemma reflectCLM_apply (u w : X) :
    reflectCLM u w = w - ((2 / ‖u‖ ^ 2) * ⟪u, w⟫) • u := by
  have h : reflectCLM u w = w - (2 / ‖u‖ ^ 2) • (⟪u, w⟫ • u) := rfl
  rw [h, smul_smul]

lemma reflectCLM_norm (u : X) (hu : u ≠ 0) (w : X) : ‖reflectCLM u w‖ = ‖w‖ := by
  have hu2 : ‖u‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hu)
  have hsq : ‖reflectCLM u w‖ ^ 2 = ‖w‖ ^ 2 := by
    rw [reflectCLM_apply, norm_sub_sq_real]
    have hinner : ⟪w, ((2 / ‖u‖ ^ 2) * ⟪u, w⟫) • u⟫ =
        (2 / ‖u‖ ^ 2) * ⟪u, w⟫ * ⟪w, u⟫ := by
      rw [real_inner_smul_right]
    have hnorm : ‖((2 / ‖u‖ ^ 2) * ⟪u, w⟫) • u‖ ^ 2 =
        (2 / ‖u‖ ^ 2) ^ 2 * ⟪u, w⟫ ^ 2 * ‖u‖ ^ 2 := by
      rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
      ring
    rw [hinner, hnorm, real_inner_comm w u]
    field_simp
    ring
  have h1 : 0 ≤ ‖reflectCLM u w‖ := norm_nonneg _
  have h2 : 0 ≤ ‖w‖ := norm_nonneg _
  nlinarith [hsq, h1, h2]

lemma reflectCLM_involutive (u : X) (hu : u ≠ 0) (w : X) :
    reflectCLM u (reflectCLM u w) = w := by
  have hu2 : ‖u‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hu)
  rw [reflectCLM_apply, reflectCLM_apply]
  have hinner : ⟪u, w - ((2 / ‖u‖ ^ 2) * ⟪u, w⟫) • u⟫ =
      ⟪u, w⟫ - (2 / ‖u‖ ^ 2) * ⟪u, w⟫ * ‖u‖ ^ 2 := by
    rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  rw [hinner]
  have hc : (2 / ‖u‖ ^ 2) * (⟪u, w⟫ - (2 / ‖u‖ ^ 2) * ⟪u, w⟫ * ‖u‖ ^ 2) =
      -((2 / ‖u‖ ^ 2) * ⟪u, w⟫) := by
    field_simp
    ring
  rw [hc]
  module

/-- Отражение как линейная эквивалентность (инволюция). -/
def reflectLE (u : X) (hu : u ≠ 0) : X ≃ₗ[ℝ] X :=
  LinearEquiv.ofInvolutive (reflectCLM u).toLinearMap (fun w => reflectCLM_involutive u hu w)

/-- Отражение как непрерывная линейная эквивалентность. -/
def reflectCLE (u : X) (hu : u ≠ 0) : X ≃L[ℝ] X where
  toLinearEquiv := reflectLE u hu
  continuous_toFun := (reflectCLM u).continuous
  continuous_invFun := (reflectCLM u).continuous

@[simp] lemma reflectCLE_apply (u : X) (hu : u ≠ 0) (w : X) :
    reflectCLE u hu w = reflectCLM u w := rfl

lemma reflectCLE_norm (u : X) (hu : u ≠ 0) (w : X) :
    ‖reflectCLE u hu w‖ = ‖w‖ := reflectCLM_norm u hu w

lemma reflectCLM_inner_self_adjoint (u p q : X) :
    ⟪reflectCLM u p, q⟫ = ⟪p, reflectCLM u q⟫ := by
  rw [reflectCLM_apply, reflectCLM_apply, inner_sub_left, inner_sub_right,
    real_inner_smul_left, real_inner_smul_right, real_inner_comm p u]
  ring

lemma reflectCLE_inner_self_adjoint (u : X) (hu : u ≠ 0) (p q : X) :
    ⟪reflectCLE u hu p, q⟫ = ⟪p, reflectCLE u hu q⟫ :=
  reflectCLM_inner_self_adjoint u p q

private lemma coordVector_norm : ‖coordVector (0 : Fin 3)‖ = 1 := by
  simp [coordVector]

private lemma coordVector_inner (w : X) : ⟪w, coordVector (0 : Fin 3)⟫ = w 0 := by
  rw [coordVector, EuclideanSpace.inner_single_right]
  simp

/-- Ненормированный первый градиент карты: `Aᵀ e₀ = (fderiv e x₀)ᵀ e₀`. -/
def chartRow0Dual (A : X ≃L[ℝ] X) : X := ((A : X →L[ℝ] X)†) (coordVector 0)

/-- Нормированный первый градиент карты. -/
def chartRow0 (A : X ≃L[ℝ] X) : X :=
  (‖chartRow0Dual A‖)⁻¹ • chartRow0Dual A

lemma chartRow0Dual_ne_zero (A : X ≃L[ℝ] X) : chartRow0Dual A ≠ 0 := by
  intro h
  have hinner : ⟪chartRow0Dual A, A.symm (coordVector 0)⟫ = 1 := by
    rw [chartRow0Dual, ContinuousLinearMap.adjoint_inner_left]
    simp [coordVector_norm]
  rw [h] at hinner
  simp at hinner

lemma chartRow0_norm (A : X ≃L[ℝ] X) : ‖chartRow0 A‖ = 1 := by
  have hz : 0 < ‖chartRow0Dual A‖ := norm_pos_iff.mpr (chartRow0Dual_ne_zero A)
  dsimp [chartRow0]
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hz), inv_mul_cancel₀ hz.ne']

/-- Отражение, переводящее `coordVector 0` в нормированный первый градиент
`chartRow0 A`. -/
def chartOrtho (A : X ≃L[ℝ] X) : X ≃L[ℝ] X :=
  if h : chartRow0 A = coordVector 0 then ContinuousLinearEquiv.refl ℝ X
  else reflectCLE (chartRow0 A - coordVector 0) (sub_ne_zero.mpr h)

lemma chartOrtho_apply_coord (A : X ≃L[ℝ] X) :
    chartOrtho A (coordVector 0) = chartRow0 A := by
  by_cases h : chartRow0 A = coordVector 0
  · simp [chartOrtho, h]
  · rw [chartOrtho, dite_eq_right h]
    rw [reflectCLE_apply, reflectCLM_apply]
    have hv : ‖chartRow0 A‖ = 1 := chartRow0_norm A
    have he : ‖coordVector (0 : Fin 3)‖ = 1 := coordVector_norm
    have hne : chartRow0 A - coordVector 0 ≠ 0 := sub_ne_zero.mpr h
    have hden : ‖chartRow0 A - coordVector 0‖ ^ 2 = 2 - 2 * ⟪chartRow0 A, coordVector 0⟫ := by
      rw [norm_sub_sq_real, hv, he]
      ring
    have hin : ⟪chartRow0 A - coordVector 0, coordVector 0⟫ =
        ⟪chartRow0 A, coordVector 0⟫ - 1 := by
      rw [inner_sub_left, real_inner_self_eq_norm_sq, he]
      ring
    have hcoef : (2 / ‖chartRow0 A - coordVector 0‖ ^ 2) *
        ⟪chartRow0 A - coordVector 0, coordVector 0⟫ = -1 := by
      have hne1 : 1 - ⟪chartRow0 A, coordVector 0⟫ ≠ 0 := by
        intro h0
        have hsq : ‖chartRow0 A - coordVector 0‖ ^ 2 = 0 := by rw [hden]; linarith
        exact hne (norm_eq_zero.mp (sq_eq_zero_iff.mp hsq))
      rw [hden, hin]
      field_simp
      ring
    rw [hcoef]
    simp

lemma chartOrtho_norm (A : X ≃L[ℝ] X) (w : X) : ‖chartOrtho A w‖ = ‖w‖ := by
  by_cases h : chartRow0 A = coordVector 0
  · simp [chartOrtho, h]
  · rw [chartOrtho, dite_eq_right h]
    exact reflectCLE_norm _ _ w

lemma chartOrtho_inner_self_adjoint (A : X ≃L[ℝ] X) (p q : X) :
    ⟪chartOrtho A p, q⟫ = ⟪p, chartOrtho A q⟫ := by
  by_cases h : chartRow0 A = coordVector 0
  · simp [chartOrtho, h]
  · rw [chartOrtho, dite_eq_right h]
    exact reflectCLE_inner_self_adjoint _ _ p q

/-- Постоянная ортонормирующая замена координат: `L₀ ∘ A` ортогональна, а
первая координата `L₀` пропорциональна первой координате с положительным
множителем `‖chartRow0Dual A‖⁻¹`. -/
def orthoChart (A : X ≃L[ℝ] X) : X ≃L[ℝ] X := A.symm.trans (chartOrtho A)

lemma orthoChart_comp (A : X ≃L[ℝ] X) :
    A.trans (orthoChart A) = chartOrtho A := by
  ext w
  rw [ContinuousLinearEquiv.trans_apply, orthoChart, ContinuousLinearEquiv.trans_apply,
    ContinuousLinearEquiv.symm_apply_apply]

lemma orthoChart_comp_norm (A : X ≃L[ℝ] X) (w : X) :
    ‖orthoChart A (A w)‖ = ‖w‖ := by
  have h : orthoChart A (A w) = chartOrtho A w := by
    have hh := congrFun (congrArg DFunLike.coe (orthoChart_comp A)) w
    rwa [ContinuousLinearEquiv.trans_apply] at hh
  rw [h, chartOrtho_norm]

lemma orthoChart_first (A : X ≃L[ℝ] X) (w : X) :
    (orthoChart A w) 0 = (‖chartRow0Dual A‖)⁻¹ * w 0 := by
  have hdual : chartRow0Dual A = ‖chartRow0Dual A‖ • chartRow0 A := by
    dsimp [chartRow0]
    rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr (chartRow0Dual_ne_zero A)), one_smul]
  calc (orthoChart A w) 0 = ⟪orthoChart A w, coordVector 0⟫ := (coordVector_inner _).symm
    _ = ⟪chartOrtho A (A.symm w), coordVector 0⟫ := by
          rw [orthoChart, ContinuousLinearEquiv.trans_apply]
    _ = ⟪A.symm w, chartOrtho A (coordVector 0)⟫ :=
          chartOrtho_inner_self_adjoint A (A.symm w) (coordVector 0)
    _ = ⟪A.symm w, chartRow0 A⟫ := by rw [chartOrtho_apply_coord]
    _ = (‖chartRow0Dual A‖)⁻¹ * ⟪A.symm w, chartRow0Dual A⟫ := by
          simp only [chartRow0, real_inner_smul_right]
    _ = (‖chartRow0Dual A‖)⁻¹ * ⟪w, coordVector 0⟫ := by
          congr 1
          rw [chartRow0Dual, ContinuousLinearMap.adjoint_inner_right]
          simp
    _ = (‖chartRow0Dual A‖)⁻¹ * w 0 := by rw [coordVector_inner]

/-! ## 2. Гладкое продолжение координатного пакета и его носитель

Пакет задаётся в координатах карты `e` гладкой финитной функцией `ξ` с
`tsupport ξ ⊆ e.target`; на `e.source` полагаем `ξ (e x) • a`, вне `e.source` — ноль.
Такое продолжение гладко (две открытые области покрывают `X`) и финитно. -/

/-- Гладкое продолжение координатного пакета `ξ (e x) • a` нулём вне `e.source`. -/
def chartExt (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V) : X → V := by
  classical
  exact fun x => if x ∈ e.source then ξ (e x) • a else 0

lemma chartExt_eq_zero_of_notMem (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (hξsupp : tsupport ξ ⊆ e.target) {x : X} (hx : x ∉ e.symm '' tsupport ξ) :
    chartExt e ξ a x = 0 := by
  classical
  by_cases hs : x ∈ e.source
  · have hxe : e x ∉ tsupport ξ := by
      intro hmem
      exact hx ⟨e x, hmem, e.left_inv hs⟩
    simp only [chartExt, hs, ite_true]
    rw [image_eq_zero_of_notMem_tsupport hxe, zero_smul]
  · simp [chartExt, hs]

lemma chartExt_contDiff (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (hξ : ContDiff ℝ (⊤ : ℕ∞) ξ)
    (hξcs : HasCompactSupport ξ) (hξsupp : tsupport ξ ⊆ e.target) :
    ContDiff ℝ (⊤ : ℕ∞) (chartExt e ξ a) := by
  classical
  have hcomp : ContDiffOn ℝ (⊤ : ℕ∞) (fun x => ξ (e x)) e.source :=
    hξ.comp_contDiffOn he
  have hsrc : ContDiffOn ℝ (⊤ : ℕ∞) (chartExt e ξ a) e.source :=
    (hcomp.smul (contDiffOn_const (c := a))).congr fun x hx => by simp [chartExt, hx]
  have hsub : e.symm '' tsupport ξ ⊆ e.source := by
    rintro _ ⟨y, hy, rfl⟩
    exact e.map_target (hξsupp hy)
  have ht : IsOpen (e.symm '' tsupport ξ)ᶜ :=
    (hξcs.image_of_continuousOn (e.continuousOn_symm.mono hξsupp)).isClosed.isOpen_compl
  have htcd : ContDiffOn ℝ (⊤ : ℕ∞) (chartExt e ξ a) (e.symm '' tsupport ξ)ᶜ :=
    contDiffOn_const.congr fun x hx => chartExt_eq_zero_of_notMem e ξ a hξsupp hx
  have hcover : e.source ∪ (e.symm '' tsupport ξ)ᶜ = Set.univ := by
    apply Set.eq_univ_of_forall
    intro x
    by_cases hx : x ∈ e.source
    · exact Or.inl hx
    · exact Or.inr fun h => hx (hsub h)
  have hunion := ContDiffOn.union_of_isOpen hsrc htcd e.open_source ht
  rw [hcover, contDiffOn_univ] at hunion
  exact hunion

lemma chartExt_hasCompactSupport (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (hξcs : HasCompactSupport ξ) (hξsupp : tsupport ξ ⊆ e.target) :
    HasCompactSupport (chartExt e ξ a) := by
  classical
  have hsupp : Function.support (chartExt e ξ a) ⊆ e.symm '' Function.support ξ := by
    intro x hx
    simp only [Function.mem_support] at hx
    by_cases hs : x ∈ e.source
    · have hene : ξ (e x) ≠ 0 := by
        intro h0
        exact hx (by simp [chartExt, hs, h0])
      exact ⟨e x, by simpa [Function.mem_support] using hene, e.left_inv hs⟩
    · exact absurd hx (by simp [chartExt, hs])
  have himage : e.symm '' Function.support ξ ⊆ e.symm '' tsupport ξ :=
    Set.image_mono (subset_tsupport ξ)
  have htsub : tsupport (chartExt e ξ a) ⊆ e.symm '' tsupport ξ :=
    closure_minimal (hsupp.trans himage) (hξcs.image_of_continuousOn (e.continuousOn_symm.mono hξsupp)).isClosed
  exact (hξcs.image_of_continuousOn (e.continuousOn_symm.mono hξsupp)).of_isClosed_subset
    (isClosed_tsupport _) htsub

/-- Ограниченность `Ω` даёт конечность меры `volume.restrict Ω`. -/
lemma isFiniteMeasure_restrict_of_domain (Ω : Set X) (hΩ : Domain Ω) :
    IsFiniteMeasure (volume.restrict Ω) :=
  ⟨by rw [Measure.restrict_apply_univ]
      exact lt_of_le_of_lt (measure_mono subset_closure)
        hΩ.2.2.1.isCompact_closure.measure_lt_top⟩

lemma chartExt_memLp (Ω : Set X) (hΩ : Domain Ω)
    (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (hξ : ContDiff ℝ (⊤ : ℕ∞) ξ)
    (hξcs : HasCompactSupport ξ) (hξsupp : tsupport ξ ⊆ e.target) :
    MemLp (chartExt e ξ a) 2 (volume.restrict Ω) := by
  have := isFiniteMeasure_restrict_of_domain Ω hΩ
  have hcont := chartExt_contDiff e ξ a he hξ hξcs hξsupp
  have hcs := chartExt_hasCompactSupport e ξ a hξcs hξsupp
  obtain ⟨M, hM⟩ := hcs.exists_bound_of_continuousOn hcont.continuous.continuousOn
  refine MemLp.of_bound hcont.continuous.aestronglyMeasurable (max M 0) ?_
  filter_upwards with x
  by_cases hx : chartExt e ξ a x = 0
  · simp [hx]
  · have hmem : x ∈ tsupport (chartExt e ξ a) :=
      subset_tsupport _ (by simpa [Function.mem_support] using hx)
    exact (hM x hmem).trans (le_max_left _ _)

lemma coordDeriv_chartExt_memLp (Ω : Set X) (hΩ : Domain Ω)
    (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (hξ : ContDiff ℝ (⊤ : ℕ∞) ξ)
    (hξcs : HasCompactSupport ξ) (hξsupp : tsupport ξ ⊆ e.target) (i : Fin 3) :
    MemLp (coordDeriv (chartExt e ξ a) i) 2 (volume.restrict Ω) := by
  have := isFiniteMeasure_restrict_of_domain Ω hΩ
  have hcont := chartExt_contDiff e ξ a he hξ hξcs hξsupp
  have hcs := chartExt_hasCompactSupport e ξ a hξcs hξsupp
  have hfderiv : Continuous (fderiv ℝ (chartExt e ξ a)) :=
    hcont.continuous_fderiv (by simp)
  have hg_cont : Continuous (fun x => coordDeriv (chartExt e ξ a) i x) :=
    hfderiv.clm_apply continuous_const
  have hsupp : Function.support (fun x => coordDeriv (chartExt e ξ a) i x) ⊆
      tsupport (chartExt e ξ a) := by
    intro x hx
    by_contra hmem
    exact hx (coordDeriv_eq_zero_of_not_mem_tsupport hmem i)
  have hcs' : HasCompactSupport (fun x => coordDeriv (chartExt e ξ a) i x) :=
    hcs.of_isClosed_subset (isClosed_tsupport _) (closure_minimal hsupp (isClosed_tsupport _))
  obtain ⟨M, hM⟩ := hcs'.exists_bound_of_continuousOn hg_cont.continuousOn
  refine MemLp.of_bound hg_cont.aestronglyMeasurable (max M 0) ?_
  filter_upwards with x
  by_cases hx : coordDeriv (chartExt e ξ a) i x = 0
  · simp [hx]
  · have hmem : x ∈ tsupport (fun x => coordDeriv (chartExt e ξ a) i x) :=
      subset_tsupport _ (by simpa [Function.mem_support] using hx)
    exact (hM x hmem).trans (le_max_left _ _)

/-- Поперечный пакет как элемент `H1 Ω`: гладкое финитное продолжение
`ξ (e x) • a` с `tsupport ξ ⊆ e.target`. -/
def packetH1 (Ω : Set X) (hΩ : Domain Ω)
    (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (hξ : ContDiff ℝ (⊤ : ℕ∞) ξ)
    (hξcs : HasCompactSupport ξ) (hξsupp : tsupport ξ ⊆ e.target) : H1 Ω :=
  ⟨⟨(chartExt_memLp Ω hΩ e ξ a he hξ hξcs hξsupp).toLp (chartExt e ξ a),
      fun i => (coordDeriv_chartExt_memLp Ω hΩ e ξ a he hξ hξcs hξsupp i).toLp
        (coordDeriv (chartExt e ξ a) i)⟩,
    subset_closure ⟨chartExt e ξ a,
      chartExt_memLp Ω hΩ e ξ a he hξ hξcs hξsupp,
      fun i => coordDeriv_chartExt_memLp Ω hΩ e ξ a he hξ hξcs hξsupp i,
      chartExt_contDiff e ξ a he hξ hξcs hξsupp, rfl, rfl⟩⟩

/-- Классическая деформация гладкого поля:
`((∂ⱼ f)ᵢ + (∂ᵢ f)ⱼ)/2`. -/
def classStrain (f : X → V) (x : X) (i j : Fin 3) : ℝ :=
  ((fderiv ℝ f x (coordVector j)) i + (fderiv ℝ f x (coordVector i)) j) / 2

/-- **Пункт 1.** Энергия пакета `packetH1` равна классическому интегралу по `Ω`
от плотности энергии гладкого поля `chartExt e ξ a` (совпадение на `Ω` почти
всюду между `L²`-струями и классическими производными). -/
lemma energy_packetH1_eq_integral (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (e : OpenPartialHomeomorph X X) (ξ : X → ℝ) (a : V)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (hξ : ContDiff ℝ (⊤ : ℕ∞) ξ)
    (hξcs : HasCompactSupport ξ) (hξsupp : tsupport ξ ⊆ e.target) :
    energy Ω K G (packetH1 Ω hΩ e ξ a he hξ hξcs hξsupp)
        (packetH1 Ω hΩ e ξ a he hξ hξcs hξsupp) =
      ∫ x in Ω, ((K x - 2 * G x / 3) * divV (chartExt e ξ a) x ^ 2 +
        2 * G x * ∑ i, ∑ j, classStrain (chartExt e ξ a) x i j ^ 2) := by
  have hcoe : ∀ i : Fin 3,
      (fun x => (coordDeriv_chartExt_memLp Ω hΩ e ξ a he hξ hξcs hξsupp i).toLp
        (coordDeriv (chartExt e ξ a) i) x) =ᵐ[volume.restrict Ω]
        coordDeriv (chartExt e ξ a) i :=
    fun i => MemLp.coeFn_toLp _
  dsimp only [energy]
  apply integral_congr_ae
  filter_upwards [ae_all_iff.mpr hcoe] with x hx
  have hdiv : div Ω (packetH1 Ω hΩ e ξ a he hξ hξcs hξsupp) x =
      divV (chartExt e ξ a) x := by
    dsimp [div, divV, packetH1]
    exact Finset.sum_congr rfl fun i _ => congrArg (fun z : V => z i) (hx i)
  have hstr : ∀ i j : Fin 3,
      strain Ω (packetH1 Ω hΩ e ξ a he hξ hξcs hξsupp) x i j =
        classStrain (chartExt e ξ a) x i j := by
    intro i j
    dsimp [strain, classStrain, coordDeriv, packetH1]
    rw [hx j, hx i]
    dsimp [coordDeriv]
  rw [hdiv]
  simp only [hstr, sq]
  ring

/-- Тригонометрическое разложение: `cos²(M s) = 1/2 + cos(2 M s)/2`. -/
lemma cos_sq_eq_half_add (M s : ℝ) :
    Real.cos (M * s) ^ 2 = 1 / 2 + 1 / 2 * Real.cos ((2 * M) * s) := by
  rw [Real.cos_sq]
  have h : (2 * M) * s = 2 * (M * s) := by ring
  rw [h]
  ring

/-- Если `∫ Φ s cos (M s) ds → 0` (одномерный Риман--Лебег), то
`∫ Φ s cos²(M s) ds → (1/2) ∫ Φ`. -/
lemma tendsto_integral_cos_sq_mul_of_tendsto_cos_mul (Φ : ℝ → ℝ) (hint : Integrable Φ)
    (hRL : Tendsto (fun M : ℝ => ∫ s : ℝ, Φ s * Real.cos (M * s)) atTop (nhds 0)) :
    Tendsto (fun M : ℝ => ∫ s : ℝ, Φ s * Real.cos (M * s) ^ 2) atTop
      (nhds ((1 / 2) * ∫ s : ℝ, Φ s)) := by
  have hInt : ∀ M : ℝ, Integrable (fun s : ℝ => Φ s * Real.cos ((2 * M) * s)) := by
    intro M
    have h := hint.bdd_mul
      ((by fun_prop : Continuous fun s : ℝ => Real.cos ((2 * M) * s)).aestronglyMeasurable)
      (ae_of_all _ fun s => by rw [Real.norm_eq_abs]; exact Real.abs_cos_le_one _)
    simpa [mul_comm] using h
  have hEq : (fun M : ℝ => ∫ s : ℝ, Φ s * Real.cos (M * s) ^ 2)
      = fun M => 1 / 2 * (∫ s : ℝ, Φ s) +
          1 / 2 * (∫ s : ℝ, Φ s * Real.cos ((2 * M) * s)) := by
    funext M
    have hpt : ∀ s : ℝ, Φ s * Real.cos (M * s) ^ 2 =
        1 / 2 * Φ s + 1 / 2 * (Φ s * Real.cos ((2 * M) * s)) := by
      intro s
      rw [cos_sq_eq_half_add]
      ring
    simp_rw [hpt]
    rw [integral_add (hint.const_mul _) ((hInt M).const_mul _)]
    rw [integral_const_mul, integral_const_mul]
  rw [hEq]
  have h2 : Tendsto (fun M : ℝ => ∫ s : ℝ, Φ s * Real.cos ((2 * M) * s)) atTop (nhds 0) :=
    hRL.comp (tendsto_id.const_mul_atTop (by norm_num : (0 : ℝ) < 2))
  have h3 := (tendsto_const_nhds (x := 1 / 2 * ∫ s : ℝ, Φ s)).add (h2.const_mul (1 / 2))
  simpa using h3

/-- Безусловная версия: `∫ Φ s cos²(M s) ds → (1/2)∫Φ` для интегрируемой `Φ`. -/
lemma tendsto_integral_cos_sq_mul_atTop (Φ : ℝ → ℝ) (hint : Integrable Φ) :
    Tendsto (fun M : ℝ => ∫ s : ℝ, Φ s * Real.cos (M * s) ^ 2) atTop
      (nhds ((1 / 2) * ∫ s : ℝ, Φ s)) :=
  tendsto_integral_cos_sq_mul_of_tendsto_cos_mul Φ hint (tendsto_integral_mul_cos_atTop Φ hint)

/-- Среднее `cos²`: для `Φ = χ²` предел `∫ χ² cos²(c y₁) dy₁ → (1/2)∫χ²`
(частный случай `tendsto_integral_cos_sq_mul_atTop`). Применяется к касательной
срезке `χ` с затуханием при сборке ведущего члена энергии пакета. -/
lemma tendsto_integral_cos_sq_mul_sq (χ : ℝ → ℝ)
    (hχ : Integrable (fun t => χ t ^ 2)) :
    Tendsto (fun c : ℝ => ∫ s : ℝ, χ s ^ 2 * Real.cos (c * s) ^ 2) atTop
      (nhds ((1 / 2) * ∫ s : ℝ, χ s ^ 2)) :=
  tendsto_integral_cos_sq_mul_atTop (fun s => χ s ^ 2) hχ



/-- Для поля `φ • a` с `a ⊥ e₀, e₁` и `∂₂ φ = 0` плотность упругой энергии
при постоянных `K, G` равна `G ‖a‖² ‖∇φ‖²` (главный член поперечной волны:
дивергенция нулевая, лапласиан сокращается). -/
lemma classEnergy_transverse_eq (K G : ℝ) (φ : X → ℝ) (a : V) (x : X)
    (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) (ha0 : a 0 = 0) (ha1 : a 1 = 0)
    (hφ2 : fderiv ℝ φ x (coordVector 2) = 0) :
    (K - 2 * G / 3) * divV (fun z => φ z • a) x ^ 2 +
        2 * G * ∑ i, ∑ j, classStrain (fun z => φ z • a) x i j ^ 2
      = G * ‖a‖ ^ 2 * ∑ i, fderiv ℝ φ x (coordVector i) ^ 2 := by
  let k : W3 := WithLp.toLp 2 fun i => fderiv ℝ φ x (coordVector i)
  have hk : ∀ i, k i = fderiv ℝ φ x (coordVector i) := fun i => by
    dsimp [k]
  have hd : ∀ j : Fin 3, fderiv ℝ (fun z : X => φ z • a) x (coordVector j)
      = fderiv ℝ φ x (coordVector j) • a := by
    intro j
    have hφd : DifferentiableAt ℝ φ x := (hφ.differentiable (by simp)).differentiableAt
    have hsm : HasFDerivAt (fun z : X => φ z • a) ((fderiv ℝ φ x).smulRight a) x :=
      hφd.hasFDerivAt.smul_const a
    exact congrArg (fun L : X →L[ℝ] V => L (coordVector j)) hsm.fderiv
  have hdiv : divV (fun z => φ z • a) x = dirDiv a k := by
    dsimp only [divV, dirDiv]
    simp only [hd, ← hk, PiLp.smul_apply, smul_eq_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_comm]
  have hstr : ∀ i j : Fin 3, classStrain (fun z => φ z • a) x i j = dirStrain a k i j := by
    intro i j
    dsimp only [classStrain, dirStrain]
    rw [hd j, hd i]
    simp only [PiLp.smul_apply, smul_eq_mul, ← hk]
    ring
  have hk2 : k 2 = 0 := by rw [hk, hφ2]
  have hdiv0 : dirDiv a k = 0 := by
    dsimp only [dirDiv]
    rw [Fin.sum_univ_three, ha0, ha1, hk2]
    ring
  rw [hdiv]
  rw [show (∑ i, ∑ j, classStrain (fun z => φ z • a) x i j ^ 2) =
      ∑ i, ∑ j, dirStrain a k i j ^ 2 from by
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [hstr]]
  rw [show (K - 2 * G / 3) * dirDiv a k ^ 2 +
        2 * G * ∑ i, ∑ j, dirStrain a k i j ^ 2 = dirEnergy K G a k from rfl,
    dirEnergy_transverse_eq K G a k hdiv0]
  congr 1
  rw [EuclideanSpace.norm_sq_eq]
  simp only [Fin.sum_univ_three, Real.norm_eq_abs, sq_abs]
  rw [hk 0, hk 1, hk 2]

/-! ## 3b. A4: гармоничность модели и интегрирование по частям -/

/-- Координатная производная линейной функции: `∂ⱼ (c · yᵢ) = c · δᵢⱼ`. -/
lemma fderiv_coord_mul_const (c : ℝ) (i : Fin 3) (y : X) :
    fderiv ℝ (fun z : X => c * z i) y = c • PiLp.proj 2 (fun _ : Fin 3 => ℝ) i := by
  have h : HasFDerivAt (fun z : X => c * z i) (c • PiLp.proj 2 (fun _ : Fin 3 => ℝ) i) y :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) i).hasFDerivAt.const_mul c
  exact h.fderiv

/-- Формула производной `y ↦ exp(−c y₀) F(c y₁)`. -/
lemma fderiv_exp_mul_phase (c : ℝ) (F : ℝ → ℝ) (hF : Differentiable ℝ F) (y v : X) :
    fderiv ℝ (fun z : X => Real.exp (-c * z 0) * F (c * z 1)) y v
      = Real.exp (-c * y 0) * (-c * v 0) * F (c * y 1)
        + Real.exp (-c * y 0) * (deriv F (c * y 1) * (c * v 1)) := by
  have h1 : DifferentiableAt ℝ (fun z : X => Real.exp (-c * z 0)) y := by fun_prop
  have h2 : DifferentiableAt ℝ (fun z : X => F (c * z 1)) y :=
    hF.differentiableAt.comp y (by fun_prop)
  rw [fderiv_fun_mul h1 h2, fderiv_exp (by fun_prop)]
  have hcomp : fderiv ℝ (fun z : X => F (c * z 1)) y v
      = deriv F (c * y 1) * (c * v 1) := by
    rw [show (fun z : X => F (c * z 1)) = F ∘ (fun z : X => c * z 1) from rfl,
      fderiv_comp y hF.differentiableAt (by fun_prop)]
    show (fderiv ℝ F (c * y 1)) ((fderiv ℝ (fun z : X => c * z 1) y) v)
      = deriv F (c * y 1) * (c * v 1)
    rw [fderiv_eq_deriv_mul]
    congr 1
    rw [fderiv_coord_mul_const]
    simp [PiLp.proj_apply]
  simp only [add_apply, smul_apply, smul_eq_mul]
  rw [hcomp, fderiv_coord_mul_const]
  simp [PiLp.proj_apply]
  ring

/-- Лапласиан поперечной косинусной моды равен нулю:
`Δ (exp(−c y₀) cos(c y₁)) = 0`. -/
theorem laplaceS_exp_mul_cos (c : ℝ) (x : X) :
    laplaceS (fun y : X => Real.exp (-c * y 0) * Real.cos (c * y 1)) x = 0 := by
  set γ : X → ℝ := fun y => Real.exp (-c * y 0) * Real.cos (c * y 1) with hγ
  have hd : ∀ y v, fderiv ℝ γ y v
      = Real.exp (-c * y 0) * (-c * v 0) * Real.cos (c * y 1)
        + Real.exp (-c * y 0) * (-Real.sin (c * y 1) * (c * v 1)) := by
    intro y v
    rw [hγ]
    rw [fderiv_exp_mul_phase c Real.cos Real.differentiable_cos y v]
    rw [Real.deriv_cos]
  have hp0 : (fun y => fderiv ℝ γ y (coordVector 0))
      = fun y => -c * (Real.exp (-c * y 0) * Real.cos (c * y 1)) := by
    funext y
    rw [hd]
    simp [coordVector]
    ring
  have hp1 : (fun y => fderiv ℝ γ y (coordVector 1))
      = fun y => -c * (Real.exp (-c * y 0) * Real.sin (c * y 1)) := by
    funext y
    rw [hd]
    simp [coordVector]
    ring
  have hp2 : (fun y => fderiv ℝ γ y (coordVector 2)) = fun _ => (0 : ℝ) := by
    funext y
    rw [hd]
    simp [coordVector]
  have hsin : ∀ y v, fderiv ℝ (fun y : X => Real.exp (-c * y 0) * Real.sin (c * y 1)) y v
      = Real.exp (-c * y 0) * (-c * v 0) * Real.sin (c * y 1)
        + Real.exp (-c * y 0) * (Real.cos (c * y 1) * (c * v 1)) := by
    intro y v
    rw [show (fun y : X => Real.exp (-c * y 0) * Real.sin (c * y 1))
        = fun y => Real.exp (-c * y 0) * Real.sin (c * y 1) from rfl]
    rw [fderiv_exp_mul_phase c Real.sin Real.differentiable_sin y v]
    rw [Real.deriv_sin]
  unfold laplaceS
  rw [Fin.sum_univ_three]
  have h20 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector 0)) x (coordVector 0)
      = c ^ 2 * (Real.exp (-c * x 0) * Real.cos (c * x 1)) := by
    rw [hp0, fderiv_const_mul (by fun_prop)]
    simp only [smul_apply, smul_eq_mul]
    rw [hd]
    simp [coordVector]
    ring
  have h21 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector 1)) x (coordVector 1)
      = -c ^ 2 * (Real.exp (-c * x 0) * Real.cos (c * x 1)) := by
    rw [hp1, fderiv_const_mul (by fun_prop)]
    simp only [smul_apply, smul_eq_mul]
    rw [hsin]
    simp [coordVector]
    ring
  have h22 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector 2)) x (coordVector 2) = 0 := by
    rw [hp2]
    simp
  rw [h20, h21, h22]
  ring

/-- Лапласиан поперечной синусной моды равен нулю:
`Δ (exp(−c y₀) sin(c y₁)) = 0`. -/
theorem laplaceS_exp_mul_sin (c : ℝ) (x : X) :
    laplaceS (fun y : X => Real.exp (-c * y 0) * Real.sin (c * y 1)) x = 0 := by
  set γ : X → ℝ := fun y => Real.exp (-c * y 0) * Real.sin (c * y 1) with hγ
  have hd : ∀ y v, fderiv ℝ γ y v
      = Real.exp (-c * y 0) * (-c * v 0) * Real.sin (c * y 1)
        + Real.exp (-c * y 0) * (Real.cos (c * y 1) * (c * v 1)) := by
    intro y v
    rw [hγ]
    rw [fderiv_exp_mul_phase c Real.sin Real.differentiable_sin y v]
    rw [Real.deriv_sin]
  have hp0 : (fun y => fderiv ℝ γ y (coordVector 0))
      = fun y => -c * (Real.exp (-c * y 0) * Real.sin (c * y 1)) := by
    funext y
    rw [hd]
    simp [coordVector]
    ring
  have hp1 : (fun y => fderiv ℝ γ y (coordVector 1))
      = fun y => c * (Real.exp (-c * y 0) * Real.cos (c * y 1)) := by
    funext y
    rw [hd]
    simp [coordVector]
    ring
  have hp2 : (fun y => fderiv ℝ γ y (coordVector 2)) = fun _ => (0 : ℝ) := by
    funext y
    rw [hd]
    simp [coordVector]
  unfold laplaceS
  rw [Fin.sum_univ_three]
  have h20 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector 0)) x (coordVector 0)
      = c ^ 2 * (Real.exp (-c * x 0) * Real.sin (c * x 1)) := by
    rw [hp0, fderiv_const_mul (by fun_prop)]
    simp only [smul_apply, smul_eq_mul]
    rw [hd]
    simp [coordVector]
    ring
  have h21 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector 1)) x (coordVector 1)
      = -c ^ 2 * (Real.exp (-c * x 0) * Real.sin (c * x 1)) := by
    rw [hp1, fderiv_const_mul (by fun_prop)]
    simp only [smul_apply, smul_eq_mul]
    rw [fderiv_exp_mul_phase c Real.cos Real.differentiable_cos x (coordVector 1)]
    rw [Real.deriv_cos]
    simp [coordVector]
    ring
  have h22 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector 2)) x (coordVector 2) = 0 := by
    rw [hp2]
    simp
  rw [h20, h21, h22]
  ring

/-- Координатный вектор в своей координате: `coordVector i i = 1`. -/
private lemma ipp_coordVector_apply_self (i : Fin 3) : coordVector i i = 1 := by
  simp [coordVector]

/-- Координатный вектор в чужой координате: `coordVector i j = 0` при `i ≠ j`. -/
private lemma ipp_coordVector_apply_of_ne {i j : Fin 3} (h : i ≠ j) : coordVector i j = 0 := by
  simp [coordVector, h]

/-- Скалярное интегрирование по частям на области: для гладкой `h` с носителем
в `Ω` и гладкой `f`
`∫_Ω (∂ⱼh)(∂ᵢf) = −∫_Ω h ∂ⱼ∂ᵢf`.

Доказательство: поле `w = (h ∂ᵢf) • eⱼ` гладко и финитно, поэтому
`∫ div w = 0` (`integral_div_eq_zero`), а `div w = ∂ⱼ(h ∂ᵢf)` раскрывается
правилом произведения. -/
theorem integral_coordDeriv_mul_coordDeriv_eq_neg {Ω : Set X} {h f : X → ℝ}
    (hh : ContDiff ℝ (⊤ : ℕ∞) h) (hcs : HasCompactSupport h) (hts : tsupport h ⊆ Ω)
    (hf : ContDiff ℝ (⊤ : ℕ∞) f) (j i : Fin 3) :
    ∫ x in Ω, fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)
      = -∫ x in Ω, h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j) := by
  classical
  set w : X → X := fun y => (h y * fderiv ℝ f y (coordVector i)) • coordVector j with hw
  have hw_cd : ContDiff ℝ (⊤ : ℕ∞) w :=
    (hh.mul ((hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply contDiff_const)).smul
      contDiff_const
  have hw_cs : HasCompactSupport w :=
    hcs.mono fun y hy => by
      simp only [Function.mem_support, ne_eq] at hy ⊢
      intro h0
      exact hy (by simp [hw, h0])
  have hdiv := integral_div_eq_zero w hw_cd hw_cs
  have hpoint : ∀ x : X, (∑ k : Fin 3, fderiv ℝ (fun y => w y k) x (coordVector k))
      = fderiv ℝ (fun y => h y * fderiv ℝ f y (coordVector i)) x (coordVector j) := by
    intro x
    rw [Finset.sum_eq_single j]
    · have hfun : (fun y => w y j) = fun y => h y * fderiv ℝ f y (coordVector i) := by
        funext y
        rw [hw]
        simp only [PiLp.smul_apply, smul_eq_mul]
        rw [ipp_coordVector_apply_self, mul_one]
      rw [hfun]
    · intro k _ hkj
      have hfun : (fun y => w y k) = fun _ => (0 : ℝ) := by
        funext y
        rw [hw]
        simp only [PiLp.smul_apply, smul_eq_mul]
        rw [ipp_coordVector_apply_of_ne (Ne.symm hkj)]
        ring
      rw [hfun]
      simp
    · intro hj
      exact absurd (Finset.mem_univ j) hj
  have hsplit : ∀ x, fderiv ℝ (fun y => h y * fderiv ℝ f y (coordVector i)) x (coordVector j)
      = fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)
        + h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j) := by
    intro x
    rw [fderiv_fun_mul ((hh.differentiable (by simp)).differentiableAt)
      (((hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply contDiff_const).differentiable
        (by simp)).differentiableAt]
    simp only [add_apply, smul_apply, smul_eq_mul]
    ring
  have hzero : ∫ x, (fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)
      + h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j)) = 0 := by
    rw [show (fun x => fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)
        + h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j))
        = fun x => ∑ k : Fin 3, fderiv ℝ (fun y => w y k) x (coordVector k) from
      funext fun x => by rw [hpoint x, hsplit x]]
    exact hdiv
  have hzerof : ∀ x ∉ Ω, fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i) = 0 := by
    intro x hx
    have hxt : x ∉ tsupport h := fun hmem => hx (hts hmem)
    have hopen : (tsupport h)ᶜ ∈ 𝓝 x := (isClosed_tsupport h).isOpen_compl.mem_nhds hxt
    have hev : h =ᶠ[𝓝 x] 0 := by
      filter_upwards [hopen] with z hz
      exact image_eq_zero_of_notMem_tsupport hz
    have hd : fderiv ℝ h x (coordVector j) = 0 := by rw [hev.fderiv_eq]; simp
    simp [hd]
  have hzerog : ∀ x ∉ Ω,
      h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j) = 0 := by
    intro x hx
    have hxt : x ∉ tsupport h := fun hmem => hx (hts hmem)
    have h0 : h x = 0 := image_eq_zero_of_notMem_tsupport hxt
    simp [h0]
  rw [setIntegral_eq_integral_of_forall_compl_eq_zero hzerof,
    setIntegral_eq_integral_of_forall_compl_eq_zero hzerog]
  have hAc : Continuous
      (fun x => fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)) :=
    (((hh.continuous_fderiv (by simp)).clm_apply continuous_const).mul
      ((hf.continuous_fderiv (by simp)).clm_apply continuous_const))
  have hAs : HasCompactSupport
      (fun x => fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)) := by
    refine hcs.of_isClosed_subset (isClosed_tsupport _) ?_
    apply closure_minimal _ (isClosed_tsupport _)
    intro x hx
    simp only [Function.mem_support, ne_eq] at hx
    by_contra hmem
    apply hx
    have hopen : (tsupport h)ᶜ ∈ 𝓝 x := (isClosed_tsupport h).isOpen_compl.mem_nhds hmem
    have hev : h =ᶠ[𝓝 x] 0 := by
      filter_upwards [hopen] with z hz
      exact image_eq_zero_of_notMem_tsupport hz
    have hd : fderiv ℝ h x (coordVector j) = 0 := by rw [hev.fderiv_eq]; simp
    simp [hd]
  have hAi : Integrable
      (fun x => fderiv ℝ h x (coordVector j) * fderiv ℝ f x (coordVector i)) :=
    hAc.integrable_of_hasCompactSupport hAs
  have hBc : Continuous (fun x =>
      h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j)) :=
    hh.continuous.mul ((((hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply
      contDiff_const).continuous_fderiv (by simp)).clm_apply continuous_const)
  have hBs : HasCompactSupport (fun x =>
      h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j)) :=
    hcs.of_isClosed_subset (isClosed_tsupport _) tsupport_mul_subset_left
  have hBi : Integrable (fun x =>
      h x * fderiv ℝ (fun y => fderiv ℝ f y (coordVector i)) x (coordVector j)) :=
    hBc.integrable_of_hasCompactSupport hBs
  have hsum := integral_add hAi hBi
  linarith [hzero, hsum]

/-- **A4, упругая форма.** Интегрирование по частям для билинейной формы
деформаций: для гладкого `u` с носителем в `Ω` и гладкого `φ`
`∫_Ω ∑ᵢⱼ ε(u)ᵢⱼ ε(φ)ᵢⱼ = −(1/2) ∫_Ω u·(Δφ + ∇div φ)`. -/
theorem integral_classStrain_mul_eq_neg_half (Ω : Set X) (u φ : X → V)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hucs : HasCompactSupport u) (htsu : tsupport u ⊆ Ω)
    (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) :
    ∫ x in Ω, ∑ i, ∑ j, classStrain u x i j * classStrain φ x i j
      = -(1/2) * ∫ x in Ω, ∑ k, u x k * (laplaceV φ x k + gradDiv φ x k) := by
  have hmain := integral_inner_divStress_eq_neg Ω (fun _ => (0 : ℝ)) (fun _ => (1/2 : ℝ))
    φ u hφ hu hucs htsu contDiff_const contDiff_const
  have hdiv : ∀ x, divStress (fun _ => (0 : ℝ)) (fun _ => (1/2 : ℝ)) φ x
      = (1/2 : ℝ) • (laplaceV φ x + gradDiv φ x) := by
    intro x
    rw [lame_divStress_expansion (fun _ => (0 : ℝ)) (fun _ => (1/2 : ℝ)) φ x
      (hφ.of_le (by simp)) contDiff_const contDiff_const]
    simp [gradS, strainGradMul]
  have hpt : ∀ x, inner ℝ ((1/2 : ℝ) • (laplaceV φ x + gradDiv φ x)) (u x)
      = (1/2 : ℝ) * ∑ k, (laplaceV φ x k + gradDiv φ x k) * u x k := by
    intro x
    rw [real_inner_smul_left, PiLp.inner_apply]
    conv_lhs => rw [Finset.mul_sum]
    conv_rhs => rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    rw [Real.inner_apply]
    simp
  have hmain' : ∫ x in Ω, (1/2 : ℝ) * ∑ k, (laplaceV φ x k + gradDiv φ x k) * u x k
      = -∫ x in Ω, ∑ i, ∑ j, classStrain u x i j * classStrain φ x i j := by
    rw [show ∫ x in Ω, (1/2 : ℝ) * ∑ k, (laplaceV φ x k + gradDiv φ x k) * u x k
        = ∫ x in Ω, inner ℝ (divStress (fun _ => (0 : ℝ)) (fun _ => (1/2 : ℝ)) φ x) (u x)
        from integral_congr_ae (by filter_upwards with x; rw [hdiv x, hpt x])]
    rw [hmain]
    congr 1
    apply integral_congr_ae
    filter_upwards with x
    norm_num
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    dsimp [classStrain, coordDeriv]
    ring
  have h2 : ∫ x in Ω, ∑ k, (laplaceV φ x k + gradDiv φ x k) * u x k
      = -2 * ∫ x in Ω, ∑ i, ∑ j, classStrain u x i j * classStrain φ x i j := by
    have h := congrArg (fun t => 2 * t) hmain'
    simp only [integral_const_mul] at h
    linarith
  rw [show ∫ x in Ω, ∑ k, u x k * (laplaceV φ x k + gradDiv φ x k)
      = ∫ x in Ω, ∑ k, (laplaceV φ x k + gradDiv φ x k) * u x k from by
    apply integral_congr_ae
    filter_upwards with x
    apply Finset.sum_congr rfl
    intro k _
    ring]
  rw [h2]
  ring

/-- **A4, дивергентная форма.** Для гладкого `u` с носителем в `Ω` и гладкого
`φ`: `∫_Ω (div u)(div φ) = −∫_Ω u·∇div φ`. -/
theorem integral_div_mul_eq_neg_gradDiv (Ω : Set X) (u φ : X → V)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hucs : HasCompactSupport u) (htsu : tsupport u ⊆ Ω)
    (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) :
    ∫ x in Ω, divV u x * divV φ x
      = -∫ x in Ω, ∑ k, u x k * gradDiv φ x k := by
  have hmain := integral_inner_divStress_eq_neg Ω (fun _ => (1 : ℝ)) (fun _ => (0 : ℝ))
    φ u hφ hu hucs htsu contDiff_const contDiff_const
  have hdiv : ∀ x, divStress (fun _ => (1 : ℝ)) (fun _ => (0 : ℝ)) φ x = gradDiv φ x := by
    intro x
    rw [lame_divStress_expansion (fun _ => (1 : ℝ)) (fun _ => (0 : ℝ)) φ x
      (hφ.of_le (by simp)) contDiff_const contDiff_const]
    simp [gradS, strainGradMul]
  have hpt : ∀ x, inner ℝ (gradDiv φ x) (u x) = ∑ k, u x k * gradDiv φ x k := by
    intro x
    rw [PiLp.inner_apply]
    apply Finset.sum_congr rfl
    intro k _
    rw [Real.inner_apply]
    ring
  have hmain' : ∫ x in Ω, ∑ k, u x k * gradDiv φ x k
      = -∫ x in Ω, divV u x * divV φ x := by
    rw [show ∫ x in Ω, ∑ k, u x k * gradDiv φ x k
        = ∫ x in Ω, inner ℝ (divStress (fun _ => (1 : ℝ)) (fun _ => (0 : ℝ)) φ x) (u x)
        from integral_congr_ae (by filter_upwards with x; rw [hdiv x, hpt x])]
    rw [hmain]
    congr 1
    apply integral_congr_ae
    filter_upwards with x
    ring
  linarith

/-- Гармоническая поперечная мода уничтожается оператором Ламэ при постоянных
коэффициентах: `L (ψ • a) = 0`, если `ψ` гармонична, не зависит от `y₂`, а
`a ⊥ e₀, e₁`. Это главный член сокращения остатка замороженной части (A4c). -/
theorem lameOperator_harmonic_transverse (K G : ℝ) (ψ : X → ℝ) (hψ : ContDiff ℝ 2 ψ)
    (a : V) (y : X) (ha0 : a 0 = 0) (ha1 : a 1 = 0)
    (hψ2 : ∀ z, fderiv ℝ ψ z (coordVector 2) = 0)
    (hΔ : laplaceS ψ y = 0) :
    lameOperator (fun _ => K) (fun _ => G) (fun z => ψ z • a) y = 0 := by
  have hdiv : ∀ z, divV (fun z => ψ z • a) z = 0 := by
    intro z
    rw [divV, Fin.sum_univ_three]
    simp only [fderiv_smul_const ((hψ.differentiable (by norm_num)).differentiableAt) a]
    simp only [ContinuousLinearMap.smulRight_apply, WithLp.ofLp_smul, Pi.smul_apply,
      smul_eq_mul]
    rw [ha0, ha1, hψ2 z]
    ring
  have hgrad : gradDiv (fun z => ψ z • a) y = 0 := by
    have hfun : divV (fun z => ψ z • a) = fun _ => 0 := funext hdiv
    simp [gradDiv, hfun]
  have hlap : laplaceV (fun z => ψ z • a) y = 0 := by
    apply withLp_ext_coord
    intro k
    rw [laplaceV_apply]
    have hd : ∀ i : Fin 3, DifferentiableAt ℝ (fun y => (fderiv ℝ ψ y) (coordVector i)) y := by
      intro i
      have hfd : Differentiable ℝ (fderiv ℝ ψ) :=
        (hψ.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num)
      exact (hfd y).clm_apply (differentiableAt_const (c := coordVector i))
    have hcomp : ∀ i : Fin 3,
        fderiv ℝ (fun y => coordDeriv (fun z => ψ z • a) i y k) y (coordVector i)
          = a k * fderiv ℝ (fun y => fderiv ℝ ψ y (coordVector i)) y (coordVector i) := by
      intro i
      have hfun : (fun y => coordDeriv (fun z => ψ z • a) i y k)
          = fun y => a k * fderiv ℝ ψ y (coordVector i) := by
        funext z
        rw [coordDeriv,
          fderiv_smul_const ((hψ.differentiable (by norm_num)).differentiableAt) a]
        simp only [ContinuousLinearMap.smulRight_apply, WithLp.ofLp_smul, Pi.smul_apply,
          smul_eq_mul]
        ring
      rw [hfun, fderiv_const_mul (hd i)]
      rw [smul_apply, smul_eq_mul]
    simp only [hcomp, ← Finset.mul_sum]
    rw [laplaceS] at hΔ
    rw [hΔ]
    simp
  rw [lameOperator, hgrad, hlap]
  simp

/-- Гладкая функция на `closure Ω` липшицева (из `SmoothUpTo` и компактности). -/
lemma exists_lipschitzOn_closure (Ω : Set X) (hΩ : Domain Ω) (f : X → ℝ)
    (hf : SmoothUpTo Ω f) :
    ∃ L : NNReal, LipschitzOnWith L f (closure Ω) := by
  obtain ⟨U, hUo, hUc, hfU⟩ := hf
  have hloc : LocallyLipschitzOn (closure Ω) f := by
    intro x hx
    obtain ⟨L, t, ht, hLt⟩ :=
      ((hfU.contDiffAt (hUo.mem_nhds (hUc hx))).of_le (by simp)).exists_lipschitzOnWith
    have ht' : t ∈ 𝓝[closure Ω] x := nhdsWithin_le_nhds ht
    exact ⟨L, t, ht', hLt⟩
  exact hloc.exists_lipschitzOnWith_of_compact hΩ.2.2.1.isCompact_closure

/-- Общая липшицева постоянная для `K` и `G` на `closure Ω`. -/
lemma exists_lipschitzOn_closure_admissible (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) :
    ∃ L : NNReal, LipschitzOnWith L K (closure Ω) ∧ LipschitzOnWith L G (closure Ω) := by
  obtain ⟨LK, hLK⟩ := exists_lipschitzOn_closure Ω hΩ K hKG.1
  obtain ⟨LG, hLG⟩ := exists_lipschitzOn_closure Ω hΩ G hKG.2.1
  exact ⟨max LK LG, hLK.weaken (le_max_left _ _), hLG.weaken (le_max_right _ _)⟩

/-- Вещественная форма липшицевости: для `x, x₀ ∈ s`
`|K x − K x₀| ≤ (L : ℝ) ‖x − x₀‖` и то же для `G`. -/
lemma admissible_variation_bound (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) {x₀ x : X}
    (hx : x ∈ closure Ω) (hx₀ : x₀ ∈ closure Ω) :
    ∃ L : NNReal,
      |K x - K x₀| ≤ (L : ℝ) * ‖x - x₀‖ ∧ |G x - G x₀| ≤ (L : ℝ) * ‖x - x₀‖ := by
  obtain ⟨L, hLK, hLG⟩ := exists_lipschitzOn_closure_admissible Ω hΩ K G hKG
  refine ⟨L, ?_, ?_⟩
  · have h := hLK.dist_le_mul x hx x₀ hx₀
    rwa [Real.dist_eq, dist_eq_norm] at h
  · have h := hLG.dist_le_mul x hx x₀ hx₀
    rwa [Real.dist_eq, dist_eq_norm] at h

/-- Перенос оценки невязки с плотного `TestJets Ω` на всё `HasZeroTrace Ω`
по непрерывности энергии и `gradNormSq`. -/
theorem residual_of_testJets (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hKG : Admissible Ω K G) (u : H1 Ω) (η : ℝ)
    (h : ∀ φ : H1 Ω, φ.val ∈ TestJets Ω →
      |energy Ω K G u φ| ≤ η * (gradNormSq Ω φ) ^ (1 / 2 : ℝ)) :
    ∀ w : H1 Ω, HasZeroTrace Ω w →
      |energy Ω K G u w| ≤ η * (gradNormSq Ω w) ^ (1 / 2 : ℝ) := by
  intro w hw
  have hcl : w ∈ closure {v : H1 Ω | v.val ∈ TestJets Ω} := closure_testJets_subtype Ω hw
  have hEnCont : Continuous fun v : H1 Ω => energy Ω K G u v :=
    energy_continuousOn_right Ω hΩ K G hKG u
  have hGrCont : Continuous fun v : H1 Ω => (gradNormSq Ω v) ^ (1 / 2 : ℝ) := by
    have hc : Continuous fun v : H1 Ω => Real.sqrt (gradNormSq Ω v) :=
      Real.continuous_sqrt.comp (continuous_gradNormSq Ω)
    simpa only [Real.sqrt_eq_rpow] using hc
  have hclosed : IsClosed {v : H1 Ω | |energy Ω K G u v| ≤ η * (gradNormSq Ω v) ^ (1 / 2 : ℝ)} := by
    have hcont : Continuous fun v : H1 Ω =>
        |energy Ω K G u v| - η * (gradNormSq Ω v) ^ (1 / 2 : ℝ) :=
      hEnCont.abs.sub (continuous_const.mul hGrCont)
    have hset : {v : H1 Ω | |energy Ω K G u v| ≤ η * (gradNormSq Ω v) ^ (1 / 2 : ℝ)} =
        {v : H1 Ω | |energy Ω K G u v| - η * (gradNormSq Ω v) ^ (1 / 2 : ℝ) ≤ 0} := by
      ext v
      change |energy Ω K G u v| ≤ η * (gradNormSq Ω v) ^ (1 / 2 : ℝ) ↔
        |energy Ω K G u v| - η * (gradNormSq Ω v) ^ (1 / 2 : ℝ) ≤ 0
      exact sub_nonpos.symm
    rw [hset]
    exact isClosed_le hcont continuous_const
  have hsub : {v : H1 Ω | v.val ∈ TestJets Ω} ⊆
      {v : H1 Ω | |energy Ω K G u v| ≤ η * (gradNormSq Ω v) ^ (1 / 2 : ℝ)} := fun v hv => h v hv
  exact hclosed.closure_subset (closure_mono hsub hcl)

/-- Условная форма `energy_transversePacket_residual`: если для тест-джетов
невязка пакета оценена через `η c · ‖∇φ‖` с `η → 0`, то оценка переносится на
весь `HasZeroTrace Ω`. -/
theorem energy_transversePacket_residual_of_testJets
    (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ) (hKG : Admissible Ω K G)
    (c₀ : ℝ) (u : ℝ → H1 Ω) (η : ℝ → ℝ) (hη : Tendsto η atTop (nhds 0))
    (h : ∀ c ≥ c₀, ∀ φ : H1 Ω, φ.val ∈ TestJets Ω →
      |energy Ω K G (u c) φ| ≤ η c * (gradNormSq Ω φ) ^ (1 / 2 : ℝ)) :
    ∃ η' : ℝ → ℝ, Tendsto η' atTop (nhds 0) ∧
      ∀ c ≥ c₀, ∀ w : H1 Ω, HasZeroTrace Ω w →
        |energy Ω K G (u c) w| ≤ η' c * (gradNormSq Ω w) ^ (1 / 2 : ℝ) :=
  ⟨η, hη, fun c hc w hw => residual_of_testJets Ω hΩ K G hKG (u c) (η c) (h c hc) w hw⟩

/-! ## 3. Модельная асимптотика ведущего члена энергии

При постоянных коэффициентах и плоской метрике на цилиндре поперечная волна
`u_c = χ_c • ψ_c • a` (`ψ_c = exp(-c y₀) cos(c y₁)`, `a ⊥ e₀, e₁`) имеет
плотность энергии `G ‖a‖² ‖∇(χ_c ψ_c)‖²` плюс младшие члены, а ведущий вклад
равен `G ‖a‖² c² χ_c² exp(-2 c y₀)`. Здесь доказан точный предел этого
ведущего члена: одномерная маргиналь по нормали
(`laplace_marginal_packetBump`) и точное масштабирование касательных срезок
(`integral_packetBump_scale`).
-/

/-- Срезка `ξ` шага 2D-2a: `0 ≤ ξ ≤ 1`, `ξ = 1` на `[-1/2, 1/2]`,
`tsupport ξ ⊆ (-1, 1)`. -/
def packetBump : ContDiffBump (0 : ℝ) := ⟨1 / 2, 3 / 4, by norm_num, by norm_num⟩

lemma packetBump_contDiff : ContDiff ℝ (⊤ : ℕ∞) (packetBump : ℝ → ℝ) :=
  packetBump.contDiff

lemma packetBump_nonneg (s : ℝ) : 0 ≤ (packetBump : ℝ → ℝ) s := packetBump.nonneg

lemma packetBump_le_one (s : ℝ) : (packetBump : ℝ → ℝ) s ≤ 1 := packetBump.le_one

lemma packetBump_one {s : ℝ} (hs : |s| ≤ 1 / 2) : (packetBump : ℝ → ℝ) s = 1 := by
  apply packetBump.one_of_mem_closedBall
  rwa [Metric.mem_closedBall, Real.dist_eq, sub_zero]

lemma packetBump_tsupport : tsupport (packetBump : ℝ → ℝ) ⊆ Set.Ioo (-1) 1 := by
  intro s hs
  rw [packetBump.tsupport_eq, Metric.mem_closedBall, Real.dist_eq, sub_zero] at hs
  rw [abs_le] at hs
  dsimp [packetBump] at hs
  constructor <;> linarith [hs.1, hs.2]

/-- Одномерная маргиналь по нормали:
`c ∫₀^δ ξ(t/δ)² e^{−2ct} dt → 1/2`. -/
lemma laplace_marginal_packetBump (δ : ℝ) (hδ : 0 < δ) :
    Tendsto (fun c : ℝ => c * ∫ t in (0 : ℝ)..δ,
        (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t))
      atTop (nhds (1 / 2)) := by
  have hcont : Continuous fun t : ℝ => (packetBump : ℝ → ℝ) (t / δ) ^ 2 :=
    ((packetBump.contDiff (n := ⊤)).continuous.comp (continuous_id.div_const δ)).pow 2
  have hmeas : AEStronglyMeasurable (fun t : ℝ => (packetBump : ℝ → ℝ) (t / δ) ^ 2)
      (volume.restrict (Ioi 0)) :=
    hcont.aestronglyMeasurable.mono_measure Measure.restrict_le_self
  have hbd : ∀ t ≥ 0, |(packetBump : ℝ → ℝ) (t / δ) ^ 2| ≤ 1 := by
    intro t _
    rw [abs_of_nonneg (sq_nonneg _)]
    exact pow_le_one₀ (packetBump_nonneg _) (packetBump_le_one _)
  have h := laplace_localization_Ioc δ hδ (fun t => (packetBump : ℝ → ℝ) (t / δ) ^ 2) 1
    hcont.continuousAt hmeas hbd
  have h2 : Tendsto (fun c : ℝ => (2 * c) * ∫ t in (0 : ℝ)..δ,
      Real.exp (-(2 * c) * t) * (packetBump : ℝ → ℝ) (t / δ) ^ 2) atTop (nhds 1) := by
    have hscale : Tendsto (fun c : ℝ => 2 * c) atTop atTop :=
      tendsto_id.const_mul_atTop (by norm_num)
    have hc := h.comp hscale
    simpa [Function.comp_def, packetBump_one (s := 0) (by norm_num)] using hc
  have h3 := h2.const_mul (1 / 2)
  have h4 : (fun c : ℝ => (1 / 2) * ((2 * c) * ∫ t in (0 : ℝ)..δ,
      Real.exp (-(2 * c) * t) * (packetBump : ℝ → ℝ) (t / δ) ^ 2))
      = fun c : ℝ => c * ∫ t in (0 : ℝ)..δ,
        (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t) := by
    funext c
    rw [show (∫ t in (0 : ℝ)..δ, Real.exp (-(2 * c) * t) * (packetBump : ℝ → ℝ) (t / δ) ^ 2)
        = ∫ t in (0 : ℝ)..δ, (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t) from by
      apply intervalIntegral.integral_congr
      intro t _
      dsimp only
      rw [show -(2 * c) * t = -2 * c * t by ring, mul_comm]]
    ring
  rw [h4] at h3
  simpa using h3

/-- Точное масштабирование касательной срезки: `∫ ξ(z/ε)² dz = ε ∫ ξ²`. -/
lemma integral_packetBump_scale (ε : ℝ) (hε : 0 < ε) :
    ∫ z : ℝ, (packetBump : ℝ → ℝ) (z / ε) ^ 2 = ε * ∫ z : ℝ, (packetBump : ℝ → ℝ) z ^ 2 := by
  have h := Measure.integral_comp_mul_right (fun z : ℝ => (packetBump : ℝ → ℝ) z ^ 2) (ε⁻¹)
  rw [inv_inv, abs_of_pos hε] at h
  simpa [div_eq_mul_inv, smul_eq_mul] using h

/-- `∫₀^∞ e^{−2ct} dt = 1/(2c)`. -/
lemma integral_exp_neg_two_mul_Ioi (c : ℝ) (hc : 0 < c) :
    ∫ t in Set.Ioi 0, Real.exp (-2 * c * t) = 1 / (2 * c) := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 1) (r := 2 * c) (by norm_num) (by positivity)
  simp only [show (1 : ℝ) - 1 = 0 by norm_num, Real.rpow_zero, one_mul, Real.rpow_one,
    Real.Gamma_one] at h
  have hfun : (fun t : ℝ => Real.exp (-2 * c * t)) = fun t => Real.exp (-((2 * c) * t)) := by
    funext t; rw [show -2 * c * t = -((2 * c) * t) by ring]
  rw [hfun, h, one_div, mul_one]

/-- Сжимающийся масштаб `ε c = c^{-1/2}`. -/
def packetScale (c : ℝ) : ℝ := c ^ (-1/2 : ℝ)

/-- Координатная срезка пакета `ξ_c = ξ(y₀/δ) ξ(y₁/ε) ξ(y₂/ε)`. -/
def packetCut (δ : ℝ) (c : ℝ) (y : X) : ℝ :=
  ((packetBump : ℝ → ℝ) (y 0 / δ) * (packetBump : ℝ → ℝ) (y 1 / packetScale c)) *
    (packetBump : ℝ → ℝ) (y 2 / packetScale c)

lemma packetCut_contDiff (δ c : ℝ) : ContDiff ℝ (⊤ : ℕ∞) (packetCut δ c) := by
  unfold packetCut
  have h0 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => (packetBump : ℝ → ℝ) (y 0 / δ)) :=
    packetBump_contDiff.comp (by fun_prop)
  have h1 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => (packetBump : ℝ → ℝ) (y 1 / packetScale c)) :=
    packetBump_contDiff.comp (by fun_prop)
  have h2 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => (packetBump : ℝ → ℝ) (y 2 / packetScale c)) :=
    packetBump_contDiff.comp (by fun_prop)
  exact (h0.mul h1).mul h2

lemma packetCut_tsupport_subset (δ : ℝ) (hδ : 0 < δ) {c : ℝ} (hc : 0 < c) :
    tsupport (packetCut δ c) ⊆
      {y : X | |y 0| < δ ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c} := by
  intro y hy
  have ht : 0 < packetScale c := Real.rpow_pos_of_pos hc _
  have h0 : y ∈ tsupport (fun y : X => (packetBump : ℝ → ℝ) (y 0 / δ)) :=
    tsupport_mul_subset_left (tsupport_mul_subset_left hy)
  have h1 : y ∈ tsupport (fun y : X => (packetBump : ℝ → ℝ) (y 1 / packetScale c)) :=
    tsupport_mul_subset_right (tsupport_mul_subset_left hy)
  have h2 : y ∈ tsupport (fun y : X => (packetBump : ℝ → ℝ) (y 2 / packetScale c)) :=
    tsupport_mul_subset_right hy
  have e0 := tsupport_comp_subset_preimage (g := (packetBump : ℝ → ℝ))
    (f := fun y : X => y 0 / δ) (by fun_prop) h0
  have e1 := tsupport_comp_subset_preimage (g := (packetBump : ℝ → ℝ))
    (f := fun y : X => y 1 / packetScale c) (by fun_prop) h1
  have e2 := tsupport_comp_subset_preimage (g := (packetBump : ℝ → ℝ))
    (f := fun y : X => y 2 / packetScale c) (by fun_prop) h2
  simp only [Set.mem_preimage] at e0 e1 e2
  have b0 := packetBump_tsupport e0
  have b1 := packetBump_tsupport e1
  have b2 := packetBump_tsupport e2
  rw [Set.mem_Ioo] at b0 b1 b2
  refine ⟨?_, ?_, ?_⟩
  · rw [abs_lt]
    constructor
    · have := b0.1; rw [lt_div_iff₀ hδ] at this; linarith
    · have := b0.2; rw [div_lt_iff₀ hδ] at this; linarith
  · rw [abs_lt]
    constructor
    · have := b1.1; rw [lt_div_iff₀ ht] at this; linarith
    · have := b1.2; rw [div_lt_iff₀ ht] at this; linarith
  · rw [abs_lt]
    constructor
    · have := b2.1; rw [lt_div_iff₀ ht] at this; linarith
    · have := b2.2; rw [div_lt_iff₀ ht] at this; linarith

lemma integral_tangent_window_sq (ε : ℝ) (hε : 0 < ε) :
    ∫ z1 : ℝ, ∫ z2 : ℝ, (packetBump : ℝ → ℝ) (z1 / ε) ^ 2 *
        (packetBump : ℝ → ℝ) (z2 / ε) ^ 2
      = ε ^ 2 * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2 := by
  have h1 := integral_packetBump_scale ε hε
  rw [show (∫ z1 : ℝ, ∫ z2 : ℝ, (packetBump : ℝ → ℝ) (z1 / ε) ^ 2 *
        (packetBump : ℝ → ℝ) (z2 / ε) ^ 2)
      = (∫ z1 : ℝ, (packetBump : ℝ → ℝ) (z1 / ε) ^ 2) *
        ∫ z2 : ℝ, (packetBump : ℝ → ℝ) (z2 / ε) ^ 2 by
    simp_rw [integral_const_mul]
    rw [integral_mul_const]]
  rw [h1]
  ring

/-- Геометрический множитель положителен при `a ≠ 0`. -/
lemma Cgeom_pos (a : V) (ha : a ≠ 0) :
    0 < (1 / 2 : ℝ) * ‖a‖ ^ 2 * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2 := by
  let b : ContDiffBump (0 : ℝ) := packetBump
  have hnorm : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have hInt : 0 < ∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2 := by
    have hnonneg : 0 ≤ᵐ[volume] fun s : ℝ => (packetBump : ℝ → ℝ) s ^ 2 :=
      Filter.Eventually.of_forall fun s => sq_nonneg _
    have hbcs : HasCompactSupport (packetBump : ℝ → ℝ) := by
      change IsCompact (tsupport (packetBump : ℝ → ℝ))
      rw [show tsupport (packetBump : ℝ → ℝ) = Metric.closedBall 0 b.rOut from
        ContDiffBump.tsupport_eq b]
      exact isCompact_closedBall _ _
    have hcs : HasCompactSupport fun s : ℝ => (packetBump : ℝ → ℝ) s ^ 2 :=
      hbcs.mono fun s hs => fun h0 => hs (sq_eq_zero_iff.mpr h0)
    have hint : Integrable fun s : ℝ => (packetBump : ℝ → ℝ) s ^ 2 :=
      (packetBump_contDiff.continuous.pow 2).integrable_of_hasCompactSupport hcs
    rw [integral_pos_iff_support_of_nonneg_ae hnonneg hint]
    have hsupp : Function.support (fun s : ℝ => (packetBump : ℝ → ℝ) s ^ 2) =
        Metric.ball (0 : ℝ) b.rOut := by
      rw [show (fun s : ℝ => (packetBump : ℝ → ℝ) s ^ 2) =
          fun s => (packetBump : ℝ → ℝ) s * (packetBump : ℝ → ℝ) s from funext fun s => sq _,
        Function.support_mul, ContDiffBump.support_eq b]
      exact inter_self _
    rw [hsupp]
    exact Metric.isOpen_ball.measure_pos volume (Metric.nonempty_ball.mpr b.rOut_pos)
  exact mul_pos (mul_pos (by norm_num) (pow_pos hnorm 2)) (pow_pos hInt 2)
/-- Модельный предел ведущего члена энергии поперечного пакета при постоянных
коэффициентах и плоской метрике:
`‖a‖² G c² (∫₀^δ ξ² e^{−2ct}) ε² (∫ξ²)² → ‖a‖² G (1/2) (∫ξ²)²`, где
`ε = c^{−1/2}`. -/
theorem transverseModelEnergy_tendsto (δ G : ℝ) (hδ : 0 < δ) (a : V) :
    Tendsto (fun c : ℝ =>
        ‖a‖ ^ 2 * G * (c ^ 2 * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t))
        * ((c ^ (-1/2 : ℝ)) ^ 2 * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2))
      atTop (nhds (‖a‖ ^ 2 * G * (1 / 2) * (∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2) ^ 2)) := by
  set C0 : ℝ := ∫ s : ℝ, (packetBump : ℝ → ℝ) s ^ 2 with hC0
  have hbase := laplace_marginal_packetBump δ hδ
  have hscaled := hbase.const_mul (‖a‖ ^ 2 * G * C0 ^ 2)
  have hEq : (fun c : ℝ => ‖a‖ ^ 2 * G * C0 ^ 2 * (c * ∫ t in (0 : ℝ)..δ,
        (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t)))
      =ᶠ[atTop] (fun c : ℝ =>
        ‖a‖ ^ 2 * G * (c ^ 2 * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t))
        * ((c ^ (-1/2 : ℝ)) ^ 2 * C0 ^ 2)) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with c hc
    have hpow : (c ^ (-1/2 : ℝ)) ^ 2 = c⁻¹ := by
      rw [sq, ← Real.rpow_add hc, show (-1/2 : ℝ) + (-1/2) = -1 by norm_num,
        Real.rpow_neg_one]
    rw [hpow]
    have hcne : c ≠ 0 := ne_of_gt hc
    have hc2 : c ^ 2 * c⁻¹ = c := by
      rw [sq]
      field_simp
    have hc1 : (c ^ 2 * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t)) * c⁻¹
        = c * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t) := by
      rw [mul_assoc, mul_comm _ c⁻¹, ← mul_assoc, hc2]
    calc ‖a‖ ^ 2 * G * C0 ^ 2 * (c * ∫ t in (0 : ℝ)..δ,
          (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t))
        = ‖a‖ ^ 2 * G * (c * ∫ t in (0 : ℝ)..δ,
            (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t)) * C0 ^ 2 := by ring
      _ = ‖a‖ ^ 2 * G * ((c ^ 2 * ∫ t in (0 : ℝ)..δ,
            (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t)) * c⁻¹) * C0 ^ 2 := by
            rw [hc1]
      _ = ‖a‖ ^ 2 * G * (c ^ 2 * ∫ t in (0 : ℝ)..δ,
            (packetBump : ℝ → ℝ) (t / δ) ^ 2 * Real.exp (-2 * c * t)) * (c⁻¹ * C0 ^ 2) := by
            ring
  have hfin := hscaled.congr' hEq
  simpa [hC0, mul_assoc, mul_comm, mul_left_comm] using hfin

/-! ## 4. Сведение цели к асимптотике DN на поперечном пакете

Оставшаяся аналитическая часть (шаги 3–4 плана) состоит в построении
поперечного пакета `u_c` и доказательстве
`DN Ω K G (trace u_c) (trace u_c) → C_geom * G x₀`. Ниже показано, что этой
асимптотики достаточно: геометрический множитель `C_geom` один и тот же для
обоих материалов, поэтому совпадение `DN` влечёт совпадение `G` на границе. -/

/-- Условная форма шага 2D-2a: если для каждого допустимого материала и
каждой граничной точки пакет `f c` даёт `DN`-асимптотику `C x₀ * G x₀` с
положительным геометрическим множителем `C x₀`, то `DN₁ = DN₂` влечёт
`G₁ = G₂` на `frontier Ω`. -/
theorem boundary_shear_modulus_unique_of_asymptotic
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (Cgeom : X → ℝ) (hCgeom : ∀ x₀ ∈ frontier Ω, 0 < Cgeom x₀)
    (f : ℝ → BoundaryData Ω)
    (hAsym : ∀ (K G : X → ℝ), Admissible Ω K G → ∀ x₀ ∈ frontier Ω,
      Tendsto (fun c => DN Ω K G (f c) (f c)) atTop (nhds (Cgeom x₀ * G x₀))) :
    ∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀ := by
  intro x₀ hx₀
  have h₁ := hAsym K₁ G₁ ha₁ x₀ hx₀
  have h₂ := hAsym K₂ G₂ ha₂ x₀ hx₀
  have heq : (fun c => DN Ω K₁ G₁ (f c) (f c)) = fun c => DN Ω K₂ G₂ (f c) (f c) := by
    funext c
    rw [hDN]
  rw [heq] at h₁
  have hlim : Cgeom x₀ * G₁ x₀ = Cgeom x₀ * G₂ x₀ := tendsto_nhds_unique h₁ h₂
  exact mul_left_cancel₀ (ne_of_gt (hCgeom x₀ hx₀)) hlim

/-! ## 5. Конкретный пакет и его нормы (шаг 2D-2a, пункты A1–A2)

Фиксируем граничную точку `x₀ ∈ frontier Ω`, карту `e'` с `e' x₀ = 0`
(сдвиг карты из `exists_chart_cylinder`), цилиндр `chartCylinder x₀ e' δ ε₀`
и пакет `u_c c = packetH1 Ω hΩ e' (packetCut δ c) a_perp …`.

Сначала собираются весовые моменты `∫₀^∞ yᵏ e^{−2 c y} dy` (`k = 0, 1, 2`),
затем элементарные свойства срезки `packetCut` (неотрицательность, `≤ 1`,
носитель в цилиндре, компактный носитель), и наконец сам пакет `u_c`
с тривиальным свидетельством `u_c c ∈ H1 Ω`. -/

/-- `∫₀^∞ e^{−2 c t} dt = c⁻¹ / 2`. -/
lemma weighted_moment_zero (c : ℝ) (hc : 0 < c) :
    ∫ t in Set.Ioi 0, Real.exp (-2 * c * t) = c⁻¹ / 2 := by
  rw [integral_exp_neg_two_mul_Ioi c hc]
  have hc' : c ≠ 0 := ne_of_gt hc
  field_simp

/-- `∫₀^∞ t e^{−2 c t} dt = 1 / (4 c²)`. -/
lemma weighted_moment_one (c : ℝ) (hc : 0 < c) :
    ∫ t in Set.Ioi 0, t * Real.exp (-2 * c * t) = 1 / (4 * c ^ 2) := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 2) (r := 2 * c)
    (by norm_num) (by positivity)
  have hfun : (fun t : ℝ => t * Real.exp (-2 * c * t)) =
      fun t => t ^ ((2 : ℝ) - 1) * Real.exp (-((2 * c) * t)) := by
    funext t
    rw [show (2 : ℝ) - 1 = 1 by norm_num, Real.rpow_one]
    congr 2
    ring
  rw [hfun, h, Real.rpow_ofNat]
  have hG : Real.Gamma 2 = 1 := by
    simp
  rw [hG, mul_one]
  ring

/-- `∫₀^∞ t² e^{−2 c t} dt = 1 / (4 c³)`. -/
lemma weighted_moment_two (c : ℝ) (hc : 0 < c) :
    ∫ t in Set.Ioi 0, t ^ 2 * Real.exp (-2 * c * t) = 1 / (4 * c ^ 3) := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 3) (r := 2 * c)
    (by norm_num) (by positivity)
  have hfun : (fun t : ℝ => t ^ 2 * Real.exp (-2 * c * t)) =
      fun t => t ^ ((3 : ℝ) - 1) * Real.exp (-((2 * c) * t)) := by
    funext t
    rw [show (3 : ℝ) - 1 = 2 by norm_num,
      show -2 * c * t = -((2 * c) * t) by ring, Real.rpow_ofNat]
  rw [hfun, h, Real.rpow_ofNat]
  have hG : Real.Gamma 3 = 2 := by
    simp
  rw [hG]
  ring

/-- `packetScale c = c^{-1/2}` положителен при `c > 0`. -/
lemma packetScale_pos {c : ℝ} (hc : 0 < c) : 0 < packetScale c :=
  Real.rpow_pos_of_pos hc _

/-- `(packetScale c)² = c⁻¹`. -/
lemma packetScale_sq {c : ℝ} (hc : 0 < c) : packetScale c ^ 2 = c⁻¹ := by
  rw [packetScale, sq, ← Real.rpow_add hc, show (-1/2 : ℝ) + (-1/2) = -1 by norm_num,
    Real.rpow_neg_one]

lemma packetCut_nonneg (δ c : ℝ) (y : X) : 0 ≤ packetCut δ c y := by
  unfold packetCut
  exact mul_nonneg (mul_nonneg (packetBump_nonneg _) (packetBump_nonneg _))
    (packetBump_nonneg _)

lemma packetCut_le_one (δ c : ℝ) (y : X) : packetCut δ c y ≤ 1 := by
  unfold packetCut
  have h1 : (packetBump : ℝ → ℝ) (y 0 / δ) * (packetBump : ℝ → ℝ) (y 1 / packetScale c)
      ≤ 1 := by
    have := mul_le_mul (packetBump_le_one (y 0 / δ)) (packetBump_le_one (y 1 / packetScale c))
      (packetBump_nonneg _) zero_le_one
    simpa using this
  have h2 := mul_le_mul h1 (packetBump_le_one (y 2 / packetScale c))
    (packetBump_nonneg _) zero_le_one
  simpa using h2

lemma abs_packetCut_le_one (δ c : ℝ) (y : X) : |packetCut δ c y| ≤ 1 := by
  rw [abs_of_nonneg (packetCut_nonneg δ c y)]
  exact packetCut_le_one δ c y

lemma packetCut_sq_le_one (δ c : ℝ) (y : X) : packetCut δ c y ^ 2 ≤ 1 := by
  have h0 := packetCut_nonneg δ c y
  have h1 := packetCut_le_one δ c y
  nlinarith

/-- Носитель срезки лежит в координатном прямоугольнике цилиндра. -/
lemma packetCut_support_subset (δ : ℝ) (hδ : 0 < δ) {c : ℝ} (hc : 0 < c) :
    Function.support (packetCut δ c) ⊆
      {y : X | |y 0| < δ ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c} :=
  fun y hy => packetCut_tsupport_subset δ hδ hc (subset_tsupport _ hy)

/-- Носитель срезки компактен (замкнутое подмножество ограниченного
прямоугольника). -/
lemma packetCut_hasCompactSupport (δ : ℝ) (hδ : 0 < δ) {c : ℝ} (hc : 0 < c) :
    HasCompactSupport (packetCut δ c) := by
  have hε : 0 < packetScale c := packetScale_pos hc
  have hsub : tsupport (packetCut δ c) ⊆
      Metric.closedBall (0 : X) (δ + packetScale c + packetScale c) := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δ hδ hc hy
    rw [Metric.mem_closedBall, dist_zero_right]
    have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
      rw [PiLp.norm_eq_of_L2]
      have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
        Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
      calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
            Real.sqrt_le_sqrt hsq
        _ = ∑ i : Fin 3, ‖y i‖ :=
            Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
    rw [Fin.sum_univ_three] at hnorm
    have b0 : ‖y 0‖ ≤ δ := by rw [Real.norm_eq_abs]; exact h0.le
    have b1 : ‖y 1‖ ≤ packetScale c := by rw [Real.norm_eq_abs]; exact h1.le
    have b2 : ‖y 2‖ ≤ packetScale c := by rw [Real.norm_eq_abs]; exact h2.le
    linarith
  exact (isCompact_closedBall (0 : X) _).of_isClosed_subset (isClosed_tsupport _) hsub

/-- **A1, геометрия.** Для `x₀ ∈ frontier Ω` существует карта `e'` с `e' x₀ = 0`
(сдвиг карты из `SmoothBoundary` на `−e x₀` в образе) и радиусы `δ, ε₀ > 0`,
такие что координатный цилиндр с центром `0` лежит в `e'.target`, `e'.symm`
гладка на нём, и положительность первой координаты соответствует `Ω`. -/
theorem exists_packet_chart (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (hx₀ : x₀ ∈ frontier Ω) :
    ∃ (e : OpenPartialHomeomorph X X) (δ ε₀ : ℝ),
      0 < δ ∧ 0 < ε₀ ∧ e x₀ = 0 ∧
      ContDiffOn ℝ (⊤ : ℕ∞) e e.source ∧
      ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀) ∧
      chartCylinder x₀ e δ ε₀ ⊆ e.target ∧
      (∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0)) := by
  obtain ⟨e, hx₀src, he, hesymm0, he0, hsign⟩ := hΩ.2.2.2 x₀ hx₀
  have ha : e x₀ ∈ e.target := e.map_source hx₀src
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp e.open_target (e x₀) ha
  have hδ : 0 < r / 2 := by positivity
  have hε : 0 < r / 2 := by positivity
  have hsub : chartCylinder x₀ e (r / 2) (r / 2) ⊆ e.target := by
    intro y hy
    apply hball
    rw [Metric.mem_ball]
    obtain ⟨h0, h1, h2⟩ := hy
    have h0' : |y 0 - (e x₀) 0| < r / 2 := by rw [he0]; simpa using h0
    have hcoord : ∀ i : Fin 3, ‖(y - e x₀) i‖ < r / 2 := by
      intro i
      fin_cases i
      · simpa [PiLp.sub_apply, Real.norm_eq_abs] using h0'
      · simpa [PiLp.sub_apply, Real.norm_eq_abs] using h1
      · simpa [PiLp.sub_apply, Real.norm_eq_abs] using h2
    have hcoord_sq : ∀ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 < (r / 2) ^ 2 := by
      intro i
      have h := hcoord i
      nlinarith [h, norm_nonneg ((y - e x₀) i), hr]
    have hsum_lt : ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 < r ^ 2 := by
      have hsum : ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 <
          ∑ _ : Fin 3, (r / 2) ^ 2 :=
        Finset.sum_lt_sum (fun i _ => (hcoord_sq i).le)
          ⟨0, Finset.mem_univ _, hcoord_sq 0⟩
      have hthree : ∑ _ : Fin 3, (r / 2) ^ 2 = 3 * (r / 2) ^ 2 := by simp
      rw [hthree] at hsum
      nlinarith [hsum, hr]
    have hnorm_lt : ‖y - e x₀‖ < r := by
      have hsq : ‖y - e x₀‖ ^ 2 = ∑ i : Fin 3, ‖(y - e x₀) i‖ ^ 2 :=
        PiLp.norm_sq_eq_of_L2 (fun _ : Fin 3 => ℝ) (y - e x₀)
      have hn : 0 ≤ ‖y - e x₀‖ := norm_nonneg _
      nlinarith [hsq, hsum_lt, hn, hr]
    simpa [dist_eq_norm] using hnorm_lt
  have hesymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e (r / 2) (r / 2)) :=
    hesymm0.mono hsub
  have hsign' : ∀ y ∈ chartCylinder x₀ e (r / 2) (r / 2), (e.symm y ∈ Ω ↔ 0 < y 0) := by
    intro y hy
    have hyt : y ∈ e.target := hsub hy
    have hys : e.symm y ∈ e.source := e.map_target hyt
    have hs := hsign (e.symm y) hys
    rwa [e.right_inv hyt] at hs
  let T : X ≃ₜ X := Homeomorph.addRight (-(e x₀))
  let e' : OpenPartialHomeomorph X X := e.transHomeomorph T
  have hTcoe : ∀ z : X, T z = z + (-(e x₀)) := fun z => by simp [T]
  have he'apply : ∀ x : X, e' x = e x + (-(e x₀)) := by
    intro x
    rw [show e' = e.trans T.toOpenPartialHomeomorph from
      OpenPartialHomeomorph.transHomeomorph_eq_trans e T,
      OpenPartialHomeomorph.trans_apply]
    simp [T]
  have he'0 : e' x₀ = 0 := by
    rw [he'apply]
    simp
  have hTsymm : ((T.toOpenPartialHomeomorph).symm : X → X) = fun z => z + e x₀ := by
    rw [← Homeomorph.symm_toOpenPartialHomeomorph]
    simp [T, Homeomorph.addRight_symm]
  have he'symm : ∀ y : X, e'.symm y = e.symm (y + e x₀) := by
    intro y
    rw [show e' = e.trans T.toOpenPartialHomeomorph from
      OpenPartialHomeomorph.transHomeomorph_eq_trans e T,
      OpenPartialHomeomorph.coe_trans_symm]
    simp only [Function.comp_apply, hTsymm]
  have hshift_maps : MapsTo (fun y : X => y + e x₀)
      (chartCylinder x₀ e' (r / 2) (r / 2)) (chartCylinder x₀ e (r / 2) (r / 2)) := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    simp only [he'0] at h1 h2
    refine ⟨?_, ?_, ?_⟩
    · have hz : (y + e x₀) 0 = y 0 := by
        rw [PiLp.add_apply, he0, add_zero]
      rw [hz]; simpa using h0
    · have hz : (y + e x₀) 1 - (e x₀) 1 = y 1 := by
        rw [PiLp.add_apply]; ring
      rw [hz]; simpa using h1
    · have hz : (y + e x₀) 2 - (e x₀) 2 = y 2 := by
        rw [PiLp.add_apply]; ring
      rw [hz]; simpa using h2
  refine ⟨e', r / 2, r / 2, hδ, hε, he'0, ?_, ?_, ?_, ?_⟩
  · have hsrc : e'.source = e.source := by
      rw [show e' = e.trans T.toOpenPartialHomeomorph from
        OpenPartialHomeomorph.transHomeomorph_eq_trans e T,
        OpenPartialHomeomorph.trans_source]
      simp
    have hfun : e' = T ∘ e := by
      funext x
      rw [he'apply x]
      simp [T]
    have hTcd : ContDiff ℝ (⊤ : ℕ∞) (T : X → X) := by
      rw [show (T : X → X) = fun z => z + (-(e x₀)) from funext hTcoe]
      exact contDiff_id.add contDiff_const
    rw [hsrc, hfun]
    exact hTcd.comp_contDiffOn he
  · have hshift_cd : ContDiffOn ℝ (⊤ : ℕ∞) (fun y : X => y + e x₀)
        (chartCylinder x₀ e' (r / 2) (r / 2)) :=
      (contDiff_id.add contDiff_const).contDiffOn
    have hcomp := hesymm.comp hshift_cd hshift_maps
    exact hcomp.congr fun y _ => he'symm y
  · intro y hy
    have hmem : y + e x₀ ∈ e.target := hsub (hshift_maps hy)
    have htgt : e'.target = (fun y : X => y + e x₀) ⁻¹' e.target := by
      rw [show e' = e.trans T.toOpenPartialHomeomorph from
        OpenPartialHomeomorph.transHomeomorph_eq_trans e T,
        OpenPartialHomeomorph.trans_target]
      simp only [Homeomorph.toOpenPartialHomeomorph_target, Set.univ_inter, hTsymm]
    rw [htgt]
    exact hmem
  · intro y hy
    have hmem := hshift_maps hy
    have hz : (y + e x₀) 0 = y 0 := by
      rw [PiLp.add_apply, he0, add_zero]
    have hres := hsign' (y + e x₀) hmem
    rw [← he'symm y, hz] at hres
    exact hres

/-- Объём координатного прямоугольника `{|y₀| < δ, |y₁| < ε, |y₂| < ε}` в `X`. -/
lemma volume_box_X (δ ε : ℝ) (hδ : 0 < δ) (hε : 0 < ε) :
    volume ({y : X | |y 0| < δ ∧ |y 1| < ε ∧ |y 2| < ε})
      = ENNReal.ofReal (8 * δ * ε ^ 2) := by
  let eL : X ≃L[ℝ] (Fin 3 → ℝ) := EuclideanSpace.equiv (Fin 3) ℝ
  have hmap : MeasurePreserving eL volume volume := by
    simpa only [eL, EuclideanSpace.equiv, PiLp.coe_continuousLinearEquiv] using
      (PiLp.volume_preserving_ofLp (ι := Fin 3))
  let r : Fin 3 → ℝ := fun i => if i = 0 then δ else ε
  have hset : {y : X | |y 0| < δ ∧ |y 1| < ε ∧ |y 2| < ε}
      = eL ⁻¹' (Set.pi Set.univ (fun i : Fin 3 => Set.Ioo (-(r i)) (r i))) := by
    ext y
    have hcoord : ∀ i : Fin 3, eL y i = y i := fun i => rfl
    simp only [mem_ofPred_eq, mem_preimage, Set.mem_pi, mem_univ, true_implies, mem_Ioo, r,
      hcoord]
    constructor
    · rintro ⟨h0, h1, h2⟩ i
      fin_cases i
      · simpa [abs_lt] using h0
      · simpa [abs_lt] using h1
      · simpa [abs_lt] using h2
    · intro h
      exact ⟨by simpa [abs_lt] using h 0, by simpa [abs_lt] using h 1,
        by simpa [abs_lt] using h 2⟩
  have hpre : volume (eL ⁻¹' (Set.pi Set.univ (fun i : Fin 3 => Set.Ioo (-(r i)) (r i))))
      = volume (Set.pi Set.univ (fun i : Fin 3 => Set.Ioo (-(r i)) (r i))) := by
    rw [← hmap.map_eq]
    exact (Measure.map_apply eL.continuous.measurable
      (MeasurableSet.pi Set.countable_univ (fun i _ => measurableSet_Ioo))).symm
  rw [hset, hpre, Real.volume_pi_Ioo]
  have hprod : (∏ i : Fin 3, ENNReal.ofReal (r i - -(r i)))
      = ENNReal.ofReal (8 * δ * ε ^ 2) := by
    rw [Fin.prod_univ_three]
    simp only [r, Fin.isValue, ite_true]
    rw [ite_eq_right (show (1 : Fin 3) ≠ 0 by decide), ite_eq_right (show (2 : Fin 3) ≠ 0 by decide)]
    simp only [sub_neg_eq_add]
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    congr 1
    ring
  exact hprod

/-- Объём цилиндра с центром `0`: `volume (chartCylinder x₀ e δ ε) = 8 δ ε²`. -/
lemma volume_chartCylinder_zero {x₀ : X} (e : OpenPartialHomeomorph X X) (δ ε : ℝ)
    (hδ : 0 < δ) (hε : 0 < ε) (he0 : e x₀ = 0) :
    volume (chartCylinder x₀ e δ ε) = ENNReal.ofReal (8 * δ * ε ^ 2) := by
  have hset : chartCylinder x₀ e δ ε = {y : X | |y 0| < δ ∧ |y 1| < ε ∧ |y 2| < ε} := by
    ext y
    simp [chartCylinder, he0]
  rw [hset, volume_box_X δ ε hδ hε]

/-- Вещественный объём цилиндра с центром `0`:
`volume.real (chartCylinder x₀ e δ ε) = 8 δ ε²`. -/
lemma volumeReal_chartCylinder_zero {x₀ : X} (e : OpenPartialHomeomorph X X) (δ ε : ℝ)
    (hδ : 0 < δ) (hε : 0 < ε) (he0 : e x₀ = 0) :
    volume.real (chartCylinder x₀ e δ ε) = 8 * δ * ε ^ 2 := by
  rw [measureReal_def, volume_chartCylinder_zero e δ ε hδ hε he0]
  exact ENNReal.toReal_ofReal (by positivity)

/-- **A2, L²-норма.** Для пакета `chartExt e (packetCut δp c) a` (нормальный
масштаб срезки `δp` меньше радиуса цилиндра `δ`) интеграл квадрата нормы по `Ω`
есть `O(c⁻¹)`.

Идея: носитель лежит в `e.symm '' tsupport (packetCut δp c)`; замена
`x = e.symm y` на носителе даёт якобиан, ограниченный на фиксированном
компакте; `packetCut² ≤ 1` и объём прямоугольника `8 δ ε² = 8 δ c⁻¹`. -/
theorem chartExt_norm_sq_integral_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ c : ℝ, 0 < c → packetScale c < ε₀ / 2 →
      ∫ x in Ω, ‖chartExt e (packetCut δp c) a x‖ ^ 2 ≤ C * c⁻¹ := by
  have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
  let K : Set X := {y : X | |y 0| ≤ δp ∧ |y 1| ≤ ε₀ / 2 ∧ |y 2| ≤ ε₀ / 2}
  have hK_closed : IsClosed K := by
    have h0 : IsClosed {y : X | |y 0| ≤ δp} :=
      isClosed_le (continuous_coord 0).abs continuous_const
    have h1 : IsClosed {y : X | |y 1| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 1).abs continuous_const
    have h2 : IsClosed {y : X | |y 2| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 2).abs continuous_const
    have hK_eq : K = {y : X | |y 0| ≤ δp} ∩ {y : X | |y 1| ≤ ε₀ / 2} ∩
        {y : X | |y 2| ≤ ε₀ / 2} := by
      ext y; simp [K, and_assoc]
    rw [hK_eq]
    exact (h0.inter h1).inter h2
  have hK_bound : IsCompact K := by
    have hsub : K ⊆ Metric.closedBall (0 : X) (δp + ε₀ / 2 + ε₀ / 2) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := hy
      rw [Metric.mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
        rw [PiLp.norm_eq_of_L2]
        have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
          Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
        calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
              Real.sqrt_le_sqrt hsq
          _ = ∑ i : Fin 3, ‖y i‖ :=
              Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
      rw [Fin.sum_univ_three] at hnorm
      have b0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact h0
      have b1 : ‖y 1‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h1
      have b2 : ‖y 2‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h2
      linarith
    exact (isCompact_closedBall (0 : X) _).of_isClosed_subset hK_closed hsub
  have hK_sub : K ⊆ chartCylinder x₀ e δ ε₀ := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    refine ⟨lt_of_le_of_lt h0 hδpδ, ?_, ?_⟩
    · rw [he0coord 1, sub_zero]; linarith
    · rw [he0coord 2, sub_zero]; linarith
  have hcyl_open : IsOpen (chartCylinder x₀ e δ ε₀) := isOpen_chartCylinder x₀ e δ ε₀
  have hdet_cont : ContinuousOn (fun y : X => (fderiv ℝ e.symm y).det) (chartCylinder x₀ e δ ε₀) := by
    have hfd := hsymm.continuousOn_fderiv_of_isOpen hcyl_open (by simp)
    exact ContinuousLinearMap.continuous_det.comp_continuousOn hfd
  obtain ⟨Cdet, hCdet⟩ := hK_bound.exists_bound_of_continuousOn (hdet_cont.mono hK_sub)
  have hδpos : 0 < δ := lt_trans hδp hδpδ
  refine ⟨‖a‖ ^ 2 * (max Cdet 0) * 8 * δ, by positivity, ?_⟩
  intro c hc hε
  have hεpos : 0 < packetScale c := packetScale_pos hc
  set ξ : X → ℝ := packetCut δp c with hξdef
  have hξcd : ContDiff ℝ (⊤ : ℕ∞) ξ := packetCut_contDiff δp c
  have hξcs : HasCompactSupport ξ := packetCut_hasCompactSupport δp hδp hc
  have hs_sub : tsupport ξ ⊆ K := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc hy
    exact ⟨h0.le, h1.le.trans hε.le, h2.le.trans hε.le⟩
  have hs_cyl : tsupport ξ ⊆ chartCylinder x₀ e δ ε₀ := fun y hy => hK_sub (hs_sub hy)
  have hsupp : tsupport ξ ⊆ e.target := fun y hy => htarget (hs_cyl hy)
  have hdet_le : ∀ y ∈ tsupport ξ, |(fderiv ℝ e.symm y).det| ≤ max Cdet 0 := by
    intro y hy
    have h := hCdet y (hs_sub hy)
    rw [Real.norm_eq_abs] at h
    exact h.trans (le_max_left _ _)
  have hs_meas : MeasurableSet (tsupport ξ) := (isClosed_tsupport _).measurableSet
  have hf' : ∀ y ∈ tsupport ξ,
      HasFDerivWithinAt e.symm (fderiv ℝ e.symm y) (tsupport ξ) y := by
    intro y hy
    have hd : DifferentiableAt ℝ e.symm y :=
      (hsymm.contDiffAt (hcyl_open.mem_nhds (hs_cyl hy))).differentiableAt (by simp)
    exact hd.hasFDerivAt.hasFDerivWithinAt
  have hinj : InjOn e.symm (tsupport ξ) := by
    intro y1 hy1 y2 hy2 heq
    have h1 : y1 ∈ e.target := hsupp hy1
    have h2 : y2 ∈ e.target := hsupp hy2
    calc y1 = e (e.symm y1) := (e.right_inv h1).symm
      _ = e (e.symm y2) := by rw [heq]
      _ = y2 := e.right_inv h2
  have hchange := integral_image_eq_integral_abs_det_fderiv_smul (μ := volume)
    (f := e.symm) (f' := fun y => fderiv ℝ e.symm y) (s := tsupport ξ)
    (g := fun x => ‖chartExt e ξ a x‖ ^ 2) hs_meas hf' hinj
  have hcont : Continuous fun x => ‖chartExt e ξ a x‖ ^ 2 :=
    ((chartExt_contDiff e ξ a he hξcd hξcs hsupp).continuous.norm).pow 2
  have hcs : HasCompactSupport fun x => ‖chartExt e ξ a x‖ ^ 2 :=
    (chartExt_hasCompactSupport e ξ a hξcs hsupp).mono (fun x hx => by
      rw [Function.mem_support] at hx ⊢
      intro h0
      exact hx (by rw [h0]; simp))
  have hg_le : ∀ y ∈ tsupport ξ, ‖chartExt e ξ a (e.symm y)‖ ^ 2 ≤ ‖a‖ ^ 2 := by
    intro y hy
    have hyt : y ∈ e.target := hsupp hy
    have hsrc : e.symm y ∈ e.source := e.map_target hyt
    have hval : chartExt e ξ a (e.symm y) = ξ y • a := by
      simp [chartExt, hsrc, e.right_inv hyt]
    rw [hval, norm_smul]
    have hξ : ‖ξ y‖ ≤ 1 := by
      rw [Real.norm_eq_abs]
      exact abs_packetCut_le_one δp c y
    calc (‖ξ y‖ * ‖a‖) ^ 2 ≤ (1 * ‖a‖) ^ 2 := by
          apply pow_le_pow_left₀ (by positivity)
          exact mul_le_mul_of_nonneg_right hξ (norm_nonneg a)
      _ = ‖a‖ ^ 2 := by ring
  have hconst_int : IntegrableOn (fun _ : X => max Cdet 0 * ‖a‖ ^ 2) (tsupport ξ) volume :=
    integrableOn_const hξcs.isCompact.measure_lt_top.ne
  have hmono : ∫ y in tsupport ξ, |(fderiv ℝ e.symm y).det| •
        ‖chartExt e ξ a (e.symm y)‖ ^ 2
      ≤ ∫ y in tsupport ξ, max Cdet 0 * ‖a‖ ^ 2 := by
    apply setIntegral_mono_of_nonneg
    · intro y hy
      rw [smul_eq_mul]
      exact mul_nonneg (abs_nonneg _) (by positivity)
    · intro y hy
      rw [smul_eq_mul]
      have hd := hdet_le y hy
      have hg := hg_le y hy
      have hCd : 0 ≤ max Cdet 0 := le_max_right _ _
      nlinarith [abs_nonneg ((fderiv ℝ e.symm y).det), norm_nonneg a]
    · exact hconst_int
  calc ∫ x in Ω, ‖chartExt e ξ a x‖ ^ 2
      ≤ ∫ x, ‖chartExt e ξ a x‖ ^ 2 :=
        setIntegral_le_integral (hcont.integrable_of_hasCompactSupport hcs)
          (ae_of_all _ fun x => sq_nonneg _)
    _ = ∫ x in e.symm '' tsupport ξ, ‖chartExt e ξ a x‖ ^ 2 :=
        (setIntegral_eq_integral_of_forall_compl_eq_zero (fun x hx => by
          rw [chartExt_eq_zero_of_notMem e ξ a hsupp hx]; simp)).symm
    _ = ∫ y in tsupport ξ, |(fderiv ℝ e.symm y).det| •
          ‖chartExt e ξ a (e.symm y)‖ ^ 2 := hchange
    _ ≤ ∫ y in tsupport ξ, max Cdet 0 * ‖a‖ ^ 2 := hmono
    _ = max Cdet 0 * ‖a‖ ^ 2 * volume.real (tsupport ξ) := by
        rw [setIntegral_const, smul_eq_mul]
        ring
    _ ≤ max Cdet 0 * ‖a‖ ^ 2 * (8 * δ * packetScale c ^ 2) := by
        have hδpos : 0 < δ := lt_trans hδp hδpδ
        have hvol : volume.real (tsupport ξ) ≤ 8 * δ * packetScale c ^ 2 := by
          have hsub : tsupport ξ ⊆ chartCylinder x₀ e δ (packetScale c) := by
            intro y hy
            obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc hy
            exact ⟨lt_of_lt_of_le h0 hδpδ.le, by rw [he0coord 1, sub_zero]; exact h1,
              by rw [he0coord 2, sub_zero]; exact h2⟩
          have hfin : volume (chartCylinder x₀ e δ (packetScale c)) ≠ ⊤ := by
            rw [volume_chartCylinder_zero e δ (packetScale c) hδpos hεpos he0]
            exact ENNReal.ofReal_ne_top
          calc volume.real (tsupport ξ) ≤ volume.real (chartCylinder x₀ e δ (packetScale c)) :=
                measureReal_mono hsub hfin
            _ = 8 * δ * packetScale c ^ 2 :=
                volumeReal_chartCylinder_zero e δ (packetScale c) hδpos hεpos he0
        exact mul_le_mul_of_nonneg_left hvol
          (mul_nonneg (le_max_right Cdet 0) (by positivity))
    _ = (‖a‖ ^ 2 * (max Cdet 0) * 8 * δ) * c⁻¹ := by
        rw [packetScale_sq hc]
        ring

/-- Конкретный поперечный пакет шага 2D-2a: `packetCut δ c (e' x) • a_perp`,
продолженный нулём вне `e'.source` и рассматриваемый как элемент `H1 Ω`. -/
def u_c (Ω : Set X) (hΩ : Domain Ω) (e : OpenPartialHomeomorph X X)
    (δ : ℝ) (a_perp : V) (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδ : 0 < δ) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCut δ c) ⊆ e.target) : H1 Ω :=
  packetH1 Ω hΩ e (packetCut δ c) a_perp he (packetCut_contDiff δ c)
    (packetCut_hasCompactSupport δ hδ hc) hsupp

/-- **A1.** `u_c c` лежит в `H1 Ω`: его класс `(L², ∇L²)` принадлежит замыканию
гладких струй (`H1 Ω` — подтип `Ambient Ω` по этому предикату). -/
lemma u_c_mem_H1 (Ω : Set X) (hΩ : Domain Ω) (e : OpenPartialHomeomorph X X)
    (δ : ℝ) (a_perp : V) (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδ : 0 < δ) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCut δ c) ⊆ e.target) :
    (u_c Ω hΩ e δ a_perp he hδ hc hsupp).val ∈ closure (SmoothJets Ω) :=
  (u_c Ω hΩ e δ a_perp he hδ hc hsupp).property

/-- Первая компонента пакета совпадает почти всюду с продолжением `chartExt`. -/
lemma u_c_val_eq_chartExt (Ω : Set X) (hΩ : Domain Ω) (e : OpenPartialHomeomorph X X)
    (δ : ℝ) (a_perp : V) (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδ : 0 < δ) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCut δ c) ⊆ e.target) :
    (u_c Ω hΩ e δ a_perp he hδ hc hsupp).val.1
      =ᵐ[volume.restrict Ω] chartExt e (packetCut δ c) a_perp :=
  MemLp.coeFn_toLp (chartExt_memLp Ω hΩ e (packetCut δ c) a_perp he
    (packetCut_contDiff δ c) (packetCut_hasCompactSupport δ hδ hc) hsupp)

/-- **A2, L²-норма пакета.** `∫_Ω ‖u_c c‖² = O(c⁻¹)`. -/
theorem packet_norm_sq_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), packetScale c < ε₀ / 2 →
      ∀ (hsupp : tsupport (packetCut δp c) ⊆ e.target),
      ∫ x in Ω, ‖(u_c Ω hΩ e δp a he hδp hc hsupp).val.1 x‖ ^ 2 ≤ C * c⁻¹ := by
  obtain ⟨C, hC, hbound⟩ :=
    chartExt_norm_sq_integral_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm htarget a
  refine ⟨C, hC, ?_⟩
  intro c hc hε hsupp
  rw [show ∫ x in Ω, ‖(u_c Ω hΩ e δp a he hδp hc hsupp).val.1 x‖ ^ 2
      = ∫ x in Ω, ‖chartExt e (packetCut δp c) a x‖ ^ 2 from by
    apply integral_congr_ae
    filter_upwards [u_c_val_eq_chartExt Ω hΩ e δp a he hδp hc hsupp] with x hx
    rw [hx]]
  exact hbound c hc hε

/-! ## 7. Оценка градиента пакета (шаг A2) -/

lemma packetBump_hasCompactSupport : HasCompactSupport (packetBump : ℝ → ℝ) := by
  change IsCompact (tsupport (packetBump : ℝ → ℝ))
  rw [show tsupport (packetBump : ℝ → ℝ) = Metric.closedBall 0 packetBump.rOut from
    ContDiffBump.tsupport_eq packetBump]
  exact isCompact_closedBall _ _

lemma exists_bound_deriv_packetBump :
    ∃ M : ℝ, 0 ≤ M ∧ ∀ t : ℝ, |deriv (packetBump : ℝ → ℝ) t| ≤ M := by
  have hcont : Continuous (deriv (packetBump : ℝ → ℝ)) :=
    packetBump_contDiff.continuous_deriv (by simp)
  have hsupp : Function.support (deriv (packetBump : ℝ → ℝ)) ⊆
      Metric.closedBall (0 : ℝ) packetBump.rOut := by
    intro t ht
    by_contra hmem
    have hopen : IsOpen (Metric.closedBall (0 : ℝ) packetBump.rOut)ᶜ :=
      Metric.isClosed_closedBall.isOpen_compl
    have heq : (packetBump : ℝ → ℝ) =ᶠ[𝓝 t] 0 := by
      filter_upwards [hopen.mem_nhds hmem] with u hu
      exact image_eq_zero_of_notMem_tsupport (by rwa [ContDiffBump.tsupport_eq packetBump])
    have hd0 : deriv (packetBump : ℝ → ℝ) t = 0 := by
      rw [heq.deriv_eq]
      simp
    exact ht (by simpa [Function.mem_support] using hd0)
  have hts : tsupport (deriv (packetBump : ℝ → ℝ)) ⊆
      Metric.closedBall (0 : ℝ) packetBump.rOut :=
    closure_minimal hsupp Metric.isClosed_closedBall
  have hcs : HasCompactSupport (deriv (packetBump : ℝ → ℝ)) :=
    (isCompact_closedBall (0 : ℝ) _).of_isClosed_subset (isClosed_tsupport _) hts
  obtain ⟨M, hM⟩ := hcs.exists_bound_of_continuousOn hcont.continuousOn
  refine ⟨max M 0, le_max_right _ _, fun t => ?_⟩
  by_cases ht : t ∈ tsupport (deriv (packetBump : ℝ → ℝ))
  · have h := hM t ht
    rw [Real.norm_eq_abs] at h
    exact h.trans (le_max_left _ _)
  · have hzero : deriv (packetBump : ℝ → ℝ) t = 0 := by
      by_contra h
      exact ht (subset_tsupport _ (by simpa [Function.mem_support] using h))
    rw [hzero, abs_zero]
    exact le_max_right _ _

lemma norm_fderiv_bump_coord_le (M : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t : ℝ, |deriv (packetBump : ℝ → ℝ) t| ≤ M)
    {s : ℝ} (hs : 0 < s) (i : Fin 3) (y : X) :
    ‖fderiv ℝ (fun z : X => (packetBump : ℝ → ℝ) (z i / s)) y‖ ≤ M * s⁻¹ := by
  have hξd : DifferentiableAt ℝ (packetBump : ℝ → ℝ) (y i / s) :=
    (packetBump_contDiff.differentiable (by simp)).differentiableAt
  have hfd : DifferentiableAt ℝ (fun z : X => z i / s) y := by fun_prop
  rw [show (fun z : X => (packetBump : ℝ → ℝ) (z i / s))
      = (packetBump : ℝ → ℝ) ∘ (fun z : X => z i / s) from rfl,
    fderiv_comp (x := y) (f := fun z : X => z i / s)
    (g := (packetBump : ℝ → ℝ)) hξd hfd]
  refine (ContinuousLinearMap.opNorm_comp_le _ _).trans ?_
  have h1 : ‖fderiv ℝ (packetBump : ℝ → ℝ) (y i / s)‖ ≤ M := by
    rw [← norm_deriv_eq_norm_fderiv (𝕜 := ℝ), Real.norm_eq_abs]
    exact hM _
  have hf_deriv : fderiv ℝ (fun z : X => z i / s) y = s⁻¹ • EuclideanSpace.proj i := by
    have hfun : (fun z : X => z i / s) = fun z => ((s⁻¹ : ℝ) • EuclideanSpace.proj i) z := by
      funext z
      simp [div_eq_inv_mul]
    rw [hfun]
    exact (ContinuousLinearMap.hasFDerivAt _).fderiv
  have h2 : ‖fderiv ℝ (fun z : X => z i / s) y‖ ≤ s⁻¹ := by
    rw [hf_deriv, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hs)]
    have hproj : ‖EuclideanSpace.proj (𝕜 := ℝ) i‖ ≤ 1 := by
      apply ContinuousLinearMap.opNorm_le_bound (EuclideanSpace.proj (𝕜 := ℝ) i) zero_le_one
      intro z
      rw [EuclideanSpace.coe_proj ℝ, one_mul]
      exact PiLp.norm_apply_le z i
    nlinarith [hproj, inv_pos.mpr hs, norm_nonneg (EuclideanSpace.proj (𝕜 := ℝ) i)]
  exact mul_le_mul h1 h2 (norm_nonneg _) hM0

lemma norm_fderiv_packetCut_le (M : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t : ℝ, |deriv (packetBump : ℝ → ℝ) t| ≤ M)
    {δp c : ℝ} (hδp : 0 < δp) (hc : 0 < c) (y : X) :
    ‖fderiv ℝ (packetCut δp c) y‖ ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) := by
  have hε : 0 < packetScale c := packetScale_pos hc
  set f0 : X → ℝ := fun z => (packetBump : ℝ → ℝ) (z 0 / δp) with hf0
  set f1 : X → ℝ := fun z => (packetBump : ℝ → ℝ) (z 1 / packetScale c) with hf1
  set f2 : X → ℝ := fun z => (packetBump : ℝ → ℝ) (z 2 / packetScale c) with hf2
  have hcut : packetCut δp c = (f0 * f1) * f2 := rfl
  rw [hcut]
  have hb : Differentiable ℝ (packetBump : ℝ → ℝ) :=
    packetBump_contDiff.differentiable (by simp)
  have hd0 : DifferentiableAt ℝ f0 y := by rw [hf0]; fun_prop
  have hd1 : DifferentiableAt ℝ f1 y := by rw [hf1]; fun_prop
  have hd2 : DifferentiableAt ℝ f2 y := by rw [hf2]; fun_prop
  rw [fderiv_mul (hd0.mul hd1) hd2, fderiv_mul hd0 hd1]
  have hb0 : ‖fderiv ℝ f0 y‖ ≤ M * δp⁻¹ := norm_fderiv_bump_coord_le M hM0 hM hδp 0 y
  have hb1 : ‖fderiv ℝ f1 y‖ ≤ M * (packetScale c)⁻¹ :=
    norm_fderiv_bump_coord_le M hM0 hM hε 1 y
  have hb2 : ‖fderiv ℝ f2 y‖ ≤ M * (packetScale c)⁻¹ :=
    norm_fderiv_bump_coord_le M hM0 hM hε 2 y
  have hf0 : |f0 y| ≤ 1 := by rw [hf0]; rw [abs_of_nonneg (packetBump_nonneg _)]; exact packetBump_le_one _
  have hf1 : |f1 y| ≤ 1 := by rw [hf1]; rw [abs_of_nonneg (packetBump_nonneg _)]; exact packetBump_le_one _
  have hf2 : |f2 y| ≤ 1 := by rw [hf2]; rw [abs_of_nonneg (packetBump_nonneg _)]; exact packetBump_le_one _
  have h01 : |f0 y * f1 y| ≤ 1 := by
    rw [abs_mul]
    nlinarith [abs_nonneg (f0 y), abs_nonneg (f1 y), hf0, hf1]
  have hmain : ‖(f0 y * f1 y) • fderiv ℝ f2 y +
        f2 y • (f0 y • fderiv ℝ f1 y + f1 y • fderiv ℝ f0 y)‖
      ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) := by
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    have hinner : ‖f0 y • fderiv ℝ f1 y + f1 y • fderiv ℝ f0 y‖
        ≤ |f0 y| * ‖fderiv ℝ f1 y‖ + |f1 y| * ‖fderiv ℝ f0 y‖ := by
      refine (norm_add_le _ _).trans ?_
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    have hprod : |f2 y| * ‖f0 y • fderiv ℝ f1 y + f1 y • fderiv ℝ f0 y‖
        ≤ 1 * (|f0 y| * ‖fderiv ℝ f1 y‖ + |f1 y| * ‖fderiv ℝ f0 y‖) :=
      mul_le_mul hf2 hinner (norm_nonneg _) zero_le_one
    nlinarith [h01, hf0, hf1, hf2, hb0, hb1, hb2, hinner, hprod,
      abs_nonneg (f0 y), abs_nonneg (f1 y), abs_nonneg (f2 y),
      norm_nonneg (fderiv ℝ f0 y), norm_nonneg (fderiv ℝ f1 y),
      norm_nonneg (fderiv ℝ f2 y),
      mul_nonneg hM0 (inv_nonneg.mpr hδp.le), mul_nonneg hM0 (inv_nonneg.mpr hε.le)]
  exact hmain

/-- Сумма квадратов координатных производных `chartExt` для пакета. -/
lemma sum_coordDeriv_chartExt_sq_le (e : OpenPartialHomeomorph X X)
    (δp c : ℝ) (hδp : 0 < δp) (hc : 0 < c) (a : V) (M Ce : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t : ℝ, |deriv (packetBump : ℝ → ℝ) t| ≤ M)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    {x : X} (hx : x ∈ e.source) (hCe : ‖fderiv ℝ e x‖ ≤ Ce) :
    ∑ i, ‖coordDeriv (chartExt e (packetCut δp c) a) i x‖ ^ 2
      ≤ 3 * ‖a‖ ^ 2 * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) * Ce) ^ 2 := by
  have hξd : DifferentiableAt ℝ (packetCut δp c) (e x) :=
    ((packetCut_contDiff δp c).differentiable (by simp)).differentiableAt
  have hed : DifferentiableAt ℝ e x :=
    (he.contDiffAt (e.open_source.mem_nhds hx)).differentiableAt (by simp)
  have hφd : DifferentiableAt ℝ (fun z : X => packetCut δp c (e z)) x :=
    hξd.comp x hed
  have heq : chartExt e (packetCut δp c) a =ᶠ[𝓝 x]
      (fun z => packetCut δp c (e z) • a) := by
    filter_upwards [e.open_source.mem_nhds hx] with z hz
    simp [chartExt, hz]
  have hsm : HasFDerivAt (fun z : X => packetCut δp c (e z) • a)
      ((fderiv ℝ (fun z : X => packetCut δp c (e z)) x).smulRight a) x :=
    hφd.hasFDerivAt.smul_const a
  have hfderiv : fderiv ℝ (chartExt e (packetCut δp c) a) x
      = (fderiv ℝ (fun z : X => packetCut δp c (e z)) x).smulRight a := by
    rw [heq.fderiv_eq]
    exact hsm.fderiv
  have hcoord : ∀ i, coordDeriv (chartExt e (packetCut δp c) a) i x
      = (fderiv ℝ (fun z : X => packetCut δp c (e z)) x (coordVector i)) • a := by
    intro i
    dsimp [coordDeriv]
    rw [hfderiv, ContinuousLinearMap.smulRight_apply]
  have hL : ‖fderiv ℝ (fun z : X => packetCut δp c (e z)) x‖
      ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) * Ce := by
    rw [show (fun z : X => packetCut δp c (e z)) = packetCut δp c ∘ e from rfl,
      fderiv_comp (x := x) (f := e) (g := packetCut δp c) hξd hed]
    refine (ContinuousLinearMap.opNorm_comp_le _ _).trans ?_
    exact mul_le_mul (norm_fderiv_packetCut_le M hM0 hM hδp hc (e x)) hCe
      (norm_nonneg _) (mul_nonneg hM0 (add_nonneg (inv_nonneg.mpr hδp.le)
        (mul_nonneg (by norm_num) (inv_nonneg.mpr (packetScale_pos hc).le))))
  have hei : ∀ i : Fin 3, ‖coordVector i‖ = 1 := fun i => by simp [coordVector]
  have hsum : ∑ i : Fin 3, (fderiv ℝ (fun z : X => packetCut δp c (e z)) x
        (coordVector i)) ^ 2
      ≤ 3 * ‖fderiv ℝ (fun z : X => packetCut δp c (e z)) x‖ ^ 2 := by
    have hterm : ∀ i : Fin 3,
        (fderiv ℝ (fun z : X => packetCut δp c (e z)) x (coordVector i)) ^ 2
          ≤ ‖fderiv ℝ (fun z : X => packetCut δp c (e z)) x‖ ^ 2 := by
      intro i
      have h := (fderiv ℝ (fun z : X => packetCut δp c (e z)) x).le_opNorm (coordVector i)
      rw [hei i, mul_one] at h
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) h 2
    calc ∑ i : Fin 3, (fderiv ℝ (fun z : X => packetCut δp c (e z)) x (coordVector i)) ^ 2
        ≤ ∑ _ : Fin 3, ‖fderiv ℝ (fun z : X => packetCut δp c (e z)) x‖ ^ 2 :=
          Finset.sum_le_sum fun i _ => hterm i
      _ = 3 * ‖fderiv ℝ (fun z : X => packetCut δp c (e z)) x‖ ^ 2 := by
          simp
  calc ∑ i, ‖coordDeriv (chartExt e (packetCut δp c) a) i x‖ ^ 2
      = ∑ i, (fderiv ℝ (fun z : X => packetCut δp c (e z)) x (coordVector i)) ^ 2
          * ‖a‖ ^ 2 := by
        apply Finset.sum_congr rfl
        intro i _
        rw [hcoord i, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    _ = (∑ i, (fderiv ℝ (fun z : X => packetCut δp c (e z)) x (coordVector i)) ^ 2)
          * ‖a‖ ^ 2 := by rw [Finset.sum_mul]
    _ ≤ (3 * ‖fderiv ℝ (fun z : X => packetCut δp c (e z)) x‖ ^ 2) * ‖a‖ ^ 2 := by
        gcongr
    _ ≤ 3 * ‖a‖ ^ 2 * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) * Ce) ^ 2 := by
        have hCe0 : 0 ≤ Ce := (norm_nonneg _).trans hCe
        have hB : 0 ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) * Ce :=
          mul_nonneg (mul_nonneg hM0 (add_nonneg (inv_nonneg.mpr hδp.le)
            (mul_nonneg (by norm_num) (inv_nonneg.mpr (packetScale_pos hc).le)))) hCe0
        have hsq := pow_le_pow_left₀ (norm_nonneg _) hL 2
        nlinarith [hsq, sq_nonneg ‖a‖]

/-- **A2, градиент.** `∫_Ω ∑ᵢ ‖∂ᵢ (chartExt e (packetCut δp c) a)‖² = O(1)`. -/
theorem chartExt_grad_norm_sq_integral_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ c : ℝ, 0 < c → packetScale c < ε₀ / 2 → packetScale c ≤ δp →
      ∫ x in Ω, ∑ i, ‖coordDeriv (chartExt e (packetCut δp c) a) i x‖ ^ 2 ≤ C := by
  obtain ⟨M, hM0, hM⟩ := exists_bound_deriv_packetBump
  have hδpos : 0 < δ := lt_trans hδp hδpδ
  let K : Set X := {y : X | |y 0| ≤ δp ∧ |y 1| ≤ ε₀ / 2 ∧ |y 2| ≤ ε₀ / 2}
  have hK_closed : IsClosed K := by
    have h0 : IsClosed {y : X | |y 0| ≤ δp} :=
      isClosed_le (continuous_coord 0).abs continuous_const
    have h1 : IsClosed {y : X | |y 1| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 1).abs continuous_const
    have h2 : IsClosed {y : X | |y 2| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 2).abs continuous_const
    have hK_eq : K = {y : X | |y 0| ≤ δp} ∩ {y : X | |y 1| ≤ ε₀ / 2} ∩
        {y : X | |y 2| ≤ ε₀ / 2} := by
      ext y; simp [K, and_assoc]
    rw [hK_eq]
    exact (h0.inter h1).inter h2
  have hK_bound : IsCompact K := by
    have hsub : K ⊆ Metric.closedBall (0 : X) (δp + ε₀ / 2 + ε₀ / 2) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := hy
      rw [Metric.mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
        rw [PiLp.norm_eq_of_L2]
        have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
          Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
        calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
              Real.sqrt_le_sqrt hsq
          _ = ∑ i : Fin 3, ‖y i‖ :=
              Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
      rw [Fin.sum_univ_three] at hnorm
      have b0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact h0
      have b1 : ‖y 1‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h1
      have b2 : ‖y 2‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h2
      linarith
    exact (isCompact_closedBall (0 : X) _).of_isClosed_subset hK_closed hsub
  have hK_sub : K ⊆ chartCylinder x₀ e δ ε₀ := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
    refine ⟨lt_of_le_of_lt h0 hδpδ, ?_, ?_⟩
    · rw [he0coord 1, sub_zero]; linarith
    · rw [he0coord 2, sub_zero]; linarith
  have hcyl_open : IsOpen (chartCylinder x₀ e δ ε₀) := isOpen_chartCylinder x₀ e δ ε₀
  have hdet_cont : ContinuousOn (fun y : X => (fderiv ℝ e.symm y).det) (chartCylinder x₀ e δ ε₀) := by
    have hfd := hsymm.continuousOn_fderiv_of_isOpen hcyl_open (by simp)
    exact ContinuousLinearMap.continuous_det.comp_continuousOn hfd
  obtain ⟨Cdet, hCdet⟩ := hK_bound.exists_bound_of_continuousOn (hdet_cont.mono hK_sub)
  have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
  let Cd : ℝ := max Cdet 0
  have hCd0 : 0 ≤ Cd := le_max_right _ _
  have hCd : ∀ y ∈ K, |(fderiv ℝ e.symm y).det| ≤ Cd := by
    intro y hy
    have h := hCdet y hy
    rw [Real.norm_eq_abs] at h
    exact h.trans (le_max_left _ _)
  have hfde_cont : ContinuousOn (fun x => fderiv ℝ e x) e.source :=
    he.continuousOn_fderiv_of_isOpen e.open_source (by simp)
  have hKimgK : e.symm '' K ⊆ e.source := by
    rintro x ⟨y, hy, rfl⟩
    exact e.map_target (htarget (hK_sub hy))
  have hKimgK_compact : IsCompact (e.symm '' K) :=
    hK_bound.image_of_continuousOn (hsymm.continuousOn.mono hK_sub)
  obtain ⟨Ce, hCe⟩ := hKimgK_compact.exists_bound_of_continuousOn (hfde_cont.mono hKimgK)
  let Ce' : ℝ := max Ce 0
  have hCe'0 : 0 ≤ Ce' := le_max_right _ _
  have hCe' : ∀ x ∈ e.symm '' K, ‖fderiv ℝ e x‖ ≤ Ce' := fun x hx =>
    (hCe x hx).trans (le_max_left _ _)
  let D : ℝ := Cd * 8 * δ * (27 * ‖a‖ ^ 2 * (M * Ce') ^ 2)
  refine ⟨D, ?_, ?_⟩
  · have h1 : 0 ≤ Cd * 8 * δ := mul_nonneg (mul_nonneg hCd0 (by norm_num)) hδpos.le
    exact mul_nonneg h1 (by positivity)
  intro c hc hε hεδ
  have hεpos : 0 < packetScale c := packetScale_pos hc
  set ξ : X → ℝ := packetCut δp c with hξdef
  have hξcd : ContDiff ℝ (⊤ : ℕ∞) ξ := packetCut_contDiff δp c
  have hξcs : HasCompactSupport ξ := packetCut_hasCompactSupport δp hδp hc
  have hs_sub : tsupport ξ ⊆ K := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc hy
    exact ⟨h0.le, h1.le.trans hε.le, h2.le.trans hε.le⟩
  have hs_cyl : tsupport ξ ⊆ chartCylinder x₀ e δ ε₀ := fun y hy => hK_sub (hs_sub hy)
  have hsupp : tsupport ξ ⊆ e.target := fun y hy => htarget (hs_cyl hy)
  have hdet_le : ∀ y ∈ tsupport ξ, |(fderiv ℝ e.symm y).det| ≤ Cd := fun y hy => hCd y (hs_sub hy)
  have hs_meas : MeasurableSet (tsupport ξ) := (isClosed_tsupport _).measurableSet
  have hf' : ∀ y ∈ tsupport ξ,
      HasFDerivWithinAt e.symm (fderiv ℝ e.symm y) (tsupport ξ) y := by
    intro y hy
    have hd : DifferentiableAt ℝ e.symm y :=
      (hsymm.contDiffAt (hcyl_open.mem_nhds (hs_cyl hy))).differentiableAt (by simp)
    exact hd.hasFDerivAt.hasFDerivWithinAt
  have hinj : InjOn e.symm (tsupport ξ) := by
    intro y1 hy1 y2 hy2 heq
    have h1 : y1 ∈ e.target := hsupp hy1
    have h2 : y2 ∈ e.target := hsupp hy2
    calc y1 = e (e.symm y1) := (e.right_inv h1).symm
      _ = e (e.symm y2) := by rw [heq]
      _ = y2 := e.right_inv h2
  have hchange := integral_image_eq_integral_abs_det_fderiv_smul (μ := volume)
    (f := e.symm) (f' := fun y => fderiv ℝ e.symm y) (s := tsupport ξ)
    (g := fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) hs_meas hf' hinj
  have hcont : Continuous fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 := by
    have hcd : ContDiff ℝ (⊤ : ℕ∞) (chartExt e ξ a) := chartExt_contDiff e ξ a he hξcd hξcs hsupp
    have hf : Continuous (fun x => fderiv ℝ (chartExt e ξ a) x) := hcd.continuous_fderiv (by simp)
    exact continuous_finsetSum _ fun i _ =>
      (((hf.clm_apply continuous_const).norm).pow 2)
  have hsupport : Function.support (fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2)
      ⊆ tsupport (chartExt e ξ a) := by
    intro x hx
    by_contra hmem
    have hopen : IsOpen (tsupport (chartExt e ξ a))ᶜ := (isClosed_tsupport _).isOpen_compl
    have hev : chartExt e ξ a =ᶠ[𝓝 x] 0 := by
      filter_upwards [hopen.mem_nhds hmem] with u hu
      exact image_eq_zero_of_notMem_tsupport hu
    have hfd0 : fderiv ℝ (chartExt e ξ a) x = 0 := by
      rw [hev.fderiv_eq]
      simp
    apply hx
    simp [coordDeriv, hfd0]
  have hcs : HasCompactSupport fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 :=
    (chartExt_hasCompactSupport e ξ a hξcs hsupp).of_isClosed_subset (isClosed_tsupport _)
      (closure_minimal hsupport (isClosed_tsupport _))
  have hKimg : e.symm '' tsupport ξ ⊆ e.source := by
    rintro x ⟨y, hy, rfl⟩
    exact e.map_target (hsupp hy)
  have hKimg_compact : IsCompact (e.symm '' tsupport ξ) :=
    hξcs.image_of_continuousOn (hsymm.continuousOn.mono hs_cyl)
  let B : ℝ := 3 * ‖a‖ ^ 2 * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) * Ce') ^ 2
  have hB0 : 0 ≤ B := by
    have h1 : 0 ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) * Ce' :=
      mul_nonneg (mul_nonneg hM0 (add_nonneg (inv_nonneg.mpr hδp.le)
        (mul_nonneg (by norm_num) (inv_nonneg.mpr hεpos.le)))) hCe'0
    dsimp [B]
    positivity
  have hg_le : ∀ y ∈ tsupport ξ,
      ∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2 ≤ B := by
    intro y hy
    exact sum_coordDeriv_chartExt_sq_le e δp c hδp hc a M Ce' hM0 hM he
      (e.map_target (hsupp hy)) (hCe' _ ⟨y, hs_sub hy, rfl⟩)
  have hconst_int : IntegrableOn (fun _ : X => Cd * B) (tsupport ξ) volume :=
    integrableOn_const hξcs.isCompact.measure_lt_top.ne
  have hmono : ∫ y in tsupport ξ, |(fderiv ℝ e.symm y).det| •
        (∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2)
      ≤ ∫ y in tsupport ξ, Cd * B := by
    apply setIntegral_mono_of_nonneg
    · intro y hy
      rw [smul_eq_mul]
      exact mul_nonneg (abs_nonneg _) (by positivity)
    · intro y hy
      rw [smul_eq_mul]
      exact mul_le_mul (hdet_le y hy) (hg_le y hy) (by positivity) hCd0
    · exact hconst_int
  have hvol : volume.real (tsupport ξ) ≤ 8 * δ * packetScale c ^ 2 := by
    have hsub : tsupport ξ ⊆ chartCylinder x₀ e δ (packetScale c) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc hy
      exact ⟨lt_of_lt_of_le h0 hδpδ.le, by rw [he0coord 1, sub_zero]; exact h1,
        by rw [he0coord 2, sub_zero]; exact h2⟩
    have hfin : volume (chartCylinder x₀ e δ (packetScale c)) ≠ ⊤ := by
      rw [volume_chartCylinder_zero e δ (packetScale c) hδpos hεpos he0]
      exact ENNReal.ofReal_ne_top
    calc volume.real (tsupport ξ) ≤ volume.real (chartCylinder x₀ e δ (packetScale c)) :=
          measureReal_mono hsub hfin
      _ = 8 * δ * packetScale c ^ 2 :=
          volumeReal_chartCylinder_zero e δ (packetScale c) hδpos hεpos he0
  have hBeps : B * packetScale c ^ 2 ≤ 27 * ‖a‖ ^ 2 * (M * Ce') ^ 2 := by
    have hratio : packetScale c / δp ≤ 1 := by
      rw [div_le_one hδp]; exact hεδ
    have hratio0 : 0 ≤ packetScale c / δp := by positivity
    have hE : (δp⁻¹ + 2 * (packetScale c)⁻¹) ^ 2 * packetScale c ^ 2
        = (packetScale c / δp + 2) ^ 2 := by
      field_simp
    have h9 : (packetScale c / δp + 2) ^ 2 ≤ 9 := by nlinarith
    calc B * packetScale c ^ 2
        = 3 * ‖a‖ ^ 2 * (M * Ce') ^ 2 *
            ((δp⁻¹ + 2 * (packetScale c)⁻¹) ^ 2 * packetScale c ^ 2) := by
          dsimp [B]; ring
      _ = 3 * ‖a‖ ^ 2 * (M * Ce') ^ 2 * (packetScale c / δp + 2) ^ 2 := by rw [hE]
      _ ≤ 3 * ‖a‖ ^ 2 * (M * Ce') ^ 2 * 9 := by
          have h3 : 0 ≤ 3 * ‖a‖ ^ 2 * (M * Ce') ^ 2 := by positivity
          nlinarith [h9, h3]
      _ = 27 * ‖a‖ ^ 2 * (M * Ce') ^ 2 := by ring
  have hsupp_image : Function.support (chartExt e ξ a) ⊆ e.symm '' Function.support ξ := by
    intro x hx
    simp only [Function.mem_support] at hx
    by_cases hs : x ∈ e.source
    · have hene : ξ (e x) ≠ 0 := by
        intro h0
        exact hx (by simp [chartExt, hs, h0])
      exact ⟨e x, by simpa [Function.mem_support] using hene, e.left_inv hs⟩
    · exact absurd hx (by simp [chartExt, hs])
  have hts_image : tsupport (chartExt e ξ a) ⊆ e.symm '' tsupport ξ :=
    closure_minimal (hsupp_image.trans (Set.image_mono (subset_tsupport ξ)))
      hKimg_compact.isClosed
  calc ∫ x in Ω, ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2
      ≤ ∫ x, ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 :=
        setIntegral_le_integral (hcont.integrable_of_hasCompactSupport hcs)
          (ae_of_all _ fun x => by positivity)
    _ = ∫ x in e.symm '' tsupport ξ, ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 :=
        (setIntegral_eq_integral_of_forall_compl_eq_zero (fun x hx => by
          have hx' : x ∉ tsupport (chartExt e ξ a) := fun h => hx (hts_image h)
          have hev : chartExt e ξ a =ᶠ[𝓝 x] 0 := by
            filter_upwards [(isClosed_tsupport _).isOpen_compl.mem_nhds hx'] with u hu
            exact image_eq_zero_of_notMem_tsupport hu
          have hfd0 : fderiv ℝ (chartExt e ξ a) x = 0 := by
            rw [hev.fderiv_eq]
            simp
          simp [coordDeriv, hfd0])).symm
    _ = ∫ y in tsupport ξ, |(fderiv ℝ e.symm y).det| •
          (∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2) := hchange
    _ ≤ ∫ y in tsupport ξ, Cd * B := hmono
    _ = Cd * B * volume.real (tsupport ξ) := by
        rw [setIntegral_const, smul_eq_mul]; ring
    _ ≤ Cd * B * (8 * δ * packetScale c ^ 2) :=
        mul_le_mul_of_nonneg_left hvol (mul_nonneg hCd0 hB0)
    _ = Cd * 8 * δ * (B * packetScale c ^ 2) := by ring
    _ ≤ Cd * 8 * δ * (27 * ‖a‖ ^ 2 * (M * Ce') ^ 2) :=
        mul_le_mul_of_nonneg_left hBeps (by positivity)
    _ = D := rfl

/-- **A2, `gradNormSq`.** `gradNormSq Ω (u_c c) = O(1)`. -/
theorem packet_gradNormSq_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), packetScale c < ε₀ / 2 → packetScale c ≤ δp →
      ∀ (hsupp : tsupport (packetCut δp c) ⊆ e.target),
      gradNormSq Ω (u_c Ω hΩ e δp a he hδp hc hsupp) ≤ C := by
  obtain ⟨C, hC, hbound⟩ :=
    chartExt_grad_norm_sq_integral_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm htarget a
  refine ⟨C, hC, ?_⟩
  intro c hc hε hεδ hsupp
  rw [gradNormSq]
  have hae : ∀ i : Fin 3,
      (fun x => (u_c Ω hΩ e δp a he hδp hc hsupp).val.2 i x)
        =ᵐ[volume.restrict Ω] coordDeriv (chartExt e (packetCut δp c) a) i := by
    intro i
    exact MemLp.coeFn_toLp (coordDeriv_chartExt_memLp Ω hΩ e (packetCut δp c) a he
      (packetCut_contDiff δp c) (packetCut_hasCompactSupport δp hδp hc) hsupp i)
  calc ∫ x, ∑ i, ∑ k, ((u_c Ω hΩ e δp a he hδp hc hsupp).val.2 i x) k
          * ((u_c Ω hΩ e δp a he hδp hc hsupp).val.2 i x) k ∂(volume.restrict Ω)
      = ∫ x, ∑ i, ‖coordDeriv (chartExt e (packetCut δp c) a) i x‖ ^ 2
          ∂(volume.restrict Ω) := by
        apply integral_congr_ae
        filter_upwards [ae_all_iff.mpr hae] with x hx
        apply Finset.sum_congr rfl
        intro i _
        rw [hx i, EuclideanSpace.norm_sq_eq]
        apply Finset.sum_congr rfl
        intro k _
        rw [Real.norm_eq_abs, sq_abs, pow_two]
    _ = ∫ x in Ω, ∑ i, ‖coordDeriv (chartExt e (packetCut δp c) a) i x‖ ^ 2 := rfl
    _ ≤ C := hbound c hc hε hεδ

/-- **A2, покоординатная градиентная норма.** Каждая координатная производная
пакета отдельно даёт `∫_Ω ‖∂ᵢ u_c‖² = O(1)`: сумма неотрицательных слагаемых
не превосходит `gradNormSq Ω (u_c c)`. -/
theorem packet_coordDeriv_integral_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target) (a : V) (i : Fin 3) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), packetScale c < ε₀ / 2 → packetScale c ≤ δp →
      ∀ (hsupp : tsupport (packetCut δp c) ⊆ e.target),
      ∫ x in Ω, ‖(u_c Ω hΩ e δp a he hδp hc hsupp).val.2 i x‖ ^ 2 ≤ C := by
  obtain ⟨C, hC, hbound⟩ :=
    packet_gradNormSq_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm htarget a
  refine ⟨C, hC, ?_⟩
  intro c hc hε hεδ hsupp
  set w : H1 Ω := u_c Ω hΩ e δp a he hδp hc hsupp with hw
  have hint_i : Integrable (fun x => ∑ k, (w.val.2 i x) k * (w.val.2 i x) k)
      (volume.restrict Ω) :=
    integrable_finsetSum Finset.univ fun k _ =>
      (memLp_component Ω w i k).integrable_mul (memLp_component Ω w i k)
  have hint_all : Integrable (fun x => ∑ i, ∑ k, (w.val.2 i x) k * (w.val.2 i x) k)
      (volume.restrict Ω) := integrable_grad_sq Ω w
  have hpt : ((fun x => ∑ k, (w.val.2 i x) k * (w.val.2 i x) k) : X → ℝ)
      ≤ fun x => ∑ i, ∑ k, (w.val.2 i x) k * (w.val.2 i x) k := by
    intro x
    exact Finset.single_le_sum
      (f := fun i => ∑ k, (w.val.2 i x) k * (w.val.2 i x) k)
      (fun j _ => Finset.sum_nonneg fun k _ => mul_self_nonneg _) (Finset.mem_univ i)
  calc ∫ x in Ω, ‖w.val.2 i x‖ ^ 2
      = ∫ x, ∑ k, (w.val.2 i x) k * (w.val.2 i x) k ∂(volume.restrict Ω) := by
        apply integral_congr_ae
        filter_upwards with x
        rw [EuclideanSpace.norm_sq_eq]
        apply Finset.sum_congr rfl
        intro k _
        rw [Real.norm_eq_abs, sq_abs, pow_two]
    _ ≤ ∫ x, ∑ i, ∑ k, (w.val.2 i x) k * (w.val.2 i x) k ∂(volume.restrict Ω) :=
        integral_mono hint_i hint_all hpt
    _ = gradNormSq Ω w := rfl
    _ ≤ C := hbound c hc hε hεδ hsupp

/-! ## 6. Весовой момент градиента и оценка разности энергий (шаг A3)

Для `u, φ : H1 Ω` и допустимых `K, G` с общей липшицевой постоянной `L` на
`closure Ω` разность энергий с замороженными коэффициентами оценивается через
весовой момент `∫_Ω ‖x − x₀‖² |∇u|²`:

`|energy Ω K G u φ − energy Ω (const (K x₀)) (const (G x₀)) u φ| ≤ 21 L √(∫_Ω ‖x − x₀‖² |∇u|²) √(gradNormSq Ω φ)`.

Весовой момент пакета — входная гипотеза `hM` этой оценки. Для пакета со
сжатым нормальным окном (`packetScale c ≤ δp ≤ 2 * packetScale c`) он доказан
в `packet_weighted_grad_le`, и `packet_energy_diff_le` даёт A3 с константой
`C c^{-1/2}`. При фиксированном нормальном окне скорость `c^{-1/2}` так не
получается: касательная производная срезки имеет массу `O(1)`, а вес
нормальной координаты на носителе есть `O(1)`; нужен экспоненциальный
множитель `exp(−c y₀)` (см. раздел 7). -/

/-- Квадрат градиента в точке: `|∇u x|² = ∑ᵢ∑ₖ (∂ᵢuₖ)²`. -/
def gradSqAt {Ω : Set X} (u : H1 Ω) (x : X) : ℝ :=
  ∑ i, ∑ k, (u.val.2 i x) k * (u.val.2 i x) k

/-- Весовой момент градиента: `∫_Ω ‖x − x₀‖² |∇u|²`. -/
def gradWeightSq (Ω : Set X) (x₀ : X) (u : H1 Ω) : ℝ :=
  ∫ x in Ω, ‖x - x₀‖ ^ 2 * gradSqAt u x

lemma gradSqAt_nonneg {Ω : Set X} (u : H1 Ω) (x : X) : 0 ≤ gradSqAt u x :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- `‖z‖² = ∑ₖ zₖ²` для `z : V`. -/
lemma norm_sq_eq_sum_mul (z : V) : ‖z‖ ^ 2 = ∑ k, z k * z k := by
  rw [EuclideanSpace.norm_sq_eq]
  apply Finset.sum_congr rfl
  intro k _
  rw [Real.norm_eq_abs, sq_abs, pow_two]

/-- Покоординатный квадрат не превосходит квадрат нормы. -/
lemma coord_sq_le_norm_sq (z : V) (k : Fin 3) : (z k) ^ 2 ≤ ‖z‖ ^ 2 := by
  rw [norm_sq_eq_sum_mul]
  simpa only [pow_two] using
    (Finset.single_le_sum (f := fun j => z j * z j) (fun j _ => mul_self_nonneg _)
      (Finset.mem_univ k))

/-- `(∂ᵢuₖ)² ≤ |∇u|²` покоординатно. -/
lemma coord_sq_le_gradSqAt {Ω : Set X} (u : H1 Ω) (i k : Fin 3) (x : X) :
    ((u.val.2 i x) k) ^ 2 ≤ gradSqAt u x := by
  refine (coord_sq_le_norm_sq (u.val.2 i x) k).trans ?_
  rw [norm_sq_eq_sum_mul]
  exact Finset.single_le_sum
    (f := fun i => ∑ k, (u.val.2 i x) k * (u.val.2 i x) k)
    (fun j _ => Finset.sum_nonneg fun k _ => mul_self_nonneg _) (Finset.mem_univ i)

/-- `(div u x)² ≤ 3 |∇u x|²`. -/
lemma div_sq_le_three_gradSqAt (Ω : Set X) (u : H1 Ω) (x : X) :
    div Ω u x ^ 2 ≤ 3 * gradSqAt u x := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
    (fun _ => (1 : ℝ)) (fun i => (u.val.2 i x) i)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul] at hcs
  have hle : ∑ i, ((u.val.2 i x) i) ^ 2 ≤ gradSqAt u x := by
    calc ∑ i, ((u.val.2 i x) i) ^ 2 ≤ ∑ i, ‖u.val.2 i x‖ ^ 2 :=
          Finset.sum_le_sum fun i _ => coord_sq_le_norm_sq (u.val.2 i x) i
      _ = gradSqAt u x := by
          apply Finset.sum_congr rfl
          intro i _
          exact norm_sq_eq_sum_mul (u.val.2 i x)
  have hdiv : div Ω u x = ∑ i, (u.val.2 i x) i := rfl
  rw [hdiv]
  calc (∑ i, (u.val.2 i x) i) ^ 2 ≤ 3 * ∑ i, ((u.val.2 i x) i) ^ 2 := by
        simpa using hcs
    _ ≤ 3 * gradSqAt u x := by linarith [hle]

/-- Сумма норм координатных производных: `(∑ᵢ‖∂ᵢu‖)² ≤ 3 |∇u|²`. -/
lemma sum_norm_sq_le_three_gradSqAt {Ω : Set X} (u : H1 Ω) (x : X) :
    (∑ i, ‖u.val.2 i x‖) ^ 2 ≤ 3 * gradSqAt u x := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3))
    (fun _ => (1 : ℝ)) (fun i => ‖u.val.2 i x‖)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul] at hcs
  have h2 : gradSqAt u x = ∑ i, ‖u.val.2 i x‖ ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    exact (norm_sq_eq_sum_mul (u.val.2 i x)).symm
  rw [h2]
  simpa using hcs

/-- Обратное направление: `|∇u|² ≤ (∑ᵢ‖∂ᵢu‖)²`. -/
lemma gradSqAt_le_sum_norm_sq {Ω : Set X} (u : H1 Ω) (x : X) :
    gradSqAt u x ≤ (∑ i, ‖u.val.2 i x‖) ^ 2 := by
  have h : ∑ i, ‖u.val.2 i x‖ ^ 2 ≤ (∑ i, ‖u.val.2 i x‖) ^ 2 :=
    Finset.sum_sq_le_sq_sum_of_nonneg fun i _ => norm_nonneg _
  have h2 : gradSqAt u x = ∑ i, ‖u.val.2 i x‖ ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    exact (norm_sq_eq_sum_mul (u.val.2 i x)).symm
  rw [h2]
  exact h

/-- Перекрёстный член деформаций: `|∑ᵢⱼ εᵢⱼ(u) εᵢⱼ(φ)| ≤ |∇u| |∇φ|`. -/
lemma strain_sum_mul_le_sqrt (Ω : Set X) (u φ : H1 Ω) (x : X) :
    |∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j|
      ≤ Real.sqrt (gradSqAt u x) * Real.sqrt (gradSqAt φ x) := by
  set S : ℝ := ∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j with hS
  have hflatS : ∑ p : Fin 3 × Fin 3, strain Ω u x p.1 p.2 * strain Ω φ x p.1 p.2
      = ∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j := by
    rw [← Finset.sum_product']
    simp
  have hflatU : ∑ p : Fin 3 × Fin 3, strain Ω u x p.1 p.2 ^ 2
      = ∑ i, ∑ j, strain Ω u x i j ^ 2 := by
    rw [← Finset.sum_product']
    simp
  have hflatV : ∑ p : Fin 3 × Fin 3, strain Ω φ x p.1 p.2 ^ 2
      = ∑ i, ∑ j, strain Ω φ x i j ^ 2 := by
    rw [← Finset.sum_product']
    simp
  have hsq : S ^ 2 ≤ (∑ i, ∑ j, strain Ω u x i j ^ 2) * (∑ i, ∑ j, strain Ω φ x i j ^ 2) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 3 × Fin 3))
      (fun p => strain Ω u x p.1 p.2) (fun p => strain Ω φ x p.1 p.2)
    rw [hflatS, hflatU, hflatV] at h
    rwa [← hS] at h
  have hU : ∑ i, ∑ j, strain Ω u x i j ^ 2 ≤ gradSqAt u x := by
    have h := strain_sq_sum_le_grad_sq_sum (fun i j => (u.val.2 j x) i)
    have hsum : ∑ i, ∑ j, strain Ω u x i j ^ 2
        = ∑ i, ∑ j, (((fun i j => (u.val.2 j x) i) i j
            + (fun i j => (u.val.2 j x) i) j i) / 2) ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [strain]
    have h2 : ∑ i, ∑ j, ((fun i j => (u.val.2 j x) i) i j) ^ 2 = gradSqAt u x := by
      simp only [gradSqAt, pow_two]
      rw [Finset.sum_comm]
    calc ∑ i, ∑ j, strain Ω u x i j ^ 2
        = ∑ i, ∑ j, (((fun i j => (u.val.2 j x) i) i j
            + (fun i j => (u.val.2 j x) i) j i) / 2) ^ 2 := hsum
      _ ≤ ∑ i, ∑ j, ((fun i j => (u.val.2 j x) i) i j) ^ 2 := h
      _ = gradSqAt u x := h2
  have hV : ∑ i, ∑ j, strain Ω φ x i j ^ 2 ≤ gradSqAt φ x := by
    have h := strain_sq_sum_le_grad_sq_sum (fun i j => (φ.val.2 j x) i)
    have hsum : ∑ i, ∑ j, strain Ω φ x i j ^ 2
        = ∑ i, ∑ j, (((fun i j => (φ.val.2 j x) i) i j
            + (fun i j => (φ.val.2 j x) i) j i) / 2) ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [strain]
    have h2 : ∑ i, ∑ j, ((fun i j => (φ.val.2 j x) i) i j) ^ 2 = gradSqAt φ x := by
      simp only [gradSqAt, pow_two]
      rw [Finset.sum_comm]
    calc ∑ i, ∑ j, strain Ω φ x i j ^ 2
        = ∑ i, ∑ j, (((fun i j => (φ.val.2 j x) i) i j
            + (fun i j => (φ.val.2 j x) i) j i) / 2) ^ 2 := hsum
      _ ≤ ∑ i, ∑ j, ((fun i j => (φ.val.2 j x) i) i j) ^ 2 := h
      _ = gradSqAt φ x := h2
  have hU0 : 0 ≤ ∑ i, ∑ j, strain Ω u x i j ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hV0 : 0 ≤ ∑ i, ∑ j, strain Ω φ x i j ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  calc |S| = Real.sqrt (S ^ 2) := (Real.sqrt_sq_eq_abs S).symm
    _ ≤ Real.sqrt ((∑ i, ∑ j, strain Ω u x i j ^ 2)
          * (∑ i, ∑ j, strain Ω φ x i j ^ 2)) := Real.sqrt_le_sqrt hsq
    _ = Real.sqrt (∑ i, ∑ j, strain Ω u x i j ^ 2)
          * Real.sqrt (∑ i, ∑ j, strain Ω φ x i j ^ 2) := Real.sqrt_mul hU0 _
    _ ≤ Real.sqrt (gradSqAt u x) * Real.sqrt (gradSqAt φ x) :=
        mul_le_mul (Real.sqrt_le_sqrt hU) (Real.sqrt_le_sqrt hV)
          (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)

/-- Поточечная оценка разности плотностей энергии с замороженными
коэффициентами через весовой множитель `‖x − x₀‖` и суммы норм градиентов. -/
lemma abs_energyIntegrand_sub_const_le (Ω : Set X) (K G : X → ℝ) {x₀ x : X}
    (hx : x ∈ closure Ω) (hx₀ : x₀ ∈ closure Ω) (L : NNReal)
    (hLK : LipschitzOnWith L K (closure Ω)) (hLG : LipschitzOnWith L G (closure Ω))
    (u φ : H1 Ω) :
    |energyIntegrand Ω K G u φ x -
        energyIntegrand Ω (fun _ => K x₀) (fun _ => G x₀) u φ x|
      ≤ 7 * (L : ℝ) * ‖x - x₀‖ * (∑ i, ‖u.val.2 i x‖) * (∑ i, ‖φ.val.2 i x‖) := by
  have hK : |K x - K x₀| ≤ (L : ℝ) * ‖x - x₀‖ := by
    have h := hLK.dist_le_mul x hx x₀ hx₀
    rwa [Real.dist_eq, dist_eq_norm] at h
  have hG : |G x - G x₀| ≤ (L : ℝ) * ‖x - x₀‖ := by
    have h := hLG.dist_le_mul x hx x₀ hx₀
    rwa [Real.dist_eq, dist_eq_norm] at h
  have hL0 : 0 ≤ (L : ℝ) := L.coe_nonneg
  have hρ : 0 ≤ ‖x - x₀‖ := norm_nonneg _
  set Fu : ℝ := ∑ i, ‖u.val.2 i x‖ with hFu
  set Fφ : ℝ := ∑ i, ‖φ.val.2 i x‖ with hFφ
  have hFu0 : 0 ≤ Fu := Finset.sum_nonneg fun _ _ => norm_nonneg _
  have hFφ0 : 0 ≤ Fφ := Finset.sum_nonneg fun _ _ => norm_nonneg _
  have hgu : Real.sqrt (gradSqAt u x) ≤ Fu := by
    rw [hFu]
    calc Real.sqrt (gradSqAt u x) ≤ Real.sqrt ((∑ i, ‖u.val.2 i x‖) ^ 2) :=
          Real.sqrt_le_sqrt (gradSqAt_le_sum_norm_sq u x)
      _ = ∑ i, ‖u.val.2 i x‖ := Real.sqrt_sq hFu0
  have hgφ : Real.sqrt (gradSqAt φ x) ≤ Fφ := by
    rw [hFφ]
    calc Real.sqrt (gradSqAt φ x) ≤ Real.sqrt ((∑ i, ‖φ.val.2 i x‖) ^ 2) :=
          Real.sqrt_le_sqrt (gradSqAt_le_sum_norm_sq φ x)
      _ = ∑ i, ‖φ.val.2 i x‖ := Real.sqrt_sq hFφ0
  have hdivu : |div Ω u x| ≤ Real.sqrt 3 * Fu := by
    rw [← Real.sqrt_sq_eq_abs]
    have h := Real.sqrt_le_sqrt (div_sq_le_three_gradSqAt Ω u x)
    rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3)] at h
    refine h.trans ?_
    exact mul_le_mul_of_nonneg_left hgu (Real.sqrt_nonneg 3)
  have hdivφ : |div Ω φ x| ≤ Real.sqrt 3 * Fφ := by
    rw [← Real.sqrt_sq_eq_abs]
    have h := Real.sqrt_le_sqrt (div_sq_le_three_gradSqAt Ω φ x)
    rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3)] at h
    refine h.trans ?_
    exact mul_le_mul_of_nonneg_left hgφ (Real.sqrt_nonneg 3)
  have hS : |∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j| ≤ Fu * Fφ := by
    refine (strain_sum_mul_le_sqrt Ω u φ x).trans ?_
    exact mul_le_mul hgu hgφ (Real.sqrt_nonneg _) hFu0
  have hdiff : energyIntegrand Ω K G u φ x -
        energyIntegrand Ω (fun _ => K x₀) (fun _ => G x₀) u φ x
      = ((K x - K x₀) - 2 * (G x - G x₀) / 3) * (div Ω u x * div Ω φ x)
        + 2 * (G x - G x₀) * (∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j) := by
    simp only [energyIntegrand]
    ring
  have hcoef : |((K x - K x₀) - 2 * (G x - G x₀) / 3)|
      ≤ (5 / 3) * ((L : ℝ) * ‖x - x₀‖) := by
    have h3 : |2 * (G x - G x₀) / 3| = 2 / 3 * |G x - G x₀| := by
      rw [abs_div, abs_mul]
      norm_num
      ring
    calc |((K x - K x₀) - 2 * (G x - G x₀) / 3)|
        ≤ |K x - K x₀| + |2 * (G x - G x₀) / 3| := abs_sub _ _
      _ = |K x - K x₀| + 2 / 3 * |G x - G x₀| := by rw [h3]
      _ ≤ (L : ℝ) * ‖x - x₀‖ + 2 / 3 * ((L : ℝ) * ‖x - x₀‖) := by linarith [hK, hG]
      _ = (5 / 3) * ((L : ℝ) * ‖x - x₀‖) := by ring
  have h1 : |((K x - K x₀) - 2 * (G x - G x₀) / 3) * (div Ω u x * div Ω φ x)|
      ≤ 5 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ) := by
    rw [abs_mul]
    have hdiv : |div Ω u x * div Ω φ x| ≤ 3 * (Fu * Fφ) := by
      rw [abs_mul]
      calc |div Ω u x| * |div Ω φ x| ≤ (Real.sqrt 3 * Fu) * (Real.sqrt 3 * Fφ) :=
            mul_le_mul hdivu hdivφ (abs_nonneg _) (by positivity)
        _ = 3 * (Fu * Fφ) := by
            have h3 : Real.sqrt 3 * Real.sqrt 3 = 3 := by
              rw [← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3)]
              norm_num
            calc Real.sqrt 3 * Fu * (Real.sqrt 3 * Fφ)
                = (Real.sqrt 3 * Real.sqrt 3) * (Fu * Fφ) := by ring
              _ = 3 * (Fu * Fφ) := by rw [h3]
    have hcoef0 : 0 ≤ (5 / 3) * ((L : ℝ) * ‖x - x₀‖) := by positivity
    calc |((K x - K x₀) - 2 * (G x - G x₀) / 3)| * |div Ω u x * div Ω φ x|
        ≤ ((5 / 3) * ((L : ℝ) * ‖x - x₀‖)) * (3 * (Fu * Fφ)) :=
          mul_le_mul hcoef hdiv (abs_nonneg _) hcoef0
      _ = 5 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ) := by ring
  have h2 : |2 * (G x - G x₀) * (∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j)|
      ≤ 2 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ) := by
    rw [abs_mul, abs_mul]
    have h2g : |(2 : ℝ)| = 2 := by norm_num
    rw [h2g]
    have hLρ : 0 ≤ (L : ℝ) * ‖x - x₀‖ := mul_nonneg hL0 hρ
    have hS0 : 0 ≤ |∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j| := abs_nonneg _
    have hFF0 : 0 ≤ Fu * Fφ := mul_nonneg hFu0 hFφ0
    nlinarith [hG, hS, hLρ, hS0, hFF0]
  have step1 : |energyIntegrand Ω K G u φ x -
        energyIntegrand Ω (fun _ => K x₀) (fun _ => G x₀) u φ x|
      ≤ |((K x - K x₀) - 2 * (G x - G x₀) / 3) * (div Ω u x * div Ω φ x)|
        + |2 * (G x - G x₀) * (∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j)| := by
    rw [hdiff]
    exact abs_add_le _ _
  have step2 : |((K x - K x₀) - 2 * (G x - G x₀) / 3) * (div Ω u x * div Ω φ x)|
        + |2 * (G x - G x₀) * (∑ i, ∑ j, strain Ω u x i j * strain Ω φ x i j)|
      ≤ 5 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ)
        + 2 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ) := add_le_add h1 h2
  have step3 : 5 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ)
        + 2 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ)
      ≤ 7 * (L : ℝ) * ‖x - x₀‖ * Fu * Fφ := by
    have hEq : 5 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ)
        + 2 * ((L : ℝ) * ‖x - x₀‖) * (Fu * Fφ)
        = 7 * (L : ℝ) * ‖x - x₀‖ * Fu * Fφ := by ring
    exact le_of_eq hEq
  exact step1.trans (step2.trans step3)

/-- **A3, сведение.** Оценка разности энергий с замороженными коэффициентами
через весовой момент градиента. Гипотеза `hM` (интегрируемость
`‖x − x₀‖² |∇u|²`) — ровно тот вход, который для пакета даёт раздел 7. -/
theorem abs_energy_sub_const_le (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hKG : Admissible Ω K G) {x₀ : X} (hx₀ : x₀ ∈ closure Ω)
    (L : NNReal) (hLK : LipschitzOnWith L K (closure Ω))
    (hLG : LipschitzOnWith L G (closure Ω)) (u φ : H1 Ω)
    (hM : Integrable (fun x => ‖x - x₀‖ ^ 2 * gradSqAt u x) (volume.restrict Ω)) :
    |energy Ω K G u φ - energy Ω (fun _ => K x₀) (fun _ => G x₀) u φ|
      ≤ 21 * (L : ℝ) * Real.sqrt (gradWeightSq Ω x₀ u) * Real.sqrt (gradNormSq Ω φ) := by
  have hKc : ContinuousOn K (closure Ω) := (continuousOn_of_admissible Ω hKG).1
  have hGc : ContinuousOn G (closure Ω) := (continuousOn_of_admissible Ω hKG).2
  have hA : Integrable (energyIntegrand Ω K G u φ) (volume.restrict Ω) :=
    integrable_energyIntegrand Ω hΩ K G hKc hGc u φ
  have hB : Integrable (energyIntegrand Ω (fun _ => K x₀) (fun _ => G x₀) u φ)
      (volume.restrict Ω) :=
    integrable_energyIntegrand Ω hΩ _ _ continuous_const.continuousOn
      continuous_const.continuousOn u φ
  rw [energy_eq_integral, energy_eq_integral, ← integral_sub hA hB]
  refine (abs_integral_le_integral_abs).trans ?_
  set Fu : X → ℝ := fun x => ∑ i, ‖u.val.2 i x‖ with hFu
  set Fφ : X → ℝ := fun x => ∑ i, ‖φ.val.2 i x‖ with hFφ
  have hFu_meas : AEMeasurable Fu (volume.restrict Ω) := by
    rw [hFu]
    exact Finset.aemeasurable_fun_sum Finset.univ fun i _ =>
      (Lp.memLp (u.val.2 i)).norm.aestronglyMeasurable.aemeasurable
  have hFφ_meas : AEMeasurable Fφ (volume.restrict Ω) := by
    rw [hFφ]
    exact Finset.aemeasurable_fun_sum Finset.univ fun i _ =>
      (Lp.memLp (φ.val.2 i)).norm.aestronglyMeasurable.aemeasurable
  have hpt : ∀ᵐ x ∂(volume.restrict Ω),
      |energyIntegrand Ω K G u φ x -
        energyIntegrand Ω (fun _ => K x₀) (fun _ => G x₀) u φ x|
        ≤ 7 * (L : ℝ) * ‖x - x₀‖ * Fu x * Fφ x := by
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
    have h := abs_energyIntegrand_sub_const_le Ω K G (subset_closure hx) hx₀ L hLK hLG u φ
    simpa only [hFu, hFφ] using h
  have hf_mem : MemLp (fun x => ‖x - x₀‖ * Fu x) 2 (volume.restrict Ω) := by
    refine (memLp_two_iff_integrable_sq ?_).mpr ?_
    · exact ((continuous_id.sub continuous_const).norm.aestronglyMeasurable.mul
        hFu_meas.aestronglyMeasurable)
    · refine (hM.const_mul 3).mono ?_ ?_
      · exact ((continuous_id.sub continuous_const).norm.aestronglyMeasurable.mul
          hFu_meas.aestronglyMeasurable).pow 2
      · filter_upwards with x
        have h : Fu x ^ 2 ≤ 3 * gradSqAt u x := by
          rw [hFu]
          exact sum_norm_sq_le_three_gradSqAt u x
        have h3 : (0:ℝ) ≤ 3 * (‖x - x₀‖ ^ 2 * gradSqAt u x) :=
          mul_nonneg (by norm_num) (mul_nonneg (sq_nonneg _) (gradSqAt_nonneg _ _))
        calc ‖(‖x - x₀‖ * Fu x) ^ 2‖ = ‖x - x₀‖ ^ 2 * Fu x ^ 2 := by
              rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
              ring
          _ ≤ ‖x - x₀‖ ^ 2 * (3 * gradSqAt u x) := by
              apply mul_le_mul_of_nonneg_left h (sq_nonneg _)
          _ = 3 * (‖x - x₀‖ ^ 2 * gradSqAt u x) := by ring
          _ = ‖3 * (‖x - x₀‖ ^ 2 * gradSqAt u x)‖ := by
              rw [Real.norm_eq_abs, abs_of_nonneg h3]
  have hg_mem : MemLp Fφ 2 (volume.restrict Ω) := by
    refine (memLp_two_iff_integrable_sq ?_).mpr ?_
    · exact hFφ_meas.aestronglyMeasurable
    · refine ((integrable_grad_sq Ω φ).const_mul 3).mono ?_ ?_
      · exact hFφ_meas.aestronglyMeasurable.pow 2
      · filter_upwards with x
        have h : Fφ x ^ 2 ≤ 3 * gradSqAt φ x := by
          rw [hFφ]
          exact sum_norm_sq_le_three_gradSqAt φ x
        have h0 : 0 ≤ Fφ x := by
          rw [hFφ]
          exact Finset.sum_nonneg fun _ _ => norm_nonneg _
        have h3 : (0:ℝ) ≤ 3 * gradSqAt φ x :=
          mul_nonneg (by norm_num) (gradSqAt_nonneg _ _)
        calc ‖Fφ x ^ 2‖ = Fφ x ^ 2 := by
              rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
          _ ≤ 3 * gradSqAt φ x := h
          _ = ‖3 * gradSqAt φ x‖ := by rw [Real.norm_eq_abs, abs_of_nonneg h3]
  have hInt : Integrable (fun x => ‖x - x₀‖ * Fu x * Fφ x) (volume.restrict Ω) :=
    hf_mem.integrable_mul hg_mem
  have hInt' : Integrable (fun x => 7 * (L : ℝ) * ‖x - x₀‖ * Fu x * Fφ x)
      (volume.restrict Ω) := by
    have h := hInt.const_mul (7 * (L : ℝ))
    refine h.congr ?_
    filter_upwards with x
    ring
  have hHoelder := integral_mul_le_Lp_mul_Lq_of_nonneg
    (p := 2) (q := 2) (by rw [Real.holderConjugate_iff]; norm_num)
    (ae_of_all _ fun x => mul_nonneg (norm_nonneg _) (by
      rw [hFu]; exact Finset.sum_nonneg fun _ _ => norm_nonneg _))
    (ae_of_all _ fun x => by
      rw [hFφ]; exact Finset.sum_nonneg fun _ _ => norm_nonneg _)
    hf_mem hg_mem
  have hW : ∫ x, (‖x - x₀‖ * Fu x) ^ 2 ∂(volume.restrict Ω) ≤ 3 * gradWeightSq Ω x₀ u := by
    have hmono : ∫ x, (‖x - x₀‖ * Fu x) ^ 2 ∂(volume.restrict Ω)
        ≤ ∫ x, 3 * (‖x - x₀‖ ^ 2 * gradSqAt u x) ∂(volume.restrict Ω) := by
      apply integral_mono_ae
      · exact hf_mem.integrable_sq
      · exact hM.const_mul 3
      · filter_upwards with x
        rw [mul_pow]
        have h : Fu x ^ 2 ≤ 3 * gradSqAt u x := by
          rw [hFu]
          exact sum_norm_sq_le_three_gradSqAt u x
        calc (‖x - x₀‖) ^ 2 * Fu x ^ 2 ≤ ‖x - x₀‖ ^ 2 * (3 * gradSqAt u x) := by
              apply mul_le_mul_of_nonneg_left h (sq_nonneg _)
          _ = 3 * (‖x - x₀‖ ^ 2 * gradSqAt u x) := by ring
    calc ∫ x, (‖x - x₀‖ * Fu x) ^ 2 ∂(volume.restrict Ω)
        ≤ ∫ x, 3 * (‖x - x₀‖ ^ 2 * gradSqAt u x) ∂(volume.restrict Ω) := hmono
      _ = 3 * gradWeightSq Ω x₀ u := by rw [integral_const_mul, gradWeightSq]
  have hG : ∫ x, Fφ x ^ 2 ∂(volume.restrict Ω) ≤ 3 * gradNormSq Ω φ := by
    have hmono : ∫ x, Fφ x ^ 2 ∂(volume.restrict Ω)
        ≤ ∫ x, 3 * (∑ i, ∑ k, (φ.val.2 i x) k * (φ.val.2 i x) k)
            ∂(volume.restrict Ω) := by
      apply integral_mono_ae
      · exact hg_mem.integrable_sq
      · exact (integrable_grad_sq Ω φ).const_mul 3
      · filter_upwards with x
        have h : Fφ x ^ 2 ≤ 3 * gradSqAt φ x := by
          rw [hFφ]
          exact sum_norm_sq_le_three_gradSqAt φ x
        exact h
    calc ∫ x, Fφ x ^ 2 ∂(volume.restrict Ω)
        ≤ ∫ x, 3 * (∑ i, ∑ k, (φ.val.2 i x) k * (φ.val.2 i x) k)
            ∂(volume.restrict Ω) := hmono
      _ = 3 * gradNormSq Ω φ := by rw [integral_const_mul, gradNormSq]
  have hW0 : 0 ≤ gradWeightSq Ω x₀ u := by
    rw [gradWeightSq]
    exact integral_nonneg fun x => mul_nonneg (sq_nonneg _) (gradSqAt_nonneg _ _)
  have hG0 : 0 ≤ gradNormSq Ω φ := by
    rw [gradNormSq]
    exact integral_nonneg fun x =>
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  calc ∫ x, |energyIntegrand Ω K G u φ x -
        energyIntegrand Ω (fun _ => K x₀) (fun _ => G x₀) u φ x| ∂(volume.restrict Ω)
      ≤ ∫ x, 7 * (L : ℝ) * ‖x - x₀‖ * Fu x * Fφ x ∂(volume.restrict Ω) :=
        integral_mono_ae (hA.sub hB).abs hInt' hpt
    _ = 7 * (L : ℝ) * ∫ x, (‖x - x₀‖ * Fu x) * Fφ x ∂(volume.restrict Ω) := by
        rw [← integral_const_mul]
        congr 1
        funext x
        ring
    _ ≤ 7 * (L : ℝ) * (Real.sqrt (∫ x, (‖x - x₀‖ * Fu x) ^ 2 ∂(volume.restrict Ω))
          * Real.sqrt (∫ x, Fφ x ^ 2 ∂(volume.restrict Ω))) := by
        gcongr
        have h := hHoelder
        rw [← Real.sqrt_eq_rpow, ← Real.sqrt_eq_rpow] at h
        simpa only [Real.rpow_ofNat] using h
    _ ≤ 7 * (L : ℝ) * (Real.sqrt (3 * gradWeightSq Ω x₀ u)
          * Real.sqrt (3 * gradNormSq Ω φ)) := by
        gcongr
    _ = 21 * (L : ℝ) * Real.sqrt (gradWeightSq Ω x₀ u) * Real.sqrt (gradNormSq Ω φ) := by
        rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3),
          Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3)]
        have h3 : Real.sqrt 3 * Real.sqrt 3 = 3 := by
          rw [← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3)]
          norm_num
        calc 7 * (L : ℝ) * (Real.sqrt 3 * Real.sqrt (gradWeightSq Ω x₀ u)
              * (Real.sqrt 3 * Real.sqrt (gradNormSq Ω φ)))
            = 7 * (L : ℝ) * (Real.sqrt 3 * Real.sqrt 3)
              * (Real.sqrt (gradWeightSq Ω x₀ u) * Real.sqrt (gradNormSq Ω φ)) := by ring
          _ = 21 * (L : ℝ) * Real.sqrt (gradWeightSq Ω x₀ u)
              * Real.sqrt (gradNormSq Ω φ) := by rw [h3]; ring

set_option maxHeartbeats 800000 in
-- бюджета по умолчанию не хватает на раскрытие определений в этом доказательстве
/-- **A3, весовой момент пакета.** Если нормальное окно срезки сравнимо с
касательным (`packetScale c ≤ δp ≤ 2 * packetScale c`), то на носителе пакета
`‖x − x₀‖ = O(c^{-1/2})`, и весовой момент градиента есть `O(c^{-1})`
(липшицевость обратной карты на компактном прямоугольнике `K`). -/
theorem packet_weighted_grad_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hx₀src : x₀ ∈ e.source) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), packetScale c < ε₀ / 2 →
      packetScale c ≤ δp → δp ≤ 2 * packetScale c →
      ∀ (hsupp : tsupport (packetCut δp c) ⊆ e.target),
      Integrable (fun x => ‖x - x₀‖ ^ 2 * gradSqAt (u_c Ω hΩ e δp a he hδp hc hsupp) x)
          (volume.restrict Ω)
        ∧ ∫ x in Ω, ‖x - x₀‖ ^ 2 * gradSqAt (u_c Ω hΩ e δp a he hδp hc hsupp) x
          ≤ C * c⁻¹ := by
  have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
  let K : Set X := {y : X | |y 0| ≤ δp ∧ |y 1| ≤ ε₀ / 2 ∧ |y 2| ≤ ε₀ / 2}
  have hK_closed : IsClosed K := by
    have h0 : IsClosed {y : X | |y 0| ≤ δp} :=
      isClosed_le (continuous_coord 0).abs continuous_const
    have h1 : IsClosed {y : X | |y 1| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 1).abs continuous_const
    have h2 : IsClosed {y : X | |y 2| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 2).abs continuous_const
    have hK_eq : K = {y : X | |y 0| ≤ δp} ∩ {y : X | |y 1| ≤ ε₀ / 2} ∩
        {y : X | |y 2| ≤ ε₀ / 2} := by
      ext y; simp [K, and_assoc]
    rw [hK_eq]
    exact (h0.inter h1).inter h2
  have hK_bound : IsCompact K := by
    have hsub : K ⊆ Metric.closedBall (0 : X) (δp + ε₀ / 2 + ε₀ / 2) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := hy
      rw [Metric.mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
        rw [PiLp.norm_eq_of_L2]
        have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
          Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
        calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
              Real.sqrt_le_sqrt hsq
          _ = ∑ i : Fin 3, ‖y i‖ :=
              Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
      rw [Fin.sum_univ_three] at hnorm
      have b0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact h0
      have b1 : ‖y 1‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h1
      have b2 : ‖y 2‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h2
      linarith
    exact (isCompact_closedBall (0 : X) _).of_isClosed_subset hK_closed hsub
  have hK_sub : K ⊆ chartCylinder x₀ e δ ε₀ := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    refine ⟨lt_of_le_of_lt h0 hδpδ, ?_, ?_⟩
    · rw [he0coord 1, sub_zero]; linarith
    · rw [he0coord 2, sub_zero]; linarith
  have hcyl_open : IsOpen (chartCylinder x₀ e δ ε₀) := isOpen_chartCylinder x₀ e δ ε₀
  have hloc : LocallyLipschitzOn K (fun y => e.symm y) := by
    intro y hy
    have hyin : y ∈ chartCylinder x₀ e δ ε₀ := hK_sub hy
    obtain ⟨L, t, ht, hLt⟩ :=
      ((hsymm.contDiffAt (hcyl_open.mem_nhds hyin)).of_le (by simp)).exists_lipschitzOnWith
    exact ⟨L, t, nhdsWithin_le_nhds ht, hLt⟩
  obtain ⟨Cρ, hCρ⟩ := hloc.exists_lipschitzOnWith_of_compact hK_bound
  have hCρ0 : 0 ≤ (Cρ : ℝ) := Cρ.coe_nonneg
  have hsymm0 : e.symm 0 = x₀ := by
    rw [← he0]
    exact e.left_inv hx₀src
  obtain ⟨Cg, hCg0, hCg⟩ :=
    packet_gradNormSq_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm htarget a
  refine ⟨16 * (Cρ : ℝ) ^ 2 * Cg, by positivity, ?_⟩
  intro c hc hε hlo hhi hsupp
  have hεpos : 0 < packetScale c := packetScale_pos hc
  have hgrad : gradNormSq Ω (u_c Ω hΩ e δp a he hδp hc hsupp) ≤ Cg :=
    hCg c hc hε hlo hsupp
  set w : H1 Ω := u_c Ω hΩ e δp a he hδp hc hsupp with hw
  have hts_image : tsupport (chartExt e (packetCut δp c) a) ⊆
      e.symm '' tsupport (packetCut δp c) := by
    have hsupp_image : Function.support (chartExt e (packetCut δp c) a) ⊆
        e.symm '' Function.support (packetCut δp c) := by
      intro x hx
      simp only [Function.mem_support] at hx
      by_cases hs : x ∈ e.source
      · have hene : packetCut δp c (e x) ≠ 0 := by
          intro h0
          exact hx (by simp [chartExt, hs, h0])
        exact ⟨e x, by simpa [Function.mem_support] using hene, e.left_inv hs⟩
      · exact absurd hx (by simp [chartExt, hs])
    exact closure_minimal (hsupp_image.trans (Set.image_mono (subset_tsupport _)))
      ((packetCut_hasCompactSupport δp hδp hc).image_of_continuousOn
        (e.continuousOn_symm.mono hsupp)).isClosed
  have hae : ∀ i : Fin 3,
      (fun x => (w.val.2 i x)) =ᵐ[volume.restrict Ω]
        coordDeriv (chartExt e (packetCut δp c) a) i := fun i =>
    MemLp.coeFn_toLp (coordDeriv_chartExt_memLp Ω hΩ e (packetCut δp c) a he
      (packetCut_contDiff δp c) (packetCut_hasCompactSupport δp hδp hc) hsupp i)
  have hρpt : ∀ᵐ x ∂(volume.restrict Ω),
      ‖x - x₀‖ ^ 2 * gradSqAt w x ≤ (4 * (Cρ : ℝ) * packetScale c) ^ 2 * gradSqAt w x := by
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet, ae_all_iff.mpr hae] with x hx hxco
    have hg0 : 0 ≤ gradSqAt w x := gradSqAt_nonneg w x
    by_cases hxt : x ∈ tsupport (chartExt e (packetCut δp c) a)
    · obtain ⟨y, hy, rfl⟩ := hts_image hxt
      have hyK : y ∈ K := by
        obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc hy
        exact ⟨h0.le, h1.le.trans hε.le, h2.le.trans hε.le⟩
      have h0K : (0 : X) ∈ K := by
        refine ⟨?_, ?_, ?_⟩
        · simp only [PiLp.zero_apply, abs_zero]; exact hδp.le
        · simp only [PiLp.zero_apply, abs_zero]; positivity
        · simp only [PiLp.zero_apply, abs_zero]; positivity
      have hρy : ‖e.symm y - x₀‖ ≤ (Cρ : ℝ) * ‖y‖ := by
        have h := hCρ.dist_le_mul y hyK 0 h0K
        rwa [hsymm0, dist_eq_norm, dist_eq_norm, sub_zero] at h
      have hynorm : ‖y‖ ≤ δp + 2 * packetScale c := by
        obtain ⟨b0, b1, b2⟩ := packetCut_tsupport_subset δp hδp hc hy
        have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
          rw [PiLp.norm_eq_of_L2]
          have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
            Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
          calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
                Real.sqrt_le_sqrt hsq
            _ = ∑ i : Fin 3, ‖y i‖ :=
                Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
        rw [Fin.sum_univ_three] at hnorm
        have c0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact b0.le
        have c1 : ‖y 1‖ ≤ packetScale c := by rw [Real.norm_eq_abs]; exact b1.le
        have c2 : ‖y 2‖ ≤ packetScale c := by rw [Real.norm_eq_abs]; exact b2.le
        linarith
      have hR : ‖e.symm y - x₀‖ ≤ 4 * (Cρ : ℝ) * packetScale c := by
        have h2 : (Cρ : ℝ) * ‖y‖ ≤ (Cρ : ℝ) * (δp + 2 * packetScale c) :=
          mul_le_mul_of_nonneg_left hynorm hCρ0
        nlinarith [hρy, h2, hhi, hCρ0]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) hR 2) hg0
    · have hgrad0 : gradSqAt w x = 0 := by
        apply Finset.sum_eq_zero
        intro i _
        apply Finset.sum_eq_zero
        intro k _
        have h1 : coordDeriv (chartExt e (packetCut δp c) a) i x = 0 :=
          coordDeriv_eq_zero_of_not_mem_tsupport hxt i
        rw [hxco i, h1]
        simp
      rw [hgrad0]
      simp
  have hg_meas : AEStronglyMeasurable (fun x => gradSqAt w x) (volume.restrict Ω) := by
    have h : AEMeasurable (fun x => gradSqAt w x) (volume.restrict Ω) := by
      unfold gradSqAt
      exact Finset.aemeasurable_fun_sum Finset.univ fun i _ =>
        Finset.aemeasurable_fun_sum Finset.univ fun k _ =>
          (memLp_component Ω w i k).aestronglyMeasurable.aemeasurable.mul
            (memLp_component Ω w i k).aestronglyMeasurable.aemeasurable
    exact h.aestronglyMeasurable
  have hint : Integrable (fun x => (4 * (Cρ : ℝ) * packetScale c) ^ 2 * gradSqAt w x)
      (volume.restrict Ω) := (integrable_grad_sq Ω w).const_mul _
  have hint' : Integrable (fun x => ‖x - x₀‖ ^ 2 * gradSqAt w x) (volume.restrict Ω) := by
    refine hint.mono' (((continuous_id.sub continuous_const).norm.pow 2).aestronglyMeasurable.mul
      hg_meas) ?_
    filter_upwards [hρpt] with x hx
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (gradSqAt_nonneg w x))]
    exact hx
  have hfinal : ∫ x in Ω, ‖x - x₀‖ ^ 2 * gradSqAt w x
      ≤ (16 * (Cρ : ℝ) ^ 2 * Cg) * c⁻¹ := by
    calc ∫ x in Ω, ‖x - x₀‖ ^ 2 * gradSqAt w x
        ≤ ∫ x in Ω, (4 * (Cρ : ℝ) * packetScale c) ^ 2 * gradSqAt w x :=
          integral_mono_ae hint' hint hρpt
      _ = (4 * (Cρ : ℝ) * packetScale c) ^ 2 * gradNormSq Ω w := by
          rw [integral_const_mul]
          rfl
      _ ≤ (4 * (Cρ : ℝ) * packetScale c) ^ 2 * Cg := by
          apply mul_le_mul_of_nonneg_left hgrad
          positivity
      _ = (16 * (Cρ : ℝ) ^ 2 * Cg) * c⁻¹ := by
          have hε2 : packetScale c ^ 2 = c⁻¹ := packetScale_sq hc
          calc (4 * (Cρ : ℝ) * packetScale c) ^ 2 * Cg
              = (16 * (Cρ : ℝ) ^ 2 * packetScale c ^ 2) * Cg := by ring
            _ = (16 * (Cρ : ℝ) ^ 2 * Cg) * c⁻¹ := by rw [hε2]; ring
  exact ⟨hint', hfinal⟩

set_option maxHeartbeats 800000 in
-- бюджета по умолчанию не хватает на раскрытие определений в этом доказательстве
/-- **A3 для пакета.** При сжатом нормальном окне
(`packetScale c ≤ δp ≤ 2 * packetScale c`) разность энергий с замороженными
коэффициентами в точке `x₀` оценивается как `C c^{-1/2} √(gradNormSq Ω φ)`
для любого `φ` с нулевым следом. -/
theorem packet_energy_diff_le (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hKG : Admissible Ω K G) {x₀ : X} (hx₀ : x₀ ∈ frontier Ω)
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hx₀src : x₀ ∈ e.source) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), packetScale c < ε₀ / 2 →
      packetScale c ≤ δp → δp ≤ 2 * packetScale c →
      ∀ (hsupp : tsupport (packetCut δp c) ⊆ e.target) (φ : H1 Ω), HasZeroTrace Ω φ →
      |energy Ω K G (u_c Ω hΩ e δp a he hδp hc hsupp) φ
          - energy Ω (fun _ => K x₀) (fun _ => G x₀) (u_c Ω hΩ e δp a he hδp hc hsupp) φ|
        ≤ C * c ^ (-1/2 : ℝ) * Real.sqrt (gradNormSq Ω φ) := by
  obtain ⟨L, hLK, hLG⟩ := exists_lipschitzOn_closure_admissible Ω hΩ K G hKG
  obtain ⟨Cw, hCw0, hCw⟩ :=
    packet_weighted_grad_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm htarget hx₀src a
  refine ⟨21 * (L : ℝ) * Real.sqrt Cw, by positivity, ?_⟩
  intro c hc hε hlo hhi hsupp φ hφ
  obtain ⟨hM, hW⟩ := hCw c hc hε hlo hhi hsupp
  have hmain := abs_energy_sub_const_le Ω hΩ K G hKG (frontier_subset_closure hx₀) L hLK hLG
    (u_c Ω hΩ e δp a he hδp hc hsupp) φ hM
  have hsqrt_inv : Real.sqrt (c⁻¹) = c ^ (-1/2 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_neg_one c, ← Real.rpow_mul hc.le]
    norm_num
  have hsqrtW : Real.sqrt (gradWeightSq Ω x₀ (u_c Ω hΩ e δp a he hδp hc hsupp))
      ≤ Real.sqrt Cw * c ^ (-1/2 : ℝ) := by
    calc Real.sqrt (gradWeightSq Ω x₀ (u_c Ω hΩ e δp a he hδp hc hsupp))
        ≤ Real.sqrt (Cw * c⁻¹) := Real.sqrt_le_sqrt hW
      _ = Real.sqrt Cw * Real.sqrt (c⁻¹) := Real.sqrt_mul hCw0 _
      _ = Real.sqrt Cw * c ^ (-1/2 : ℝ) := by rw [hsqrt_inv]
  refine hmain.trans ?_
  calc 21 * (L : ℝ) * Real.sqrt (gradWeightSq Ω x₀ (u_c Ω hΩ e δp a he hδp hc hsupp))
        * Real.sqrt (gradNormSq Ω φ)
      ≤ 21 * (L : ℝ) * (Real.sqrt Cw * c ^ (-1/2 : ℝ)) * Real.sqrt (gradNormSq Ω φ) := by
        gcongr
    _ = (21 * (L : ℝ) * Real.sqrt Cw) * c ^ (-1/2 : ℝ) * Real.sqrt (gradNormSq Ω φ) := by
        ring

/-- **A5, сборка невязки.** Если разность энергий с переменными и
замороженными коэффициентами есть `O(c^{-1/2})`, а невязка замороженной части
есть `η c · √(gradNormSq Ω φ)`, то полная невязка пакета есть
`(η c + C c^{-1/2}) · √(gradNormSq Ω φ)`, и её коэффициент стремится к нулю. -/
theorem energy_transversePacket_residual_of_frozen (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) {x₀ : X} (u : ℝ → H1 Ω) (η : ℝ → ℝ) (C c₀ : ℝ)
    (hη : Tendsto η atTop (nhds 0))
    (hdiff : ∀ c ≥ c₀, ∀ φ : H1 Ω, HasZeroTrace Ω φ →
      |energy Ω K G (u c) φ - energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ|
        ≤ C * c ^ (-1/2 : ℝ) * Real.sqrt (gradNormSq Ω φ))
    (hfrozen : ∀ c ≥ c₀, ∀ φ : H1 Ω, HasZeroTrace Ω φ →
      |energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ|
        ≤ η c * Real.sqrt (gradNormSq Ω φ)) :
    Tendsto (fun c => η c + C * c ^ (-1/2 : ℝ)) atTop (nhds 0) ∧
      ∀ c ≥ c₀, ∀ φ : H1 Ω, HasZeroTrace Ω φ →
        |energy Ω K G (u c) φ|
          ≤ (η c + C * c ^ (-1/2 : ℝ)) * Real.sqrt (gradNormSq Ω φ) := by
  constructor
  · have hhalf : Tendsto (fun c : ℝ => c ^ (-1/2 : ℝ)) atTop (nhds 0) := by
      have h := tendsto_rpow_neg_atTop (y := (1/2 : ℝ)) (by norm_num)
      convert h using 1
      funext t
      norm_num
    simpa using hη.add (hhalf.const_mul C)
  · intro c hc φ hφ
    have h1 := hdiff c hc φ hφ
    have h2 := hfrozen c hc φ hφ
    have htri : |energy Ω K G (u c) φ| ≤
        |energy Ω K G (u c) φ - energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ|
        + |energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ| := by
      calc |energy Ω K G (u c) φ|
          = |(energy Ω K G (u c) φ - energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ)
              + energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ| := by ring_nf
        _ ≤ _ := abs_add_le _ _
    calc |energy Ω K G (u c) φ|
        ≤ |energy Ω K G (u c) φ - energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ|
            + |energy Ω (fun _ => K x₀) (fun _ => G x₀) (u c) φ| := htri
      _ ≤ C * c ^ (-1/2 : ℝ) * Real.sqrt (gradNormSq Ω φ)
            + η c * Real.sqrt (gradNormSq Ω φ) := add_le_add h1 h2
      _ = (η c + C * c ^ (-1/2 : ℝ)) * Real.sqrt (gradNormSq Ω φ) := by ring

/-! ## 7. Экспоненциально взвешенный пакет

Обычная срезка `packetCut` при фиксированном нормальном окне имеет
`∫_Ω ‖x − x₀‖² |∇u_c|² = O(1)`: касательная производная порядка `c^{1/2}`
даёт вклад `O(1)` при весе нормальной координаты. Для скорости `c^{-1/2}`
в A3 нужен экспоненциальный множитель `exp(−c y₀)`: тогда нормальные моменты
падают как `c^{-k}`, что и дают `weighted_moment_zero/one/two`.
Здесь введён пакет `packetCutExp`, доказаны его гладкость, финитность,
модульная оценка и оценка производной, факторизация интеграла по
полуцилиндру `integral_box_prod` (Фубини) и момент
`∫_{y₀>0, |y₁|,|y₂|<ε} ‖y‖² e^{−2c y₀} ≤ c⁻⁴ + 4 c⁻³`
(`integral_box_norm_sq_moment_le`). Итоговая сборка
`chartExtExp_weighted_grad_integral_le`: при `c ≥ 1` весовой момент
`∫_Ω ‖x − x₀‖² |∇(chartExt e ξ_c a)|² = O(c⁻¹)` для `ξ_c = packetCut δ c · exp(−c y₀)`
(замена переменных по `s ⊆ {y₀ > 0}` с якобианом и `packetExp_scale_bound`). -/

/-- Экспоненциально взвешенная срезка: `ξ_c(y) = packetCut δ c y · exp(−c y₀)`. -/
def packetCutExp (δ c : ℝ) (y : X) : ℝ :=
  packetCut δ c y * Real.exp (-c * y 0)

lemma packetCutExp_contDiff (δ c : ℝ) : ContDiff ℝ (⊤ : ℕ∞) (packetCutExp δ c) :=
  (packetCut_contDiff δ c).mul (Real.contDiff_exp.comp (by fun_prop))

lemma packetCutExp_hasCompactSupport (δ : ℝ) (hδ : 0 < δ) {c : ℝ} (hc : 0 < c) :
    HasCompactSupport (packetCutExp δ c) := by
  refine (packetCut_hasCompactSupport δ hδ hc).of_isClosed_subset (isClosed_tsupport _) ?_
  refine closure_minimal ?_ (isClosed_tsupport _)
  intro y hy
  exact subset_tsupport _ (Function.support_mul_subset_left (packetCut δ c)
    (fun y => Real.exp (-c * y 0)) hy)

lemma packetCutExp_abs_le_exp (δ c : ℝ) (y : X) :
    |packetCutExp δ c y| ≤ Real.exp (-c * y 0) := by
  rw [packetCutExp, abs_mul, abs_of_pos (Real.exp_pos _)]
  exact mul_le_of_le_one_left (Real.exp_pos _).le (abs_packetCut_le_one δ c y)

lemma norm_fderiv_exp_neg_mul_coord_le (c : ℝ) (hc : 0 < c) (y : X) :
    ‖fderiv ℝ (fun z : X => Real.exp (-c * z 0)) y‖ ≤ c * Real.exp (-c * y 0) := by
  have hproj : ‖EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 3)‖ ≤ 1 := by
    apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
    intro z
    rw [EuclideanSpace.coe_proj ℝ, one_mul]
    exact PiLp.norm_apply_le z 0
  have hlin : HasFDerivAt (fun z : X => -c * z 0) ((-c) • EuclideanSpace.proj (𝕜 := ℝ) 0) y := by
    have hfun : (fun z : X => -c * z 0) = fun z => ((-c) • EuclideanSpace.proj (𝕜 := ℝ) 0) z := by
      funext z
      simp
    rw [hfun]
    exact ContinuousLinearMap.hasFDerivAt _
  have hexp : HasDerivAt Real.exp (Real.exp (-c * y 0)) (-c * y 0) := Real.hasDerivAt_exp _
  have hderiv := hexp.comp_hasFDerivAt y hlin
  rw [show (fun z : X => Real.exp (-c * z 0)) = Real.exp ∘ (fun z => -c * z 0) from rfl,
    hderiv.fderiv, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_neg,
    abs_of_pos (Real.exp_pos _), abs_of_pos hc]
  calc Real.exp (-c * y 0) * (c * ‖EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 3)‖)
      ≤ Real.exp (-c * y 0) * (c * 1) := by
        apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
        exact mul_le_mul_of_nonneg_left hproj hc.le
    _ = c * Real.exp (-c * y 0) := by ring

set_option maxHeartbeats 800000 in
-- бюджета по умолчанию не хватает на раскрытие определений в этом доказательстве
/-- Факторизация интеграла произведения одномерных функций по координатному
полуцилиндру `{y | 0 < y₀, |y₁| < ε, |y₂| < ε}` (Фубини для трёх переменных). -/
lemma integral_box_prod {ε : ℝ} (f0 f1 f2 : ℝ → ℝ) :
    ∫ y in {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}, f0 (y 0) * f1 (y 1) * f2 (y 2)
      = (∫ t in Set.Ioi (0 : ℝ), f0 t) * (∫ t in Set.Ioo (-ε) ε, f1 t)
        * (∫ t in Set.Ioo (-ε) ε, f2 t) := by
  classical
  let eL : X ≃L[ℝ] (Fin 3 → ℝ) := EuclideanSpace.equiv (Fin 3) ℝ
  have hmap : MeasurePreserving eL volume volume := by
    simpa only [eL, EuclideanSpace.equiv, PiLp.coe_continuousLinearEquiv] using
      (PiLp.volume_preserving_ofLp (ι := Fin 3))
  have hcoord : ∀ (y : X) (i : Fin 3), eL y i = y i := fun y i => rfl
  set B : Set (Fin 3 → ℝ) := {t | 0 < t 0 ∧ |t 1| < ε ∧ |t 2| < ε} with hB
  have hB_meas : MeasurableSet B := by
    have hm0 : MeasurableSet {t : Fin 3 → ℝ | (0:ℝ) < t 0} :=
      (isOpen_lt continuous_const (continuous_apply 0)).measurableSet
    have hm1 : MeasurableSet {t : Fin 3 → ℝ | |t 1| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_apply 1)) continuous_const).measurableSet
    have hm2 : MeasurableSet {t : Fin 3 → ℝ | |t 2| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_apply 2)) continuous_const).measurableSet
    rw [hB]
    exact hm0.inter (hm1.inter hm2)
  have hbox_meas : MeasurableSet {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε} := by
    have hm0 : MeasurableSet {y : X | (0:ℝ) < y 0} :=
      (isOpen_lt continuous_const (continuous_coord 0)).measurableSet
    have hm1 : MeasurableSet {y : X | |y 1| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_coord 1)) continuous_const).measurableSet
    have hm2 : MeasurableSet {y : X | |y 2| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_coord 2)) continuous_const).measurableSet
    exact hm0.inter (hm1.inter hm2)
  have hbox : {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε} = eL ⁻¹' B := by
    ext y
    simp only [hB, Set.mem_ofPred_eq, Set.mem_preimage]
    constructor
    · rintro ⟨h0, h1, h2⟩
      exact ⟨by simpa [hcoord] using h0, by simpa [hcoord, abs_lt] using h1,
        by simpa [hcoord, abs_lt] using h2⟩
    · rintro ⟨h0, h1, h2⟩
      exact ⟨by simpa [hcoord] using h0, by simpa [hcoord, abs_lt] using h1,
        by simpa [hcoord, abs_lt] using h2⟩
  let g0 : ℝ → ℝ := (Set.Ioi (0 : ℝ)).indicator f0
  let g1 : ℝ → ℝ := (Set.Ioo (-ε) ε).indicator f1
  let g2 : ℝ → ℝ := (Set.Ioo (-ε) ε).indicator f2
  let g : Fin 3 → ℝ → ℝ := ![g0, g1, g2]
  have hg0 : g 0 = g0 := rfl
  have hg1 : g 1 = g1 := rfl
  have hg2 : g 2 = g2 := rfl
  have hprod : ∀ t : Fin 3 → ℝ, B.indicator (fun t => f0 (t 0) * f1 (t 1) * f2 (t 2)) t
      = ∏ i, g i (t i) := by
    intro t
    by_cases ht : t ∈ B
    · rw [Set.indicator_of_mem ht, Fin.prod_univ_three, hg0, hg1, hg2]
      obtain ⟨h0, h1, h2⟩ := ht
      have h0' : g0 (t 0) = f0 (t 0) := by
        dsimp only [g0]
        rw [Set.indicator_of_mem (show t 0 ∈ Set.Ioi (0 : ℝ) from h0)]
      have h1' : g1 (t 1) = f1 (t 1) := by
        dsimp only [g1]
        rw [Set.indicator_of_mem (show t 1 ∈ Set.Ioo (-ε) ε from by
          rw [Set.mem_Ioo]; exact abs_lt.mp h1)]
      have h2' : g2 (t 2) = f2 (t 2) := by
        dsimp only [g2]
        rw [Set.indicator_of_mem (show t 2 ∈ Set.Ioo (-ε) ε from by
          rw [Set.mem_Ioo]; exact abs_lt.mp h2)]
      rw [h0', h1', h2']
    · rw [Set.indicator_of_notMem ht]
      have hz : g0 (t 0) * g1 (t 1) * g2 (t 2) = 0 := by
        by_cases h0 : 0 < t 0
        · by_cases h1 : |t 1| < ε
          · have h2 : ¬ |t 2| < ε := fun h2 => ht ⟨h0, h1, h2⟩
            have hz2 : g2 (t 2) = 0 := by
              dsimp only [g2]
              rw [Set.indicator_of_notMem]
              intro hmem
              exact h2 (abs_lt.mpr hmem)
            rw [hz2]
            ring
          · have hz1 : g1 (t 1) = 0 := by
              dsimp only [g1]
              rw [Set.indicator_of_notMem]
              intro hmem
              exact h1 (abs_lt.mpr hmem)
            rw [hz1]
            ring
        · have hz0 : g0 (t 0) = 0 := by
            dsimp only [g0]
            rw [Set.indicator_of_notMem]
            intro hmem
            exact h0 (by simpa using hmem)
          rw [hz0]
          ring
      rw [Fin.prod_univ_three, hg0, hg1, hg2, hz]
  calc ∫ y in {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε},
        f0 (y 0) * f1 (y 1) * f2 (y 2)
      = ∫ y, {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
          (fun y => f0 (y 0) * f1 (y 1) * f2 (y 2)) y := (integral_indicator hbox_meas).symm
    _ = ∫ y, B.indicator (fun t => f0 (t 0) * f1 (t 1) * f2 (t 2)) (eL y) := by
        congr 1
    _ = ∫ t, B.indicator (fun t => f0 (t 0) * f1 (t 1) * f2 (t 2)) t :=
        hmap.integral_comp' (f := eL.toHomeomorph.toMeasurableEquiv) _
    _ = ∫ t : Fin 3 → ℝ, ∏ i, g i (t i) := by
        simp only [hprod]
    _ = ∏ i, ∫ x, g i x :=
        integral_fintype_prod_volume_eq_prod (ι := Fin 3) g
    _ = (∫ t in Set.Ioi (0 : ℝ), f0 t) * (∫ t in Set.Ioo (-ε) ε, f1 t)
        * (∫ t in Set.Ioo (-ε) ε, f2 t) := by
        rw [Fin.prod_univ_three, hg0, hg1, hg2]
        simp only [g0, g1, g2, integral_indicator measurableSet_Ioi,
          integral_indicator measurableSet_Ioo]

set_option maxHeartbeats 1200000 in
-- бюджета по умолчанию не хватает на раскрытие определений в этом доказательстве
/-- Весовой момент по полуцилиндру: `∫_{y₀>0, |y₁|,|y₂|<ε} ‖y‖² e^{−2c y₀}
≤ c⁻⁴ + 4 c⁻³` при `ε = packetScale c`. Сводится к `integral_box_prod`
и одномерным моментам `weighted_moment_zero/two`. -/
lemma integral_box_norm_sq_moment_le {c : ℝ} (hc : 0 < c) :
    IntegrableOn (fun y : X => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0))
        {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c}
      ∧ ∫ y in {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c},
          ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)
        ≤ c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3 := by
  have hε : 0 < packetScale c := packetScale_pos hc
  have hε2 : packetScale c ^ 2 = c⁻¹ := packetScale_sq hc
  set ε := packetScale c with hεdef
  have hI1 : IntegrableOn (fun t : ℝ => t ^ 2 * Real.exp (-2 * c * t)) (Set.Ioi 0) := by
    have h := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := 2) (b := 2 * c)
      (by norm_num) one_pos (by positivity)
    refine h.congr_fun ?_ measurableSet_Ioi
    intro t ht
    show t ^ 2 * Real.exp (-(2 * c) * t ^ 1) = t ^ 2 * Real.exp (-2 * c * t)
    rw [Real.rpow_one]
    norm_num
  have hI2 : IntegrableOn (fun t : ℝ => Real.exp (-2 * c * t)) (Set.Ioi 0) := by
    have h := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := 0) (b := 2 * c)
      (by norm_num) one_pos (by positivity)
    refine h.congr_fun ?_ measurableSet_Ioi
    intro t ht
    show t ^ 0 * Real.exp (-(2 * c) * t ^ 1) = Real.exp (-2 * c * t)
    rw [Real.rpow_one, Real.rpow_zero, one_mul]
    norm_num
  have hI3 : IntegrableOn (fun t : ℝ => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t))
      (Set.Ioi 0) := by
    have h := hI1.add (hI2.const_mul (2 * ε ^ 2))
    refine h.congr_fun ?_ measurableSet_Ioi
    intro t ht
    simp only [Pi.add_apply]
    ring
  have hint0 : Integrable ((Set.Ioi (0 : ℝ)).indicator
      (fun t => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t))) volume :=
    (integrable_indicator_iff measurableSet_Ioi).mpr hI3
  have hint1 : Integrable ((Set.Ioo (-ε) ε).indicator (fun _ => (1 : ℝ))) volume := by
    rw [integrable_indicator_iff measurableSet_Ioo]
    exact integrableOn_const (by rw [Real.volume_Ioo]; exact ENNReal.ofReal_ne_top)
  let G : Fin 3 → ℝ → ℝ :=
    ![fun t => (Set.Ioi (0 : ℝ)).indicator (fun t => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t)) t,
      fun t => (Set.Ioo (-ε) ε).indicator (fun _ => (1 : ℝ)) t,
      fun t => (Set.Ioo (-ε) ε).indicator (fun _ => (1 : ℝ)) t]
  have hGint : ∀ i, Integrable (G i) volume := by
    intro i
    fin_cases i
    · simpa [G] using hint0
    · simpa [G] using hint1
    · simpa [G] using hint1
  have hpint : Integrable (fun t : Fin 3 → ℝ => ∏ i, G i (t i)) volume :=
    Integrable.fintype_prod hGint
  let eL : X ≃L[ℝ] (Fin 3 → ℝ) := EuclideanSpace.equiv (Fin 3) ℝ
  have hmap : MeasurePreserving eL volume volume := by
    simpa only [eL, EuclideanSpace.equiv, PiLp.coe_continuousLinearEquiv] using
      (PiLp.volume_preserving_ofLp (ι := Fin 3))
  have hcoord : ∀ (y : X) (i : Fin 3), eL y i = y i := fun y i => rfl
  have hpint' : Integrable ((fun t : Fin 3 → ℝ => ∏ i, G i (t i)) ∘ eL) volume :=
    hmap.integrable_comp_of_integrable hpint
  have hfun : ((fun t : Fin 3 → ℝ => ∏ i, G i (t i)) ∘ eL)
      = fun y : X => G 0 (y 0) * G 1 (y 1) * G 2 (y 2) := by
    funext y
    rw [Function.comp_apply, Fin.prod_univ_three]
    simp only [hcoord]
  rw [hfun] at hpint'
  have hGy : Integrable (fun y : X => G 0 (y 0) * G 1 (y 1) * G 2 (y 2)) volume := hpint'

  have hbox_meas : MeasurableSet {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε} := by
    have hm0 : MeasurableSet {y : X | (0:ℝ) < y 0} :=
      (isOpen_lt continuous_const (continuous_coord 0)).measurableSet
    have hm1 : MeasurableSet {y : X | |y 1| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_coord 1)) continuous_const).measurableSet
    have hm2 : MeasurableSet {y : X | |y 2| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_coord 2)) continuous_const).measurableSet
    exact hm0.inter (hm1.inter hm2)
  have hnorm : ∀ y : X, ‖y‖ ^ 2 = y 0 ^ 2 + y 1 ^ 2 + y 2 ^ 2 := by
    intro y
    rw [norm_sq_eq_sum_mul, Fin.sum_univ_three]
    simp only [pow_two]
  have hle : ∀ y : X, {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) y
      ≤ G 0 (y 0) * G 1 (y 1) * G 2 (y 2) := by
    intro y
    by_cases hy : y ∈ {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}
    · rw [Set.indicator_of_mem hy]
      obtain ⟨h0, h1, h2⟩ := hy
      have h1' : y 1 ∈ Set.Ioo (-ε) ε := by rw [Set.mem_Ioo]; exact abs_lt.mp h1
      have h2' : y 2 ∈ Set.Ioo (-ε) ε := by rw [Set.mem_Ioo]; exact abs_lt.mp h2
      have hG0 : G 0 (y 0) = (y 0 ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * y 0) := by
        simp only [G, Fin.isValue, Matrix.cons_val_zero,
          Set.indicator_of_mem (show y 0 ∈ Set.Ioi (0:ℝ) from h0)]
      have hG1 : G 1 (y 1) = 1 := by
        change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 1) = 1
        rw [Set.indicator_of_mem h1']
      have hG2 : G 2 (y 2) = 1 := by
        change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 2) = 1
        rw [Set.indicator_of_mem h2']
      rw [hG0, hG1, hG2, mul_one]
      rw [hnorm]
      have hb1 : y 1 ^ 2 ≤ ε ^ 2 := by
        have := abs_lt.mp h1
        nlinarith [this.1, this.2]
      have hb2 : y 2 ^ 2 ≤ ε ^ 2 := by
        have := abs_lt.mp h2
        nlinarith [this.1, this.2]
      have hexp : 0 ≤ Real.exp (-2 * c * y 0) := (Real.exp_pos _).le
      have hm1 : y 1 ^ 2 * Real.exp (-2 * c * y 0) ≤ ε ^ 2 * Real.exp (-2 * c * y 0) :=
        mul_le_mul_of_nonneg_right hb1 hexp
      have hm2 : y 2 ^ 2 * Real.exp (-2 * c * y 0) ≤ ε ^ 2 * Real.exp (-2 * c * y 0) :=
        mul_le_mul_of_nonneg_right hb2 hexp
      nlinarith [hm1, hm2]
    · rw [Set.indicator_of_notMem hy]
      by_cases h0 : 0 < y 0
      · by_cases h1 : |y 1| < ε
        · have h2 : ¬ |y 2| < ε := fun h2 => hy ⟨h0, h1, h2⟩
          have hz2 : G 2 (y 2) = 0 := by
            change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 2) = 0
            exact Set.indicator_of_notMem (by rw [Set.mem_Ioo]; exact fun h => h2 (abs_lt.mpr h)) _
          rw [hz2]
          simp
        · have hz1 : G 1 (y 1) = 0 := by
            change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 1) = 0
            exact Set.indicator_of_notMem (by rw [Set.mem_Ioo]; exact fun h => h1 (abs_lt.mpr h)) _
          rw [hz1]
          simp
      · have hz0 : G 0 (y 0) = 0 := by
          change (Set.Ioi (0:ℝ)).indicator
            (fun t => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t)) (y 0) = 0
          exact Set.indicator_of_notMem (show y 0 ∉ Set.Ioi (0:ℝ) from h0) _
        rw [hz0]
        simp
  have hcontf : Continuous fun y : X => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0) :=
    (continuous_norm.pow 2).mul (Real.continuous_exp.comp
      (continuous_const.mul (continuous_coord 0)))
  have hmeas_lhs : AEStronglyMeasurable
      (fun y : X => {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) y) volume :=
    (hcontf.measurable.indicator hbox_meas).aestronglyMeasurable
  have hint_lhs : Integrable (fun y : X => {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
      (fun y => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) y) volume := by
    refine hGy.mono' hmeas_lhs ?_
    filter_upwards with y
    rw [Real.norm_eq_abs]
    have h1 : 0 ≤ {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) y :=
      Set.indicator_nonneg (fun _ _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le) _
    have h2 : 0 ≤ G 0 (y 0) * G 1 (y 1) * G 2 (y 2) := by
      obtain ⟨hg0, hg1, hg2⟩ : 0 ≤ G 0 (y 0) ∧ 0 ≤ G 1 (y 1) ∧ 0 ≤ G 2 (y 2) := by
        refine ⟨?_, ?_, ?_⟩
        · change 0 ≤ (Set.Ioi (0:ℝ)).indicator
            (fun t => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t)) (y 0)
          exact Set.indicator_nonneg (fun _ _ => by positivity) _
        · change 0 ≤ (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 1)
          exact Set.indicator_nonneg (fun _ _ => by positivity) _
        · change 0 ≤ (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 2)
          exact Set.indicator_nonneg (fun _ _ => by positivity) _
      exact mul_nonneg (mul_nonneg hg0 hg1) hg2
    rw [abs_of_nonneg h1]
    exact hle y
  have hcomp := hmap.integral_comp eL.toHomeomorph.measurableEmbedding
    (fun t : Fin 3 → ℝ => ∏ i, G i (t i))
  have hmain : ∫ y in {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε},
        ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)
      ≤ c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3 := by
    calc ∫ y in {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε},
          ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)
        = ∫ y, {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
            (fun y => ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) y := (integral_indicator hbox_meas).symm
      _ ≤ ∫ y : X, G 0 (y 0) * G 1 (y 1) * G 2 (y 2) :=
          integral_mono_of_nonneg (ae_of_all _ fun y => Set.indicator_nonneg
            (fun _ _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le) y)
            hGy (Filter.Eventually.of_forall hle)
      _ = ∫ t : Fin 3 → ℝ, ∏ i, G i (t i) := by
          rw [← hcomp]
          apply integral_congr_ae
          filter_upwards with y
          rw [Fin.prod_univ_three]
          simp only [hcoord]
      _ = ∏ i, ∫ x, G i x := integral_fintype_prod_volume_eq_prod (ι := Fin 3) G
      _ = (∫ t in Set.Ioi (0:ℝ), (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t))
            * (∫ t in Set.Ioo (-ε) ε, (1:ℝ)) * (∫ t in Set.Ioo (-ε) ε, (1:ℝ)) := by
          have hGI0 : ∫ x, G 0 x
              = ∫ t in Set.Ioi (0:ℝ), (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t) := by
            change ∫ t, (Set.Ioi (0:ℝ)).indicator
              (fun t => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t)) t = _
            rw [integral_indicator measurableSet_Ioi]
          have hGI1 : ∫ x, G 1 x = ∫ t in Set.Ioo (-ε) ε, (1:ℝ) := by
            change ∫ t, (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) t = _
            rw [integral_indicator measurableSet_Ioo]
          have hGI2 : ∫ x, G 2 x = ∫ t in Set.Ioo (-ε) ε, (1:ℝ) := by
            change ∫ t, (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) t = _
            rw [integral_indicator measurableSet_Ioo]
          rw [Fin.prod_univ_three, hGI0, hGI1, hGI2]
      _ = (∫ t in Set.Ioi (0:ℝ), (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t)) * (2*ε) * (2*ε) := by
          have h1 : ∫ t in Set.Ioo (-ε) ε, (1:ℝ) = 2 * ε := by
            rw [MeasureTheory.integral_const, smul_eq_mul, mul_one,
              measureReal_def, Measure.restrict_apply_univ, Real.volume_Ioo,
              ENNReal.toReal_ofReal (by linarith)]
            ring
          rw [h1]
      _ = ((∫ t in Set.Ioi (0:ℝ), t ^ 2 * Real.exp (-2 * c * t))
            + 2 * ε ^ 2 * ∫ t in Set.Ioi (0:ℝ), Real.exp (-2 * c * t)) * (2*ε) * (2*ε) := by
          congr 2
          rw [show (fun t : ℝ => (t ^ 2 + 2 * ε ^ 2) * Real.exp (-2 * c * t))
              = fun t => t ^ 2 * Real.exp (-2 * c * t)
                + 2 * ε ^ 2 * Real.exp (-2 * c * t) from by
            funext t; ring]
          rw [integral_add hI1 (hI2.const_mul _), integral_const_mul]
      _ ≤ c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3 := by
          have h1 : ∫ t in Set.Ioi (0:ℝ), t ^ 2 * Real.exp (-2 * c * t) = 1 / (4 * c ^ 3) :=
            weighted_moment_two c hc
          have h2 : ∫ t in Set.Ioi (0:ℝ), Real.exp (-2 * c * t) = c⁻¹ / 2 :=
            weighted_moment_zero c hc
          rw [h1, h2]
          have hε' : ε ^ 2 = c⁻¹ := hε2
          rw [hε']
          have hc0 : c ≠ 0 := ne_of_gt hc
          rw [show 1 / (4 * c ^ 3) + 2 * c⁻¹ * (c⁻¹ / 2) = 1 / (4 * c ^ 3) + c⁻¹ * c⁻¹ by ring]
          rw [show (1 / (4 * c ^ 3) + c⁻¹ * c⁻¹) * (2 * ε) * (2 * ε)
              = (1 / (4 * c ^ 3) + c⁻¹ * c⁻¹) * (4 * ε ^ 2) from by ring]
          rw [hε']
          field_simp
          norm_num
  refine ⟨?_, ?_⟩
  · have h := (integrable_indicator_iff hbox_meas).mp hint_lhs
    rw [hεdef] at h
    exact h
  · rw [hεdef] at hmain
    exact hmain


/-- Арифметика масштабов при `c ≥ 1`: произведение квадрата градиентной
постоянной на момент `c⁻⁴ + 4 c⁻³` есть `O(c⁻¹)`. -/
lemma packetExp_scale_bound (M δp c : ℝ) (hδp : 0 < δp) (hc : 0 < c) (hM0 : 0 ≤ M)
    (hc1 : 1 ≤ c) :
    (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2 * (c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3)
      ≤ 5 * (M * δp⁻¹ + 2 * M + 1) ^ 2 * c⁻¹ := by
  have hε2 : packetScale c ^ 2 = c⁻¹ := packetScale_sq hc
  have hε0 : 0 < packetScale c := packetScale_pos hc
  have hεinv : (packetScale c)⁻¹ = c * packetScale c := by
    have h1 : packetScale c * (c * packetScale c) = 1 := by
      rw [← mul_assoc, mul_comm (packetScale c) c, mul_assoc, ← sq, hε2,
        mul_inv_cancel₀ hc.ne']
    exact inv_eq_of_mul_eq_one_right h1
  have hc0 : 0 ≤ c := hc.le
  have hcinv : c * c⁻¹ = 1 := mul_inv_cancel₀ hc.ne'
  have hc_inv_le : c⁻¹ ≤ 1 := by nlinarith
  have hε_le : packetScale c ≤ 1 := by nlinarith
  have hδ_inv_le : δp⁻¹ ≤ c * δp⁻¹ := by
    have h0 : 0 ≤ δp⁻¹ := inv_nonneg.mpr hδp.le
    nlinarith
  have hfac : M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c
      ≤ (M * δp⁻¹ + 2 * M + 1) * c := by
    rw [hεinv]
    have h3 : M * (δp⁻¹ + 2 * (c * packetScale c)) + c
        ≤ M * (c * δp⁻¹ + 2 * c) + c := by
      apply add_le_add_left
      apply mul_le_mul_of_nonneg_left _ hM0
      have h4 : c * packetScale c ≤ c * 1 := mul_le_mul_of_nonneg_left hε_le hc0
      linarith
    calc M * (δp⁻¹ + 2 * (c * packetScale c)) + c
        ≤ M * (c * δp⁻¹ + 2 * c) + c := h3
      _ = (M * δp⁻¹ + 2 * M + 1) * c := by ring
  have hfac0 : 0 ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c := by positivity
  have hmom : c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3 ≤ 5 * c⁻¹ ^ 3 := by
    have h4 : c⁻¹ ^ 4 ≤ c⁻¹ ^ 3 := by
      calc c⁻¹ ^ 4 = c⁻¹ ^ 3 * c⁻¹ := by ring
        _ ≤ c⁻¹ ^ 3 * 1 := by gcongr
        _ = c⁻¹ ^ 3 := by ring
    linarith
  calc (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2 * (c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3)
      ≤ ((M * δp⁻¹ + 2 * M + 1) * c) ^ 2 * (5 * c⁻¹ ^ 3) :=
        mul_le_mul (pow_le_pow_left₀ hfac0 hfac 2) hmom (by positivity) (by positivity)
    _ = 5 * (M * δp⁻¹ + 2 * M + 1) ^ 2 * c⁻¹ := by
        rw [mul_pow]
        field_simp

lemma norm_fderiv_packetCutExp_le (M : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t : ℝ, |deriv (packetBump : ℝ → ℝ) t| ≤ M)
    {δp c : ℝ} (hδp : 0 < δp) (hc : 0 < c) (y : X) :
    ‖fderiv ℝ (packetCutExp δp c) y‖
      ≤ Real.exp (-c * y 0) * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) := by
  have hξ := norm_fderiv_packetCut_le M hM0 hM hδp hc y
  have hexp := norm_fderiv_exp_neg_mul_coord_le c hc y
  have hd1 : DifferentiableAt ℝ (packetCut δp c) y :=
    ((packetCut_contDiff δp c).differentiable (by simp)).differentiableAt
  have hd2 : DifferentiableAt ℝ (fun z : X => Real.exp (-c * z 0)) y := by fun_prop
  rw [show packetCutExp δp c = packetCut δp c * fun z : X => Real.exp (-c * z 0) from rfl,
    fderiv_mul hd1 hd2]
  have hexp0 : 0 ≤ Real.exp (-c * y 0) := (Real.exp_pos _).le
  calc ‖packetCut δp c y • fderiv ℝ (fun z : X => Real.exp (-c * z 0)) y
        + Real.exp (-c * y 0) • fderiv ℝ (packetCut δp c) y‖
      ≤ ‖packetCut δp c y • fderiv ℝ (fun z : X => Real.exp (-c * z 0)) y‖
        + ‖Real.exp (-c * y 0) • fderiv ℝ (packetCut δp c) y‖ := norm_add_le _ _
    _ = |packetCut δp c y| * ‖fderiv ℝ (fun z : X => Real.exp (-c * z 0)) y‖
        + |Real.exp (-c * y 0)| * ‖fderiv ℝ (packetCut δp c) y‖ := by
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    _ ≤ 1 * (c * Real.exp (-c * y 0))
        + Real.exp (-c * y 0) * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹)) := by
        apply add_le_add
        · exact mul_le_mul (abs_packetCut_le_one δp c y) hexp (norm_nonneg _) zero_le_one
        · exact mul_le_mul (le_of_eq (abs_of_pos (Real.exp_pos _))) hξ (norm_nonneg _) hexp0
    _ = Real.exp (-c * y 0) * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) := by ring

lemma sum_coordDeriv_chartExtExp_sq_le (e : OpenPartialHomeomorph X X)
    (δp c : ℝ) (hδp : 0 < δp) (hc : 0 < c) (a : V) (M Ce : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t : ℝ, |deriv (packetBump : ℝ → ℝ) t| ≤ M)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    {x : X} (hx : x ∈ e.source) (hCe : ‖fderiv ℝ e x‖ ≤ Ce) :
    ∑ i, ‖coordDeriv (chartExt e (packetCutExp δp c) a) i x‖ ^ 2
      ≤ 3 * ‖a‖ ^ 2 * (Real.exp (-c * (e x) 0)
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce) ^ 2 := by
  have hξd : DifferentiableAt ℝ (packetCutExp δp c) (e x) :=
    ((packetCutExp_contDiff δp c).differentiable (by simp)).differentiableAt
  have hed : DifferentiableAt ℝ e x :=
    (he.contDiffAt (e.open_source.mem_nhds hx)).differentiableAt (by simp)
  have hφd : DifferentiableAt ℝ (fun z : X => packetCutExp δp c (e z)) x :=
    hξd.comp x hed
  have heq : chartExt e (packetCutExp δp c) a =ᶠ[𝓝 x]
      (fun z => packetCutExp δp c (e z) • a) := by
    filter_upwards [e.open_source.mem_nhds hx] with z hz
    simp [chartExt, hz]
  have hsm : HasFDerivAt (fun z : X => packetCutExp δp c (e z) • a)
      ((fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x).smulRight a) x :=
    hφd.hasFDerivAt.smul_const a
  have hfderiv : fderiv ℝ (chartExt e (packetCutExp δp c) a) x
      = (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x).smulRight a := by
    rw [heq.fderiv_eq]
    exact hsm.fderiv
  have hcoord : ∀ i, coordDeriv (chartExt e (packetCutExp δp c) a) i x
      = (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x (coordVector i)) • a := by
    intro i
    dsimp [coordDeriv]
    rw [hfderiv, ContinuousLinearMap.smulRight_apply]
  have hL : ‖fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x‖
      ≤ Real.exp (-c * (e x) 0) * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce := by
    rw [show (fun z : X => packetCutExp δp c (e z)) = packetCutExp δp c ∘ e from rfl,
      fderiv_comp (x := x) (f := e) (g := packetCutExp δp c) hξd hed]
    refine (ContinuousLinearMap.opNorm_comp_le _ _).trans ?_
    exact mul_le_mul (norm_fderiv_packetCutExp_le M hM0 hM hδp hc (e x)) hCe
      (norm_nonneg _) (mul_nonneg (Real.exp_pos _).le (add_nonneg (mul_nonneg hM0
        (add_nonneg (inv_nonneg.mpr hδp.le)
          (mul_nonneg (by norm_num) (inv_nonneg.mpr (packetScale_pos hc).le)))) hc.le))
  have hei : ∀ i : Fin 3, ‖coordVector i‖ = 1 := fun i => by simp [coordVector]
  have hsum : ∑ i : Fin 3, (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x
        (coordVector i)) ^ 2
      ≤ 3 * ‖fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x‖ ^ 2 := by
    have hterm : ∀ i : Fin 3,
        (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x (coordVector i)) ^ 2
          ≤ ‖fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x‖ ^ 2 := by
      intro i
      have h := (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x).le_opNorm (coordVector i)
      rw [hei i, mul_one] at h
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) h 2
    calc ∑ i : Fin 3, (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x (coordVector i)) ^ 2
        ≤ ∑ _ : Fin 3, ‖fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x‖ ^ 2 :=
          Finset.sum_le_sum fun i _ => hterm i
      _ = 3 * ‖fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x‖ ^ 2 := by
          simp
  calc ∑ i, ‖coordDeriv (chartExt e (packetCutExp δp c) a) i x‖ ^ 2
      = ∑ i, (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x (coordVector i)) ^ 2
          * ‖a‖ ^ 2 := by
        apply Finset.sum_congr rfl
        intro i _
        rw [hcoord i, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    _ = (∑ i, (fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x (coordVector i)) ^ 2)
          * ‖a‖ ^ 2 := by rw [Finset.sum_mul]
    _ ≤ (3 * ‖fderiv ℝ (fun z : X => packetCutExp δp c (e z)) x‖ ^ 2) * ‖a‖ ^ 2 := by
        gcongr
    _ ≤ 3 * ‖a‖ ^ 2 * (Real.exp (-c * (e x) 0)
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce) ^ 2 := by
        have hCe0 : 0 ≤ Ce := (norm_nonneg _).trans hCe
        have hMterm : 0 ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) :=
          mul_nonneg hM0 (add_nonneg (inv_nonneg.mpr hδp.le)
            (mul_nonneg (by norm_num) (inv_nonneg.mpr (packetScale_pos hc).le)))
        have hsum : 0 ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c := add_nonneg hMterm hc.le
        have hB : 0 ≤ Real.exp (-c * (e x) 0)
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce :=
          mul_nonneg (mul_nonneg (Real.exp_pos _).le hsum) hCe0
        have hsq := pow_le_pow_left₀ (norm_nonneg _) hL 2
        nlinarith [hsq, sq_nonneg ‖a‖]

set_option maxHeartbeats 1200000 in
-- бюджета по умолчанию не хватает на раскрытие определений в этом доказательстве
/-- **A3, экспоненциальный пакет.** Для `ξ_c = packetCut δ c · exp(−c y₀)` и `c ≥ 1`
весовой момент градиента `∫_Ω ‖x − x₀‖² |∇(chartExt e ξ_c a)|²` есть `O(c⁻¹)`.
Замена переменных идёт по `s = tsupport ξ_c ∩ {y₀ > 0}` (где `Ω = e.symm '' s`
по `hΩiff`), якобиан ограничен на `K`, а нормальный момент оценивается
через `integral_box_norm_sq_moment_le` и `packetExp_scale_bound`. -/
theorem chartExtExp_weighted_grad_integral_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hΩiff : ∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0))
    (hx₀src : x₀ ∈ e.source) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), 1 ≤ c → packetScale c < ε₀ / 2 →
      ∀ (hsupp : tsupport (packetCutExp δp c) ⊆ e.target),
      ∫ x in Ω, ‖x - x₀‖ ^ 2 *
        ∑ i, ‖coordDeriv (chartExt e (packetCutExp δp c) a) i x‖ ^ 2 ≤ C * c⁻¹ := by
  obtain ⟨M, hM0, hM⟩ := exists_bound_deriv_packetBump
  have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
  have hδpos : 0 < δ := lt_trans hδp hδpδ
  let K : Set X := {y : X | |y 0| ≤ δp ∧ |y 1| ≤ ε₀ / 2 ∧ |y 2| ≤ ε₀ / 2}
  have hK_closed : IsClosed K := by
    have h0 : IsClosed {y : X | |y 0| ≤ δp} :=
      isClosed_le (continuous_coord 0).abs continuous_const
    have h1 : IsClosed {y : X | |y 1| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 1).abs continuous_const
    have h2 : IsClosed {y : X | |y 2| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 2).abs continuous_const
    have hK_eq : K = {y : X | |y 0| ≤ δp} ∩ {y : X | |y 1| ≤ ε₀ / 2} ∩
        {y : X | |y 2| ≤ ε₀ / 2} := by
      ext y; simp [K, and_assoc]
    rw [hK_eq]
    exact (h0.inter h1).inter h2
  have hK_bound : IsCompact K := by
    have hsub : K ⊆ Metric.closedBall (0 : X) (δp + ε₀ / 2 + ε₀ / 2) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := hy
      rw [Metric.mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
        rw [PiLp.norm_eq_of_L2]
        have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
          Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
        calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
              Real.sqrt_le_sqrt hsq
          _ = ∑ i : Fin 3, ‖y i‖ :=
              Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
      rw [Fin.sum_univ_three] at hnorm
      have b0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact h0
      have b1 : ‖y 1‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h1
      have b2 : ‖y 2‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h2
      linarith
    exact (isCompact_closedBall (0 : X) _).of_isClosed_subset hK_closed hsub
  have hK_sub : K ⊆ chartCylinder x₀ e δ ε₀ := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    refine ⟨lt_of_le_of_lt h0 hδpδ, ?_, ?_⟩
    · rw [he0coord 1, sub_zero]; linarith
    · rw [he0coord 2, sub_zero]; linarith
  have hcyl_open : IsOpen (chartCylinder x₀ e δ ε₀) := isOpen_chartCylinder x₀ e δ ε₀
  have hdet_cont : ContinuousOn (fun y : X => (fderiv ℝ e.symm y).det)
      (chartCylinder x₀ e δ ε₀) := by
    have hfd := hsymm.continuousOn_fderiv_of_isOpen hcyl_open (by simp)
    exact ContinuousLinearMap.continuous_det.comp_continuousOn hfd
  obtain ⟨Cdet, hCdet⟩ := hK_bound.exists_bound_of_continuousOn (hdet_cont.mono hK_sub)
  let Cd : ℝ := max Cdet 0
  have hCd0 : 0 ≤ Cd := le_max_right _ _
  have hCd : ∀ y ∈ K, |(fderiv ℝ e.symm y).det| ≤ Cd := by
    intro y hy
    have h := hCdet y hy
    rw [Real.norm_eq_abs] at h
    exact h.trans (le_max_left _ _)
  have hloc : LocallyLipschitzOn K (fun y => e.symm y) := by
    intro y hy
    have hyin : y ∈ chartCylinder x₀ e δ ε₀ := hK_sub hy
    obtain ⟨L, t, ht, hLt⟩ :=
      ((hsymm.contDiffAt (hcyl_open.mem_nhds hyin)).of_le (by simp)).exists_lipschitzOnWith
    exact ⟨L, t, nhdsWithin_le_nhds ht, hLt⟩
  obtain ⟨Cρ, hCρ⟩ := hloc.exists_lipschitzOnWith_of_compact hK_bound
  have hCρ0 : 0 ≤ (Cρ : ℝ) := Cρ.coe_nonneg
  have hsymm0 : e.symm 0 = x₀ := by
    rw [← he0]
    exact e.left_inv hx₀src
  have hfde_cont : ContinuousOn (fun x => fderiv ℝ e x) e.source :=
    he.continuousOn_fderiv_of_isOpen e.open_source (by simp)
  have hKimgK : e.symm '' K ⊆ e.source := by
    rintro x ⟨y, hy, rfl⟩
    exact e.map_target (htarget (hK_sub hy))
  have hKimgK_compact : IsCompact (e.symm '' K) :=
    hK_bound.image_of_continuousOn (hsymm.continuousOn.mono hK_sub)
  obtain ⟨Ce, hCe⟩ := hKimgK_compact.exists_bound_of_continuousOn (hfde_cont.mono hKimgK)
  let Ce' : ℝ := max Ce 0
  have hCe'0 : 0 ≤ Ce' := le_max_right _ _
  have hCe' : ∀ x ∈ e.symm '' K, ‖fderiv ℝ e x‖ ≤ Ce' := fun x hx =>
    (hCe x hx).trans (le_max_left _ _)
  refine ⟨Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2 * 5 * (M * δp⁻¹ + 2 * M + 1) ^ 2,
    by positivity, ?_⟩
  intro c hc hc1 hε hsupp
  have hεpos : 0 < packetScale c := packetScale_pos hc
  set ξ : X → ℝ := packetCutExp δp c with hξdef
  have hξcd : ContDiff ℝ (⊤ : ℕ∞) ξ := packetCutExp_contDiff δp c
  have hξcs : HasCompactSupport ξ := packetCutExp_hasCompactSupport δp hδp hc
  have hts_sub : tsupport ξ ⊆ tsupport (packetCut δp c) :=
    closure_minimal (fun y hy => subset_tsupport _
      (Function.support_mul_subset_left (packetCut δp c)
        (fun y => Real.exp (-c * y 0)) hy)) (isClosed_tsupport _)
  have hs_sub : tsupport ξ ⊆ K := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy)
    exact ⟨h0.le, h1.le.trans hε.le, h2.le.trans hε.le⟩
  have hs_cyl : tsupport ξ ⊆ chartCylinder x₀ e δ ε₀ := fun y hy => hK_sub (hs_sub hy)
  have hsupp' : tsupport ξ ⊆ e.target := fun y hy => htarget (hs_cyl hy)
  have hts_image : tsupport (chartExt e ξ a) ⊆ e.symm '' tsupport ξ := by
    have hsupp_image : Function.support (chartExt e ξ a) ⊆
        e.symm '' Function.support ξ := by
      intro x hx
      simp only [Function.mem_support] at hx
      by_cases hs : x ∈ e.source
      · have hene : ξ (e x) ≠ 0 := by
          intro h0
          exact hx (by simp [chartExt, hs, h0])
        exact ⟨e x, by simpa [Function.mem_support] using hene, e.left_inv hs⟩
      · exact absurd hx (by simp [chartExt, hs])
    exact closure_minimal (hsupp_image.trans (Set.image_mono (subset_tsupport _)))
      ((hξcs.image_of_continuousOn (e.continuousOn_symm.mono hsupp')).isClosed)
  set s : Set X := tsupport ξ ∩ {y : X | 0 < y 0} with hsdef
  have hs_meas : MeasurableSet s :=
    (isClosed_tsupport _).measurableSet.inter
      (isOpen_lt continuous_const (continuous_coord 0)).measurableSet
  have hs_subK : s ⊆ K := fun y hy => hs_sub hy.1
  have hs_cyl' : s ⊆ chartCylinder x₀ e δ ε₀ := fun y hy => hs_cyl hy.1
  have himage : e.symm '' s = Ω ∩ e.symm '' tsupport ξ := by
    apply Set.Subset.antisymm
    · rintro x ⟨y, ⟨hy, hy0⟩, rfl⟩
      exact ⟨(hΩiff y (hs_cyl' ⟨hy, hy0⟩)).mpr hy0, ⟨y, hy, rfl⟩⟩
    · rintro x ⟨hxΩ, y, hy, rfl⟩
      exact ⟨y, ⟨hy, (hΩiff y (hs_cyl hy)).mp hxΩ⟩, rfl⟩
  have hf' : ∀ y ∈ s, HasFDerivWithinAt e.symm (fderiv ℝ e.symm y) s y := by
    intro y hy
    have hd : DifferentiableAt ℝ e.symm y :=
      (hsymm.contDiffAt (hcyl_open.mem_nhds (hs_cyl' hy))).differentiableAt (by simp)
    exact hd.hasFDerivAt.hasFDerivWithinAt
  have hinj : InjOn e.symm s := by
    intro y1 hy1 y2 hy2 heq
    have h1 : y1 ∈ e.target := hsupp' hy1.1
    have h2 : y2 ∈ e.target := hsupp' hy2.1
    calc y1 = e (e.symm y1) := (e.right_inv h1).symm
      _ = e (e.symm y2) := by rw [heq]
      _ = y2 := e.right_inv h2
  have hchange := integral_image_eq_integral_abs_det_fderiv_smul (μ := volume)
    (f := e.symm) (f' := fun y => fderiv ℝ e.symm y) (s := s)
    (g := fun x => ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2)
    hs_meas hf' hinj
  have hA_meas : MeasurableSet (e.symm '' tsupport ξ) :=
    (hξcs.image_of_continuousOn (e.continuousOn_symm.mono hsupp')).measurableSet
  have hF_nonneg : ∀ x, 0 ≤ ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 :=
    fun x => mul_nonneg (sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hF_eq : ∫ x in Ω, ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2
      = ∫ x in Ω ∩ e.symm '' tsupport ξ,
          ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 := by
    have hfun : Ω.indicator
          (fun x => ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2)
        = (Ω ∩ e.symm '' tsupport ξ).indicator
          (fun x => ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) := by
      funext x
      by_cases hx : x ∈ Ω
      · by_cases hxA : x ∈ e.symm '' tsupport ξ
        · simp [hx, hxA]
        · have hxt : x ∉ tsupport (chartExt e ξ a) := fun h => hxA (hts_image h)
          have hz : ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 = 0 := by
            apply Finset.sum_eq_zero
            intro i _
            rw [coordDeriv_eq_zero_of_not_mem_tsupport hxt i]
            simp
          simp [hx, hxA, hz]
      · simp [hx]
    calc ∫ x in Ω, ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2
        = ∫ x, Ω.indicator
            (fun x => ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) x :=
          (integral_indicator hΩ.1.measurableSet).symm
      _ = ∫ x, (Ω ∩ e.symm '' tsupport ξ).indicator
            (fun x => ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) x := by
          rw [hfun]
      _ = ∫ x in Ω ∩ e.symm '' tsupport ξ,
            ‖x - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 :=
          integral_indicator (hΩ.1.measurableSet.inter hA_meas)
  rw [hF_eq, ← himage, hchange]
  have hwt : ∀ y ∈ s, ‖e.symm y - x₀‖ ≤ (Cρ : ℝ) * ‖y‖ := by
    intro y hy
    have h0K : (0 : X) ∈ K := by
      refine ⟨?_, ?_, ?_⟩
      · simp only [PiLp.zero_apply, abs_zero]; exact hδp.le
      · simp only [PiLp.zero_apply, abs_zero]; positivity
      · simp only [PiLp.zero_apply, abs_zero]; positivity
    have h := hCρ.dist_le_mul y (hs_subK hy) 0 h0K
    rwa [hsymm0, dist_eq_norm, dist_eq_norm, sub_zero] at h
  have hexp2 : ∀ y : X, Real.exp (-c * y 0) ^ 2 = Real.exp (-2 * c * y 0) := by
    intro y
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  have hmono : ∫ y in s, |(fderiv ℝ e.symm y).det| •
        (‖e.symm y - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2)
      ≤ ∫ y in s, Cd * (((Cρ : ℝ) * ‖y‖) ^ 2
          * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2)) := by
    apply setIntegral_mono_of_nonneg
    · intro y hy
      rw [smul_eq_mul]
      exact mul_nonneg (abs_nonneg _) (mul_nonneg (sq_nonneg _)
        (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    · intro y hy
      rw [smul_eq_mul]
      have hyK : y ∈ K := hs_subK hy
      have hd := hCd y hyK
      have hρy := hwt y hy
      have hsum := sum_coordDeriv_chartExtExp_sq_le e δp c hδp hc a M Ce' hM0 hM he
        (e.map_target (hsupp' hy.1)) (hCe' _ ⟨y, hyK, rfl⟩)
      rw [e.right_inv (hsupp' hy.1)] at hsum
      apply mul_le_mul hd ?_ ?_ hCd0
      · apply mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) hρy 2) hsum
          (by positivity) (by positivity)
      · exact mul_nonneg (sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    · have hsbox : s ⊆ {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c} := by
        intro y hy
        obtain ⟨hy1, hy2⟩ := hy
        obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy1)
        exact ⟨hy2, h1, h2⟩
      have hEq : (fun y : X => Cd * (((Cρ : ℝ) * ‖y‖) ^ 2
            * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
              * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2)))
          = fun y : X => (Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
              * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2)
            * (‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) := by
        funext y
        rw [mul_pow, mul_pow, mul_pow, hexp2 y]
        ring
      rw [hEq]
      exact ((integral_box_norm_sq_moment_le hc).1.mono_set hsbox).const_mul _
  have hfac : ∫ y in s, Cd * (((Cρ : ℝ) * ‖y‖) ^ 2
          * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2))
      = Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
          * ∫ y in s, ‖y‖ ^ 2 * Real.exp (-2 * c * y 0) := by
    have hfun : (fun y : X => Cd * (((Cρ : ℝ) * ‖y‖) ^ 2
          * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2)))
        = fun y : X => (Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2)
          * (‖y‖ ^ 2 * Real.exp (-2 * c * y 0)) := by
      funext y
      rw [mul_pow, mul_pow, mul_pow, hexp2 y]
      ring
    rw [hfun, integral_const_mul]
  have hmoment : ∫ y in s, ‖y‖ ^ 2 * Real.exp (-2 * c * y 0) ≤ c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3 := by
    have hsbox : s ⊆ {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c} := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy.1)
      exact ⟨hy.2, h1, h2⟩
    calc ∫ y in s, ‖y‖ ^ 2 * Real.exp (-2 * c * y 0)
        ≤ ∫ y in {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c},
            ‖y‖ ^ 2 * Real.exp (-2 * c * y 0) :=
          setIntegral_mono_set (integral_box_norm_sq_moment_le hc).1
            (ae_of_all _ fun y => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le)
            (Filter.Eventually.of_forall hsbox)
      _ ≤ c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3 := (integral_box_norm_sq_moment_le hc).2
  calc ∫ y in s, |(fderiv ℝ e.symm y).det| •
        (‖e.symm y - x₀‖ ^ 2 * ∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2)
      ≤ ∫ y in s, Cd * (((Cρ : ℝ) * ‖y‖) ^ 2
          * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2)) := hmono
    _ = Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
          * ∫ y in s, ‖y‖ ^ 2 * Real.exp (-2 * c * y 0) := hfac
    _ ≤ Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
          * (c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3) := by
        apply mul_le_mul_of_nonneg_left hmoment
        positivity
    _ = Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * ((M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
            * (c⁻¹ ^ 4 + 4 * c⁻¹ ^ 3)) := by ring
    _ ≤ Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (5 * (M * δp⁻¹ + 2 * M + 1) ^ 2 * c⁻¹) := by
        apply mul_le_mul_of_nonneg_left
          (packetExp_scale_bound M δp c hδp hc hM0 hc1) (by positivity)
    _ = (Cd * (Cρ : ℝ) ^ 2 * 3 * ‖a‖ ^ 2 * Ce' ^ 2 * 5
          * (M * δp⁻¹ + 2 * M + 1) ^ 2) * c⁻¹ := by ring

/-! ## 8. Склейка A3 для экспоненциального пакета

Экспоненциальный пакет `ξ_c(y) • a`, `ξ_c = packetCut δp c · exp(−c y₀)`,
рассматривается как элемент `H¹ Ω`; весовой момент переносится с классического
представителя `chartExt e ξ_c a` на этот элемент, а его интегрируемость и оценка
`O(c⁻¹)` берутся из `chartExtExp_weighted_grad_integral_le`. -/

/-- Экспоненциальный поперечный пакет как элемент `H¹ Ω`. -/
def u_c_exp (Ω : Set X) (hΩ : Domain Ω) (e : OpenPartialHomeomorph X X)
    (δp : ℝ) (a : V) (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδp : 0 < δp) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCutExp δp c) ⊆ e.target) : H1 Ω :=
  packetH1 Ω hΩ e (packetCutExp δp c) a he (packetCutExp_contDiff δp c)
    (packetCutExp_hasCompactSupport δp hδp hc) hsupp

/-- Первая компонента экспоненциального пакета совпадает почти всюду с
продолжением `chartExt`. -/
lemma u_c_exp_val_eq_chartExt (Ω : Set X) (hΩ : Domain Ω) (e : OpenPartialHomeomorph X X)
    (δp : ℝ) (a : V) (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδp : 0 < δp) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCutExp δp c) ⊆ e.target) :
    (u_c_exp Ω hΩ e δp a he hδp hc hsupp).val.1
      =ᵐ[volume.restrict Ω] chartExt e (packetCutExp δp c) a :=
  MemLp.coeFn_toLp (chartExt_memLp Ω hΩ e (packetCutExp δp c) a he
    (packetCutExp_contDiff δp c) (packetCutExp_hasCompactSupport δp hδp hc) hsupp)

/-- Координатные производные экспоненциального пакета совпадают почти всюду с
классическими производными `chartExt`. -/
lemma u_c_exp_coord_eq (Ω : Set X) (hΩ : Domain Ω) (e : OpenPartialHomeomorph X X)
    (δp : ℝ) (a : V) (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδp : 0 < δp) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCutExp δp c) ⊆ e.target) (i : Fin 3) :
    (fun x => (u_c_exp Ω hΩ e δp a he hδp hc hsupp).val.2 i x)
      =ᵐ[volume.restrict Ω] coordDeriv (chartExt e (packetCutExp δp c) a) i :=
  MemLp.coeFn_toLp (coordDeriv_chartExt_memLp Ω hΩ e (packetCutExp δp c) a he
    (packetCutExp_contDiff δp c) (packetCutExp_hasCompactSupport δp hδp hc) hsupp i)

/-- Весовой момент градиента экспоненциального пакета как элемента `H¹`
совпадает с интегралом по классическому представителю. -/
theorem u_c_exp_gradWeightSq_eq (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δp : ℝ) (a : V)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source)
    (hδp : 0 < δp) {c : ℝ} (hc : 0 < c)
    (hsupp : tsupport (packetCutExp δp c) ⊆ e.target) :
    gradWeightSq Ω x₀ (u_c_exp Ω hΩ e δp a he hδp hc hsupp)
      = ∫ x in Ω, ‖x - x₀‖ ^ 2 *
          ∑ i, ‖coordDeriv (chartExt e (packetCutExp δp c) a) i x‖ ^ 2 := by
  rw [gradWeightSq]
  apply integral_congr_ae
  filter_upwards [ae_all_iff.mpr
    (fun i => u_c_exp_coord_eq Ω hΩ e δp a he hδp hc hsupp i)] with x hx
  congr 1
  rw [gradSqAt]
  apply Finset.sum_congr rfl
  intro i _
  rw [hx i, norm_sq_eq_sum_mul]

/-- **A2 для экспоненциального пакета, `L²`-часть.** `∫_Ω ‖u_c_exp‖² = O(c⁻¹)`:
на `Ω` экспонента не превосходит единицы (там `y₀ > 0`), поэтому пакет
мажорируется обычным `packetCut`-пакетом, для которого оценка уже доказана. -/
theorem u_c_exp_norm_sq_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hΩiff : ∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0)) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), packetScale c < ε₀ / 2 →
      ∀ (hsupp : tsupport (packetCutExp δp c) ⊆ e.target),
      ∫ x in Ω, ‖(u_c_exp Ω hΩ e δp a he hδp hc hsupp).val.1 x‖ ^ 2 ≤ C * c⁻¹ := by
  obtain ⟨C, hC, hbound⟩ :=
    chartExt_norm_sq_integral_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm htarget a
  have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
  refine ⟨C, hC, ?_⟩
  intro c hc hε hsupp
  have hsupp_eq : tsupport (packetCutExp δp c) = tsupport (packetCut δp c) := by
    have hexp : Function.support (fun y : X => Real.exp (-c * y 0)) = Set.univ := by
      ext y
      simp [Real.exp_ne_zero]
    have h : Function.support (packetCutExp δp c) = Function.support (packetCut δp c) := by
      rw [show packetCutExp δp c = fun y => packetCut δp c y * Real.exp (-c * y 0) from rfl,
        Function.support_mul, hexp, Set.inter_univ]
    rw [tsupport, tsupport, h]
  have hsupp' : tsupport (packetCut δp c) ⊆ e.target := by
    rw [← hsupp_eq]
    exact hsupp
  rw [show ∫ x in Ω, ‖(u_c_exp Ω hΩ e δp a he hδp hc hsupp).val.1 x‖ ^ 2
      = ∫ x in Ω, ‖chartExt e (packetCutExp δp c) a x‖ ^ 2 from by
    apply integral_congr_ae
    filter_upwards [u_c_exp_val_eq_chartExt Ω hΩ e δp a he hδp hc hsupp] with x hx
    rw [hx]]
  refine le_trans ?_ (hbound c hc hε)
  have hmono : ∀ x ∈ Ω, ‖chartExt e (packetCutExp δp c) a x‖
      ≤ ‖chartExt e (packetCut δp c) a x‖ := by
    intro x hx
    by_cases hs : x ∈ e.source
    · simp only [chartExt, hs, ite_true]
      rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
      by_cases h0 : packetCut δp c (e x) = 0
      · have hz : packetCutExp δp c (e x) = 0 := by simp [packetCutExp, h0]
        simp [hz, h0]
      · have hmem : e x ∈ tsupport (packetCut δp c) :=
          subset_tsupport _ (by simpa [Function.mem_support] using h0)
        have hcyl : e x ∈ chartCylinder x₀ e δ ε₀ := by
          obtain ⟨b0, b1, b2⟩ := packetCut_tsupport_subset δp hδp hc hmem
          refine ⟨?_, ?_, ?_⟩
          · exact lt_of_lt_of_le b0 hδpδ.le
          · simp only [he0coord 1, sub_zero]
            linarith [b1, hε]
          · simp only [he0coord 2, sub_zero]
            linarith [b2, hε]
        have hy0 : 0 < (e x) 0 :=
          (hΩiff (e x) hcyl).mp (by rwa [e.left_inv hs])
        have hexp : Real.exp (-c * (e x) 0) ≤ 1 := by
          rw [Real.exp_le_one_iff]
          nlinarith
        have hχ0 : 0 ≤ packetCut δp c (e x) := packetCut_nonneg δp c _
        have hχ1 : |packetCut δp c (e x)| ≤ 1 := abs_packetCut_le_one _ _ _
        calc |packetCutExp δp c (e x)| * ‖a‖
            = |packetCut δp c (e x) * Real.exp (-c * (e x) 0)| * ‖a‖ := rfl
          _ = |packetCut δp c (e x)| * Real.exp (-c * (e x) 0) * ‖a‖ := by
              rw [abs_mul, abs_of_pos (Real.exp_pos _)]
          _ ≤ |packetCut δp c (e x)| * 1 * ‖a‖ := by gcongr
          _ = |packetCut δp c (e x)| * ‖a‖ := by ring
    · simp [chartExt, hs]
  have hcont1 : Continuous (chartExt e (packetCutExp δp c) a) :=
    (chartExt_contDiff e (packetCutExp δp c) a he (packetCutExp_contDiff δp c)
      (packetCutExp_hasCompactSupport δp hδp hc) hsupp).continuous
  have hcont2 : Continuous (chartExt e (packetCut δp c) a) :=
    (chartExt_contDiff e (packetCut δp c) a he (packetCut_contDiff δp c)
      (packetCut_hasCompactSupport δp hδp hc) hsupp').continuous
  have hcs1 : HasCompactSupport (chartExt e (packetCutExp δp c) a) :=
    chartExt_hasCompactSupport e (packetCutExp δp c) a
      (packetCutExp_hasCompactSupport δp hδp hc) hsupp
  have hcs2 : HasCompactSupport (chartExt e (packetCut δp c) a) :=
    chartExt_hasCompactSupport e (packetCut δp c) a
      (packetCut_hasCompactSupport δp hδp hc) hsupp'
  have hcs1' : HasCompactSupport (fun x => ‖chartExt e (packetCutExp δp c) a x‖ ^ 2) :=
    hcs1.mono fun x hx => by
      simp only [Function.mem_support, ne_eq] at hx ⊢
      intro h0
      exact hx (by simp [h0])
  have hcs2' : HasCompactSupport (fun x => ‖chartExt e (packetCut δp c) a x‖ ^ 2) :=
    hcs2.mono fun x hx => by
      simp only [Function.mem_support, ne_eq] at hx ⊢
      intro h0
      exact hx (by simp [h0])
  have hint1 : Integrable (fun x => ‖chartExt e (packetCutExp δp c) a x‖ ^ 2)
      (volume.restrict Ω) :=
    ((hcont1.norm.pow 2).integrable_of_hasCompactSupport hcs1').integrableOn
  have hint2 : Integrable (fun x => ‖chartExt e (packetCut δp c) a x‖ ^ 2)
      (volume.restrict Ω) :=
    ((hcont2.norm.pow 2).integrable_of_hasCompactSupport hcs2').integrableOn
  apply integral_mono_ae hint1 hint2
  filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
  exact pow_le_pow_left₀ (norm_nonneg _) (hmono x hx) 2

/-- Момент экспоненты по полуцилиндру: `∫_{y₀>0, |y₁|,|y₂|<ε} e^{−2c y₀}
= 2/c²` при `ε = packetScale c`, вместе с интегрируемостью. -/
private lemma integral_box_exp_moment_le {c : ℝ} (hc : 0 < c) :
    IntegrableOn (fun y : X => Real.exp (-2 * c * y 0))
        {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c}
      ∧ ∫ y in {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c},
          Real.exp (-2 * c * y 0) = 2 / c ^ 2 := by
  have hε : 0 < packetScale c := packetScale_pos hc
  have hε2 : packetScale c ^ 2 = c⁻¹ := packetScale_sq hc
  set ε := packetScale c with hεdef
  have hI2 : IntegrableOn (fun t : ℝ => Real.exp (-2 * c * t)) (Set.Ioi 0) := by
    have h := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := 0) (b := 2 * c)
      (by norm_num) one_pos (by positivity)
    refine h.congr_fun ?_ measurableSet_Ioi
    intro t ht
    show t ^ 0 * Real.exp (-(2 * c) * t ^ 1) = Real.exp (-2 * c * t)
    rw [Real.rpow_one, Real.rpow_zero, one_mul]
    norm_num
  have hG0int : Integrable ((Set.Ioi (0 : ℝ)).indicator
      (fun t => Real.exp (-2 * c * t))) volume :=
    (integrable_indicator_iff measurableSet_Ioi).mpr hI2
  have hG1int : Integrable ((Set.Ioo (-ε) ε).indicator (fun _ => (1 : ℝ))) volume := by
    rw [integrable_indicator_iff measurableSet_Ioo]
    exact integrableOn_const (by rw [Real.volume_Ioo]; exact ENNReal.ofReal_ne_top)
  let G : Fin 3 → ℝ → ℝ :=
    ![fun t => (Set.Ioi (0 : ℝ)).indicator (fun t => Real.exp (-2 * c * t)) t,
      fun t => (Set.Ioo (-ε) ε).indicator (fun _ => (1 : ℝ)) t,
      fun t => (Set.Ioo (-ε) ε).indicator (fun _ => (1 : ℝ)) t]
  have hGint : ∀ i, Integrable (G i) volume := by
    intro i
    fin_cases i
    · simpa [G] using hG0int
    · simpa [G] using hG1int
    · simpa [G] using hG1int
  have hpint : Integrable (fun t : Fin 3 → ℝ => ∏ i, G i (t i)) volume :=
    Integrable.fintype_prod hGint
  let eL : X ≃L[ℝ] (Fin 3 → ℝ) := EuclideanSpace.equiv (Fin 3) ℝ
  have hmap : MeasurePreserving eL volume volume := by
    simpa only [eL, EuclideanSpace.equiv, PiLp.coe_continuousLinearEquiv] using
      (PiLp.volume_preserving_ofLp (ι := Fin 3))
  have hcoord : ∀ (y : X) (i : Fin 3), eL y i = y i := fun y i => rfl
  have hpint' : Integrable ((fun t : Fin 3 → ℝ => ∏ i, G i (t i)) ∘ eL) volume :=
    hmap.integrable_comp_of_integrable hpint
  have hfun : ((fun t : Fin 3 → ℝ => ∏ i, G i (t i)) ∘ eL)
      = fun y : X => G 0 (y 0) * G 1 (y 1) * G 2 (y 2) := by
    funext y
    rw [Function.comp_apply, Fin.prod_univ_three]
    simp only [hcoord]
  rw [hfun] at hpint'
  have hbox_meas : MeasurableSet {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε} := by
    have hm0 : MeasurableSet {y : X | (0:ℝ) < y 0} :=
      (isOpen_lt continuous_const (continuous_coord 0)).measurableSet
    have hm1 : MeasurableSet {y : X | |y 1| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_coord 1)) continuous_const).measurableSet
    have hm2 : MeasurableSet {y : X | |y 2| < ε} :=
      (isOpen_lt (continuous_abs.comp (continuous_coord 2)) continuous_const).measurableSet
    exact hm0.inter (hm1.inter hm2)
  have heq : ∀ y : X, {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => Real.exp (-2 * c * y 0)) y
      = G 0 (y 0) * G 1 (y 1) * G 2 (y 2) := by
    intro y
    by_cases hy : y ∈ {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}
    · rw [Set.indicator_of_mem hy]
      obtain ⟨h0, h1, h2⟩ := hy
      have h1' : y 1 ∈ Set.Ioo (-ε) ε := by rw [Set.mem_Ioo]; exact abs_lt.mp h1
      have h2' : y 2 ∈ Set.Ioo (-ε) ε := by rw [Set.mem_Ioo]; exact abs_lt.mp h2
      have hG0 : G 0 (y 0) = Real.exp (-2 * c * y 0) := by
        simp only [G, Fin.isValue, Matrix.cons_val_zero,
          Set.indicator_of_mem (show y 0 ∈ Set.Ioi (0:ℝ) from h0)]
      have hG1 : G 1 (y 1) = 1 := by
        change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 1) = 1
        rw [Set.indicator_of_mem h1']
      have hG2 : G 2 (y 2) = 1 := by
        change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 2) = 1
        rw [Set.indicator_of_mem h2']
      rw [hG0, hG1, hG2, mul_one, mul_one]
    · rw [Set.indicator_of_notMem hy]
      by_cases h0 : 0 < y 0
      · by_cases h1 : |y 1| < ε
        · have h2 : ¬ |y 2| < ε := fun h2 => hy ⟨h0, h1, h2⟩
          have hz2 : G 2 (y 2) = 0 := by
            change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 2) = 0
            exact Set.indicator_of_notMem (by rw [Set.mem_Ioo]; exact fun h => h2 (abs_lt.mpr h)) _
          rw [hz2]
          simp
        · have hz1 : G 1 (y 1) = 0 := by
            change (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 1) = 0
            exact Set.indicator_of_notMem (by rw [Set.mem_Ioo]; exact fun h => h1 (abs_lt.mpr h)) _
          rw [hz1]
          simp
      · have hz0 : G 0 (y 0) = 0 := by
          change (Set.Ioi (0:ℝ)).indicator (fun t => Real.exp (-2 * c * t)) (y 0) = 0
          exact Set.indicator_of_notMem (show y 0 ∉ Set.Ioi (0:ℝ) from h0) _
        rw [hz0]
        simp
  have hcontf : Continuous fun y : X => Real.exp (-2 * c * y 0) :=
    Real.continuous_exp.comp (continuous_const.mul (continuous_coord 0))
  have hmeas_lhs : AEStronglyMeasurable
      (fun y : X => {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => Real.exp (-2 * c * y 0)) y) volume :=
    (hcontf.measurable.indicator hbox_meas).aestronglyMeasurable
  have hint_lhs : Integrable (fun y : X =>
      {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => Real.exp (-2 * c * y 0)) y) volume := by
    refine hpint'.mono' hmeas_lhs ?_
    filter_upwards with y
    rw [Real.norm_eq_abs]
    have h1 : 0 ≤ {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
        (fun y => Real.exp (-2 * c * y 0)) y :=
      Set.indicator_nonneg (fun _ _ => (Real.exp_pos _).le) _
    have h2 : 0 ≤ G 0 (y 0) * G 1 (y 1) * G 2 (y 2) := by
      obtain ⟨hg0, hg1, hg2⟩ : 0 ≤ G 0 (y 0) ∧ 0 ≤ G 1 (y 1) ∧ 0 ≤ G 2 (y 2) := by
        refine ⟨?_, ?_, ?_⟩
        · change 0 ≤ (Set.Ioi (0:ℝ)).indicator (fun t => Real.exp (-2 * c * t)) (y 0)
          exact Set.indicator_nonneg (fun _ _ => (Real.exp_pos _).le) _
        · change 0 ≤ (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 1)
          exact Set.indicator_nonneg (fun _ _ => by norm_num) _
        · change 0 ≤ (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) (y 2)
          exact Set.indicator_nonneg (fun _ _ => by norm_num) _
      exact mul_nonneg (mul_nonneg hg0 hg1) hg2
    rw [abs_of_nonneg h1]
    exact (heq y).le
  refine ⟨(integrable_indicator_iff hbox_meas).mp hint_lhs, ?_⟩
  calc ∫ y in {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}, Real.exp (-2 * c * y 0)
      = ∫ y, {y : X | 0 < y 0 ∧ |y 1| < ε ∧ |y 2| < ε}.indicator
          (fun y => Real.exp (-2 * c * y 0)) y := (integral_indicator hbox_meas).symm
    _ = ∫ y : X, G 0 (y 0) * G 1 (y 1) * G 2 (y 2) :=
        integral_congr_ae (Filter.Eventually.of_forall heq)
    _ = ∫ t : Fin 3 → ℝ, ∏ i, G i (t i) := by
        rw [← hmap.integral_comp eL.toHomeomorph.measurableEmbedding
          (fun t : Fin 3 → ℝ => ∏ i, G i (t i))]
        apply integral_congr_ae
        filter_upwards with y
        rw [Fin.prod_univ_three]
        simp only [hcoord]
    _ = ∏ i, ∫ x, G i x := integral_fintype_prod_volume_eq_prod (ι := Fin 3) G
    _ = (∫ t in Set.Ioi (0:ℝ), Real.exp (-2 * c * t))
          * (∫ t in Set.Ioo (-ε) ε, (1:ℝ)) * (∫ t in Set.Ioo (-ε) ε, (1:ℝ)) := by
        have hGI0 : ∫ x, G 0 x
            = ∫ t in Set.Ioi (0:ℝ), Real.exp (-2 * c * t) := by
          change ∫ t, (Set.Ioi (0:ℝ)).indicator (fun t => Real.exp (-2 * c * t)) t = _
          rw [integral_indicator measurableSet_Ioi]
        have hGI1 : ∫ x, G 1 x = ∫ t in Set.Ioo (-ε) ε, (1:ℝ) := by
          change ∫ t, (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) t = _
          rw [integral_indicator measurableSet_Ioo]
        have hGI2 : ∫ x, G 2 x = ∫ t in Set.Ioo (-ε) ε, (1:ℝ) := by
          change ∫ t, (Set.Ioo (-ε) ε).indicator (fun _ => (1:ℝ)) t = _
          rw [integral_indicator measurableSet_Ioo]
        rw [Fin.prod_univ_three, hGI0, hGI1, hGI2]
    _ = 2 / c ^ 2 := by
        have h1 : ∫ t in Set.Ioo (-ε) ε, (1:ℝ) = 2 * ε := by
          rw [MeasureTheory.integral_const, smul_eq_mul, mul_one, measureReal_def,
            Measure.restrict_apply_univ, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith)]
          ring
        rw [integral_exp_neg_two_mul_Ioi c hc, h1]
        calc 1 / (2 * c) * (2 * ε) * (2 * ε)
            = 2 * ε ^ 2 / c := by field_simp
          _ = 2 / c ^ 2 := by rw [hε2]; field_simp

set_option maxHeartbeats 1200000 in -- оценка градиента требует раскрытия якобиана
/-- **A2 для экспоненциального пакета, градиент.** `gradNormSq Ω u_c_exp = O(1)`:
нормальная производная даёт `c² e^{−2c y₀}` с интегралом `O(1)`, касательные
слагаемые --- `O(c⁻¹)`. Это истинная `H¹`-полунорма пакета. -/
theorem u_c_exp_gradNormSq_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hΩiff : ∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0))
    (hx₀src : x₀ ∈ e.source) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), 1 ≤ c → packetScale c < ε₀ / 2 →
      ∀ (hsupp : tsupport (packetCutExp δp c) ⊆ e.target),
      gradNormSq Ω (u_c_exp Ω hΩ e δp a he hδp hc hsupp) ≤ C := by
  obtain ⟨M, hM0, hM⟩ := exists_bound_deriv_packetBump
  have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
  let K : Set X := {y : X | |y 0| ≤ δp ∧ |y 1| ≤ ε₀ / 2 ∧ |y 2| ≤ ε₀ / 2}
  have hK_closed : IsClosed K := by
    have h0 : IsClosed {y : X | |y 0| ≤ δp} :=
      isClosed_le (continuous_coord 0).abs continuous_const
    have h1 : IsClosed {y : X | |y 1| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 1).abs continuous_const
    have h2 : IsClosed {y : X | |y 2| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 2).abs continuous_const
    have hK_eq : K = {y : X | |y 0| ≤ δp} ∩ {y : X | |y 1| ≤ ε₀ / 2} ∩
        {y : X | |y 2| ≤ ε₀ / 2} := by
      ext y; simp [K, and_assoc]
    rw [hK_eq]
    exact (h0.inter h1).inter h2
  have hK_bound : IsCompact K := by
    have hsub : K ⊆ Metric.closedBall (0 : X) (δp + ε₀ / 2 + ε₀ / 2) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := hy
      rw [Metric.mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
        rw [PiLp.norm_eq_of_L2]
        have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
          Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
        calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
              Real.sqrt_le_sqrt hsq
          _ = ∑ i : Fin 3, ‖y i‖ :=
              Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
      rw [Fin.sum_univ_three] at hnorm
      have b0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact h0
      have b1 : ‖y 1‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h1
      have b2 : ‖y 2‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h2
      linarith
    exact (isCompact_closedBall (0 : X) _).of_isClosed_subset hK_closed hsub
  have hK_sub : K ⊆ chartCylinder x₀ e δ ε₀ := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    refine ⟨lt_of_le_of_lt h0 hδpδ, ?_, ?_⟩
    · rw [he0coord 1, sub_zero]; linarith
    · rw [he0coord 2, sub_zero]; linarith
  have hcyl_open : IsOpen (chartCylinder x₀ e δ ε₀) := isOpen_chartCylinder x₀ e δ ε₀
  have hdet_cont : ContinuousOn (fun y : X => (fderiv ℝ e.symm y).det)
      (chartCylinder x₀ e δ ε₀) := by
    have hfd := hsymm.continuousOn_fderiv_of_isOpen hcyl_open (by simp)
    exact ContinuousLinearMap.continuous_det.comp_continuousOn hfd
  obtain ⟨Cdet, hCdet⟩ := hK_bound.exists_bound_of_continuousOn (hdet_cont.mono hK_sub)
  let Cd : ℝ := max Cdet 0
  have hCd0 : 0 ≤ Cd := le_max_right _ _
  have hCd : ∀ y ∈ K, |(fderiv ℝ e.symm y).det| ≤ Cd := by
    intro y hy
    have h := hCdet y hy
    rw [Real.norm_eq_abs] at h
    exact h.trans (le_max_left _ _)
  have hfde_cont : ContinuousOn (fun x => fderiv ℝ e x) e.source :=
    he.continuousOn_fderiv_of_isOpen e.open_source (by simp)
  have hKimgK : e.symm '' K ⊆ e.source := by
    rintro x ⟨y, hy, rfl⟩
    exact e.map_target (htarget (hK_sub hy))
  have hKimgK_compact : IsCompact (e.symm '' K) :=
    hK_bound.image_of_continuousOn (hsymm.continuousOn.mono hK_sub)
  obtain ⟨Ce, hCe⟩ := hKimgK_compact.exists_bound_of_continuousOn (hfde_cont.mono hKimgK)
  let Ce' : ℝ := max Ce 0
  have hCe'0 : 0 ≤ Ce' := le_max_right _ _
  have hCe' : ∀ x ∈ e.symm '' K, ‖fderiv ℝ e x‖ ≤ Ce' := fun x hx =>
    (hCe x hx).trans (le_max_left _ _)
  refine ⟨Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2 * 2 * (M * δp⁻¹ + 2 * M + 1) ^ 2, by positivity, ?_⟩
  intro c hc hc1 hε hsupp
  have hεpos : 0 < packetScale c := packetScale_pos hc
  set ξ : X → ℝ := packetCutExp δp c with hξdef
  have hξcs : HasCompactSupport ξ := packetCutExp_hasCompactSupport δp hδp hc
  have hts_sub : tsupport ξ ⊆ tsupport (packetCut δp c) :=
    closure_minimal (fun y hy => subset_tsupport _
      (Function.support_mul_subset_left (packetCut δp c)
        (fun y => Real.exp (-c * y 0)) hy)) (isClosed_tsupport _)
  have hs_sub : tsupport ξ ⊆ K := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy)
    exact ⟨h0.le, h1.le.trans hε.le, h2.le.trans hε.le⟩
  have hs_cyl : tsupport ξ ⊆ chartCylinder x₀ e δ ε₀ := fun y hy => hK_sub (hs_sub hy)
  have hsupp' : tsupport ξ ⊆ e.target := fun y hy => htarget (hs_cyl hy)
  have hts_image : tsupport (chartExt e ξ a) ⊆ e.symm '' tsupport ξ := by
    have hsupp_image : Function.support (chartExt e ξ a) ⊆
        e.symm '' Function.support ξ := by
      intro x hx
      simp only [Function.mem_support] at hx
      by_cases hs : x ∈ e.source
      · have hene : ξ (e x) ≠ 0 := by
          intro h0
          exact hx (by simp [chartExt, hs, h0])
        exact ⟨e x, by simpa [Function.mem_support] using hene, e.left_inv hs⟩
      · exact absurd hx (by simp [chartExt, hs])
    exact closure_minimal (hsupp_image.trans (Set.image_mono (subset_tsupport _)))
      ((hξcs.image_of_continuousOn (e.continuousOn_symm.mono hsupp')).isClosed)
  set s : Set X := tsupport ξ ∩ {y : X | 0 < y 0} with hsdef
  have hs_meas : MeasurableSet s :=
    (isClosed_tsupport _).measurableSet.inter
      (isOpen_lt continuous_const (continuous_coord 0)).measurableSet
  have hs_subK : s ⊆ K := fun y hy => hs_sub hy.1
  have hs_cyl' : s ⊆ chartCylinder x₀ e δ ε₀ := fun y hy => hs_cyl hy.1
  have himage : e.symm '' s = Ω ∩ e.symm '' tsupport ξ := by
    apply Set.Subset.antisymm
    · rintro x ⟨y, ⟨hy, hy0⟩, rfl⟩
      exact ⟨(hΩiff y (hs_cyl' ⟨hy, hy0⟩)).mpr hy0, ⟨y, hy, rfl⟩⟩
    · rintro x ⟨hxΩ, y, hy, rfl⟩
      exact ⟨y, ⟨hy, (hΩiff y (hs_cyl hy)).mp hxΩ⟩, rfl⟩
  have hf' : ∀ y ∈ s, HasFDerivWithinAt e.symm (fderiv ℝ e.symm y) s y := by
    intro y hy
    have hd : DifferentiableAt ℝ e.symm y :=
      (hsymm.contDiffAt (hcyl_open.mem_nhds (hs_cyl' hy))).differentiableAt (by simp)
    exact hd.hasFDerivAt.hasFDerivWithinAt
  have hinj : InjOn e.symm s := by
    intro y1 hy1 y2 hy2 heq
    have h1 : y1 ∈ e.target := hsupp' hy1.1
    have h2 : y2 ∈ e.target := hsupp' hy2.1
    calc y1 = e (e.symm y1) := (e.right_inv h1).symm
      _ = e (e.symm y2) := by rw [heq]
      _ = y2 := e.right_inv h2
  have hchange := integral_image_eq_integral_abs_det_fderiv_smul (μ := volume)
    (f := e.symm) (f' := fun y => fderiv ℝ e.symm y) (s := s)
    (g := fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2)
    hs_meas hf' hinj
  have hA_meas : MeasurableSet (e.symm '' tsupport ξ) :=
    (hξcs.image_of_continuousOn (e.continuousOn_symm.mono hsupp')).measurableSet
  have hF_eq : ∫ x in Ω, ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2
      = ∫ x in Ω ∩ e.symm '' tsupport ξ,
          ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 := by
    have hfun : Ω.indicator (fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2)
        = (Ω ∩ e.symm '' tsupport ξ).indicator
          (fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) := by
      funext x
      by_cases hx : x ∈ Ω
      · by_cases hxA : x ∈ e.symm '' tsupport ξ
        · simp [hx, hxA]
        · have hxt : x ∉ tsupport (chartExt e ξ a) := fun h => hxA (hts_image h)
          have hz : ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 = 0 := by
            apply Finset.sum_eq_zero
            intro i _
            rw [coordDeriv_eq_zero_of_not_mem_tsupport hxt i]
            simp
          simp [hx, hxA, hz]
      · simp [hx]
    calc ∫ x in Ω, ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2
        = ∫ x, Ω.indicator (fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) x :=
          (integral_indicator hΩ.1.measurableSet).symm
      _ = ∫ x, (Ω ∩ e.symm '' tsupport ξ).indicator
            (fun x => ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2) x := by rw [hfun]
      _ = ∫ x in Ω ∩ e.symm '' tsupport ξ,
            ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 :=
          integral_indicator (hΩ.1.measurableSet.inter hA_meas)
  have hgrad_eq : gradNormSq Ω (u_c_exp Ω hΩ e δp a he hδp hc hsupp)
      = ∫ x in Ω, ∑ i, ‖coordDeriv (chartExt e ξ a) i x‖ ^ 2 := by
    rw [gradNormSq]
    apply integral_congr_ae
    filter_upwards [ae_all_iff.mpr
      (fun i => u_c_exp_coord_eq Ω hΩ e δp a he hδp hc hsupp i)] with x hx
    apply Finset.sum_congr rfl
    intro i _
    rw [hx i, norm_sq_eq_sum_mul]
  rw [hgrad_eq, hF_eq, ← himage, hchange]
  have hmono : ∫ y in s, |(fderiv ℝ e.symm y).det| •
        (∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2)
      ≤ ∫ y in s, Cd * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2) := by
    apply setIntegral_mono_of_nonneg
    · intro y hy
      rw [smul_eq_mul]
      exact mul_nonneg (abs_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    · intro y hy
      rw [smul_eq_mul]
      have hyK : y ∈ K := hs_subK hy
      have hd := hCd y hyK
      have hsum := sum_coordDeriv_chartExtExp_sq_le e δp c hδp hc a M Ce' hM0 hM he
        (e.map_target (hsupp' hy.1)) (hCe' _ ⟨y, hyK, rfl⟩)
      rw [e.right_inv (hsupp' hy.1)] at hsum
      exact mul_le_mul hd hsum (by positivity) hCd0
    · have hsbox : s ⊆ {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧
          |y 2| < packetScale c} := by
        intro y hy
        obtain ⟨hy1, hy2⟩ := hy
        obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy1)
        exact ⟨hy2, h1, h2⟩
      have hEq : (fun y : X => Cd * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2))
          = fun y : X => (Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2
              * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2)
            * Real.exp (-2 * c * y 0) := by
        funext y
        have hexp2 : Real.exp (-c * y 0) ^ 2 = Real.exp (-2 * c * y 0) := by
          rw [sq, ← Real.exp_add]; congr 1; ring
        rw [mul_pow, mul_pow, hexp2]
        ring
      rw [hEq]
      exact ((integral_box_exp_moment_le hc).1.mono_set hsbox).const_mul _
  have hfac : ∫ y in s, Cd * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2)
      = Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
          * ∫ y in s, Real.exp (-2 * c * y 0) := by
    have hfun : (fun y : X => Cd * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2))
        = fun y : X => (Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2
            * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2)
          * Real.exp (-2 * c * y 0) := by
      funext y
      have hexp2 : Real.exp (-c * y 0) ^ 2 = Real.exp (-2 * c * y 0) := by
        rw [sq, ← Real.exp_add]; congr 1; ring
      rw [mul_pow, mul_pow, hexp2]
      ring
    rw [hfun, integral_const_mul]
  have hmoment : ∫ y in s, Real.exp (-2 * c * y 0) ≤ 2 / c ^ 2 := by
    have hsbox : s ⊆ {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧
        |y 2| < packetScale c} := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy.1)
      exact ⟨hy.2, h1, h2⟩
    calc ∫ y in s, Real.exp (-2 * c * y 0)
        ≤ ∫ y in {y : X | 0 < y 0 ∧ |y 1| < packetScale c ∧ |y 2| < packetScale c},
            Real.exp (-2 * c * y 0) :=
          setIntegral_mono_set (integral_box_exp_moment_le hc).1
            (ae_of_all _ fun y => (Real.exp_pos _).le)
            (Filter.Eventually.of_forall hsbox)
      _ = 2 / c ^ 2 := (integral_box_exp_moment_le hc).2
  calc ∫ y in s, |(fderiv ℝ e.symm y).det| •
        (∑ i, ‖coordDeriv (chartExt e ξ a) i (e.symm y)‖ ^ 2)
      ≤ ∫ y in s, Cd * (3 * ‖a‖ ^ 2 * (Real.exp (-c * y 0)
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) * Ce') ^ 2) := hmono
    _ = Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
          * ∫ y in s, Real.exp (-2 * c * y 0) := hfac
    _ ≤ Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2
          * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2 * (2 / c ^ 2) := by
        apply mul_le_mul_of_nonneg_left hmoment
        positivity
    _ ≤ Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2 * 2 * (M * δp⁻¹ + 2 * M + 1) ^ 2 := by
        have hεinv : (packetScale c)⁻¹ = c * packetScale c := by
          have h1 : packetScale c * (c * packetScale c) = 1 := by
            rw [← mul_assoc, mul_comm (packetScale c) c, mul_assoc, ← sq, packetScale_sq hc,
              mul_inv_cancel₀ hc.ne']
          exact inv_eq_of_mul_eq_one_right h1
        have hε_le : packetScale c ≤ 1 := by
          rw [packetScale]
          exact Real.rpow_le_one_of_one_le_of_nonpos hc1 (by norm_num)
        have hδinv : δp⁻¹ ≤ c * δp⁻¹ := by
          have h0 : 0 ≤ δp⁻¹ := inv_nonneg.mpr hδp.le
          nlinarith [hc1]
        have hfac2 : M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c
            ≤ (M * δp⁻¹ + 2 * M + 1) * c := by
          rw [hεinv]
          have h3 : M * (δp⁻¹ + 2 * (c * packetScale c)) + c
              ≤ M * (c * δp⁻¹ + 2 * c) + c := by
            apply add_le_add_left
            apply mul_le_mul_of_nonneg_left _ hM0
            have h4 : c * packetScale c ≤ c * 1 := mul_le_mul_of_nonneg_left hε_le hc.le
            linarith
          calc M * (δp⁻¹ + 2 * (c * packetScale c)) + c
              ≤ M * (c * δp⁻¹ + 2 * c) + c := h3
            _ = (M * δp⁻¹ + 2 * M + 1) * c := by ring
        have hS0 : 0 ≤ M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c := by positivity
        have hsq : (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2
            ≤ (M * δp⁻¹ + 2 * M + 1) ^ 2 * c ^ 2 := by
          have h := pow_le_pow_left₀ hS0 hfac2 2
          rwa [mul_pow] at h
        have hc2 : 0 < c ^ 2 := by positivity
        calc Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2
              * (M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2 * (2 / c ^ 2)
            = (Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2 * 2)
                * ((M * (δp⁻¹ + 2 * (packetScale c)⁻¹) + c) ^ 2 / c ^ 2) := by ring
          _ ≤ (Cd * 3 * ‖a‖ ^ 2 * Ce' ^ 2 * 2) * (M * δp⁻¹ + 2 * M + 1) ^ 2 := by
              apply mul_le_mul_of_nonneg_left _ (by positivity)
              rw [div_le_iff₀ hc2]
              exact hsq

set_option maxHeartbeats 1200000 in -- перенос весового момента на элемент H¹
/-- **A3 для экспоненциального пакета, склейка.** При `c ≥ 1` весовой момент
градиента элемента `u_c_exp` интегрируем и есть `O(c⁻¹)` (без внешней гипотезы
о поправке). -/
theorem u_c_exp_weighted_grad_integral_le (Ω : Set X) (hΩ : Domain Ω) {x₀ : X}
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hΩiff : ∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0))
    (hx₀src : x₀ ∈ e.source) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), 1 ≤ c → packetScale c < ε₀ / 2 →
      ∀ (hsupp : tsupport (packetCutExp δp c) ⊆ e.target),
      Integrable (fun x => ‖x - x₀‖ ^ 2 *
          gradSqAt (u_c_exp Ω hΩ e δp a he hδp hc hsupp) x) (volume.restrict Ω)
        ∧ ∫ x in Ω, ‖x - x₀‖ ^ 2 *
            gradSqAt (u_c_exp Ω hΩ e δp a he hδp hc hsupp) x ≤ C * c⁻¹ := by
  obtain ⟨C, hC, hbound⟩ :=
    chartExtExp_weighted_grad_integral_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm
      htarget hΩiff hx₀src a
  -- компактный прямоугольник, содержащий носитель срезки
  let K : Set X := {y : X | |y 0| ≤ δp ∧ |y 1| ≤ ε₀ / 2 ∧ |y 2| ≤ ε₀ / 2}
  have hK_closed : IsClosed K := by
    have h0 : IsClosed {y : X | |y 0| ≤ δp} :=
      isClosed_le (continuous_coord 0).abs continuous_const
    have h1 : IsClosed {y : X | |y 1| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 1).abs continuous_const
    have h2 : IsClosed {y : X | |y 2| ≤ ε₀ / 2} :=
      isClosed_le (continuous_coord 2).abs continuous_const
    have hK_eq : K = {y : X | |y 0| ≤ δp} ∩ {y : X | |y 1| ≤ ε₀ / 2} ∩
        {y : X | |y 2| ≤ ε₀ / 2} := by
      ext y; simp [K, and_assoc]
    rw [hK_eq]
    exact (h0.inter h1).inter h2
  have hK_bound : IsCompact K := by
    have hsub : K ⊆ Metric.closedBall (0 : X) (δp + ε₀ / 2 + ε₀ / 2) := by
      intro y hy
      obtain ⟨h0, h1, h2⟩ := hy
      rw [Metric.mem_closedBall, dist_zero_right]
      have hnorm : ‖y‖ ≤ ∑ i : Fin 3, ‖y i‖ := by
        rw [PiLp.norm_eq_of_L2]
        have hsq : ∑ i : Fin 3, ‖y i‖ ^ 2 ≤ (∑ i : Fin 3, ‖y i‖) ^ 2 :=
          Finset.sum_sq_le_sq_sum_of_nonneg (fun i _ => norm_nonneg _)
        calc Real.sqrt (∑ i : Fin 3, ‖y i‖ ^ 2) ≤ Real.sqrt ((∑ i : Fin 3, ‖y i‖) ^ 2) :=
              Real.sqrt_le_sqrt hsq
          _ = ∑ i : Fin 3, ‖y i‖ :=
              Real.sqrt_sq (Finset.sum_nonneg (fun i _ => norm_nonneg _))
      rw [Fin.sum_univ_three] at hnorm
      have b0 : ‖y 0‖ ≤ δp := by rw [Real.norm_eq_abs]; exact h0
      have b1 : ‖y 1‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h1
      have b2 : ‖y 2‖ ≤ ε₀ / 2 := by rw [Real.norm_eq_abs]; exact h2
      linarith
    exact (isCompact_closedBall (0 : X) _).of_isClosed_subset hK_closed hsub
  have hK_sub : K ⊆ chartCylinder x₀ e δ ε₀ := by
    intro y hy
    obtain ⟨h0, h1, h2⟩ := hy
    have he0coord : ∀ i : Fin 3, (e x₀) i = 0 := fun i => by rw [he0]; simp
    refine ⟨lt_of_le_of_lt h0 hδpδ, ?_, ?_⟩
    · rw [he0coord 1, sub_zero]; linarith
    · rw [he0coord 2, sub_zero]; linarith
  have hKimg_compact : IsCompact (e.symm '' K) :=
    hK_bound.image_of_continuousOn
      (hsymm.continuousOn.mono hK_sub)
  obtain ⟨R, hR⟩ := hKimg_compact.exists_bound_of_continuousOn
    ((continuous_id.sub continuous_const).norm.continuousOn)
  let R' : ℝ := max R 0
  have hR'0 : 0 ≤ R' := le_max_right _ _
  have hR' : ∀ x ∈ e.symm '' K, ‖x - x₀‖ ≤ R' := fun x hx => by
    have h := hR x hx
    rw [Real.norm_eq_abs, abs_of_nonneg (norm_nonneg _)] at h
    exact h.trans (le_max_left _ _)
  refine ⟨C, hC, ?_⟩
  intro c hc hc1 hε hsupp
  set w : H1 Ω := u_c_exp Ω hΩ e δp a he hδp hc hsupp with hw
  have hts_image : tsupport (chartExt e (packetCutExp δp c) a) ⊆ e.symm '' K := by
    have hsupp_image : Function.support (chartExt e (packetCutExp δp c) a) ⊆
        e.symm '' Function.support (packetCutExp δp c) := by
      intro x hx
      simp only [Function.mem_support] at hx
      by_cases hs : x ∈ e.source
      · have hene : packetCutExp δp c (e x) ≠ 0 := by
          intro h0
          exact hx (by simp [chartExt, hs, h0])
        exact ⟨e x, by simpa [Function.mem_support] using hene, e.left_inv hs⟩
      · exact absurd hx (by simp [chartExt, hs])
    have hcs : HasCompactSupport (packetCutExp δp c) :=
      packetCutExp_hasCompactSupport δp hδp hc
    have htsub : tsupport (chartExt e (packetCutExp δp c) a) ⊆
        e.symm '' tsupport (packetCutExp δp c) :=
      closure_minimal (hsupp_image.trans (Set.image_mono (subset_tsupport _)))
        ((hcs.image_of_continuousOn (e.continuousOn_symm.mono hsupp)).isClosed)
    refine htsub.trans ?_
    rintro _ ⟨y, hy, rfl⟩
    have hts_sub : tsupport (packetCutExp δp c) ⊆ tsupport (packetCut δp c) :=
      closure_minimal (fun z hz => subset_tsupport _
        (Function.support_mul_subset_left (packetCut δp c)
          (fun z => Real.exp (-c * z 0)) hz)) (isClosed_tsupport _)
    obtain ⟨h0, h1, h2⟩ := packetCut_tsupport_subset δp hδp hc (hts_sub hy)
    exact ⟨y, ⟨h0.le, h1.le.trans hε.le, h2.le.trans hε.le⟩, rfl⟩
  have hg_meas : AEStronglyMeasurable (fun x => gradSqAt w x) (volume.restrict Ω) := by
    have h : AEMeasurable (fun x => gradSqAt w x) (volume.restrict Ω) := by
      unfold gradSqAt
      exact Finset.aemeasurable_fun_sum Finset.univ fun i _ =>
        Finset.aemeasurable_fun_sum Finset.univ fun k _ =>
          (memLp_component Ω w i k).aestronglyMeasurable.aemeasurable.mul
            (memLp_component Ω w i k).aestronglyMeasurable.aemeasurable
    exact h.aestronglyMeasurable
  have hpt : ∀ᵐ x ∂(volume.restrict Ω),
      ‖x - x₀‖ ^ 2 * gradSqAt w x ≤ R' ^ 2 * gradSqAt w x := by
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet,
      ae_all_iff.mpr (fun i => u_c_exp_coord_eq Ω hΩ e δp a he hδp hc hsupp i)]
      with x hx hxco
    have hg0 : 0 ≤ gradSqAt w x := gradSqAt_nonneg w x
    by_cases hxt : x ∈ tsupport (chartExt e (packetCutExp δp c) a)
    · exact mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ (norm_nonneg _) (hR' x (hts_image hxt)) 2) hg0
    · have hgrad0 : gradSqAt w x = 0 := by
        rw [gradSqAt]
        apply Finset.sum_eq_zero
        intro i _
        have h1 : coordDeriv (chartExt e (packetCutExp δp c) a) i x = 0 :=
          coordDeriv_eq_zero_of_not_mem_tsupport hxt i
        rw [hxco i, h1]
        simp
      rw [hgrad0, mul_zero, mul_zero]
  have hint : Integrable (fun x => ‖x - x₀‖ ^ 2 * gradSqAt w x) (volume.restrict Ω) := by
    refine ((integrable_grad_sq Ω w).const_mul (R' ^ 2)).mono' ?_ ?_
    · exact ((continuous_id.sub continuous_const).norm.pow 2).aestronglyMeasurable.mul hg_meas
    · filter_upwards [hpt] with x hx
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (gradSqAt_nonneg _ _))]
      exact hx
  refine ⟨hint, ?_⟩
  have heq : ∫ x in Ω, ‖x - x₀‖ ^ 2 * gradSqAt w x
      = ∫ x in Ω, ‖x - x₀‖ ^ 2 *
          ∑ i, ‖coordDeriv (chartExt e (packetCutExp δp c) a) i x‖ ^ 2 := by
    rw [hw]
    exact u_c_exp_gradWeightSq_eq Ω hΩ e δp a he hδp hc hsupp
  rw [heq]
  exact hbound c hc hc1 hε hsupp

set_option maxHeartbeats 800000 in
-- бюджета по умолчанию не хватает на раскрытие определений в этом доказательстве
/-- Вклад вариации коэффициентов в энергию экспоненциального пакета: для
`u = u_c_exp` разность энергий с замороженными коэффициентами в `x₀` есть
`O(c^(-1/2))` (из `abs_energy_sub_const_le` и оценок пакета A2/A3). -/
theorem u_c_exp_energy_diff_self_le (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hKG : Admissible Ω K G) {x₀ : X} (hx₀ : x₀ ∈ frontier Ω)
    (e : OpenPartialHomeomorph X X) (δ δp ε₀ : ℝ)
    (hδp : 0 < δp) (hδpδ : δp < δ) (hε₀ : 0 < ε₀)
    (he : ContDiffOn ℝ (⊤ : ℕ∞) e e.source) (he0 : e x₀ = 0)
    (hsymm : ContDiffOn ℝ (⊤ : ℕ∞) e.symm (chartCylinder x₀ e δ ε₀))
    (htarget : chartCylinder x₀ e δ ε₀ ⊆ e.target)
    (hΩiff : ∀ y ∈ chartCylinder x₀ e δ ε₀, (e.symm y ∈ Ω ↔ 0 < y 0))
    (hx₀src : x₀ ∈ e.source) (a : V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (c : ℝ) (hc : 0 < c), 1 ≤ c → packetScale c < ε₀ / 2 →
      ∀ (hsupp : tsupport (packetCutExp δp c) ⊆ e.target),
      |energy Ω K G (u_c_exp Ω hΩ e δp a he hδp hc hsupp)
          (u_c_exp Ω hΩ e δp a he hδp hc hsupp)
        - energy Ω (fun _ => K x₀) (fun _ => G x₀)
          (u_c_exp Ω hΩ e δp a he hδp hc hsupp)
          (u_c_exp Ω hΩ e δp a he hδp hc hsupp)|
        ≤ C * c ^ (-1/2 : ℝ) := by
  obtain ⟨Cw, hCw0, hCw⟩ :=
    u_c_exp_weighted_grad_integral_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm
      htarget hΩiff hx₀src a
  obtain ⟨Cg, hCg0, hCg⟩ :=
    u_c_exp_gradNormSq_le Ω hΩ e δ δp ε₀ hδp hδpδ hε₀ he he0 hsymm
      htarget hΩiff hx₀src a
  obtain ⟨L, hLK, hLG⟩ := exists_lipschitzOn_closure_admissible Ω hΩ K G hKG
  refine ⟨21 * (L : ℝ) * Real.sqrt Cw * Real.sqrt Cg, by positivity, ?_⟩
  intro c hc hc1 hε hsupp
  obtain ⟨hM, hW⟩ := hCw c hc hc1 hε hsupp
  have hG := hCg c hc hc1 hε hsupp
  have hmain := abs_energy_sub_const_le Ω hΩ K G hKG (frontier_subset_closure hx₀)
    L hLK hLG (u_c_exp Ω hΩ e δp a he hδp hc hsupp)
    (u_c_exp Ω hΩ e δp a he hδp hc hsupp) hM
  refine hmain.trans ?_
  have hsqrt_inv : Real.sqrt (c⁻¹) = c ^ (-1/2 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_neg_one c, ← Real.rpow_mul hc.le]
    norm_num
  have hsqrtW : Real.sqrt (gradWeightSq Ω x₀ (u_c_exp Ω hΩ e δp a he hδp hc hsupp))
      ≤ Real.sqrt Cw * c ^ (-1/2 : ℝ) := by
    calc Real.sqrt (gradWeightSq Ω x₀ (u_c_exp Ω hΩ e δp a he hδp hc hsupp))
        ≤ Real.sqrt (Cw * c⁻¹) := Real.sqrt_le_sqrt hW
      _ = Real.sqrt Cw * Real.sqrt (c⁻¹) := Real.sqrt_mul hCw0 _
      _ = Real.sqrt Cw * c ^ (-1/2 : ℝ) := by rw [hsqrt_inv]
  have hsqrtG : Real.sqrt (gradNormSq Ω (u_c_exp Ω hΩ e δp a he hδp hc hsupp))
      ≤ Real.sqrt Cg := Real.sqrt_le_sqrt hG
  calc 21 * (L : ℝ) * Real.sqrt (gradWeightSq Ω x₀ (u_c_exp Ω hΩ e δp a he hδp hc hsupp))
        * Real.sqrt (gradNormSq Ω (u_c_exp Ω hΩ e δp a he hδp hc hsupp))
      ≤ 21 * (L : ℝ) * (Real.sqrt Cw * c ^ (-1/2 : ℝ)) * Real.sqrt Cg := by
        gcongr
    _ = (21 * (L : ℝ) * Real.sqrt Cw * Real.sqrt Cg) * c ^ (-1/2 : ℝ) := by ring

end

end Tev.L01.Continuum.Calderon
