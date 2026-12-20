import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.LameOperatorIdentities
import tev.L01_Continuum.Calderon.TorusWeightedL1CGO
import tev.L01_Continuum.Calderon.GlobalDbarTransport

/-!
# Шаг 2E, часть 2: гладкое продолжение разности модулей с куба на тор

Этот модуль готовит гладкое продолжение разности `(δK, δG) = (K₁ - K₂, G₁ - G₂)`
за границу `Ω`, когда разность зануляется на `frontier Ω` вместе с нормальными
производными до порядка `k`. После масштабирования `Ω` лежит в кубе
`(-π/2, π/2)³`, продолжение нулём периодично на `𝕋³`, а его коэффициенты Фурье
лежат в весовом пространстве `TorusWeightedL1CGO.WA1` (быстрое убывание из
гладкости).

Доказано в этом файле:

* `exists_homothetic_subset_openCube` --- для ограниченной `Ω` существует
  положительная гомотетия с переносом, переводящая `Ω` в открытый куб
  `(-π/2, π/2)³` (нулевой масштаб перед периодизацией);
* `zeroExtend` и его простейшие свойства;
* `continuous_zeroExtend` --- продолжение нулём непрерывно, если поле
  непрерывно и зануляется на границе;
* `VanishesOnFrontier` --- все итерированные производные до порядка `k`
  зануляются на границе; `VanishesOnFrontier.fderiv_succ` и
  `VanishesOnFrontier.eq_zero`;
* `hasFDerivAt_zeroExtend` и `fderiv_zeroExtend` --- производная продолжения
  равна продолжению производной;
* `contDiff_one_zeroExtend` и `contDiff_two_zeroExtend` --- продолжение нулём
  сохраняет `C¹` и `C²` при занулении струй; общий случай `Cᵏ` доказывается той
  же индукцией;
* весовые следствия: `summable_wAnti_of_summable_pow` (убывание с любой
  степенью веса влечёт убывание с первой степенью),
  `weightedSummable_of_summable_pow`, `contDiff_two_evalCGOSeries_of_summable_pow`
  (коэффициенты в весовом пространстве дают `C²`-ряд), и итоговая
  `fourierCoeff_mem_weightedSpace` --- коэффициенты, суммируемые с весом
  `wAnti`, лежат в `WA1`, а ряд есть `C²`;
* `phasePer`, `pCLM`, `pSq` --- фаза периодической волны и её производные;
* `integral_cos_mul_coordDeriv`, `integral_sin_mul_coordDeriv` --- интегрирование
  по частям (`integral_fderiv_mul_eq_neg`) для косинуса и синуса;
* `fourierCoeffCube` и `fourierCoeffCube_coordDerivS`,
  `fourierCoeffCube_coordDerivS_coordDerivS` --- коэффициент Фурье на кубе и
  точные тождества `ĉ(∂ⱼg) = I pⱼ ĉ(g)`, `ĉ(∂ⱼ∂ⱼg) = -pⱼ² ĉ(g)`;
* `summable_one_div_one_add_sq_int`, `three_mul_le_cube`,
  `summable_prod_three`, `summable_wPer_mul_of_decay` --- весовой ряд
  коэффициентов сходится при убывании `‖c p‖ ≤ K (1 + |p|²)⁻⁵`;
* `fourierCoeffCube_add`, `fourierCoeffCube_sub`, `fourierCoeffCube_const_mul`,
  `fourierCoeffCube_finset_sum`, `fourierCoeffCube_laplaceS`,
  `oneSubLaplace`, `fourierCoeffCube_oneSubLaplace_iterate` --- линейность,
  символ `Δ ↦ -|p|²` и итерация `(1 - Δ)^m`;
* `fourierCoeffCube_decay`, `fourierCoeffCube_mem_WP` --- убывание
  `‖ĉ(g, p)‖ ≤ C (1 + |p|²)⁻⁵` и вхождение коэффициентов в `WA1`;
* `wPerS`, `wPerS_two`, `wPerS_add`, `wPerS_mono`, `summable_wPerS_mul_of_decay`,
  `fourierCoeffCube_mem_WPerS` --- параметризованный вес и вхождение в
  весовое пространство для любого `s`;
* `tsum_fourierCoeff_hper_mul_exp` --- обращение ряда Фурье в 1D: для гладкой
  финитной `h` с носителем в `(-π, π)` ряд Фурье периодизации сходится к `h`;
* `eval_per_series_fourierCoeffCube_eq` --- обращение ряда Фурье на кубе в 3D:
  `evalPerSeries (fourierCoeffCube g) x = (2π)³ g x` для гладкой `g` с носителем
  в `Q_π` (через многомерный ряд Фурье `UnitAddTorus` из
  `Analysis/Fourier/AddCircleMulti.lean`).

Формула обращения Фурье на кубе `(-π, π)³` теперь формализована в размерностях
1 и 3 (`tsum_fourierCoeff_hper_mul_exp`, `eval_per_series_fourierCoeffCube_eq`).
Связь «функция `C²` на торе ⇒ её коэффициенты Фурье убывают» с гладкостью
продолжения (доказана выше) и весовой суммируемостью коэффициентов (доказана
здесь) по-прежнему соединена гипотезой весовой суммируемости в
`fourierCoeff_mem_weightedSpace`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
-- Лимит heartbeat (и linter.flexible) нужен всему файлу, поэтому задан на уровне
-- файла, а не на отдельном объявлении.
set_option linter.style.setOption false
set_option maxHeartbeats 2000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter Asymptotics
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ## 1. Масштабирование ограниченной области в куб `(-π/2, π/2)³` -/

/-- Открытый куб периода `Q_π = (-π, π)³`. -/
def Q_pi : Set X := {x | ∀ i : Fin 3, |x i| < Real.pi}

/-- Точка лежит в `Q_π` тогда и только тогда, когда каждая координата меньше
`π` по модулю. -/
theorem mem_Q_pi {x : X} : x ∈ Q_pi ↔ ∀ i : Fin 3, |x i| < Real.pi :=
  Iff.rfl

/-- Открытый координатный куб `(-a, a)³` как подмножество `X`. -/
def openCube (a : ℝ) : Set X := {y | ∀ i, |y i| < a}

/-- Точка лежит в `openCube a` тогда и только тогда, когда каждая координата
меньше `a` по модулю. -/
theorem mem_openCube {a : ℝ} {y : X} : y ∈ openCube a ↔ ∀ i, |y i| < a :=
  Iff.rfl

/-- **Масштаб куба.** Для ограниченной `Ω` существует положительная гомотетия
с переносом `x ↦ s • (x - c₀)`, переводящая `Ω` в открытый куб
`(-π/2, π/2)³`. -/
theorem exists_homothetic_subset_openCube (Ω : Set X) (hΩ : Bornology.IsBounded Ω) :
    ∃ (s : ℝ) (c₀ : X), 0 < s ∧ ∀ x ∈ Ω, s • (x - c₀) ∈ openCube (Real.pi / 2) := by
  obtain ⟨R, hR⟩ := hΩ.subset_closedBall (0 : X)
  refine ⟨Real.pi / (4 * (max R 0 + 1)), 0,
    div_pos Real.pi_pos (by linarith [le_max_right R 0]), fun x hx => ?_⟩
  have hxR : ‖x‖ ≤ max R 0 := by
    have hx' := hR hx
    rw [Metric.mem_closedBall, dist_zero_right] at hx'
    exact hx'.trans (le_max_left R 0)
  intro i
  have hspos : (0 : ℝ) < Real.pi / (4 * (max R 0 + 1)) :=
    div_pos Real.pi_pos (by linarith [le_max_right R 0])
  have hcoord : ‖((Real.pi / (4 * (max R 0 + 1))) • x) i‖
      ≤ ‖(Real.pi / (4 * (max R 0 + 1))) • x‖ :=
    PiLp.norm_apply_le _ i
  rw [Real.norm_eq_abs] at hcoord
  rw [sub_zero]
  refine hcoord.trans_lt ?_
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hspos]
  rw [div_mul_eq_mul_div, div_lt_div_iff₀ (by linarith [le_max_right R 0]) (by norm_num)]
  have hR0 : (0 : ℝ) ≤ max R 0 := le_max_right R 0
  have hpi : (0 : ℝ) < Real.pi := Real.pi_pos
  nlinarith

/-! ## 2. Продолжение нулём и его непрерывность -/

/-- Продолжение поля `f` нулём вне `Ω`. -/
def zeroExtend (Ω : Set X) {F : Type*} [Zero F] (f : X → F) : X → F := by
  classical
  exact fun x => if x ∈ Ω then f x else 0

@[simp]
theorem zeroExtend_of_mem {F : Type*} [Zero F] {Ω : Set X} {f : X → F} {x : X}
    (hx : x ∈ Ω) : zeroExtend Ω f x = f x := by
  classical
  exact ite_eq_left hx

@[simp]
theorem zeroExtend_of_not_mem {F : Type*} [Zero F] {Ω : Set X} {f : X → F} {x : X}
    (hx : x ∉ Ω) : zeroExtend Ω f x = 0 := by
  classical
  exact ite_eq_right hx

theorem zeroExtend_congr {F : Type*} [Zero F] {Ω : Set X} {f g : X → F}
    (h : ∀ x ∈ Ω, f x = g x) : zeroExtend Ω f = zeroExtend Ω g := by
  classical
  funext x
  by_cases hx : x ∈ Ω
  · rw [zeroExtend_of_mem hx, zeroExtend_of_mem hx, h x hx]
  · rw [zeroExtend_of_not_mem hx, zeroExtend_of_not_mem hx]

/-- **Непрерывность продолжения нулём.** Если `Ω` открыто, `f` непрерывно и
`f` зануляется на границе `Ω`, то продолжение нулём непрерывно на всём `X`. -/
theorem continuous_zeroExtend (Ω : Set X) (hΩ : IsOpen Ω) {F : Type*}
    [NormedAddCommGroup F] {f : X → F} (hf : Continuous f)
    (h0 : ∀ x ∈ frontier Ω, f x = 0) :
    Continuous (zeroExtend Ω f) := by
  rw [continuous_iff_continuousAt]
  intro x
  by_cases hx : x ∈ Ω
  · have heq : zeroExtend Ω f =ᶠ[𝓝 x] f := by
      filter_upwards [hΩ.mem_nhds hx] with y hy
      exact zeroExtend_of_mem hy
    exact hf.continuousAt.congr heq.symm
  · by_cases hcl : x ∈ closure Ω
    · have hxfr : x ∈ frontier Ω := ⟨hcl, by rwa [hΩ.interior_eq]⟩
      have hfx : f x = 0 := h0 x hxfr
      rw [Metric.continuousAt_iff']
      intro ε hε
      have hcont := (Metric.continuousAt_iff' (f := f) (b := x)).1 hf.continuousAt ε hε
      filter_upwards [hcont] with y hy
      rw [zeroExtend_of_not_mem hx]
      by_cases hyΩ : y ∈ Ω
      · rw [zeroExtend_of_mem hyΩ]
        simpa [hfx] using hy
      · rw [zeroExtend_of_not_mem hyΩ]
        simpa using hε
    · have heq : zeroExtend Ω f =ᶠ[𝓝 x] 0 := by
        have hopen : IsOpen (closure Ω)ᶜ := isClosed_closure.isOpen_compl
        filter_upwards [hopen.mem_nhds hcl] with y hy
        exact zeroExtend_of_not_mem (fun h => hy (subset_closure h))
      exact continuousAt_const.congr heq.symm

/-! ## 3. Зануление всех производных на границе -/

/-- Все итерированные производные поля `f` до порядка `k` зануляются в каждой
точке `frontier Ω`. -/
def VanishesOnFrontier (Ω : Set X) {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (f : X → F) (k : ℕ) : Prop :=
  ∀ x ∈ frontier Ω, ∀ m ≤ k, iteratedFDeriv ℝ m f x = 0

/-- Из зануления струй: само поле равно нулю на границе. -/
theorem VanishesOnFrontier.eq_zero {Ω : Set X} {F : Type*} [NormedAddCommGroup F]
    [NormedSpace ℝ F] {f : X → F} {k : ℕ}
    (h : VanishesOnFrontier Ω f k) {x : X} (hx : x ∈ frontier Ω) : f x = 0 := by
  have h1 := h x hx 0 (Nat.zero_le k)
  have h2 := DFunLike.congr_fun h1 (Fin.elim0 : Fin 0 → X)
  simpa [iteratedFDeriv_zero_apply] using h2

/-- Первая производная зануляется на границе, если струи `f` зануляются до
порядка `1`. -/
theorem VanishesOnFrontier.fderiv_one {Ω : Set X} {F : Type*} [NormedAddCommGroup F]
    [NormedSpace ℝ F] {f : X → F} {k : ℕ}
    (h : VanishesOnFrontier Ω f (k + 1)) {x : X} (hx : x ∈ frontier Ω) :
    fderiv ℝ f x = 0 := by
  have h1 := h x hx 1 (by omega)
  ext v
  have h2 := DFunLike.congr_fun h1 (fun _ => v)
  simpa [iteratedFDeriv_one_apply] using h2

/-- Зануление струй переходит на производную: порядок уменьшается на единицу. -/
theorem VanishesOnFrontier.fderiv_succ {Ω : Set X} {F : Type*} [NormedAddCommGroup F]
    [NormedSpace ℝ F] {f : X → F} {k : ℕ}
    (h : VanishesOnFrontier Ω f (k + 1)) :
    VanishesOnFrontier Ω (fderiv ℝ f) k := by
  intro x hx m hm
  have h1 := h x hx (m + 1) (by omega)
  rw [iteratedFDeriv_succ_eq_comp_right] at h1
  simp only [Function.comp_apply] at h1
  have h2 := congrArg (continuousMultilinearCurryRightEquiv' ℝ m X F) h1
  have h4 : (continuousMultilinearCurryRightEquiv' ℝ m X F)
      ((continuousMultilinearCurryRightEquiv' ℝ m X F).symm
        (iteratedFDeriv ℝ m (fun y => fderiv ℝ f y) x))
      = iteratedFDeriv ℝ m (fun y => fderiv ℝ f y) x :=
    LinearIsometryEquiv.apply_symm_apply _ _
  rw [h4] at h2
  have h5 : (continuousMultilinearCurryRightEquiv' ℝ m X F)
      (0 : X [×m.succ]→L[ℝ] F) = 0 :=
    LinearIsometryEquiv.map_zero _
  rw [h5] at h2
  exact h2

/-! ## 4. Производная продолжения нулём -/

/-- **Производная продолжения.** Если `f` дифференцируемо и зануляется на
границе вместе с первой производной, то в каждой точке `x` производная
продолжения нулём равна продолжению нулём производной. -/
theorem hasFDerivAt_zeroExtend (Ω : Set X) (hΩ : IsOpen Ω) {F : Type*}
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : X → F}
    (hf : Differentiable ℝ f) (h0 : ∀ x ∈ frontier Ω, f x = 0)
    (h1 : ∀ x ∈ frontier Ω, fderiv ℝ f x = 0) (x : X) :
    HasFDerivAt (zeroExtend Ω f) (zeroExtend Ω (fderiv ℝ f) x) x := by
  by_cases hx : x ∈ Ω
  · rw [zeroExtend_of_mem hx]
    have heq : zeroExtend Ω f =ᶠ[𝓝 x] f := by
      filter_upwards [hΩ.mem_nhds hx] with y hy
      exact zeroExtend_of_mem hy
    exact heq.hasFDerivAt_iff.mpr (hf x).hasFDerivAt
  · rw [zeroExtend_of_not_mem hx]
    by_cases hcl : x ∈ closure Ω
    · have hxfr : x ∈ frontier Ω := ⟨hcl, by rwa [hΩ.interior_eq]⟩
      have hfx : f x = 0 := h0 x hxfr
      have hfd : fderiv ℝ f x = 0 := h1 x hxfr
      have hlittle : (fun y => f y) =o[𝓝 x] fun y => y - x := by
        have h := (hf x).hasFDerivAt.isLittleO
        simpa only [hfx, hfd, zero_apply, sub_zero] using h
      have hbound : ∀ y, ‖zeroExtend Ω f y‖ ≤ ‖f y‖ := by
        intro y
        by_cases hy : y ∈ Ω
        · rw [zeroExtend_of_mem hy]
        · rw [zeroExtend_of_not_mem hy]
          simp
      have hlittle' : (fun y => zeroExtend Ω f y) =o[𝓝 x] fun y => y - x := by
        rw [isLittleO_iff] at hlittle ⊢
        intro c hc
        filter_upwards [hlittle hc] with y hy
        exact (hbound y).trans hy
      have hcomp : (fun h : X => zeroExtend Ω f (x + h)) =o[𝓝 0] fun h : X => h := by
        have hx1 : Tendsto (fun _ : X => x) (𝓝 (0 : X)) (𝓝 x) := tendsto_const_nhds
        have hx2 : Tendsto (fun h : X => h) (𝓝 (0 : X)) (𝓝 (0 : X)) := tendsto_id
        have hxt : Tendsto (fun h : X => x + h) (𝓝 0) (𝓝 x) := by
          simpa using hx1.add hx2
        have h1' := hlittle'.comp_tendsto hxt
        simpa [Function.comp_def, add_sub_cancel_left] using h1'
      rw [hasFDerivAt_iff_isLittleO_nhds_zero]
      simpa [zeroExtend_of_not_mem hx, zero_apply] using hcomp
    · have heq : zeroExtend Ω f =ᶠ[𝓝 x] 0 := by
        have hopen : IsOpen (closure Ω)ᶜ := isClosed_closure.isOpen_compl
        filter_upwards [hopen.mem_nhds hcl] with y hy
        exact zeroExtend_of_not_mem (fun h => hy (subset_closure h))
      have hz : HasFDerivAt (zeroExtend Ω f) (0 : X →L[ℝ] F) x := by
        have h0' : HasFDerivAt (fun _ : X => (0 : F)) (0 : X →L[ℝ] F) x :=
          hasFDerivAt_const (0 : F) x
        exact h0'.congr_of_eventuallyEq heq
      exact hz

/-- Значение производной продолжения нулём. -/
theorem fderiv_zeroExtend (Ω : Set X) (hΩ : IsOpen Ω) {F : Type*}
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : X → F}
    (hf : Differentiable ℝ f) (h0 : ∀ x ∈ frontier Ω, f x = 0)
    (h1 : ∀ x ∈ frontier Ω, fderiv ℝ f x = 0) (x : X) :
    fderiv ℝ (zeroExtend Ω f) x = zeroExtend Ω (fderiv ℝ f) x :=
  (hasFDerivAt_zeroExtend Ω hΩ hf h0 h1 x).fderiv

/-- Продолжение нулём дифференцируемо в каждой точке. -/
theorem differentiableAt_zeroExtend (Ω : Set X) (hΩ : IsOpen Ω) {F : Type*}
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : X → F}
    (hf : Differentiable ℝ f) (h0 : ∀ x ∈ frontier Ω, f x = 0)
    (h1 : ∀ x ∈ frontier Ω, fderiv ℝ f x = 0) (x : X) :
    DifferentiableAt ℝ (zeroExtend Ω f) x :=
  (hasFDerivAt_zeroExtend Ω hΩ hf h0 h1 x).differentiableAt

/-! ## 5. Продолжение нулём сохраняет `C¹` и `C²` -/

/-- **Продолжение нулём сохраняет `C¹`.** Если `Ω` открыто, поле `f` есть
`C¹` и `f` зануляется на `frontier Ω` вместе с первой производной, то
`zeroExtend Ω f` есть `C¹`. -/
theorem contDiff_one_zeroExtend (Ω : Set X) (hΩ : IsOpen Ω) {F : Type*}
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : X → F}
    (hf : ContDiff ℝ 1 f) (hvan : VanishesOnFrontier Ω f 1) :
    ContDiff ℝ 1 (zeroExtend Ω f) := by
  rw [contDiff_one_iff_hasFDerivAt]
  refine ⟨zeroExtend Ω (fderiv ℝ f), ?_, fun x =>
    hasFDerivAt_zeroExtend Ω hΩ (hf.differentiable (by norm_num)) (fun y hy => hvan.eq_zero hy)
      (fun y hy => hvan.fderiv_one (k := 0) hy) x⟩
  exact continuous_zeroExtend Ω hΩ (hf.continuous_fderiv (by norm_num))
    (fun x hx => hvan.fderiv_one (k := 0) hx)

/-- **Продолжение нулём сохраняет `C²`.** Если `Ω` открыто, `f` есть `C²` и
`f` зануляется на `frontier Ω` вместе с производными до второго порядка, то
`zeroExtend Ω f` есть `C²`.

Общий случай `Cᵏ` доказывается той же индукцией: производная продолжения есть
продолжение производной (`fderiv_zeroExtend`), а зануление струй переходит на
производную (`VanishesOnFrontier.fderiv_succ`). -/
theorem contDiff_two_zeroExtend (Ω : Set X) (hΩ : IsOpen Ω) {f : X → ℝ}
    (hf : ContDiff ℝ 2 f) (hvan : VanishesOnFrontier Ω f 2) :
    ContDiff ℝ 2 (zeroExtend Ω f) := by
  have h1 : ContDiff ℝ 1 (fderiv ℝ f) := hf.fderiv_right le_rfl
  have hv1 : VanishesOnFrontier Ω (fderiv ℝ f) 1 := hvan.fderiv_succ (k := 1)
  have hc1 : ContDiff ℝ 1 (zeroExtend Ω (fderiv ℝ f)) :=
    contDiff_one_zeroExtend Ω hΩ h1 hv1
  have hiff : ContDiff ℝ 2 (zeroExtend Ω f) ↔
      ∃ f' : X → X →L[ℝ] ℝ,
        ContDiff ℝ 1 f' ∧ ∀ x, HasFDerivAt (zeroExtend Ω f) (f' x) x :=
    contDiff_succ_iff_hasFDerivAt (𝕜 := ℝ) (n := 1) (f := zeroExtend Ω f)
  rw [hiff]
  exact ⟨zeroExtend Ω (fderiv ℝ f), hc1, fun x =>
    hasFDerivAt_zeroExtend Ω hΩ (hf.differentiable (by norm_num)) (fun y hy => hvan.eq_zero hy)
      (fun y hy => hvan.fderiv_one (k := 1) hy) x⟩

/-! ## 6. Весовые следствия для коэффициентов Фурье -/

/-- Из весовой суммируемости любой степени `m ≥ 1` следует весовая
суммируемость первой степени. -/
theorem summable_wAnti_of_summable_pow {c : Z3 → ℂ} {m : ℕ} (hm : 1 ≤ m)
    (h : Summable fun n => wAnti n ^ m * ‖c n‖) :
    Summable fun n => wAnti n * ‖c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => ?_) (fun n => ?_) h
  · exact mul_nonneg (wAnti_nonneg n) (norm_nonneg _)
  · have h1 : wAnti n ^ 1 ≤ wAnti n ^ m := pow_le_pow_right₀ (one_le_wAnti n) hm
    simpa only [pow_one] using mul_le_mul_of_nonneg_right h1 (norm_nonneg _)

/-- Убывание с весом степени `m ≥ 1` влечёт `WeightedSummable`. -/
theorem weightedSummable_of_summable_pow {c : Z3 → ℂ} {m : ℕ} (hm : 1 ≤ m)
    (h : Summable fun n => wAnti n ^ m * ‖c n‖) : WeightedSummable c :=
  weightedSummable_of_wAnti (summable_wAnti_of_summable_pow hm h)

/-- Убывание с весом степени `m ≥ 1` даёт `C²`-ряд. -/
theorem contDiff_two_evalCGOSeries_of_summable_pow {c : Z3 → ℂ} {m : ℕ} (hm : 1 ≤ m)
    (h : Summable fun n => wAnti n ^ m * ‖c n‖) :
    ContDiff ℝ 2 (evalCGOSeries c) :=
  evalCGOSeries_contDiff_two (weightedSummable_of_summable_pow hm h)

/-- **Итоговая весовая теорема.** Если коэффициенты `c` суммируемы с весом
`wAnti` в степени `m ≥ 1`, то они лежат в весовом пространстве `WA1`
(представлены элементом `u` с `coeff u = c`) и задают `C²`-периодическую
функцию `evalCGOSeries c`. -/
theorem fourierCoeff_mem_weightedSpace {c : Z3 → ℂ} {m : ℕ} (hm : 1 ≤ m)
    (h : Summable fun n => wAnti n ^ m * ‖c n‖) :
    (∃ u : WA1, coeff u = c) ∧ ContDiff ℝ 2 (evalCGOSeries c) :=
  ⟨⟨toWA1 c (summable_wAnti_of_summable_pow hm h),
      coeff_toWA1 c (summable_wAnti_of_summable_pow hm h)⟩,
    contDiff_two_evalCGOSeries_of_summable_pow hm h⟩


/-! ## 7. Фурье-коэффициенты на кубе и интегрирование по частям

Для гладкой финитной `g : X → ℝ` определяется коэффициент
`fourierCoeffCube g p = ∫ x, g x exp (-I p·x)` (для `tsupport g` внутри куба это
обычный коэффициент Фурье на `(-π, π)³`). Интегрирование по частям
(`integral_fderiv_mul_eq_neg`) даёт точное тождество
`fourierCoeffCube (∂ⱼg) p = I pⱼ fourierCoeffCube g p`, а двукратное применение ---
`fourierCoeffCube (∂ⱼ∂ⱼg) p = -pⱼ² fourierCoeffCube g p`. Отсюда
`(1 + |p|²) fourierCoeffCube g p = fourierCoeffCube ((1 - Δ)g) p`, и после пяти
итераций коэффициент убывает как `(1 + |p|²)⁻⁵`, что даёт вхождение в весовое
пространство `WA1`. -/

/-- Фаза периодической плоской волны `p·x`. -/
def phasePer (p : Z3) (x : X) : ℝ := ∑ i, pVec p i * x i

/-- Квадрат модуля периодического волнового вектора `|p|² = ∑ pᵢ²`. -/
def pSq (p : Z3) : ℝ := ∑ i, pVec p i ^ 2

/-- Вес `wPer` через `pSq`: `wPer p = 4 (1 + |p|²)²`. -/
theorem wPer_eq_four_mul (p : Z3) : wPer p = 4 * (1 + pSq p) ^ 2 := rfl

/-- `p·x` как непрерывное линейное отображение. -/
def pCLM (p : Z3) : X →L[ℝ] ℝ := ∑ i : Fin 3, pVec p i • EuclideanSpace.proj i

theorem pCLM_apply (p : Z3) (x : X) : pCLM p x = phasePer p x := by
  simp only [pCLM, phasePer, sum_apply, smul_apply, smul_eq_mul, EuclideanSpace.coe_proj]

theorem hasFDerivAt_phasePer (p : Z3) (x : X) : HasFDerivAt (phasePer p) (pCLM p) x := by
  have h : HasFDerivAt (fun x : X => pCLM p x) (pCLM p) x := (pCLM p).hasFDerivAt
  simpa only [pCLM_apply] using h

theorem phasePer_coordVector (p : Z3) (j : Fin 3) : phasePer p (coordVector j) = pVec p j := by
  simp [phasePer, coordVector]

theorem pCLM_coordVector (p : Z3) (j : Fin 3) : pCLM p (coordVector j) = pVec p j := by
  rw [pCLM_apply, phasePer_coordVector]

theorem contDiff_phasePer (p : Z3) : ContDiff ℝ (⊤ : ℕ∞) (phasePer p) := by
  have h : phasePer p = fun x => pCLM p x := funext (pCLM_apply p)
  rw [h]
  exact (pCLM p).contDiff

/-- Производная `cos (p·x)` вдоль `eⱼ`: `-sin (p·x) pⱼ`. -/
theorem fderiv_cos_phase (p : Z3) (x : X) (j : Fin 3) :
    fderiv ℝ (fun y => Real.cos (phasePer p y)) x (coordVector j)
      = - Real.sin (phasePer p x) * pVec p j := by
  have hcos : HasFDerivAt (fun y => Real.cos (phasePer p y))
      ((-Real.sin (phasePer p x)) • pCLM p) x := (hasFDerivAt_phasePer p x).cos
  rw [hcos.fderiv]
  simp [pCLM_coordVector, smul_eq_mul]

/-- Производная `sin (p·x)` вдоль `eⱼ`: `cos (p·x) pⱼ`. -/
theorem fderiv_sin_phase (p : Z3) (x : X) (j : Fin 3) :
    fderiv ℝ (fun y => Real.sin (phasePer p y)) x (coordVector j)
      = Real.cos (phasePer p x) * pVec p j := by
  have hsin : HasFDerivAt (fun y => Real.sin (phasePer p y))
      (Real.cos (phasePer p x) • pCLM p) x := (hasFDerivAt_phasePer p x).sin
  rw [hsin.fderiv]
  simp [pCLM_coordVector, smul_eq_mul]

/-- Интегрирование по частям для косинуса:
`∫ cos (p·x) ∂ⱼg = pⱼ ∫ g sin (p·x)`. -/
theorem integral_cos_mul_coordDeriv (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) (j : Fin 3) :
    ∫ x, Real.cos (phasePer p x) * fderiv ℝ g x (coordVector j)
      = pVec p j * ∫ x, g x * Real.sin (phasePer p x) := by
  have h := integral_fderiv_mul_eq_neg g hg hc (fun x => Real.cos (phasePer p x))
    (Real.contDiff_cos.comp (contDiff_phasePer p)) j
  rw [h]
  have h2 : ∫ x, g x * fderiv ℝ (fun y => Real.cos (phasePer p y)) x (coordVector j)
      = - (pVec p j) * ∫ x, g x * Real.sin (phasePer p x) := by
    rw [show (fun x => g x * fderiv ℝ (fun y => Real.cos (phasePer p y)) x (coordVector j))
        = fun x => - (pVec p j) * (g x * Real.sin (phasePer p x)) from by
      funext x
      rw [fderiv_cos_phase]
      ring]
    rw [integral_const_mul]
  rw [h2]
  ring

/-- Интегрирование по частям для синуса:
`∫ sin (p·x) ∂ⱼg = -pⱼ ∫ g cos (p·x)`. -/
theorem integral_sin_mul_coordDeriv (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) (j : Fin 3) :
    ∫ x, Real.sin (phasePer p x) * fderiv ℝ g x (coordVector j)
      = - pVec p j * ∫ x, g x * Real.cos (phasePer p x) := by
  have h := integral_fderiv_mul_eq_neg g hg hc (fun x => Real.sin (phasePer p x))
    (Real.contDiff_sin.comp (contDiff_phasePer p)) j
  rw [h]
  have h2 : ∫ x, g x * fderiv ℝ (fun y => Real.sin (phasePer p y)) x (coordVector j)
      = (pVec p j) * ∫ x, g x * Real.cos (phasePer p x) := by
    rw [show (fun x => g x * fderiv ℝ (fun y => Real.sin (phasePer p y)) x (coordVector j))
        = fun x => (pVec p j) * (g x * Real.cos (phasePer p x)) from by
      funext x
      rw [fderiv_sin_phase]
      ring]
    rw [integral_const_mul]
  rw [h2]
  ring

/-- Комплексный коэффициент Фурье на кубе:
`fourierCoeffCube g p = ∫ x, g x exp (-I p·x)`. -/
def fourierCoeffCube (g : X → ℝ) (p : Z3) : ℂ :=
  (∫ x, g x * Real.cos (phasePer p x) : ℝ)
    - Complex.I * (∫ x, g x * Real.sin (phasePer p x) : ℝ)

/-- **Интегрирование по частям для коэффициентов Фурье**:
`fourierCoeffCube (∂ⱼg) p = I pⱼ fourierCoeffCube g p`. -/
theorem fourierCoeffCube_coordDerivS (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) (j : Fin 3) :
    fourierCoeffCube (fun x => fderiv ℝ g x (coordVector j)) p
      = Complex.I * (pVec p j : ℂ) * fourierCoeffCube g p := by
  rw [fourierCoeffCube, fourierCoeffCube]
  rw [show (∫ x, (fderiv ℝ g x) (coordVector j) * Real.cos (phasePer p x))
      = ∫ x, Real.cos (phasePer p x) * (fderiv ℝ g x) (coordVector j) from by
    congr 1
    ext x
    ring]
  rw [show (∫ x, (fderiv ℝ g x) (coordVector j) * Real.sin (phasePer p x))
      = ∫ x, Real.sin (phasePer p x) * (fderiv ℝ g x) (coordVector j) from by
    congr 1
    ext x
    ring]
  rw [integral_cos_mul_coordDeriv g hg hc p j,
    integral_sin_mul_coordDeriv g hg hc p j]
  push_cast
  ring_nf
  rw [pow_two, Complex.I_mul_I]
  ring

/-- **Второе интегрирование по частям**:
`fourierCoeffCube (∂ⱼ∂ⱼg) p = -pⱼ² fourierCoeffCube g p`. -/
theorem fourierCoeffCube_coordDerivS_coordDerivS (g : X → ℝ)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hc : HasCompactSupport g) (p : Z3) (j : Fin 3) :
    fourierCoeffCube (fun x => fderiv ℝ (fun y => fderiv ℝ g y (coordVector j)) x
        (coordVector j)) p
      = - ((pVec p j : ℂ) ^ 2) * fourierCoeffCube g p := by
  have hg' : ContDiff ℝ (⊤ : ℕ∞) (fun x => fderiv ℝ g x (coordVector j)) :=
    (hg.fderiv_right le_rfl).clm_apply contDiff_const
  have hc' : HasCompactSupport (fun x => fderiv ℝ g x (coordVector j)) :=
    hc.of_isClosed_subset (isClosed_tsupport _)
      (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := g) (v := coordVector j))
  have h2 := fourierCoeffCube_coordDerivS (fun x => fderiv ℝ g x (coordVector j)) hg' hc' p j
  rw [fourierCoeffCube_coordDerivS g hg hc p j] at h2
  rw [h2]
  calc Complex.I * ↑(pVec p j) * (Complex.I * ↑(pVec p j) * fourierCoeffCube g p)
      = (Complex.I * Complex.I) * (↑(pVec p j) * ↑(pVec p j)
          * fourierCoeffCube g p) := by ring
    _ = -↑(pVec p j) ^ 2 * fourierCoeffCube g p := by
          rw [Complex.I_mul_I, pow_two]
          ring

/-! ## 8. Весовая суммируемость коэффициентов

Из убывания `‖c p‖ ≤ K (1 + |p|²)⁻⁵` (которое даёт пятикратное интегрирование
по частям) следует `Summable (fun p => wPer p * ‖c p‖)` --- вхождение в весовое
пространство `WA1`. Используется
`(1 + a + b + d)³ ≥ (1 + a)(1 + b)(1 + d)` и одномерная сходимость
`∑ n : ℤ, (1 + n²)⁻¹`. -/

/-- Одномерная сходимость: `∑ n : ℤ, 1 / (1 + n²)`. -/
theorem summable_one_div_one_add_sq_int :
    Summable (fun n : ℤ => ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹) := by
  have h := (Real.summable_one_div_int_add_rpow 0 2).mpr (by norm_num)
  have h' : Summable (fun n : ℤ => (1 : ℝ) / |(n : ℝ)| ^ 2) := by simpa using h
  have hfin : Summable (fun n : ℤ => if n = 0 then (1 : ℝ) else 0) :=
    (hasSum_single 0 (fun b hb => by simp [hb])).summable
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (h'.add hfin)
  by_cases hn : n = 0
  · simp [hn]
  · have h1 : (1 : ℝ) ≤ |(n : ℝ)| := by
      have h2 : (1 : ℤ) ≤ |n| := Int.one_le_abs hn
      have h3 : (1 : ℝ) ≤ ((|n| : ℤ) : ℝ) := by exact_mod_cast h2
      rwa [Int.cast_abs] at h3
    simp only [hn, ite_false]
    rw [add_zero, one_div]
    exact inv_anti₀ (by positivity : (0:ℝ) < |(n:ℝ)|^2) (by rw [sq_abs]; nlinarith)

/-- Неравенство среднего: `(1+a)(1+b)(1+d) ≤ (1+a+b+d)³` при `a, b, d ≥ 0`. -/
theorem three_mul_le_cube (A B C : ℝ) (hA : 0 ≤ A) (hB : 0 ≤ B) (hC : 0 ≤ C) :
    (1 + A) * (1 + B) * (1 + C) ≤ (1 + A + B + C) ^ 3 := by
  have hT : (0:ℝ) ≤ 1 + A + B + C := by linarith
  have h1 : (1 + A) ≤ 1 + A + B + C := by linarith
  have h2 : (1 + B) ≤ 1 + A + B + C := by linarith
  have h3 : (1 + C) ≤ 1 + A + B + C := by linarith
  have h1' : (0:ℝ) ≤ 1 + A := by linarith
  have h2' : (0:ℝ) ≤ 1 + B := by linarith
  calc (1 + A) * (1 + B) * (1 + C)
      ≤ (1 + A + B + C) * (1 + A + B + C) * (1 + A + B + C) := by gcongr
    _ = (1 + A + B + C) ^ 3 := by ring

/-- Произведение трёх суммируемых неотрицательных семейств на `Z3`
суммируемо. -/
theorem summable_prod_three {a b d : ℤ → ℝ} (ha : Summable a) (hb : Summable b)
    (hd : Summable d) (ha' : 0 ≤ a) (hb' : 0 ≤ b) (hd' : 0 ≤ d) :
    Summable (fun p : Z3 => a p.1 * (b p.2.1 * d p.2.2)) := by
  have h1 : Summable (fun p : ℤ × ℤ => b p.1 * d p.2) :=
    Summable.mul_of_nonneg hb hd hb' hd'
  have h2 : Summable (fun p : ℤ × (ℤ × ℤ) => a p.1 * (b p.2.1 * d p.2.2)) :=
    Summable.mul_of_nonneg (f := a) (g := fun p : ℤ × ℤ => b p.1 * d p.2)
      ha h1 ha' (fun p => mul_nonneg (hb' _) (hd' _))
  exact h2

/-- **Весовая суммируемость из убывания.** Если `‖c p‖ ≤ K (1 + |p|²)⁻⁵`,
то `∑ p, wPer p ‖c p‖ < ∞` (коэффициенты лежат в весовом пространстве). -/
theorem summable_wPer_mul_of_decay {c : Z3 → ℂ} {K : ℝ} (hK : 0 ≤ K)
    (h : ∀ p, ‖c p‖ ≤ K / (1 + pSq p) ^ 5) :
    Summable (fun p => wPer p * ‖c p‖) := by
  have h1 : Summable (fun p : Z3 =>
      ((1 : ℝ) + pVec p 0 ^ 2)⁻¹ * (((1 : ℝ) + pVec p 1 ^ 2)⁻¹
        * ((1 : ℝ) + pVec p 2 ^ 2)⁻¹)) := by
    have h0 : Summable (fun n : ℤ => ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹) :=
      summable_one_div_one_add_sq_int
    have h := summable_prod_three h0 h0 h0
      (fun n => by positivity) (fun n => by positivity) (fun n => by positivity)
    simpa only [pVec_zero, pVec_one, pVec_two] using h
  refine Summable.of_nonneg_of_le (fun p => ?_) (fun p => ?_) (h1.mul_left (4 * K))
  · exact mul_nonneg (wPer_nonneg p) (norm_nonneg _)
  · have hps : (0:ℝ) ≤ pSq p := Finset.sum_nonneg fun i _ => sq_nonneg _
    have hprod : ((1 : ℝ) + pVec p 0 ^ 2) * ((1 : ℝ) + pVec p 1 ^ 2)
        * ((1 : ℝ) + pVec p 2 ^ 2) ≤ (1 + pSq p) ^ 3 := by
      have := three_mul_le_cube (pVec p 0 ^ 2) (pVec p 1 ^ 2) (pVec p 2 ^ 2)
        (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)
      have hs : (1 : ℝ) + pVec p 0 ^ 2 + pVec p 1 ^ 2 + pVec p 2 ^ 2 = 1 + pSq p := by
        rw [pSq, Fin.sum_univ_three]
        ring
      rwa [hs] at this
    have hden : (0:ℝ) < (1 + pSq p) ^ 5 := by positivity
    have hw : wPer p * ‖c p‖ ≤ 4 * (1 + pSq p) ^ 2 * (K / (1 + pSq p) ^ 5) := by
      rw [wPer_eq_four_mul]
      exact mul_le_mul_of_nonneg_left (h p) (by positivity)
    refine hw.trans ?_
    rw [show 4 * (1 + pSq p) ^ 2 * (K / (1 + pSq p) ^ 5)
        = 4 * K * ((1 + pSq p) ^ 3)⁻¹ by field_simp]
    have h3 : (0:ℝ) < (1 + pSq p) ^ 3 := by positivity
    have hle : ((1 + pSq p) ^ 3)⁻¹
        ≤ ((1 + (pVec p 0) ^ 2) * ((1 + (pVec p 1) ^ 2) * (1 + (pVec p 2) ^ 2)))⁻¹ := by
      rw [inv_le_inv₀ h3 (by positivity)]
      nlinarith [hprod]
    calc 4 * K * ((1 + pSq p) ^ 3)⁻¹
        ≤ 4 * K * ((1 + (pVec p 0) ^ 2)
            * ((1 + (pVec p 1) ^ 2) * (1 + (pVec p 2) ^ 2)))⁻¹ := by
          exact mul_le_mul_of_nonneg_left hle (by positivity)
      _ = 4 * K * (((1 : ℝ) + pVec p 0 ^ 2)⁻¹
            * (((1 : ℝ) + pVec p 1 ^ 2)⁻¹ * ((1 : ℝ) + pVec p 2 ^ 2)⁻¹)) := by
          rw [mul_inv, mul_inv]


/-! ## 9. Линейность коэффициентов, лапласиан и принадлежность `WP`

Коэффициент `fourierCoeffCube` линеен по функции; `laplaceS = ∑ᵢ ∂ᵢ²` даёт
символ `-|p|²`, поэтому `oneSubLaplace = 1 - laplaceS` действует как
`1 + |p|²` на коэффициенты. Пятикратная итерация даёт убывание
`‖ĉ(g, p)‖ ≤ K (1 + |p|²)⁻⁵` и, по `summable_wPer_mul_of_decay`, вхождение в
весовое пространство `WA1` (`fourierCoeffCube_mem_WP`). -/

/-- Непрерывность произведения гладкой функции на фазу. -/
theorem contDiff_mul_cos_phase {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) (p : Z3) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => g x * Real.cos (phasePer p x)) :=
  hg.mul (Real.contDiff_cos.comp (contDiff_phasePer p))

theorem contDiff_mul_sin_phase {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) (p : Z3) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => g x * Real.sin (phasePer p x)) :=
  hg.mul (Real.contDiff_sin.comp (contDiff_phasePer p))

theorem hasCompactSupport_mul_cos_phase {g : X → ℝ} (hc : HasCompactSupport g) (p : Z3) :
    HasCompactSupport (fun x => g x * Real.cos (phasePer p x)) :=
  hc.mono (Function.support_mul_subset_left g (fun x => Real.cos (phasePer p x)))

theorem hasCompactSupport_mul_sin_phase {g : X → ℝ} (hc : HasCompactSupport g) (p : Z3) :
    HasCompactSupport (fun x => g x * Real.sin (phasePer p x)) :=
  hc.mono (Function.support_mul_subset_left g (fun x => Real.sin (phasePer p x)))

theorem integrable_mul_cos_phase {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) :
    Integrable (fun x => g x * Real.cos (phasePer p x)) :=
  (contDiff_mul_cos_phase hg p).continuous.integrable_of_hasCompactSupport
    (hasCompactSupport_mul_cos_phase hc p)

theorem integrable_mul_sin_phase {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) :
    Integrable (fun x => g x * Real.sin (phasePer p x)) :=
  (contDiff_mul_sin_phase hg p).continuous.integrable_of_hasCompactSupport
    (hasCompactSupport_mul_sin_phase hc p)

/-- Линейность коэффициента по сумме. -/
theorem fourierCoeffCube_add (g h : X → ℝ) (p : Z3)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hh : ContDiff ℝ (⊤ : ℕ∞) h)
    (hgc : HasCompactSupport g) (hhc : HasCompactSupport h) :
    fourierCoeffCube (fun x => g x + h x) p
      = fourierCoeffCube g p + fourierCoeffCube h p := by
  have i1 : (∫ x, (g x + h x) * Real.cos (phasePer p x))
      = (∫ x, g x * Real.cos (phasePer p x)) + ∫ x, h x * Real.cos (phasePer p x) := by
    rw [← integral_add (integrable_mul_cos_phase hg hgc p) (integrable_mul_cos_phase hh hhc p)]
    congr 1
    ext x
    ring
  have i2 : (∫ x, (g x + h x) * Real.sin (phasePer p x))
      = (∫ x, g x * Real.sin (phasePer p x)) + ∫ x, h x * Real.sin (phasePer p x) := by
    rw [← integral_add (integrable_mul_sin_phase hg hgc p) (integrable_mul_sin_phase hh hhc p)]
    congr 1
    ext x
    ring
  rw [fourierCoeffCube, fourierCoeffCube, fourierCoeffCube, i1, i2]
  push_cast
  ring

/-- Линейность коэффициента по разности. -/
theorem fourierCoeffCube_sub (g h : X → ℝ) (p : Z3)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hh : ContDiff ℝ (⊤ : ℕ∞) h)
    (hgc : HasCompactSupport g) (hhc : HasCompactSupport h) :
    fourierCoeffCube (fun x => g x - h x) p
      = fourierCoeffCube g p - fourierCoeffCube h p := by
  have i1 : (∫ x, (g x - h x) * Real.cos (phasePer p x))
      = (∫ x, g x * Real.cos (phasePer p x)) - ∫ x, h x * Real.cos (phasePer p x) := by
    rw [← integral_sub (integrable_mul_cos_phase hg hgc p) (integrable_mul_cos_phase hh hhc p)]
    congr 1
    ext x
    ring
  have i2 : (∫ x, (g x - h x) * Real.sin (phasePer p x))
      = (∫ x, g x * Real.sin (phasePer p x)) - ∫ x, h x * Real.sin (phasePer p x) := by
    rw [← integral_sub (integrable_mul_sin_phase hg hgc p) (integrable_mul_sin_phase hh hhc p)]
    congr 1
    ext x
    ring
  rw [fourierCoeffCube, fourierCoeffCube, fourierCoeffCube, i1, i2]
  push_cast
  ring

/-- Линейность коэффициента по умножению на константу. -/
theorem fourierCoeffCube_const_mul (a : ℝ) (g : X → ℝ) (p : Z3)
    (_hg : ContDiff ℝ (⊤ : ℕ∞) g) (_hgc : HasCompactSupport g) :
    fourierCoeffCube (fun x => a * g x) p = a * fourierCoeffCube g p := by
  have i1 : (∫ x, a * g x * Real.cos (phasePer p x))
      = a * ∫ x, g x * Real.cos (phasePer p x) := by
    rw [← integral_const_mul]
    congr 1
    ext x
    ring
  have i2 : (∫ x, a * g x * Real.sin (phasePer p x))
      = a * ∫ x, g x * Real.sin (phasePer p x) := by
    rw [← integral_const_mul]
    congr 1
    ext x
    ring
  rw [fourierCoeffCube, fourierCoeffCube, i1, i2]
  push_cast
  ring

/-- Линейность коэффициента по отрицанию. -/
theorem fourierCoeffCube_neg (g : X → ℝ) (p : Z3)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hgc : HasCompactSupport g) :
    fourierCoeffCube (fun x => -g x) p = -fourierCoeffCube g p := by
  have h := fourierCoeffCube_const_mul (-1) g p hg hgc
  simpa using h

/-- Линейность коэффициента по конечной сумме. -/
theorem fourierCoeffCube_finset_sum {ι : Type*} (s : Finset ι) (f : ι → X → ℝ) (p : Z3)
    (hf : ∀ i ∈ s, ContDiff ℝ (⊤ : ℕ∞) (f i))
    (hfc : ∀ i ∈ s, HasCompactSupport (f i)) :
    fourierCoeffCube (fun x => ∑ i ∈ s, f i x) p
      = ∑ i ∈ s, fourierCoeffCube (f i) p := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      rw [Finset.sum_empty]
      rw [fourierCoeffCube]
      simp
  | insert a s ha ih =>
      rw [Finset.sum_insert ha]
      have hsum : (fun x => ∑ i ∈ insert a s, f i x)
          = fun x => f a x + ∑ i ∈ s, f i x := by
        funext x
        rw [Finset.sum_insert ha]
      rw [hsum]
      have hfa : ContDiff ℝ (⊤ : ℕ∞) (f a) := hf a (Finset.mem_insert_self a s)
      have hfac : HasCompactSupport (f a) := hfc a (Finset.mem_insert_self a s)
      have hfs : ContDiff ℝ (⊤ : ℕ∞) (fun x => ∑ i ∈ s, f i x) :=
        ContDiff.sum fun i hi => hf i (Finset.mem_insert_of_mem hi)
      have hfsc : HasCompactSupport (fun x => ∑ i ∈ s, f i x) := by
        have h' := HasCompactSupport.finset_sum (s := s) (f := f)
          fun i hi => hfc i (Finset.mem_insert_of_mem hi)
        have hfun' : (∑ i ∈ s, f i) = fun x => ∑ i ∈ s, f i x := by
          funext x
          rw [Finset.sum_apply]
        rwa [hfun'] at h'
      rw [fourierCoeffCube_add (f a) (fun x => ∑ i ∈ s, f i x) p hfa hfs hfac hfsc]
      rw [ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
        (fun i hi => hfc i (Finset.mem_insert_of_mem hi))]

/-- Координатная производная скалярного поля: `∂ᵢg = ∇g · eᵢ`. -/
def coordDerivS (f : X → ℝ) (i : Fin 3) (x : X) : ℝ :=
  fderiv ℝ f x (coordVector i)

/-- `laplaceS` как конечная сумма вторых координатных производных. -/
theorem laplaceS_eq_sum_coordDeriv (g : X → ℝ) (x : X) :
    laplaceS g x = ∑ i, coordDerivS (coordDerivS g i) i x := rfl

theorem contDiff_coordDerivS {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) (i : Fin 3) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => coordDerivS g i x) :=
  (hg.fderiv_right le_rfl).clm_apply contDiff_const

theorem contDiff_laplaceS_top {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) :
    ContDiff ℝ (⊤ : ℕ∞) (laplaceS g) := by
  have h : laplaceS g = fun x => ∑ i, coordDerivS (coordDerivS g i) i x :=
    funext (laplaceS_eq_sum_coordDeriv g)
  rw [h]
  exact ContDiff.sum fun i _ => contDiff_coordDerivS (contDiff_coordDerivS hg i) i

theorem hasCompactSupport_coordDerivS {g : X → ℝ} (hc : HasCompactSupport g) (i : Fin 3) :
    HasCompactSupport (fun x => coordDerivS g i x) :=
  hc.of_isClosed_subset (isClosed_tsupport _)
    (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := g) (v := coordVector i))

theorem hasCompactSupport_laplaceS {g : X → ℝ} (hc : HasCompactSupport g) :
    HasCompactSupport (laplaceS g) := by
  have h : laplaceS g = fun x => ∑ i, coordDerivS (coordDerivS g i) i x :=
    funext (laplaceS_eq_sum_coordDeriv g)
  rw [h]
  have h' := HasCompactSupport.finset_sum (s := Finset.univ)
    (f := fun i x => coordDerivS (coordDerivS g i) i x) fun i _ =>
      hasCompactSupport_coordDerivS (hasCompactSupport_coordDerivS hc i) i
  have hfun' : (∑ i, fun x => coordDerivS (coordDerivS g i) i x)
      = fun x => ∑ i, coordDerivS (coordDerivS g i) i x := by
    funext x
    rw [Finset.sum_apply]
  rwa [hfun'] at h'

/-- Символ `laplaceS` на коэффициентах: `ĉ(Δg) = -|p|² ĉ(g)`. -/
theorem fourierCoeffCube_laplaceS (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) :
    fourierCoeffCube (laplaceS g) p = -(pSq p : ℂ) * fourierCoeffCube g p := by
  have hfun : laplaceS g
      = fun x => ∑ i : Fin 3, fderiv ℝ (fun y => (fderiv ℝ g y) (coordVector i)) x
          (coordVector i) := rfl
  rw [hfun, fourierCoeffCube_finset_sum Finset.univ
    (fun i x => fderiv ℝ (fun y => (fderiv ℝ g y) (coordVector i)) x (coordVector i)) p
    (fun i _ => contDiff_coordDerivS (contDiff_coordDerivS hg i) i)
    (fun i _ => hasCompactSupport_coordDerivS (hasCompactSupport_coordDerivS hc i) i)]
  rw [Finset.sum_congr rfl (fun i (_ : i ∈ Finset.univ) =>
    fourierCoeffCube_coordDerivS_coordDerivS g hg hc p i)]
  rw [← Finset.sum_mul]
  have hsum : (∑ i : Fin 3, -((pVec p i : ℂ) ^ 2)) = -(pSq p : ℂ) := by
    rw [pSq]
    push_cast
    rw [← Finset.sum_neg_distrib]
  rw [hsum]

/-- Оператор `1 - Δ` (на скалярных функциях): `oneSubLaplace f = f - laplaceS f`. -/
def oneSubLaplace (f : X → ℝ) : X → ℝ := fun x => f x - laplaceS f x

theorem contDiff_oneSubLaplace {f : X → ℝ} (hf : ContDiff ℝ (⊤ : ℕ∞) f) :
    ContDiff ℝ (⊤ : ℕ∞) (oneSubLaplace f) := by
  exact hf.sub (contDiff_laplaceS_top hf)

theorem hasCompactSupport_oneSubLaplace {f : X → ℝ} (hc : HasCompactSupport f) :
    HasCompactSupport (oneSubLaplace f) := by
  have h : oneSubLaplace f = fun x => f x + -(laplaceS f) x := by
    funext x
    rw [oneSubLaplace]
    ring
  rw [h]
  exact hc.add ((hasCompactSupport_laplaceS hc).neg)

/-- Символ `1 - Δ` на коэффициентах: `ĉ((1 - Δ)g) = (1 + |p|²) ĉ(g)`. -/
theorem fourierCoeffCube_oneSubLaplace (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) :
    fourierCoeffCube (oneSubLaplace g) p = (1 + pSq p) * fourierCoeffCube g p := by
  show fourierCoeffCube (fun x => g x - laplaceS g x) p
      = (1 + pSq p) * fourierCoeffCube g p
  rw [fourierCoeffCube_sub g (laplaceS g) p hg (contDiff_laplaceS_top hg) hc
      (hasCompactSupport_laplaceS hc),
    fourierCoeffCube_laplaceS g hg hc p]
  ring

theorem contDiff_iterate_oneSubLaplace (m : ℕ) {g : X → ℝ}
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) :
    ContDiff ℝ (⊤ : ℕ∞) ((oneSubLaplace^[m]) g) := by
  induction m with
  | zero => simpa using hg
  | succ m ih =>
      rw [Function.iterate_succ_apply']
      exact contDiff_oneSubLaplace ih

theorem hasCompactSupport_iterate_oneSubLaplace (m : ℕ) {g : X → ℝ}
    (hc : HasCompactSupport g) : HasCompactSupport ((oneSubLaplace^[m]) g) := by
  induction m with
  | zero => simpa using hc
  | succ m ih =>
      rw [Function.iterate_succ_apply']
      exact hasCompactSupport_oneSubLaplace ih

/-- Итерация символа: `ĉ((1 - Δ)^m g) = (1 + |p|²)^m ĉ(g)`. -/
theorem fourierCoeffCube_oneSubLaplace_iterate (m : ℕ) (g : X → ℝ)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hc : HasCompactSupport g) (p : Z3) :
    fourierCoeffCube ((oneSubLaplace^[m]) g) p
      = (1 + pSq p) ^ m * fourierCoeffCube g p := by
  induction m with
  | zero => simp
  | succ m ih =>
      rw [Function.iterate_succ_apply']
      rw [fourierCoeffCube_oneSubLaplace _ (contDiff_iterate_oneSubLaplace m hg)
        (hasCompactSupport_iterate_oneSubLaplace m hc)]
      rw [ih]
      ring

/-- Равномерная оценка коэффициента гладкого финитного поля:
`‖ĉ(g, p)‖ ≤ 2 ∫ ‖g‖`. -/
theorem norm_fourierCoeffCube_le (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) :
    ‖fourierCoeffCube g p‖ ≤ 2 * ∫ x, ‖g x‖ := by
  have hint : Integrable (fun x => ‖g x‖) :=
    hg.continuous.norm.integrable_of_hasCompactSupport hc.norm
  have h1 : |∫ x, g x * Real.cos (phasePer p x)| ≤ ∫ x, ‖g x‖ := by
    refine (norm_integral_le_integral_norm
      (fun x => g x * Real.cos (phasePer p x))).trans ?_
    refine integral_mono_of_nonneg (Eventually.of_forall fun x => norm_nonneg _) hint
      (Eventually.of_forall fun x => ?_)
    dsimp only
    rw [Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_cos_le_one _)
  have h2 : |∫ x, g x * Real.sin (phasePer p x)| ≤ ∫ x, ‖g x‖ := by
    refine (norm_integral_le_integral_norm
      (fun x => g x * Real.sin (phasePer p x))).trans ?_
    refine integral_mono_of_nonneg (Eventually.of_forall fun x => norm_nonneg _) hint
      (Eventually.of_forall fun x => ?_)
    dsimp only
    rw [Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_sin_le_one _)
  calc ‖fourierCoeffCube g p‖
      = ‖((∫ x, g x * Real.cos (phasePer p x) : ℝ) : ℂ)
          - Complex.I * ((∫ x, g x * Real.sin (phasePer p x) : ℝ) : ℂ)‖ := rfl
    _ ≤ ‖((∫ x, g x * Real.cos (phasePer p x) : ℝ) : ℂ)‖
          + ‖Complex.I * ((∫ x, g x * Real.sin (phasePer p x) : ℝ) : ℂ)‖ :=
        norm_sub_le _ _
    _ = |∫ x, g x * Real.cos (phasePer p x)| + |∫ x, g x * Real.sin (phasePer p x)| := by
        simp [Complex.norm_real]
    _ ≤ (∫ x, ‖g x‖) + ∫ x, ‖g x‖ := add_le_add h1 h2
    _ = 2 * ∫ x, ‖g x‖ := by ring

/-- Убывание коэффициентов после пятикратного `(1 - Δ)`. -/
theorem fourierCoeffCube_decay (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (p : Z3) :
    ‖fourierCoeffCube g p‖
      ≤ (2 * ∫ x, ‖(oneSubLaplace^[5]) g x‖) / (1 + pSq p) ^ 5 := by
  have hpSq : (0:ℝ) ≤ pSq p := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hpos : (0:ℝ) < 1 + pSq p := by linarith
  have hiter := fourierCoeffCube_oneSubLaplace_iterate 5 g hg hc p
  have hnorm : ‖fourierCoeffCube ((oneSubLaplace^[5]) g) p‖
      = (1 + pSq p) ^ 5 * ‖fourierCoeffCube g p‖ := by
    rw [hiter, norm_mul, norm_pow]
    have hcast : ((1 : ℂ) + ↑(pSq p)) = ↑(1 + pSq p) := by push_cast; ring
    rw [hcast, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  have hb := norm_fourierCoeffCube_le ((oneSubLaplace^[5]) g)
    (contDiff_iterate_oneSubLaplace 5 hg) (hasCompactSupport_iterate_oneSubLaplace 5 hc) p
  rw [hnorm] at hb
  rw [le_div_iff₀ (pow_pos hpos _)]
  linarith

/-- **Принадлежность весовому пространству `WP`** (`s = 2`): коэффициенты
Фурье гладкого финитного поля лежат в весовом пространстве `WA1`,
`∑ p, wPer p ‖ĉ(g, p)‖ < ∞`. -/
theorem fourierCoeffCube_mem_WP (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) :
    Summable (fun p : Z3 => wPer p * ‖fourierCoeffCube g p‖) := by
  have hK : (0:ℝ) ≤ 2 * ∫ x, ‖(oneSubLaplace^[5]) g x‖ := by
    have : (0:ℝ) ≤ ∫ x, ‖(oneSubLaplace^[5]) g x‖ := integral_nonneg fun x => norm_nonneg _
    linarith
  exact summable_wPer_mul_of_decay hK (fun p => fourierCoeffCube_decay g hg hc p)


/-! ## 10. Параметризованный вес `wPerS`

Вес `wPerS s p = 2^s (1 + |p|²)^s` при `s = 2` совпадает с `wPer`, аддитивен по
`s` (`wPerS (s + t) = wPerS s * wPerS t`) и монотонен. Убывание
`‖c p‖ ≤ K (1 + |p|²)^{-(s+3)}` даёт вхождение в весовое пространство
`WA1` для любого `s`. -/

/-- Параметризованный периодический вес `2^s (1 + |p|²)^s`. -/
def wPerS (s : ℕ) (p : Z3) : ℝ := 2 ^ s * (1 + pSq p) ^ s

theorem wPerS_zero (p : Z3) : wPerS 0 p = 1 := by
  simp [wPerS]

/-- При `s = 2` вес совпадает с `wPer`. -/
theorem wPerS_two (p : Z3) : wPerS 2 p = wPer p := by
  rw [wPerS, wPer_eq_four_mul]
  norm_num

theorem wPerS_pos (s : ℕ) (p : Z3) : 0 < wPerS s p := by
  apply mul_pos (pow_pos (by norm_num) s)
  apply pow_pos
  have := Finset.sum_nonneg (s := Finset.univ) fun i (_ : i ∈ Finset.univ) => sq_nonneg (pVec p i)
  rw [pSq]
  linarith

/-- Мультипликативность веса: `wPerS (s + t) = wPerS s * wPerS t`. -/
theorem wPerS_add (s t : ℕ) (p : Z3) :
    wPerS (s + t) p = wPerS s p * wPerS t p := by
  rw [wPerS, wPerS, wPerS, pow_add, pow_add]
  ring

/-- Монотонность веса по показателю. -/
theorem wPerS_mono {s t : ℕ} (hst : s ≤ t) (p : Z3) : wPerS s p ≤ wPerS t p := by
  have hA : (1 : ℝ) ≤ 1 + pSq p := by
    have := Finset.sum_nonneg (s := Finset.univ) fun i (_ : i ∈ Finset.univ) =>
      sq_nonneg (pVec p i)
    rw [pSq]
    linarith
  rw [wPerS, wPerS]
  exact mul_le_mul (pow_le_pow_right₀ (by norm_num) hst) (pow_le_pow_right₀ hA hst)
    (by positivity) (by positivity)

/-- Дискретный вес `2^s (1 + |p|²)^s` при убывании `(1 + |p|²)^{-(s+3)}`. -/
theorem summable_wPerS_mul_of_decay (s : ℕ) {c : Z3 → ℂ} {K : ℝ} (hK : 0 ≤ K)
    (h : ∀ p, ‖c p‖ ≤ K / (1 + pSq p) ^ (s + 3)) :
    Summable (fun p => wPerS s p * ‖c p‖) := by
  have h1 : Summable (fun p : Z3 =>
      ((1 : ℝ) + pVec p 0 ^ 2)⁻¹ * (((1 : ℝ) + pVec p 1 ^ 2)⁻¹
        * ((1 : ℝ) + pVec p 2 ^ 2)⁻¹)) := by
    have h0 : Summable (fun n : ℤ => ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹) :=
      summable_one_div_one_add_sq_int
    have h := summable_prod_three h0 h0 h0
      (fun n => by positivity) (fun n => by positivity) (fun n => by positivity)
    simpa only [pVec_zero, pVec_one, pVec_two] using h
  refine Summable.of_nonneg_of_le (fun p => ?_) (fun p => ?_)
    (h1.mul_left (2 ^ s * K))
  · exact mul_nonneg (le_of_lt (wPerS_pos s p)) (norm_nonneg _)
  · have hprod : ((1 : ℝ) + pVec p 0 ^ 2) * ((1 : ℝ) + pVec p 1 ^ 2)
        * ((1 : ℝ) + pVec p 2 ^ 2) ≤ (1 + pSq p) ^ 3 := by
      have := three_mul_le_cube (pVec p 0 ^ 2) (pVec p 1 ^ 2) (pVec p 2 ^ 2)
        (sq_nonneg _) (sq_nonneg _) (sq_nonneg _)
      have hs : (1 : ℝ) + pVec p 0 ^ 2 + pVec p 1 ^ 2 + pVec p 2 ^ 2 = 1 + pSq p := by
        rw [pSq, Fin.sum_univ_three]
        ring
      rwa [hs] at this
    have hpos : (0:ℝ) < 1 + pSq p := by
      have h0 : (0:ℝ) ≤ pSq p := Finset.sum_nonneg fun i _ => sq_nonneg _
      linarith
    have h3 : (0:ℝ) < (1 + pSq p) ^ 3 := pow_pos hpos 3
    have hstep : wPerS s p * ‖c p‖ ≤ 2 ^ s * K * ((1 + pSq p) ^ 3)⁻¹ := by
      rw [wPerS]
      have hpow : (1 + pSq p) ^ (s + 3) = (1 + pSq p) ^ s * (1 + pSq p) ^ 3 := by
        rw [pow_add]
      calc 2 ^ s * (1 + pSq p) ^ s * ‖c p‖
          ≤ 2 ^ s * (1 + pSq p) ^ s * (K / (1 + pSq p) ^ (s + 3)) :=
              mul_le_mul_of_nonneg_left (h p)
                (mul_nonneg (by positivity) (pow_nonneg hpos.le s))
        _ = 2 ^ s * K * ((1 + pSq p) ^ 3)⁻¹ := by
              have hA : ((1:ℝ) + pSq p) ^ s ≠ 0 := (pow_pos hpos s).ne'
              rw [hpow, div_eq_mul_inv, mul_inv]
              rw [show 2 ^ s * (1 + pSq p) ^ s *
                    (K * (((1 + pSq p) ^ s)⁻¹ * ((1 + pSq p) ^ 3)⁻¹))
                  = 2 ^ s * K * (((1 + pSq p) ^ s) * ((1 + pSq p) ^ s)⁻¹
                    * ((1 + pSq p) ^ 3)⁻¹) by ring]
              rw [mul_inv_cancel₀ hA, one_mul]
    refine hstep.trans ?_
    have hle : ((1 + pSq p) ^ 3)⁻¹
        ≤ ((1 + (pVec p 0) ^ 2) * ((1 + (pVec p 1) ^ 2) * (1 + (pVec p 2) ^ 2)))⁻¹ := by
      rw [inv_le_inv₀ h3 (by positivity)]
      nlinarith [hprod]
    calc 2 ^ s * K * ((1 + pSq p) ^ 3)⁻¹
        ≤ 2 ^ s * K * ((1 + (pVec p 0) ^ 2)
            * ((1 + (pVec p 1) ^ 2) * (1 + (pVec p 2) ^ 2)))⁻¹ := by
          exact mul_le_mul_of_nonneg_left hle (by positivity)
      _ = 2 ^ s * K * (((1 : ℝ) + pVec p 0 ^ 2)⁻¹
            * (((1 : ℝ) + pVec p 1 ^ 2)⁻¹ * ((1 : ℝ) + pVec p 2 ^ 2)⁻¹)) := by
          rw [mul_inv, mul_inv]

/-- **Принадлежность `WPerS`** для любого `s`: коэффициенты Фурье гладкого
финитного поля лежат в весовом пространстве с весом `wPerS s`. Граница куба
здесь не нужна: утверждение сильнее запрошенного (без `hsupp`). -/
theorem fourierCoeffCube_mem_WPerS (s : ℕ) (g : X → ℝ)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hc : HasCompactSupport g) :
    Summable (fun p => wPerS s p * ‖fourierCoeffCube g p‖) := by
  have hK : (0:ℝ) ≤ 2 * ∫ x, ‖(oneSubLaplace^[s + 3]) g x‖ := by
    have : (0:ℝ) ≤ ∫ x, ‖(oneSubLaplace^[s + 3]) g x‖ :=
      integral_nonneg fun x => norm_nonneg _
    linarith
  refine summable_wPerS_mul_of_decay s hK (fun p => ?_)
  have hpSq : (0:ℝ) ≤ pSq p := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hpos : (0:ℝ) < 1 + pSq p := by linarith
  have hiter := fourierCoeffCube_oneSubLaplace_iterate (s + 3) g hg hc p
  have hnorm : ‖fourierCoeffCube ((oneSubLaplace^[s + 3]) g) p‖
      = (1 + pSq p) ^ (s + 3) * ‖fourierCoeffCube g p‖ := by
    rw [hiter, norm_mul, norm_pow]
    have hcast : ((1 : ℂ) + ↑(pSq p)) = ↑(1 + pSq p) := by push_cast; ring
    rw [hcast, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  have hb := norm_fourierCoeffCube_le ((oneSubLaplace^[s + 3]) g)
    (contDiff_iterate_oneSubLaplace (s + 3) hg) (hasCompactSupport_iterate_oneSubLaplace (s + 3) hc) p
  rw [hnorm] at hb
  rw [le_div_iff₀ (pow_pos hpos _)]
  linarith


/-! ## 11. Одномерное ядро обращения Фурье: граничные и карточные леммы

Для гладкой `h : ℝ → ℂ` с носителем внутри `(-π, π)` периодическое продолжение
задаётся как `hper = AddCircle.liftIoc (2π) (-π) h`. Доказаны граничные значения
`h (-π) = h π = 0`, согласование `hper` с `h` на `(-π, π]` и локальный экземпляр
`Fact (0 < 2π)`, нужный API `AddCircle`/`fourier`. -/

instance fact_two_pi_pos : Fact (0 < 2 * Real.pi) := ⟨by positivity⟩

theorem eq_zero_of_tsupport_subset {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi}) {t : ℝ}
    (ht : t ∉ ({t | -Real.pi < t ∧ t < Real.pi} : Set ℝ)) : h t = 0 :=
  image_eq_zero_of_notMem_tsupport fun hmem => ht (hsupp hmem)

theorem h_neg_pi_eq_zero {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi}) : h (-Real.pi) = 0 :=
  eq_zero_of_tsupport_subset hsupp (by intro hc; linarith [hc.1])

theorem h_pi_eq_zero {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi}) : h Real.pi = 0 :=
  eq_zero_of_tsupport_subset hsupp (by intro hc; linarith [hc.2])

theorem hper_coe_eq {h : ℝ → ℂ} {x : ℝ}
    (hx : x ∈ Set.Ioc (-Real.pi) Real.pi) :
    AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h (x : AddCircle (2 * Real.pi)) = h x := by
  apply AddCircle.liftIoc_coe_apply
  rw [show -Real.pi + 2 * Real.pi = Real.pi by ring]
  exact hx

/-- Коэффициент Фурье периодизации `hper = AddCircle.liftIoc (2π) (-π) h` равен
интервальному интегралу от `h` по `(-π, π)` с характером `e^{-i n t}`:
это ненормированная версия определения `fourierCoeff` на `AddCircle`. -/
theorem fourierCoeff_hper_eq {h : ℝ → ℂ}
    (_hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi}) (n : ℤ) :
    fourierCoeff (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) n =
      (1 / (2 * Real.pi)) * ∫ t in (-Real.pi)..Real.pi,
        h t * Complex.exp (-(Complex.I * n * t)) := by
  have hT : Fact (0 < 2 * Real.pi) := fact_two_pi_pos
  rw [fourierCoeff_eq_intervalIntegral (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) n
    (-Real.pi)]
  rw [show -Real.pi + 2 * Real.pi = Real.pi by ring]
  have hint : ∫ x in (-Real.pi)..Real.pi,
        fourier (-n) (x : AddCircle (2 * Real.pi)) •
          AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h (x : AddCircle (2 * Real.pi)) =
      ∫ t in (-Real.pi)..Real.pi, h t * Complex.exp (-(Complex.I * n * t)) := by
    apply intervalIntegral.integral_congr_ae
    filter_upwards with x hx
    have hle : -Real.pi ≤ Real.pi := by linarith [Real.pi_pos]
    have hx' : x ∈ Set.Ioc (-Real.pi) Real.pi := by
      rwa [Set.uIoc_of_le hle] at hx
    rw [hper_coe_eq hx', fourier_coe_apply, smul_eq_mul]
    conv_lhs => rw [mul_comm]
    congr 1
    push_cast
    field_simp
  rw [hint, Complex.real_smul]
  push_cast
  ring


/-- Черновик: один шаг IBP для 1D-коэффициентов (граничные значения нулевые). -/
theorem ibp_fourierCoeff_hper {h : ℝ → ℂ} (hpi : h Real.pi = 0) (hne : h (-Real.pi) = 0)
    (hd : Differentiable ℝ h) (hc : Continuous (deriv h)) {n : ℤ} (hn : n ≠ 0) :
    ∫ t in (-Real.pi)..Real.pi, h t * Complex.exp (-(Complex.I * n * t)) =
      (1 / (Complex.I * n)) *
        ∫ t in (-Real.pi)..Real.pi,
          deriv h t * Complex.exp (-(Complex.I * n * t)) := by
  have hin : (Complex.I * (n : ℂ)) ≠ 0 :=
    mul_ne_zero Complex.I_ne_zero (by exact_mod_cast hn)
  have hv : ∀ x : ℝ, HasDerivAt
      (fun t : ℝ => Complex.exp (-(Complex.I * n * t)) / (-(Complex.I * n)))
      (Complex.exp (-(Complex.I * n * x))) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => -(Complex.I * n * t)) (-(Complex.I * n)) x := by
      have h0 : HasDerivAt (fun t : ℝ => (t : ℂ)) (1 : ℂ) x :=
        Complex.ofRealCLM.hasDerivAt
      have h1' := h0.const_mul (-(Complex.I * n))
      simpa [mul_comm, mul_left_comm] using h1'
    have h2 : HasDerivAt (fun t : ℝ => Complex.exp (-(Complex.I * n * t)))
        (Complex.exp (-(Complex.I * n * x)) * (-(Complex.I * n))) x := h1.cexp
    have h3 := h2.div_const (-(Complex.I * n))
    rwa [mul_div_cancel_right₀ _ (neg_ne_zero.mpr hin)] at h3
  have hcont : Continuous fun t : ℝ => Complex.exp (-(Complex.I * n * t)) := by fun_prop
  have hderiv_int : IntervalIntegrable (deriv h) volume (-Real.pi) Real.pi :=
    hc.intervalIntegrable (-Real.pi) Real.pi
  have hexp_int : IntervalIntegrable (fun t : ℝ => Complex.exp (-(Complex.I * n * t)))
      volume (-Real.pi) Real.pi :=
    hcont.intervalIntegrable (-Real.pi) Real.pi
  have hmain := intervalIntegral.integral_mul_deriv_eq_deriv_mul
    (u := h) (v := fun t : ℝ => Complex.exp (-(Complex.I * n * t)) / (-(Complex.I * n)))
    (u' := deriv h) (v' := fun t : ℝ => Complex.exp (-(Complex.I * n * t)))
    (fun x _ => (hd x).hasDerivAt) (fun x _ => hv x) hderiv_int hexp_int
  rw [hmain, hpi, hne, zero_mul, zero_mul, sub_zero, zero_sub]
  have hcongr : ∀ t ∈ Set.uIcc (-Real.pi) Real.pi,
      deriv h t * (Complex.exp (-(Complex.I * n * t)) / (-(Complex.I * n))) =
      -(1 / (Complex.I * n)) * (deriv h t * Complex.exp (-(Complex.I * n * t))) := by
    intro t _
    field_simp
  rw [intervalIntegral.integral_congr hcongr, intervalIntegral.integral_const_mul]
  ring

/-- Черновик: убывание 1D-коэффициентов Фурье для гладкой финитной `h`. -/
theorem norm_fourierCoeff_hper_le {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi})
    (hh : ContDiff ℝ ⊤ h) {n : ℤ} (hn : n ≠ 0) :
    ‖fourierCoeff (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) n‖ ≤
      (1 / (2 * Real.pi)) *
        ((∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) / (n : ℝ) ^ 2) := by
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have h2 : ContDiff ℝ ⊤ (deriv h) := by
    simpa using hh.deriv' (n := ⊤)
  have hpi_ev : h =ᶠ[𝓝 Real.pi] 0 := by
    have hc : IsClosed (tsupport h) := isClosed_tsupport h
    have hnot : Real.pi ∉ tsupport h := fun hm => absurd (hsupp hm).2 (lt_irrefl _)
    filter_upwards [hc.isOpen_compl.mem_nhds hnot] with t ht
    exact image_eq_zero_of_notMem_tsupport ht
  have hne_ev : h =ᶠ[𝓝 (-Real.pi)] 0 := by
    have hc : IsClosed (tsupport h) := isClosed_tsupport h
    have hnot : -Real.pi ∉ tsupport h := fun hm => absurd (hsupp hm).1 (lt_irrefl _)
    filter_upwards [hc.isOpen_compl.mem_nhds hnot] with t ht
    exact image_eq_zero_of_notMem_tsupport ht
  have hderiv_pi : deriv h Real.pi = 0 := by
    rw [hpi_ev.deriv_eq]; simp
  have hderiv_ne : deriv h (-Real.pi) = 0 := by
    rw [hne_ev.deriv_eq]; simp
  have hI : ∫ t in (-Real.pi)..Real.pi, h t * Complex.exp (-(Complex.I * n * t)) =
      (1 / (Complex.I * n)) ^ 2 *
        ∫ t in (-Real.pi)..Real.pi,
          deriv (deriv h) t * Complex.exp (-(Complex.I * n * t)) := by
    rw [ibp_fourierCoeff_hper (h_pi_eq_zero hsupp) (h_neg_pi_eq_zero hsupp)
      (hh.differentiable (by simp)) (hh.continuous_deriv le_top) hn,
      ibp_fourierCoeff_hper hderiv_pi hderiv_ne (h2.differentiable (by simp))
        (h2.continuous_deriv le_top) hn]
    ring
  rw [fourierCoeff_hper_eq hsupp n, hI]
  have hJ : ‖∫ t in (-Real.pi)..Real.pi,
        deriv (deriv h) t * Complex.exp (-(Complex.I * n * t))‖ ≤
      ∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖ := by
    refine (intervalIntegral.norm_integral_le_integral_norm
      (by linarith [Real.pi_pos] : -Real.pi ≤ Real.pi)).trans_eq ?_
    apply intervalIntegral.integral_congr_ae
    filter_upwards with t _
    rw [norm_mul, Complex.norm_exp]
    have hre : (-(Complex.I * (n : ℂ) * (t : ℂ))).re = 0 := by
      simp [Complex.mul_re]
    simp [hre]
  have hfac : ‖(1 : ℂ) / (Complex.I * (n : ℂ))‖ ^ 2 = 1 / (n : ℝ) ^ 2 := by
    rw [norm_div, norm_one, norm_mul, Complex.norm_I, one_mul, Complex.norm_intCast,
      div_pow, one_pow, sq_abs]
  have hstep : ‖(1 / (Complex.I * (n : ℂ))) ^ 2 *
        ∫ t in (-Real.pi)..Real.pi,
          deriv (deriv h) t * Complex.exp (-(Complex.I * n * t))‖ ≤
      (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) / (n : ℝ) ^ 2 := by
    have hnorm_eq : ‖(1 / (Complex.I * (n : ℂ))) ^ 2 *
        ∫ t in (-Real.pi)..Real.pi,
          deriv (deriv h) t * Complex.exp (-(Complex.I * n * t))‖ =
        (1 / (n : ℝ) ^ 2) * ‖∫ t in (-Real.pi)..Real.pi,
          deriv (deriv h) t * Complex.exp (-(Complex.I * n * t))‖ := by
      rw [norm_mul, norm_pow, hfac]
    rw [hnorm_eq]
    calc (1 / (n : ℝ) ^ 2) * ‖∫ t in (-Real.pi)..Real.pi,
          deriv (deriv h) t * Complex.exp (-(Complex.I * n * t))‖
        ≤ (1 / (n : ℝ) ^ 2) * (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) :=
          mul_le_mul_of_nonneg_left hJ (by rw [one_div]; exact inv_nonneg.mpr (sq_nonneg _))
      _ = (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) / (n : ℝ) ^ 2 := by ring
  have hcoef : ‖(1 / (2 * (Real.pi : ℂ)) : ℂ)‖ = 1 / (2 * Real.pi) := by
    have h2pi : ‖(2 * (Real.pi : ℂ))‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]
      norm_num
    rw [norm_div, norm_one, h2pi]
  rw [norm_mul, hcoef]
  exact mul_le_mul_of_nonneg_left hstep
    (le_of_lt (by apply div_pos one_pos; linarith [Real.pi_pos]))


end

/-- Черновик: суммируемость коэффициентов Фурье. -/
theorem summable_fourierCoeff_hper {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi})
    (hh : ContDiff ℝ ⊤ h) :
    Summable (fourierCoeff (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h)) := by
  have hsum : Summable (fun n : ℤ => ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹) := summable_one_div_one_add_sq_int
  have hI₂ : 0 ≤ ∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖ :=
    intervalIntegral.integral_nonneg (by linarith [Real.pi_pos]) fun t _ => norm_nonneg _
  have hI₀ : 0 ≤ ∫ t in (-Real.pi)..Real.pi, ‖h t‖ :=
    intervalIntegral.integral_nonneg (by linarith [Real.pi_pos]) fun t _ => norm_nonneg _
  set C : ℝ := (1 / (2 * Real.pi)) * ((∫ t in (-Real.pi)..Real.pi, ‖h t‖) +
    2 * (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖)) + 1 with hC_def
  have h2pi : (0:ℝ) < 1 / (2 * Real.pi) := by
    apply div_pos one_pos; linarith [Real.pi_pos]
  refine Summable.of_norm_bounded (g := fun n : ℤ => C * ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹)
    (hsum.mul_left C) ?_
  intro n
  by_cases hn : n = 0
  · subst hn
    rw [show ((1 : ℝ) + ((0:ℤ) : ℝ) ^ 2)⁻¹ = 1 by norm_num, mul_one]
    have h0 : ‖fourierCoeff (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) 0‖ ≤
        (1 / (2 * Real.pi)) * (∫ t in (-Real.pi)..Real.pi, ‖h t‖) := by
      rw [fourierCoeff_hper_eq hsupp 0, norm_mul]
      have hcoef : ‖(1 / (2 * (Real.pi : ℂ)) : ℂ)‖ = 1 / (2 * Real.pi) := by
        have h2pi' : ‖(2 * (Real.pi : ℂ))‖ = 2 * Real.pi := by
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]
          norm_num
        rw [norm_div, norm_one, h2pi']
      rw [hcoef]
      apply mul_le_mul_of_nonneg_left _ h2pi.le
      refine (intervalIntegral.norm_integral_le_integral_norm
        (by linarith [Real.pi_pos])).trans_eq ?_
      apply intervalIntegral.integral_congr_ae
      filter_upwards with t _
      rw [norm_mul, Complex.norm_exp]
      have hre : (-(Complex.I * ((0:ℤ) : ℂ) * (t : ℂ))).re = 0 := by simp
      rw [hre, Real.exp_zero, mul_one]
    rw [hC_def]
    nlinarith [h0, hI₀, hI₂, h2pi]
  · have hdec := norm_fourierCoeff_hper_le hsupp hh hn
    have h1 : (1 : ℤ) ≤ |n| := by
      have := abs_pos.mpr hn
      omega
    have habs : (1 : ℝ) ≤ |(n : ℝ)| := by
      rw [← Int.cast_abs]
      exact_mod_cast h1
    have hn1 : (1 : ℝ) ≤ (n : ℝ) ^ 2 := by
      nlinarith [sq_abs (n : ℝ), abs_nonneg (n : ℝ)]
    have hn2 : (0:ℝ) < (n : ℝ) ^ 2 := by linarith
    have hden : (0:ℝ) < 1 + (n : ℝ) ^ 2 := by linarith
    have hinv : ((n : ℝ) ^ 2)⁻¹ ≤ 2 * ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹ := by
      have h2' : ((1:ℝ) + (n:ℝ)^2) ≤ 2 * (n:ℝ)^2 := by linarith
      have hle : (2 * (n:ℝ)^2)⁻¹ ≤ ((1:ℝ) + (n:ℝ)^2)⁻¹ :=
        (inv_le_inv₀ (by positivity) hden).mpr h2'
      calc ((n : ℝ) ^ 2)⁻¹ = 2 * (2 * (n:ℝ)^2)⁻¹ := by
            rw [mul_inv]
            ring
        _ ≤ 2 * ((1:ℝ) + (n:ℝ)^2)⁻¹ := by linarith
    have hA : (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) / (n : ℝ) ^ 2 ≤
        2 * (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) *
          ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹ := by
      rw [div_eq_mul_inv]
      calc (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) * ((n : ℝ) ^ 2)⁻¹
          ≤ (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) *
              (2 * ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹) := mul_le_mul_of_nonneg_left hinv hI₂
        _ = 2 * (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) *
              ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹ := by ring
    have hB : (1 / (2 * Real.pi)) *
          ((∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) / (n : ℝ) ^ 2) ≤
        C * ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹ := by
      have hfac : (1 / (2 * Real.pi)) *
            (2 * (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖)) ≤ C := by
        rw [hC_def]
        nlinarith [hI₀, hI₂, h2pi]
      calc (1 / (2 * Real.pi)) *
            ((∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) / (n : ℝ) ^ 2)
          ≤ (1 / (2 * Real.pi)) * (2 *
              (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖) *
              ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹) := by
            apply mul_le_mul_of_nonneg_left hA h2pi.le
        _ = ((1 / (2 * Real.pi)) *
               (2 * (∫ t in (-Real.pi)..Real.pi, ‖deriv (deriv h) t‖))) *
              ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹ := by ring
        _ ≤ C * ((1 : ℝ) + (n : ℝ) ^ 2)⁻¹ := by
            apply mul_le_mul_of_nonneg_right hfac
            exact inv_nonneg.mpr (by linarith)
    exact hdec.trans hB



/-! ## 12. Обращение ряда Фурье в 1D -/

/-- Значение `fourier` на вещественной точке:
`fourier n (x : AddCircle (2π)) = exp (I n x)`. -/
theorem fourier_coe_eq_exp (n : ℤ) (x : ℝ) :
    fourier n (x : AddCircle (2 * Real.pi)) = Complex.exp (Complex.I * n * x) := by
  rw [fourier_apply, fourier_coe_apply']
  congr 1
  push_cast
  field_simp

/-- Непрерывность периодизации `hper`: `h` непрерывна и совпадает на концах. -/
theorem continuous_hper {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi})
    (hh : ContDiff ℝ ⊤ h) :
    Continuous (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) := by
  apply AddCircle.liftIoc_continuous
  · rw [show -Real.pi + 2 * Real.pi = Real.pi by ring, h_neg_pi_eq_zero hsupp,
      h_pi_eq_zero hsupp]
  · exact hh.continuous.continuousOn

/-- **Обращение ряда Фурье в 1D.** Для гладкой финитной `h` с носителем внутри
`(-π, π)` ряд Фурье периодизации сходится к `h` в каждой точке интервала. -/
theorem tsum_fourierCoeff_hper_mul_exp {h : ℝ → ℂ}
    (hsupp : tsupport h ⊆ {t | -Real.pi < t ∧ t < Real.pi})
    (hh : ContDiff ℝ ⊤ h) {x : ℝ} (hx : -Real.pi < x ∧ x < Real.pi) :
    ∑' n : ℤ, fourierCoeff (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) n *
      Complex.exp (Complex.I * n * x) = h x := by
  have hT : Fact (0 < 2 * Real.pi) := fact_two_pi_pos
  let F : C(AddCircle (2 * Real.pi), ℂ) :=
    ⟨AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h, continuous_hper hsupp hh⟩
  have hF : ⇑F = AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h := rfl
  have hs : Summable (fourierCoeff ⇑F) := by
    simpa only [hF] using summable_fourierCoeff_hper hsupp hh
  have hpt := has_pointwise_sum_fourier_series_of_summable (T := 2 * Real.pi) hs
    (x : AddCircle (2 * Real.pi))
  have hpt' : HasSum (fun n : ℤ =>
      fourierCoeff (AddCircle.liftIoc (2 * Real.pi) (-Real.pi) h) n •
        fourier n (x : AddCircle (2 * Real.pi))) (h x) := by
    have hx' : x ∈ Set.Ioc (-Real.pi) Real.pi := ⟨hx.1, le_of_lt hx.2⟩
    have := hpt
    rw [hF, hper_coe_eq hx'] at this
    exact this
  rw [← hpt'.tsum_eq]
  refine tsum_congr fun n => ?_
  rw [smul_eq_mul, fourier_coe_eq_exp]

/-! ## 13. Обращение ряда Фурье в 3D -/

noncomputable section
open MeasureTheory Set
open scoped Topology
open Tev.L01.ElasticityBoundary


/-- Экспонента чисто мнимого аргумента через косинус и синус:
`exp (-(I θ)) = cos θ - sin θ * I`. -/
theorem exp_neg_mul_I (θ : ℝ) :
    Complex.exp (-(Complex.I * θ)) = (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I := by
  have h := Complex.cos_sub_sin_I (x := (θ : ℂ))
  rw [← Complex.ofReal_cos, ← Complex.ofReal_sin] at h
  rw [show -(Complex.I * (θ : ℂ)) = -(θ : ℂ) * Complex.I by ring, ← h]

/-- Коэффициент Фурье на кубе в экспоненциальной форме:
`fourierCoeffCube g p = ∫ x, g x exp (-I p·x)`. -/
theorem fourierCoeffCube_eq_integral_exp (g : X → ℝ) (p : Z3)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hc : HasCompactSupport g) :
    fourierCoeffCube g p =
      ∫ x, (g x : ℂ) * Complex.exp (-(Complex.I * (phasePer p x : ℂ))) := by
  have hpoint : ∀ x : X, (g x : ℂ) * Complex.exp (-(Complex.I * (phasePer p x : ℂ)))
      = ((g x * Real.cos (phasePer p x) : ℝ) : ℂ)
        - Complex.I * ((g x * Real.sin (phasePer p x) : ℝ) : ℂ) := by
    intro x
    rw [exp_neg_mul_I]
    push_cast
    ring
  have hA : Integrable (fun x => ((g x * Real.cos (phasePer p x) : ℝ) : ℂ)) :=
    (integrable_mul_cos_phase hg hc p).ofReal
  have hB : Integrable (fun x => Complex.I * ((g x * Real.sin (phasePer p x) : ℝ) : ℂ)) :=
    (integrable_mul_sin_phase hg hc p).ofReal.const_mul Complex.I
  have h1 : (∫ x, ((g x * Real.cos (phasePer p x) : ℝ) : ℂ))
      = ((∫ x, g x * Real.cos (phasePer p x) : ℝ) : ℂ) := integral_ofReal
  have h2 : (∫ x, ((g x * Real.sin (phasePer p x) : ℝ) : ℂ))
      = ((∫ x, g x * Real.sin (phasePer p x) : ℝ) : ℂ) := integral_ofReal
  have h3 : (∫ x, Complex.I * ((g x * Real.sin (phasePer p x) : ℝ) : ℂ))
      = Complex.I * ((∫ x, g x * Real.sin (phasePer p x) : ℝ) : ℂ) := by
    rw [integral_const_mul, h2]
  have hchain : (∫ x, (g x : ℂ) * Complex.exp (-(Complex.I * (phasePer p x : ℂ))))
      = fourierCoeffCube g p := by
    calc ∫ x, (g x : ℂ) * Complex.exp (-(Complex.I * (phasePer p x : ℂ)))
        = ∫ x, ((g x * Real.cos (phasePer p x) : ℝ) : ℂ)
            - Complex.I * ((g x * Real.sin (phasePer p x) : ℝ) : ℂ) := by
          rw [show (fun x => (g x : ℂ) * Complex.exp (-(Complex.I * (phasePer p x : ℂ))))
              = fun x => ((g x * Real.cos (phasePer p x) : ℝ) : ℂ)
                - Complex.I * ((g x * Real.sin (phasePer p x) : ℝ) : ℂ) from funext hpoint]
      _ = (∫ x, ((g x * Real.cos (phasePer p x) : ℝ) : ℂ))
            - ∫ x, Complex.I * ((g x * Real.sin (phasePer p x) : ℝ) : ℂ) :=
          integral_sub hA hB
      _ = ((∫ x, g x * Real.cos (phasePer p x) : ℝ) : ℂ)
            - Complex.I * ((∫ x, g x * Real.sin (phasePer p x) : ℝ) : ℂ) := by
          rw [h1, h3]
      _ = fourierCoeffCube g p := by
          rw [fourierCoeffCube]
  exact hchain.symm

/-- Замена переменной `x ↦ c • x` в интеграле по `ℝ³` (`c > 0`):
`∫ H (c x) dx = c⁻³ • ∫ H y dy`. -/
theorem integral_comp_smul_fin3 (c : ℝ) (hc : 0 < c) {H : (Fin 3 → ℝ) → ℂ}
    (hH : Continuous H) :
    ∫ x : Fin 3 → ℝ, H (c • x) = ((c ^ 3)⁻¹ : ℝ) • ∫ y : Fin 3 → ℝ, H y := by
  have hc0 : c ≠ 0 := hc.ne'
  have hfin : Module.finrank ℝ (Fin 3 → ℝ) = 3 := by simp
  have hdet : LinearMap.det ((c : ℝ) • (LinearMap.id : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)))
      = c ^ 3 := by
    rw [LinearMap.det_smul, hfin]
    simp
  have hmap := Real.map_linearMap_volume_pi_eq_smul_volume_pi (f :=
    (c : ℝ) • (LinearMap.id : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ))) (by rw [hdet]; exact pow_ne_zero 3 hc0)
  have hfun : (⇑((c : ℝ) • (LinearMap.id : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ))))
      = fun x : Fin 3 → ℝ => c • x := by
    funext x
    simp
  rw [hfun] at hmap
  have habs : (|(c ^ 3)⁻¹| : ℝ) = (c ^ 3)⁻¹ := by
    rw [abs_inv, abs_of_pos (by positivity : (0:ℝ) < c ^ 3)]
  rw [hdet, habs] at hmap
  rw [← integral_map (φ := fun x : Fin 3 → ℝ => c • x)
    (by fun_prop : AEMeasurable (fun x : Fin 3 → ℝ => c • x) volume)
    hH.stronglyMeasurable.aestronglyMeasurable, hmap, integral_smul_measure,
    ENNReal.toReal_ofReal (by positivity)]

/-- Единичный куб `Q_π` открыт. -/
theorem isOpen_Q_pi : IsOpen Q_pi := by
  have h : Q_pi = ⋂ i : Fin 3, {x : X | |x i| < Real.pi} := by
    ext x
    simp [Q_pi]
  rw [h]
  exact isOpen_iInter_of_finite fun i =>
    isOpen_lt ((PiLp.continuous_apply (p := 2) (β := fun _ : Fin 3 => ℝ) i).abs)
      continuous_const

/-- Зазор между компактным носителем `g` и границей куба `Q_π`:
на носителе все координаты не превосходят `π - δ`. -/
theorem exists_gap_tsupport {g : X → ℝ} (hc : HasCompactSupport g)
    (hsupp : tsupport g ⊆ Q_pi) :
    ∃ δ > 0, ∀ y ∈ tsupport g, ∀ i, |y i| ≤ Real.pi - δ := by
  classical
  by_cases hK : (tsupport g).Nonempty
  · have hpos : ∀ i : Fin 3, ∃ δi > 0, ∀ y ∈ tsupport g, |y i| ≤ Real.pi - δi := by
      intro i
      obtain ⟨y₀, hy₀, hmax⟩ := hc.isCompact.exists_isMaxOn hK
        (f := fun y : X => |y i|) (by fun_prop)
      have hlt : |y₀ i| < Real.pi := (mem_Q_pi.mp (hsupp hy₀)) i
      refine ⟨Real.pi - |y₀ i|, by linarith, fun y hy => ?_⟩
      have h2 := hmax hy
      have h3 : Real.pi - (Real.pi - |y₀ i|) = |y₀ i| := by ring
      rw [h3]
      exact h2
    choose δi hδi hb using hpos
    refine ⟨min (δi 0) (min (δi 1) (δi 2)), lt_min (hδi 0) (lt_min (hδi 1) (hδi 2)),
      fun y hy i => ?_⟩
    have hle : min (δi 0) (min (δi 1) (δi 2)) ≤ δi i := by
      fin_cases i <;> simp
    linarith [hb i y hy, hle]
  · exact ⟨1, one_pos, fun y hy => absurd ⟨y, hy⟩ hK⟩

/-- Носитель внутри ограниченного куба `Q_π` компактен. -/
theorem hasCompactSupport_of_tsupport_subset_Q_pi {g : X → ℝ}
    (hsupp : tsupport g ⊆ Q_pi) : HasCompactSupport g := by
  have hsub : tsupport g ⊆
      (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm ''
        (Set.pi Set.univ (fun _ : Fin 3 => Icc (-Real.pi) Real.pi)) := by
    intro y hy
    refine ⟨fun i => y i, ?_, ?_⟩
    · intro i _
      have h := (mem_Q_pi.mp (hsupp hy)) i
      rw [abs_lt] at h
      exact ⟨h.1.le, h.2.le⟩
    · apply PiLp.ext
      intro i
      simp
  have hcomp : IsCompact ((EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm ''
      (Set.pi Set.univ (fun _ : Fin 3 => Icc (-Real.pi) Real.pi))) :=
    (isCompact_univ_pi fun _ => isCompact_Icc).image
      (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm.continuous
  exact hcomp.of_isClosed_subset (isClosed_tsupport g) hsub

/-- Одномерная периодизация с периодом `1` на `AddCircle 1`. -/
def perLift1 (u : ℝ → ℂ) : UnitAddCircle → ℂ := AddCircle.liftIoc (1 : ℝ) (-1/2 : ℝ) u

/-- Представитель точки `AddCircle 1` в `(-1/2, 1/2]`. -/
def perRep (t : UnitAddCircle) : ℝ :=
  (AddCircle.equivIoc (1 : ℝ) (-1/2) t : Ioc (-1/2 : ℝ) (-1/2 + 1))

theorem perRep_mem (t : UnitAddCircle) : perRep t ∈ Ioc (-1/2 : ℝ) (1/2 : ℝ) := by
  have h := (AddCircle.equivIoc (1 : ℝ) (-1/2) t).2
  simpa [perRep, show -1/2 + 1 = (1/2 : ℝ) by norm_num] using h

theorem coe_perRep (t : UnitAddCircle) : ((perRep t : ℝ) : UnitAddCircle) = t :=
  AddCircle.coe_equivIoc (p := (1 : ℝ)) (a := (-1/2 : ℝ)) (y := t)

theorem perRep_coe {x : ℝ} (hx : x ∈ Ioc (-1/2 : ℝ) (1/2 : ℝ)) :
    perRep (x : UnitAddCircle) = x := by
  have hx' : x ∈ Ioc (-1/2 : ℝ) (-1/2 + 1) := by
    rw [show -1/2 + 1 = (1/2 : ℝ) by norm_num]
    exact hx
  rw [perRep, AddCircle.equivIoc_coe_eq hx']

theorem continuousAt_perRep {t : UnitAddCircle} (ht : t ≠ (-1/2 : ℝ)) :
    ContinuousAt perRep t := by
  change ContinuousAt (fun t : UnitAddCircle =>
    ((AddCircle.equivIoc (1 : ℝ) (-1/2) t : Ioc (-1/2 : ℝ) (-1/2 + 1)) : ℝ)) t
  exact (continuous_subtype_val.continuousAt).comp
    (AddCircle.continuousAt_equivIoc (p := (1 : ℝ)) (a := (-1/2 : ℝ)) ht)

theorem perLift1_apply (u : ℝ → ℂ) (t : UnitAddCircle) :
    perLift1 u t = u (perRep t) := rfl

/-- Периодизация `g` на `(ℝ/ℤ)³`. -/
def perLift (g : X → ℝ) : UnitAddTorus (Fin 3) → ℂ :=
  fun t => perLift1 (fun y₀ => perLift1 (fun y₁ => perLift1 (fun y₂ =>
    (g ((2 * Real.pi) • !₂[y₀, y₁, y₂]) : ℂ)) (t 2)) (t 1)) (t 0)

/-- Целочисленный волновой вектор `Fin 3 → ℤ`, отвечающий `p : ℤ³`. -/
def pInt (p : Z3) : Fin 3 → ℤ :=
  @Fin.cases 2 (fun _ => ℤ) p.1
    (@Fin.cases 1 (fun _ => ℤ) p.2.1 (fun _ => p.2.2))

@[simp] theorem pInt_zero (p : Z3) : pInt p 0 = p.1 := rfl
@[simp] theorem pInt_one (p : Z3) : pInt p 1 = p.2.1 := rfl
@[simp] theorem pInt_two (p : Z3) : pInt p 2 = p.2.2 := rfl

/-- Биекция `ℤ³ ≃ (Fin 3 → ℤ)`. -/
def pIntEquiv : Z3 ≃ (Fin 3 → ℤ) where
  toFun := pInt
  invFun f := (f 0, f 1, f 2)
  left_inv p := by
    obtain ⟨a, b, c⟩ := p
    rfl
  right_inv f := by
    funext i
    fin_cases i <;> rfl

theorem pVec_eq_pInt (p : Z3) (i : Fin 3) : pVec p i = (pInt p i : ℝ) := by
  obtain ⟨a, b, c⟩ := p
  fin_cases i <;> rfl

/-- Точка `X`, отвечающая набору координат. -/
def toX (y : Fin 3 → ℝ) : X := (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm y

theorem toX_apply (y : Fin 3 → ℝ) (i : Fin 3) : toX y i = y i := by
  simp [toX]

theorem toX_smul (c : ℝ) (y : Fin 3 → ℝ) : toX (c • y) = c • toX y := by
  apply PiLp.ext
  intro i
  simp [toX]

theorem toX_vec (a b c : ℝ) : toX ![a, b, c] = !₂[a, b, c] := by
  apply PiLp.ext
  intro i
  fin_cases i <;> simp [toX]

theorem toX_eq_toLp (y : Fin 3 → ℝ) : toX y = WithLp.toLp 2 y := rfl

theorem perLift_apply (g : X → ℝ) (t : UnitAddTorus (Fin 3)) :
    perLift g t = (g ((2 * Real.pi) • !₂[perRep (t 0), perRep (t 1), perRep (t 2)]) : ℂ) := by
  simp only [perLift, perLift1_apply]

/-- Значение периодизации на фундаментальной области `(-1/2, 1/2]³`. -/
theorem perLift_coe_apply {g : X → ℝ} {y : Fin 3 → ℝ}
    (hy : ∀ i, y i ∈ Ioc (-1/2 : ℝ) (1/2 : ℝ)) :
    perLift g (fun i => (y i : UnitAddCircle)) = (g ((2 * Real.pi) • toX y) : ℂ) := by
  rw [perLift_apply]
  have hrep : ∀ i, perRep ((y i : ℝ) : UnitAddCircle) = y i := fun i => perRep_coe (hy i)
  have hvec : !₂[perRep ((y 0 : ℝ) : UnitAddCircle), perRep ((y 1 : ℝ) : UnitAddCircle),
      perRep ((y 2 : ℝ) : UnitAddCircle)] = toX y := by
    apply PiLp.ext
    intro i
    fin_cases i <;> simp [hrep, toX]
  rw [hvec]

/-- Координата `x i / (2π)` лежит в `(-1/2, 1/2]` при `x ∈ Q_π`. -/
theorem div_two_pi_mem_Ioc {x : X} (hx : x ∈ Q_pi) (i : Fin 3) :
    x i / (2 * Real.pi) ∈ Ioc (-1/2 : ℝ) (1/2 : ℝ) := by
  have h := (mem_Q_pi.mp hx) i
  rw [abs_lt] at h
  have h2π : (0:ℝ) < 2 * Real.pi := by positivity
  constructor
  · rw [lt_div_iff₀ h2π]
    linarith [h.1]
  · rw [div_le_iff₀ h2π]
    linarith [h.2]

/-- Значение периодизации в точке `x`, поднятой на тор. -/
theorem perLift_coe_eq {g : X → ℝ} {x : X} (hx : x ∈ Q_pi) :
    perLift g (fun i => (x i / (2 * Real.pi) : UnitAddCircle)) = (g x : ℂ) := by
  rw [perLift_coe_apply (fun i => div_two_pi_mem_Ioc hx i)]
  have hvec : (2 * Real.pi) • toX (fun i => x i / (2 * Real.pi)) = x := by
    apply PiLp.ext
    intro i
    simp [toX]
    field_simp
  rw [hvec]

/-- Значение монома `mFourier` на произвольной точке тора:
`mFourier n y = exp (2π I ∑ nᵢ yᵢ)`. -/
theorem mFourier_apply_eq (n : Fin 3 → ℤ) (y : Fin 3 → ℝ) :
    UnitAddTorus.mFourier n (fun i => (y i : UnitAddCircle))
      = Complex.exp (2 * Real.pi * Complex.I * ((∑ i, (n i : ℝ) * y i) : ℂ)) := by
  have hfac : ∀ i : Fin 3, fourier (n i) ((y i : ℝ) : UnitAddCircle)
      = Complex.exp (2 * Real.pi * Complex.I * ((n i : ℝ) * y i)) := by
    intro i
    rw [fourier_coe_apply]
    congr 1
    push_cast
    rw [div_one]
    ring
  show ∏ i : Fin 3, fourier (n i) ((y i : ℝ) : UnitAddCircle)
      = Complex.exp (2 * Real.pi * Complex.I * ((∑ i, (n i : ℝ) * y i) : ℂ))
  rw [Finset.prod_congr rfl fun i _ => hfac i]
  rw [← Complex.exp_sum]
  congr 1
  push_cast
  rw [Finset.mul_sum]

/-- Фундаментальная область `(-1/2, 1/2]³` в пространстве координат. -/
def boxIoc : Set (Fin 3 → ℝ) := {x | ∀ i, x i ∈ Ioc (-1/2 : ℝ) (1/2 : ℝ)}

theorem measurableSet_boxIoc : MeasurableSet boxIoc := by
  have h : boxIoc = Set.pi Set.univ (fun _ : Fin 3 => Ioc (-1/2 : ℝ) (1/2)) := by
    ext x
    simp [boxIoc]
  rw [h]
  exact MeasurableSet.univ_pi fun _ => measurableSet_Ioc

theorem eq_zero_of_notMem_Q_pi {g : X → ℝ} (hsupp : tsupport g ⊆ Q_pi) {y : X}
    (hy : y ∉ Q_pi) : g y = 0 :=
  image_eq_zero_of_notMem_tsupport fun hmem => hy (hsupp hmem)

/-- Согласование фаз: `exp (2π I ∑ (-nᵢ) xᵢ) = exp (-I p·(2πx))`. -/
theorem exp_neg_phase_eq_mFourier (p : Z3) (x : Fin 3 → ℝ) :
    Complex.exp (2 * Real.pi * Complex.I * ((∑ i, ((-(pInt p)) i : ℝ) * x i) : ℂ))
      = Complex.exp (-(Complex.I * (phasePer p (toX ((2 * Real.pi) • x)) : ℂ))) := by
  congr 1
  have hphase : phasePer p (toX ((2 * Real.pi) • x))
      = 2 * Real.pi * ∑ i : Fin 3, (pInt p i : ℝ) * x i := by
    rw [phasePer, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [pVec_eq_pInt]
    simp [toX]
    ring
  rw [hphase]
  push_cast
  have h1 : (∑ i : Fin 3, (↑((-pInt p) i) : ℂ) * ↑(x i))
      = -(∑ i : Fin 3, (↑(pInt p i) : ℂ) * ↑(x i)) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by
      rw [show (-(pInt p)) i = -(pInt p i) from rfl]
      push_cast
      ring
  rw [h1]
  ring

/-- **Коэффициент Фурье периодизации на торе и коэффициент на кубе:**
`mFourierCoeff (perLift g) n = (2π)⁻³ fourierCoeffCube g p` для `n = pInt p`.
Нормировка: мера Хаара на торе имеет полную массу `1`, а куб `(-π, π)³` --- массу
`(2π)³`. -/
theorem mFourierCoeff_perLift (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (hsupp : tsupport g ⊆ Q_pi) (p : Z3) :
    UnitAddTorus.mFourierCoeff (perLift g) (pInt p)
      = (((2 * Real.pi) ^ 3)⁻¹ : ℝ) • fourierCoeffCube g p := by
  have hphase : Continuous fun z : X => (phasePer p z : ℂ) :=
    Complex.continuous_ofReal.comp (contDiff_phasePer p).continuous
  have hHcont : Continuous (fun z : X => (g z : ℂ) *
      Complex.exp (-(Complex.I * (phasePer p z : ℂ)))) :=
    (Complex.continuous_ofReal.comp hg.continuous).mul
      (Complex.continuous_exp.comp ((continuous_const.mul hphase).neg))
  have htoX : Continuous toX :=
    (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm.continuous
  have hH'cont : Continuous (fun y : Fin 3 → ℝ => (g (toX y) : ℂ) *
      Complex.exp (-(Complex.I * (phasePer p (toX y) : ℂ)))) :=
    hHcont.comp htoX
  rw [UnitAddTorus.mFourierCoeff_eq_integral (perLift g) (pInt p) (fun _ => -1/2)]
  rw [show {x : Fin 3 → ℝ | ∀ i, x i ∈ Ioc ((-1/2 : ℝ)) ((-1/2 : ℝ) + 1)}
      = boxIoc from by
    ext x
    simp [boxIoc, show -1/2 + 1 = (1/2 : ℝ) by norm_num]]
  have hpoint : ∀ x ∈ boxIoc, UnitAddTorus.mFourier (-(pInt p)) (fun i => (x i : UnitAddCircle)) • perLift g (fun i => (x i : UnitAddCircle))
      = (g (toX ((2 * Real.pi) • x)) : ℂ) *
        Complex.exp (-(Complex.I * (phasePer p (toX ((2 * Real.pi) • x)) : ℂ))) := by
    intro x hx
    rw [smul_eq_mul, perLift_coe_apply hx, mFourier_apply_eq, exp_neg_phase_eq_mFourier,
      toX_smul, mul_comm]
  have hInd : Set.indicator boxIoc
        (fun x => UnitAddTorus.mFourier (-(pInt p)) (fun i => (x i : UnitAddCircle)) • perLift g (fun i => (x i : UnitAddCircle)))
      = fun x : Fin 3 → ℝ => (g (toX ((2 * Real.pi) • x)) : ℂ) *
        Complex.exp (-(Complex.I * (phasePer p (toX ((2 * Real.pi) • x)) : ℂ))) := by
    funext x
    by_cases hx : x ∈ boxIoc
    · rw [Set.indicator_of_mem hx, hpoint x hx]
    · rw [Set.indicator_of_notMem hx]
      have hnot : toX ((2 * Real.pi) • x) ∉ Q_pi := by
        intro hQ
        apply hx
        intro i
        have hi := (mem_Q_pi.mp hQ) i
        rw [abs_lt] at hi
        have hxco : (toX ((2 * Real.pi) • x)) i = 2 * Real.pi * x i := by
          rw [toX_apply]
          simp
        rw [hxco] at hi
        constructor
        · have h2π : (0:ℝ) < 2 * Real.pi := by positivity
          nlinarith [hi.1]
        · have h2π : (0:ℝ) < 2 * Real.pi := by positivity
          nlinarith [hi.2]
      rw [eq_zero_of_notMem_Q_pi hsupp hnot]
      simp
  calc ∫ x in boxIoc, UnitAddTorus.mFourier (-(pInt p)) (fun i => (x i : UnitAddCircle)) • perLift g (fun i => (x i : UnitAddCircle))
      = ∫ x, Set.indicator boxIoc
          (fun x => UnitAddTorus.mFourier (-(pInt p)) (fun i => (x i : UnitAddCircle)) • perLift g (fun i => (x i : UnitAddCircle))) x :=
        (integral_indicator measurableSet_boxIoc).symm
    _ = ∫ x, (g (toX ((2 * Real.pi) • x)) : ℂ) *
          Complex.exp (-(Complex.I * (phasePer p (toX ((2 * Real.pi) • x)) : ℂ))) := by
        rw [hInd]
    _ = ((2 * Real.pi) ^ 3)⁻¹ • ∫ y : Fin 3 → ℝ, (g (toX y) : ℂ) *
          Complex.exp (-(Complex.I * (phasePer p (toX y) : ℂ))) :=
        integral_comp_smul_fin3 (2 * Real.pi) (by positivity) hH'cont
    _ = ((2 * Real.pi) ^ 3)⁻¹ • ∫ z : X, (g z : ℂ) *
          Complex.exp (-(Complex.I * (phasePer p z : ℂ))) := by
        congr 1
        have hmap : Measure.map (MeasurableEquiv.toLp 2 (Fin 3 → ℝ))
            (volume : Measure (Fin 3 → ℝ)) = volume :=
          (PiLp.volume_preserving_toLp (Fin 3)).map_eq
        rw [← hmap]
        exact (integral_map_equiv (MeasurableEquiv.toLp 2 (Fin 3 → ℝ))
          (fun z : X => (g z : ℂ) * Complex.exp (-(Complex.I * (phasePer p z : ℂ))))).symm
    _ = ((2 * Real.pi) ^ 3)⁻¹ • fourierCoeffCube g p := by
        congr 1
        exact (fourierCoeffCube_eq_integral_exp g p hg hc).symm

/-- Суммируемость коэффициентов `mFourierCoeff` периодизации. -/
theorem summable_mFourierCoeff_perLift (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (hsupp : tsupport g ⊆ Q_pi) :
    Summable (UnitAddTorus.mFourierCoeff (perLift g)) := by
  have hWP := fourierCoeffCube_mem_WP g hg hc
  have hnorm : Summable (fun p : Z3 => ‖fourierCoeffCube g p‖) :=
    Summable.of_nonneg_of_le (fun p => norm_nonneg _)
      (fun p => by
        nth_rewrite 1 [← one_mul ‖fourierCoeffCube g p‖]
        exact mul_le_mul_of_nonneg_right (one_le_wPer p) (norm_nonneg _)) hWP
  have hc_s : Summable (fun p : Z3 => fourierCoeffCube g p) := hnorm.of_norm
  have hn : Summable (fun n : Fin 3 → ℤ => fourierCoeffCube g (pIntEquiv.symm n)) :=
    (pIntEquiv.symm.summable_iff (f := fun p : Z3 => fourierCoeffCube g p)).mpr hc_s
  have h1 : Summable (fun n : Fin 3 → ℤ =>
      (((2 * Real.pi) ^ 3 : ℂ)⁻¹) * fourierCoeffCube g (pIntEquiv.symm n)) :=
    hn.mul_left _
  refine h1.congr fun n => ?_
  have h := mFourierCoeff_perLift g hg hc hsupp (pIntEquiv.symm n)
  rw [show pInt (pIntEquiv.symm n) = n from pIntEquiv.apply_symm_apply n] at h
  rw [h, Complex.real_smul]
  push_cast
  ring

/-- Значение `mFourier` на `x / (2π)` есть `pWave`. -/
theorem mFourier_pWave (n : Fin 3 → ℤ) (x : X) :
    UnitAddTorus.mFourier n (fun i => (x i / (2 * Real.pi) : UnitAddCircle))
      = pWave (pIntEquiv.symm n) x := by
  rw [mFourier_apply_eq, pWave]
  congr 1
  push_cast
  have hS : (∑ i : Fin 3, (↑(n i) : ℂ) * ((↑(x i) : ℂ) / (2 * ↑Real.pi)))
      = (∑ i : Fin 3, (↑(n i) : ℂ) * ↑(x i)) / (2 * ↑Real.pi) := by
    rw [show (∑ i : Fin 3, (↑(n i) : ℂ) * ((↑(x i) : ℂ) / (2 * ↑Real.pi)))
        = ∑ i : Fin 3, ((↑(n i) : ℂ) * ↑(x i)) / (2 * ↑Real.pi) from
      Finset.sum_congr rfl fun i _ => by ring]
    rw [Finset.sum_div]
  have hS' : (∑ i : Fin 3, (↑(pVec (pIntEquiv.symm n) i) : ℂ) * ↑(x i))
      = ∑ i : Fin 3, (↑(n i) : ℂ) * ↑(x i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show pVec (pIntEquiv.symm n) i = (n i : ℝ) from by
      rw [pVec_eq_pInt, show pInt (pIntEquiv.symm n) = n from pIntEquiv.apply_symm_apply n]]
    push_cast
    rfl
  rw [hS, hS']
  field_simp

/-- Масштабирование одного члена ряда: `(2π)³ · mFourierCoeff · mFourier = c · pWave`. -/
theorem scale_mFourierCoeff_mul_perLift (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hc : HasCompactSupport g) (hsupp : tsupport g ⊆ Q_pi) (n : Fin 3 → ℤ) {x : X} :
    ((2 * Real.pi) ^ 3 : ℂ) * (UnitAddTorus.mFourierCoeff (perLift g) n •
      UnitAddTorus.mFourier n (fun i => (x i / (2 * Real.pi) : UnitAddCircle)))
      = fourierCoeffCube g (pIntEquiv.symm n) * pWave (pIntEquiv.symm n) x := by
  rw [smul_eq_mul, mFourier_pWave]
  have h := mFourierCoeff_perLift g hg hc hsupp (pIntEquiv.symm n)
  rw [show pInt (pIntEquiv.symm n) = n from pIntEquiv.apply_symm_apply n] at h
  rw [h, Complex.real_smul]
  have h2π : ((2 * Real.pi) ^ 3 : ℂ) ≠ 0 := by
    have hp : (0:ℝ) < (2 * Real.pi) ^ 3 := by positivity
    exact_mod_cast hp.ne'
  push_cast
  field_simp

/-- **Обращение ряда Фурье на кубе в 3D**: для гладкой `g` с носителем внутри
`Q_π` сумма Фурье коэффициентов `fourierCoeffCube` возвращает `(2π)³ g x`. -/
theorem continuous_perLift {g : X → ℝ} (hg : Continuous g)
    (hc : HasCompactSupport g) (hsupp : tsupport g ⊆ Q_pi) : Continuous (perLift g) := by
  obtain ⟨δ, hδ, hgap⟩ := exists_gap_tsupport hc hsupp
  set η : ℝ := min (δ / (2 * Real.pi)) (1 / 4) with hη_def
  have hη : 0 < η := lt_min (by positivity) (by norm_num)
  have hηδ : η ≤ δ / (2 * Real.pi) := min_le_left _ _
  have hη4 : η ≤ 1 / 4 := min_le_right _ _
  have hhalf : 0 < 1 / 2 - η := by linarith
  have hsupp_per : Function.support (perLift g) ⊆
      (fun y : Fin 3 → ℝ => fun i => (y i : UnitAddCircle)) ''
        {y : Fin 3 → ℝ | ∀ i, |y i| ≤ 1 / 2 - η} := by
    intro t ht
    rw [Function.mem_support] at ht
    have hrep : ∀ i, |perRep (t i)| ≤ 1 / 2 - η := by
      intro i
      by_contra h
      push Not at h
      have hg0 : g ((2 * Real.pi) • !₂[perRep (t 0), perRep (t 1), perRep (t 2)]) ≠ 0 := by
        intro h0
        exact ht (by rw [perLift_apply]; exact_mod_cast h0)
      have hmem : (2 * Real.pi) • !₂[perRep (t 0), perRep (t 1), perRep (t 2)]
          ∈ tsupport g := subset_tsupport _ (Function.mem_support.mpr hg0)
      have := hgap _ hmem i
      have hcoord : ((2 * Real.pi) • !₂[perRep (t 0), perRep (t 1), perRep (t 2)] : X) i
          = 2 * Real.pi * perRep (t i) := by
        fin_cases i <;> simp
      rw [hcoord, abs_mul, abs_of_pos (by positivity : (0:ℝ) < 2 * Real.pi)] at this
      have h2 : |perRep (t i)| ≤ 1 / 2 - δ / (2 * Real.pi) := by
        have h2π : (0:ℝ) < 2 * Real.pi := by positivity
        rw [show (1:ℝ) / 2 - δ / (2 * Real.pi) = (Real.pi - δ) / (2 * Real.pi) by
          field_simp]
        rw [le_div_iff₀ h2π]
        linarith
      linarith
    exact ⟨fun i => perRep (t i), hrep, funext fun i => coe_perRep (t i)⟩
  have hcompact : IsCompact ((fun y : Fin 3 → ℝ => fun i => (y i : UnitAddCircle)) ''
      {y : Fin 3 → ℝ | ∀ i, |y i| ≤ 1 / 2 - η}) := by
    have hbox : {y : Fin 3 → ℝ | ∀ i, |y i| ≤ 1 / 2 - η}
        = Set.pi Set.univ (fun _ : Fin 3 => Icc (-(1 / 2 - η)) (1 / 2 - η)) := by
      ext y
      simp only [Set.mem_ofPred_eq, Set.mem_pi, Set.mem_univ, forall_true_left, Set.mem_Icc,
        abs_le]
    rw [hbox]
    exact (isCompact_univ_pi fun _ => isCompact_Icc).image (by fun_prop)
  rw [continuous_iff_continuousAt]
  intro t₀
  by_cases hb : ∃ i, t₀ i = ((-1/2 : ℝ) : UnitAddCircle)
  · obtain ⟨i₀, hi₀⟩ := hb
    have hnot : t₀ ∉ (fun y : Fin 3 → ℝ => fun i => (y i : UnitAddCircle)) ''
        {y : Fin 3 → ℝ | ∀ i, |y i| ≤ 1 / 2 - η} := by
      rintro ⟨y, hy, hEq⟩
      have h1 : ((y i₀ : ℝ) : UnitAddCircle) = t₀ i₀ := by
        rw [← hEq]
      have h2 : ((y i₀ : ℝ) : UnitAddCircle) = ((1/2 : ℝ) : UnitAddCircle) := by
        rw [h1, hi₀]
        have hper := AddCircle.coe_add_period (p := (1:ℝ)) (-1/2)
        rw [show -1/2 + 1 = (1/2 : ℝ) by norm_num] at hper
        exact hper.symm
      have hy' : y i₀ ∈ Ioc (-1/2 : ℝ) (-1/2 + 1) := by
        rw [show -1/2 + 1 = (1/2 : ℝ) by norm_num]
        constructor
        · have := hy i₀
          rw [abs_le] at this
          linarith
        · have := hy i₀
          rw [abs_le] at this
          linarith
      have h3 : y i₀ = 1/2 :=
        (AddCircle.coe_eq_coe_iff_of_mem_Ioc (p := (1:ℝ)) (a := (-1/2 : ℝ)) hy'
          (by norm_num : (1/2 : ℝ) ∈ Ioc (-1/2 : ℝ) (-1/2 + 1))).mp h2
      have h4 : |y i₀| ≤ 1 / 2 - η := hy i₀
      rw [h3] at h4
      norm_num at h4
      linarith
    have hev : perLift g =ᶠ[𝓝 t₀] 0 := by
      filter_upwards [hcompact.isClosed.isOpen_compl.mem_nhds hnot] with t ht
      by_contra hne
      exact ht (hsupp_per (Function.mem_support.mpr hne))
    exact (continuousAt_const).congr hev.symm
  · have hb' : ∀ i, t₀ i ≠ ((-1/2 : ℝ) : UnitAddCircle) := fun i hi => hb ⟨i, hi⟩
    have hrep : ContinuousAt (fun t : UnitAddTorus (Fin 3) => fun i => perRep (t i)) t₀ := by
      apply continuousAt_pi.mpr
      intro i
      show ContinuousAt (perRep ∘ fun t : UnitAddTorus (Fin 3) => t i) t₀
      exact (continuousAt_perRep (hb' i)).comp (f := fun t : UnitAddTorus (Fin 3) => t i)
        (continuous_apply i).continuousAt
    have h1 : ContinuousAt (fun t : UnitAddTorus (Fin 3) =>
        (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm (fun i => perRep (t i))) t₀ :=
      (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm.continuous.continuousAt.comp hrep
    have h2 : ContinuousAt (fun t : UnitAddTorus (Fin 3) =>
        (2 * Real.pi) • (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm
          (fun i => perRep (t i))) t₀ := h1.const_smul (2 * Real.pi)
    have h3 : ContinuousAt (fun t : UnitAddTorus (Fin 3) =>
        ((g ((2 * Real.pi) • (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm
          (fun i => perRep (t i)))) : ℂ)) t₀ :=
      Complex.continuous_ofReal.continuousAt.comp (hg.continuousAt.comp h2)
    have heq : (fun t : UnitAddTorus (Fin 3) =>
        ((g ((2 * Real.pi) • (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm
          (fun i => perRep (t i)))) : ℂ)) =ᶠ[𝓝 t₀] perLift g := by
      filter_upwards with t
      rw [perLift_apply]
      have h1 : !₂[perRep (t 0), perRep (t 1), perRep (t 2)]
          = (EuclideanSpace.equiv (𝕜 := ℝ) (ι := Fin 3)).symm (fun i => perRep (t i)) := by
        congr 1
        funext i
        fin_cases i <;> simp
      rw [h1]
    exact h3.congr heq

theorem eval_per_series_fourierCoeffCube_eq_of_hasCompactSupport (g : X → ℝ)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hc : HasCompactSupport g)
    (hsupp : tsupport g ⊆ Q_pi) {x : X} (hx : x ∈ Q_pi) :
    evalPerSeries (fourierCoeffCube g) x = ((2 * Real.pi) ^ 3 : ℂ) * g x := by
  have hS := summable_mFourierCoeff_perLift g hg hc hsupp
  have hpoint := UnitAddTorus.hasSum_mFourier_series_apply_of_summable
    (f := ⟨perLift g, continuous_perLift hg.continuous hc hsupp⟩) hS
    (fun i => (x i / (2 * Real.pi) : UnitAddCircle))
  have hscaled := hpoint.mul_left (((2 * Real.pi) ^ 3 : ℂ))
  have hHas : HasSum (fun n : Fin 3 → ℤ =>
      fourierCoeffCube g (pIntEquiv.symm n) * pWave (pIntEquiv.symm n) x)
      (((2 * Real.pi) ^ 3 : ℂ) * (g x : ℂ)) := by
    have h1 := hscaled.congr_fun fun n =>
      (scale_mFourierCoeff_mul_perLift g hg hc hsupp n (x := x)).symm
    have hval : ((2 * Real.pi) ^ 3 : ℂ) *
        (⟨perLift g, continuous_perLift hg.continuous hc hsupp⟩ :
          C(UnitAddTorus (Fin 3), ℂ))
          (fun i => (x i / (2 * Real.pi) : UnitAddCircle))
        = ((2 * Real.pi) ^ 3 : ℂ) * (g x : ℂ) := by
      congr 1
      exact perLift_coe_eq hx
    rwa [hval] at h1
  have hZ : HasSum (fun p : Z3 => fourierCoeffCube g p * pWave p x)
      (((2 * Real.pi) ^ 3 : ℂ) * (g x : ℂ)) :=
    (pIntEquiv.symm.hasSum_iff (f := fun p : Z3 => fourierCoeffCube g p * pWave p x)
      (a := ((2 * Real.pi) ^ 3 : ℂ) * (g x : ℂ))).mp hHas
  exact hZ.tsum_eq


/-- **Обращение ряда Фурье на кубе в 3D**: для гладкой `g` с носителем внутри
`Q_π` сумма Фурье коэффициентов `fourierCoeffCube` возвращает `(2π)³ g x`. -/
theorem eval_per_series_fourierCoeffCube_eq (g : X → ℝ)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hsupp : tsupport g ⊆ Q_pi) {x : X} (hx : x ∈ Q_pi) :
    evalPerSeries (fourierCoeffCube g) x = ((2 * Real.pi) ^ 3 : ℂ) * g x :=
  eval_per_series_fourierCoeffCube_eq_of_hasCompactSupport g hg
    (hasCompactSupport_of_tsupport_subset_Q_pi hsupp) hsupp hx

/-! ## 14. Антипериодическое разложение гладких финитных функций

Сдвиг `g_shift x = g x · exp (-I x₀/2)` переводит периодический ряд Фурье в
антипериодический: `cgoWave n x = pWave n x · exp (I x₀/2)`, поскольку
`kVec n 0 = n.1 + 1/2`. Поэтому коэффициенты Фурье вещественной и мнимой частей
`g_shift` дают коэффициенты CGO-ряда, а нормировка `(2π)^{-3}` восстанавливает
множитель обращения Фурье на кубе. -/

/-- Сдвиг фаз: `g_shift x = g x · exp (-I x₀ / 2)`. -/
def gShift (g : X → ℝ) : X → ℂ :=
  fun x => (g x : ℂ) * Complex.exp (-(Complex.I * (x 0 : ℂ) / 2))

theorem contDiff_gShift {g : X → ℝ} (hg : ContDiff ℝ (⊤ : ℕ∞) g) :
    ContDiff ℝ (⊤ : ℕ∞) (gShift g) := by
  unfold gShift
  have hx : ContDiff ℝ (⊤ : ℕ∞) (fun x : X => (x 0 : ℂ)) := by
    have h0 : ContDiff ℝ (⊤ : ℕ∞) (fun x : X => x 0) := by fun_prop
    exact Complex.ofRealCLM.contDiff.comp h0
  have hlin : ContDiff ℝ (⊤ : ℕ∞) (fun x : X => -(Complex.I * (x 0 : ℂ) / 2)) := by
    exact ((contDiff_const.mul hx).div_const 2).neg
  exact (Complex.ofRealCLM.contDiff.comp hg).mul (Complex.contDiff_exp.comp hlin)

theorem support_gShift_subset (g : X → ℝ) :
    Function.support (gShift g) ⊆ Function.support g := by
  intro x hx
  rw [Function.mem_support] at hx ⊢
  intro h0
  apply hx
  unfold gShift
  rw [h0]
  simp

theorem tsupport_gShift_subset (g : X → ℝ) :
    tsupport (gShift g) ⊆ tsupport g :=
  closure_mono (support_gShift_subset g)

theorem support_gShift_re_subset (g : X → ℝ) :
    Function.support (fun x => (gShift g x).re) ⊆ Function.support g := by
  intro x hx
  rw [Function.mem_support] at hx ⊢
  intro h0
  apply hx
  have hz : gShift g x = 0 := by
    unfold gShift
    rw [h0]
    simp
  rw [hz]
  simp

theorem support_gShift_im_subset (g : X → ℝ) :
    Function.support (fun x => (gShift g x).im) ⊆ Function.support g := by
  intro x hx
  rw [Function.mem_support] at hx ⊢
  intro h0
  apply hx
  have hz : gShift g x = 0 := by
    unfold gShift
    rw [h0]
    simp
  rw [hz]
  simp

theorem tsupport_gShift_re_subset (g : X → ℝ) :
    tsupport (fun x => (gShift g x).re) ⊆ tsupport g :=
  closure_mono (support_gShift_re_subset g)

theorem tsupport_gShift_im_subset (g : X → ℝ) :
    tsupport (fun x => (gShift g x).im) ⊆ tsupport g :=
  closure_mono (support_gShift_im_subset g)

/-- `1 + |k(n)|² ≤ 2 (1 + |n|²)`. -/
theorem one_add_kSq_le_two_one_add_pSq (n : Z3) :
    1 + kSq n ≤ 2 * (1 + pSq n) := by
  have hsq : (0 : ℝ) ≤ ((n.1 : ℝ) - 1 / 2) ^ 2 := sq_nonneg _
  have hk : kSq n = pSq n + (n.1 : ℝ) + 1 / 4 := by
    rw [kSq, pSq, Fin.sum_univ_three, Fin.sum_univ_three]
    simp only [kVec_zero, kVec_one, kVec_two, pVec_zero, pVec_one, pVec_two]
    ring
  have hp : pSq n = (n.1 : ℝ) ^ 2 + (n.2.1 : ℝ) ^ 2 + (n.2.2 : ℝ) ^ 2 := by
    rw [pSq, Fin.sum_univ_three]
    simp only [pVec_zero, pVec_one, pVec_two]
  nlinarith

theorem wAntiS_le_two_pow_mul_wPerS (s : ℕ) (n : Z3) :
    wAntiS s n ≤ 2 ^ s * wPerS s n := by
  rw [wAntiS, wPerS]
  have h : 1 + kSq n ≤ 2 * (1 + pSq n) := one_add_kSq_le_two_one_add_pSq n
  have h0 : (0 : ℝ) ≤ 1 + kSq n := by linarith [kSq_nonneg n]
  have h1 : (0 : ℝ) ≤ 1 + pSq n := by
    have := Finset.sum_nonneg (s := Finset.univ) fun i (_ : i ∈ Finset.univ) => sq_nonneg (pVec n i)
    rw [pSq]
    linarith
  calc 2 ^ s * (1 + kSq n) ^ s ≤ 2 ^ s * (2 * (1 + pSq n)) ^ s := by
        gcongr
    _ = 2 ^ s * (2 ^ s * (1 + pSq n) ^ s) := by rw [mul_pow]
    _ = 2 ^ s * (2 ^ s * (1 + pSq n) ^ s) := rfl

/-- Из суммируемости с весом `wPerS s` следует `WA s`. -/
theorem WA_of_summable_wPerS {s : ℕ} {c : Z3 → ℂ}
    (h : Summable fun n => wPerS s n * ‖c n‖) : WA s c := by
  rw [WA]
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    (fun n => ?_) (h.mul_left (2 ^ s))
  calc wAntiS s n * ‖c n‖ ≤ (2 ^ s * wPerS s n) * ‖c n‖ :=
        mul_le_mul_of_nonneg_right (wAntiS_le_two_pow_mul_wPerS s n) (norm_nonneg _)
    _ = 2 ^ s * (wPerS s n * ‖c n‖) := by ring

theorem one_le_wPerS (s : ℕ) (n : Z3) : 1 ≤ wPerS s n := by
  rw [wPerS]
  have h1 : (1 : ℝ) ≤ 2 ^ s := one_le_pow₀ (by norm_num)
  have hp : (0 : ℝ) ≤ pSq n :=
    Finset.sum_nonneg (s := Finset.univ) fun i (_ : i ∈ Finset.univ) => sq_nonneg (pVec n i)
  have h2 : (1 : ℝ) ≤ (1 + pSq n) ^ s := one_le_pow₀ (by linarith)
  calc (1 : ℝ) = 1 * 1 := by norm_num
    _ ≤ 2 ^ s * (1 + pSq n) ^ s := by gcongr

theorem summable_norm_of_wPerS {s : ℕ} {c : Z3 → ℂ}
    (h : Summable fun n => wPerS s n * ‖c n‖) : Summable fun n => ‖c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) h
  nth_rewrite 1 [← one_mul ‖c n‖]
  exact mul_le_mul_of_nonneg_right (one_le_wPerS s n) (norm_nonneg _)

/-- `cgoWave 0 x = exp (I x₀ / 2)`. -/
theorem cgoWave_zero (x : X) :
    cgoWave 0 x = Complex.exp (Complex.I * (x 0 : ℂ) / 2) := by
  rw [cgoWave]
  congr 1
  rw [kDot, Fin.sum_univ_three]
  simp only [kVec_zero, kVec_one, kVec_two]
  norm_num
  ring

/-- Разложение CGO-ряда по периодическому ряду:
`evalCGOSeries c x = exp (I x₀/2) · evalPerSeries c x`. -/
theorem evalCGOSeries_eq_exp_mul_evalPerSeries (c : Z3 → ℂ) (x : X) :
    evalCGOSeries c x
      = Complex.exp (Complex.I * (x 0 : ℂ) / 2) * evalPerSeries c x := by
  have h1 : ∀ n : Z3, cgoWave n x = pWave n x * cgoWave 0 x := by
    intro n
    rw [cgoWave_eq_pWave_mul n n x, sub_self]
  calc evalCGOSeries c x = ∑' n, c n * cgoWave n x := rfl
    _ = ∑' n, c n * (pWave n x * cgoWave 0 x) := by
          exact tsum_congr fun n => by rw [h1 n]
    _ = ∑' n, (c n * pWave n x) * cgoWave 0 x := by
          exact tsum_congr fun n => by ring
    _ = (∑' n, c n * pWave n x) * cgoWave 0 x := tsum_mul_right
    _ = evalPerSeries c x * cgoWave 0 x := rfl
    _ = evalPerSeries c x * Complex.exp (Complex.I * (x 0 : ℂ) / 2) := by rw [cgoWave_zero]
    _ = Complex.exp (Complex.I * (x 0 : ℂ) / 2) * evalPerSeries c x := by ring

/-- Линейность `evalPerSeries` по сумме. -/
theorem evalPerSeries_add {a b : Z3 → ℂ}
    (ha : Summable fun n => ‖a n‖) (hb : Summable fun n => ‖b n‖) (x : X) :
    evalPerSeries (a + b) x = evalPerSeries a x + evalPerSeries b x := by
  have hta : Summable fun n => a n * pWave n x := by
    refine Summable.of_norm_bounded ha fun n => ?_
    rw [norm_mul, norm_pWave, mul_one]
  have htb : Summable fun n => b n * pWave n x := by
    refine Summable.of_norm_bounded hb fun n => ?_
    rw [norm_mul, norm_pWave, mul_one]
  rw [evalPerSeries, evalPerSeries, evalPerSeries, ← hta.tsum_add htb]
  exact tsum_congr fun n => by rw [Pi.add_apply, add_mul]

/-- Однородность `evalPerSeries` по постоянному множителю. -/
theorem evalPerSeries_smul (k : ℂ) (d : Z3 → ℂ) (x : X) :
    evalPerSeries (fun n => k * d n) x = k * evalPerSeries d x := by
  rw [evalPerSeries, evalPerSeries, ← tsum_mul_left]
  exact tsum_congr fun n => by ring

/-- `exp (I x₀/2) · g_shift x = g x`. -/
theorem exp_mul_gShift (g : X → ℝ) (x : X) :
    Complex.exp (Complex.I * (x 0 : ℂ) / 2) * gShift g x = (g x : ℂ) := by
  unfold gShift
  have hexp : Complex.exp (Complex.I * (x 0 : ℂ) / 2)
      * Complex.exp (-(Complex.I * (x 0 : ℂ) / 2)) = 1 := by
    rw [← Complex.exp_add]
    have h : Complex.I * (x 0 : ℂ) / 2 + -(Complex.I * (x 0 : ℂ) / 2) = 0 := by ring
    rw [h, Complex.exp_zero]
  calc Complex.exp (Complex.I * (x 0 : ℂ) / 2) * ((g x : ℂ) * Complex.exp (-(Complex.I * (x 0 : ℂ) / 2)))
      = (g x : ℂ) * (Complex.exp (Complex.I * (x 0 : ℂ) / 2)
          * Complex.exp (-(Complex.I * (x 0 : ℂ) / 2))) := by ring
    _ = (g x : ℂ) := by rw [hexp, mul_one]

/-- `re + I im = z`. -/
theorem re_add_I_im (z : ℂ) : (z.re : ℂ) + Complex.I * (z.im : ℂ) = z := by
  rw [mul_comm, Complex.re_add_im]

/-- **L1.1.** Для гладкой `g : X → ℝ` с носителем внутри куба `Q_π` и любого `s`
существуют антипериодические коэффициенты `c ∈ WA s`, для которых CGO-ряд
совпадает с `g` на кубе. -/
theorem smooth_compact_mem_wAntiS (g : X → ℝ) (hg : ContDiff ℝ (⊤ : ℕ∞) g)
    (hsupp : tsupport g ⊆ Q_pi) (s : ℕ) :
    ∃ c : Z3 → ℂ, WA s c ∧ ∀ x ∈ Q_pi, evalCGOSeries c x = (g x : ℂ) := by
  have hgs : ContDiff ℝ (⊤ : ℕ∞) (gShift g) := contDiff_gShift hg
  have hre_s : ContDiff ℝ (⊤ : ℕ∞) (fun x => (gShift g x).re) :=
    Complex.reCLM.contDiff.comp hgs
  have him_s : ContDiff ℝ (⊤ : ℕ∞) (fun x => (gShift g x).im) :=
    Complex.imCLM.contDiff.comp hgs
  have hre_supp : tsupport (fun x => (gShift g x).re) ⊆ Q_pi :=
    (tsupport_gShift_re_subset g).trans hsupp
  have him_supp : tsupport (fun x => (gShift g x).im) ⊆ Q_pi :=
    (tsupport_gShift_im_subset g).trans hsupp
  have hre_c : HasCompactSupport (fun x => (gShift g x).re) :=
    hasCompactSupport_of_tsupport_subset_Q_pi hre_supp
  have him_c : HasCompactSupport (fun x => (gShift g x).im) :=
    hasCompactSupport_of_tsupport_subset_Q_pi him_supp
  have hre_W : Summable fun n => wPerS s n * ‖fourierCoeffCube (fun x => (gShift g x).re) n‖ :=
    fourierCoeffCube_mem_WPerS s _ hre_s hre_c
  have him_W : Summable fun n => wPerS s n * ‖fourierCoeffCube (fun x => (gShift g x).im) n‖ :=
    fourierCoeffCube_mem_WPerS s _ him_s him_c
  refine ⟨fun n => ((2 * Real.pi) ^ 3 : ℂ)⁻¹
      * (fourierCoeffCube (fun x => (gShift g x).re) n
        + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n), ?_, ?_⟩
  · have h1 : WA s (fourierCoeffCube (fun x => (gShift g x).re)) := WA_of_summable_wPerS hre_W
    have h2 : WA s (fourierCoeffCube (fun x => (gShift g x).im)) := WA_of_summable_wPerS him_W
    have h3 : WA s (fun n => Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) := by
      have h := WA_smul Complex.I h2
      have hfun : (fun n => Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n)
          = Complex.I • fourierCoeffCube (fun x => (gShift g x).im) := by
        funext n
        rw [Pi.smul_apply, smul_eq_mul]
      rw [hfun]
      exact h
    have h4 : WA s (fun n => fourierCoeffCube (fun x => (gShift g x).re) n
        + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) := WA_add h1 h3
    have h5 := WA_smul (((2 * Real.pi) ^ 3 : ℂ)⁻¹) h4
    have hfun : (fun n => ((2 * Real.pi) ^ 3 : ℂ)⁻¹
        * (fourierCoeffCube (fun x => (gShift g x).re) n
          + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n))
        = ((2 * Real.pi) ^ 3 : ℂ)⁻¹
          • (fun n => fourierCoeffCube (fun x => (gShift g x).re) n
            + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) := by
      funext n
      rw [Pi.smul_apply, smul_eq_mul]
    rw [hfun]
    exact h5
  · intro x hx
    have hre_n : Summable fun n => ‖fourierCoeffCube (fun x => (gShift g x).re) n‖ :=
      summable_norm_of_wPerS hre_W
    have him_n : Summable fun n => ‖fourierCoeffCube (fun x => (gShift g x).im) n‖ :=
      summable_norm_of_wPerS him_W
    have hIb_n : Summable fun n => ‖Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n‖ := by
      simpa only [norm_mul, Complex.norm_I, one_mul] using him_n
    have hE1 : evalPerSeries (fun n => fourierCoeffCube (fun x => (gShift g x).re) n
          + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) x
        = evalPerSeries (fourierCoeffCube (fun x => (gShift g x).re)) x
          + evalPerSeries (fun n => Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) x :=
      evalPerSeries_add hre_n hIb_n x
    have hE2 : evalPerSeries (fun n => Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) x
        = Complex.I * evalPerSeries (fourierCoeffCube (fun x => (gShift g x).im)) x :=
      evalPerSeries_smul Complex.I _ x
    have hE3 : evalPerSeries (fun n => ((2 * Real.pi) ^ 3 : ℂ)⁻¹
          * (fourierCoeffCube (fun x => (gShift g x).re) n
            + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n)) x
        = ((2 * Real.pi) ^ 3 : ℂ)⁻¹
          * evalPerSeries (fun n => fourierCoeffCube (fun x => (gShift g x).re) n
            + Complex.I * fourierCoeffCube (fun x => (gShift g x).im) n) x :=
      evalPerSeries_smul _ _ x
    have hE4 : evalPerSeries (fourierCoeffCube (fun x => (gShift g x).re)) x
        = ((2 * Real.pi) ^ 3 : ℂ) * ((gShift g x).re : ℂ) :=
      eval_per_series_fourierCoeffCube_eq _ hre_s hre_supp hx
    have hE5 : evalPerSeries (fourierCoeffCube (fun x => (gShift g x).im)) x
        = ((2 * Real.pi) ^ 3 : ℂ) * ((gShift g x).im : ℂ) :=
      eval_per_series_fourierCoeffCube_eq _ him_s him_supp hx
    rw [evalCGOSeries_eq_exp_mul_evalPerSeries, hE3, hE1, hE2, hE4, hE5]
    have h2pi : ((2 * Real.pi) ^ 3 : ℂ) ≠ 0 := by
      have hp : (0 : ℝ) < (2 * Real.pi) ^ 3 := by positivity
      exact_mod_cast hp.ne'
    have hsplit : ((2 * Real.pi) ^ 3 : ℂ)⁻¹
        * (((2 * Real.pi) ^ 3 : ℂ) * ((gShift g x).re : ℂ)
          + Complex.I * (((2 * Real.pi) ^ 3 : ℂ) * ((gShift g x).im : ℂ)))
        = (gShift g x) := by
      rw [show gShift g x = ((gShift g x).re : ℂ) + Complex.I * ((gShift g x).im : ℂ)
        from (re_add_I_im _).symm]
      field_simp
      rw [show (↑(gShift g x).re + Complex.I * ↑(gShift g x).im) = gShift g x
        from re_add_I_im _]
      exact re_add_I_im _
    rw [hsplit]
    exact exp_mul_gShift g x

end

end Tev.L01.Continuum.Calderon