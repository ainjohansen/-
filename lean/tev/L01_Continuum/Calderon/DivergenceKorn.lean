import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.Alessandrini

/-!
# S2.2: теорема о дивергенции для гладких финитных полей

Первый ключевой шаг к `korn_first_inequality` (стадия S2 пайплайна C.6):
для гладкого финитного векторного поля `φ : ℝⁿ⁺¹ → ℝⁿ⁺¹`

`∫ x, ∑ᵢ ∂ᵢ φᵢ = 0`.

Доказательство использует уже готовую в Mathlib теорему о дивергенции
для прямоугольных брусов
`MeasureTheory.integral_divergence_of_hasFDerivAt_off_countable`:
носитель поля компактен, поэтому его можно поместить в брус `[-R, R]`,
на границах которого поле равно нулю, и все граничные члены исчезают.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.setOption false
set_option maxHeartbeats 2000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-- Для гладкого финитного поля `φ : ℝⁿ⁺¹ → ℝⁿ⁺¹` интеграл его дивергенции
`∑ᵢ ∂ᵢ φᵢ` равен нулю. -/
theorem integral_div_eq_zero_pi {n : ℕ} (φ : (Fin (n + 1) → ℝ) → (Fin (n + 1) → ℝ))
    (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) (hc : HasCompactSupport φ) :
    ∫ y, ∑ i, fderiv ℝ (fun z => φ z i) y (Pi.single i 1) = 0 := by
  classical
  obtain ⟨r, hr⟩ := hc.isCompact.isBounded.subset_closedBall (0 : Fin (n + 1) → ℝ)
  set R : ℝ := max r 0 + 1 with hRdef
  have hlt' : r < R := by
    have h0 : r ≤ max r 0 := le_max_left _ _
    linarith
  have hsub : tsupport φ ⊆ Set.pi univ (fun _ : Fin (n + 1) => Set.Ioo (-R) R) := by
    intro x hx i
    have h1 : x ∈ Metric.closedBall (0 : Fin (n + 1) → ℝ) r := hr hx
    rw [Metric.mem_closedBall, dist_zero_right] at h1
    have hlt : ‖x‖ < R := lt_of_le_of_lt h1 hlt'
    have h2 : ‖x i‖ ≤ ‖x‖ := norm_le_pi_norm x i
    rw [Real.norm_eq_abs] at h2
    exact fun _ => abs_lt.mp (lt_of_le_of_lt h2 hlt)
  have hRpos : 0 < R := by
    have h0 : (0 : ℝ) ≤ max r 0 := le_max_right _ _
    linarith
  have hle : (fun _ : Fin (n + 1) => -R) ≤ fun _ => R := fun i =>
    show -R ≤ R by linarith
  have hφdiff : ∀ x, DifferentiableAt ℝ φ x := fun x =>
    (hφ.differentiable (by simp)).differentiableAt
  -- подынтегральное выражение дивергенции
  set F : (Fin (n + 1) → ℝ) → ℝ :=
    fun y => ∑ i, fderiv ℝ (fun z => φ z i) y (Pi.single i 1) with hF
  have hFcont : Continuous F := by
    rw [hF]
    apply continuous_finsetSum
    intro i _
    have hfd : Continuous fun y => fderiv ℝ φ y := hφ.continuous_fderiv (by simp)
    have hev : Continuous fun y => fderiv ℝ φ y (Pi.single i 1) :=
      hfd.clm_apply continuous_const
    have hproj : Continuous fun v : Fin (n + 1) → ℝ => v i := continuous_apply i
    have hcomp : (fun y => fderiv ℝ (fun z => φ z i) y (Pi.single i 1))
        = fun y => (fderiv ℝ φ y (Pi.single i 1)) i := by
      funext y
      rw [fderiv_apply (hφdiff y) i]
      rfl
    rw [hcomp]
    exact hproj.comp hev
  have hFint : IntegrableOn F (Set.Icc (fun _ : Fin (n + 1) => -R) (fun _ => R)) :=
    hFcont.continuousOn.integrableOn_compact isCompact_Icc
  have hmain := integral_divergence_of_hasFDerivAt_off_countable' (n := n)
    (a := fun _ : Fin (n + 1) => -R) (b := fun _ => R) hle
    (fun i y => φ y i) (fun i y => fderiv ℝ (fun z => φ z i) y)
    (∅ : Set (Fin (n + 1) → ℝ)) countable_empty
    (fun i => (continuous_apply i).comp hφ.continuous |>.continuousOn)
    (fun x _ i => by
      have h := ((differentiable_apply (𝕜 := ℝ) i).differentiableAt.comp x (hφdiff x)).hasFDerivAt
      convert h using 2 <;> rfl)
    hFint
  have hface_upper : ∀ i : Fin (n + 1),
      (∫ x in Set.Icc ((fun _ : Fin (n + 1) => -R) ∘ i.succAbove)
          ((fun _ => R) ∘ i.succAbove), φ (Fin.insertNth i R x) i) = 0 := by
    intro i
    have hzero : ∀ x, φ (Fin.insertNth i R x) i = 0 := by
      intro x
      by_contra hne
      have hmem : Fin.insertNth i R x ∈ tsupport φ :=
        subset_tsupport φ (by
          simp only [Function.mem_support]
          exact fun h => hne (congrFun h i))
      have hb := (hsub hmem i (mem_univ i)).2
      rw [Fin.insertNth_apply_same] at hb
      exact lt_irrefl R hb
    simp [hzero]
  have hface_lower : ∀ i : Fin (n + 1),
      (∫ x in Set.Icc ((fun _ : Fin (n + 1) => -R) ∘ i.succAbove)
          ((fun _ => R) ∘ i.succAbove), φ (Fin.insertNth i (-R) x) i) = 0 := by
    intro i
    have hzero : ∀ x, φ (Fin.insertNth i (-R) x) i = 0 := by
      intro x
      by_contra hne
      have hmem : Fin.insertNth i (-R) x ∈ tsupport φ :=
        subset_tsupport φ (by
          simp only [Function.mem_support]
          exact fun h => hne (congrFun h i))
      have hb := (hsub hmem i (mem_univ i)).1
      rw [Fin.insertNth_apply_same] at hb
      exact lt_irrefl (-R) hb
    simp [hzero]
  have hzero : ∫ x in Set.Icc (fun _ : Fin (n + 1) => -R) (fun _ => R), F x = 0 :=
    hmain.trans (by simp only [hface_upper, hface_lower, sub_self, Finset.sum_const_zero])
  have hfinal : ∫ y, F y = 0 := by
    rw [← hzero]
    exact (setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
      have hxout : x ∉ tsupport φ := by
        intro hmem
        exact hx ⟨Pi.le_def.mpr fun i => le_of_lt (hsub hmem i (mem_univ i)).1,
          Pi.le_def.mpr fun i => le_of_lt (hsub hmem i (mem_univ i)).2⟩
      have hopen : (tsupport φ)ᶜ ∈ 𝓝 x :=
        (isClosed_tsupport φ).isOpen_compl.mem_nhds hxout
      have hev : φ =ᶠ[𝓝 x] 0 := by
        filter_upwards [hopen] with z hz
        by_contra hne
        exact hz (subset_tsupport φ (by simpa [Function.mem_support, Pi.zero_apply] using hne))
      have hcoord : ∀ i, fderiv ℝ (fun z => φ z i) x = 0 := by
        intro i
        have h2 : (fun z => φ z i) =ᶠ[𝓝 x] 0 := hev.mono fun z hz => by
          rw [Pi.zero_apply] at hz ⊢
          exact congrFun (by simpa using hz) i
        rw [h2.fderiv_eq]
        simp
      simp [F, hcoord]).symm
  show ∫ y, F y = 0
  exact hfinal

/-- Перенос на `X = EuclideanSpace ℝ (Fin 3)`: для гладкого финитного поля
`w : X → X` интеграл дивергенции `∑ᵢ ∂ᵢ wᵢ` равен нулю.

`eL = EuclideanSpace.equiv` — линейная изометрическая эквивалентность
`X ≃L[ℝ] ℝ³`, сохраняющая меру Лебега (`PiLp.volume_preserving_ofLp`).
Временно поднимаем порядок с `ℝ³` на `X` через `Preorder.lift eL` и
применяем `MeasureTheory.integral_divergence_of_hasFDerivAt_off_countable_of_equiv`. -/
theorem integral_div_eq_zero (w : X → X)
    (hw : ContDiff ℝ (⊤ : ℕ∞) w) (hc : HasCompactSupport w) :
    ∫ x, ∑ i, fderiv ℝ (fun y => w y i) x (coordVector i) = 0 := by
  classical
  let eL : X ≃L[ℝ] (Fin 3 → ℝ) := EuclideanSpace.equiv (Fin 3) ℝ
  have he_vol : MeasurePreserving eL volume volume := by
    simpa only [eL, EuclideanSpace.equiv, PiLp.coe_continuousLinearEquiv] using
      (PiLp.volume_preserving_ofLp (ι := Fin 3))
  let : Preorder X := Preorder.lift eL
  obtain ⟨r, hr⟩ := hc.isCompact.isBounded.subset_closedBall (0 : X)
  set R : ℝ := max r 0 + 1 with hRdef
  have hlt' : r < R := by
    have h0 : r ≤ max r 0 := le_max_left _ _
    linarith
  have hRpos : 0 < R := by
    have h0 : (0 : ℝ) ≤ max r 0 := le_max_right _ _
    linarith
  have hcoord : ∀ z : X, z ∈ tsupport w → ∀ i, |z i| < R := by
    intro z hz i
    have h1 : z ∈ Metric.closedBall (0 : X) r := hr hz
    rw [Metric.mem_closedBall, dist_zero_right] at h1
    have hlt : ‖z‖ < R := lt_of_le_of_lt h1 hlt'
    have h2 : ‖z i‖ ≤ ‖z‖ := PiLp.norm_apply_le z i
    rw [Real.norm_eq_abs] at h2
    exact lt_of_le_of_lt h2 hlt
  set a : X := eL.symm (fun _ : Fin 3 => -R) with ha
  set b : X := eL.symm (fun _ => R) with hb
  have hea : eL a = fun _ => -R := by
    rw [ha]; exact ContinuousLinearEquiv.apply_symm_apply _ _
  have heb : eL b = fun _ => R := by
    rw [hb]; exact ContinuousLinearEquiv.apply_symm_apply _ _
  have hle : a ≤ b := by
    show eL a ≤ eL b
    rw [hea, heb]
    intro i
    linarith
  have hw_diff : ∀ x, DifferentiableAt ℝ w x := fun x =>
    (hw.differentiable (by simp)).differentiableAt
  -- подынтегральное выражение дивергенции
  set DF : X → ℝ :=
    fun y => ∑ i, fderiv ℝ (fun z => w z i) y (coordVector i) with hDF
  have hFcont : Continuous DF := by
    rw [hDF]
    apply continuous_finsetSum
    intro i _
    have hfd : Continuous fun y => fderiv ℝ w y := hw.continuous_fderiv (by simp)
    have hev : Continuous fun y => fderiv ℝ w y (coordVector i) :=
      hfd.clm_apply continuous_const
    have hproj : Continuous fun v : X => v i :=
      (contDiff_piLp_apply (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ) (n := ⊤) (i := i)).continuous
    have hcomp : (fun y => fderiv ℝ (fun z => w z i) y (coordVector i))
        = fun y => (fderiv ℝ w y (coordVector i)) i := by
      funext y
      have hd : fderiv ℝ (fun z => w z i) y
          = (PiLp.proj 2 (fun _ : Fin 3 => ℝ) i) ∘L fderiv ℝ w y := by
        have hfd : fderiv ℝ (fun f : X => f i) (w y)
            = PiLp.proj 2 (fun _ : Fin 3 => ℝ) i :=
          (PiLp.hasFDerivAt_apply (p := 2) (E := fun _ : Fin 3 => ℝ) (w y) i).fderiv
        have hc' := fderiv_comp (f := w) (g := fun f : X => f i) (x := y)
          (PiLp.hasFDerivAt_apply (p := 2) (E := fun _ : Fin 3 => ℝ) (w y) i).differentiableAt
          (hw_diff y)
        rw [hfd] at hc'
        exact hc'
      rw [hd]
      rfl
    rw [hcomp]
    exact hproj.comp hev
  have hsingle : ∀ i : Fin 3, eL.symm (Pi.single i 1) = coordVector i := by
    intro i
    show WithLp.toLp 2 (Pi.single i 1) = PiLp.single 2 i 1
    rw [PiLp.toLp_single]
  have hIcc : Set.Icc a b = eL ⁻¹' Set.Icc (eL a) (eL b) := rfl
  have hcompact : IsCompact (Set.Icc a b) := by
    rw [hIcc]
    exact eL.toHomeomorph.isClosedEmbedding.isCompact_preimage isCompact_Icc
  have hFint : IntegrableOn DF (Set.Icc a b) :=
    hFcont.continuousOn.integrableOn_compact hcompact
  have hmain := integral_divergence_of_hasFDerivAt_off_countable_of_equiv (n := 2)
    eL (fun _ _ => Iff.rfl) he_vol
    (fun i y => w y i) (fun i y => fderiv ℝ (fun z => w z i) y)
    (∅ : Set X) countable_empty a b hle
    (fun i => ((continuous_apply i).comp
      ((PiLp.contDiff_ofLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ) (n := ⊤)).continuous.comp
        hw.continuous)).continuousOn)
    (fun x _ i => by
      have h := (PiLp.hasFDerivAt_apply (p := 2) (E := fun _ : Fin 3 => ℝ) (w x) i).comp x
        (hw_diff x).hasFDerivAt
      have hd : fderiv ℝ (fun z => w z i) x
          = (PiLp.proj 2 (fun _ : Fin 3 => ℝ) i) ∘L fderiv ℝ w x := by
        have hfd : fderiv ℝ (fun f : X => f i) (w x)
            = PiLp.proj 2 (fun _ : Fin 3 => ℝ) i :=
          (PiLp.hasFDerivAt_apply (p := 2) (E := fun _ : Fin 3 => ℝ) (w x) i).fderiv
        have hc' := fderiv_comp (f := w) (g := fun f : X => f i) (x := x)
          (PiLp.hasFDerivAt_apply (p := 2) (E := fun _ : Fin 3 => ℝ) (w x) i).differentiableAt
          (hw_diff x)
        rw [hfd] at hc'
        exact hc'
      rw [hd]
      exact h)
    DF (fun x => by simp only [hDF, hsingle]) hFint
  have hface_upper : ∀ i : Fin 3,
      (∫ x in Set.Icc (eL a ∘ i.succAbove) (eL b ∘ i.succAbove),
          w (eL.symm (Fin.insertNth i (eL b i) x)) i) = 0 := by
    intro i
    have hzero : ∀ x, w (eL.symm (Fin.insertNth i (eL b i) x)) i = 0 := by
      intro x
      by_contra hne
      have hmem : eL.symm (Fin.insertNth i (eL b i) x) ∈ tsupport w :=
        subset_tsupport w (by
          simp only [Function.mem_support]
          exact fun h => hne (by simpa using congrArg (fun v : X => v i) h))
      have hb := hcoord _ hmem i
      have hzi : (eL.symm (Fin.insertNth i (eL b i) x)) i = R := by
        show eL (eL.symm (Fin.insertNth i (eL b i) x)) i = R
        rw [ContinuousLinearEquiv.apply_symm_apply, Fin.insertNth_apply_same, heb]
      rw [hzi, abs_of_pos hRpos] at hb
      exact lt_irrefl R hb
    simp [hzero]
  have hface_lower : ∀ i : Fin 3,
      (∫ x in Set.Icc (eL a ∘ i.succAbove) (eL b ∘ i.succAbove),
          w (eL.symm (Fin.insertNth i (eL a i) x)) i) = 0 := by
    intro i
    have hzero : ∀ x, w (eL.symm (Fin.insertNth i (eL a i) x)) i = 0 := by
      intro x
      by_contra hne
      have hmem : eL.symm (Fin.insertNth i (eL a i) x) ∈ tsupport w :=
        subset_tsupport w (by
          simp only [Function.mem_support]
          exact fun h => hne (by simpa using congrArg (fun v : X => v i) h))
      have hb := hcoord _ hmem i
      have hzi : (eL.symm (Fin.insertNth i (eL a i) x)) i = -R := by
        show eL (eL.symm (Fin.insertNth i (eL a i) x)) i = -R
        rw [ContinuousLinearEquiv.apply_symm_apply, Fin.insertNth_apply_same, hea]
      rw [hzi, abs_neg, abs_of_pos hRpos] at hb
      exact lt_irrefl R hb
    simp [hzero]
  have hzero : ∫ x in Set.Icc a b, DF x = 0 := by
    rw [hDF, hmain]
    simp only [hface_upper, hface_lower, sub_self, Finset.sum_const_zero]
  have hmemIcc : ∀ x : X, x ∈ Set.Icc a b ↔ ∀ i, -R ≤ x i ∧ x i ≤ R := by
    intro x
    show eL a ≤ eL x ∧ eL x ≤ eL b ↔ _
    rw [hea, heb]
    simp only [Pi.le_def]
    exact ⟨fun h i => ⟨h.1 i, h.2 i⟩, fun h => ⟨fun i => (h i).1, fun i => (h i).2⟩⟩
  have hfinal : ∫ y, DF y = 0 := by
    rw [← hzero]
    exact (setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => by
      have hxout : x ∉ tsupport w := by
        intro hmem
        apply hx
        rw [hmemIcc]
        exact fun i => let h := abs_lt.mp (hcoord x hmem i); ⟨le_of_lt h.1, le_of_lt h.2⟩
      have hopen : (tsupport w)ᶜ ∈ 𝓝 x :=
        (isClosed_tsupport w).isOpen_compl.mem_nhds hxout
      have hev : w =ᶠ[𝓝 x] 0 := by
        filter_upwards [hopen] with z hz
        by_contra hne
        exact hz (subset_tsupport w (by simpa [Function.mem_support, Pi.zero_apply] using hne))
      have hcoord0 : ∀ i, fderiv ℝ (fun z => w z i) x = 0 := by
        intro i
        have h2 : (fun z => w z i) =ᶠ[𝓝 x] 0 := hev.mono fun z hz => by
          have h : w z i = (0 : X) i := congrArg (fun v : X => v i) hz
          simpa using h
        rw [h2.fderiv_eq]
        simp
      simp [DF, hcoord0]).symm
  show ∫ y, DF y = 0
  exact hfinal

/-- Дивергенция гладкого финитного поля `u : X → X` финитна:
`tsupport (∑ k ∂ₖuₖ) ⊆ tsupport u`, так как носитель производной лежит в
замыкании носителя функции (`tsupport_fderiv_apply_subset`). -/
theorem hasCompactSupport_div (u : X → X) (hc : HasCompactSupport u) :
    HasCompactSupport (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k)) := by
  have hsub : tsupport (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k))
      ⊆ tsupport u := by
    apply closure_minimal _ (isClosed_tsupport u)
    intro x hx
    simp only [Function.mem_support, ne_eq] at hx
    obtain ⟨k, _, hkx⟩ : ∃ k ∈ Finset.univ, fderiv ℝ (fun z => u z k) x (coordVector k) ≠ 0 := by
      by_contra h
      push Not at h
      exact hx (Finset.sum_eq_zero h)
    exact (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := fun z => u z k)
        (v := coordVector k)).trans
      (tsupport_comp_subset (g := fun v : X => v k) (by simp) u)
      (subset_tsupport _ (by simpa [Function.mem_support] using hkx))
  exact hc.of_isClosed_subset (isClosed_tsupport _) hsub

/-- Цепное правило для координатной функции на `X = WithLp 2`: производная
`∂ₖuᵢ` равна проекции `k` производной `fderiv u`, применённой к вектору. -/
theorem fderiv_coord (u : X → X) (hu : ∀ x, DifferentiableAt ℝ u x) (k : Fin 3) (x : X) :
    fderiv ℝ (fun z => u z k) x
      = (PiLp.proj 2 (fun _ : Fin 3 => ℝ) k) ∘L fderiv ℝ u x := by
  have h := (PiLp.hasFDerivAt_apply (p := 2) (E := fun _ : Fin 3 => ℝ) (u x) k).comp x
    (hu x).hasFDerivAt
  have hfun : (fun z => u z k) = ((fun f : X => f k) ∘ u) := rfl
  rw [hfun]
  exact h.fderiv

/-- Для гладкого финитного поля `u : X → X`:
`∫ (div u)² = -∫ u · ∇(div u)`.

Получается из `integral_div_eq_zero` для поля `x ↦ (div u x) • u x` и правила
произведения `fderiv_fun_mul` (вторые производные не нужны; они понадобятся
на следующем шаге, для `∫ ∑ᵢⱼ ∂ⱼuᵢ ∂ᵢuⱼ = ∫ (div u)²`). -/
theorem integral_div_sq_eq_neg_integral_u_grad_div (u : X → X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hc : HasCompactSupport u) :
    ∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2
      = - ∫ x, ∑ i, u x i *
          fderiv ℝ (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k)) x
            (coordVector i) := by
  classical
  set d : X → ℝ := fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k) with hd
  have hu_diff : ∀ x, DifferentiableAt ℝ u x := fun x =>
    (hu.differentiable (by simp)).differentiableAt
  have hu_i_diff : ∀ i x, DifferentiableAt ℝ (fun z => u z i) x := fun i x =>
    ((differentiable_piLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)).mp
      ((hu.differentiable (by simp))) i).differentiableAt
  have hd_smooth : ContDiff ℝ (⊤ : ℕ∞) d := by
    rw [hd]
    apply ContDiff.sum
    intro k _
    have hdf : ContDiff ℝ (⊤ : ℕ∞) fun y => fderiv ℝ u y (coordVector k) :=
      (hu.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).clm_apply contDiff_const
    have hproj : ContDiff ℝ (⊤ : ℕ∞)
        fun y => (PiLp.proj 2 (fun _ : Fin 3 => ℝ) k) (fderiv ℝ u y (coordVector k)) :=
      contDiff_const.clm_apply hdf
    simpa only [fderiv_coord u hu_diff k, ContinuousLinearMap.comp_apply] using hproj
  have hd_diff : ∀ x, DifferentiableAt ℝ d x := fun x =>
    (hd_smooth.differentiable (by simp)).differentiableAt
  have hd_supp : HasCompactSupport d := hasCompactSupport_div u hc
  have hh_smooth : ContDiff ℝ (⊤ : ℕ∞) (fun y => d y • u y) := hd_smooth.smul hu
  have hh_supp : HasCompactSupport (fun y => d y • u y) := hc.smul_left (f := d)
  have h0 := integral_div_eq_zero (fun y => d y • u y) hh_smooth hh_supp
  have hterm : ∀ i x, fderiv ℝ (fun y => (d y • u y) i) x (coordVector i)
      = d x * fderiv ℝ (fun z => u z i) x (coordVector i)
        + u x i * fderiv ℝ d x (coordVector i) := by
    intro i x
    have hfun : (fun y => (d y • u y) i) = fun y => d y * u y i := by
      funext y
      rw [PiLp.smul_apply, smul_eq_mul]
    rw [hfun, fderiv_fun_mul (hd_diff x) (hu_i_diff i x)]
    simp only [add_apply, smul_apply, smul_eq_mul]
  have hpoint : ∀ x, (∑ i, fderiv ℝ (fun y => (d y • u y) i) x (coordVector i))
      = d x * d x + ∑ i, u x i * fderiv ℝ d x (coordVector i) := by
    intro x
    simp only [hterm]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [funext hpoint] at h0
  have hint1 : Integrable (fun x => d x * d x) :=
    (hd_smooth.continuous.mul hd_smooth.continuous).integrable_of_hasCompactSupport
      hd_supp.mul_right
  have hint2 : Integrable (fun x => ∑ i, u x i * fderiv ℝ d x (coordVector i)) := by
    apply integrable_finsetSum
    intro i _
    have hf : Continuous fun x => fderiv ℝ d x (coordVector i) :=
      (hd_smooth.continuous_fderiv (by simp)).clm_apply continuous_const
    have hui : Continuous fun x => u x i :=
      (continuous_apply i).comp ((PiLp.contDiff_ofLp (𝕜 := ℝ) (p := 2)
        (E := fun _ : Fin 3 => ℝ) (n := ⊤)).continuous.comp hu.continuous)
    have hfd_supp : HasCompactSupport fun x => fderiv ℝ d x (coordVector i) :=
      hd_supp.of_isClosed_subset (isClosed_tsupport _)
        (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := d) (v := coordVector i))
    have hsupp : HasCompactSupport (fun x => u x i * fderiv ℝ d x (coordVector i)) :=
      hfd_supp.mul_left (f := fun x => u x i)
    exact (hui.mul hf).integrable_of_hasCompactSupport hsupp
  rw [integral_add hint1 hint2] at h0
  have key : ∫ x, d x * d x
      = - ∫ x, ∑ i, u x i * fderiv ℝ d x (coordVector i) := by linarith
  calc ∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2
      = ∫ x, (d x) ^ 2 := integral_congr_ae (Eventually.of_forall fun x => rfl)
    _ = - ∫ x, ∑ i, u x i * fderiv ℝ d x (coordVector i) := by
        simpa only [pow_two] using key
    _ = - ∫ x, ∑ i, u x i *
          fderiv ℝ (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k)) x
            (coordVector i) := by
        congr 1

/-- Производная функции `y ↦ fderiv u y v` равна `(fderiv (fderiv u) x) v`. -/
lemma hasFDerivAt_fderiv_apply (u : X → X) (hu : ContDiff ℝ (⊤ : ℕ∞) u) (v : X) (x : X) :
    HasFDerivAt (fun y => fderiv ℝ u y v) ((fderiv ℝ (fderiv ℝ u) x).flip v) x := by
  have hd1u : Differentiable ℝ (fderiv ℝ u) :=
    (hu.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).differentiable (by simp)
  have hM : HasFDerivAt (fun y => fderiv ℝ u y) (fderiv ℝ (fderiv ℝ u) x) x :=
    (hd1u x).hasFDerivAt
  have hv : HasFDerivAt (fun _ : X => v) (0 : X →L[ℝ] X) x := by
    simpa using (hasFDerivAt_const (𝕜 := ℝ) v x)
  have h := hM.clm_apply hv
  simpa using h

/-- Производная координаты `j` поля `y ↦ fderiv u y v`. -/
lemma fderiv_apply_coord (u : X → X) (hu : ContDiff ℝ (⊤ : ℕ∞) u) (v : X) (j : Fin 3)
    (x : X) :
    fderiv ℝ (fun y => (fderiv ℝ u y v) j) x
      = (PiLp.proj 2 (fun _ : Fin 3 => ℝ) j) ∘L ((fderiv ℝ (fderiv ℝ u) x).flip v) := by
  have h1 := hasFDerivAt_fderiv_apply u hu v x
  have h2 := PiLp.hasFDerivAt_apply (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ) (fderiv ℝ u x v) j
  exact (h2.comp x h1).fderiv

/-- Коммутация смешанных производных `∂ⱼ∂ᵢuⱼ = ∂ᵢ∂ⱼuⱼ` (симметрия второй
производной `IsSymmSndFDerivAt`). -/
theorem mixed_partial_comm (u : X → X) (hu : ContDiff ℝ (⊤ : ℕ∞) u) (i j : Fin 3) (x : X) :
    fderiv ℝ (fun y => fderiv ℝ (fun z => u z j) y (coordVector i)) x (coordVector j)
      = fderiv ℝ (fun y => fderiv ℝ (fun z => u z j) y (coordVector j)) x
          (coordVector i) := by
  have hu_diff : ∀ x, DifferentiableAt ℝ u x := fun x =>
    (hu.differentiable (by simp)).differentiableAt
  have hL : (fun y => fderiv ℝ (fun z => u z j) y (coordVector i))
      = fun y => (fderiv ℝ u y (coordVector i)) j := by
    funext y
    rw [fderiv_coord u hu_diff j y]
    simp [PiLp.proj_apply]
  have hR : (fun y => fderiv ℝ (fun z => u z j) y (coordVector j))
      = fun y => (fderiv ℝ u y (coordVector j)) j := by
    funext y
    rw [fderiv_coord u hu_diff j y]
    simp [PiLp.proj_apply]
  rw [hL, hR, fderiv_apply_coord u hu (coordVector i) j x,
    fderiv_apply_coord u hu (coordVector j) j x]
  simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.flip_apply]
  rw [(hu.contDiffAt.isSymmSndFDerivAt (by rw [minSmoothness_of_isRCLikeNormedField]; exact WithTop.coe_le_coe.mpr (le_top : (2 : ℕ∞) ≤ ⊤)))
    (coordVector j) (coordVector i)]

/-- Сборка гладкого тождества Корна: если `∫ ∑ᵢⱼ ∂ⱼuᵢ ∂ᵢuⱼ = ∫ (div u)²`, то
`∫ |∇u|² + ∫ (div u)² = 2 ∫ ‖ε(u)‖²`.

Поточечное тождество `2‖ε(a)‖² = |a|² + ∑ᵢⱼ aᵢⱼaⱼᵢ` (`korn_identity_pointwise`)
интегрируется, а `∫ ∑ᵢⱼ ∂ⱼuᵢ ∂ᵢuⱼ` заменяется на `∫ (div u)²` по гипотезе. -/
theorem korn_smooth_of_trace_eq (u : X → X) (hu : ContDiff ℝ (⊤ : ℕ∞) u)
    (hc : HasCompactSupport u)
    (htr : ∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z j) x (coordVector i)
                              * fderiv ℝ (fun z => u z i) x (coordVector j)
        = ∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2) :
    (∫ x, ∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2)
        + (∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2)
      = 2 * ∫ x, ∑ i, ∑ j, ((fderiv ℝ (fun z => u z j) x (coordVector i)
          + fderiv ℝ (fun z => u z i) x (coordVector j)) / 2) ^ 2 := by
  classical
  have hu_diff : ∀ x, DifferentiableAt ℝ u x := fun x =>
    (hu.differentiable (by simp)).differentiableAt
  have hcoord_cont : ∀ (i : Fin 3) (v : X),
      Continuous fun x => fderiv ℝ (fun z => u z i) x v := by
    intro i v
    have hfd : Continuous fun x => fderiv ℝ u x := hu.continuous_fderiv (by simp)
    have hev : Continuous fun x => fderiv ℝ u x v := hfd.clm_apply continuous_const
    have hproj : Continuous fun z : X => z i :=
      (contDiff_piLp_apply (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ) (n := ⊤) (i := i)).continuous
    have hcomp : (fun x => fderiv ℝ (fun z => u z i) x v)
        = fun x => (fderiv ℝ u x v) i := by
      funext x
      rw [fderiv_coord u hu_diff i x]
      simp [PiLp.proj_apply]
    rw [hcomp]
    exact hproj.comp hev
  have hcoord_supp : ∀ (i : Fin 3) (v : X),
      HasCompactSupport fun x => fderiv ℝ (fun z => u z i) x v := by
    intro i v
    exact hc.of_isClosed_subset (isClosed_tsupport _)
      ((tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := fun z => u z i) (v := v)).trans
        (tsupport_comp_subset (g := fun z : X => z i) (by simp) u))
  have hG : Integrable (fun x => ∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2) := by
    apply integrable_finsetSum
    intro i _
    apply integrable_finsetSum
    intro k _
    exact ((hcoord_cont i (coordVector k)).pow 2).integrable_of_hasCompactSupport
      (by simpa only [pow_two] using (hcoord_supp i (coordVector k)).mul_right)
  have hT : Integrable (fun x => ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
      * fderiv ℝ (fun z => u z j) x (coordVector i)) := by
    apply integrable_finsetSum
    intro i _
    apply integrable_finsetSum
    intro j _
    exact ((hcoord_cont i (coordVector j)).mul (hcoord_cont j (coordVector i)))
      |>.integrable_of_hasCompactSupport (hcoord_supp i (coordVector j) |>.mul_right)
  have hpt : ∀ x, 2 * ∑ i, ∑ j, ((fderiv ℝ (fun z => u z i) x (coordVector j)
          + fderiv ℝ (fun z => u z j) x (coordVector i)) / 2) ^ 2
      = (∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2)
        + ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
            * fderiv ℝ (fun z => u z j) x (coordVector i) :=
    fun x => korn_identity_pointwise (fun i j => fderiv ℝ (fun z => u z i) x (coordVector j))
  have htr' : ∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
        * fderiv ℝ (fun z => u z j) x (coordVector i)
      = ∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2 := by
    rw [show (∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
          * fderiv ℝ (fun z => u z j) x (coordVector i))
        = ∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z j) x (coordVector i)
          * fderiv ℝ (fun z => u z i) x (coordVector j) from by
      congr 1
      funext x
      apply Finset.sum_congr rfl; intro i _
      apply Finset.sum_congr rfl; intro j _
      rw [mul_comm]]
    exact htr
  have h2B : ∫ x, 2 * ∑ i, ∑ j, ((fderiv ℝ (fun z => u z i) x (coordVector j)
          + fderiv ℝ (fun z => u z j) x (coordVector i)) / 2) ^ 2
      = 2 * ∫ x, ∑ i, ∑ j, ((fderiv ℝ (fun z => u z i) x (coordVector j)
          + fderiv ℝ (fun z => u z j) x (coordVector i)) / 2) ^ 2 :=
    integral_const_mul 2 _
  have hpt2 : ∫ x, 2 * ∑ i, ∑ j, ((fderiv ℝ (fun z => u z i) x (coordVector j)
          + fderiv ℝ (fun z => u z j) x (coordVector i)) / 2) ^ 2
      = ∫ x, ((∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2)
        + ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
            * fderiv ℝ (fun z => u z j) x (coordVector i)) := by
    congr 1
    funext x
    exact hpt x
  have hsum : ∫ x, ((∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2)
        + ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
            * fderiv ℝ (fun z => u z j) x (coordVector i))
      = (∫ x, ∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2)
        + ∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
            * fderiv ℝ (fun z => u z j) x (coordVector i) :=
    integral_add hG hT
  have hBeq : (fun x => ∑ i, ∑ j, ((fderiv ℝ (fun z => u z j) x (coordVector i)
          + fderiv ℝ (fun z => u z i) x (coordVector j)) / 2) ^ 2)
      = fun x => ∑ i, ∑ j, ((fderiv ℝ (fun z => u z i) x (coordVector j)
          + fderiv ℝ (fun z => u z j) x (coordVector i)) / 2) ^ 2 := by
    funext x
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    rw [add_comm]
  rw [hBeq, ← h2B, hpt2, hsum, htr']

/-- Сумма смешанных производных равна производной дивергенции:
`∑ᵢ ∂ᵢ∂ⱼuᵢ = ∂ⱼ(div u)`. Каждое слагаемое переставляется по `mixed_partial_comm`. -/
theorem sum_mixed_partial_eq_fderiv_div (u : X → X) (hu : ContDiff ℝ (⊤ : ℕ∞) u)
    (x : X) (j : Fin 3) :
    (∑ i, fderiv ℝ (fun y => fderiv ℝ (fun z => u z i) y (coordVector j)) x (coordVector i))
      = fderiv ℝ (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k)) x
          (coordVector j) := by
  classical
  have hu_diff : ∀ x, DifferentiableAt ℝ u x := fun x =>
    (hu.differentiable (by simp)).differentiableAt
  have hR : fderiv ℝ (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k)) x
      = ∑ k, fderiv ℝ (fun y => ((fderiv ℝ u y) (coordVector k)) k) x := by
    have hfun : (fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k))
        = fun y => ∑ k, (fderiv ℝ u y (coordVector k)) k := by
      funext y
      apply Finset.sum_congr rfl
      intro k _
      rw [fderiv_coord u hu_diff k y]
      simp [PiLp.proj_apply]
    rw [hfun]
    apply fderiv_fun_sum
    intro k _
    exact (PiLp.proj 2 (fun _ : Fin 3 => ℝ) k).differentiableAt.comp x
      (hasFDerivAt_fderiv_apply u hu (coordVector k) x).differentiableAt
  rw [hR, sum_apply]
  have hconv : ∀ k, fderiv ℝ (fun y => ((fderiv ℝ u y) (coordVector k)) k) x
      = fderiv ℝ (fun y => fderiv ℝ (fun z => u z k) y (coordVector k)) x := by
    intro k
    congr 1
    funext y
    rw [fderiv_coord u hu_diff k y]
    simp [PiLp.proj_apply]
  simp only [hconv]
  apply Finset.sum_congr rfl
  intro k _
  exact mixed_partial_comm u hu j k x

/-- Координата гладкой `X`-значной функции гладкая. -/
theorem contDiff_coord {f : X → X} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (i : Fin 3) :
    ContDiff ℝ (⊤ : ℕ∞) fun y => f y i :=
  (contDiff_piLp_apply (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)
    (n := ((⊤ : ℕ∞) : WithTop ℕ∞))).comp hf

/-- Координата `i` производной `fderiv u · v` дифференцируема. -/
theorem differentiable_fderiv_apply_coord (u : X → X) (hu : ContDiff ℝ (⊤ : ℕ∞) u)
    (j i : Fin 3) : Differentiable ℝ fun y => (fderiv ℝ u y (coordVector j)) i :=
  (differentiable_piLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)).mp
    (fun x => (hasFDerivAt_fderiv_apply u hu (coordVector j) x).differentiableAt) i

/-- **`∫ tr(A²) = ∫ (div u)²`** для гладкого финитного поля `u : X → X`. -/
theorem integral_trace_sq_eq_integral_div_sq (u : X → X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hc : HasCompactSupport u) :
    ∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z j) x (coordVector i)
        * fderiv ℝ (fun z => u z i) x (coordVector j)
      = ∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2 := by
  classical
  have hu_diff : ∀ x, DifferentiableAt ℝ u x := fun x =>
    (hu.differentiable (by simp)).differentiableAt
  set d : X → ℝ := fun y => ∑ k, fderiv ℝ (fun z => u z k) y (coordVector k) with hd
  have hd_smooth : ContDiff ℝ (⊤ : ℕ∞) d := by
    rw [hd]
    apply ContDiff.sum
    intro k _
    have hproj : ContDiff ℝ (⊤ : ℕ∞) fun y => (fderiv ℝ u y (coordVector k)) k :=
      contDiff_coord ((hu.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).clm_apply contDiff_const) k
    have hconv : (fun y => fderiv ℝ (fun z => u z k) y (coordVector k))
        = fun y => (fderiv ℝ u y (coordVector k)) k := by
      funext y
      rw [fderiv_coord u hu_diff k y]
      simp [PiLp.proj_apply]
    rw [hconv]
    exact hproj
  have hd_diff : ∀ x, DifferentiableAt ℝ d x := fun x =>
    (hd_smooth.differentiable (by simp)).differentiableAt
  have hu_i : ∀ i, Differentiable ℝ (fun y => u y i) := fun i =>
    (differentiable_piLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)).mp
      (hu.differentiable (by simp)) i
  have hu_j_smooth : ∀ j, ContDiff ℝ (⊤ : ℕ∞) fun y => u y j := fun j =>
    contDiff_coord hu j
  set P : X → X := fun y => ∑ j, u y j • fderiv ℝ u y (coordVector j) with hP
  set Q : X → X := fun y => d y • u y with hQ
  have hP_smooth : ContDiff ℝ (⊤ : ℕ∞) P := by
    rw [hP]
    apply ContDiff.sum
    intro j _
    exact ContDiff.smul (𝕜' := ℝ) (hu_j_smooth j)
      ((hu.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).clm_apply contDiff_const)
  have hP_supp : HasCompactSupport P := by
    apply hc.of_isClosed_subset (isClosed_tsupport P)
    apply closure_minimal _ (isClosed_tsupport u)
    intro x hx
    simp only [hP, Function.mem_support, ne_eq] at hx
    obtain ⟨j, _, hj⟩ : ∃ j ∈ Finset.univ, u x j • (fderiv ℝ u x) (coordVector j) ≠ 0 := by
      by_contra h
      push Not at h
      exact hx (Finset.sum_eq_zero h)
    obtain ⟨huj, hMj⟩ := smul_ne_zero_iff.mp hj
    by_cases hM0 : (fderiv ℝ u x) (coordVector j) = 0
    · exact absurd hM0 hMj
    · exact tsupport_fderiv_apply_subset (𝕜 := ℝ) (v := coordVector j)
        (subset_tsupport _ (by simpa [Function.mem_support] using hM0))
  have hQ_smooth : ContDiff ℝ (⊤ : ℕ∞) Q := hd_smooth.smul hu
  have hQ_supp : HasCompactSupport Q := hc.smul_left (f := d)
  have hT1int : Integrable (fun x => ∑ i, ∑ j,
      fderiv ℝ (fun z => u z i) x (coordVector j)
        * fderiv ℝ (fun z => u z j) x (coordVector i)) := by
    apply integrable_finsetSum
    intro i _
    apply integrable_finsetSum
    intro j _
    have hcont : ∀ i j : Fin 3, Continuous fun x => fderiv ℝ (fun z => u z i) x (coordVector j) := by
      intro i j
      have hfd : Continuous fun x => fderiv ℝ u x := hu.continuous_fderiv (by simp)
      have hev : Continuous fun x => fderiv ℝ u x (coordVector j) :=
        hfd.clm_apply continuous_const
      have hproj : Continuous fun v : X => v i :=
        (contDiff_piLp_apply (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)
          (n := ((⊤ : ℕ∞) : WithTop ℕ∞)) (i := i)).continuous
      have hcomp : (fun x => fderiv ℝ (fun z => u z i) x (coordVector j))
          = fun x => (fderiv ℝ u x (coordVector j)) i := by
        funext x
        rw [fderiv_coord u hu_diff i x]
        simp [PiLp.proj_apply]
      rw [hcomp]
      exact hproj.comp hev
    have hsupp : ∀ i j : Fin 3,
        HasCompactSupport fun x => fderiv ℝ (fun z => u z i) x (coordVector j) := by
      intro i j
      exact hc.of_isClosed_subset (isClosed_tsupport _)
        ((tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := fun z => u z i) (v := coordVector j)).trans
          (tsupport_comp_subset (g := fun z : X => z i) (by simp) u))
    exact (hcont i j |>.mul (hcont j i)).integrable_of_hasCompactSupport
      (μ := volume) (hsupp i j |>.mul_right)
  have hd2int : Integrable (fun x => d x * d x) := by
    have hdsupp : HasCompactSupport d := by
      apply hc.of_isClosed_subset (isClosed_tsupport d)
      apply closure_minimal _ (isClosed_tsupport u)
      intro x hx
      simp only [hd, Function.mem_support, ne_eq] at hx
      obtain ⟨k, _, hk⟩ : ∃ k ∈ Finset.univ, fderiv ℝ (fun z => u z k) x (coordVector k) ≠ 0 := by
        by_contra h
        push Not at h
        exact hx (Finset.sum_eq_zero h)
      exact (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := fun z => u z k)
        (v := coordVector k)).trans (tsupport_comp_subset (g := fun z : X => z k) (by simp) u)
        (subset_tsupport _ (by simpa [Function.mem_support] using hk))
    exact (hd_smooth.continuous.mul hd_smooth.continuous).integrable_of_hasCompactSupport
      (μ := volume) hdsupp.mul_right
  -- поточечное вычисление div P
  have hPdiv : ∀ x, (∑ i, fderiv ℝ (fun y => P y i) x (coordVector i))
      = (∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
          * fderiv ℝ (fun z => u z j) x (coordVector i))
        + ∑ j, u x j * fderiv ℝ d x (coordVector j) := by
    intro x
    have hsumproj : ∀ (v : Fin 3 → X) (i : Fin 3),
        ((∑ x, v x).ofLp i) = ∑ x, (v x).ofLp i := by
      intro v i
      have := map_sum (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) i) v Finset.univ
      simp
    have hPi : ∀ i, fderiv ℝ (fun y => P y i) x
        = ∑ j, fderiv ℝ (fun y => u y j * (fderiv ℝ u y (coordVector j)) i) x := by
      intro i
      have hfun : (fun y => P y i)
          = fun y => ∑ j, u y j * (fderiv ℝ u y (coordVector j)) i := by
        funext y
        rw [hP]
        simp only [hsumproj, PiLp.smul_apply, smul_eq_mul]
      rw [hfun]
      apply fderiv_fun_sum
      intro j _
      exact (hu_i j).differentiableAt.mul
        (differentiable_fderiv_apply_coord u hu j i).differentiableAt
    have hsummand : ∀ i j, fderiv ℝ (fun y => u y j * (fderiv ℝ u y (coordVector j)) i) x
          (coordVector i)
        = u x j * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i
          + fderiv ℝ (fun z => u z i) x (coordVector j)
            * fderiv ℝ (fun z => u z j) x (coordVector i) := by
      intro i j
      have hdj : DifferentiableAt ℝ (fun y => u y j) x := (hu_i j).differentiableAt
      have hm : DifferentiableAt ℝ (fun y => (fderiv ℝ u y (coordVector j)) i) x :=
        (differentiable_fderiv_apply_coord u hu j i).differentiableAt
      rw [fderiv_fun_mul hdj hm]
      simp only [add_apply, smul_apply, smul_eq_mul]
      rw [fderiv_apply_coord u hu (coordVector j) i x, fderiv_coord u hu_diff i x,
        fderiv_coord u hu_diff j x]
      simp only [ContinuousLinearMap.comp_apply, PiLp.proj_apply,
        ContinuousLinearMap.flip_apply]
    have hbridge : ∀ (i j : Fin 3), ((fderiv ℝ (fderiv ℝ u) x (coordVector i))
          (coordVector j)) i
        = fderiv ℝ (fun y => fderiv ℝ (fun z => u z i) y (coordVector j)) x (coordVector i) := by
      intro i j
      have h1 : (fun y => fderiv ℝ (fun z => u z i) y (coordVector j))
          = fun y => (fderiv ℝ u y (coordVector j)) i := by
        funext y
        rw [fderiv_coord u hu_diff i y]
        simp [PiLp.proj_apply]
      rw [h1, fderiv_apply_coord u hu (coordVector j) i x]
      simp [PiLp.proj_apply, ContinuousLinearMap.flip_apply]
    have hstep1 : (∑ i, ∑ j, fderiv ℝ (fun y => u y j * (fderiv ℝ u y (coordVector j)) i) x
            (coordVector i))
        = ∑ i, ∑ j, (u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i
              + fderiv ℝ (fun z => u z i) x (coordVector j)
                * fderiv ℝ (fun z => u z j) x (coordVector i)) := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      exact hsummand i j
    have hstep2 : (∑ i, ∑ j, (u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i
              + fderiv ℝ (fun z => u z i) x (coordVector j)
                * fderiv ℝ (fun z => u z j) x (coordVector i)))
        = (∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
              * fderiv ℝ (fun z => u z j) x (coordVector i))
            + ∑ i, ∑ j, u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i := by
      have h1 : (∑ i, ∑ j, ((u x j
            * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i)
            + fderiv ℝ (fun z => u z i) x (coordVector j)
              * fderiv ℝ (fun z => u z j) x (coordVector i)))
          = ∑ i, ((∑ j, u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i)
            + ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
              * fderiv ℝ (fun z => u z j) x (coordVector i)) := by
        apply Finset.sum_congr rfl
        intro i _
        exact Finset.sum_add_distrib
      rw [h1]
      have h2 : (∑ i, ((∑ j, u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i)
            + ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
              * fderiv ℝ (fun z => u z j) x (coordVector i)))
          = (∑ i, ∑ j, u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i)
            + ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
              * fderiv ℝ (fun z => u z j) x (coordVector i) :=
        Finset.sum_add_distrib
      rw [h2]
      rw [add_comm]
    have hstep3 : (∑ i, ∑ j, u x j
              * ((fderiv ℝ (fderiv ℝ u) x (coordVector i)) (coordVector j)) i)
        = ∑ j, u x j * fderiv ℝ d x (coordVector j) := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      rw [← Finset.mul_sum]
      rw [Finset.sum_congr rfl fun i _ => hbridge i j]
      rw [sum_mixed_partial_eq_fderiv_div u hu x j]
    calc (∑ i, fderiv ℝ (fun y => P y i) x (coordVector i))
        = ∑ i, ∑ j, fderiv ℝ (fun y => u y j * (fderiv ℝ u y (coordVector j)) i) x
            (coordVector i) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hPi i, sum_apply]
      _ = _ := hstep1
      _ = _ := hstep2
      _ = _ := by rw [hstep3]
  -- поточечное вычисление div Q
  have hQdiv : ∀ x, (∑ i, fderiv ℝ (fun y => Q y i) x (coordVector i))
      = d x * d x + ∑ i, u x i * fderiv ℝ d x (coordVector i) := by
    intro x
    have hQi : ∀ i, fderiv ℝ (fun y => Q y i) x
        = fderiv ℝ (fun y => d y * u y i) x := by
      intro i
      simp only [hQ, PiLp.smul_apply, smul_eq_mul]
    calc (∑ i, fderiv ℝ (fun y => Q y i) x (coordVector i))
        = ∑ i, fderiv ℝ (fun y => d y * u y i) x (coordVector i) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hQi i]
      _ = ∑ i, (d x * fderiv ℝ (fun y => u y i) x (coordVector i)
            + u x i * fderiv ℝ d x (coordVector i)) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [fderiv_fun_mul (hd_diff x) ((hu_i i).differentiableAt)]
          simp only [add_apply, smul_apply, smul_eq_mul]
      _ = d x * d x + ∑ i, u x i * fderiv ℝ d x (coordVector i) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  set F : X → X := fun y => P y - Q y with hF
  have hF_smooth : ContDiff ℝ (⊤ : ℕ∞) F := hP_smooth.sub hQ_smooth
  have hF_supp : HasCompactSupport F := by
    apply (hP_supp.union hQ_supp).of_isClosed_subset (isClosed_tsupport F)
    apply closure_minimal _ (isClosed_tsupport P |>.union (isClosed_tsupport Q))
    intro x hx
    simp only [hF, Function.mem_support, ne_eq] at hx
    have hne' : P x ≠ 0 ∨ Q x ≠ 0 := by
      by_contra h
      push Not at h
      exact hx (by rw [h.1, h.2, sub_self])
    rcases hne' with h | h
    · exact Or.inl (subset_tsupport P (by simpa [Function.mem_support] using h))
    · exact Or.inr (subset_tsupport Q (by simpa [Function.mem_support] using h))
  have h0 := integral_div_eq_zero F hF_smooth hF_supp
  have hFdiv : ∀ x, (∑ i, fderiv ℝ (fun y => F y i) x (coordVector i))
      = (∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
          * fderiv ℝ (fun z => u z j) x (coordVector i)) - d x * d x := by
    intro x
    have hFi : ∀ i, fderiv ℝ (fun y => F y i) x
        = fderiv ℝ (fun y => P y i) x - fderiv ℝ (fun y => Q y i) x := by
      intro i
      have hfun : (fun y => F y i) = fun y => P y i - Q y i := by
        funext y
        rw [hF]
        rfl
      rw [hfun, fderiv_fun_sub]
      · exact ((differentiable_piLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)).mp
          (hP_smooth.differentiable (by simp)) i).differentiableAt
      · exact ((differentiable_piLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)).mp
          (hQ_smooth.differentiable (by simp)) i).differentiableAt
    calc (∑ i, fderiv ℝ (fun y => F y i) x (coordVector i))
        = ∑ i, (fderiv ℝ (fun y => P y i) x (coordVector i)
            - fderiv ℝ (fun y => Q y i) x (coordVector i)) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hFi i, sub_apply]
      _ = (∑ i, fderiv ℝ (fun y => P y i) x (coordVector i))
            - ∑ i, fderiv ℝ (fun y => Q y i) x (coordVector i) :=
          Finset.sum_sub_distrib
            (f := fun i => (fderiv ℝ (fun y => P y i) x) (coordVector i))
            (g := fun i => (fderiv ℝ (fun y => Q y i) x) (coordVector i))
      _ = _ := by
          rw [hPdiv x, hQdiv x]
          ring_nf
  rw [funext hFdiv] at h0
  rw [integral_sub hT1int hd2int] at h0
  have hkey : ∫ x, ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
        * fderiv ℝ (fun z => u z j) x (coordVector i) = ∫ x, d x * d x := by
    linarith
  have hL : (fun x => ∑ i, ∑ j, fderiv ℝ (fun z => u z j) x (coordVector i)
        * fderiv ℝ (fun z => u z i) x (coordVector j))
      = fun x => ∑ i, ∑ j, fderiv ℝ (fun z => u z i) x (coordVector j)
        * fderiv ℝ (fun z => u z j) x (coordVector i) := by
    funext x
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [mul_comm]
  rw [hL, hkey]
  apply integral_congr_ae
  filter_upwards with x
  rw [pow_two]

/-- **Гладкое тождество Корна** для финитного поля `u : X → X`:
`∫ |∇u|² + ∫ (div u)² = 2 ∫ ‖ε(u)‖²`. Собирается из
`integral_trace_sq_eq_integral_div_sq` и `korn_smooth_of_trace_eq`. -/
theorem korn_identity_smooth (u : X → X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hc : HasCompactSupport u) :
    (∫ x, ∑ i, ∑ k, (fderiv ℝ (fun z => u z i) x (coordVector k)) ^ 2)
        + (∫ x, (∑ k, fderiv ℝ (fun z => u z k) x (coordVector k)) ^ 2)
      = 2 * ∫ x, ∑ i, ∑ j, ((fderiv ℝ (fun z => u z j) x (coordVector i)
          + fderiv ℝ (fun z => u z i) x (coordVector j)) / 2) ^ 2 :=
  korn_smooth_of_trace_eq u hu hc (integral_trace_sq_eq_integral_div_sq u hu hc)

/-- Интеграл квадрата `toLp`-представителя равен интегралу квадрата исходной
функции (они совпадают почти всюду, `MemLp.coeFn_toLp`). -/
theorem integral_sq_toLp {Ω : Set X} {g : X → ℝ}
    (hg : MemLp g 2 (volume.restrict Ω)) :
    ∫ x, (hg.toLp g x) ^ 2 ∂(volume.restrict Ω) = ∫ x, (g x) ^ 2 ∂(volume.restrict Ω) := by
  apply integral_congr_ae
  filter_upwards [hg.coeFn_toLp] with x hx
  rw [hx]

/-- Координата `toLp`-представителя `X`-значной функции совпадает почти всюду
с координатой исходной функции. -/
theorem ae_coord_toLp {Ω : Set X} {g : X → X}
    (hg : MemLp g 2 (volume.restrict Ω)) (k : Fin 3) :
    (fun x => (hg.toLp g x) k) =ᵐ[volume.restrict Ω] fun x => (g x) k := by
  filter_upwards [hg.coeFn_toLp] with x hx
  exact congrArg (fun v : X => v k) hx

/-- Координатная производная вне замыкания носителя равна нулю. -/
theorem coordDeriv_eq_zero_of_not_mem_tsupport {f : X → X} {x : X}
    (hx : x ∉ tsupport f) (i : Fin 3) : coordDeriv f i x = 0 := by
  have hopen : (tsupport f)ᶜ ∈ 𝓝 x := (isClosed_tsupport f).isOpen_compl.mem_nhds hx
  have hev : f =ᶠ[𝓝 x] 0 := by
    filter_upwards [hopen] with z hz
    by_contra hne
    exact hz (subset_tsupport f (by simpa [Function.mem_support, Pi.zero_apply] using hne))
  have hfd : fderiv ℝ f x = 0 := by
    rw [hev.fderiv_eq]
    simp
  simp [coordDeriv, hfd]

/-- Тождество Корна для тест-джета: `grad + div = 2·strain` на `Lp`-классах.
Доказательство переносит `korn_identity_smooth` с представляющего гладкого
финитного поля `f` на его джет, используя `MemLp.coeFn_toLp` и обращение в
нуль вне носителя `f`. -/
theorem korn_identity_testJet (Ω : Set X) (j : Ambient Ω) (hj : j ∈ TestJets Ω)
    (hjs : j ∈ closure (SmoothJets Ω)) :
    gradNormSq Ω ⟨j, hjs⟩ + divNormSq Ω ⟨j, hjs⟩ = 2 * strainNormSq Ω ⟨j, hjs⟩ := by
  classical
  obtain ⟨f, hf, hd, hfc, hcs, hts, hj1, hj2⟩ := hj
  have hf_diff : ∀ x, DifferentiableAt ℝ f x := fun x =>
    (hfc.differentiable (by simp)).differentiableAt
  have hm : ∀ i k, (fun x => (j.2 i x) k) =ᵐ[volume.restrict Ω]
      fun x => (coordDeriv f i x) k := by
    intro i k
    have h := ae_coord_toLp (Ω := Ω) (hd i) k
    rw [hj2]
    exact h
  have hall : ∀ᵐ x ∂(volume.restrict Ω), ∀ i : Fin 3, ∀ k : Fin 3,
      (j.2 i x) k = (coordDeriv f i x) k := by
    rw [ae_all_iff]
    intro i
    rw [ae_all_iff]
    intro k
    exact hm i k
  -- обращение в нуль вне Ω для выражений из f
  have hout : ∀ x : X, x ∉ Ω → ∀ i : Fin 3, coordDeriv f i x = 0 := fun x hx i =>
    coordDeriv_eq_zero_of_not_mem_tsupport (fun hmem => hx (hts hmem)) i
  -- (1) градиент
  have hgrad : gradNormSq Ω ⟨j, hjs⟩
      = ∫ x, ∑ i, ∑ k, (fderiv ℝ (fun z => f z i) x (coordVector k)) ^ 2 := by
    rw [gradNormSq]
    have hA : (∫ x in Ω, ∑ i, ∑ k, (j.2 i x) k * (j.2 i x) k)
        = ∫ x in Ω, ∑ i, ∑ k, (coordDeriv f i x) k * (coordDeriv f i x) k := by
      apply integral_congr_ae
      filter_upwards [hall] with x hx
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro k _
      rw [hx i k]
    rw [hA]
    have hB : (∫ x in Ω, ∑ i, ∑ k, (coordDeriv f i x) k * (coordDeriv f i x) k)
        = ∫ x, ∑ i, ∑ k, (coordDeriv f i x) k * (coordDeriv f i x) k := by
      apply setIntegral_eq_integral_of_forall_compl_eq_zero
      intro x hx
      have hx0 : ∀ i, coordDeriv f i x = 0 := hout x hx
      simp [hx0]
    rw [hB]
    have hKint : (∫ x, ∑ i, ∑ k, (fderiv ℝ (fun z => f z i) x (coordVector k)) ^ 2)
        = ∫ x, ∑ i, ∑ k, ((fderiv ℝ f x (coordVector k)) i) ^ 2 := by
      congr 1
      funext x
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro k _
      rw [fderiv_coord f hf_diff i x]
      rfl
    rw [hKint]
    congr 1
    funext x
    simp only [pow_two]
    conv_rhs => rw [Finset.sum_comm]
    rfl
  -- (2) дивергенция
  have hdiv : divNormSq Ω ⟨j, hjs⟩
      = ∫ x, (∑ k, fderiv ℝ (fun z => f z k) x (coordVector k)) ^ 2 := by
    rw [divNormSq]
    change (∫ x in Ω, (∑ i, (j.2 i x) i) ^ 2) = _
    have hA : (∫ x in Ω, (∑ i, (j.2 i x) i) ^ 2)
        = ∫ x in Ω, (∑ i, coordDeriv f i x i) ^ 2 := by
      apply integral_congr_ae
      filter_upwards [hall] with x hx
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      exact hx i i
    rw [hA]
    have hB : (∫ x in Ω, (∑ i, coordDeriv f i x i) ^ 2)
        = ∫ x, (∑ i, coordDeriv f i x i) ^ 2 := by
      apply setIntegral_eq_integral_of_forall_compl_eq_zero
      intro x hx
      have hx0 : ∀ i, coordDeriv f i x = 0 := hout x hx
      simp [hx0]
    rw [hB]
    congr 1
    funext x
    congr 1
    apply Finset.sum_congr rfl
    intro k _
    exact (congrArg (fun v : X →L[ℝ] ℝ => v (coordVector k)) (fderiv_coord f hf_diff k x)).symm
  -- (3) деформация
  have hstrain : strainNormSq Ω ⟨j, hjs⟩
      = ∫ x, ∑ i, ∑ j', ((fderiv ℝ (fun z => f z j') x (coordVector i)
          + fderiv ℝ (fun z => f z i) x (coordVector j')) / 2) ^ 2 := by
    rw [strainNormSq]
    change (∫ x in Ω, ∑ i, ∑ j', (((j.2 j' x) i + (j.2 i x) j') / 2) ^ 2) = _
    have hA : (∫ x in Ω, ∑ i, ∑ j', (((j.2 j' x) i + (j.2 i x) j') / 2) ^ 2)
        = ∫ x in Ω, ∑ i, ∑ j', (((coordDeriv f j' x) i + (coordDeriv f i x) j') / 2) ^ 2 := by
      apply integral_congr_ae
      filter_upwards [hall] with x hx
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j' _
      rw [hx j' i, hx i j']
    rw [hA]
    have hB : (∫ x in Ω, ∑ i, ∑ j', (((coordDeriv f j' x) i + (coordDeriv f i x) j') / 2) ^ 2)
        = ∫ x, ∑ i, ∑ j', (((coordDeriv f j' x) i + (coordDeriv f i x) j') / 2) ^ 2 := by
      apply setIntegral_eq_integral_of_forall_compl_eq_zero
      intro x hx
      have hx0 : ∀ i, coordDeriv f i x = 0 := hout x hx
      simp [hx0]
    rw [hB]
    congr 1
    funext x
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j' _
    have h1 := congrArg (fun v : X →L[ℝ] ℝ => v (coordVector i)) (fderiv_coord f hf_diff j' x)
    have h2 := congrArg (fun v : X →L[ℝ] ℝ => v (coordVector j')) (fderiv_coord f hf_diff i x)
    simp only [ContinuousLinearMap.comp_apply] at h1 h2
    rw [h1, h2]
    simp only [PiLp.proj_apply, coordDeriv]
    ring
  rw [hgrad, hdiv, hstrain]
  exact korn_identity_smooth f hfc hcs

/-- Условная сборка: если функционал `grad + div - 2·strain` непрерывен на `H1 Ω`
и элементы с нулевым следом лежат в замыкании тест-джетов (в топологии `H1`),
то тождество Корна на тест-джетах по замыканию даёт `korn_first_inequality`. -/
theorem korn_first_inequality_of_continuous (Ω : Set X)
    (hcont : Continuous fun u : H1 Ω =>
      gradNormSq Ω u + divNormSq Ω u - 2 * strainNormSq Ω u)
    (hcl : ∀ u : H1 Ω, HasZeroTrace Ω u →
      u ∈ closure {v : H1 Ω | v.val ∈ TestJets Ω}) :
    ∀ (u : H1 Ω), HasZeroTrace Ω u →
      gradNormSq Ω u + divNormSq Ω u = 2 * strainNormSq Ω u := by
  intro u hu
  have hTclosed : IsClosed {v : H1 Ω |
      gradNormSq Ω v + divNormSq Ω v - 2 * strainNormSq Ω v = 0} :=
    isClosed_eq hcont continuous_const
  have hsub : {v : H1 Ω | v.val ∈ TestJets Ω}
      ⊆ {v : H1 Ω | gradNormSq Ω v + divNormSq Ω v - 2 * strainNormSq Ω v = 0} := by
    intro v hv
    have hv' := korn_identity_testJet Ω v.val hv v.2
    simp only [Set.mem_ofPred_eq] at hv' ⊢
    linarith
  have hmem : u ∈ {v : H1 Ω |
      gradNormSq Ω v + divNormSq Ω v - 2 * strainNormSq Ω v = 0} :=
    hTclosed.closure_subset (closure_mono hsub (hcl u hu))
  simp only [Set.mem_ofPred_eq] at hmem
  linarith

theorem testJets_subset_smoothJets (Ω : Set X) : TestJets Ω ⊆ SmoothJets Ω := by
  rintro j ⟨f, hf, hd, hc, hcs, hts, h1, h2⟩
  exact ⟨f, hf, hd, hc, h1, h2⟩

/-- Из нулевого следа следует, что `u` лежит в замыкании тест-джетов
в топологии подтипа `H1 Ω`. -/
theorem closure_testJets_subtype (Ω : Set X) {u : H1 Ω} (hu : HasZeroTrace Ω u) :
    u ∈ closure {v : H1 Ω | v.val ∈ TestJets Ω} := by
  rw [mem_closure_iff]
  intro V hV huV
  obtain ⟨U, hU, rfl⟩ := isOpen_induced_iff.mp hV
  have huU : (u : Ambient Ω) ∈ U := huV
  obtain ⟨w, hwU, hwTe⟩ := mem_closure_iff.mp hu U hU huU
  exact ⟨⟨w, subset_closure (testJets_subset_smoothJets Ω hwTe)⟩, hwU, hwTe⟩

/-- Квадрат `L²`-нормы элемента `Lp` равен интегралу квадрата нормы:
`∫ x, ‖φ x‖² ∂μ = ‖φ‖²`. Следует из `lpNorm_eq_integral_norm_rpow_toReal`
при `p = 2`. -/
theorem integral_norm_sq_eq_norm_sq {E : Type*} [NormedAddCommGroup E] {α : Type*}
    [MeasurableSpace α] {μ : Measure α} (φ : Lp E 2 μ) :
    ∫ x, ‖φ x‖ ^ 2 ∂μ = ‖φ‖ ^ 2 := by
  have h := lpNorm_eq_integral_norm_rpow_toReal (μ := μ) (f := (φ : α → E)) (p := 2)
    (by norm_num) (by simp) (Lp.memLp φ).aestronglyMeasurable
  have hnorm : ‖φ‖ = lpNorm (φ : α → E) 2 μ := by
    rw [Lp.norm_def]
    rfl
  rw [hnorm, h]
  have hI : 0 ≤ ∫ x, ‖φ x‖ ^ 2 ∂μ := integral_nonneg fun x => by positivity
  have h1 : (2 : ENNReal).toReal⁻¹ = (1 / 2 : ℝ) := by norm_num
  rw [h1]
  simp only [ENNReal.toReal_ofNat, Real.rpow_ofNat]
  conv_rhs => rw [← Real.sqrt_eq_rpow]
  exact (Real.sq_sqrt hI).symm

theorem continuous_gradNormSq (Ω : Set X) :
    Continuous fun u : H1 Ω => gradNormSq Ω u := by
  have hEq : (fun u : H1 Ω => gradNormSq Ω u) = fun u => ∑ i, ‖u.val.2 i‖ ^ 2 := by
    funext u
    rw [gradNormSq]
    have hpt : ∀ x, (∑ i, ∑ k, (u.val.2 i x) k * (u.val.2 i x) k)
        = ∑ i, ‖u.val.2 i x‖ ^ 2 := by
      intro x
      apply Finset.sum_congr rfl
      intro i _
      rw [PiLp.norm_sq_eq_of_L2 (fun _ : Fin 3 => ℝ)]
      apply Finset.sum_congr rfl
      intro k _
      rw [Real.norm_eq_abs, sq_abs, pow_two]
    simp only [hpt]
    rw [integral_finsetSum (s := Finset.univ)]
    · apply Finset.sum_congr rfl
      intro i _
      exact integral_norm_sq_eq_norm_sq (u.val.2 i)
    · intro i _
      simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat] using
        (Lp.memLp (u.val.2 i)).integrable_norm_rpow (p := 2) (by norm_num) (by simp)
  rw [hEq]
  apply continuous_finsetSum
  intro i _
  exact (((continuous_apply i).comp (continuous_snd.comp continuous_subtype_val)).norm).pow 2

/-- Координата `b` поля `a` как элемент `Lp ℝ 2 (volume.restrict Ω)`. -/
def Psi (Ω : Set X) (j : Ambient Ω) (a b : Fin 3) : Lp ℝ 2 (volume.restrict Ω) :=
  (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) b).compLp (j.2 a)

theorem Psi_coe (Ω : Set X) (j : Ambient Ω) (a b : Fin 3) :
    (fun x => Psi Ω j a b x) =ᵐ[volume.restrict Ω] fun x => (j.2 a x) b :=
  ContinuousLinearMap.coeFn_compLp _ _

theorem continuous_divNormSq (Ω : Set X) :
    Continuous fun u : H1 Ω => divNormSq Ω u := by
  have hcont : Continuous fun u : H1 Ω => ∑ i, Psi Ω u.val i i := by
    apply continuous_finsetSum
    intro i _
    exact ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) i).compLpL 2
      (volume.restrict Ω)).continuous.comp
      ((continuous_apply i).comp (continuous_snd.comp continuous_subtype_val))
  have hEq : (fun u : H1 Ω => divNormSq Ω u) = fun u => ‖∑ i, Psi Ω u.val i i‖ ^ 2 := by
    funext u
    rw [divNormSq]
    change (∫ x in Ω, (∑ i, (u.val.2 i x) i) ^ 2) = _
    rw [show (∫ x in Ω, (∑ i, (u.val.2 i x) i) ^ 2)
        = ∫ x, (∑ i, Psi Ω u.val i i x) ^ 2 ∂(volume.restrict Ω) from by
      apply integral_congr_ae
      filter_upwards [ae_all_iff.mpr fun i => Psi_coe Ω u.val i i] with x hx
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      exact (hx i).symm]
    rw [show (∫ x, (∑ i, Psi Ω u.val i i x) ^ 2 ∂(volume.restrict Ω))
        = ∫ x, ‖(∑ i, Psi Ω u.val i i) x‖ ^ 2 ∂(volume.restrict Ω) from by
      apply integral_congr_ae
      filter_upwards [Lp.coeFn_finsetSum (s := Finset.univ)
        (f := fun i => Psi Ω u.val i i)] with x hx
      rw [hx]
      simp [Real.norm_eq_abs, sq_abs]]
    exact integral_norm_sq_eq_norm_sq _
  rw [hEq]
  exact hcont.norm.pow 2

theorem continuous_strainNormSq (Ω : Set X) :
    Continuous fun u : H1 Ω => strainNormSq Ω u := by
  have hcont : Continuous fun u : H1 Ω =>
      ∑ i, ∑ j', (1 / 2 : ℝ) ^ 2 * ‖Psi Ω u.val j' i + Psi Ω u.val i j'‖ ^ 2 := by
    apply continuous_finsetSum
    intro i _
    apply continuous_finsetSum
    intro j' _
    have h1 : Continuous fun u : H1 Ω => Psi Ω u.val j' i :=
      ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) i).compLpL 2
        (volume.restrict Ω)).continuous.comp
        ((continuous_apply j').comp (continuous_snd.comp continuous_subtype_val))
    have h2 : Continuous fun u : H1 Ω => Psi Ω u.val i j' :=
      ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) j').compLpL 2
        (volume.restrict Ω)).continuous.comp
        ((continuous_apply i).comp (continuous_snd.comp continuous_subtype_val))
    exact continuous_const.mul ((h1.add h2).norm.pow 2)
  have hEq : (fun u : H1 Ω => strainNormSq Ω u)
      = fun u => ∑ i, ∑ j', (1 / 2 : ℝ) ^ 2 * ‖Psi Ω u.val j' i + Psi Ω u.val i j'‖ ^ 2 := by
    funext u
    have hterm : ∀ (i j' : Fin 3),
        (fun x => (((u.val.2 j' x) i + (u.val.2 i x) j') / 2) ^ 2)
          =ᵐ[volume.restrict Ω]
          fun x => (1 / 2 : ℝ) ^ 2 * ‖(Psi Ω u.val j' i + Psi Ω u.val i j') x‖ ^ 2 := by
      intro i j'
      filter_upwards [Psi_coe Ω u.val j' i, Psi_coe Ω u.val i j',
        Lp.coeFn_add (Psi Ω u.val j' i) (Psi Ω u.val i j')] with x h1 h2 h3
      rw [h3]
      simp only [Pi.add_apply]
      rw [h1, h2, Real.norm_eq_abs, div_pow, sq_abs]
      ring
    rw [strainNormSq]
    change (∫ x in Ω, ∑ i, ∑ j', (((u.val.2 j' x) i + (u.val.2 i x) j') / 2) ^ 2) = _
    rw [integral_finsetSum (s := Finset.univ)]
    · apply Finset.sum_congr rfl
      intro i _
      rw [integral_finsetSum (s := Finset.univ)]
      · apply Finset.sum_congr rfl
        intro j' _
        rw [show (∫ x in Ω, (((u.val.2 j' x) i + (u.val.2 i x) j') / 2) ^ 2)
            = ∫ x, (1 / 2 : ℝ) ^ 2 * ‖(Psi Ω u.val j' i + Psi Ω u.val i j') x‖ ^ 2
                ∂(volume.restrict Ω) from integral_congr_ae (hterm i j')]
        rw [integral_const_mul, integral_norm_sq_eq_norm_sq]
      · intro j' _
        have hInt2 : Integrable (fun x => (1 / 2 : ℝ) ^ 2
            * ‖(Psi Ω u.val j' i + Psi Ω u.val i j') x‖ ^ 2) (volume.restrict Ω) := by
          simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat] using
            ((Lp.memLp (Psi Ω u.val j' i + Psi Ω u.val i j')).integrable_norm_rpow
              (p := 2) (by norm_num) (by simp)).const_mul (μ := volume.restrict Ω) ((1 / 2 : ℝ) ^ 2)
        exact Integrable.congr hInt2 (hterm i j').symm
    · intro i _
      apply integrable_finsetSum
      intro j' _
      have hInt2 : Integrable (fun x => (1 / 2 : ℝ) ^ 2
          * ‖(Psi Ω u.val j' i + Psi Ω u.val i j') x‖ ^ 2) (volume.restrict Ω) := by
        simpa only [ENNReal.toReal_ofNat, Real.rpow_ofNat] using
          ((Lp.memLp (Psi Ω u.val j' i + Psi Ω u.val i j')).integrable_norm_rpow
            (p := 2) (by norm_num) (by simp)).const_mul (μ := volume.restrict Ω) ((1 / 2 : ℝ) ^ 2)
      exact Integrable.congr hInt2 (hterm i j').symm
  rw [hEq]
  exact hcont

/-- Первое неравенство Корна на `H₀¹(Ω)`:
`∫_Ω |∇u|² dV + ∫_Ω (div u)² dV = 2∫_Ω ‖ε(u)‖_F² dV`.
Доказано переносом гладкого тождества (`korn_identity_smooth`) на `H1 Ω`:
непрерывность функционалов (`continuous_gradNormSq` и др.) и замыкание
тест-джетов (`closure_testJets_subtype`). -/
theorem korn_first_inequality (Ω : Set X) (u : H1 Ω) (hu : HasZeroTrace Ω u) :
    gradNormSq Ω u + divNormSq Ω u = 2 * strainNormSq Ω u :=
  korn_first_inequality_of_continuous Ω
    (by
      have h1 := continuous_gradNormSq Ω
      have h2 := continuous_divNormSq Ω
      have h3 := continuous_strainNormSq Ω
      exact (h1.add h2).sub (h3.const_mul 2))
    (fun u hu => closure_testJets_subtype Ω hu) u hu

/-- Энергия упругости в «объёмно-девиаторной» форме:
`energy = ∫ [K·(div u)² + 2G·(‖ε‖² - (div u)²/3)]`. -/
theorem energy_decomposition (Ω : Set X) (K0 G0 : X → ℝ) (u : H1 Ω) :
    energy Ω K0 G0 u u
      = ∫ x, (K0 x * (div Ω u x) ^ 2 +
          2 * G0 x * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
            - (div Ω u x) ^ 2 / 3)) ∂(volume.restrict Ω) := by
  rw [energy]
  congr 1
  ext x
  ring

/-- Подъём граничных данных: для любого класса `f` существует `u : H1 Ω`
со следом `f` (представитель `Quot.out`). -/
theorem exists_trace_eq (Ω : Set X) (f : BoundaryData Ω) : ∃ u : H1 Ω, trace Ω u = f :=
  ⟨Quot.out f, Quot.out_eq f⟩

/-- **Коэрцитивность энергии в собственной формулировке** `H1 Ω`:
при `K₀ ≥ k_min > 0`, `G₀ ≥ g_min > 0` существует `c > 0` такое, что
`c * gradNormSq u ≤ energy Ω K₀ G₀ u u` для всех `u` с нулевым следом.

Это более сильная (и истинная) форма коэрцитивности, чем `energy_coercive` из
`VariationalEllipticity.lean`: не нужна `∫|u|²` (неравенство Пуанкаре–Фридрихса,
которого нет в Mathlib). Доказательство: энергия в объёмно-девиаторной форме
(`energy_decomposition`), тождество Корна (`korn_first_inequality`) и
`‖ε‖² - d²/3 ≥ 0`. -/
theorem energy_coercive_grad (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (kmin gmin : ℝ) (hk : 0 < kmin) (hg : 0 < gmin)
    (hK : ∀ x ∈ closure Ω, kmin ≤ K0 x) (hG : ∀ x ∈ closure Ω, gmin ≤ G0 x) :
    ∃ c > 0, ∀ u : H1 Ω, HasZeroTrace Ω u →
      c * gradNormSq Ω u ≤ energy Ω K0 G0 u u := by
  classical
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω hKG
  refine ⟨min kmin gmin, lt_min hk hg, ?_⟩
  intro u hu
  set D := divNormSq Ω u with hD
  set E := strainNormSq Ω u with hE
  have hkorn : gradNormSq Ω u + D = 2 * E := korn_first_inequality Ω u hu
  have hDint : Integrable (fun x => div Ω u x * div Ω u x) (volume.restrict Ω) :=
    integrable_div_mul_div Ω u u
  have hSint : Integrable
      (fun x => ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j) (volume.restrict Ω) :=
    integrable_strain_mul_strain Ω u u
  have hdev : ∀ x, 0 ≤ ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j - (div Ω u x) ^ 2 / 3 := by
    intro x
    have h1 := deviatoric_sq_nonneg (fun i j => strain Ω u x i j)
    have h2 : div Ω u x = ∑ i, strain Ω u x i i := div_eq_sum_strain Ω u x
    have h3 : ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
        = ∑ i, ∑ j, (strain Ω u x i j) ^ 2 := by
      simp only [pow_two]
    rw [h3, h2]
    exact h1
  have hEnInt : Integrable (energyIntegrand Ω K0 G0 u u) (volume.restrict Ω) :=
    integrable_energyIntegrand Ω hΩ K0 G0 hKc hGc u u
  -- два слагаемых нижней границы
  set A : X → ℝ := fun x => kmin * (div Ω u x * div Ω u x) with hAdef
  set B : X → ℝ := fun x => (2 * gmin) * (∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
      - (1 / 3) * (div Ω u x * div Ω u x)) with hBdef
  have hA : Integrable A (volume.restrict Ω) := by
    rw [hAdef]
    exact hDint.const_mul kmin
  have hB : Integrable B (volume.restrict Ω) := by
    rw [hBdef]
    exact (hSint.sub (hDint.const_mul (1 / 3))).const_mul (2 * gmin)
  have hmono : ∫ x in Ω, (A x + B x) ≤ ∫ x, energyIntegrand Ω K0 G0 u u x ∂(volume.restrict Ω) := by
    apply integral_mono_ae (hA.add hB) hEnInt
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
    simp only [hAdef, hBdef, Pi.add_apply]
    rw [energyIntegrand]
    have hKx : kmin ≤ K0 x := hK x (subset_closure hx)
    have hGx : gmin ≤ G0 x := hG x (subset_closure hx)
    have hd2 : 0 ≤ div Ω u x * div Ω u x := mul_self_nonneg _
    have hdv : 0 ≤ ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
        - (div Ω u x) ^ 2 / 3 := hdev x
    have hdv' : 0 ≤ ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
        - (1 / 3) * (div Ω u x * div Ω u x) := by
      have : (div Ω u x) ^ 2 / 3 = (1 / 3) * (div Ω u x * div Ω u x) := by
        rw [sq]; ring
      rwa [this] at hdv
    nlinarith [mul_nonneg (sub_nonneg.mpr hKx) hd2,
      mul_nonneg (sub_nonneg.mpr hGx) hdv']
  have hAval : ∫ x in Ω, A x = kmin * D := by
    rw [hAdef, hD, divNormSq]
    rw [integral_const_mul]
    congr 1
    apply integral_congr_ae
    filter_upwards with x
    rw [sq]
  have hBval : ∫ x in Ω, B x = 2 * gmin * (E - D / 3) := by
    rw [hBdef]
    rw [integral_const_mul, integral_sub hSint (hDint.const_mul (1 / 3))]
    have hE' : E = ∫ x in Ω, ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j := by
      rw [hE, strainNormSq]
      apply integral_congr_ae
      filter_upwards with x
      simp only [pow_two]
    have hD' : ∫ x in Ω, (1 / 3) * (div Ω u x * div Ω u x) = D / 3 := by
      have hdd : ∫ x in Ω, div Ω u x * div Ω u x = D := by
        rw [hD, divNormSq]
        apply integral_congr_ae
        filter_upwards with x
        rw [sq]
      rw [integral_const_mul, hdd]
      ring
    rw [hE', hD']
  have hlowval : ∫ x in Ω, (A x + B x) = 2 * gmin * E + (kmin - 2 * gmin / 3) * D := by
    rw [show (fun x => A x + B x) = A + B from rfl, integral_add' hA hB, hAval, hBval]
    ring
  have hfin : min kmin gmin * gradNormSq Ω u
      ≤ 2 * gmin * E + (kmin - 2 * gmin / 3) * D := by
    have hG0 : 0 ≤ gradNormSq Ω u := by
      rw [gradNormSq]
      exact integral_nonneg fun x => Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k _ =>
        mul_self_nonneg _
    have hD0 : 0 ≤ D := by
      rw [hD, divNormSq]
      exact integral_nonneg fun x => sq_nonneg _
    have h2 : min kmin gmin * gradNormSq Ω u ≤ gmin * gradNormSq Ω u :=
      mul_le_mul_of_nonneg_right (min_le_right _ _) hG0
    have hID : (kmin + gmin / 3) * D = (kmin - 2 * gmin / 3) * D + gmin * D := by ring
    have h4 : 0 ≤ (kmin + gmin / 3) * D := mul_nonneg (by linarith) hD0
    have h5 : 2 * gmin * E = gmin * gradNormSq Ω u + gmin * D := by
      rw [show 2 * gmin * E = gmin * (2 * E) by ring, hkorn.symm]
      ring
    nlinarith [h2, h4, h5, hID]
  calc min kmin gmin * gradNormSq Ω u
      ≤ 2 * gmin * E + (kmin - 2 * gmin / 3) * D := hfin
    _ = ∫ x in Ω, (A x + B x) := hlowval.symm
    _ ≤ ∫ x, energyIntegrand Ω K0 G0 u u x ∂(volume.restrict Ω) := hmono

end

end Tev.L01.Continuum.Calderon
