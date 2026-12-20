import Mathlib
import tev.L00_Basis.DeviatorAlgebra

/-!
  # СЛОЙ L01: ВАРИАЦИОННОЕ НЕРАВЕНСТВО ДЮВО — ЛИОНСА НА КОНУСЕ МИЗЕСА
  Объединяет `TevVariationalInequality` и бесконечномерные / L²-поточечные
  апгрейды из `TevAnalyticalUpgradesB`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedVariables false
set_option linter.unusedSectionVars false

namespace Tev.L01.VariationalPlasticity

noncomputable section

open MeasureTheory
open scoped RealInnerProductSpace

-- ============================================================================
-- 1. Абстрактная теорема Лионса — Стампаккья в гильбертовом пространстве
-- ============================================================================

section AbstractVI

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def VariationalInequality (K : Set E) (y u : E) : Prop :=
  u ∈ K ∧ ∀ w ∈ K, 0 ≤ inner ℝ (u - y) (w - u)

theorem vi_uniqueness (K : Set E) (y u₁ u₂ : E)
    (h₁ : VariationalInequality K y u₁)
    (h₂ : VariationalInequality K y u₂) :
    u₁ = u₂ := by
  rcases h₁ with ⟨hu1K, h_ineq1⟩
  rcases h₂ with ⟨hu2K, h_ineq2⟩
  have h1 := h_ineq1 u₂ hu2K
  have h2 := h_ineq2 u₁ hu1K
  have h_diff : inner ℝ (u₁ - u₂) (u₁ - u₂) =
      - inner ℝ (u₁ - y) (u₂ - u₁) - inner ℝ (u₂ - y) (u₁ - u₂) := by
    calc
      inner ℝ (u₁ - u₂) (u₁ - u₂)
        = inner ℝ ((u₁ - y) - (u₂ - y)) (u₁ - u₂) := by congr 1; abel
      _ = inner ℝ (u₁ - y) (u₁ - u₂) - inner ℝ (u₂ - y) (u₁ - u₂) := inner_sub_left _ _ _
      _ = inner ℝ (u₁ - y) (- (u₂ - u₁)) - inner ℝ (u₂ - y) (u₁ - u₂) := by congr 2; abel
      _ = - inner ℝ (u₁ - y) (u₂ - u₁) - inner ℝ (u₂ - y) (u₁ - u₂) := by rw [inner_neg_right]
  have h_le : inner ℝ (u₁ - u₂) (u₁ - u₂) ≤ 0 := by rw [h_diff]; linarith
  have h_ge : 0 ≤ inner ℝ (u₁ - u₂) (u₁ - u₂) := real_inner_self_nonneg
  have h_zero : inner ℝ (u₁ - u₂) (u₁ - u₂) = 0 := le_antisymm h_le h_ge
  exact sub_eq_zero.mp (inner_self_eq_zero.mp h_zero)

theorem vi_existence [CompleteSpace E] (K : Set E)
    (hK_nonempty : K.Nonempty) (hK_closed : IsClosed K) (hK_convex : Convex ℝ K)
    (y : E) :
    ∃ u, VariationalInequality K y u := by
  have hK_complete : IsComplete K := hK_closed.isComplete
  obtain ⟨u, huK, h_min⟩ := exists_norm_eq_iInf_of_complete_convex hK_nonempty hK_complete hK_convex y
  rw [norm_eq_iInf_iff_real_inner_le_zero hK_convex huK] at h_min
  refine ⟨u, huK, ?_⟩
  intro w hw
  have h_le := h_min w hw
  have h_neg : inner ℝ (u - y) (w - u) = - inner ℝ (y - u) (w - u) := by
    have h_rev : u - y = - (y - u) := by abel
    rw [h_rev, inner_neg_left]
  rw [h_neg]
  linarith

theorem lions_stampacchia_unique_solution [CompleteSpace E] (K : Set E)
    (hK_nonempty : K.Nonempty) (hK_closed : IsClosed K) (hK_convex : Convex ℝ K)
    (y : E) :
    ∃! u, VariationalInequality K y u := by
  obtain ⟨u, hu⟩ := vi_existence K hK_nonempty hK_closed hK_convex y
  refine ⟨u, hu, ?_⟩
  intro v hv
  exact vi_uniqueness K y v u hv hu

theorem maximum_plastic_dissipation_principle
    (K : Set E) (s_trial s_star : E)
    (h_vi : VariationalInequality K s_trial s_star) :
    let delta_eps_p := s_trial - s_star
    ∀ tau ∈ K, 0 ≤ inner ℝ (s_star - tau) delta_eps_p := by
  intro delta_eps_p tau htau
  rcases h_vi with ⟨_, h_ineq⟩
  have h_w := h_ineq tau htau
  dsimp [delta_eps_p]
  have h_id : inner ℝ (s_star - tau) (s_trial - s_star) = inner ℝ (s_star - s_trial) (tau - s_star) := by
    calc
      inner ℝ (s_star - tau) (s_trial - s_star)
        = inner ℝ (- (tau - s_star)) (- (s_star - s_trial)) := by congr 1 <;> abel
      _ = inner ℝ (tau - s_star) (s_star - s_trial) := by rw [inner_neg_left, inner_neg_right, neg_neg]
      _ = inner ℝ (s_star - s_trial) (tau - s_star) := real_inner_comm _ _
  rw [h_id]
  exact h_w

end AbstractVI

-- ============================================================================
-- 2. Конечномерный 5D-конус Мизеса
-- ============================================================================

abbrev DeviatorSpace := EuclideanSpace ℝ (Fin 5)

def mises_yield_radius (α G₀ : ℝ) : ℝ :=
  Real.sqrt (2 / 3 : ℝ) * (α * G₀)

def MisesAdmissibleCone (α G₀ : ℝ) : Set DeviatorSpace :=
  Metric.closedBall (0 : DeviatorSpace) (mises_yield_radius α G₀)

theorem mises_cone_nonempty (α G₀ : ℝ) (hα : 0 ≤ α) (hG : 0 ≤ G₀) :
    (MisesAdmissibleCone α G₀).Nonempty := by
  dsimp [MisesAdmissibleCone]
  refine ⟨(0 : DeviatorSpace), ?_⟩
  rw [Metric.mem_closedBall, dist_self]
  dsimp [mises_yield_radius]
  exact mul_nonneg (Real.sqrt_nonneg (2 / 3)) (mul_nonneg hα hG)

theorem mises_cone_closed (α G₀ : ℝ) :
    IsClosed (MisesAdmissibleCone α G₀) :=
  Metric.isClosed_closedBall

theorem mises_cone_convex (α G₀ : ℝ) :
    Convex ℝ (MisesAdmissibleCone α G₀) :=
  convex_closedBall (0 : DeviatorSpace) (mises_yield_radius α G₀)

theorem tev_mises_plastic_relaxation_exists_unique
    (α G₀ : ℝ) (hα : 0 ≤ α) (hG : 0 ≤ G₀) (s_trial : DeviatorSpace) :
    ∃! s_star, VariationalInequality (MisesAdmissibleCone α G₀) s_trial s_star :=
  lions_stampacchia_unique_solution (MisesAdmissibleCone α G₀)
    (mises_cone_nonempty α G₀ hα hG) (mises_cone_closed α G₀) (mises_cone_convex α G₀) s_trial

-- ============================================================================
-- 3. Бесконечномерный шар Мизеса и поточечный конус в L²(Ω; ℝ⁵)
-- ============================================================================

section InfiniteDimFields

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

def MisesFieldBall (R : ℝ) : Set H :=
  Metric.closedBall (0 : H) R

theorem mises_field_ball_nonempty (R : ℝ) (hR : 0 ≤ R) :
    (MisesFieldBall (H := H) R).Nonempty := by
  refine ⟨0, ?_⟩
  rw [MisesFieldBall, Metric.mem_closedBall, dist_zero_right, norm_zero]
  exact hR

theorem mises_field_ball_closed (R : ℝ) : IsClosed (MisesFieldBall (H := H) R) :=
  Metric.isClosed_closedBall

theorem mises_field_ball_convex (R : ℝ) : Convex ℝ (MisesFieldBall (H := H) R) :=
  convex_closedBall (0 : H) R

theorem tev_mises_field_projection_exists_unique (R : ℝ) (hR : 0 ≤ R) (s_trial : H) :
    ∃! s_star, VariationalInequality (MisesFieldBall (H := H) R) s_trial s_star :=
  lions_stampacchia_unique_solution (MisesFieldBall R)
    (mises_field_ball_nonempty (H := H) R hR) (mises_field_ball_closed R)
    (mises_field_ball_convex R) s_trial

theorem mises_field_maximum_dissipation (R : ℝ) (s_trial s_star : H)
    (h_vi : VariationalInequality (MisesFieldBall (H := H) R) s_trial s_star) :
    let delta_eps_p := s_trial - s_star
    ∀ tau ∈ MisesFieldBall (H := H) R, 0 ≤ inner ℝ (s_star - tau) delta_eps_p := by
  intro delta_eps_p tau htau
  exact maximum_plastic_dissipation_principle (MisesFieldBall R) s_trial s_star h_vi tau htau

end InfiniteDimFields

/-- Поточечный конус текучести Мизеса в L²(Ω; ℝ⁵): ‖s(x)‖ ≤ R п.в. относительно μ -/
def PointwiseMisesCone {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (R : ℝ) :
    Set (Lp DeviatorSpace 2 μ) :=
  { s | ∀ᵐ x ∂μ, ‖s x‖ ≤ R }

theorem pointwise_mises_cone_nonempty {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (R : ℝ) (hR : 0 ≤ R) :
    (PointwiseMisesCone μ R).Nonempty := by
  refine ⟨0, ?_⟩
  change ∀ᵐ x ∂μ, ‖(0 : Lp DeviatorSpace 2 μ) x‖ ≤ R
  filter_upwards [Lp.coeFn_zero DeviatorSpace 2 μ] with x hx
  rw [hx, Pi.zero_apply, norm_zero]
  exact hR

theorem pointwise_mises_cone_closed {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (R : ℝ) :
    IsClosed (PointwiseMisesCone μ R) := by
  refine isSeqClosed_iff_isClosed.1 fun u s hu hp => ?_
  obtain ⟨ns, _, hae⟩ := (tendstoInMeasure_of_tendsto_Lp hp).exists_seq_tendsto_ae
  have hall : ∀ᵐ x ∂μ, ∀ k, ‖(u (ns k)) x‖ ≤ R := ae_all_iff.2 fun k => hu (ns k)
  change ∀ᵐ x ∂μ, ‖s x‖ ≤ R
  filter_upwards [hae, hall] with x hx_lim hx_bd
  exact le_of_tendsto hx_lim.norm (Filter.Eventually.of_forall hx_bd)

theorem pointwise_mises_cone_convex {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (R : ℝ) :
    Convex ℝ (PointwiseMisesCone μ R) := by
  intro s₁ hs₁ s₂ hs₂ a b ha hb hab
  change ∀ᵐ x ∂μ, ‖(a • s₁ + b • s₂) x‖ ≤ R
  change ∀ᵐ x ∂μ, ‖s₁ x‖ ≤ R at hs₁
  change ∀ᵐ x ∂μ, ‖s₂ x‖ ≤ R at hs₂
  filter_upwards [Lp.coeFn_add (a • s₁) (b • s₂), Lp.coeFn_smul a s₁, Lp.coeFn_smul b s₂,
    hs₁, hs₂] with x hadd hsm1 hsm2 h1 h2
  rw [hadd, Pi.add_apply, hsm1, hsm2, Pi.smul_apply, Pi.smul_apply]
  calc
    ‖a • s₁ x + b • s₂ x‖
      ≤ ‖a • s₁ x‖ + ‖b • s₂ x‖ := norm_add_le _ _
    _ = |a| * ‖s₁ x‖ + |b| * ‖s₂ x‖ := by
          rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
    _ = a * ‖s₁ x‖ + b * ‖s₂ x‖ := by rw [abs_of_nonneg ha, abs_of_nonneg hb]
    _ ≤ a * R + b * R :=
          add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
    _ = R := by rw [← add_mul, hab, one_mul]

theorem tev_l2_pointwise_mises_projection_exists_unique
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (α G₀ : ℝ) (hα : 0 ≤ α) (hG : 0 ≤ G₀)
    (s_trial : Lp DeviatorSpace 2 μ) :
    ∃! s_star, VariationalInequality
      (PointwiseMisesCone μ (mises_yield_radius α G₀)) s_trial s_star := by
  have hR : 0 ≤ mises_yield_radius α G₀ := by
    dsimp [mises_yield_radius]
    exact mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg hα hG)
  exact lions_stampacchia_unique_solution
    (PointwiseMisesCone μ (mises_yield_radius α G₀))
    (pointwise_mises_cone_nonempty μ _ hR)
    (pointwise_mises_cone_closed μ _)
    (pointwise_mises_cone_convex μ _)
    s_trial

theorem l2_pointwise_mises_maximum_dissipation
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (α G₀ : ℝ)
    (s_trial s_star : Lp DeviatorSpace 2 μ)
    (h_vi : VariationalInequality
      (PointwiseMisesCone μ (mises_yield_radius α G₀)) s_trial s_star) :
    let delta_eps_p := s_trial - s_star
    ∀ tau ∈ PointwiseMisesCone μ (mises_yield_radius α G₀),
      0 ≤ inner ℝ (s_star - tau) delta_eps_p := by
  intro delta_eps_p tau htau
  exact maximum_plastic_dissipation_principle
    (PointwiseMisesCone μ (mises_yield_radius α G₀)) s_trial s_star h_vi tau htau

end

end Tev.L01.VariationalPlasticity
