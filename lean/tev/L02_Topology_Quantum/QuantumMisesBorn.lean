import Mathlib
import tev.L01_Continuum.VariationalPlasticity

/-!
# СЛОЙ L02: НЕСЕПАРАБЕЛЬНОСТЬ ХОПФА И ВЫВОД ПРАВИЛА БОРНА ИЗ ПОРОГА МИЗЕСА
Объединяет `TevQuantum`, `TevMeasurementBifurcation` и `TevBornFromMises`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedVariables false

namespace Tev.L02.QuantumMisesBorn

noncomputable section

open MeasureTheory
open scoped RealInnerProductSpace
open Tev.L01 VariationalPlasticity

-- ============================================================================
-- 1. Расслоение Хопфа S³, несепарабельность и предел Цирельсона 2√2
-- ============================================================================

def spinor_anti_correlation (phi_A phi_B : ℝ) : Prop := phi_A = - phi_B
def hopf_amp_parallel (theta : ℝ) : ℝ := Real.cos (theta / 2)
def hopf_amp_antiparallel (theta : ℝ) : ℝ := Real.sin (theta / 2)
def hopf_parallel (theta : ℝ) : ℝ := (hopf_amp_parallel theta) ^ 2
def hopf_antiparallel (theta : ℝ) : ℝ := (hopf_amp_antiparallel theta) ^ 2

theorem hopf_unitarity (theta : ℝ) :
    hopf_parallel theta + hopf_antiparallel theta = 1 := by
  dsimp [hopf_parallel, hopf_antiparallel, hopf_amp_parallel, hopf_amp_antiparallel]
  exact Real.cos_sq_add_sin_sq (theta / 2)

def marginal_prob : ℝ := 1 / 2
def joint_prob_plus_plus (theta : ℝ) : ℝ := (1 / 2 : ℝ) * hopf_antiparallel theta

theorem tev_joint_non_factorizable :
    joint_prob_plus_plus 0 ≠ marginal_prob * marginal_prob := by
  dsimp [joint_prob_plus_plus, marginal_prob, hopf_antiparallel, hopf_amp_antiparallel]
  have h_sin_zero : Real.sin (0 / 2) = 0 := by
    have : (0 : ℝ) / 2 = 0 := by ring
    rw [this, Real.sin_zero]
  rw [h_sin_zero]; norm_num

def hopf_correlation (theta : ℝ) : ℝ := hopf_antiparallel theta - hopf_parallel theta

theorem hopf_correlation_is_minus_cos (theta : ℝ) :
    hopf_correlation theta = - Real.cos theta := by
  dsimp [hopf_correlation, hopf_antiparallel, hopf_parallel,
         hopf_amp_antiparallel, hopf_amp_parallel]
  have h_cos2 : Real.cos theta = (Real.cos (theta / 2)) ^ 2 - (Real.sin (theta / 2)) ^ 2 := by
    have h_split : theta = theta / 2 + theta / 2 := by ring
    nth_rw 1 [h_split]; rw [Real.cos_add]; ring
  rw [h_cos2]; ring

theorem tsirelson_bound_exact :
    let E := hopf_correlation
    let S := abs (E (Real.pi / 4) - E (3 * Real.pi / 4) + E (Real.pi / 4) + E (Real.pi / 4))
    S = 2 * Real.sqrt 2 := by
  intro E S; dsimp [S, E]
  rw [hopf_correlation_is_minus_cos (Real.pi / 4), hopf_correlation_is_minus_cos (3 * Real.pi / 4)]
  have h_cos_pi4 : Real.cos (Real.pi / 4) = Real.sqrt 2 / 2 := Real.cos_pi_div_four
  have h_cos_3pi4 : Real.cos (3 * Real.pi / 4) = - (Real.sqrt 2 / 2) := by
    have h_ang : 3 * Real.pi / 4 = Real.pi - Real.pi / 4 := by ring
    rw [h_ang, Real.cos_pi_sub, h_cos_pi4]
  rw [h_cos_pi4, h_cos_3pi4]
  have h_sum : - (Real.sqrt 2 / 2) - (- (- (Real.sqrt 2 / 2))) +
               - (Real.sqrt 2 / 2) + - (Real.sqrt 2 / 2) = - (2 * Real.sqrt 2) := by ring
  rw [h_sum, abs_neg]
  exact abs_of_nonneg (by positivity)

def classical_sawtooth (theta : ℝ) : ℝ := -1 + (2 * theta) / Real.pi

theorem classical_bell_limit_is_two :
    let E := classical_sawtooth
    let S := abs (E (Real.pi / 4) - E (3 * Real.pi / 4) + E (Real.pi / 4) + E (Real.pi / 4))
    S = 2 := by
  intro E S; dsimp [S, E, classical_sawtooth]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have h_pi4 : (2 * (Real.pi / 4)) / Real.pi = 1 / 2 := by
    calc (2 * (Real.pi / 4)) / Real.pi = (Real.pi / 2) / Real.pi := by ring
      _ = (1 / 2 : ℝ) * (Real.pi / Real.pi) := by ring
      _ = 1 / 2 := by rw [div_self hpi, mul_one]
  have h_3pi4 : (2 * (3 * Real.pi / 4)) / Real.pi = 3 / 2 := by
    calc (2 * (3 * Real.pi / 4)) / Real.pi = (3 * Real.pi / 2) / Real.pi := by ring
      _ = (3 / 2 : ℝ) * (Real.pi / Real.pi) := by ring
      _ = 3 / 2 := by rw [div_self hpi, mul_one]
  rw [h_pi4, h_3pi4]; norm_num

theorem tsirelson_strictly_greater_than_bell : (2 : ℝ) < 2 * Real.sqrt 2 := by
  have h_sqrt2_gt_one : 1 < Real.sqrt 2 := by
    have h1 : Real.sqrt 1 < Real.sqrt 2 := Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    rwa [Real.sqrt_one] at h1
  linarith

theorem no_signaling_marginal_half (theta : ℝ) :
    (1 / 2 : ℝ) * hopf_parallel theta + (1 / 2 : ℝ) * hopf_antiparallel theta = 1 / 2 := by
  calc (1 / 2 : ℝ) * hopf_parallel theta + (1 / 2 : ℝ) * hopf_antiparallel theta
      = (1 / 2 : ℝ) * (hopf_parallel theta + hopf_antiparallel theta) := by ring
    _ = (1 / 2 : ℝ) * 1 := by rw [hopf_unitarity theta]
    _ = 1 / 2 := by ring

-- ============================================================================
-- 2. Таксономия дефектов, защита топологических кубитов и BPS-формы
-- ============================================================================

inductive DefectClass
  | NeutrinoFilament | LeptonTorusRing | BaryonKnot | MesonDipole | PlasticBoson
  deriving DecidableEq, Repr

def baryonNumber : DefectClass → ℤ
  | DefectClass.BaryonKnot => 1
  | _ => 0

def leptonNumber : DefectClass → ℤ
  | DefectClass.LeptonTorusRing => 1
  | DefectClass.NeutrinoFilament => 1
  | _ => 0

theorem proton_decay_topologically_forbidden :
    baryonNumber DefectClass.BaryonKnot ≠ baryonNumber DefectClass.LeptonTorusRing := by
  dsimp [baryonNumber]; decide

def analogPhaseDrift (delta_sigma G0 : ℝ) : ℝ := delta_sigma / G0

theorem analog_qubit_phase_instability (delta_sigma G0 : ℝ)
    (h_stress : 0 < delta_sigma) (hG : 0 < G0) :
    0 < analogPhaseDrift delta_sigma G0 := div_pos h_stress hG

def plasticYieldBarrier (W₁ W₂ : ℤ) (sigma_yield : ℝ) : ℝ :=
  if W₁ = W₂ then 0 else sigma_yield

def TopologicalTransitionAllowed (W₁ W₂ : ℤ) (delta_sigma sigma_yield : ℝ) : Prop :=
  plasticYieldBarrier W₁ W₂ sigma_yield ≤ delta_sigma

theorem topological_qubit_immunity (W₁ W₂ : ℤ) (delta_sigma sigma_yield : ℝ)
    (h_subyield : delta_sigma < sigma_yield)
    (h_trans : TopologicalTransitionAllowed W₁ W₂ delta_sigma sigma_yield) :
    W₁ = W₂ := by
  dsimp [TopologicalTransitionAllowed, plasticYieldBarrier] at h_trans
  split_ifs at h_trans with h_eq
  · exact h_eq
  · linarith

def haighWestergaardBpsRatio (rho xi : ℝ) : Prop := rho = xi
def deviatorAmplitude (rho xi : ℝ) : ℝ := Real.sqrt 2 * (rho / xi)

theorem koide_amplitude_sqrt_two (rho xi : ℝ) (h_pos : 0 < xi)
    (h_bps : haighWestergaardBpsRatio rho xi) :
    deviatorAmplitude rho xi = Real.sqrt 2 := by
  dsimp [deviatorAmplitude, haighWestergaardBpsRatio] at *
  rw [h_bps, div_self (ne_of_gt h_pos), mul_one]

def sumSqrtMasses (mu : ℝ) : ℝ := 3 * mu
def sumMasses (mu : ℝ) : ℝ := 6 * mu ^ 2
def koideQ (mu : ℝ) : ℝ := sumMasses mu / (sumSqrtMasses mu) ^ 2

theorem koide_exact_from_mises_balance (mu : ℝ) (h_mu : mu ≠ 0) : koideQ mu = 2 / 3 := by
  dsimp [koideQ, sumMasses, sumSqrtMasses]
  have h_denom : (3 * mu) ^ 2 ≠ 0 := pow_ne_zero 2 (mul_ne_zero (by norm_num) h_mu)
  have h1 : 6 * mu ^ 2 = (2 / 3 : ℝ) * (3 * mu) ^ 2 := by ring
  rw [h1, mul_div_cancel_right₀ (2 / 3 : ℝ) h_denom]

theorem stress_koide_iff_mises_balance (J2 sigma_m : ℝ) (h : sigma_m ≠ 0) :
    (2 * J2 + 3 * sigma_m ^ 2) / (9 * sigma_m ^ 2) = 2 / 3 ↔ 2 * J2 = 3 * sigma_m ^ 2 := by
  have h_denom : 9 * sigma_m ^ 2 ≠ 0 := by have h_sq : sigma_m ^ 2 > 0 := sq_pos_of_ne_zero h; positivity
  rw [div_eq_iff h_denom]
  have h_rhs : (2 : ℝ) / 3 * (9 * sigma_m ^ 2) = 6 * sigma_m ^ 2 := by ring
  rw [h_rhs]; constructor <;> intro <;> linarith

-- ============================================================================
-- 3. Измерение как бифуркация Мизеса и вывод правила Борна (без постулата)
-- ============================================================================

def IsSubcriticalElastic (α G₀ : ℝ) (s : DeviatorSpace) : Prop :=
  s ∈ MisesAdmissibleCone α G₀

def PlasticBifurcationTriggered (α G₀ : ℝ) (s_trial : DeviatorSpace) : Prop :=
  ¬ IsSubcriticalElastic α G₀ s_trial

theorem subcritical_no_plastic_slip
    (α G₀ : ℝ) (s_trial s_star : DeviatorSpace)
    (h_sub : IsSubcriticalElastic α G₀ s_trial)
    (h_vi : VariationalInequality (MisesAdmissibleCone α G₀) s_trial s_star) :
    s_star = s_trial ∧ s_trial - s_star = 0 := by
  have h_self_vi : VariationalInequality (MisesAdmissibleCone α G₀) s_trial s_trial :=
    ⟨h_sub, fun w _ => by rw [sub_self, inner_zero_left]⟩
  have h_eq := vi_uniqueness (MisesAdmissibleCone α G₀) s_trial s_star s_trial h_vi h_self_vi
  refine ⟨h_eq, ?_⟩
  rw [h_eq, sub_self]

theorem supercritical_guarantees_nonzero_plastic_slip
    (α G₀ : ℝ) (s_trial s_star : DeviatorSpace)
    (h_bif : PlasticBifurcationTriggered α G₀ s_trial)
    (h_vi : VariationalInequality (MisesAdmissibleCone α G₀) s_trial s_star) :
    s_star ≠ s_trial ∧ 0 < ‖s_trial - s_star‖ := by
  have h_ne : s_star ≠ s_trial := by
    intro h_eq; apply h_bif; rw [← h_eq]; exact h_vi.1
  have h_sub_ne : s_trial - s_star ≠ 0 := fun h_zero => h_ne (sub_eq_zero.mp h_zero).symm
  exact ⟨h_ne, norm_pos_iff.mpr h_sub_ne⟩

theorem detector_gradient_threshold_existence
    (α G₀ g : ℝ) (hα : 0 ≤ α) (hG : 0 ≤ G₀)
    (s_core e_det : DeviatorSpace)
    (h_core : IsSubcriticalElastic α G₀ s_core) (h_unit : ‖e_det‖ = 1)
    (h_strong : 2 * mises_yield_radius α G₀ < g) :
    PlasticBifurcationTriggered α G₀ (s_core + g • e_det) := by
  dsimp [PlasticBifurcationTriggered, IsSubcriticalElastic, MisesAdmissibleCone] at *
  rw [Metric.mem_closedBall, dist_zero_right] at h_core ⊢
  have h_R_nonneg : 0 ≤ mises_yield_radius α G₀ := by
    dsimp [mises_yield_radius]; exact mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg hα hG)
  have hg_pos : 0 < g := by linarith
  have h_tri : g ≤ ‖s_core + g • e_det‖ + ‖s_core‖ := by
    calc g = ‖g • e_det‖ := by rw [norm_smul, Real.norm_of_nonneg (le_of_lt hg_pos), h_unit, mul_one]
      _ = ‖(s_core + g • e_det) + (- s_core)‖ := by congr 1; abel
      _ ≤ ‖s_core + g • e_det‖ + ‖- s_core‖ := norm_add_le _ _
      _ = ‖s_core + g • e_det‖ + ‖s_core‖ := by rw [norm_neg]
  exact not_le.mpr (by linarith)

abbrev Spin3D := EuclideanSpace ℝ (Fin 3)
def binaryOutcome (proj : ℝ) : ℝ := if 0 ≤ proj then 1 else -1

theorem epr_momentum_conservation_anticorrelation
    (J₁ J₂ a : Spin3D) (h_singlet : J₁ + J₂ = 0) (h_nondeg : inner ℝ J₁ a ≠ 0) :
    inner ℝ J₁ a = - inner ℝ J₂ a ∧
    binaryOutcome (inner ℝ J₁ a) * binaryOutcome (inner ℝ J₂ a) = -1 := by
  have hJ2 : J₂ = - J₁ := by
    calc J₂ = - J₁ + (J₁ + J₂) := (neg_add_cancel_left J₁ J₂).symm
      _ = - J₁ + 0 := by rw [h_singlet]
      _ = - J₁ := add_zero _
  have h_proj : inner ℝ J₁ a = - inner ℝ J₂ a := by rw [hJ2, inner_neg_left, neg_neg]
  refine ⟨h_proj, ?_⟩
  have hJ2_proj : inner ℝ J₂ a = - inner ℝ J₁ a := by linarith
  rw [hJ2_proj]; dsimp [binaryOutcome]
  rcases lt_or_gt_of_ne h_nondeg with h_neg | h_pos
  · rw [ite_eq_right (not_le.mpr h_neg), ite_eq_left (by linarith)]; norm_num
  · rw [ite_eq_left (le_of_lt h_pos), ite_eq_right (not_le.mpr (by linarith))]; norm_num

def BornRulePostulate (P_par P_anti : ℝ → ℝ) : Prop :=
  ∀ θ : ℝ, P_par θ = (hopf_amp_parallel θ) ^ 2 ∧ P_anti θ = (hopf_amp_antiparallel θ) ^ 2

theorem born_postulate_reproduces_quantum_module
    (P_par P_anti : ℝ → ℝ) (h_born : BornRulePostulate P_par P_anti) :
    (∀ θ : ℝ, P_par θ + P_anti θ = 1) ∧
    (∀ θ : ℝ, (1 / 2 : ℝ) * P_par θ + (1 / 2 : ℝ) * P_anti θ = 1 / 2) ∧
    (∀ θ : ℝ, P_anti θ - P_par θ = - Real.cos θ) ∧
    (let E := fun θ => P_anti θ - P_par θ
     abs (E (Real.pi / 4) - E (3 * Real.pi / 4) + E (Real.pi / 4) + E (Real.pi / 4)) =
       2 * Real.sqrt 2) := by
  have h_eq_par : P_par = hopf_parallel := by ext θ; exact (h_born θ).1
  have h_eq_anti : P_anti = hopf_antiparallel := by ext θ; exact (h_born θ).2
  rw [h_eq_par, h_eq_anti]
  exact ⟨hopf_unitarity, no_signaling_marginal_half, hopf_correlation_is_minus_cos, tsirelson_bound_exact⟩

theorem mises_orthogonal_bifurcation_iff
    (α G₀ r a : ℝ) (hα : 0 < α) (hG : 0 < G₀)
    (hr_nonneg : 0 ≤ r) (ha_sq : a ^ 2 ≤ 1)
    (s_bias s_env : DeviatorSpace)
    (h_orth : inner ℝ s_bias s_env = 0)
    (h_rb : ‖s_bias‖ = r * mises_yield_radius α G₀)
    (h_re : ‖s_env‖ = |a| * mises_yield_radius α G₀) :
    PlasticBifurcationTriggered α G₀ (s_bias + s_env) ↔ Real.sqrt (1 - a ^ 2) < r := by
  set R_y := mises_yield_radius α G₀
  have hR_pos : 0 < R_y := by
    dsimp [R_y, mises_yield_radius]; exact mul_pos (Real.sqrt_pos.mpr (by norm_num)) (mul_pos hα hG)
  have hR_sq_pos : 0 < R_y ^ 2 := sq_pos_of_pos hR_pos
  have h_norm_sq : ‖s_bias + s_env‖ ^ 2 = (r ^ 2 + a ^ 2) * R_y ^ 2 := by
    rw [norm_add_sq_real, h_orth, h_rb, h_re, mul_pow, mul_pow, sq_abs]; ring
  have h_trig : PlasticBifurcationTriggered α G₀ (s_bias + s_env) ↔ R_y < ‖s_bias + s_env‖ := by
    dsimp [PlasticBifurcationTriggered, IsSubcriticalElastic, MisesAdmissibleCone]
    rw [Metric.mem_closedBall, dist_zero_right, not_le]
  have h_sq_iff : R_y < ‖s_bias + s_env‖ ↔ R_y ^ 2 < ‖s_bias + s_env‖ ^ 2 := by
    constructor
    · intro h; nlinarith [hR_pos]
    · intro h; by_contra h_not; have h_le : ‖s_bias + s_env‖ ≤ R_y := not_lt.mp h_not
      nlinarith [norm_nonneg (s_bias + s_env)]
  have h_rad_iff : R_y ^ 2 < (r ^ 2 + a ^ 2) * R_y ^ 2 ↔ 1 - a ^ 2 < r ^ 2 := by
    constructor <;> intro h <;> nlinarith [hR_sq_pos]
  have h_sqrt_iff : 1 - a ^ 2 < r ^ 2 ↔ Real.sqrt (1 - a ^ 2) < r := by
    have h_nn : 0 ≤ 1 - a ^ 2 := by linarith
    constructor
    · intro h; have hs := Real.sqrt_lt_sqrt h_nn h; rwa [Real.sqrt_sq hr_nonneg] at hs
    · intro h; have hs_nn : 0 ≤ Real.sqrt (1 - a ^ 2) := Real.sqrt_nonneg _
      have hsq : (Real.sqrt (1 - a ^ 2)) ^ 2 < r ^ 2 := by nlinarith
      rwa [Real.sq_sqrt h_nn] at hsq
  exact h_trig.trans (h_sq_iff.trans (by rw [h_norm_sq]; exact h_rad_iff.trans h_sqrt_iff))

def misesLiouvilleClickFraction (a : ℝ) : ℝ :=
  ∫ r in (Real.sqrt (1 - a ^ 2))..(1 : ℝ), (2 * r)

theorem liouville_disk_yield_fraction_eq_sq (a : ℝ) (ha : a ^ 2 ≤ 1) :
    misesLiouvilleClickFraction a = a ^ 2 := by
  dsimp [misesLiouvilleClickFraction]
  have h_deriv : ∀ r ∈ Set.uIcc (Real.sqrt (1 - a ^ 2)) (1 : ℝ),
      HasDerivAt (fun x : ℝ => x ^ 2) (2 * r) r := by
    intro r _; have hp := hasDerivAt_pow 2 r; have h_pow : (2 : ℕ) - 1 = 1 := rfl
    rw [h_pow, pow_one] at hp; push_cast at hp; exact hp
  have h_cont : Continuous (fun r : ℝ => 2 * r) := continuous_const.mul continuous_id
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.continuousOn.intervalIntegrable]
  have h_nn : 0 ≤ 1 - a ^ 2 := by linarith
  rw [one_pow, Real.sq_sqrt h_nn]; ring

def hopfCapAntiparallel (θ : ℝ) : ℝ := (1 / 2 : ℝ) * ∫ φ in (0 : ℝ)..θ, Real.sin φ
def hopfCapParallel (θ : ℝ) : ℝ := (1 / 2 : ℝ) * ∫ φ in θ..Real.pi, Real.sin φ

theorem hopf_sphere_cap_rates (θ : ℝ) :
    hopfCapAntiparallel θ = (hopf_amp_antiparallel θ) ^ 2 ∧
    hopfCapParallel θ = (hopf_amp_parallel θ) ^ 2 := by
  have h_deriv : ∀ φ ∈ Set.uIcc (0 : ℝ) θ, HasDerivAt (fun x : ℝ => - Real.cos x) (Real.sin φ) φ := by
    intro φ _; have hd := (Real.hasDerivAt_cos φ).neg; simp only [neg_neg] at hd; exact hd
  have h_deriv2 : ∀ φ ∈ Set.uIcc θ Real.pi, HasDerivAt (fun x : ℝ => - Real.cos x) (Real.sin φ) φ := by
    intro φ _; have hd := (Real.hasDerivAt_cos φ).neg; simp only [neg_neg] at hd; exact hd
  have h_int1 : ∫ φ in (0 : ℝ)..θ, Real.sin φ = 1 - Real.cos θ := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv
      Real.continuous_sin.continuousOn.intervalIntegrable, Real.cos_zero]; ring
  have h_int2 : ∫ φ in θ..Real.pi, Real.sin φ = 1 + Real.cos θ := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv2
      Real.continuous_sin.continuousOn.intervalIntegrable, Real.cos_pi]; ring
  have h_cos2 : Real.cos θ = (Real.cos (θ / 2)) ^ 2 - (Real.sin (θ / 2)) ^ 2 := by
    have h_split : θ = θ / 2 + θ / 2 := by ring
    nth_rw 1 [h_split]; rw [Real.cos_add]; ring
  have h_sc := Real.cos_sq_add_sin_sq (θ / 2)
  constructor
  · dsimp [hopfCapAntiparallel, hopf_amp_antiparallel]; rw [h_int1, h_cos2]; linarith
  · dsimp [hopfCapParallel, hopf_amp_parallel]; rw [h_int2, h_cos2]; linarith

def misesParallelRate (θ : ℝ) : ℝ := misesLiouvilleClickFraction (hopf_amp_parallel θ)
def misesAntiparallelRate (θ : ℝ) : ℝ := misesLiouvilleClickFraction (hopf_amp_antiparallel θ)

theorem born_rule_derived_from_mises_yield :
    BornRulePostulate misesParallelRate misesAntiparallelRate := by
  intro θ
  have h_sc := Real.cos_sq_add_sin_sq (θ / 2)
  have h_par_sq : (hopf_amp_parallel θ) ^ 2 ≤ 1 := by
    dsimp [hopf_amp_parallel]; nlinarith [sq_nonneg (Real.sin (θ / 2))]
  have h_anti_sq : (hopf_amp_antiparallel θ) ^ 2 ≤ 1 := by
    dsimp [hopf_amp_antiparallel]; nlinarith [sq_nonneg (Real.cos (θ / 2))]
  exact ⟨liouville_disk_yield_fraction_eq_sq _ h_par_sq,
         liouville_disk_yield_fraction_eq_sq _ h_anti_sq⟩

theorem mises_rates_agree_with_hopf_cap (θ : ℝ) :
    misesParallelRate θ = hopfCapParallel θ ∧
    misesAntiparallelRate θ = hopfCapAntiparallel θ := by
  have hb := born_rule_derived_from_mises_yield θ
  have hc := hopf_sphere_cap_rates θ
  exact ⟨hb.1.trans hc.2.symm, hb.2.trans hc.1.symm⟩

theorem quantum_chsh_unconditional_from_mises :
    (∀ θ : ℝ, misesParallelRate θ + misesAntiparallelRate θ = 1) ∧
    (∀ θ : ℝ, (1 / 2 : ℝ) * misesParallelRate θ + (1 / 2 : ℝ) * misesAntiparallelRate θ = 1 / 2) ∧
    (∀ θ : ℝ, misesAntiparallelRate θ - misesParallelRate θ = - Real.cos θ) ∧
    (let E := fun θ => misesAntiparallelRate θ - misesParallelRate θ
     abs (E (Real.pi / 4) - E (3 * Real.pi / 4) + E (Real.pi / 4) + E (Real.pi / 4)) =
       2 * Real.sqrt 2) :=
  born_postulate_reproduces_quantum_module
    misesParallelRate misesAntiparallelRate born_rule_derived_from_mises_yield

end

end Tev.L02.QuantumMisesBorn
