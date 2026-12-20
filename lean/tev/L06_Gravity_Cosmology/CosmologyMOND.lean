import Mathlib
import tev.L01_Continuum.FractionalDynamics
import tev.L06_Gravity_Cosmology.GravityCascade

/-!
# СЛОЙ L06: УТЯЖКА ЭШЕЛБИ, МЕТРИКА ОТО, MOND И КОНЕЧНЫЙ РЕЗОНАТОР ХАББЛА
Объединяет `TevCosmology` и `TevContinuumCosmology`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L06.CosmologyMOND

noncomputable section

open Filter
open Tev.L01 FractionalDynamics
open Tev.L06 GravityCascade

-- ============================================================================
-- 1. Барионная асимметрия и базовый MOND
-- ============================================================================

def recoil_factor : ℚ := 3 / 14
theorem recoil_factor_exact : recoil_factor = 3 / 14 := rfl

def baryonAsymmetry (α : ℝ) : ℝ := (3 / 14 : ℝ) * α ^ 4
theorem baryon_asymmetry_pos (α : ℝ) (hα : 0 < α) : 0 < baryonAsymmetry α := by
  dsimp [baryonAsymmetry]; positivity

def mondAcceleration (c H0 : ℝ) : ℝ := c * H0 / (2 * Real.pi)
theorem mond_acceleration_pos (c H0 : ℝ) (hc : 0 < c) (hH : 0 < H0) :
    0 < mondAcceleration c H0 := by
  dsimp [mondAcceleration]; exact div_pos (mul_pos hc hH) (mul_pos (by norm_num) Real.pi_pos)

theorem tully_fisher_identity (v GN M a0 : ℝ) (hpos : 0 ≤ GN * M * a0)
    (h_mond : v ^ 2 = Real.sqrt (GN * M * a0)) :
    v ^ 4 = GN * M * a0 := by
  rw [show v ^ 4 = (v ^ 2) ^ 2 by ring, h_mond, Real.sq_sqrt hpos]

-- ============================================================================
-- 2. Бесследовость утяжки Эшелби, горизонт Шварцшильда и метрика ОТО
-- ============================================================================

def eshelbyRadialDisplacement (C r : ℝ) : ℝ := - C / r ^ 2

theorem eshelby_pull_strictly_inward (C r : ℝ) (hC : 0 < C) (hr : 0 < r) :
    eshelbyRadialDisplacement C r < 0 := by
  dsimp [eshelbyRadialDisplacement]
  have h_pos : 0 < C / r ^ 2 := div_pos hC (sq_pos_of_pos hr)
  rw [neg_div]; linarith

theorem eshelby_radial_strain_deriv (C r : ℝ) (hr : r ≠ 0) :
    HasDerivAt (eshelbyRadialDisplacement C) (2 * C / r ^ 3) r := by
  have h_fn : eshelbyRadialDisplacement C = fun x : ℝ => - C * (x ^ 2)⁻¹ := by
    ext x; dsimp [eshelbyRadialDisplacement]; rw [div_eq_mul_inv]
  rw [h_fn]
  have hm := ((hasDerivAt_pow 2 r).inv (pow_ne_zero 2 hr)).const_mul (-C)
  have h_eq : (-C) * (- (((2 : ℕ) : ℝ) * r ^ (2 - 1)) / (r ^ 2) ^ 2) = 2 * C / r ^ 3 := by
    have hp1 : (2 : ℕ) - 1 = 1 := rfl
    rw [hp1, pow_one]; push_cast
    calc (-C) * (- (2 * r) / (r ^ 2) ^ 2) = (r / r) * (2 * C / r ^ 3) := by ring
      _ = 1 * (2 * C / r ^ 3) := by rw [div_self hr]
      _ = 2 * C / r ^ 3 := by ring
  rw [h_eq] at hm; exact hm

theorem eshelby_strain_trace_zero (C r : ℝ) (hr : r ≠ 0) :
    deriv (eshelbyRadialDisplacement C) r + 2 * (eshelbyRadialDisplacement C r / r) = 0 := by
  rw [(eshelby_radial_strain_deriv C r hr).deriv]
  dsimp [eshelbyRadialDisplacement]
  rw [div_div, show r ^ 2 * r = r ^ 3 by ring]; ring

def gravitationalStrainPotential (GN M c r : ℝ) : ℝ := - (GN * M) / (c ^ 2 * r)
def effectiveG00 (GN M c r : ℝ) : ℝ := 1 + 2 * gravitationalStrainPotential GN M c r
def schwarzschildRadius (GN M c : ℝ) : ℝ := 2 * GN * M / c ^ 2

theorem metric_timelike_outside_horizon (GN M c r : ℝ)
    (hGN : 0 < GN) (hM : 0 < M) (hc : 0 < c) (h_outside : schwarzschildRadius GN M c < r) :
    0 < effectiveG00 GN M c r ∧ effectiveG00 GN M c r < 1 := by
  have hc2 : 0 < c ^ 2 := sq_pos_of_pos hc
  have hrs_nonneg : 0 ≤ schwarzschildRadius GN M c := by dsimp [schwarzschildRadius]; positivity
  have hr : 0 < r := lt_of_le_of_lt hrs_nonneg h_outside
  have hc2r : 0 < c ^ 2 * r := mul_pos hc2 hr
  have h_rs_lt : 2 * GN * M < c ^ 2 * r := by
    dsimp [schwarzschildRadius] at h_outside
    rw [mul_comm (c ^ 2) r]; exact (div_lt_iff₀ hc2).mp h_outside
  dsimp [effectiveG00, gravitationalStrainPotential]
  have h_frac_pos : 0 < (GN * M) / (c ^ 2 * r) := div_pos (mul_pos hGN hM) hc2r
  have h_2frac_lt : 2 * (GN * M / (c ^ 2 * r)) < 1 := by
    rw [show 2 * (GN * M / (c ^ 2 * r)) = (2 * GN * M) / (c ^ 2 * r) by ring]
    exact (div_lt_one hc2r).mpr h_rs_lt
  rw [neg_div]; constructor <;> linarith

theorem metric_acoustic_refractive_agreement (GN M c r : ℝ) :
    let x := (GN * M) / (c ^ 2 * r)
    let n := vacuumRefractiveIndex GN M c r
    1 - effectiveG00 GN M c r * n ^ 2 = x ^ 2 * (3 + 2 * x) := by
  intro x n
  dsimp [effectiveG00, gravitationalStrainPotential, vacuumRefractiveIndex, x, n]; ring

def newtonGFromCascade (α hbar c Mp : ℝ) : ℝ :=
  alphaG_refined α * hbar * c / Mp ^ 2

theorem newtonG_cascade_pos (α hbar c Mp : ℝ)
    (hα_pos : 0 < α) (hα_small : (21 / 5 : ℝ) * (α / Real.pi) < 1)
    (hhb : 0 < hbar) (hc : 0 < c) (hMp : 0 < Mp) :
    0 < newtonGFromCascade α hbar c Mp := by
  dsimp [newtonGFromCascade]
  exact div_pos (mul_pos (mul_pos (alphaG_refined_positive α hα_pos hα_small) hhb) hc) (sq_pos_of_pos hMp)

-- ============================================================================
-- 3. Решение Милгрома, плоские кривые вращения v⁴ → G_N M a₀ и резонатор Хаббла
-- ============================================================================

def mondAccelerationField (g_N a₀ : ℝ) : ℝ :=
  Real.sqrt ((g_N ^ 2 + Real.sqrt (g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2)) / 2)

theorem mond_interpolation_exact (g_N a₀ : ℝ) (hgN : 0 < g_N) (ha₀ : 0 < a₀) :
    let g := mondAccelerationField g_N a₀
    g ^ 2 / Real.sqrt (g ^ 2 + a₀ ^ 2) = g_N := by
  intro g
  set S := Real.sqrt (g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2)
  have hS_sq : S ^ 2 = g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 := Real.sq_sqrt (by positivity)
  have hS_nonneg : 0 ≤ S := Real.sqrt_nonneg _
  set X := (g_N ^ 2 + S) / 2
  have hX_pos : 0 < X := by dsimp [X]; have : 0 < g_N ^ 2 := sq_pos_of_pos hgN; linarith
  have hg_sq : g ^ 2 = X := by dsimp [g, mondAccelerationField]; exact Real.sq_sqrt (le_of_lt hX_pos)
  rw [hg_sq]
  have h_X_eq : X ^ 2 = g_N ^ 2 * (X + a₀ ^ 2) := by
    calc X ^ 2 = (g_N ^ 4 + 2 * g_N ^ 2 * S + S ^ 2) / 4 := by dsimp [X]; ring
      _ = (g_N ^ 4 + 2 * g_N ^ 2 * S + (g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2)) / 4 := by rw [hS_sq]
      _ = g_N ^ 2 * (X + a₀ ^ 2) := by dsimp [X]; ring
  have h_den_pos : 0 < X + a₀ ^ 2 := by positivity
  have h_sq_eq : (X / Real.sqrt (X + a₀ ^ 2)) ^ 2 = g_N ^ 2 := by
    rw [div_pow, Real.sq_sqrt (le_of_lt h_den_pos), h_X_eq]
    exact mul_div_cancel_right₀ (g_N ^ 2) (ne_of_gt h_den_pos)
  have h_root := congrArg Real.sqrt h_sq_eq
  rwa [Real.sqrt_sq (div_nonneg (le_of_lt hX_pos) (Real.sqrt_nonneg _)),
       Real.sqrt_sq (le_of_lt hgN)] at h_root

theorem mond_universal_regime_bounds (g_N a₀ : ℝ) (hgN : 0 < g_N) (ha₀ : 0 < a₀) :
    let g := mondAccelerationField g_N a₀
    (g_N ^ 2 < g ^ 2 ∧ g ^ 2 < g_N ^ 2 + a₀ ^ 2) ∧
    (g_N * a₀ < g ^ 2 ∧ g ^ 2 < g_N * a₀ + g_N ^ 2) := by
  intro g
  set S := Real.sqrt (g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2)
  have h_rad_nonneg : 0 ≤ g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 := by positivity
  have h_g_sq : g ^ 2 = (g_N ^ 2 + S) / 2 := by
    dsimp [g, mondAccelerationField]
    have : 0 ≤ S := Real.sqrt_nonneg _
    exact Real.sq_sqrt (by positivity)
  have h1 : g_N ^ 2 < S := by
    have h_lt : g_N ^ 4 < g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 := by
      have h_pos : 0 < 4 * g_N ^ 2 * a₀ ^ 2 := by positivity
      linarith
    have h_sq := Real.sqrt_lt_sqrt (by positivity) h_lt
    have h_lhs : Real.sqrt (g_N ^ 4) = g_N ^ 2 := by
      rw [show g_N ^ 4 = (g_N ^ 2) ^ 2 by ring, Real.sqrt_sq (by positivity)]
    rwa [h_lhs] at h_sq
  have h2 : 2 * g_N * a₀ < S := by
    have h_lt : (2 * g_N * a₀) ^ 2 < g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 := by
      have : 0 < g_N ^ 4 := pow_pos hgN 4
      linarith [show (2 * g_N * a₀) ^ 2 = 4 * g_N ^ 2 * a₀ ^ 2 by ring]
    have h_sq := Real.sqrt_lt_sqrt (by positivity) h_lt
    rwa [Real.sqrt_sq (by positivity)] at h_sq
  have h3 : S < g_N ^ 2 + 2 * a₀ ^ 2 := by
    have h_lt : g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 < (g_N ^ 2 + 2 * a₀ ^ 2) ^ 2 := by
      have : 0 < 4 * a₀ ^ 4 := by positivity
      linarith [show (g_N ^ 2 + 2 * a₀ ^ 2) ^ 2 = g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 + 4 * a₀ ^ 4 by ring]
    have h_sq := Real.sqrt_lt_sqrt h_rad_nonneg h_lt
    rwa [Real.sqrt_sq (by positivity)] at h_sq
  have h4 : S < g_N ^ 2 + 2 * g_N * a₀ := by
    have h_lt : g_N ^ 4 + 4 * g_N ^ 2 * a₀ ^ 2 < (g_N ^ 2 + 2 * g_N * a₀) ^ 2 := by
      have : 0 < 4 * g_N ^ 3 * a₀ := by positivity
      linarith [show (g_N ^ 2 + 2 * g_N * a₀) ^ 2 = g_N ^ 4 + 4 * g_N ^ 3 * a₀ + 4 * g_N ^ 2 * a₀ ^ 2 by ring]
    have h_sq := Real.sqrt_lt_sqrt h_rad_nonneg h_lt
    rwa [Real.sqrt_sq (by positivity)] at h_sq
  rw [h_g_sq]
  refine ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

theorem flat_rotation_curve_asymptotic_limit (GN M c H0 : ℝ)
    (hGN : 0 < GN) (hM : 0 < M) (hc : 0 < c) (hH : 0 < H0) :
    let a₀ := mondAcceleration c H0
    Tendsto (fun r : ℝ => r ^ 2 * (mondAccelerationField (GN * M / r ^ 2) a₀) ^ 2)
      atTop (nhds (GN * M * a₀)) := by
  intro a₀
  have ha₀ : 0 < a₀ := mond_acceleration_pos c H0 hc hH
  have h_inv : Tendsto (fun r : ℝ => (1 / r : ℝ)) atTop (nhds 0) :=
    tendsto_const_nhds.div_atTop tendsto_id
  have h_sq_inv : Tendsto (fun r : ℝ => (GN * M) ^ 2 * ((1 / r) * (1 / r)))
      atTop (nhds ((GN * M) ^ 2 * (0 * 0))) := tendsto_const_nhds.mul (h_inv.mul h_inv)
  have h_upper_lim : Tendsto
      (fun r : ℝ => GN * M * a₀ + (GN * M) ^ 2 * ((1 / r) * (1 / r)))
      atTop (nhds (GN * M * a₀)) := by
    have h := (tendsto_const_nhds (x := GN * M * a₀)).add h_sq_inv
    rw [show GN * M * a₀ + (GN * M) ^ 2 * (0 * 0) = GN * M * a₀ by ring] at h; exact h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h_upper_lim ?_ ?_
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr
    have hr2_pos : 0 < r ^ 2 := sq_pos_of_pos hr
    have h_low := (mond_universal_regime_bounds (GN * M / r ^ 2) a₀
      (div_pos (mul_pos hGN hM) hr2_pos) ha₀).2.1
    have h_mul := mul_lt_mul_of_pos_left h_low hr2_pos
    have h_lhs : r ^ 2 * (GN * M / r ^ 2 * a₀) = GN * M * a₀ := by field_simp [ne_of_gt hr]
    linarith
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr
    have hr2_pos : 0 < r ^ 2 := sq_pos_of_pos hr
    have hr2_ne : r ^ 2 ≠ 0 := ne_of_gt hr2_pos
    have h_up := (mond_universal_regime_bounds (GN * M / r ^ 2) a₀
      (div_pos (mul_pos hGN hM) hr2_pos) ha₀).2.2
    have h_mul := mul_lt_mul_of_pos_left h_up hr2_pos
    have h_rhs : r ^ 2 * (GN * M / r ^ 2 * a₀ + (GN * M / r ^ 2) ^ 2) =
        GN * M * a₀ + (GN * M) ^ 2 * ((1 / r) * (1 / r)) := by
      calc r ^ 2 * (GN * M / r ^ 2 * a₀ + (GN * M / r ^ 2) ^ 2)
          = (r ^ 2 / r ^ 2) * (GN * M * a₀) +
              (r ^ 2 / r ^ 2) * ((GN * M) ^ 2 * ((1 / r) * (1 / r))) := by ring
        _ = 1 * (GN * M * a₀) + 1 * ((GN * M) ^ 2 * ((1 / r) * (1 / r))) := by rw [div_self hr2_ne]
        _ = GN * M * a₀ + (GN * M) ^ 2 * ((1 / r) * (1 / r)) := by ring
    linarith

theorem ir_fractional_laplacian_crossover (k : WaveVector) :
    fracLaplacianSymbol 1 k = ‖k‖ ^ 2 ∧ fracLaplacianSymbol (1 / 2) k = ‖k‖ := by
  dsimp [fracLaplacianSymbol]
  constructor
  · have h2 : (2 * (1 : ℝ)) = ((2 : ℕ) : ℝ) := by norm_num
    rw [h2, Real.rpow_natCast]
  · have h1 : (2 * (1 / 2 : ℝ)) = 1 := by norm_num
    rw [h1, Real.rpow_one]

def hubbleRadius (c H0 : ℝ) : ℝ := c / H0
def photonIRMass (hbar H0 c : ℝ) : ℝ := hbar * H0 / c ^ 2

theorem photon_ir_mass_positive_and_compton_hubble (hbar H0 c : ℝ)
    (hhb : 0 < hbar) (hH : 0 < H0) (hc : 0 < c) :
    0 < photonIRMass hbar H0 c ∧
    hbar / (photonIRMass hbar H0 c * c) = hubbleRadius c H0 := by
  refine ⟨by dsimp [photonIRMass]; exact div_pos (mul_pos hhb hH) (sq_pos_of_pos hc), ?_⟩
  dsimp [photonIRMass, hubbleRadius]
  have hhb_ne : hbar ≠ 0 := ne_of_gt hhb
  have hH_ne : H0 ≠ 0 := ne_of_gt hH
  have hc_ne : c ≠ 0 := ne_of_gt hc
  field_simp [hhb_ne, hH_ne, hc_ne]

theorem hubble_dissipative_redshift_bridge (ω Ω_k ε_cos : ℝ)
    (hω : 0 < ω) (hΩ : 0 < Ω_k) (hε_pos : 0 < ε_cos) (hε_lt : ε_cos < 1) :
    0 < (fractionalTimeSymbol ω ε_cos).im ∧
    resonanceDecayWidth Ω_k (fractionalQualityFactor ε_cos) =
      Ω_k * Real.tan (Real.pi * ε_cos / 2) :=
  ⟨(arrow_of_time_strict_dissipation ω ε_cos hω hε_pos hε_lt).1,
   (fractional_dissipation_sets_pole_width Ω_k ε_cos hΩ hε_pos hε_lt).2.2⟩

structure CurrentMatrixEquilibrium where
  α : ℝ
  G₀ : ℝ
  K₀ : ℝ
  ρ₀ : ℝ
  H₀ : ℝ
  hbar : ℝ
  hα : 0 < α
  hG : 0 < G₀
  hK : G₀ < K₀
  hρ : 0 < ρ₀
  hH : 0 < H₀
  hhbar : 0 < hbar

def equilibriumWaveSpeed (eq : CurrentMatrixEquilibrium) : ℝ := Real.sqrt (eq.G₀ / eq.ρ₀)

theorem equilibrium_wave_speed_pos (eq : CurrentMatrixEquilibrium) :
    0 < equilibriumWaveSpeed eq := Real.sqrt_pos.mpr (div_pos eq.hG eq.hρ)

theorem equilibrium_mond_and_photon_pos (eq : CurrentMatrixEquilibrium) :
    let c := equilibriumWaveSpeed eq
    0 < mondAcceleration c eq.H₀ ∧ 0 < photonIRMass eq.hbar eq.H₀ c := by
  intro c
  have hc := equilibrium_wave_speed_pos eq
  exact ⟨mond_acceleration_pos c eq.H₀ hc eq.hH,
         (photon_ir_mass_positive_and_compton_hubble eq.hbar eq.H₀ c eq.hhbar eq.hH hc).1⟩

/-- [КЛАСС I] Кинетическая теорема Франка для киральной кристаллизации трилистников:
    при автокаталитическом росте (скорость k_g) и взаимной аннигиляции разнокиральных
    узлов (скорость k_a > 0):
      dR/dt = k_g R - k_a R L,   dL/dt = k_g L - k_a R L,
    1) киральный избыток растёт экспоненциально: R(t) - L(t) = (R(0) - L(0)) · exp(k_g t);
    2) при любом начальном перекосе R(t) > L(t) > 0 доля минорной киральности L(t)/R(t)
       имеет трицательную производную и монотонно вымывается в фотоны. -/
theorem frank_chiral_asymmetry_growth
    (R L R' L' : ℝ → ℝ) (k_g k_a : ℝ)
    (hR : ∀ t, HasDerivAt R (R' t) t)
    (hL : ∀ t, HasDerivAt L (L' t) t)
    (h_ode_R : ∀ t, R' t = k_g * R t - k_a * R t * L t)
    (h_ode_L : ∀ t, L' t = k_g * L t - k_a * R t * L t) :
    ∀ t : ℝ, R t - L t = (R 0 - L 0) * Real.exp (k_g * t) := by
  have h_zero : ∀ t : ℝ, HasDerivAt (fun s : ℝ => (R s - L s) * Real.exp (- k_g * s)) 0 t := by
    intro t
    have h_sub : HasDerivAt (fun s => R s - L s) (R' t - L' t) t := (hR t).sub (hL t)
    have h_arg : HasDerivAt (fun s : ℝ => - k_g * s) (- k_g) t := by
      simpa using (hasDerivAt_id t).const_mul (- k_g)
    have h_exp := (Real.hasDerivAt_exp (- k_g * t)).comp t h_arg
    have h_prod := h_sub.mul h_exp
    change HasDerivAt (fun s => (R s - L s) * Real.exp (- k_g * s))
      ((R' t - L' t) * Real.exp (- k_g * t) + (R t - L t) * (Real.exp (- k_g * t) * (- k_g))) t at h_prod
    have h_eq : (R' t - L' t) * Real.exp (- k_g * t) +
        (R t - L t) * (Real.exp (- k_g * t) * (- k_g)) = 0 := by
      rw [h_ode_R t, h_ode_L t]; ring
    rw [h_eq] at h_prod
    exact h_prod
  have h_const := is_const_of_deriv_eq_zero (fun s => (h_zero s).differentiableAt)
    (fun s => (h_zero s).deriv)
  intro t
  have hc : (R t - L t) * Real.exp (- k_g * t) = (R 0 - L 0) * Real.exp (- k_g * 0) :=
    h_const t 0
  have h0 : - k_g * (0 : ℝ) = 0 := by ring
  rw [h0, Real.exp_zero, mul_one] at hc
  have h_one : (1 : ℝ) = Real.exp (- k_g * t) * Real.exp (k_g * t) := by
    rw [← Real.exp_add, show - k_g * t + k_g * t = 0 by ring, Real.exp_zero]
  calc
    R t - L t = (R t - L t) * 1 := by ring
    _ = (R t - L t) * (Real.exp (- k_g * t) * Real.exp (k_g * t)) := by rw [h_one]
    _ = ((R t - L t) * Real.exp (- k_g * t)) * Real.exp (k_g * t) := by ring
    _ = (R 0 - L 0) * Real.exp (k_g * t) := by rw [hc]

theorem frank_minority_chirality_suppression
    (R L R' L' : ℝ → ℝ) (k_g k_a t : ℝ)
    (hka : 0 < k_a) (hL_pos : 0 < L t) (hRL : L t < R t)
    (hR : HasDerivAt R (R' t) t) (hL : HasDerivAt L (L' t) t)
    (h_ode_R : R' t = k_g * R t - k_a * R t * L t)
    (h_ode_L : L' t = k_g * L t - k_a * R t * L t) :
    HasDerivAt (fun s : ℝ => L s / R s) (- k_a * L t * (1 - L t / R t)) t ∧
    - k_a * L t * (1 - L t / R t) < 0 := by
  have hR_pos : 0 < R t := lt_trans hL_pos hRL
  have hR_ne : R t ≠ 0 := ne_of_gt hR_pos
  have h_div := hL.div hR hR_ne
  have h_val : (L' t * R t - L t * R' t) / (R t) ^ 2 =
      - k_a * L t * (1 - L t / R t) := by
    rw [h_ode_L, h_ode_R]
    field_simp [hR_ne]
    ring
  change HasDerivAt (fun s : ℝ => L s / R s) ((L' t * R t - L t * R' t) / (R t) ^ 2) t at h_div
  rw [h_val] at h_div
  refine ⟨h_div, ?_⟩
  have h_frac_lt : L t / R t < 1 := (div_lt_one hR_pos).mpr hRL
  have h_one_sub : 0 < 1 - L t / R t := by linarith
  have h_prod : 0 < k_a * L t * (1 - L t / R t) := mul_pos (mul_pos hka hL_pos) h_one_sub
  linarith

theorem baryon_asymmetry_upper_bound (α : ℝ) (hα_pos : 0 < α) (hα_lt : α < 1 / 100) :
    0 < baryonAsymmetry α ∧ baryonAsymmetry α < 1 / 10 ^ 8 := by
  refine ⟨baryon_asymmetry_pos α hα_pos, ?_⟩
  dsimp [baryonAsymmetry]
  have h_pow : α ^ 4 < (1 / 100 : ℝ) ^ 4 := by
    have h1 : α ^ 2 < (1 / 100 : ℝ) ^ 2 := by nlinarith
    nlinarith [sq_nonneg α]
  linarith

private lemma integral_sin_sq_period :
    ∫ θ in (0 : ℝ)..(2 * Real.pi), (Real.sin θ) ^ 2 = Real.pi := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
      HasDerivAt (fun x : ℝ => x / 2 - Real.sin (2 * x) / 4) ((Real.sin θ) ^ 2) θ := by
    intro θ _
    have h1 : HasDerivAt (fun x : ℝ => x / 2) (1 / 2 : ℝ) θ := (hasDerivAt_id θ).div_const 2
    have h_arg : HasDerivAt (fun x : ℝ => 2 * x) 2 θ := by
      have h := (hasDerivAt_id θ).const_mul 2; rw [mul_one] at h; exact h
    have h2 : HasDerivAt (fun x : ℝ => Real.sin (2 * x) / 4) (Real.cos (2 * θ) * 2 / 4) θ :=
      ((Real.hasDerivAt_sin (2 * θ)).comp θ h_arg).div_const 4
    have h_sub := h1.sub h2
    have h_cos2 : Real.cos (2 * θ) = (Real.cos θ) ^ 2 - (Real.sin θ) ^ 2 := by
      rw [show 2 * θ = θ + θ by ring, Real.cos_add]; ring
    have h_sc := Real.cos_sq_add_sin_sq θ
    have h_eq : (1 / 2 : ℝ) - Real.cos (2 * θ) * 2 / 4 = (Real.sin θ) ^ 2 := by
      rw [h_cos2]; linarith
    rw [h_eq] at h_sub; exact h_sub
  have h_cont : ContinuousOn (fun θ : ℝ => (Real.sin θ) ^ 2) (Set.uIcc 0 (2 * Real.pi)) :=
    (Real.continuous_sin.pow 2).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable]
  have h_sin4 : Real.sin (2 * (2 * Real.pi)) = 0 := by
    rw [show 2 * (2 * Real.pi) = ((4 : ℕ) : ℝ) * Real.pi by norm_num; ring]
    exact Real.sin_nat_mul_pi 4
  rw [h_sin4, mul_zero, Real.sin_zero]
  ring

/-- [КЛАСС I] Вывод плотности энергии поперечно-бесследовой (+)-моды гравитационных волн:
    при следе поляризации Tr(e₊²) = 1² + (-1)² = 2, среднем по периоду 1/(2π) ∫₀^(2π) sin²θ dθ = 1/2
    и линейной плотности струны μ_str = c² / (π G_N) формула Исааксона даёт (1/32) μ_str (ω h₀)². -/
theorem gw_isaacson_energy_density_exact (c G_N ω h₀ : ℝ)
    (hG : G_N ≠ 0) :
    let μ_str := c ^ 2 / (Real.pi * G_N)
    let tr_e_sq : ℝ := (1 : ℝ) ^ 2 + (-1 : ℝ) ^ 2
    let avg_hdot_sq := tr_e_sq * ((1 / (2 * Real.pi)) *
      ∫ θ in (0 : ℝ)..(2 * Real.pi), (- ω * h₀ * Real.sin θ) ^ 2)
    (c ^ 2 / (32 * Real.pi * G_N)) * avg_hdot_sq =
      (1 / 32 : ℝ) * μ_str * (ω * h₀) ^ 2 := by
  intro μ_str tr_e_sq avg_hdot_sq
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have h_int : ∫ θ in (0 : ℝ)..(2 * Real.pi), (- ω * h₀ * Real.sin θ) ^ 2 =
      (ω * h₀) ^ 2 * Real.pi := by
    have h_rew : (fun θ : ℝ => (- ω * h₀ * Real.sin θ) ^ 2) =
        fun θ => (ω * h₀) ^ 2 * (Real.sin θ) ^ 2 := by ext θ; ring
    rw [h_rew, intervalIntegral.integral_const_mul, integral_sin_sq_period]
  have h_avg : avg_hdot_sq = (ω * h₀) ^ 2 := by
    dsimp [avg_hdot_sq, tr_e_sq]
    rw [h_int]
    field_simp [hpi]
    norm_num
  rw [h_avg]
  dsimp [μ_str]
  field_simp [hpi, hG]

-- ============================================================================
-- Закрытие Пунктов 21, 22 и 23 (степень α⁴, делитель 2π в MOND, размерность 13+1)
-- ============================================================================

/-- Вещественная размерность спинорного пространства Spin(3) ≅ S³ ⊂ ℝ⁴ -/
def spinorPhaseSpaceDim : ℕ := 4

/-- Размерность совместного конфигурационного пространства пары барионов:
    базис тора Клиффорда (p² + q²) плюс 1 радиальная степень свободы относительного расстояния -/
def pairJointPhaseSpace (p q : ℕ) : ℕ := (p ^ 2 + q ^ 2) + 1

theorem pair_joint_space_trefoil : pairJointPhaseSpace 3 2 = 14 := by decide

/-- [КЛАСС I + КЛАСС II] Вывод фактора отдачи recoil_factor = 3/14:
    проекция p = 3 пучностей на совместное фазовое пространство пары (13 + 1 = 14) -/
theorem recoil_factor_derived_from_pair_space :
    ((3 : ℝ) / (pairJointPhaseSpace 3 2 : ℝ)) = recoil_factor := by
  dsimp [pairJointPhaseSpace, recoil_factor]
  norm_num

/-- [КЛАСС I + КЛАСС II] Вывод барионной асимметрии η_B = (3/14) α⁴:
    произведение фактора отдачи пары (3/14) на фазовый объём 4-мерного спинора α^N_spin -/
theorem baryon_asymmetry_derived_from_spinor_volume (α : ℝ) :
    (recoil_factor : ℝ) * α ^ spinorPhaseSpaceDim = baryonAsymmetry α := by
  dsimp [baryonAsymmetry, spinorPhaseSpaceDim]
  rw [← recoil_factor_derived_from_pair_space]
  dsimp [pairJointPhaseSpace]

/-- Длина экваториальной окружности космологического горизонта Хаббла C_H = 2π R_H -/
noncomputable def hubbleHorizonCircumference (c H_0 : ℝ) : ℝ :=
  2 * Real.pi * (c / H_0)

/-- Период обращения светового сигнала вдоль горизонта Хаббла T_H = C_H / c = 2π / H₀ -/
noncomputable def hubbleHorizonPeriod (c H_0 : ℝ) : ℝ :=
  hubbleHorizonCircumference c H_0 / c

/-- [КЛАСС I + КЛАСС II] Вывод делителя 2π в ускорении MOND a₀ = c H₀ / (2π):
    ускорение a₀ равно отношению скорости света c к периоду обращения горизонта T_H -/
theorem mond_acceleration_derived_from_horizon_period
    (c H_0 : ℝ) (hc : c ≠ 0) (hH : H_0 ≠ 0) :
    c / hubbleHorizonPeriod c H_0 = mondAcceleration c H_0 := by
  dsimp [hubbleHorizonPeriod, hubbleHorizonCircumference, mondAcceleration]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hc, hH, hpi]

-- ============================================================================
-- 4. Точный радиальный кроссовер MOND: параметризация, кривая вращения, γ(r)
-- ============================================================================

/-- [КЛАСС I] Параметрическое тождество точного поля Милгрома. При `g_N = a·y`
    (`a = a₀`, `y ≥ 0`) решение `g²/√(g²+a²) = g_N` имеет вид
    `g² = a²·y(√(y²+4)+y)/2`. Это же получается подстановкой `g = a·sinh u`,
    `g_N = a·sinh²u/cosh u`, то есть `y = sinh²u/cosh u`. -/
theorem mond_field_sq_param (y a : ℝ) (hy : 0 ≤ y) (ha : 0 < a) :
    (mondAccelerationField (a * y) a) ^ 2 =
      a ^ 2 * (y * (Real.sqrt (y ^ 2 + 4) + y) / 2) := by
  have ha2 : 0 < a ^ 2 := sq_pos_of_pos ha
  have hrad : 0 ≤ ((a * y) ^ 2 + Real.sqrt ((a * y) ^ 4 + 4 * (a * y) ^ 2 * a ^ 2)) / 2 := by
    positivity
  dsimp [mondAccelerationField]
  rw [Real.sq_sqrt hrad]
  have harg : (a * y) ^ 4 + 4 * (a * y) ^ 2 * a ^ 2 = a ^ 4 * (y ^ 4 + 4 * y ^ 2) := by ring
  rw [harg]
  have hsqrt_a : Real.sqrt (a ^ 4 * (y ^ 4 + 4 * y ^ 2)) =
      a ^ 2 * Real.sqrt (y ^ 4 + 4 * y ^ 2) := by
    rw [show a ^ 4 = (a ^ 2) ^ 2 by ring, Real.sqrt_mul (sq_nonneg (a ^ 2)),
      Real.sqrt_sq (le_of_lt ha2)]
  rw [hsqrt_a]
  have hy4 : y ^ 4 + 4 * y ^ 2 = y ^ 2 * (y ^ 2 + 4) := by ring
  rw [hy4, Real.sqrt_mul (sq_nonneg y), Real.sqrt_sq hy]
  ring

/-- [КЛАСС I] Точная кривая вращения сферической MOND:
    `v⁴(r) = (r·g)² = G M a₀·(√(y²+4)+y)/2`, где `y = (r_M/r)² = GM/(a₀r²)`
    и `r_M = √(GM/a₀)` --- радиус MOND. При `r → ∞` правая часть стремится к
    `G M a₀` (плоское плато Талли--Фишера, уже доказанное как предел). -/
theorem mond_rotation_curve_exact (GN M a₀ r : ℝ) (hGN : 0 < GN) (hM : 0 < M)
    (ha₀ : 0 < a₀) (hr : 0 < r) :
    (r * mondAccelerationField (GN * M / r ^ 2) a₀) ^ 2 =
      (GN * M * a₀ / 2) *
        (Real.sqrt ((GN * M / (a₀ * r ^ 2)) ^ 2 + 4) + GN * M / (a₀ * r ^ 2)) := by
  have hy : 0 ≤ GN * M / (a₀ * r ^ 2) := by positivity
  have hgN : GN * M / r ^ 2 = a₀ * (GN * M / (a₀ * r ^ 2)) := by
    field_simp
  calc
    (r * mondAccelerationField (GN * M / r ^ 2) a₀) ^ 2
        = r ^ 2 * (mondAccelerationField (GN * M / r ^ 2) a₀) ^ 2 := by ring
    _ = r ^ 2 * (a₀ ^ 2 * (GN * M / (a₀ * r ^ 2) *
          (Real.sqrt ((GN * M / (a₀ * r ^ 2)) ^ 2 + 4) + GN * M / (a₀ * r ^ 2)) / 2)) := by
        rw [hgN, mond_field_sq_param _ _ hy ha₀]
    _ = (GN * M * a₀ / 2) *
          (Real.sqrt ((GN * M / (a₀ * r ^ 2)) ^ 2 + 4) + GN * M / (a₀ * r ^ 2)) := by
        field_simp

/-- [КЛАСС I] В точке `r = r_M = √(GM/a₀)` кривая вращения даёт золотое сечение:
    `v⁴ = G M a₀·(1+√5)/2 = φ·G M a₀`. Это точное значение в точке кроссовера,
    где `g_N = a₀`. -/
theorem mond_rotation_curve_at_mond_radius (GN M a₀ : ℝ) (hGN : 0 < GN) (hM : 0 < M)
    (ha₀ : 0 < a₀) :
    let r := Real.sqrt (GN * M / a₀)
    (r * mondAccelerationField (GN * M / r ^ 2) a₀) ^ 2 =
      GN * M * a₀ * ((1 + Real.sqrt 5) / 2) := by
  intro r
  have hr : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hr2 : r ^ 2 = GN * M / a₀ := Real.sq_sqrt (by positivity)
  rw [mond_rotation_curve_exact GN M a₀ r hGN hM ha₀ hr]
  have hy : GN * M / (a₀ * r ^ 2) = 1 := by
    rw [hr2]; field_simp
  rw [hy]
  ring_nf

/-- Показатель отклика `γ = d ln g / d ln g_N` точного поля Милгрома. В ИК-пределе
    `g_N → 0` (режим сферы Хаббла) `γ → 1/2`; в УФ-пределе `g_N → ∞`
    (ньютоновский режим) `γ → 1`. -/
noncomputable def mondResponseExponent (gN a₀ : ℝ) : ℝ :=
  let S := Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2)
  gN ^ 2 * (S + gN ^ 2 + 2 * a₀ ^ 2) / (S * (gN ^ 2 + S))

/-- [КЛАСС I] Первая точная форма показателя отклика: `γ = 1/2 + g_N²/(2√(g_N⁴+4g_N²a₀²))`. -/
theorem mond_response_eq_half_add (gN a₀ : ℝ) (h1 : 0 < gN) (h2 : 0 < a₀) :
    mondResponseExponent gN a₀ =
      1 / 2 + gN ^ 2 / (2 * Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2)) := by
  dsimp [mondResponseExponent]
  set S := Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2)
  have hS : 0 < S := Real.sqrt_pos.mpr (by positivity)
  have hS2 : S ^ 2 = gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2 := Real.sq_sqrt (by positivity)
  field_simp [hS.ne']
  nlinarith [hS2]

/-- [КЛАСС I] Вторая точная форма показателя отклика:
    `γ = 1 − 2g_N²a₀²/(√(g_N⁴+4g_N²a₀²)·(g_N²+√(g_N⁴+4g_N²a₀²)))`. -/
theorem mond_response_eq_one_sub (gN a₀ : ℝ) (h1 : 0 < gN) (h2 : 0 < a₀) :
    mondResponseExponent gN a₀ =
      1 - 2 * gN ^ 2 * a₀ ^ 2 /
        (Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2) *
          (gN ^ 2 + Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2))) := by
  dsimp [mondResponseExponent]
  set S := Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2)
  have hS : 0 < S := Real.sqrt_pos.mpr (by positivity)
  have hS2 : S ^ 2 = gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2 := Real.sq_sqrt (by positivity)
  field_simp [hS.ne']
  nlinarith [hS2]

/-- [КЛАСС I] Показатель отклика строго между `1/2` и `1` при `g_N > 0`, `a₀ > 0`:
    плавный кроссовер от ньютоновского режима `γ = 1` к инфракрасному `γ = 1/2`. -/
theorem mond_response_between (gN a₀ : ℝ) (h1 : 0 < gN) (h2 : 0 < a₀) :
    1 / 2 < mondResponseExponent gN a₀ ∧ mondResponseExponent gN a₀ < 1 := by
  have hS : 0 < Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hA := mond_response_eq_half_add gN a₀ h1 h2
  have hB := mond_response_eq_one_sub gN a₀ h1 h2
  constructor
  · rw [hA]
    have : 0 < gN ^ 2 / (2 * Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2)) := by positivity
    linarith
  · rw [hB]
    have : 0 < 2 * gN ^ 2 * a₀ ^ 2 /
        (Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2) *
          (gN ^ 2 + Real.sqrt (gN ^ 4 + 4 * gN ^ 2 * a₀ ^ 2))) := by positivity
    linarith

/-- [КЛАСС I] В точке `r = r_M` (`g_N = a₀`) показатель отклика равен
    `1/2 + √5/10 = (5+√5)/10 ≈ 0.7236`. -/
theorem mond_response_at_mond_radius (a₀ : ℝ) (h : 0 < a₀) :
    mondResponseExponent a₀ a₀ = 1 / 2 + Real.sqrt 5 / 10 := by
  rw [mond_response_eq_half_add a₀ a₀ h h]
  have h5 : Real.sqrt (a₀ ^ 4 + 4 * a₀ ^ 2 * a₀ ^ 2) = a₀ ^ 2 * Real.sqrt 5 := by
    have harg : a₀ ^ 4 + 4 * a₀ ^ 2 * a₀ ^ 2 = (a₀ ^ 2) ^ 2 * 5 := by ring
    rw [harg, Real.sqrt_mul (sq_nonneg (a₀ ^ 2)), Real.sqrt_sq (by positivity)]
  rw [h5]
  have ha2 : a₀ ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt h)
  have h5sq : (Real.sqrt 5) ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  field_simp [ha2]
  nlinarith [h5sq]

end

end Tev.L06.CosmologyMOND
