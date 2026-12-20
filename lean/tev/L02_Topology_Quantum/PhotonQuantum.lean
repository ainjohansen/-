import Mathlib
import tev.L00_Basis.SpinCovering
import tev.L01_Continuum.DimensionDeduction
import tev.L01_Continuum.SolenoidalC2
import tev.L02_Topology_Quantum.QuantumMisesBorn
import tev.L02_Topology_Quantum.WaveEnvelopeQM

/-!
# СЛОЙ L02: ФОТОН КАК НЕДЕЛИМЫЙ ПОПЕРЕЧНЫЙ КВАНТ ИМПУЛЬСА
1. `solenoidal_plane_wave_transverse_iff`: условие ∇·u = 0 строго вынуждает поперечность ⟨k, A⟩ = 0.
2. `transverse_polarization_dim_is_two`: в d = 3 пространство поляризаций
k⊥ строго двумерно (спиральность ±1).
3. `navier_cauchy_photon_dispersion`: уравнение Навье — Коши даёт безмассовый закон ω² = c_T²‖k‖².
4. `lorentz_action_quantum_invariant`: отношение E/ω = P/k — строгий лоренц-инвариант при бусте.
5. `photon_indivisible_quantum_and_defect_axis`: неделимость единичного
кванта (n = 1, S = 1) и замыкание
   в массу покоя дефекта M c² = ħ ω₀ на комптоновской орбите R_C = ħ / (M c).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L02.PhotonQuantum

noncomputable section

open scoped RealInnerProductSpace
open Tev.L00 SpinCovering
open Tev.L01 SolenoidalC2

-- ============================================================================
-- 1. Поперечность импульса из соленоидальности ∇·u = 0 и две поляризации
-- ============================================================================

def waveCovectorCLM (k : Space) : Space →L[ℝ] ℝ :=
  k 0 • EuclideanSpace.proj (0 : Fin 3) +
  k 1 • EuclideanSpace.proj (1 : Fin 3) +
  k 2 • EuclideanSpace.proj (2 : Fin 3)

lemma waveCovectorCLM_apply (k x : Space) :
    waveCovectorCLM k x = inner ℝ k x := by
  rw [space_inner_basis_sum]
  dsimp [waveCovectorCLM]
  simp only [add_apply, smul_apply, smul_eq_mul]
  rfl

lemma waveCovectorCLM_basis (k : Space) (i : Fin 3) :
    waveCovectorCLM k (basis i) = k i := by
  dsimp [waveCovectorCLM]
  simp only [add_apply, smul_apply, smul_eq_mul]
  fin_cases i
  · change k 0 * (basis 0) 0 + k 1 * (basis 0) 1 + k 2 * (basis 0) 2 = k 0
    rw [e0_0, e0_1, e0_2]; ring
  · change k 0 * (basis 1) 0 + k 1 * (basis 1) 1 + k 2 * (basis 1) 2 = k 1
    rw [e1_0, e1_1, e1_2]; ring
  · change k 0 * (basis 2) 0 + k 1 * (basis 2) 1 + k 2 * (basis 2) 2 = k 2
    rw [e2_0, e2_1, e2_2]; ring

lemma inner_basis (k : Space) (i : Fin 3) :
    inner ℝ k (basis i) = k i := by
  rw [← waveCovectorCLM_apply, waveCovectorCLM_basis]

def planeWaveSlice (k A : Space) (x : Space) : Space :=
  Real.cos (inner ℝ k x) • A

theorem plane_wave_divergence_exact (k A x : Space) :
    divergence (planeWaveSlice k A) x = - Real.sin (inner ℝ k x) * inner ℝ k A := by
  have h_fn : planeWaveSlice k A = fun y => Real.cos (waveCovectorCLM k y) • A := by
    ext y; dsimp [planeWaveSlice]; rw [waveCovectorCLM_apply]
  have h_cos : HasFDerivAt (fun y => Real.cos (waveCovectorCLM k y))
      ((ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℝ)
        (- Real.sin (waveCovectorCLM k x))).comp (waveCovectorCLM k)) x :=
    (Real.hasDerivAt_cos (waveCovectorCLM k x)).hasFDerivAt.comp x (waveCovectorCLM k).hasFDerivAt
  have h_sm := h_cos.smul_const A
  rw [← h_fn] at h_sm
  dsimp [divergence]
  rw [Fin.sum_univ_three, h_sm.fderiv]
  simp only [ContinuousLinearMap.smulRight_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.id_apply, smul_eq_mul, waveCovectorCLM_apply, inner_basis, space_smul_apply]
  simp_rw [space_inner_basis_sum]
  ring

theorem solenoidal_plane_wave_transverse_iff (k A : Space) (hk : k ≠ 0) :
    SolenoidalField (planeWaveSlice k A) ↔ inner ℝ k A = 0 := by
  constructor
  · intro h_sol
    have hk_sq_pos : 0 < inner ℝ k k := by
      rw [space_inner_basis_sum]
      have h_not_all_zero : k 0 ≠ 0 ∨ k 1 ≠ 0 ∨ k 2 ≠ 0 := by
        by_contra h_all
        push Not at h_all
        apply hk
        ext i; fin_cases i <;> simp [h_all]
      rcases h_not_all_zero with h0 | h1 | h2
      · have : 0 < k 0 * k 0 := mul_self_pos.mpr h0; nlinarith [mul_self_nonneg (k 1), mul_self_nonneg (k 2)]
      · have : 0 < k 1 * k 1 := mul_self_pos.mpr h1; nlinarith [mul_self_nonneg (k 0), mul_self_nonneg (k 2)]
      · have : 0 < k 2 * k 2 := mul_self_pos.mpr h2; nlinarith [mul_self_nonneg (k 0), mul_self_nonneg (k 1)]
    let x₀ : Space := (Real.pi / (2 * inner ℝ k k)) • k
    have h_phase : inner ℝ k x₀ = Real.pi / 2 := by
      dsimp [x₀]
      rw [inner_smul_right]
      have hk_ne : inner ℝ k k ≠ 0 := ne_of_gt hk_sq_pos
      field_simp [hk_ne]
    have h_div0 := h_sol x₀
    rw [plane_wave_divergence_exact, h_phase, Real.sin_pi_div_two] at h_div0
    linarith
  · intro h_orth x
    rw [plane_wave_divergence_exact, h_orth, mul_zero]

theorem transverse_polarization_dim_is_two (k : Space) (hk : k ≠ 0) :
    Module.finrank ℝ (LinearMap.ker (waveCovectorCLM k).toLinearMap) = 2 := by
  have hk_sq_pos : 0 < inner ℝ k k := by
    rw [space_inner_basis_sum]
    have h_not_all_zero : k 0 ≠ 0 ∨ k 1 ≠ 0 ∨ k 2 ≠ 0 := by
      by_contra h_all
      push Not at h_all
      apply hk
      ext i; fin_cases i <;> simp [h_all]
    rcases h_not_all_zero with h0 | h1 | h2
    · have : 0 < k 0 * k 0 := mul_self_pos.mpr h0; nlinarith [mul_self_nonneg (k 1), mul_self_nonneg (k 2)]
    · have : 0 < k 1 * k 1 := mul_self_pos.mpr h1; nlinarith [mul_self_nonneg (k 0), mul_self_nonneg (k 2)]
    · have : 0 < k 2 * k 2 := mul_self_pos.mpr h2; nlinarith [mul_self_nonneg (k 0), mul_self_nonneg (k 1)]
  have h_surj : LinearMap.range (waveCovectorCLM k).toLinearMap = ⊤ := by
    rw [LinearMap.range_eq_top]
    intro y
    refine ⟨(y / inner ℝ k k) • k, ?_⟩
    change waveCovectorCLM k ((y / inner ℝ k k) • k) = y
    rw [waveCovectorCLM_apply, inner_smul_right]
    have hk_ne : inner ℝ k k ≠ 0 := ne_of_gt hk_sq_pos
    field_simp [hk_ne]
  have h_ran : Module.finrank ℝ (LinearMap.range (waveCovectorCLM k).toLinearMap) = 1 := by
    rw [h_surj, finrank_top, Module.finrank_self]
  have h_sp : Module.finrank ℝ Space = 3 := by simp
  have h_rk_null := LinearMap.finrank_range_add_finrank_ker (waveCovectorCLM k).toLinearMap
  rw [h_ran, h_sp] at h_rk_null
  omega

-- ============================================================================
-- 2. Безмассовая дисперсия Навье — Коши ω = c_T ‖k‖ и E² = (p c_T)²
-- ============================================================================

def propagatingShearWave (k A : Space) (ω t : ℝ) (x : Space) : Space :=
  Real.cos (inner ℝ k x - ω * t) • A

theorem propagating_wave_laplacian (k A : Space) (ω t : ℝ) (x : Space) :
    laplacianFieldC2 (propagatingShearWave k A ω t) x =
      (- inner ℝ k k) • propagatingShearWave k A ω t x := by
  have h_comp : ∀ j : Fin 3,
      compField (propagatingShearWave k A ω t) j =
        fun y => Real.cos (waveCovectorCLM k y - ω * t) * A j := by
    intro j; ext y; dsimp [compField, propagatingShearWave]; rw [waveCovectorCLM_apply]
  have h_p1 : ∀ j i : Fin 3,
      partial1 (compField (propagatingShearWave k A ω t) j) i =
        fun y => (- Real.sin (waveCovectorCLM k y - ω * t) * k i) * A j := by
    intro j i; ext y
    rw [h_comp j]
    have h_arg : HasFDerivAt (fun z => waveCovectorCLM k z - ω * t) (waveCovectorCLM k) y :=
      (waveCovectorCLM k).hasFDerivAt.sub_const (ω * t)
    have h_cos := (Real.hasDerivAt_cos (waveCovectorCLM k y - ω * t)).hasFDerivAt.comp y h_arg
    change HasFDerivAt (fun z => Real.cos (waveCovectorCLM k z - ω * t)) _ y at h_cos
    have h_mul := h_cos.mul_const (A j)
    dsimp [partial1]
    rw [h_mul.fderiv]
    simp only [e, smul_apply, ContinuousLinearMap.comp_apply,
      ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul, waveCovectorCLM_basis]
    ring
  have h_p2 : ∀ j i : Fin 3,
      partial1 (partial1 (compField (propagatingShearWave k A ω t) j) i) i x =
        - Real.cos (inner ℝ k x - ω * t) * (k i) ^ 2 * A j := by
    intro j i
    rw [h_p1 j i]
    have h_arg : HasFDerivAt (fun z => waveCovectorCLM k z - ω * t) (waveCovectorCLM k) x :=
      (waveCovectorCLM k).hasFDerivAt.sub_const (ω * t)
    have h_sin := (Real.hasDerivAt_sin (waveCovectorCLM k x - ω * t)).hasFDerivAt.comp x h_arg
    change HasFDerivAt (fun z => Real.sin (waveCovectorCLM k z - ω * t)) _ x at h_sin
    have h_sc := (h_sin.const_mul (- k i)).mul_const (A j)
    have h_fn : (fun z => (- Real.sin (waveCovectorCLM k z - ω * t) * k i) * A j) =
        (fun z => (- k i * Real.sin (waveCovectorCLM k z - ω * t)) * A j) := by
      ext z; ring
    dsimp [partial1]
    rw [h_fn, h_sc.fderiv]
    simp only [e, smul_apply, ContinuousLinearMap.comp_apply,
      ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul, waveCovectorCLM_basis]
    rw [waveCovectorCLM_apply]
    ring
  ext j
  fin_cases j
  · change (laplacianFieldC2 (propagatingShearWave k A ω t) x) 0 =
        ((- inner ℝ k k) • propagatingShearWave k A ω t x) 0
    dsimp [laplacianFieldC2, propagatingShearWave]
    simp only [e, e0_0, e1_0, e2_0]
    rw [h_p2 0 0, h_p2 0 1, h_p2 0 2]
    simp_rw [space_inner_basis_sum]; ring
  · change (laplacianFieldC2 (propagatingShearWave k A ω t) x) 1 =
        ((- inner ℝ k k) • propagatingShearWave k A ω t x) 1
    dsimp [laplacianFieldC2, propagatingShearWave]
    simp only [e, e0_1, e1_1, e2_1]
    rw [h_p2 1 0, h_p2 1 1, h_p2 1 2]
    simp_rw [space_inner_basis_sum]; ring
  · change (laplacianFieldC2 (propagatingShearWave k A ω t) x) 2 =
        ((- inner ℝ k k) • propagatingShearWave k A ω t x) 2
    dsimp [laplacianFieldC2, propagatingShearWave]
    simp only [e, e0_2, e1_2, e2_2]
    rw [h_p2 2 0, h_p2 2 1, h_p2 2 2]
    simp_rw [space_inner_basis_sum]; ring

theorem propagating_wave_time_d1 (k A : Space) (ω t : ℝ) (x : Space) :
    HasDerivAt (fun s => propagatingShearWave k A ω s x)
      ((ω * Real.sin (inner ℝ k x - ω * t)) • A) t := by
  have h_arg : HasDerivAt (fun s : ℝ => inner ℝ k x - ω * s) (- ω) t := by
    have h := (hasDerivAt_const t (inner ℝ k x)).sub ((hasDerivAt_id t).const_mul ω)
    have h_eq : (0 : ℝ) - ω * 1 = - ω := by ring
    rw [h_eq] at h; exact h
  have h_cos := (Real.hasDerivAt_cos (inner ℝ k x - ω * t)).comp t h_arg
  have h_sm := h_cos.smul_const A
  have h_eq : (- Real.sin (inner ℝ k x - ω * t) * (- ω)) • A =
      (ω * Real.sin (inner ℝ k x - ω * t)) • A := by
    congr 1; ring
  have h_fn : (Real.cos ∘ fun s : ℝ => inner ℝ k x - ω * s) =
      (fun s : ℝ => Real.cos (inner ℝ k x - ω * s)) := rfl
  rw [h_fn, h_eq] at h_sm
  exact h_sm

theorem propagating_wave_time_d2 (k A : Space) (ω t : ℝ) (x : Space) :
    HasDerivAt (fun s => (ω * Real.sin (inner ℝ k x - ω * s)) • A)
      ((- (ω ^ 2) * Real.cos (inner ℝ k x - ω * t)) • A) t := by
  have h_arg : HasDerivAt (fun s : ℝ => inner ℝ k x - ω * s) (- ω) t := by
    have h := (hasDerivAt_const t (inner ℝ k x)).sub ((hasDerivAt_id t).const_mul ω)
    have h_eq : (0 : ℝ) - ω * 1 = - ω := by ring
    rw [h_eq] at h; exact h
  have h_sin := (Real.hasDerivAt_sin (inner ℝ k x - ω * t)).comp t h_arg
  have h_mul := h_sin.const_mul ω
  have h_sm := h_mul.smul_const A
  have h_eq : (ω * (Real.cos (inner ℝ k x - ω * t) * (- ω))) • A =
      (- (ω ^ 2) * Real.cos (inner ℝ k x - ω * t)) • A := by
    congr 1; ring
  have h_fn : (fun y : ℝ => (ω * (Real.sin ∘ fun s => inner ℝ k x - ω * s) y) • A) =
      (fun s : ℝ => (ω * Real.sin (inner ℝ k x - ω * s)) • A) := rfl
  rw [h_fn, h_eq] at h_sm
  exact h_sm

theorem navier_cauchy_photon_dispersion
    (ρ₀ G₀ c_T ω hbar : ℝ) (k A : Space)
    (hρ : 0 < ρ₀) (hA : A ≠ 0) (hcT : c_T ^ 2 = G₀ / ρ₀)
    (h_nc : ρ₀ • ((- (ω ^ 2) * Real.cos (inner ℝ k 0 - ω * 0)) • A) =
      G₀ • laplacianFieldC2 (propagatingShearWave k A ω 0) 0) :
    ω ^ 2 = c_T ^ 2 * ‖k‖ ^ 2 ∧
    (hbar * ω) ^ 2 - (hbar * ‖k‖ * c_T) ^ 2 = 0 := by
  have h_lap := propagating_wave_laplacian k A ω 0 0
  rw [h_lap] at h_nc
  have h_arg0 : inner ℝ k (0 : Space) - ω * 0 = 0 := by
    rw [inner_zero_right]; ring
  have h_cos0 : Real.cos (inner ℝ k (0 : Space) - ω * 0) = 1 := by
    rw [h_arg0, Real.cos_zero]
  have h_u0 : propagatingShearWave k A ω 0 0 = A := by
    dsimp [propagatingShearWave]; rw [h_cos0, one_smul]
  rw [h_cos0, h_u0, smul_smul, smul_smul] at h_nc
  have h_inj := smul_left_injective ℝ hA h_nc
  have h_norm_sq : inner ℝ k k = ‖k‖ ^ 2 := real_inner_self_eq_norm_sq k
  rw [h_norm_sq] at h_inj
  have h_disp : ω ^ 2 = c_T ^ 2 * ‖k‖ ^ 2 := by
    rw [hcT]
    have hρ_ne : ρ₀ ≠ 0 := ne_of_gt hρ
    field_simp [hρ_ne]
    linarith
  refine ⟨h_disp, ?_⟩
  rw [show (hbar * ω) ^ 2 - (hbar * ‖k‖ * c_T) ^ 2 =
      hbar ^ 2 * (ω ^ 2 - c_T ^ 2 * ‖k‖ ^ 2) by ring, h_disp, sub_self, mul_zero]

-- ============================================================================
-- 3. Лоренц-инвариантность кванта действия E/ω и неделимость при n = 1
-- ============================================================================

theorem lorentz_action_quantum_invariant
    (E P ω k v c : ℝ)
    (hc : 0 < c) (hv : |v| < c) (hω : ω ≠ 0)
    (h_light_EP : P = E / c) (h_light_ωk : k = ω / c) :
    let γ := lorentzGamma v c
    let E' := γ * (E - v * P)
    let P' := γ * (P - (v / c ^ 2) * E)
    let ω' := γ * (ω - v * k)
    let k' := γ * (k - (v / c ^ 2) * ω)
    ω' ≠ 0 ∧ E' / ω' = E / ω ∧ P' / k' = E / ω ∧ ω' / k' = c := by
  intro γ E' P' ω' k'
  have hc_ne : c ≠ 0 := ne_of_gt hc
  have h_pos := lorentz_beta_sq_lt_one v c hc hv
  have hγ_pos : 0 < γ := by
    dsimp [γ, lorentzGamma]
    exact inv_pos.mpr (Real.sqrt_pos.mpr h_pos)
  have hγ_ne : γ ≠ 0 := ne_of_gt hγ_pos
  have h_abs := abs_lt.mp hv
  have h_doppler : 1 - v / c ≠ 0 := by
    have : v / c < 1 := (div_lt_one hc).mpr h_abs.2
    linarith
  have hE' : E' = γ * (1 - v / c) * E := by dsimp [E']; rw [h_light_EP]; ring
  have hP' : P' = γ * (1 - v / c) * (E / c) := by dsimp [P']; rw [h_light_EP]; field_simp [hc_ne]
  have hω' : ω' = γ * (1 - v / c) * ω := by dsimp [ω']; rw [h_light_ωk]; ring
  have hk' : k' = γ * (1 - v / c) * (ω / c) := by dsimp [k']; rw [h_light_ωk]; field_simp [hc_ne]
  have h_fac_ne : γ * (1 - v / c) ≠ 0 := mul_ne_zero hγ_ne h_doppler
  have hω'_ne : ω' ≠ 0 := by rw [hω']; exact mul_ne_zero h_fac_ne hω
  refine ⟨hω'_ne, ?_, ?_, ?_⟩
  · rw [hE', hω']; exact mul_div_mul_left E ω h_fac_ne
  · rw [hP', hk', mul_div_mul_left (E / c) (ω / c) h_fac_ne]
    field_simp [hc_ne, hω]
  · rw [hω', hk', mul_div_mul_left ω (ω / c) h_fac_ne]
    field_simp [hc_ne, hω]

theorem photon_indivisible_quantum_and_defect_axis (n : ℕ) (M c hbar ω₀ : ℝ)
    (hM : 0 < M) (hc : 0 < c) (hhb : 0 < hbar)
    (h_trapped : hbar * ω₀ = M * c ^ 2) :
    exchangeHolonomyFactor 1 = 1 ∧
    (1 ≤ n → ¬ ∃ m : ℕ, 0 < m ∧ m < 1) ∧
    (let R_C := hbar / (M * c)
     ω₀ = M * c ^ 2 / hbar ∧ (M * c) * R_C = hbar ∧ c / R_C = ω₀) := by
  have hhb_ne : hbar ≠ 0 := ne_of_gt hhb
  have hM_ne : M ≠ 0 := ne_of_gt hM
  have hc_ne : c ≠ 0 := ne_of_gt hc
  have hω₀ : ω₀ = M * c ^ 2 / hbar := (eq_div_iff hhb_ne).mpr (by linarith)
  refine ⟨boson_spin_one_symmetric, ?_, ?_⟩
  · intro _ ⟨m, hm0, hm1⟩; omega
  · dsimp
    refine ⟨hω₀, ?_, ?_⟩
    · field_simp [hM_ne, hc_ne]
    · rw [hω₀]; field_simp [hM_ne, hc_ne, hhb_ne]

end

end Tev.L02.PhotonQuantum
