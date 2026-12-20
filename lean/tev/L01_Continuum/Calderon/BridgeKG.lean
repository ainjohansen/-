import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.Alessandrini
import tev.L01_Continuum.Calderon.DivergenceKorn

/-!
# Фаза C.1: мост `(K₀, G₀) ↔ (λ, μ)` и безусловная единственность однородного вакуума

1. `mainclaim_kg_iff_lame`: эквивалентность формулировок в `(K₀, G₀)` и `(λ, μ)`.
2. `homogeneous_vacuum_uniqueness`: БЕЗУСЛОВНОЕ (без гипотезы `MainClaim`)
   восстановление постоянных модулей вакуума `(k, g)` из оператора `DN`
   с помощью двух аффинных пробных полей (`U_shear` и `U_dil`).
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

def MainClaimKG : Prop :=
  ∀ (Ω : Set X), Domain Ω →
  ∀ (K₁ G₁ K₂ G₂ : X → ℝ),
    Admissible Ω K₁ G₁ → Admissible Ω K₂ G₂ →
    DN Ω K₁ G₁ = DN Ω K₂ G₂ →
    (∀ x ∈ Ω, K₁ x = K₂ x) ∧ (∀ x ∈ Ω, G₁ x = G₂ x)

theorem mainclaim_kg_iff_lame : MainClaimKG ↔ MainClaim := Iff.rfl

-- ============================================================================
-- O5: содержательная формулировка `MainClaim` в параметрах Ламэ
-- ============================================================================

/-- Объёмный модуль `K₀ = λ + 2μ/3`, восстановленный из параметров Ламэ. -/
def bulkOfLame (lam mu : X → ℝ) : X → ℝ := fun x => lam x + 2 * mu x / 3

/-- Параметр Ламэ `λ = K₀ - 2G₀/3` из объёмного и сдвигового модулей. -/
def lameOfBulk (K0 G0 : X → ℝ) : X → ℝ := lamFromBulk K0 G0

theorem lamFromBulk_bulkOfLame (lam mu : X → ℝ) :
    lamFromBulk (bulkOfLame lam mu) mu = lam := by
  funext x
  dsimp [lamFromBulk, bulkOfLame]
  ring

theorem bulkOfLame_lamFromBulk (K0 G0 : X → ℝ) :
    bulkOfLame (lamFromBulk K0 G0) G0 = K0 := by
  funext x
  have h := lame_to_bulk_identity x K0 G0
  dsimp [bulkOfLame, lamFromBulk]
  linarith

/-- Упругая энергия в форме Ламэ. -/
def energyLame (Ω : Set X) (lam mu : X → ℝ) (u v : H1 Ω) : ℝ :=
  ∫ x, (lam x * div Ω u x * div Ω v x +
    2 * mu x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j)
    ∂(volume.restrict Ω)

/-- `energy_eq_lame_form`: энергия в форме Ламэ равна энергии в форме `(K₀, G₀)`
при `K₀ = λ + 2μ/3`, `G₀ = μ`. -/
theorem energyLame_eq_energy (Ω : Set X) (lam mu : X → ℝ) (u v : H1 Ω) :
    energyLame Ω lam mu u v = energy Ω (bulkOfLame lam mu) mu u v := by
  have hl : ∀ x, lam x = bulkOfLame lam mu x - 2 * mu x / 3 := by
    intro x; dsimp [bulkOfLame]; ring
  exact (energy_eq_lame_form Ω (bulkOfLame lam mu) mu lam mu hl (fun _ => rfl) u v).symm

/-- Решение Дирихле в параметрах Ламэ (через эквивалентные `(K₀, G₀)`). -/
def dirichletSolutionLame (Ω : Set X) (lam mu : X → ℝ) (f : BoundaryData Ω) : H1 Ω :=
  dirichletSolution Ω (bulkOfLame lam mu) mu f

/-- DN-оператор в параметрах Ламэ, вычисленный через энергию в форме Ламэ. -/
def DNLame (Ω : Set X) (lam mu : X → ℝ) : BoundaryData Ω → BoundaryData Ω → ℝ :=
  fun f g => energyLame Ω lam mu (dirichletSolutionLame Ω lam mu f) g.out

theorem DNLame_eq_DN (Ω : Set X) (lam mu : X → ℝ) :
    DNLame Ω lam mu = DN Ω (bulkOfLame lam mu) mu := by
  funext f g
  dsimp [DNLame, DN, dirichletSolutionLame]
  rw [energyLame_eq_energy]

/-- Формулировка `MainClaim` в параметрах Ламэ `(λ, μ)`: восстановление
`(λ, μ)` по `DN`-оператору в форме энергии `energy_eq_lame_form`. -/
def MainClaimLame : Prop :=
  ∀ (Ω : Set X), Domain Ω →
  ∀ (lam₁ mu₁ lam₂ mu₂ : X → ℝ),
    AdmissibleLame Ω lam₁ mu₁ → AdmissibleLame Ω lam₂ mu₂ →
    DNLame Ω lam₁ mu₁ = DNLame Ω lam₂ mu₂ →
    (∀ x ∈ Ω, lam₁ x = lam₂ x) ∧ (∀ x ∈ Ω, mu₁ x = mu₂ x)

/-- Безусловная эквивалентность формулировок `MainClaim` в `(K₀, G₀)` и `(λ, μ)`
(без гипотез O1). -/
theorem mainclaim_kg_iff_lame_unconditional : MainClaim ↔ MainClaimLame := by
  constructor
  · intro hM Ω hΩ lam₁ mu₁ lam₂ mu₂ ha₁ ha₂ hDN
    have hK₁ : Admissible Ω (bulkOfLame lam₁ mu₁) mu₁ := by
      refine (admissible_iff_lame Ω (bulkOfLame lam₁ mu₁) mu₁ lam₁ mu₁ ?_ ?_).mpr ha₁
      · intro x; dsimp [bulkOfLame]; ring
      · intro x; rfl
    have hK₂ : Admissible Ω (bulkOfLame lam₂ mu₂) mu₂ := by
      refine (admissible_iff_lame Ω (bulkOfLame lam₂ mu₂) mu₂ lam₂ mu₂ ?_ ?_).mpr ha₂
      · intro x; dsimp [bulkOfLame]; ring
      · intro x; rfl
    have hDN' : DN Ω (bulkOfLame lam₁ mu₁) mu₁ = DN Ω (bulkOfLame lam₂ mu₂) mu₂ := by
      rw [← DNLame_eq_DN Ω lam₁ mu₁, ← DNLame_eq_DN Ω lam₂ mu₂]
      exact hDN
    obtain ⟨hK, hG⟩ := hM Ω hΩ _ _ _ _ hK₁ hK₂ hDN'
    refine ⟨?_, ?_⟩
    · intro x hx
      have hkx : bulkOfLame lam₁ mu₁ x = bulkOfLame lam₂ mu₂ x := hK x hx
      have hgx : mu₁ x = mu₂ x := hG x hx
      dsimp [bulkOfLame] at hkx
      linarith
    · intro x hx
      exact hG x hx
  · intro hL Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
    let lam₁ : X → ℝ := lamFromBulk K₁ G₁
    let mu₁ : X → ℝ := G₁
    let lam₂ : X → ℝ := lamFromBulk K₂ G₂
    let mu₂ : X → ℝ := G₂
    have hL₁ : AdmissibleLame Ω lam₁ mu₁ := by
      refine (admissible_iff_lame Ω K₁ G₁ lam₁ mu₁ ?_ ?_).mp ha₁
      · intro x; rfl
      · intro x; rfl
    have hL₂ : AdmissibleLame Ω lam₂ mu₂ := by
      refine (admissible_iff_lame Ω K₂ G₂ lam₂ mu₂ ?_ ?_).mp ha₂
      · intro x; rfl
      · intro x; rfl
    have hDNl : DNLame Ω lam₁ mu₁ = DNLame Ω lam₂ mu₂ := by
      dsimp only [lam₁, mu₁, lam₂, mu₂]
      rw [DNLame_eq_DN Ω (lamFromBulk K₁ G₁) G₁,
        DNLame_eq_DN Ω (lamFromBulk K₂ G₂) G₂,
        bulkOfLame_lamFromBulk K₁ G₁, bulkOfLame_lamFromBulk K₂ G₂]
      exact hDN
    obtain ⟨hlam, hmu⟩ := hL Ω hΩ lam₁ mu₁ lam₂ mu₂ hL₁ hL₂ hDNl
    constructor
    · intro x hx
      have hlx : lam₁ x = lam₂ x := hlam x hx
      have hgx : G₁ x = G₂ x := hmu x hx
      dsimp [lam₁, lam₂, lamFromBulk] at hlx
      linarith
    · intro x hx
      exact hmu x hx

theorem params_unique_of_energy_values {k₁ g₁ k₂ g₂ V : ℝ} (hV : V ≠ 0)
    (hG : g₁ * V = g₂ * V) (hK : 9 * k₁ * V = 9 * k₂ * V) :
    k₁ = k₂ ∧ g₁ = g₂ := by
  refine ⟨?_, mul_right_cancel₀ hV hG⟩
  have h : k₁ * V = k₂ * V := by linarith
  exact mul_right_cancel₀ hV h

-- ============================================================================
-- Алгебра H1 Ω, симметрия и линейность energy, зануление на TestJets
-- ============================================================================

private lemma coordVector_apply (i j : Fin 3) :
    coordVector i j = if j = i then 1 else 0 := by
  simp [coordVector, PiLp.single_apply]

private def h1OfZeroTrace {Ω : Set X} {z : Ambient Ω} (hz : z ∈ closure (TestJets Ω)) : H1 Ω :=
  ⟨z, closure_mono (testJets_subset_smoothJets Ω) hz⟩

private lemma energy_symm (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω) :
    energy Ω K0 G0 u v = energy Ω K0 G0 v u := by
  dsimp [energy]
  congr 1
  ext x
  have hsum : (∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j) =
      (∑ i, ∑ j, strain Ω v x i j * strain Ω u x i j) := by
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    ring
  rw [hsum]; ring

private lemma energy_sub_right (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (u a b : H1 Ω) (hz : a.val - b.val ∈ closure (TestJets Ω)) :
    energy Ω K0 G0 u (h1OfZeroTrace hz) = energy Ω K0 G0 u a - energy Ω K0 G0 u b := by
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω hKG
  have hIa := integrable_energyIntegrand Ω hΩ K0 G0 hKc hGc u a
  have hIb := integrable_energyIntegrand Ω hΩ K0 G0 hKc hGc u b
  rw [energy_eq_integral, energy_eq_integral, energy_eq_integral, ← integral_sub hIa hIb]
  apply integral_congr_ae
  have hae : ∀ i : Fin 3,
      (fun x => ((h1OfZeroTrace hz).val.2 i x)) =ᵐ[volume.restrict Ω]
      fun x => a.val.2 i x - b.val.2 i x := by
    intro i
    change (fun x => (a.val.2 i - b.val.2 i) x) =ᵐ[volume.restrict Ω] _
    exact Lp.coeFn_sub (a.val.2 i) (b.val.2 i)
  filter_upwards [ae_all_iff.mpr hae] with x hx
  have hdiv : div Ω (h1OfZeroTrace hz) x = div Ω a x - div Ω b x := by
    dsimp [div]
    rw [show (∑ i, ((h1OfZeroTrace hz).val.2 i x) i) = ∑ i, (a.val.2 i x - b.val.2 i x) i from
      Finset.sum_congr rfl fun i _ => congrArg (fun z : V => z i) (hx i)]
    simp [Finset.sum_sub_distrib]
  have hstr : ∀ i j, strain Ω (h1OfZeroTrace hz) x i j = strain Ω a x i j - strain Ω b x i j := by
    intro i j; dsimp [strain]
    rw [congrArg (fun z : V => z i) (hx j), congrArg (fun z : V => z j) (hx i)]
    simp; ring
  dsimp [energyIntegrand]
  rw [hdiv]
  have hsum : (∑ i, ∑ j, strain Ω u x i j * strain Ω (h1OfZeroTrace hz) x i j) =
      (∑ i, ∑ j, strain Ω u x i j * strain Ω a x i j) -
      (∑ i, ∑ j, strain Ω u x i j * strain Ω b x i j) := by
    simp_rw [hstr, mul_sub, Finset.sum_sub_distrib]
  rw [hsum]; ring

private lemma integral_coordDeriv_eq_zero (Ω : Set X) (_hΩ : Domain Ω)
    (φ : X → V) (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) (hcs : HasCompactSupport φ) (hts : tsupport φ ⊆ Ω)
    (a b : Fin 3) :
    ∫ x in Ω, coordDeriv φ a x b = 0 := by
  let w : X → X := fun y => (φ y b) • coordVector a
  have hφb : ContDiff ℝ (⊤ : ℕ∞) (fun y => φ y b) :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) b).contDiff.comp hφ
  have hw : ContDiff ℝ (⊤ : ℕ∞) w := hφb.smul contDiff_const
  have hcw : HasCompactSupport w := by
    refine hcs.mono ?_
    intro y hy
    simp only [Function.mem_support, w] at hy ⊢
    intro h0; apply hy; simp [h0]
  have h_eq : ∀ x : X,
      (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i)) = coordDeriv φ a x b := by
    intro x
    have h_fderiv : ∀ i : Fin 3,
        fderiv ℝ (fun y => w y i) x =
        (if i = a then fderiv ℝ (fun y => φ y b) x else 0) := by
      intro i
      have h_fn : (fun y => w y i) = (fun y => if i = a then φ y b else 0) := by
        ext y
        simp only [w, PiLp.smul_apply, smul_eq_mul]
        change φ y b * coordVector a i = if i = a then φ y b else 0
        rw [coordVector_apply]
        split_ifs <;> simp
      rw [h_fn]
      split_ifs with hia
      · rfl
      · simp
    have h_sum : (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i)) =
        fderiv ℝ (fun y => φ y b) x (coordVector a) := by
      simp_rw [h_fderiv]
      rw [Finset.sum_eq_single a]
      · simp
      · intro b _ hb; simp [hb]
      · intro ha; exact absurd (Finset.mem_univ a) ha
    rw [h_sum]
    dsimp [coordDeriv]
    have hproj := fderiv_coord φ (fun y => (hφ.differentiable (by simp)).differentiableAt) b x
    rw [hproj]
    rfl
  have h_zero_univ : ∫ x, coordDeriv φ a x b = 0 := by
    have h := integral_div_eq_zero w hw hcw
    simpa [h_eq] using h
  have h_outside : ∀ x ∉ Ω, coordDeriv φ a x b = 0 := by
    intro x hx
    have hx' : x ∉ tsupport φ := fun h => hx (hts h)
    rw [coordDeriv_eq_zero_of_not_mem_tsupport hx' a]
    simp
  rw [← setIntegral_eq_integral_of_forall_compl_eq_zero h_outside] at h_zero_univ
  exact h_zero_univ

-- ============================================================================
-- Постоянные аффинные поля и доказательство WeakSolution + DN = energy
-- ============================================================================

private lemma domain_finite_pos_volume {Ω : Set X} (hΩ : Domain Ω) :
    volume Ω < ⊤ ∧ 0 < (volume Ω).toReal := by
  have h_comp : IsCompact (closure Ω) :=
    hΩ.2.2.1.isCompact_closure
  have h_lt_top : volume Ω < ⊤ :=
    lt_of_le_of_lt (measure_mono subset_closure) h_comp.measure_lt_top
  have h_pos : 0 < volume Ω := hΩ.1.measure_pos volume hΩ.2.1.nonempty
  exact ⟨h_lt_top, ENNReal.toReal_pos (ne_of_gt h_pos) (ne_of_lt h_lt_top)⟩

private lemma smooth_memLp_on_bounded {Ω : Set X} (hΩ : Domain Ω)
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : X → E) (hf : ContDiff ℝ (⊤ : ℕ∞) f) : MemLp f 2 (volume.restrict Ω) := by
  have h_comp : IsCompact (closure Ω) :=
    hΩ.2.2.1.isCompact_closure
  have : IsFiniteMeasure (volume.restrict Ω) :=
    ⟨by rw [Measure.restrict_apply_univ]; exact (domain_finite_pos_volume hΩ).1⟩
  obtain ⟨C, hC⟩ := h_comp.exists_bound_of_continuousOn hf.continuous.continuousOn
  refine MemLp.of_bound hf.continuous.aestronglyMeasurable C ?_
  filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
  exact hC x (subset_closure hx)

private lemma integral_sum_mul (Ω : Set X) {ι κ : Type*} [Fintype ι] [Fintype κ]
    (s : ι → κ → ℝ) (g : ι → κ → X → ℝ)
    (hg : ∀ i j, Integrable (g i j) (volume.restrict Ω)) :
    ∫ x in Ω, ∑ i, ∑ j, s i j * g i j x
      = ∑ i, ∑ j, s i j * ∫ x in Ω, g i j x := by
  rw [show (fun x => ∑ i, ∑ j, s i j * g i j x)
      = (fun x => ∑ i, ∑ j, (fun y => s i j * g i j y) x) from rfl]
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => (hg i j).const_mul _))]
  congr 1
  funext i
  rw [integral_finsetSum _ (fun j _ => (hg i j).const_mul _)]
  apply Finset.sum_congr rfl; intro j _
  rw [integral_const_mul]

private lemma constant_strain_weakSolution (Ω : Set X) (hΩ : Domain Ω)
    (K0 G0 : X → ℝ) (k0 g0 : ℝ) (_hKG : Admissible Ω K0 G0)
    (hK : ∀ x ∈ Ω, K0 x = k0) (hG : ∀ x ∈ Ω, G0 x = g0)
    (U : H1 Ω) (d0 : ℝ) (s0 : Fin 3 → Fin 3 → ℝ)
    (hUd : ∀ᵐ x ∂(volume.restrict Ω), div Ω U x = d0)
    (hUs : ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω U x i j = s0 i j) :
    WeakSolution Ω K0 G0 U := by
  have h_fin : volume Ω < ⊤ := (domain_finite_pos_volume hΩ).1
  have : IsFiniteMeasure (volume.restrict Ω) :=
    ⟨by rw [Measure.restrict_apply_univ]; exact h_fin⟩
  have h_const_memLp : MemLp (fun _ : X => (1 : ℝ)) 2 (volume.restrict Ω) :=
    memLp_const (1 : ℝ)
  let oneLp : Lp ℝ 2 (volume.restrict Ω) := h_const_memLp.toLp (fun _ => (1 : ℝ))
  have h_one_ae : (oneLp : X → ℝ) =ᵐ[volume.restrict Ω] fun _ => 1 := h_const_memLp.coeFn_toLp
  have h_int_eq : ∀ (v : H1 Ω) (a b : Fin 3),
      ∫ x, (v.val.2 a x) b ∂(volume.restrict Ω) =
      inner ℝ oneLp (Psi Ω v.val a b) := by
    intro v a b
    rw [MeasureTheory.L2.inner_def]
    apply integral_congr_ae
    filter_upwards [Psi_coe Ω v.val a b, h_one_ae] with x hx1 hx2
    rw [hx1, hx2]
    simp
  let L : H1 Ω → ℝ := fun v =>
    (k0 - 2 * g0 / 3) * d0 * (∑ i, inner ℝ oneLp (Psi Ω v.val i i)) +
    2 * g0 * (∑ i, ∑ j, s0 i j *
      ((inner ℝ oneLp (Psi Ω v.val j i) +
        inner ℝ oneLp (Psi Ω v.val i j)) / 2))
  have h_energy_eq_L : ∀ v : H1 Ω, energy Ω K0 G0 U v = L v := by
    intro v
    have hm1 : ∀ i j, Integrable (fun x => (v.val.2 i x) j) (volume.restrict Ω) := fun i j =>
      ((memLp_component Ω v i j).integrable one_le_two)
    dsimp [energy, L]
    have h_ae :
        (fun x => (K0 x - 2 * G0 x / 3) * div Ω U x * div Ω v x +
          2 * G0 x * ∑ i, ∑ j, strain Ω U x i j * strain Ω v x i j) =ᵐ[volume.restrict Ω]
        fun x =>
          (k0 - 2 * g0 / 3) * d0 * (∑ i, (v.val.2 i x) i) +
          2 * g0 * (∑ i, ∑ j, s0 i j * (((v.val.2 j x) i + (v.val.2 i x) j) / 2)) := by
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet, hUd,
        ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => hUs i j] with x hxΩ hd hs
      rw [hK x hxΩ, hG x hxΩ, hd]
      simp_rw [hs]
      rfl
    rw [integral_congr_ae h_ae]
    have hI_div : Integrable (fun x => (k0 - 2 * g0 / 3) * d0 * ∑ i, (v.val.2 i x) i)
        (volume.restrict Ω) :=
      (integrable_finsetSum _ fun i _ => hm1 i i).const_mul _
    have hI_str : Integrable
        (fun x => 2 * g0 * ∑ i, ∑ j, s0 i j * (((v.val.2 j x) i + (v.val.2 i x) j) / 2))
        (volume.restrict Ω) := by
      refine (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => ?_).const_mul _
      exact (((hm1 j i).add (hm1 i j)).div_const 2).const_mul _
    rw [integral_add hI_div hI_str, integral_const_mul, integral_const_mul]
    have e1 : (∫ x in Ω, ∑ i, (v.val.2 i x) i) =
        ∑ i, inner ℝ oneLp (Psi Ω v.val i i) := by
      rw [integral_finsetSum _ fun i _ => hm1 i i]
      apply Finset.sum_congr rfl; intro i _
      exact h_int_eq v i i
    have e2 : (∫ x in Ω, ∑ i, ∑ j, s0 i j * (((v.val.2 j x) i + (v.val.2 i x) j) / 2)) =
        ∑ i, ∑ j, s0 i j *
          ((inner ℝ oneLp (Psi Ω v.val j i) + inner ℝ oneLp (Psi Ω v.val i j)) / 2) := by
      have h2 : ∀ i j, (∫ x in Ω, (((v.val.2 j x) i + (v.val.2 i x) j) / 2))
          = (inner ℝ oneLp (Psi Ω v.val j i) + inner ℝ oneLp (Psi Ω v.val i j)) / 2 := by
        intro i j
        have hdiv : (fun x => (((v.val.2 j x) i + (v.val.2 i x) j) / 2))
            = fun x => ((v.val.2 j x) i + (v.val.2 i x) j) * (1 / 2 : ℝ) := by
          funext x; ring
        rw [hdiv, integral_mul_const, integral_add (hm1 j i) (hm1 i j),
          h_int_eq v j i, h_int_eq v i j]
        ring
      rw [integral_sum_mul Ω (fun i j => s0 i j)
        (fun i j x => (((v.val.2 j x) i + (v.val.2 i x) j) / 2))
        (fun i j => ((hm1 j i).add (hm1 i j)).div_const 2)]
      apply Finset.sum_congr rfl; intro i _
      apply Finset.sum_congr rfl; intro j _
      rw [h2 i j]
    rw [e1, e2]
  have hL_cont : Continuous L := by
    have h_psi : ∀ a b : Fin 3, Continuous fun v : H1 Ω =>
        inner ℝ oneLp (Psi Ω v.val a b) := by
      intro a b
      have hc1 : Continuous fun v : H1 Ω => Psi Ω v.val a b :=
        ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) b).compLpL 2
          (volume.restrict Ω)).continuous.comp
          ((continuous_apply a).comp (continuous_snd.comp continuous_subtype_val))
      exact continuous_const.inner hc1
    refine (continuous_const.mul (continuous_finsetSum Finset.univ fun i _ => h_psi i i)).add
      (continuous_const.mul (continuous_finsetSum Finset.univ fun i _ =>
        continuous_finsetSum Finset.univ fun j _ =>
          continuous_const.mul (((h_psi j i).add (h_psi i j)).div_const 2)))
  have hL_test : ∀ w : H1 Ω, w.val ∈ TestJets Ω → L w = 0 := by
    intro w hw
    simp only [TestJets, Set.mem_ofPred_eq] at hw
    obtain ⟨φ, hfφ, hdφ, hrest⟩ := hw
    obtain ⟨hfc, hcs, hts, _, hw2⟩ := hrest
    have h_zero : ∀ a b : Fin 3,
        inner ℝ oneLp (Psi Ω w.val a b) = 0 := by
      intro a b
      rw [← h_int_eq w a b]
      have hae := ae_coord_toLp (Ω := Ω) (hdφ a) b
      rw [hw2]
      rw [integral_congr_ae (by filter_upwards [hae] with x hx; exact hx)]
      exact integral_coordDeriv_eq_zero Ω hΩ φ hfc hcs hts a b
    dsimp [L]; simp_rw [h_zero]; simp
  intro v hv
  rw [h_energy_eq_L]
  have h_mem := closure_testJets_subtype Ω hv
  have h_closed : IsClosed {w : H1 Ω | L w = 0} := isClosed_eq hL_cont continuous_const
  have hsub : {w : H1 Ω | w.val ∈ TestJets Ω} ⊆ {w : H1 Ω | L w = 0} :=
    fun w hw => hL_test w hw
  exact h_closed.closure_subset (closure_mono hsub h_mem)

private lemma toLp_congr (Ω : Set X) {f g : X → V}
    (hf : MemLp f 2 (volume.restrict Ω)) (hg : MemLp g 2 (volume.restrict Ω))
    (h : f = g) : hf.toLp f = hg.toLp g := by
  subst h
  rfl

private def TestJetsAddSubgroup (Ω : Set X) : AddSubgroup (Ambient Ω) where
  carrier := TestJets Ω
  zero_mem' := testJets_zero_mem Ω
  add_mem' := by
    rintro j₁ j₂ hj₁ hj₂
    obtain ⟨f₁, hf₁, hd₁, hrest₁⟩ := hj₁
    obtain ⟨hc₁, hcs₁, hts₁, hj11, hj12⟩ := hrest₁
    obtain ⟨f₂, hf₂, hd₂, hrest₂⟩ := hj₂
    obtain ⟨hc₂, hcs₂, hts₂, hj21, hj22⟩ := hrest₂
    have hcd : ∀ i, coordDeriv (f₁ + f₂) i = coordDeriv f₁ i + coordDeriv f₂ i := by
      intro i; ext x; dsimp [coordDeriv]
      rw [fderiv_add (hc₁.differentiable (by simp)).differentiableAt
        (hc₂.differentiable (by simp)).differentiableAt]
      simp
    refine ⟨f₁ + f₂, hf₁.add hf₂, fun i => ?_, hc₁.add hc₂, hcs₁.add hcs₂, ?_, ?_, ?_⟩
    · rw [hcd i]; exact (hd₁ i).add (hd₂ i)
    · exact (tsupport_add f₁ f₂).trans (Set.union_subset hts₁ hts₂)
    · change j₁.1 + j₂.1 = (hf₁.add hf₂).toLp (f₁ + f₂)
      rw [hj11, hj21]
      exact (MemLp.toLp_add hf₁ hf₂).symm
    · funext i
      change j₁.2 i + j₂.2 i = _
      rw [hj12, hj22]
      have h : ((hd₁ i).add (hd₂ i)).toLp (coordDeriv f₁ i + coordDeriv f₂ i) =
          (hd₁ i).toLp (coordDeriv f₁ i) + (hd₂ i).toLp (coordDeriv f₂ i) :=
        MemLp.toLp_add (hd₁ i) (hd₂ i)
      rw [← h]
      congr 1
      exact (hcd i).symm
  neg_mem' := by
    rintro j hj
    change j ∈ TestJets Ω at hj
    obtain ⟨f, hf, hd, hrest⟩ := hj
    obtain ⟨hc, hcs, hts, hj1, hj2⟩ := hrest
    have hcdn_point : ∀ i x, coordDeriv (-f) i x = -coordDeriv f i x := by
      intro i x
      simp only [coordDeriv]
      rw [fderiv_neg]
      rfl
    have hcdn : ∀ i, coordDeriv (-f) i = -coordDeriv f i :=
      fun i => funext (fun x => hcdn_point i x)
    let hd' : ∀ i, MemLp (coordDeriv (-f) i) 2 (volume.restrict Ω) := fun i => by
      rw [hcdn i]; exact (hd i).neg
    refine ⟨-f, hf.neg, hd', hc.neg, hcs.neg, ?_, ?_, ?_⟩
    · rwa [tsupport_neg]
    · change -j.1 = (hf.neg).toLp (-f)
      rw [hj1]
      exact (MemLp.toLp_neg hf).symm
    · funext i
      have hL : (-j).2 i = -(hd i).toLp (coordDeriv f i) := by
        rw [show (-j).2 i = -(j.2 i) from rfl, hj2]
      rw [hL]
      apply Lp.ext
      filter_upwards [Lp.coeFn_neg ((hd i).toLp (coordDeriv f i)),
        MemLp.coeFn_toLp (hd i), MemLp.coeFn_toLp (hd' i)] with x hneg hx1 hx2
      rw [hneg, Pi.neg_apply, hx1, hx2, hcdn_point i x]

private lemma sameTrace_iff_mem_top (Ω : Set X) (u v : H1 Ω) :
    SameTrace Ω u v ↔ u.val - v.val ∈ (TestJetsAddSubgroup Ω).topologicalClosure :=
  Iff.rfl

private lemma sameTrace_equivalence (Ω : Set X) : Equivalence (SameTrace Ω) where
  refl := sameTrace_refl Ω
  symm := by
    intro u v h
    rw [sameTrace_iff_mem_top] at h ⊢
    have hneg : v.val - u.val = -(u.val - v.val) := by abel
    rw [hneg]
    exact neg_mem h
  trans := by
    intro u v w h1 h2
    rw [sameTrace_iff_mem_top] at h1 h2 ⊢
    have hadd : u.val - w.val = (u.val - v.val) + (v.val - w.val) := by abel
    rw [hadd]
    exact add_mem h1 h2

-- ============================================================================
-- Публичные аффинные пробные поля (чистый сдвиг и растяжение)
-- ============================================================================

/-- Пробное поле чистого сдвига `u(x) = x₁ • e₀`. -/
def shearProbeH1 (Ω : Set X) (hΩ : Domain Ω) : H1 Ω :=
  let f_sh : X → V := fun x => (x 1) • coordVector 0
  have hc_sh : ContDiff ℝ (⊤ : ℕ∞) f_sh :=
    ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).contDiff).smul contDiff_const
  have hf_sh : MemLp f_sh 2 (volume.restrict Ω) := smooth_memLp_on_bounded hΩ f_sh hc_sh
  have hd_sh : ∀ i, MemLp (coordDeriv f_sh i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      exact ContDiff.clm_apply (hc_sh.fderiv_right (m := (⊤ : ℕ∞)) le_rfl) contDiff_const)
  ⟨(hf_sh.toLp f_sh, fun i => (hd_sh i).toLp (coordDeriv f_sh i)),
    subset_closure ⟨f_sh, hf_sh, hd_sh, hc_sh, rfl, rfl⟩⟩

/-- Пробное поле равномерного растяжения `u(x) = x`. -/
def dilProbeH1 (Ω : Set X) (hΩ : Domain Ω) : H1 Ω :=
  let f_dl : X → V := fun x => x
  have hc_dl : ContDiff ℝ (⊤ : ℕ∞) f_dl := contDiff_id
  have hf_dl : MemLp f_dl 2 (volume.restrict Ω) := smooth_memLp_on_bounded hΩ f_dl hc_dl
  have hd_dl : ∀ i, MemLp (coordDeriv f_dl i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      have h : coordDeriv f_dl i = fun _ => coordVector i := by
        funext x; simp [coordDeriv, f_dl]
      rw [h]; exact contDiff_const)
  ⟨(hf_dl.toLp f_dl, fun i => (hd_dl i).toLp (coordDeriv f_dl i)),
    subset_closure ⟨f_dl, hf_dl, hd_dl, hc_dl, rfl, rfl⟩⟩

lemma shearProbe_div (Ω : Set X) (hΩ : Domain Ω) :
    ∀ᵐ x ∂(volume.restrict Ω), div Ω (shearProbeH1 Ω hΩ) x = 0 := by
  let f_sh : X → V := fun x => (x 1) • coordVector 0
  have hc_sh : ContDiff ℝ (⊤ : ℕ∞) f_sh :=
    ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).contDiff).smul contDiff_const
  have hd_sh : ∀ i, MemLp (coordDeriv f_sh i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      exact ContDiff.clm_apply (hc_sh.fderiv_right (m := (⊤ : ℕ∞)) le_rfl) contDiff_const)
  have hcd_sh : ∀ i x, coordDeriv f_sh i x = if i = 1 then coordVector 0 else 0 := by
    intro i x
    dsimp [coordDeriv, f_sh]
    have h_diff : HasFDerivAt (fun y : X => (y 1) • coordVector 0)
        ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).smulRight (coordVector 0)) x :=
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).hasFDerivAt.smul_const (coordVector 0)
    rw [h_diff.fderiv]
    simp only [ContinuousLinearMap.smulRight_apply]
    fin_cases i <;> simp [coordVector_apply]
  have h_ae_sh : ∀ i, (fun x => (shearProbeH1 Ω hΩ).val.2 i x) =ᵐ[volume.restrict Ω]
      fun _ => if i = 1 then coordVector 0 else 0 := by
    intro i
    filter_upwards [MemLp.coeFn_toLp (hd_sh i)] with x hx
    change ((hd_sh i).toLp (coordDeriv f_sh i)) x = _
    rw [hx, hcd_sh i x]
  filter_upwards [ae_all_iff.mpr h_ae_sh] with x hx
  dsimp [div]
  simp_rw [hx]
  simp [coordVector_apply, Fin.sum_univ_three]

lemma shearProbe_strain (Ω : Set X) (hΩ : Domain Ω) :
    ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω (shearProbeH1 Ω hΩ) x i j =
      if (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) then 1 / 2 else 0 := by
  let f_sh : X → V := fun x => (x 1) • coordVector 0
  have hc_sh : ContDiff ℝ (⊤ : ℕ∞) f_sh :=
    ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).contDiff).smul contDiff_const
  have hd_sh : ∀ i, MemLp (coordDeriv f_sh i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      exact ContDiff.clm_apply (hc_sh.fderiv_right (m := (⊤ : ℕ∞)) le_rfl) contDiff_const)
  have hcd_sh : ∀ i x, coordDeriv f_sh i x = if i = 1 then coordVector 0 else 0 := by
    intro i x
    dsimp [coordDeriv, f_sh]
    have h_diff : HasFDerivAt (fun y : X => (y 1) • coordVector 0)
        ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).smulRight (coordVector 0)) x :=
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).hasFDerivAt.smul_const (coordVector 0)
    rw [h_diff.fderiv]
    simp only [ContinuousLinearMap.smulRight_apply]
    fin_cases i <;> simp [coordVector_apply]
  have h_ae_sh : ∀ i, (fun x => (shearProbeH1 Ω hΩ).val.2 i x) =ᵐ[volume.restrict Ω]
      fun _ => if i = 1 then coordVector 0 else 0 := by
    intro i
    filter_upwards [MemLp.coeFn_toLp (hd_sh i)] with x hx
    change ((hd_sh i).toLp (coordDeriv f_sh i)) x = _
    rw [hx, hcd_sh i x]
  intro i j
  filter_upwards [ae_all_iff.mpr h_ae_sh] with x hx
  dsimp [strain]
  rw [hx j, hx i]
  fin_cases i <;> fin_cases j <;> simp [coordVector_apply]

lemma dilProbe_div (Ω : Set X) (hΩ : Domain Ω) :
    ∀ᵐ x ∂(volume.restrict Ω), div Ω (dilProbeH1 Ω hΩ) x = 3 := by
  let f_dl : X → V := fun x => x
  have hc_dl : ContDiff ℝ (⊤ : ℕ∞) f_dl := contDiff_id
  have hd_dl : ∀ i, MemLp (coordDeriv f_dl i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      have h : coordDeriv f_dl i = fun _ => coordVector i := by
        funext x; simp [coordDeriv, f_dl]
      rw [h]; exact contDiff_const)
  have h_ae_dl : ∀ i, (fun x => (dilProbeH1 Ω hΩ).val.2 i x) =ᵐ[volume.restrict Ω]
      fun _ => coordVector i := by
    intro i
    filter_upwards [MemLp.coeFn_toLp (hd_dl i)] with x hx
    change ((hd_dl i).toLp (coordDeriv f_dl i)) x = _
    rw [hx]
    simp [coordDeriv, f_dl]
  filter_upwards [ae_all_iff.mpr h_ae_dl] with x hx
  dsimp [div]; simp_rw [hx]
  simp [coordVector_apply]

lemma dilProbe_strain (Ω : Set X) (hΩ : Domain Ω) :
    ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω (dilProbeH1 Ω hΩ) x i j =
      if i = j then 1 else 0 := by
  let f_dl : X → V := fun x => x
  have hc_dl : ContDiff ℝ (⊤ : ℕ∞) f_dl := contDiff_id
  have hd_dl : ∀ i, MemLp (coordDeriv f_dl i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      have h : coordDeriv f_dl i = fun _ => coordVector i := by
        funext x; simp [coordDeriv, f_dl]
      rw [h]; exact contDiff_const)
  have h_ae_dl : ∀ i, (fun x => (dilProbeH1 Ω hΩ).val.2 i x) =ᵐ[volume.restrict Ω]
      fun _ => coordVector i := by
    intro i
    filter_upwards [MemLp.coeFn_toLp (hd_dl i)] with x hx
    change ((hd_dl i).toLp (coordDeriv f_dl i)) x = _
    rw [hx]
    simp [coordDeriv, f_dl]
  intro i j
  filter_upwards [ae_all_iff.mpr h_ae_dl] with x hx
  dsimp [strain]
  rw [hx j, hx i]
  fin_cases i <;> fin_cases j <;> simp [coordVector_apply]

lemma shearProbe_weakSolution (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (k g : ℝ) (hKG : Admissible Ω K G)
    (hK : ∀ x ∈ Ω, K x = k) (hG : ∀ x ∈ Ω, G x = g) :
    WeakSolution Ω K G (shearProbeH1 Ω hΩ) :=
  constant_strain_weakSolution Ω hΩ K G k g hKG hK hG _ 0 _
    (shearProbe_div Ω hΩ) (shearProbe_strain Ω hΩ)

lemma dilProbe_weakSolution (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (k g : ℝ) (hKG : Admissible Ω K G)
    (hK : ∀ x ∈ Ω, K x = k) (hG : ∀ x ∈ Ω, G x = g) :
    WeakSolution Ω K G (dilProbeH1 Ω hΩ) :=
  constant_strain_weakSolution Ω hΩ K G k g hKG hK hG _ 3 _
    (dilProbe_div Ω hΩ) (dilProbe_strain Ω hΩ)

private lemma dn_eq_energy_of_weakSolution (Ω : Set X) (hΩ : Domain Ω)
    (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0) (U : H1 Ω)
    (hW : WeakSolution Ω K0 G0 U) :
    DN Ω K0 G0 (trace Ω U) (trace Ω U) = energy Ω K0 G0 U U := by
  dsimp [DN]
  set f := trace Ω U
  have hex : ∃ u : H1 Ω, trace Ω u = f ∧ WeakSolution Ω K0 G0 u := ⟨U, rfl, hW⟩
  have h_sol_def : dirichletSolution Ω K0 G0 f = Classical.choose hex := by
    dsimp [dirichletSolution]; exact dite_eq_left hex
  set u_sol := dirichletSolution Ω K0 G0 f
  have h_tr_sol : trace Ω u_sol = f := by rw [h_sol_def]; exact (Classical.choose_spec hex).1
  have h_W_sol : WeakSolution Ω K0 G0 u_sol := by rw [h_sol_def]; exact (Classical.choose_spec hex).2
  have h_tr_out : trace Ω f.out = f := Quot.out_eq f
  have hz1 : f.out.val - U.val ∈ closure (TestJets Ω) := by
    have hq : Quot.mk (SameTrace Ω) f.out = Quot.mk (SameTrace Ω) U := h_tr_out.trans rfl
    exact (sameTrace_equivalence Ω).eqvGen_iff.mp (Quot.eqvGen_exact hq)
  have hz2 : u_sol.val - U.val ∈ closure (TestJets Ω) := by
    have hq : Quot.mk (SameTrace Ω) u_sol = Quot.mk (SameTrace Ω) U := h_tr_sol.trans rfl
    exact (sameTrace_equivalence Ω).eqvGen_iff.mp (Quot.eqvGen_exact hq)
  have h1 : energy Ω K0 G0 u_sol f.out = energy Ω K0 G0 u_sol U := by
    have h0 := h_W_sol (h1OfZeroTrace hz1) hz1
    rw [energy_sub_right Ω hΩ K0 G0 hKG u_sol f.out U hz1] at h0
    linarith
  have h2 : energy Ω K0 G0 U u_sol = energy Ω K0 G0 U U := by
    have h0 := hW (h1OfZeroTrace hz2) hz2
    rw [energy_sub_right Ω hΩ K0 G0 hKG] at h0
    linarith
  rw [h1, energy_symm, h2]

-- ============================================================================
-- Главная теорема Фазы C.1: БЕЗУСЛОВНАЯ единственность однородного вакуума
-- ============================================================================

/-- [КЛАСС I] Безусловная единственность однородного вакуума (без гипотезы `MainClaim`):
    если постоянные на `Ω` модули `(k₁, g₁)` и `(k₂, g₂)` дают одинаковый оператор `DN`,
    то `k₁ = k₂` и `g₁ = g₂`. -/
theorem homogeneous_vacuum_uniqueness (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (k₁ g₁ k₂ g₂ : ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hK₁ : ∀ x ∈ Ω, K₁ x = k₁) (hG₁ : ∀ x ∈ Ω, G₁ x = g₁)
    (hK₂ : ∀ x ∈ Ω, K₂ x = k₂) (hG₂ : ∀ x ∈ Ω, G₂ x = g₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) :
    k₁ = k₂ ∧ g₁ = g₂ := by
  have hV_pos : 0 < (volume Ω).toReal := (domain_finite_pos_volume hΩ).2
  have hV_ne : (volume Ω).toReal ≠ 0 := ne_of_gt hV_pos
  -- 1. Пробное поле чистого сдвига: u_shear(x) = (x₁, 0, 0)
  let f_sh : X → V := fun x => (x 1) • coordVector 0
  have hc_sh : ContDiff ℝ (⊤ : ℕ∞) f_sh :=
    ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).contDiff).smul contDiff_const
  have hf_sh : MemLp f_sh 2 (volume.restrict Ω) := smooth_memLp_on_bounded hΩ f_sh hc_sh
  have hd_sh : ∀ i, MemLp (coordDeriv f_sh i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      exact ContDiff.clm_apply (hc_sh.fderiv_right (m := (⊤ : ℕ∞)) le_rfl) contDiff_const)
  let U_sh : H1 Ω := ⟨(hf_sh.toLp f_sh, fun i => (hd_sh i).toLp (coordDeriv f_sh i)),
    subset_closure ⟨f_sh, hf_sh, hd_sh, hc_sh, rfl, rfl⟩⟩
  have hcd_sh : ∀ i x, coordDeriv f_sh i x = if i = 1 then coordVector 0 else 0 := by
    intro i x
    dsimp [coordDeriv, f_sh]
    have h_diff : HasFDerivAt (fun y : X => (y 1) • coordVector 0)
        ((PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).smulRight (coordVector 0)) x :=
      (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).hasFDerivAt.smul_const (coordVector 0)
    rw [h_diff.fderiv]
    simp only [ContinuousLinearMap.smulRight_apply]
    fin_cases i <;> simp [coordVector_apply]
  have h_ae_sh : ∀ i, (fun x => U_sh.val.2 i x) =ᵐ[volume.restrict Ω]
      fun _ => if i = 1 then coordVector 0 else 0 := by
    intro i
    filter_upwards [MemLp.coeFn_toLp (hd_sh i)] with x hx
    change ((hd_sh i).toLp (coordDeriv f_sh i)) x = _
    rw [hx, hcd_sh i x]
  have h_div_sh : ∀ᵐ x ∂(volume.restrict Ω), div Ω U_sh x = 0 := by
    filter_upwards [ae_all_iff.mpr h_ae_sh] with x hx
    dsimp [div]
    simp_rw [hx]
    simp [coordVector_apply, Fin.sum_univ_three]
  let s_sh : Fin 3 → Fin 3 → ℝ := fun i j =>
    if (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) then 1 / 2 else 0
  have h_str_sh : ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω U_sh x i j = s_sh i j := by
    intro i j
    filter_upwards [ae_all_iff.mpr h_ae_sh] with x hx
    dsimp [strain, s_sh]
    rw [hx j, hx i]
    fin_cases i <;> fin_cases j <;> simp [coordVector_apply]
  -- 2. Пробное поле равномерного растяжения: u_dil(x) = x
  let f_dl : X → V := fun x => x
  have hc_dl : ContDiff ℝ (⊤ : ℕ∞) f_dl := contDiff_id
  have hf_dl : MemLp f_dl 2 (volume.restrict Ω) := smooth_memLp_on_bounded hΩ f_dl hc_dl
  have hd_dl : ∀ i, MemLp (coordDeriv f_dl i) 2 (volume.restrict Ω) := fun i =>
    smooth_memLp_on_bounded hΩ _ (by
      have h : coordDeriv f_dl i = fun _ => coordVector i := by
        funext x; simp [coordDeriv, f_dl]
      rw [h]; exact contDiff_const)
  let U_dl : H1 Ω := ⟨(hf_dl.toLp f_dl, fun i => (hd_dl i).toLp (coordDeriv f_dl i)),
    subset_closure ⟨f_dl, hf_dl, hd_dl, hc_dl, rfl, rfl⟩⟩
  have h_ae_dl : ∀ i, (fun x => U_dl.val.2 i x) =ᵐ[volume.restrict Ω] fun _ => coordVector i := by
    intro i
    filter_upwards [MemLp.coeFn_toLp (hd_dl i)] with x hx
    change ((hd_dl i).toLp (coordDeriv f_dl i)) x = _
    rw [hx]
    simp [coordDeriv, f_dl]
  have h_div_dl : ∀ᵐ x ∂(volume.restrict Ω), div Ω U_dl x = 3 := by
    filter_upwards [ae_all_iff.mpr h_ae_dl] with x hx
    dsimp [div]; simp_rw [hx]
    simp [coordVector_apply]
  let s_dl : Fin 3 → Fin 3 → ℝ := fun i j => if i = j then 1 else 0
  have h_str_dl : ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω U_dl x i j = s_dl i j := by
    intro i j
    filter_upwards [ae_all_iff.mpr h_ae_dl] with x hx
    dsimp [strain, s_dl]
    rw [hx j, hx i]
    fin_cases i <;> fin_cases j <;> simp [coordVector_apply]
  -- 3. Вычисление DN для (K₁, G₁) и (K₂, G₂) на обоих полях
  have h_energy_sh : ∀ (K G : X → ℝ) (k g : ℝ),
      (∀ x ∈ Ω, K x = k) → (∀ x ∈ Ω, G x = g) →
      energy Ω K G U_sh U_sh = g * (volume Ω).toReal := by
    intro K G k g hK hG
    dsimp [energy]
    have h_ae : (fun x => (K x - 2 * G x / 3) * div Ω U_sh x * div Ω U_sh x +
        2 * G x * ∑ i, ∑ j, strain Ω U_sh x i j * strain Ω U_sh x i j) =ᵐ[volume.restrict Ω]
        fun _ => g := by
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet, h_div_sh,
        ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => h_str_sh i j] with x hxΩ hd hs
      rw [hK x hxΩ, hG x hxΩ, hd]
      simp_rw [hs]
      dsimp [s_sh]
      simp [Fin.sum_univ_three]
      ring
    rw [integral_congr_ae h_ae, setIntegral_const, smul_eq_mul, mul_comm, measureReal_def]
  have h_energy_dl : ∀ (K G : X → ℝ) (k g : ℝ),
      (∀ x ∈ Ω, K x = k) → (∀ x ∈ Ω, G x = g) →
      energy Ω K G U_dl U_dl = 9 * k * (volume Ω).toReal := by
    intro K G k g hK hG
    dsimp [energy]
    have h_ae : (fun x => (K x - 2 * G x / 3) * div Ω U_dl x * div Ω U_dl x +
        2 * G x * ∑ i, ∑ j, strain Ω U_dl x i j * strain Ω U_dl x i j) =ᵐ[volume.restrict Ω]
        fun _ => 9 * k := by
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet, h_div_dl,
        ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => h_str_dl i j] with x hxΩ hd hs
      rw [hK x hxΩ, hG x hxΩ, hd]
      simp_rw [hs]
      dsimp [s_dl]
      simp
      ring
    rw [integral_congr_ae h_ae, setIntegral_const, smul_eq_mul, mul_comm, measureReal_def]
  have hW_sh1 := constant_strain_weakSolution Ω hΩ K₁ G₁ k₁ g₁ ha₁ hK₁ hG₁ U_sh 0 s_sh h_div_sh h_str_sh
  have hW_sh2 := constant_strain_weakSolution Ω hΩ K₂ G₂ k₂ g₂ ha₂ hK₂ hG₂ U_sh 0 s_sh h_div_sh h_str_sh
  have hW_dl1 := constant_strain_weakSolution Ω hΩ K₁ G₁ k₁ g₁ ha₁ hK₁ hG₁ U_dl 3 s_dl h_div_dl h_str_dl
  have hW_dl2 := constant_strain_weakSolution Ω hΩ K₂ G₂ k₂ g₂ ha₂ hK₂ hG₂ U_dl 3 s_dl h_div_dl h_str_dl
  have h_eq_sh : g₁ * (volume Ω).toReal = g₂ * (volume Ω).toReal := by
    rw [← h_energy_sh K₁ G₁ k₁ g₁ hK₁ hG₁, ← h_energy_sh K₂ G₂ k₂ g₂ hK₂ hG₂,
        ← dn_eq_energy_of_weakSolution Ω hΩ K₁ G₁ ha₁ U_sh hW_sh1,
        ← dn_eq_energy_of_weakSolution Ω hΩ K₂ G₂ ha₂ U_sh hW_sh2, hDN]
  have h_eq_dl : 9 * k₁ * (volume Ω).toReal = 9 * k₂ * (volume Ω).toReal := by
    rw [← h_energy_dl K₁ G₁ k₁ g₁ hK₁ hG₁, ← h_energy_dl K₂ G₂ k₂ g₂ hK₂ hG₂,
        ← dn_eq_energy_of_weakSolution Ω hΩ K₁ G₁ ha₁ U_dl hW_dl1,
        ← dn_eq_energy_of_weakSolution Ω hΩ K₂ G₂ ha₂ U_dl hW_dl2, hDN]
  exact params_unique_of_energy_values hV_ne h_eq_sh h_eq_dl

end

end Tev.L01.Continuum.Calderon
