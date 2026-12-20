import Mathlib
import tev.L00_Basis.DeviatorAlgebra

/-!
# СЛОЙ L01: СОЛЕНОИДАЛЬНЫЙ C²-АНАЛИЗ, НАВЬЕ — КОШИ, МАКСВЕЛЛ И СТО
Объединяет `TevSolenoidalBulk`, `TevNambuSchwarzC2`, TASK-08 (`TevAnalyticalUpgradesA`)
и разделы 1–4 `TevManifestContinuum` без джет-структур.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedVariables false

namespace Tev.L01.SolenoidalC2

noncomputable section

open scoped BigOperators RealInnerProductSpace
open Tev.L00 DeviatorAlgebra

abbrev Space := EuclideanSpace ℝ (Fin 3)
abbrev Vector := Space

def basis (i : Fin 3) : Space := EuclideanSpace.single i 1
abbrev e (i : Fin 3) : Space := basis i

def divergence (u : Space → Space) (x : Space) : ℝ :=
  ∑ i, fderiv ℝ u x (basis i) i

def SolenoidalField (u : Space → Space) : Prop :=
  ∀ x, divergence u x = 0

abbrev Field := ℝ × Space → Space

def Solenoidal (u : Field) : Prop :=
  ∀ t x, divergence (fun y => u (t, y)) x = 0

def partial1 (f : Space → ℝ) (i : Fin 3) : Space → ℝ :=
  fun x => fderiv ℝ f x (e i)

lemma space_add_apply (u v : Space) (i : Fin 3) : (u + v) i = u i + v i := rfl
lemma space_smul_apply (c : ℝ) (u : Space) (i : Fin 3) : (c • u) i = c * u i := rfl

lemma space_sum3_apply (g : Fin 3 → Space) (j : Fin 3) :
    (∑ i : Fin 3, g i) j = g 0 j + g 1 j + g 2 j := by
  rw [Fin.sum_univ_three]
  rfl

lemma clm_add_apply (A B : Space →L[ℝ] Space) (v : Space) : (A + B) v = A v + B v := rfl
lemma clm_smulRight_apply (L : Space →L[ℝ] ℝ) (u v : Space) :
    (L.smulRight u) v = L v • u := rfl

lemma e0_0 : (basis 0) 0 = 1 := by simp [basis, EuclideanSpace.single]
lemma e0_1 : (basis 0) 1 = 0 := by simp [basis, EuclideanSpace.single]
lemma e0_2 : (basis 0) 2 = 0 := by simp [basis, EuclideanSpace.single]
lemma e1_0 : (basis 1) 0 = 0 := by simp [basis, EuclideanSpace.single]
lemma e1_1 : (basis 1) 1 = 1 := by simp [basis, EuclideanSpace.single]
lemma e1_2 : (basis 1) 2 = 0 := by simp [basis, EuclideanSpace.single]
lemma e2_0 : (basis 2) 0 = 0 := by simp [basis, EuclideanSpace.single]
lemma e2_1 : (basis 2) 1 = 0 := by simp [basis, EuclideanSpace.single]
lemma e2_2 : (basis 2) 2 = 1 := by simp [basis, EuclideanSpace.single]

theorem divergence_const_smul (u : Space → Space) (c : ℝ) (x : Space)
    (hu : DifferentiableAt ℝ u x) :
    divergence (fun y => c • u y) x = c * divergence u x := by
  change divergence (c • u) x = c * divergence u x
  dsimp [divergence]
  rw [fderiv_const_smul hu c]
  simp only [smul_apply]
  have h_comp : ∀ i : Fin 3, (c • fderiv ℝ u x (basis i)) i = c * (fderiv ℝ u x (basis i)) i := by
    intro i; rfl
  simp_rw [h_comp]
  rw [← Finset.mul_sum]

theorem solenoidal_smul (u : Field) (c : ℝ)
    (hdiff : ∀ t x, DifferentiableAt ℝ (fun y => u (t, y)) x)
    (hsol : Solenoidal u) :
    Solenoidal (fun (t, y) => c • u (t, y)) := by
  intro t x
  have h := divergence_const_smul (fun y => u (t, y)) c x (hdiff t x)
  dsimp
  rw [h, hsol t x]
  ring

def gradient (p : Space → ℝ) (x : Space) : Space :=
  ∑ i, (fderiv ℝ p x (basis i)) • basis i

theorem solenoidal_pressure_integral_kernel
    (u : Space → Space) (hsol : SolenoidalField u) :
    ∀ x, divergence u x = 0 := hsol

-- ============================================================================
-- 1. Теорема Шварца для C²-полей и соленоидальный поток Намбу
-- ============================================================================

lemma c2_fderiv_differentiable (f : Space → ℝ) (hf : ContDiff ℝ 2 f) :
    Differentiable ℝ (fderiv ℝ f) := by
  have h1 : ContDiff ℝ 1 (fderiv ℝ f) :=
    ((contDiff_succ_iff_fderiv (n := 1)).mp (by rw [one_add_one_eq_two]; exact hf)).2.2
  exact h1.differentiable one_ne_zero

lemma partial1_differentiableAt (f : Space → ℝ) (hf : ContDiff ℝ 2 f) (i : Fin 3) (x : Space) :
    DifferentiableAt ℝ (partial1 f i) x := by
  have hdf := (c2_fderiv_differentiable f hf) x
  change DifferentiableAt ℝ (fun y => fderiv ℝ f y (e i)) x
  exact (hdf.hasFDerivAt.clm_apply (hasFDerivAt_const (e i) x)).differentiableAt

lemma partial1_fderiv (f : Space → ℝ) (hf : ContDiff ℝ 2 f) (i j : Fin 3) (x : Space) :
    partial1 (partial1 f i) j x = fderiv ℝ (fderiv ℝ f) x (e j) (e i) := by
  have hdf := (c2_fderiv_differentiable f hf) x
  change fderiv ℝ (fun y => fderiv ℝ f y (e i)) x (e j) = _
  rw [fderiv_clm_apply hdf (differentiableAt_const (e i))]
  simp [ContinuousLinearMap.comp_zero, ContinuousLinearMap.flip_apply]

theorem schwarz_c2_comm (f : Space → ℝ) (hf : ContDiff ℝ 2 f) (i j : Fin 3) (x : Space) :
    partial1 (partial1 f i) j x = partial1 (partial1 f j) i x := by
  rw [partial1_fderiv f hf i j x, partial1_fderiv f hf j i x]
  exact hf.contDiffAt.isSymmSndFDerivAt
    (by rw [minSmoothness_of_isRCLikeNormedField]) (e j) (e i)

def nambuVectorField (H₁ H₂ : Space → ℝ) (x : Space) : Space :=
  (partial1 H₁ 1 x * partial1 H₂ 2 x - partial1 H₁ 2 x * partial1 H₂ 1 x) • e 0 +
  (partial1 H₁ 2 x * partial1 H₂ 0 x - partial1 H₁ 0 x * partial1 H₂ 2 x) • e 1 +
  (partial1 H₁ 0 x * partial1 H₂ 1 x - partial1 H₁ 1 x * partial1 H₂ 0 x) • e 2

lemma space_inner_basis_sum (u v : Space) :
    inner ℝ u v = u 0 * v 0 + u 1 * v 1 + u 2 * v 2 := by
  rw [PiLp.inner_apply, Fin.sum_univ_three]
  simp only [RCLike.inner_apply, conj_trivial]
  ring

theorem nambu_c2_orthogonal_H1 (H₁ H₂ : Space → ℝ) (x : Space) :
    inner ℝ (gradient H₁ x) (nambuVectorField H₁ H₂ x) = 0 := by
  rw [space_inner_basis_sum]
  dsimp [gradient, nambuVectorField, partial1, e]
  simp only [space_sum3_apply, space_smul_apply,
    e0_0, e0_1, e0_2, e1_0, e1_1, e1_2, e2_0, e2_1, e2_2]
  ring

theorem nambu_c2_orthogonal_H2 (H₁ H₂ : Space → ℝ) (x : Space) :
    inner ℝ (gradient H₂ x) (nambuVectorField H₁ H₂ x) = 0 := by
  rw [space_inner_basis_sum]
  dsimp [gradient, nambuVectorField, partial1, e]
  simp only [space_sum3_apply, space_smul_apply,
    e0_0, e0_1, e0_2, e1_0, e1_1, e1_2, e2_0, e2_1, e2_2]
  ring

lemma fderiv_mul_sub_apply (f₁ f₂ g₁ g₂ : Space → ℝ) (x v : Space)
    (hf₁ : DifferentiableAt ℝ f₁ x) (hf₂ : DifferentiableAt ℝ f₂ x)
    (hg₁ : DifferentiableAt ℝ g₁ x) (hg₂ : DifferentiableAt ℝ g₂ x) :
    fderiv ℝ (fun y => f₁ y * g₁ y - f₂ y * g₂ y) x v =
      (fderiv ℝ f₁ x v * g₁ x + f₁ x * fderiv ℝ g₁ x v) -
      (fderiv ℝ f₂ x v * g₂ x + f₂ x * fderiv ℝ g₂ x v) := by
  have hm₁ := hf₁.hasFDerivAt.mul hg₁.hasFDerivAt
  have hm₂ := hf₂.hasFDerivAt.mul hg₂.hasFDerivAt
  have h_diff : HasFDerivAt (fun y => f₁ y * g₁ y - f₂ y * g₂ y)
      ((f₁ x • fderiv ℝ g₁ x + g₁ x • fderiv ℝ f₁ x) -
       (f₂ x • fderiv ℝ g₂ x + g₂ x • fderiv ℝ f₂ x)) x :=
    hm₁.sub hm₂
  have h_rfl :
      ((f₁ x • fderiv ℝ g₁ x + g₁ x • fderiv ℝ f₁ x) -
       (f₂ x • fderiv ℝ g₂ x + g₂ x • fderiv ℝ f₂ x)) v =
      (f₁ x * fderiv ℝ g₁ x v + g₁ x * fderiv ℝ f₁ x v) -
      (f₂ x * fderiv ℝ g₂ x v + g₂ x * fderiv ℝ f₂ x v) := by
    change (f₁ x • fderiv ℝ g₁ x v + g₁ x • fderiv ℝ f₁ x v) -
           (f₂ x • fderiv ℝ g₂ x v + g₂ x • fderiv ℝ f₂ x v) = _
    simp only [smul_eq_mul]
  rw [h_diff.fderiv, h_rfl]
  ring

lemma divergence_three_basis_sum (a₀ a₁ a₂ : Space → ℝ) (x : Space)
    (ha₀ : DifferentiableAt ℝ a₀ x)
    (ha₁ : DifferentiableAt ℝ a₁ x)
    (ha₂ : DifferentiableAt ℝ a₂ x) :
    divergence (fun y => a₀ y • e 0 + a₁ y • e 1 + a₂ y • e 2) x =
      fderiv ℝ a₀ x (e 0) + fderiv ℝ a₁ x (e 1) + fderiv ℝ a₂ x (e 2) := by
  have hd : HasFDerivAt (fun y => a₀ y • e 0 + a₁ y • e 1 + a₂ y • e 2)
      ((fderiv ℝ a₀ x).smulRight (e 0) + (fderiv ℝ a₁ x).smulRight (e 1) +
       (fderiv ℝ a₂ x).smulRight (e 2)) x :=
    ((ha₀.hasFDerivAt.smul_const (e 0)).add
      (ha₁.hasFDerivAt.smul_const (e 1))).add (ha₂.hasFDerivAt.smul_const (e 2))
  dsimp [divergence]
  rw [Fin.sum_univ_three, hd.fderiv]
  dsimp [e]
  simp only [clm_add_apply, clm_smulRight_apply, space_add_apply, space_smul_apply,
    e0_0, e0_1, e0_2, e1_0, e1_1, e1_2, e2_0, e2_1, e2_2]
  ring

theorem nambu_c2_solenoidal (H₁ H₂ : Space → ℝ)
    (h1 : ContDiff ℝ 2 H₁) (h2 : ContDiff ℝ 2 H₂) :
    SolenoidalField (nambuVectorField H₁ H₂) := by
  intro x
  let a₀ : Space → ℝ := fun y => partial1 H₁ 1 y * partial1 H₂ 2 y - partial1 H₁ 2 y * partial1 H₂ 1 y
  let a₁ : Space → ℝ := fun y => partial1 H₁ 2 y * partial1 H₂ 0 y - partial1 H₁ 0 y * partial1 H₂ 2 y
  let a₂ : Space → ℝ := fun y => partial1 H₁ 0 y * partial1 H₂ 1 y - partial1 H₁ 1 y * partial1 H₂ 0 y
  have ha₀ : DifferentiableAt ℝ a₀ x :=
    ((partial1_differentiableAt H₁ h1 1 x).mul (partial1_differentiableAt H₂ h2 2 x)).sub
      ((partial1_differentiableAt H₁ h1 2 x).mul (partial1_differentiableAt H₂ h2 1 x))
  have ha₁ : DifferentiableAt ℝ a₁ x :=
    ((partial1_differentiableAt H₁ h1 2 x).mul (partial1_differentiableAt H₂ h2 0 x)).sub
      ((partial1_differentiableAt H₁ h1 0 x).mul (partial1_differentiableAt H₂ h2 2 x))
  have ha₂ : DifferentiableAt ℝ a₂ x :=
    ((partial1_differentiableAt H₁ h1 0 x).mul (partial1_differentiableAt H₂ h2 1 x)).sub
      ((partial1_differentiableAt H₁ h1 1 x).mul (partial1_differentiableAt H₂ h2 0 x))
  change divergence (fun y => a₀ y • e 0 + a₁ y • e 1 + a₂ y • e 2) x = 0
  rw [divergence_three_basis_sum a₀ a₁ a₂ x ha₀ ha₁ ha₂]
  dsimp [a₀, a₁, a₂]
  rw [fderiv_mul_sub_apply _ _ _ _ x (e 0)
        (partial1_differentiableAt H₁ h1 1 x) (partial1_differentiableAt H₁ h1 2 x)
        (partial1_differentiableAt H₂ h2 2 x) (partial1_differentiableAt H₂ h2 1 x)]
  rw [fderiv_mul_sub_apply _ _ _ _ x (e 1)
        (partial1_differentiableAt H₁ h1 2 x) (partial1_differentiableAt H₁ h1 0 x)
        (partial1_differentiableAt H₂ h2 0 x) (partial1_differentiableAt H₂ h2 2 x)]
  rw [fderiv_mul_sub_apply _ _ _ _ x (e 2)
        (partial1_differentiableAt H₁ h1 0 x) (partial1_differentiableAt H₁ h1 1 x)
        (partial1_differentiableAt H₂ h2 1 x) (partial1_differentiableAt H₂ h2 0 x)]
  change (partial1 (partial1 H₁ 1) 0 x * partial1 H₂ 2 x + partial1 H₁ 1 x * partial1 (partial1 H₂ 2) 0 x) -
         (partial1 (partial1 H₁ 2) 0 x * partial1 H₂ 1 x + partial1 H₁ 2 x * partial1 (partial1 H₂ 1) 0 x) +
         ((partial1 (partial1 H₁ 2) 1 x * partial1 H₂ 0 x + partial1 H₁ 2 x * partial1 (partial1 H₂ 0) 1 x) -
          (partial1 (partial1 H₁ 0) 1 x * partial1 H₂ 2 x + partial1 H₁ 0 x * partial1 (partial1 H₂ 2) 1 x)) +
         ((partial1 (partial1 H₁ 0) 2 x * partial1 H₂ 1 x + partial1 H₁ 0 x * partial1 (partial1 H₂ 1) 2 x) -
          (partial1 (partial1 H₁ 1) 2 x * partial1 H₂ 0 x + partial1 H₁ 1 x * partial1 (partial1 H₂ 0) 2 x)) = 0
  rw [schwarz_c2_comm H₁ h1 1 0 x, schwarz_c2_comm H₁ h1 2 0 x, schwarz_c2_comm H₁ h1 2 1 x]
  rw [schwarz_c2_comm H₂ h2 1 0 x, schwarz_c2_comm H₂ h2 2 0 x, schwarz_c2_comm H₂ h2 2 1 x]
  ring

theorem nambu_c2_isochoric_mises_bridge (H₁ H₂ : Space → ℝ)
    (h1 : ContDiff ℝ 2 H₁) (h2 : ContDiff ℝ 2 H₂) (x : Space)
    (σ : SymmetricStressTensor) (D : StrainRateTensor)
    (hdx : D.dxx = fderiv ℝ (nambuVectorField H₁ H₂) x (e 0) 0)
    (hdy : D.dyy = fderiv ℝ (nambuVectorField H₁ H₂) x (e 1) 1)
    (hdz : D.dzz = fderiv ℝ (nambuVectorField H₁ H₂) x (e 2) 2) :
    volumetric_strain_rate D = 0 ∧
    tensor_contract σ D = tensor_contract (deviator_tensor σ) D := by
  have h_div : divergence (nambuVectorField H₁ H₂) x = 0 :=
    nambu_c2_solenoidal H₁ H₂ h1 h2 x
  have h_iso : volumetric_strain_rate D = 0 := by
    dsimp [volumetric_strain_rate]
    rw [hdx, hdy, hdz]
    dsimp [divergence] at h_div
    rw [Fin.sum_univ_three] at h_div
    exact h_div
  exact ⟨h_iso, mises_dissipation_pressure_independent σ D h_iso⟩

-- ============================================================================
-- 2. Ротор, лапласиан, уравнения Максвелла и гармоничность давления Δp = 0
-- ============================================================================

def compField (u : Space → Space) (i : Fin 3) (x : Space) : ℝ :=
  EuclideanSpace.proj i (u x)

lemma compField_c2 (u : Space → Space) (hu : ContDiff ℝ 2 u) (i : Fin 3) :
    ContDiff ℝ 2 (compField u i) := by
  change ContDiff ℝ 2 ((EuclideanSpace.proj i) ∘ u)
  exact (EuclideanSpace.proj i).contDiff.comp hu

def curlField (u : Space → Space) (x : Space) : Space :=
  (partial1 (compField u 2) 1 x - partial1 (compField u 1) 2 x) • e 0 +
  (partial1 (compField u 0) 2 x - partial1 (compField u 2) 0 x) • e 1 +
  (partial1 (compField u 1) 0 x - partial1 (compField u 0) 1 x) • e 2

theorem curl_c2_solenoidal (u : Space → Space) (hu : ContDiff ℝ 2 u) :
    SolenoidalField (curlField u) := by
  intro x
  have hc0 := compField_c2 u hu 0
  have hc1 := compField_c2 u hu 1
  have hc2 := compField_c2 u hu 2
  let b₀ : Space → ℝ := fun y => partial1 (compField u 2) 1 y - partial1 (compField u 1) 2 y
  let b₁ : Space → ℝ := fun y => partial1 (compField u 0) 2 y - partial1 (compField u 2) 0 y
  let b₂ : Space → ℝ := fun y => partial1 (compField u 1) 0 y - partial1 (compField u 0) 1 y
  have hb₀ : DifferentiableAt ℝ b₀ x :=
    (partial1_differentiableAt _ hc2 1 x).sub (partial1_differentiableAt _ hc1 2 x)
  have hb₁ : DifferentiableAt ℝ b₁ x :=
    (partial1_differentiableAt _ hc0 2 x).sub (partial1_differentiableAt _ hc2 0 x)
  have hb₂ : DifferentiableAt ℝ b₂ x :=
    (partial1_differentiableAt _ hc1 0 x).sub (partial1_differentiableAt _ hc0 1 x)
  change divergence (fun y => b₀ y • e 0 + b₁ y • e 1 + b₂ y • e 2) x = 0
  rw [divergence_three_basis_sum b₀ b₁ b₂ x hb₀ hb₁ hb₂]
  have hd0 : fderiv ℝ b₀ x (e 0) =
      partial1 (partial1 (compField u 2) 1) 0 x - partial1 (partial1 (compField u 1) 2) 0 x := by
    have h_sub : HasFDerivAt
        (fun y => partial1 (compField u 2) 1 y - partial1 (compField u 1) 2 y)
        (fderiv ℝ (partial1 (compField u 2) 1) x -
         fderiv ℝ (partial1 (compField u 1) 2) x) x :=
      (partial1_differentiableAt _ hc2 1 x).hasFDerivAt.sub
        (partial1_differentiableAt _ hc1 2 x).hasFDerivAt
    dsimp [b₀]
    rw [h_sub.fderiv]
    rfl
  have hd1 : fderiv ℝ b₁ x (e 1) =
      partial1 (partial1 (compField u 0) 2) 1 x - partial1 (partial1 (compField u 2) 0) 1 x := by
    have h_sub : HasFDerivAt
        (fun y => partial1 (compField u 0) 2 y - partial1 (compField u 2) 0 y)
        (fderiv ℝ (partial1 (compField u 0) 2) x -
         fderiv ℝ (partial1 (compField u 2) 0) x) x :=
      (partial1_differentiableAt _ hc0 2 x).hasFDerivAt.sub
        (partial1_differentiableAt _ hc2 0 x).hasFDerivAt
    dsimp [b₁]
    rw [h_sub.fderiv]
    rfl
  have hd2 : fderiv ℝ b₂ x (e 2) =
      partial1 (partial1 (compField u 1) 0) 2 x - partial1 (partial1 (compField u 0) 1) 2 x := by
    have h_sub : HasFDerivAt
        (fun y => partial1 (compField u 1) 0 y - partial1 (compField u 0) 1 y)
        (fderiv ℝ (partial1 (compField u 1) 0) x -
         fderiv ℝ (partial1 (compField u 0) 1) x) x :=
      (partial1_differentiableAt _ hc1 0 x).hasFDerivAt.sub
        (partial1_differentiableAt _ hc0 1 x).hasFDerivAt
    dsimp [b₂]
    rw [h_sub.fderiv]
    rfl
  rw [hd0, hd1, hd2]
  rw [schwarz_c2_comm (compField u 0) hc0 2 1 x]
  rw [schwarz_c2_comm (compField u 1) hc1 2 0 x]
  rw [schwarz_c2_comm (compField u 2) hc2 1 0 x]
  ring

def laplacianFieldC2 (u : Space → Space) (x : Space) : Space :=
  (partial1 (partial1 (compField u 0) 0) 0 x +
   partial1 (partial1 (compField u 0) 1) 1 x +
   partial1 (partial1 (compField u 0) 2) 2 x) • e 0 +
  (partial1 (partial1 (compField u 1) 0) 0 x +
   partial1 (partial1 (compField u 1) 1) 1 x +
   partial1 (partial1 (compField u 1) 2) 2 x) • e 1 +
  (partial1 (partial1 (compField u 2) 0) 0 x +
   partial1 (partial1 (compField u 2) 1) 1 x +
   partial1 (partial1 (compField u 2) 2) 2 x) • e 2

lemma partial1_compField_eq (u : Space → Space) (hu : ContDiff ℝ 2 u) (i j : Fin 3) (y : Space) :
    partial1 (compField u j) i y = (fderiv ℝ u y (e i)) j := by
  have hu_diff : DifferentiableAt ℝ u y :=
    (hu.differentiable (by norm_num : (2 : WithTop ℕ∞) ≠ 0)) y
  have hc : HasFDerivAt ((EuclideanSpace.proj j) ∘ u)
      ((EuclideanSpace.proj j).comp (fderiv ℝ u y)) y :=
    (EuclideanSpace.proj j).hasFDerivAt.comp y hu_diff.hasFDerivAt
  change fderiv ℝ ((EuclideanSpace.proj j) ∘ u) y (e i) = _
  rw [hc.fderiv]
  rfl

lemma divergence_eq_sum_partial1 (u : Space → Space) (hu : ContDiff ℝ 2 u) (y : Space) :
    divergence u y =
      partial1 (compField u 0) 0 y +
      partial1 (compField u 1) 1 y +
      partial1 (compField u 2) 2 y := by
  dsimp [divergence]
  rw [Fin.sum_univ_three]
  rw [partial1_compField_eq u hu 0 0 y, partial1_compField_eq u hu 1 1 y,
      partial1_compField_eq u hu 2 2 y]

theorem maxwell_no_monopoles_c2 (u : Space → Space) (hu : ContDiff ℝ 2 u) :
    SolenoidalField (curlField u) :=
  curl_c2_solenoidal u hu

theorem curl_curl_eq_neg_laplacian_c2 (u : Space → Space) (hu : ContDiff ℝ 2 u)
    (h_sol : SolenoidalField u) (x : Space) :
    curlField (curlField u) x = - laplacianFieldC2 u x := by
  have hc0 := compField_c2 u hu 0
  have hc1 := compField_c2 u hu 1
  have hc2 := compField_c2 u hu 2
  have h_div_diff : ∀ k : Fin 3,
      partial1 (partial1 (compField u 0) 0) k x +
      partial1 (partial1 (compField u 1) 1) k x +
      partial1 (partial1 (compField u 2) 2) k x = 0 := by
    intro k
    have hd0 := partial1_differentiableAt _ hc0 0 x
    have hd1 := partial1_differentiableAt _ hc1 1 x
    have hd2 := partial1_differentiableAt _ hc2 2 x
    have h_deriv := (hd0.hasFDerivAt.add hd1.hasFDerivAt).add hd2.hasFDerivAt
    have h_fd : fderiv ℝ (fun y =>
        partial1 (compField u 0) 0 y +
        partial1 (compField u 1) 1 y +
        partial1 (compField u 2) 2 y) x =
        fderiv ℝ (partial1 (compField u 0) 0) x +
        fderiv ℝ (partial1 (compField u 1) 1) x +
        fderiv ℝ (partial1 (compField u 2) 2) x :=
      h_deriv.fderiv
    have h_div_zero :
        (fun y => partial1 (compField u 0) 0 y +
          partial1 (compField u 1) 1 y +
          partial1 (compField u 2) 2 y) = fun _ => 0 := by
      ext y
      rw [← divergence_eq_sum_partial1 u hu y]
      exact h_sol y
    rw [h_div_zero, (hasFDerivAt_const (0 : ℝ) x).fderiv] at h_fd
    have h_eval := congr_arg (fun L : Space →L[ℝ] ℝ => L (e k)) h_fd
    exact h_eval.symm
  have h_comp0 : ∀ y, compField (curlField u) 0 y =
      partial1 (compField u 2) 1 y - partial1 (compField u 1) 2 y := by
    intro y
    dsimp [compField, curlField]
    simp only [e, e0_0, e1_0, e2_0]
    ring
  have h_comp1 : ∀ y, compField (curlField u) 1 y =
      partial1 (compField u 0) 2 y - partial1 (compField u 2) 0 y := by
    intro y
    dsimp [compField, curlField]
    simp only [e, e0_1, e1_1, e2_1]
    ring
  have h_comp2 : ∀ y, compField (curlField u) 2 y =
      partial1 (compField u 1) 0 y - partial1 (compField u 0) 1 y := by
    intro y
    dsimp [compField, curlField]
    simp only [e, e0_2, e1_2, e2_2]
    ring
  have h_sub_fderiv : ∀ (f g : Space → ℝ) (k : Fin 3),
      DifferentiableAt ℝ f x → DifferentiableAt ℝ g x →
      partial1 (fun y => f y - g y) k x = partial1 f k x - partial1 g k x := by
    intro f g k hf hg
    dsimp [partial1]
    change fderiv ℝ (f - g) x (e k) = _
    rw [(hf.hasFDerivAt.sub hg.hasFDerivAt).fderiv]
    rfl
  ext i
  fin_cases i
  · dsimp [curlField, laplacianFieldC2]
    simp only [e, e0_0, e1_0, e2_0]
    have h2 : compField (curlField u) 2 =
        fun y => partial1 (compField u 1) 0 y - partial1 (compField u 0) 1 y := funext h_comp2
    have h1 : compField (curlField u) 1 =
        fun y => partial1 (compField u 0) 2 y - partial1 (compField u 2) 0 y := funext h_comp1
    rw [h2, h1]
    rw [h_sub_fderiv _ _ 1 (partial1_differentiableAt _ hc1 0 x) (partial1_differentiableAt _ hc0 1 x)]
    rw [h_sub_fderiv _ _ 2 (partial1_differentiableAt _ hc0 2 x) (partial1_differentiableAt _ hc2 0 x)]
    rw [schwarz_c2_comm _ hc1 0 1 x, schwarz_c2_comm _ hc2 0 2 x]
    linarith [h_div_diff 0]
  · dsimp [curlField, laplacianFieldC2]
    simp only [e, e0_1, e1_1, e2_1]
    have h0 : compField (curlField u) 0 =
        fun y => partial1 (compField u 2) 1 y - partial1 (compField u 1) 2 y := funext h_comp0
    have h2 : compField (curlField u) 2 =
        fun y => partial1 (compField u 1) 0 y - partial1 (compField u 0) 1 y := funext h_comp2
    rw [h0, h2]
    rw [h_sub_fderiv _ _ 2 (partial1_differentiableAt _ hc2 1 x) (partial1_differentiableAt _ hc1 2 x)]
    rw [h_sub_fderiv _ _ 0 (partial1_differentiableAt _ hc1 0 x) (partial1_differentiableAt _ hc0 1 x)]
    rw [schwarz_c2_comm _ hc2 1 2 x, schwarz_c2_comm _ hc0 1 0 x]
    linarith [h_div_diff 1]
  · dsimp [curlField, laplacianFieldC2]
    simp only [e, e0_2, e1_2, e2_2]
    have h1 : compField (curlField u) 1 =
        fun y => partial1 (compField u 0) 2 y - partial1 (compField u 2) 0 y := funext h_comp1
    have h0 : compField (curlField u) 0 =
        fun y => partial1 (compField u 2) 1 y - partial1 (compField u 1) 2 y := funext h_comp0
    rw [h1, h0]
    rw [h_sub_fderiv _ _ 0 (partial1_differentiableAt _ hc0 2 x) (partial1_differentiableAt _ hc2 0 x)]
    rw [h_sub_fderiv _ _ 1 (partial1_differentiableAt _ hc2 1 x) (partial1_differentiableAt _ hc1 2 x)]
    rw [schwarz_c2_comm _ hc0 2 0 x, schwarz_c2_comm _ hc1 2 1 x]
    linarith [h_div_diff 2]

def gradientField (p : Space → ℝ) (x : Space) : Space :=
  partial1 p 0 x • e 0 + partial1 p 1 x • e 1 + partial1 p 2 x • e 2

def scalarLaplacian (p : Space → ℝ) (x : Space) : ℝ :=
  partial1 (partial1 p 0) 0 x + partial1 (partial1 p 1) 1 x + partial1 (partial1 p 2) 2 x

lemma divergence_add (f g : Space → Space) (x : Space)
    (hf : DifferentiableAt ℝ f x) (hg : DifferentiableAt ℝ g x) :
    divergence (fun y => f y + g y) x = divergence f x + divergence g x := by
  dsimp [divergence]
  have hfd : fderiv ℝ (fun y => f y + g y) x = fderiv ℝ f x + fderiv ℝ g x :=
    (hf.hasFDerivAt.add hg.hasFDerivAt).fderiv
  rw [hfd]
  simp only [add_apply]
  have h_comp : ∀ i : Fin 3,
      (fderiv ℝ f x (basis i) + fderiv ℝ g x (basis i)) i =
        (fderiv ℝ f x (basis i)) i + (fderiv ℝ g x (basis i)) i := fun _ => rfl
  simp_rw [h_comp]
  exact Finset.sum_add_distrib

lemma divergence_neg (f : Space → Space) (x : Space) (hf : DifferentiableAt ℝ f x) :
    divergence (fun y => - f y) x = - divergence f x := by
  have h_eq : (fun y => - f y) = (fun y => (-1 : ℝ) • f y) := by
    ext y; rw [neg_one_smul]
  rw [h_eq, divergence_const_smul f (-1) x hf]
  ring

lemma divergence_gradientField (p : Space → ℝ) (hp : ContDiff ℝ 2 p) (x : Space) :
    divergence (gradientField p) x = scalarLaplacian p x := by
  have hp0 := partial1_differentiableAt p hp 0 x
  have hp1 := partial1_differentiableAt p hp 1 x
  have hp2 := partial1_differentiableAt p hp 2 x
  exact divergence_three_basis_sum (partial1 p 0) (partial1 p 1) (partial1 p 2) x hp0 hp1 hp2

private def evalSpaceCLM (v : Space) : (Space →L[ℝ] ℝ) →L[ℝ] ℝ :=
  (ContinuousLinearMap.id ℝ (Space →L[ℝ] ℝ)).flip v

private lemma c3_fderiv_c2 {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (f : Space → F) (hf : ContDiff ℝ 3 f) : ContDiff ℝ 2 (fderiv ℝ f) := by
  have h21 : (2 : WithTop ℕ∞) + 1 = 3 := by
    have h1 : ((1 : ℕ) : WithTop ℕ∞) = 1 := by simp
    have h2 : ((2 : ℕ) : WithTop ℕ∞) = 2 := by simp
    have h3 : ((3 : ℕ) : WithTop ℕ∞) = 3 := by simp
    rw [← h2, ← h1, ← h3, ← Nat.cast_add]
  exact ((contDiff_succ_iff_fderiv (n := (2 : WithTop ℕ∞))).mp (by rw [h21]; exact hf)).2.2

private lemma compField_c3 (u : Space → Space) (hu : ContDiff ℝ 3 u) (i : Fin 3) :
    ContDiff ℝ 3 (compField u i) := by
  change ContDiff ℝ 3 (fun x => (EuclideanSpace.proj i) (u x))
  exact ContDiff.continuousLinearMap_comp (EuclideanSpace.proj i) hu

private lemma partial1_c2_of_c3 (f : Space → ℝ) (hf : ContDiff ℝ 3 f) (i : Fin 3) :
    ContDiff ℝ 2 (partial1 f i) := by
  change ContDiff ℝ 2 (fun y => evalSpaceCLM (e i) (fderiv ℝ f y))
  exact ContDiff.continuousLinearMap_comp (evalSpaceCLM (e i)) (c3_fderiv_c2 f hf)

private lemma curlField_c2_of_c3 (u : Space → Space) (hu : ContDiff ℝ 3 u) :
    ContDiff ℝ 2 (curlField u) := by
  have hc0 := compField_c3 u hu 0
  have hc1 := compField_c3 u hu 1
  have hc2 := compField_c3 u hu 2
  have t0 := ((partial1_c2_of_c3 _ hc2 1).sub (partial1_c2_of_c3 _ hc1 2)).smul
    (contDiff_const : ContDiff ℝ 2 (fun _ : Space => e 0))
  have t1 := ((partial1_c2_of_c3 _ hc0 2).sub (partial1_c2_of_c3 _ hc2 0)).smul
    (contDiff_const : ContDiff ℝ 2 (fun _ : Space => e 1))
  have t2 := ((partial1_c2_of_c3 _ hc1 0).sub (partial1_c2_of_c3 _ hc0 1)).smul
    (contDiff_const : ContDiff ℝ 2 (fun _ : Space => e 2))
  exact (t0.add t1).add t2

private lemma curlField_differentiableAt (v : Space → Space) (hv : ContDiff ℝ 2 v) (x : Space) :
    DifferentiableAt ℝ (curlField v) x := by
  have hc0 := compField_c2 v hv 0
  have hc1 := compField_c2 v hv 1
  have hc2 := compField_c2 v hv 2
  have t0 := ((partial1_differentiableAt _ hc2 1 x).sub
    (partial1_differentiableAt _ hc1 2 x)).smul (differentiableAt_const (e 0))
  have t1 := ((partial1_differentiableAt _ hc0 2 x).sub
    (partial1_differentiableAt _ hc2 0 x)).smul (differentiableAt_const (e 1))
  have t2 := ((partial1_differentiableAt _ hc1 0 x).sub
    (partial1_differentiableAt _ hc0 1 x)).smul (differentiableAt_const (e 2))
  exact (t0.add t1).add t2

private lemma gradientField_differentiableAt (p : Space → ℝ) (hp : ContDiff ℝ 2 p) (x : Space) :
    DifferentiableAt ℝ (gradientField p) x := by
  have t0 := (partial1_differentiableAt p hp 0 x).smul (differentiableAt_const (e 0))
  have t1 := (partial1_differentiableAt p hp 1 x).smul (differentiableAt_const (e 1))
  have t2 := (partial1_differentiableAt p hp 2 x).smul (differentiableAt_const (e 2))
  exact (t0.add t1).add t2

theorem navier_cauchy_solenoidal_implies_pressure_harmonic
    (ρ₀ G₀ : ℝ) (u u_tt : Space → Space) (p : Space → ℝ)
    (hu : ContDiff ℝ 3 u) (hp : ContDiff ℝ 2 p) (hutt : Differentiable ℝ u_tt)
    (h_sol_u : SolenoidalField u)
    (h_sol_tt : SolenoidalField u_tt)
    (h_nc : ∀ y, ρ₀ • u_tt y = - gradientField p y + G₀ • laplacianFieldC2 u y)
    (x : Space) :
    scalarLaplacian p x = 0 := by
  have h23 : (2 : WithTop ℕ∞) ≤ 3 := by
    have h2 : ((2 : ℕ) : WithTop ℕ∞) = 2 := by simp
    have h3 : ((3 : ℕ) : WithTop ℕ∞) = 3 := by simp
    rw [← h2, ← h3]
    exact Nat.cast_le.mpr (by decide)
  have hu2 : ContDiff ℝ 2 u := hu.of_le h23
  have h_curl_c2 : ContDiff ℝ 2 (curlField u) := curlField_c2_of_c3 u hu
  have h_lap_eq : laplacianFieldC2 u = fun y => - curlField (curlField u) y := by
    ext y i
    have hcc := curl_curl_eq_neg_laplacian_c2 u hu2 h_sol_u y
    have h_neg := congr_arg (fun w : Space => - w) hcc
    rw [neg_neg] at h_neg
    exact congr_arg (fun w : Space => w i) h_neg.symm
  have h_cc_diff : DifferentiableAt ℝ (curlField (curlField u)) x :=
    curlField_differentiableAt (curlField u) h_curl_c2 x
  have h_lap_diff : DifferentiableAt ℝ (laplacianFieldC2 u) x := by
    rw [h_lap_eq]
    exact h_cc_diff.neg
  have h_div_lap : divergence (laplacianFieldC2 u) x = 0 := by
    rw [h_lap_eq, divergence_neg _ x h_cc_diff]
    rw [curl_c2_solenoidal (curlField u) h_curl_c2 x, neg_zero]
  have h_eq_fn : (fun y => ρ₀ • u_tt y) =
      (fun y => - gradientField p y + G₀ • laplacianFieldC2 u y) :=
    funext h_nc
  have h_div_lhs : divergence (fun y => ρ₀ • u_tt y) x = 0 := by
    rw [divergence_const_smul u_tt ρ₀ x (hutt x), h_sol_tt x, mul_zero]
  have h_div_rhs :
      divergence (fun y => - gradientField p y + G₀ • laplacianFieldC2 u y) x =
        - scalarLaplacian p x := by
    have hgrad_diff := gradientField_differentiableAt p hp x
    have h_add := divergence_add (fun y => - gradientField p y)
      (fun y => G₀ • laplacianFieldC2 u y) x hgrad_diff.neg (h_lap_diff.const_smul G₀)
    change divergence (fun y => - gradientField p y + G₀ • laplacianFieldC2 u y) x = _
    calc
      divergence (fun y => - gradientField p y + G₀ • laplacianFieldC2 u y) x
        = divergence ((fun y => - gradientField p y) + (fun y => G₀ • laplacianFieldC2 u y)) x := rfl
      _ = divergence (fun y => - gradientField p y) x +
          divergence (fun y => G₀ • laplacianFieldC2 u y) x := h_add
      _ = - scalarLaplacian p x := by
          rw [divergence_neg _ x hgrad_diff, divergence_gradientField p hp x]
          rw [divergence_const_smul _ G₀ x h_lap_diff, h_div_lap]
          ring
  rw [h_eq_fn, h_div_rhs] at h_div_lhs
  linarith

-- ============================================================================
-- 3. Импеданс α, СТО Лоренца — Пуанкаре и изоморфизм МакКуллага — Уиттекера
-- ============================================================================

theorem alpha_impedance_identity (c ε₀ μ₀ h hbar e_ch : ℝ)
    (hc : c ≠ 0) (hε : ε₀ ≠ 0) (hμ : μ₀ ≠ 0) (hhb : hbar ≠ 0)
    (h_maxwell : ε₀ * μ₀ * c ^ 2 = 1)
    (h_planck : h = 2 * Real.pi * hbar) :
    let Z₀ := μ₀ * c
    let R_K := h / e_ch ^ 2
    Z₀ / (2 * R_K) = e_ch ^ 2 / (4 * Real.pi * ε₀ * hbar * c) := by
  intro Z₀ R_K
  dsimp [Z₀, R_K]
  rw [h_planck]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 hc
  have h_mu_eq : μ₀ = 1 / (ε₀ * c ^ 2) := by
    rw [eq_div_iff (mul_ne_zero hε hc2)]
    linarith [h_maxwell]
  rw [h_mu_eq]
  field_simp [hc, hε, hhb, hpi]
  ring

def lorentzGamma (v c : ℝ) : ℝ :=
  (Real.sqrt (1 - v ^ 2 / c ^ 2))⁻¹

lemma lorentz_beta_sq_lt_one (v c : ℝ) (hc : 0 < c) (hv : |v| < c) :
    0 < 1 - v ^ 2 / c ^ 2 := by
  have hc2 : 0 < c ^ 2 := sq_pos_of_pos hc
  have hv2 : v ^ 2 < c ^ 2 := by
    have h_abs : |v| ^ 2 < c ^ 2 := by nlinarith [abs_nonneg v]
    rwa [sq_abs] at h_abs
  have h_div : v ^ 2 / c ^ 2 < 1 := (div_lt_one hc2).mpr hv2
  linarith

lemma lorentzGamma_sq_mul (v c : ℝ) (hc : 0 < c) (hv : |v| < c) :
    (lorentzGamma v c) ^ 2 * (1 - v ^ 2 / c ^ 2) = 1 := by
  have hpos := lorentz_beta_sq_lt_one v c hc hv
  dsimp [lorentzGamma]
  rw [inv_pow, Real.sq_sqrt (le_of_lt hpos)]
  exact inv_mul_cancel₀ (ne_of_gt hpos)

abbrev Spacetime2 := EuclideanSpace ℝ (Fin 2)
def b2 (i : Fin 2) : Spacetime2 := EuclideanSpace.single i 1

lemma b2_0_0 : (b2 0) 0 = 1 := by simp [b2, EuclideanSpace.single]
lemma b2_0_1 : (b2 0) 1 = 0 := by simp [b2, EuclideanSpace.single]
lemma b2_1_0 : (b2 1) 0 = 0 := by simp [b2, EuclideanSpace.single]
lemma b2_1_1 : (b2 1) 1 = 1 := by simp [b2, EuclideanSpace.single]

def lorentzBoostCLM (v c : ℝ) : Spacetime2 →L[ℝ] Spacetime2 :=
  let γ := lorentzGamma v c
  let xCoord : Spacetime2 →L[ℝ] ℝ := EuclideanSpace.proj (0 : Fin 2)
  let tCoord : Spacetime2 →L[ℝ] ℝ := EuclideanSpace.proj (1 : Fin 2)
  (γ • xCoord - (γ * v) • tCoord).smulRight (b2 0) +
    (-(γ * v / c ^ 2) • xCoord + γ • tCoord).smulRight (b2 1)

lemma lorentzBoostCLM_b0 (v c : ℝ) :
    lorentzBoostCLM v c (b2 0) =
      lorentzGamma v c • b2 0 + (-(lorentzGamma v c * v / c ^ 2)) • b2 1 := by
  dsimp [lorentzBoostCLM]
  change ((lorentzGamma v c * (b2 0) 0 - lorentzGamma v c * v * (b2 0) 1) • b2 0) +
         ((-(lorentzGamma v c * v / c ^ 2) * (b2 0) 0 + lorentzGamma v c * (b2 0) 1) • b2 1) = _
  rw [b2_0_0, b2_0_1]
  simp only [mul_one, mul_zero, sub_zero, add_zero]

lemma lorentzBoostCLM_b1 (v c : ℝ) :
    lorentzBoostCLM v c (b2 1) =
      (-(lorentzGamma v c * v)) • b2 0 + lorentzGamma v c • b2 1 := by
  dsimp [lorentzBoostCLM]
  change ((lorentzGamma v c * (b2 1) 0 - lorentzGamma v c * v * (b2 1) 1) • b2 0) +
         ((-(lorentzGamma v c * v / c ^ 2) * (b2 1) 0 + lorentzGamma v c * (b2 1) 1) • b2 1) = _
  rw [b2_1_0, b2_1_1]
  simp only [mul_zero, mul_one, zero_sub, zero_add]

def dirDeriv2 (f : Spacetime2 → ℝ) (w : Spacetime2) (z : Spacetime2) : ℝ :=
  fderiv ℝ f z w

private lemma c2_fderiv_diff_2 (φ : Spacetime2 → ℝ) (hφ : ContDiff ℝ 2 φ) :
    Differentiable ℝ (fderiv ℝ φ) := by
  have h1 : ContDiff ℝ 1 (fderiv ℝ φ) :=
    ((contDiff_succ_iff_fderiv (n := 1)).mp (by rw [one_add_one_eq_two]; exact hφ)).2.2
  exact h1.differentiable one_ne_zero

private lemma snd_dirDeriv2_comp_clm (φ : Spacetime2 → ℝ) (hφ : ContDiff ℝ 2 φ)
    (L : Spacetime2 →L[ℝ] Spacetime2) (w z : Spacetime2) :
    dirDeriv2 (dirDeriv2 (fun y => φ (L y)) w) w z =
      fderiv ℝ (fderiv ℝ φ) (L z) (L w) (L w) := by
  have hφ_diff : ∀ ζ, DifferentiableAt ℝ φ ζ :=
    fun ζ => (hφ.differentiable (by norm_num : (2 : WithTop ℕ∞) ≠ 0)) ζ
  have h_comp1 : (fun y => dirDeriv2 (fun s => φ (L s)) w y) =
      (fun y => fderiv ℝ φ (L y) (L w)) := by
    ext y
    dsimp [dirDeriv2]
    have hc : HasFDerivAt (fun s => φ (L s)) ((fderiv ℝ φ (L y)).comp L) y :=
      (hφ_diff (L y)).hasFDerivAt.comp y L.hasFDerivAt
    rw [hc.fderiv]
    rfl
  change fderiv ℝ (fun y => dirDeriv2 (fun s => φ (L s)) w y) z w = _
  rw [h_comp1]
  have hdf := (c2_fderiv_diff_2 φ hφ) (L z)
  have hg : HasFDerivAt (fun ζ => fderiv ℝ φ ζ (L w))
      ((ContinuousLinearMap.id ℝ (Spacetime2 →L[ℝ] ℝ)).flip (L w) ∘L fderiv ℝ (fderiv ℝ φ) (L z))
      (L z) :=
    (((ContinuousLinearMap.id ℝ (Spacetime2 →L[ℝ] ℝ)).flip (L w)).hasFDerivAt).comp (L z) hdf.hasFDerivAt
  have h_comp2 : HasFDerivAt (fun y => fderiv ℝ φ (L y) (L w))
      ((((ContinuousLinearMap.id ℝ (Spacetime2 →L[ℝ] ℝ)).flip (L w)).comp
        (fderiv ℝ (fderiv ℝ φ) (L z))).comp L) z :=
    hg.comp z L.hasFDerivAt
  rw [h_comp2.fderiv]
  rfl

theorem lorentz_boost_wave_operator_invariant (φ : Spacetime2 → ℝ) (hφ : ContDiff ℝ 2 φ)
    (v c : ℝ) (hc : 0 < c) (hv : |v| < c) (z : Spacetime2) :
    let u : Spacetime2 → ℝ := fun y => φ (lorentzBoostCLM v c y)
    dirDeriv2 (dirDeriv2 u (b2 0)) (b2 0) z -
      (1 / c ^ 2) * dirDeriv2 (dirDeriv2 u (b2 1)) (b2 1) z =
    dirDeriv2 (dirDeriv2 φ (b2 0)) (b2 0) (lorentzBoostCLM v c z) -
      (1 / c ^ 2) * dirDeriv2 (dirDeriv2 φ (b2 1)) (b2 1) (lorentzBoostCLM v c z) := by
  intro u
  dsimp [u]
  rw [snd_dirDeriv2_comp_clm φ hφ (lorentzBoostCLM v c) (b2 0) z]
  rw [snd_dirDeriv2_comp_clm φ hφ (lorentzBoostCLM v c) (b2 1) z]
  have hdf := (c2_fderiv_diff_2 φ hφ) (lorentzBoostCLM v c z)
  have h_rhs0 : dirDeriv2 (dirDeriv2 φ (b2 0)) (b2 0) (lorentzBoostCLM v c z) =
      fderiv ℝ (fderiv ℝ φ) (lorentzBoostCLM v c z) (b2 0) (b2 0) :=
    snd_dirDeriv2_comp_clm φ hφ (ContinuousLinearMap.id ℝ Spacetime2) (b2 0) (lorentzBoostCLM v c z)
  have h_rhs1 : dirDeriv2 (dirDeriv2 φ (b2 1)) (b2 1) (lorentzBoostCLM v c z) =
      fderiv ℝ (fderiv ℝ φ) (lorentzBoostCLM v c z) (b2 1) (b2 1) :=
    snd_dirDeriv2_comp_clm φ hφ (ContinuousLinearMap.id ℝ Spacetime2) (b2 1) (lorentzBoostCLM v c z)
  rw [h_rhs0, h_rhs1]
  set B := fderiv ℝ (fderiv ℝ φ) (lorentzBoostCLM v c z)
  have h_symm : B (b2 0) (b2 1) = B (b2 1) (b2 0) :=
    hφ.contDiffAt.isSymmSndFDerivAt
      (by rw [minSmoothness_of_isRCLikeNormedField]) (b2 0) (b2 1)
  have hB0 : B (lorentzBoostCLM v c (b2 0)) (lorentzBoostCLM v c (b2 0)) =
      (lorentzGamma v c) ^ 2 * B (b2 0) (b2 0) -
      2 * ((lorentzGamma v c) ^ 2 * v / c ^ 2) * B (b2 0) (b2 1) +
      ((lorentzGamma v c) ^ 2 * v ^ 2 / c ^ 4) * B (b2 1) (b2 1) := by
    rw [lorentzBoostCLM_b0 v c]
    simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul, h_symm]
    ring
  have hB1 : B (lorentzBoostCLM v c (b2 1)) (lorentzBoostCLM v c (b2 1)) =
      ((lorentzGamma v c) ^ 2 * v ^ 2) * B (b2 0) (b2 0) -
      2 * ((lorentzGamma v c) ^ 2 * v) * B (b2 0) (b2 1) +
      (lorentzGamma v c) ^ 2 * B (b2 1) (b2 1) := by
    rw [lorentzBoostCLM_b1 v c]
    simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul, h_symm]
    ring
  rw [hB0, hB1]
  have hγ := lorentzGamma_sq_mul v c hc hv
  have h_c0 : (lorentzGamma v c) ^ 2 - (1 / c ^ 2) * ((lorentzGamma v c) ^ 2 * v ^ 2) = 1 := by
    calc
      (lorentzGamma v c) ^ 2 - (1 / c ^ 2) * ((lorentzGamma v c) ^ 2 * v ^ 2)
        = (lorentzGamma v c) ^ 2 * (1 - v ^ 2 / c ^ 2) := by ring
      _ = 1 := hγ
  have h_c1 : ((lorentzGamma v c) ^ 2 * v ^ 2 / c ^ 4) - (1 / c ^ 2) * (lorentzGamma v c) ^ 2 =
      - (1 / c ^ 2) := by
    calc
      (lorentzGamma v c) ^ 2 * v ^ 2 / c ^ 4 - (1 / c ^ 2) * (lorentzGamma v c) ^ 2
        = - (1 / c ^ 2) * ((lorentzGamma v c) ^ 2 * (1 - v ^ 2 / c ^ 2)) := by ring
      _ = - (1 / c ^ 2) * 1 := by rw [hγ]
      _ = - (1 / c ^ 2) := by ring
  calc
    ((lorentzGamma v c) ^ 2 * B (b2 0) (b2 0) -
      2 * ((lorentzGamma v c) ^ 2 * v / c ^ 2) * B (b2 0) (b2 1) +
      ((lorentzGamma v c) ^ 2 * v ^ 2 / c ^ 4) * B (b2 1) (b2 1)) -
      (1 / c ^ 2) * (((lorentzGamma v c) ^ 2 * v ^ 2) * B (b2 0) (b2 0) -
      2 * ((lorentzGamma v c) ^ 2 * v) * B (b2 0) (b2 1) +
      (lorentzGamma v c) ^ 2 * B (b2 1) (b2 1))
      = ((lorentzGamma v c) ^ 2 - (1 / c ^ 2) * ((lorentzGamma v c) ^ 2 * v ^ 2)) * B (b2 0) (b2 0) +
        (((lorentzGamma v c) ^ 2 * v ^ 2 / c ^ 4) - (1 / c ^ 2) * (lorentzGamma v c) ^ 2) * B (b2 1) (b2 1) := by
          ring
    _ = 1 * B (b2 0) (b2 0) + (-(1 / c ^ 2)) * B (b2 1) (b2 1) := by rw [h_c0, h_c1]
    _ = B (b2 0) (b2 0) - (1 / c ^ 2) * B (b2 1) (b2 1) := by ring

theorem two_way_light_speed_invariant (L₀ v c : ℝ)
    (hL : 0 < L₀) (hc : 0 < c) (hv : |v| < c) :
    let factor := Real.sqrt (1 - v ^ 2 / c ^ 2)
    let L_contracted := L₀ * factor
    let t_round_ether := L_contracted / (c - v) + L_contracted / (c + v)
    let tau_clock := t_round_ether * factor
    2 * L₀ / tau_clock = c := by
  intro factor L_contracted t_round_ether tau_clock
  have h_pos := lorentz_beta_sq_lt_one v c hc hv
  have h_abs : -c < v ∧ v < c := abs_lt.mp hv
  have h_cmv : c - v ≠ 0 := by linarith
  have h_cpv : c + v ≠ 0 := by linarith
  have h_c2mv2 : c ^ 2 - v ^ 2 ≠ 0 := by nlinarith
  have h_sq : factor ^ 2 = 1 - v ^ 2 / c ^ 2 := Real.sq_sqrt (le_of_lt h_pos)
  have h_tau : tau_clock = 2 * L₀ / c := by
    dsimp [tau_clock, t_round_ether, L_contracted]
    have h_sum : (L₀ * factor) / (c - v) + (L₀ * factor) / (c + v) =
        L₀ * factor * (2 * c) / (c ^ 2 - v ^ 2) := by
      field_simp [h_cmv, h_cpv, h_c2mv2]
      ring
    rw [h_sum]
    calc
      L₀ * factor * (2 * c) / (c ^ 2 - v ^ 2) * factor
        = (2 * L₀ * c) * factor ^ 2 / (c ^ 2 - v ^ 2) := by ring
      _ = (2 * L₀ * c) * (1 - v ^ 2 / c ^ 2) / (c ^ 2 - v ^ 2) := by rw [h_sq]
      _ = (2 * L₀ / c) * ((c ^ 2 - v ^ 2) / (c ^ 2 - v ^ 2)) := by
          have hc_ne : c ≠ 0 := ne_of_gt hc
          field_simp [hc_ne, h_c2mv2]
      _ = (2 * L₀ / c) * 1 := by rw [div_self h_c2mv2]
      _ = 2 * L₀ / c := by ring
  rw [h_tau]
  have hL_ne : L₀ ≠ 0 := ne_of_gt hL
  have hc_ne : c ≠ 0 := ne_of_gt hc
  field_simp [hL_ne, hc_ne]

/-- ЛЕММА (КЛАСС I): Вывод оптико-механического тождества G₀/ρ₀ = 1/(ε₀μ₀)
    из поперечной скорости звука c_T² = G₀/ρ₀ и волнового инварианта ε₀μ₀c² = 1 при c_T = c. -/
theorem maccullagh_wave_speed_matching
    (ρ₀ G₀ ε₀ μ₀ c c_T : ℝ)
    (hρ : 0 < ρ₀) (hε : 0 < ε₀) (hμ : 0 < μ₀) (hc : 0 < c)
    (h_cT_sq : c_T ^ 2 = G₀ / ρ₀)
    (h_maxwell : ε₀ * μ₀ * c ^ 2 = 1)
    (h_shear_light : c_T = c) :
    G₀ / ρ₀ = 1 / (ε₀ * μ₀) := by
  have hc2_ne : c ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hc)
  have h_c2_eq : c ^ 2 = 1 / (ε₀ * μ₀) := by
    have h_em_ne : ε₀ * μ₀ ≠ 0 := mul_ne_zero (ne_of_gt hε) (ne_of_gt hμ)
    rw [eq_div_iff h_em_ne]
    linarith [h_maxwell]
  rw [← h_cT_sq, h_shear_light, h_c2_eq]

/-- ТЕОРЕМА (КЛАСС I): Изоморфизм МакКуллага — Уиттекера БЕЗ внешней гипотезы `h_light`:
    тождество упругой плотности энергии чистого сдвига и электромагнитной энергии Пойнтинга
    выводится напрямую из закона Максвелла ε₀μ₀c² = 1 и сдвиговой скорости c_T = c = √(G₀/ρ₀). -/
theorem maccullagh_whittaker_energy_identity
    (ρ₀ G₀ ε₀ μ₀ c c_T : ℝ)
    (hρ : 0 < ρ₀) (hG : 0 < G₀) (hε : 0 < ε₀) (hμ : 0 < μ₀) (hc : 0 < c)
    (h_cT_sq : c_T ^ 2 = G₀ / ρ₀)
    (h_maxwell : ε₀ * μ₀ * c ^ 2 = 1)
    (h_shear_light : c_T = c)
    (u_dot curl_u : Space) :
    let E := (- Real.sqrt (μ₀ * G₀)) • u_dot
    let B := (Real.sqrt (μ₀ * G₀)) • curl_u
    (1 / 2 : ℝ) * ρ₀ * ‖u_dot‖ ^ 2 + (1 / 2 : ℝ) * G₀ * ‖curl_u‖ ^ 2 =
      (1 / 2 : ℝ) * ε₀ * ‖E‖ ^ 2 + (1 / (2 * μ₀)) * ‖B‖ ^ 2 := by
  intro E B
  have h_light : G₀ / ρ₀ = 1 / (ε₀ * μ₀) :=
    maccullagh_wave_speed_matching ρ₀ G₀ ε₀ μ₀ c c_T hρ hε hμ hc h_cT_sq h_maxwell h_shear_light
  have hμG : 0 ≤ μ₀ * G₀ := le_of_lt (mul_pos hμ hG)
  have h_norm_E : ‖E‖ ^ 2 = (μ₀ * G₀) * ‖u_dot‖ ^ 2 := by
    dsimp [E]
    rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg (Real.sqrt_nonneg _), mul_pow,
        Real.sq_sqrt hμG]
  have h_norm_B : ‖B‖ ^ 2 = (μ₀ * G₀) * ‖curl_u‖ ^ 2 := by
    dsimp [B]
    rw [norm_smul, Real.norm_of_nonneg (Real.sqrt_nonneg _), mul_pow, Real.sq_sqrt hμG]
  rw [h_norm_E, h_norm_B]
  have h_ρ_eq : ε₀ * (μ₀ * G₀) = ρ₀ := by
    have h_ne : ρ₀ ≠ 0 := ne_of_gt hρ
    have h_em : ε₀ * μ₀ ≠ 0 := ne_of_gt (mul_pos hε hμ)
    rw [div_eq_div_iff h_ne h_em] at h_light
    linarith
  have hμ_ne : μ₀ ≠ 0 := ne_of_gt hμ
  calc
    (1 / 2 : ℝ) * ρ₀ * ‖u_dot‖ ^ 2 + (1 / 2 : ℝ) * G₀ * ‖curl_u‖ ^ 2
      = (1 / 2 : ℝ) * (ε₀ * (μ₀ * G₀)) * ‖u_dot‖ ^ 2 +
          (1 / 2 : ℝ) * (μ₀ / μ₀) * G₀ * ‖curl_u‖ ^ 2 := by
          rw [h_ρ_eq, div_self hμ_ne, mul_one]
    _ = (1 / 2 : ℝ) * ε₀ * ((μ₀ * G₀) * ‖u_dot‖ ^ 2) +
          (1 / (2 * μ₀)) * ((μ₀ * G₀) * ‖curl_u‖ ^ 2) := by
          field_simp [hμ_ne]

theorem maxwell_stress_trace_identity (ε₀ : ℝ) (E : Fin 3 → ℝ) :
    let E_sq := ∑ j : Fin 3, (E j) ^ 2
    let trace_EM := ∑ i : Fin 3, ε₀ * (E i * E i - (1 / 2 : ℝ) * E_sq)
    trace_EM = - (1 / 2 : ℝ) * ε₀ * E_sq ∧
    - (1 / 3 : ℝ) * trace_EM = (1 / 6 : ℝ) * ε₀ * E_sq := by
  intro E_sq trace_EM
  have h_tr : trace_EM = - (1 / 2 : ℝ) * ε₀ * E_sq := by
    dsimp [trace_EM, E_sq]
    rw [Fin.sum_univ_three, Fin.sum_univ_three]
    ring
  refine ⟨h_tr, ?_⟩
  rw [h_tr]
  ring

end

end Tev.L01.SolenoidalC2
