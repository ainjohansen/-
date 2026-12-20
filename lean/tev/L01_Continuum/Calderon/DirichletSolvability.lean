import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.EllipticClosure
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.Alessandrini
import tev.L01_Continuum.Calderon.DivergenceKorn
import tev.L01_Continuum.Calderon.PoincareFriedrichs
import tev.L01_Continuum.Calderon.BridgeKG

/-!
# Фазы C.2a-2 и C.2b: Безусловная разрешимость Дирихле и монотонная единственность каверны

1. `dirichlet_existence_uniqueness`: БЕЗУСЛОВНОЕ (без `hdir`) существование и
   единственность слабого решения задачи Дирихле для любых `Admissible Ω K₀ G₀`.
2. `dirichlet_minimization`: вариационный принцип Дирихле на `H1 Ω`.
3. `monotone_cavity_against_uniform_vacuum`: БЕЗУСЛОВНОЕ (без `hM : MainClaim`)
   восстановление монотонно размягчённой каверны `(K₁ ≤ k₀, G₁ ≤ g₀)`
   при совпадении `DN` с однородным вакуумом `(k₀, g₀)`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators RealInnerProductSpace Topology

-- ============================================================================
-- 1. Подмодуль TestJets, линейные операции на H1 Ω и тождество gradNormSq
-- ============================================================================

private lemma coordDeriv_add_ds {f₁ f₂ : X → V} (h₁ : ContDiff ℝ (⊤ : ℕ∞) f₁)
    (h₂ : ContDiff ℝ (⊤ : ℕ∞) f₂) (i : Fin 3) :
    coordDeriv (f₁ + f₂) i = coordDeriv f₁ i + coordDeriv f₂ i := by
  ext x; dsimp [coordDeriv]
  rw [fderiv_add (h₁.differentiable (by simp)).differentiableAt
    (h₂.differentiable (by simp)).differentiableAt]
  simp

private lemma coordDeriv_smul_ds (c : ℝ) {f : X → V} (hf : ContDiff ℝ (⊤ : ℕ∞) f) (i : Fin 3) :
    coordDeriv (c • f) i = c • coordDeriv f i := by
  ext x; dsimp [coordDeriv]
  rw [fderiv_const_smul (hf.differentiable (by simp)).differentiableAt]
  simp

private lemma toLp_coordDeriv_add {Ω : Set X} {f₁ f₂ : X → V}
    (h₁ : ContDiff ℝ (⊤ : ℕ∞) f₁) (h₂ : ContDiff ℝ (⊤ : ℕ∞) f₂)
    (hd₁ : ∀ i, MemLp (coordDeriv f₁ i) 2 (volume.restrict Ω))
    (hd₂ : ∀ i, MemLp (coordDeriv f₂ i) 2 (volume.restrict Ω))
    (hd12 : ∀ i, MemLp (coordDeriv (f₁ + f₂) i) 2 (volume.restrict Ω)) (i : Fin 3) :
    (hd12 i).toLp (coordDeriv (f₁ + f₂) i) =
      (hd₁ i).toLp (coordDeriv f₁ i) + (hd₂ i).toLp (coordDeriv f₂ i) := by
  rw [← MemLp.toLp_add (hd₁ i) (hd₂ i)]
  apply Lp.ext
  filter_upwards [MemLp.coeFn_toLp (hd12 i),
    MemLp.coeFn_toLp ((hd₁ i).add (hd₂ i))] with x hx1 hx2
  rw [hx1, hx2, coordDeriv_add_ds h₁ h₂ i]

private lemma toLp_coordDeriv_smul {Ω : Set X} (c : ℝ) {f : X → V}
    (hf : ContDiff ℝ (⊤ : ℕ∞) f)
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hdc : ∀ i, MemLp (coordDeriv (c • f) i) 2 (volume.restrict Ω)) (i : Fin 3) :
    (hdc i).toLp (coordDeriv (c • f) i) = c • (hd i).toLp (coordDeriv f i) := by
  rw [← MemLp.toLp_const_smul c (hd i)]
  apply Lp.ext
  filter_upwards [MemLp.coeFn_toLp (hdc i),
    MemLp.coeFn_toLp ((hd i).const_smul c)] with x hx1 hx2
  rw [hx1, hx2, coordDeriv_smul_ds c hf i]

private def testJetsSubmodule (Ω : Set X) : Submodule ℝ (Ambient Ω) where
  carrier := TestJets Ω
  zero_mem' := testJets_zero_mem Ω
  add_mem' := by
    rintro j₁ j₂ hj₁ hj₂
    obtain ⟨f₁, hf₁, hd₁, hc₁, hcs₁, hts₁, hj11, hj12⟩ := hj₁
    obtain ⟨f₂, hf₂, hd₂, hc₂, hcs₂, hts₂, hj21, hj22⟩ := hj₂
    have hd12 : ∀ i, MemLp (coordDeriv (f₁ + f₂) i) 2 (volume.restrict Ω) := fun i => by
      rw [coordDeriv_add_ds hc₁ hc₂ i]; exact (hd₁ i).add (hd₂ i)
    refine ⟨f₁ + f₂, hf₁.add hf₂, hd12, hc₁.add hc₂, hcs₁.add hcs₂,
      (tsupport_add f₁ f₂).trans (union_subset hts₁ hts₂), ?_, ?_⟩
    · change j₁.1 + j₂.1 = (hf₁.add hf₂).toLp (f₁ + f₂)
      rw [hj11, hj21]
      exact (MemLp.toLp_add hf₁ hf₂).symm
    · funext i
      change j₁.2 i + j₂.2 i = _
      rw [hj12, hj22]
      exact (toLp_coordDeriv_add hc₁ hc₂ hd₁ hd₂ hd12 i).symm
  smul_mem' := by
    intro c a ha
    obtain ⟨f, hf, hd, hc, hcs, hts, hj1, hj2⟩ := ha
    have hdc : ∀ i, MemLp (coordDeriv (c • f) i) 2 (volume.restrict Ω) := fun i => by
      rw [coordDeriv_smul_ds c hc i]; exact (hd i).const_smul c
    refine ⟨c • f, hf.const_smul c, hdc, hc.const_smul c, ?_,
      (tsupport_smul_subset_right (fun _ => c) f).trans hts, ?_, ?_⟩
    · refine hcs.mono ?_
      intro y hy
      simp only [Function.mem_support, Pi.smul_apply] at hy ⊢
      intro h0; apply hy; simp [h0]
    · change c • a.1 = (hf.const_smul c).toLp (c • f)
      rw [hj1]
      exact (MemLp.toLp_const_smul c hf).symm
    · funext i
      change c • a.2 i = _
      rw [hj2]
      exact (toLp_coordDeriv_smul c hc hd hdc i).symm

private lemma h1_add_mem_ds {Ω : Set X} (u v : H1 Ω) : u.val + v.val ∈ closure (SmoothJets Ω) := by
  have h_add_smooth : ∀ a ∈ SmoothJets Ω, ∀ b ∈ SmoothJets Ω, a + b ∈ SmoothJets Ω := by
    rintro j₁ ⟨f₁, hf₁, hd₁, hc₁, hj11, hj12⟩ j₂ ⟨f₂, hf₂, hd₂, hc₂, hj21, hj22⟩
    have hd12 : ∀ i, MemLp (coordDeriv (f₁ + f₂) i) 2 (volume.restrict Ω) := fun i => by
      rw [coordDeriv_add_ds hc₁ hc₂ i]; exact (hd₁ i).add (hd₂ i)
    refine ⟨f₁ + f₂, hf₁.add hf₂, hd12, hc₁.add hc₂, ?_, ?_⟩
    · change j₁.1 + j₂.1 = (hf₁.add hf₂).toLp (f₁ + f₂)
      rw [hj11, hj21]
      exact (MemLp.toLp_add hf₁ hf₂).symm
    · funext i
      change j₁.2 i + j₂.2 i = _
      rw [hj12, hj22]
      exact (toLp_coordDeriv_add hc₁ hc₂ hd₁ hd₂ hd12 i).symm
  have hprod : (u.val, v.val) ∈ closure (SmoothJets Ω ×ˢ SmoothJets Ω) := by
    rw [closure_prod_eq]; exact ⟨u.2, v.2⟩
  have himg := image_closure_subset_closure_image (continuous_fst.add continuous_snd)
    (Set.mem_image_of_mem _ hprod)
  have hsub : (fun p : Ambient Ω × Ambient Ω => p.1 + p.2) '' (SmoothJets Ω ×ˢ SmoothJets Ω) ⊆
      SmoothJets Ω := by
    rintro _ ⟨⟨a, b⟩, ⟨ha, hb⟩, rfl⟩; exact h_add_smooth a ha b hb
  exact closure_mono hsub himg

private lemma h1_smul_mem_ds {Ω : Set X} (c : ℝ) (u : H1 Ω) :
    c • u.val ∈ closure (SmoothJets Ω) := by
  have h_smul_smooth : ∀ a ∈ SmoothJets Ω, c • a ∈ SmoothJets Ω := by
    rintro j ⟨f, hf, hd, hc, hj1, hj2⟩
    have hdc : ∀ i, MemLp (coordDeriv (c • f) i) 2 (volume.restrict Ω) := fun i => by
      rw [coordDeriv_smul_ds c hc i]; exact (hd i).const_smul c
    refine ⟨c • f, hf.const_smul c, hdc, hc.const_smul c, ?_, ?_⟩
    · change c • j.1 = (hf.const_smul c).toLp (c • f)
      rw [hj1]
      exact (MemLp.toLp_const_smul c hf).symm
    · funext i
      change c • j.2 i = _
      rw [hj2]
      exact (toLp_coordDeriv_smul c hc hd hdc i).symm
  have himg := image_closure_subset_closure_image (continuous_const_smul c)
    (Set.mem_image_of_mem _ u.2)
  have hsub : (fun p : Ambient Ω => c • p) '' SmoothJets Ω ⊆ SmoothJets Ω := by
    rintro _ ⟨a, ha, rfl⟩; exact h_smul_smooth a ha
  exact closure_mono hsub himg

def h1Add {Ω : Set X} (u v : H1 Ω) : H1 Ω := ⟨u.val + v.val, h1_add_mem_ds u v⟩
private def h1Smul {Ω : Set X} (c : ℝ) (u : H1 Ω) : H1 Ω := ⟨c • u.val, h1_smul_mem_ds c u⟩
def h1Sub {Ω : Set X} (u v : H1 Ω) : H1 Ω := h1Add u (h1Smul (-1) v)

private lemma h1Sub_val {Ω : Set X} (u v : H1 Ω) : (h1Sub u v).val = u.val - v.val := by
  dsimp [h1Sub, h1Add, h1Smul]
  rw [neg_one_smul, sub_eq_add_neg]

private lemma sameTrace_equiv_ds (Ω : Set X) : Equivalence (SameTrace Ω) where
  refl := sameTrace_refl Ω
  symm := by
    intro u v huv
    change u.val - v.val ∈ (testJetsSubmodule Ω).topologicalClosure at huv
    change v.val - u.val ∈ (testJetsSubmodule Ω).topologicalClosure
    rw [← neg_sub u.val v.val]
    exact (testJetsSubmodule Ω).topologicalClosure.neg_mem huv
  trans := by
    intro u v w huv hvw
    change u.val - v.val ∈ (testJetsSubmodule Ω).topologicalClosure at huv
    change v.val - w.val ∈ (testJetsSubmodule Ω).topologicalClosure at hvw
    change u.val - w.val ∈ (testJetsSubmodule Ω).topologicalClosure
    rw [show u.val - w.val = (u.val - v.val) + (v.val - w.val) by abel]
    exact (testJetsSubmodule Ω).topologicalClosure.add_mem huv hvw

lemma trace_eq_iff_zero_trace {Ω : Set X} (u v : H1 Ω) :
    trace Ω u = trace Ω v ↔ HasZeroTrace Ω (h1Sub u v) := by
  dsimp [trace, HasZeroTrace]
  rw [h1Sub_val]
  constructor
  · intro h; exact (sameTrace_equiv_ds Ω).eqvGen_iff.mp (Quot.eqvGen_exact h)
  · intro h; exact Quot.sound h

private lemma gradNormSq_eq_sum_norm_sq (Ω : Set X) (u : H1 Ω) :
    gradNormSq Ω u = ∑ i : Fin 3, ‖u.val.2 i‖ ^ 2 := by
  dsimp [gradNormSq]
  have hInt : ∀ i : Fin 3,
      Integrable (fun x => ∑ k : Fin 3, (u.val.2 i x) k * (u.val.2 i x) k)
        (volume.restrict Ω) := fun i =>
    integrable_finsetSum _ fun k _ =>
      (memLp_component Ω u i k).integrable_mul (memLp_component Ω u i k)
  rw [integral_finsetSum _ fun i _ => hInt i]
  apply Finset.sum_congr rfl; intro i _
  rw [← integral_norm_sq_eq_norm_sq (u.val.2 i)]
  apply integral_congr_ae
  filter_upwards with x
  rw [EuclideanSpace.norm_sq_eq]
  simp_rw [Real.norm_eq_abs, sq_abs, pow_two]

-- ============================================================================
-- 2. Свойства билинейной формы `energy` на `H1 Ω`
-- ============================================================================

lemma energy_symm_ds (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω) :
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

private lemma energy_add_right_ds (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (u a b : H1 Ω) :
    energy Ω K0 G0 u (h1Add a b) = energy Ω K0 G0 u a + energy Ω K0 G0 u b := by
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω hKG
  have hIa := integrable_energyIntegrand Ω hΩ K0 G0 hKc hGc u a
  have hIb := integrable_energyIntegrand Ω hΩ K0 G0 hKc hGc u b
  rw [energy_eq_integral, energy_eq_integral, energy_eq_integral, ← integral_add hIa hIb]
  apply integral_congr_ae
  have hae : ∀ i : Fin 3,
      (fun x => ((h1Add a b).val.2 i x)) =ᵐ[volume.restrict Ω]
      fun x => a.val.2 i x + b.val.2 i x := fun i =>
    Lp.coeFn_add (a.val.2 i) (b.val.2 i)
  filter_upwards [ae_all_iff.mpr hae] with x hx
  have hdiv : div Ω (h1Add a b) x = div Ω a x + div Ω b x := by
    dsimp [div]
    rw [show (∑ i, ((h1Add a b).val.2 i x) i) = ∑ i, (a.val.2 i x + b.val.2 i x) i from
      Finset.sum_congr rfl fun i _ => congrArg (fun z : V => z i) (hx i)]
    simp [Finset.sum_add_distrib]
  have hstr : ∀ i j, strain Ω (h1Add a b) x i j = strain Ω a x i j + strain Ω b x i j := by
    intro i j; dsimp [strain]
    rw [congrArg (fun z : V => z i) (hx j), congrArg (fun z : V => z j) (hx i)]
    simp; ring
  dsimp [energyIntegrand]
  rw [hdiv]
  have hsum : (∑ i, ∑ j, strain Ω u x i j * strain Ω (h1Add a b) x i j) =
      (∑ i, ∑ j, strain Ω u x i j * strain Ω a x i j) +
      (∑ i, ∑ j, strain Ω u x i j * strain Ω b x i j) := by
    simp_rw [hstr, mul_add, Finset.sum_add_distrib]
  rw [hsum]; ring

private lemma energy_smul_right_ds (Ω : Set X) (K0 G0 : X → ℝ) (c : ℝ) (u a : H1 Ω) :
    energy Ω K0 G0 u (h1Smul c a) = c * energy Ω K0 G0 u a := by
  rw [energy_eq_integral, energy_eq_integral, ← integral_const_mul]
  apply integral_congr_ae
  have hae : ∀ i : Fin 3,
      (fun x => ((h1Smul c a).val.2 i x)) =ᵐ[volume.restrict Ω]
      fun x => c • a.val.2 i x := fun i =>
    Lp.coeFn_smul c (a.val.2 i)
  filter_upwards [ae_all_iff.mpr hae] with x hx
  have hdiv : div Ω (h1Smul c a) x = c * div Ω a x := by
    dsimp [div]
    rw [show (∑ i, ((h1Smul c a).val.2 i x) i) = ∑ i, (c • a.val.2 i x) i from
      Finset.sum_congr rfl fun i _ => congrArg (fun z : V => z i) (hx i)]
    simp [Finset.mul_sum]
  have hstr : ∀ i j, strain Ω (h1Smul c a) x i j = c * strain Ω a x i j := by
    intro i j; dsimp [strain]
    rw [congrArg (fun z : V => z i) (hx j), congrArg (fun z : V => z j) (hx i)]
    simp; ring
  dsimp [energyIntegrand]
  rw [hdiv]
  have hsum : (∑ i, ∑ j, strain Ω u x i j * strain Ω (h1Smul c a) x i j) =
      c * (∑ i, ∑ j, strain Ω u x i j * strain Ω a x i j) := by
    simp_rw [hstr, show ∀ (p q : ℝ), p * (c * q) = c * (p * q) from fun p q => by ring,
      ← Finset.mul_sum]
  rw [hsum]; ring

lemma energy_sub_right_ds (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (u a b : H1 Ω) :
    energy Ω K0 G0 u (h1Sub a b) = energy Ω K0 G0 u a - energy Ω K0 G0 u b := by
  dsimp [h1Sub]
  rw [energy_add_right_ds Ω hΩ K0 G0 hKG, energy_smul_right_ds]
  ring

private lemma energy_nonneg_ds (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (u : H1 Ω) :
    0 ≤ energy Ω K0 G0 u u := by
  dsimp [energy]
  apply integral_nonneg_of_ae
  filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
  obtain ⟨hGx, hKx⟩ := hKG.2.2 x (subset_closure hx)
  have hdev := deviatoric_sq_nonneg (fun i j => strain Ω u x i j)
  have hdiv : div Ω u x = ∑ i, strain Ω u x i i := div_eq_sum_strain Ω u x
  have h_id' : (K0 x - 2 * G0 x / 3) * div Ω u x * div Ω u x +
      2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j =
      K0 x * (div Ω u x) ^ 2 +
      2 * G0 x * (∑ i, ∑ j, (strain Ω u x i j) ^ 2 - (∑ i, strain Ω u x i i) ^ 2 / 3) := by
    rw [← hdiv]
    simp_rw [← pow_two]
    ring
  change 0 ≤ (K0 x - 2 * G0 x / 3) * div Ω u x * div Ω u x +
      2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω u x i j
  rw [h_id']
  have h1 : 0 ≤ K0 x * (div Ω u x) ^ 2 := mul_nonneg (le_of_lt hKx) (sq_nonneg _)
  have h2 : 0 ≤ 2 * G0 x * (∑ i, ∑ j, (strain Ω u x i j) ^ 2 - (∑ i, strain Ω u x i i) ^ 2 / 3) :=
    mul_nonneg (by linarith) hdev
  linarith

-- ============================================================================
-- 3. Гильбертово пространство `H1Hilb Ω` и замкнутое подпространство `H0Hilb Ω`
-- ============================================================================

abbrev H1Hilb (Ω : Set X) := PiLp 2 (fun _ : Fin 4 => Lp V 2 (volume.restrict Ω))

private def toH1HilbLin (Ω : Set X) : Ambient Ω →ₗ[ℝ] H1Hilb Ω where
  toFun j := WithLp.toLp 2 (Fin.cons j.1 j.2)
  map_add' a b := by
    ext k; refine Fin.cases ?_ ?_ k <;> simp [Fin.cons_zero, Fin.cons_succ]
  map_smul' c a := by
    ext k; refine Fin.cases ?_ ?_ k <;> simp [Fin.cons_zero, Fin.cons_succ]

private def fromH1HilbLin (Ω : Set X) : H1Hilb Ω →ₗ[ℝ] Ambient Ω where
  toFun v := (v.ofLp 0, fun i : Fin 3 => v.ofLp i.succ)
  map_add' a b := by ext <;> simp
  map_smul' c a := by ext <;> simp

private def toH1HilbEquiv (Ω : Set X) : Ambient Ω ≃ₗ[ℝ] H1Hilb Ω where
  toLinearMap := toH1HilbLin Ω
  invFun := fromH1HilbLin Ω
  left_inv j := by
    ext
    · rfl
    · simp [toH1HilbLin, fromH1HilbLin, Fin.cons_succ]
  right_inv v := by
    ext k; refine Fin.cases ?_ ?_ k <;> simp [toH1HilbLin, fromH1HilbLin, Fin.cons_zero, Fin.cons_succ]

private lemma toH1Hilb_norm_sq (Ω : Set X) (j : Ambient Ω) :
    ‖toH1HilbLin Ω j‖ ^ 2 = ‖j.1‖ ^ 2 + ∑ i : Fin 3, ‖j.2 i‖ ^ 2 := by
  rw [PiLp.norm_sq_eq_of_L2]
  dsimp [toH1HilbLin]
  rw [Fin.sum_univ_succ]
  simp [Fin.cons_zero, Fin.cons_succ]

private def toH1HilbCLM (Ω : Set X) : Ambient Ω →L[ℝ] H1Hilb Ω :=
  (toH1HilbLin Ω).mkContinuous 2 fun j => by
    have h_sq : ‖toH1HilbLin Ω j‖ ^ 2 ≤ (2 * ‖j‖) ^ 2 := by
      rw [toH1Hilb_norm_sq]
      have h1 : ‖j.1‖ ≤ ‖j‖ := norm_fst_le j
      have h2 : ∀ i : Fin 3, ‖j.2 i‖ ≤ ‖j‖ := fun i =>
        (norm_le_pi_norm j.2 i).trans (norm_snd_le j)
      have hs1 : ‖j.1‖ ^ 2 ≤ ‖j‖ ^ 2 := by nlinarith [norm_nonneg j.1, norm_nonneg j]
      have hs2 : ∑ i : Fin 3, ‖j.2 i‖ ^ 2 ≤ 3 * ‖j‖ ^ 2 := by
        have h_le : ∀ i : Fin 3, ‖j.2 i‖ ^ 2 ≤ ‖j‖ ^ 2 := fun i => by
          nlinarith [norm_nonneg (j.2 i), norm_nonneg j, h2 i]
        calc ∑ i : Fin 3, ‖j.2 i‖ ^ 2 ≤ ∑ _i : Fin 3, ‖j‖ ^ 2 := Finset.sum_le_sum fun i _ => h_le i
          _ = 3 * ‖j‖ ^ 2 := by simp
      linarith
    have h_nn : 0 ≤ 2 * ‖j‖ := mul_nonneg (by norm_num) (norm_nonneg j)
    nlinarith [norm_nonneg (toH1HilbLin Ω j)]

private def fromH1HilbCLM (Ω : Set X) : H1Hilb Ω →L[ℝ] Ambient Ω :=
  (fromH1HilbLin Ω).mkContinuous 1 fun v => by
    rw [one_mul]
    have h_le : ∀ k : Fin 4, ‖v.ofLp k‖ ≤ ‖v‖ := fun k => by
      have hsq : ‖v.ofLp k‖ ^ 2 ≤ ‖v‖ ^ 2 := by
        rw [PiLp.norm_sq_eq_of_L2]
        exact Finset.single_le_sum (fun m _ => sq_nonneg (‖v.ofLp m‖)) (Finset.mem_univ k)
      nlinarith [norm_nonneg (v.ofLp k), norm_nonneg v]
    rw [Prod.norm_def, max_le_iff]
    refine ⟨h_le 0, ?_⟩
    exact (pi_norm_le_iff_of_nonneg (norm_nonneg v)).mpr fun i => h_le i.succ

private def toH1HilbL (Ω : Set X) : Ambient Ω ≃L[ℝ] H1Hilb Ω where
  toLinearEquiv := toH1HilbEquiv Ω
  continuous_toFun := (toH1HilbCLM Ω).continuous
  continuous_invFun := (fromH1HilbCLM Ω).continuous

private def H0Hilb (Ω : Set X) : Submodule ℝ (H1Hilb Ω) :=
  ((testJetsSubmodule Ω).map (toH1HilbL Ω).toLinearMap).topologicalClosure

private instance (Ω : Set X) : CompleteSpace ↥(H0Hilb Ω) :=
  (Submodule.isClosed_topologicalClosure _).completeSpace_coe

private lemma fromH1Hilb_mem_H0 {Ω : Set X} (v : ↥(H0Hilb Ω)) :
    (toH1HilbL Ω).symm v.1 ∈ closure (TestJets Ω) := by
  have h_cl := (toH1HilbL Ω).toHomeomorph.image_closure (TestJets Ω)
  have hv : v.1 ∈ closure ((toH1HilbL Ω) '' TestJets Ω) := by
    have h_im : ((toH1HilbL Ω) '' TestJets Ω) =
        (((testJetsSubmodule Ω).map (toH1HilbL Ω).toLinearMap) : Set (H1Hilb Ω)) := by
      ext y; simp [testJetsSubmodule]
    rw [h_im]; exact v.2
  have h_cl' : ((toH1HilbL Ω) '' closure (TestJets Ω)) =
      closure ((toH1HilbL Ω) '' TestJets Ω) := by simpa using h_cl
  rw [← h_cl'] at hv
  obtain ⟨j, hj, hjy⟩ := hv
  rw [← hjy, (toH1HilbL Ω).symm_apply_apply]
  exact hj

private lemma toH1Hilb_mem_H0 {Ω : Set X} {j : Ambient Ω} (hj : j ∈ closure (TestJets Ω)) :
    toH1HilbL Ω j ∈ H0Hilb Ω := by
  have h_cl := (toH1HilbL Ω).toHomeomorph.image_closure (TestJets Ω)
  have h_cl := (toH1HilbL Ω).toHomeomorph.image_closure (TestJets Ω)
  have h_cl' : ((toH1HilbL Ω) '' closure (TestJets Ω)) =
      closure ((toH1HilbL Ω) '' TestJets Ω) := by simpa using h_cl
  have h_im : (((testJetsSubmodule Ω).map (toH1HilbL Ω).toLinearMap) : Set (H1Hilb Ω)) =
      (toH1HilbL Ω) '' TestJets Ω := by
    ext y; simp [testJetsSubmodule]
  change toH1HilbL Ω j ∈ ((testJetsSubmodule Ω).map (toH1HilbL Ω).toLinearMap).topologicalClosure
  rw [← SetLike.mem_coe, Submodule.topologicalClosure_coe, h_im, ← h_cl']
  exact Set.mem_image_of_mem _ hj

private def h0ToH1 {Ω : Set X} (v : ↥(H0Hilb Ω)) : H1 Ω :=
  ⟨(toH1HilbL Ω).symm v.1, closure_mono (testJets_subset_smoothJets Ω) (fromH1Hilb_mem_H0 v)⟩

private lemma h0ToH1_zero_trace {Ω : Set X} (v : ↥(H0Hilb Ω)) :
    HasZeroTrace Ω (h0ToH1 v) :=
  fromH1Hilb_mem_H0 v

private lemma h0ToH1_add {Ω : Set X} (u v : ↥(H0Hilb Ω)) :
    (h0ToH1 (u + v)).val = (h1Add (h0ToH1 u) (h0ToH1 v)).val := by
  dsimp [h0ToH1, h1Add]
  exact map_add (toH1HilbL Ω).symm u.1 v.1

private lemma h0ToH1_smul {Ω : Set X} (c : ℝ) (u : ↥(H0Hilb Ω)) :
    (h0ToH1 (c • u)).val = (h1Smul c (h0ToH1 u)).val := by
  dsimp [h0ToH1, h1Smul]
  exact map_smul (toH1HilbL Ω).symm c u.1

-- ============================================================================
-- 4. Ограниченность и коэрцитивность упругой билинейной формы `B_elast`
-- ============================================================================

private lemma divNormSq_le_three_gradNormSq (Ω : Set X) (u : H1 Ω) :
    divNormSq Ω u ≤ 3 * gradNormSq Ω u := by
  rw [divNormSq, gradNormSq, ← integral_const_mul]
  apply integral_mono_ae ((integrable_div_mul_div Ω u u).congr (by filter_upwards with x; ring))
    ((integrable_grad_sq Ω u).const_mul 3)
  filter_upwards with x
  have hpt : (∑ i : Fin 3, (u.val.2 i x) i) ^ 2 ≤
      3 * ∑ i : Fin 3, (u.val.2 i x) i * (u.val.2 i x) i := by
    simp only [Fin.sum_univ_three]
    nlinarith [sq_nonneg ((u.val.2 0 x) 0 - (u.val.2 1 x) 1),
      sq_nonneg ((u.val.2 1 x) 1 - (u.val.2 2 x) 2),
      sq_nonneg ((u.val.2 2 x) 2 - (u.val.2 0 x) 0)]
  have h_diag : ∑ i : Fin 3, (u.val.2 i x) i * (u.val.2 i x) i ≤
      ∑ i : Fin 3, ∑ k : Fin 3, (u.val.2 i x) k * (u.val.2 i x) k :=
    Finset.sum_le_sum fun i _ =>
      Finset.single_le_sum (fun k _ => mul_self_nonneg ((u.val.2 i x) k)) (Finset.mem_univ i)
  dsimp [div]
  linarith

private lemma energy_abs_le_quad (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) :
    ∃ C_b > 0, ∀ u v : H1 Ω,
      |energy Ω K0 G0 u v| ≤ C_b * (gradNormSq Ω u + gradNormSq Ω v) := by
  obtain ⟨M, hM⟩ := exists_bound_of_admissible Ω hΩ hKG
  have hM_nn : 0 ≤ M := by
    obtain ⟨x₀, hx₀⟩ := hΩ.2.1.nonempty
    exact le_trans (abs_nonneg _) (hM x₀ hx₀).1
  refine ⟨7 * M + 1, by linarith, fun u v => ?_⟩
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω hKG
  have hI := integrable_energyIntegrand Ω hΩ K0 G0 hKc hGc u v
  have h_bound_int : Integrable
      (fun x => (2 * M) * ((div Ω u x) ^ 2 + (div Ω v x) ^ 2) +
        M * (∑ i, ∑ j, (strain Ω u x i j) ^ 2 + ∑ i, ∑ j, (strain Ω v x i j) ^ 2))
      (volume.restrict Ω) := by
    have hd1 : Integrable (fun x => (div Ω u x) ^ 2) (volume.restrict Ω) :=
      (integrable_div_mul_div Ω u u).congr (by filter_upwards with x; ring)
    have hd2 : Integrable (fun x => (div Ω v x) ^ 2) (volume.restrict Ω) :=
      (integrable_div_mul_div Ω v v).congr (by filter_upwards with x; ring)
    exact ((hd1.add hd2).const_mul _).add
      (((integrable_strain_sq Ω u).add (integrable_strain_sq Ω v)).const_mul _)
  have h_pt : ∀ᵐ x ∂(volume.restrict Ω),
      ‖energyIntegrand Ω K0 G0 u v x‖ ≤
      (2 * M) * ((div Ω u x) ^ 2 + (div Ω v x) ^ 2) +
      M * (∑ i, ∑ j, (strain Ω u x i j) ^ 2 + ∑ i, ∑ j, (strain Ω v x i j) ^ 2) := by
    filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
    obtain ⟨hKx, hGx⟩ := hM x hx
    rw [Real.norm_eq_abs]
    dsimp [energyIntegrand]
    have h_lam : |K0 x - 2 * G0 x / 3| ≤ 2 * M := by
      have := abs_sub_le (K0 x) 0 (2 * G0 x / 3)
      rw [sub_zero, zero_sub, abs_neg, abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
          abs_of_pos (by norm_num : (0 : ℝ) < 3)] at this
      linarith
    have h_d : |div Ω u x * div Ω v x| ≤ ((div Ω u x) ^ 2 + (div Ω v x) ^ 2) / 2 := by
      rw [abs_mul]; nlinarith [sq_nonneg (|div Ω u x| - |div Ω v x|), sq_abs (div Ω u x), sq_abs (div Ω v x)]
    have h_s : |∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j| ≤
        (∑ i, ∑ j, (strain Ω u x i j) ^ 2 + ∑ i, ∑ j, (strain Ω v x i j) ^ 2) / 2 := by
      have h_le : |∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j| ≤
          ∑ i, ∑ j, |strain Ω u x i j * strain Ω v x i j| :=
        (Finset.abs_sum_le_sum_abs _ _).trans
          (Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _)
      have h_each : ∀ i j, |strain Ω u x i j * strain Ω v x i j| ≤
          ((strain Ω u x i j) ^ 2 + (strain Ω v x i j) ^ 2) / 2 := fun i j => by
        rw [abs_mul]; nlinarith [sq_nonneg (|strain Ω u x i j| - |strain Ω v x i j|),
          sq_abs (strain Ω u x i j), sq_abs (strain Ω v x i j)]
      have h_sum_le := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) =>
        Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => h_each i j
      have h_alg : (∑ i : Fin 3, ∑ j : Fin 3, ((strain Ω u x i j) ^ 2 + (strain Ω v x i j) ^ 2) / 2) =
          (∑ i, ∑ j, (strain Ω u x i j) ^ 2 + ∑ i, ∑ j, (strain Ω v x i j) ^ 2) / 2 := by
        simp only [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_add_distrib]
      linarith
    have h_tri := abs_add_le ((K0 x - 2 * G0 x / 3) * div Ω u x * div Ω v x)
      (2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j)
    have h_p1 : |(K0 x - 2 * G0 x / 3) * div Ω u x * div Ω v x| ≤
        (2 * M) * ((div Ω u x) ^ 2 + (div Ω v x) ^ 2) := by
      rw [mul_assoc, abs_mul]
      have : |K0 x - 2 * G0 x / 3| * |div Ω u x * div Ω v x| ≤
          (2 * M) * (((div Ω u x) ^ 2 + (div Ω v x) ^ 2) / 2) :=
        mul_le_mul h_lam h_d (abs_nonneg _) (by linarith)
      nlinarith [sq_nonneg (div Ω u x), sq_nonneg (div Ω v x)]
    have h_p2 : |2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j| ≤
        M * (∑ i, ∑ j, (strain Ω u x i j) ^ 2 + ∑ i, ∑ j, (strain Ω v x i j) ^ 2) := by
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      have h2G : 2 * |G0 x| ≤ 2 * M := by linarith
      have := mul_le_mul h2G h_s (abs_nonneg _) (by linarith)
      linarith
    linarith
  have h_norm := (norm_integral_le_integral_norm _).trans (integral_mono_ae hI.norm h_bound_int h_pt)
  rw [Real.norm_eq_abs, ← energy_eq_integral] at h_norm
  have hd1 : Integrable (fun x => (div Ω u x) ^ 2) (volume.restrict Ω) :=
    (integrable_div_mul_div Ω u u).congr (by filter_upwards with x; ring)
  have hd2 : Integrable (fun x => (div Ω v x) ^ 2) (volume.restrict Ω) :=
    (integrable_div_mul_div Ω v v).congr (by filter_upwards with x; ring)
  have hs1 := integrable_strain_sq Ω u
  have hs2 := integrable_strain_sq Ω v
  rw [show (∫ x in Ω, (2 * M) * (div Ω u x ^ 2 + div Ω v x ^ 2) +
        M * (∑ i, ∑ j, strain Ω u x i j ^ 2 + ∑ i, ∑ j, strain Ω v x i j ^ 2))
      = ∫ x in Ω, (2 * M) * ((fun x => div Ω u x ^ 2) + fun x => div Ω v x ^ 2) x +
        M * ((fun x => ∑ i, ∑ j, strain Ω u x i j ^ 2) + fun x => ∑ i, ∑ j, strain Ω v x i j ^ 2) x
      from rfl] at h_norm
  rw [integral_add ((hd1.add hd2).const_mul _) ((hs1.add hs2).const_mul _),
      integral_const_mul, integral_const_mul] at h_norm
  simp only [Pi.add_apply] at h_norm
  rw [integral_add hd1 hd2, integral_add hs1 hs2] at h_norm
  have hdu := divNormSq_le_three_gradNormSq Ω u
  have hdv := divNormSq_le_three_gradNormSq Ω v
  have hsu := strainNormSq_le_gradNormSq Ω u
  have hsv := strainNormSq_le_gradNormSq Ω v
  have hgu : 0 ≤ gradNormSq Ω u := integral_nonneg fun x =>
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k _ => mul_self_nonneg _
  have hgv : 0 ≤ gradNormSq Ω v := integral_nonneg fun x =>
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k _ => mul_self_nonneg _
  change |energy Ω K0 G0 u v| ≤ (7 * M + 1) * (gradNormSq Ω u + gradNormSq Ω v)
  have h1 : (2 * M) * (divNormSq Ω u + divNormSq Ω v) ≤
      2 * M * (3 * gradNormSq Ω u + 3 * gradNormSq Ω v) := by
    apply mul_le_mul_of_nonneg_left _ (by linarith)
    linarith
  have h2 : M * (strainNormSq Ω u + strainNormSq Ω v) ≤
      M * (gradNormSq Ω u + gradNormSq Ω v) := by
    apply mul_le_mul_of_nonneg_left _ hM_nn
    linarith
  have h3 : 2 * M * (3 * gradNormSq Ω u + 3 * gradNormSq Ω v) +
      M * (gradNormSq Ω u + gradNormSq Ω v) ≤
      (7 * M + 1) * (gradNormSq Ω u + gradNormSq Ω v) := by
    nlinarith [hgu, hgv, hM_nn]
  change |energy Ω K0 G0 u v| ≤ (2 * M) * (divNormSq Ω u + divNormSq Ω v) +
    M * (strainNormSq Ω u + strainNormSq Ω v) at h_norm
  linarith

private lemma energy_congr_val {Ω : Set X} (K0 G0 : X → ℝ) {u₁ u₂ v₁ v₂ : H1 Ω}
    (hu : u₁.val = u₂.val) (hv : v₁.val = v₂.val) :
    energy Ω K0 G0 u₁ v₁ = energy Ω K0 G0 u₂ v₂ := by
  have hu' : u₁ = u₂ := Subtype.ext hu
  have hv' : v₁ = v₂ := Subtype.ext hv
  rw [hu', hv']

private lemma gradNormSq_le_H1Hilb_norm_sq {Ω : Set X} (v : ↥(H0Hilb Ω)) :
    gradNormSq Ω (h0ToH1 v) ≤ ‖v‖ ^ 2 := by
  rw [gradNormSq_eq_sum_norm_sq]
  have hv_norm : ‖v‖ = ‖v.1‖ := rfl
  have h_eq : v.1 = toH1HilbLin Ω (h0ToH1 v).val := by
    dsimp [h0ToH1]
    exact ((toH1HilbL Ω).apply_symm_apply v.1).symm
  rw [hv_norm, h_eq, toH1Hilb_norm_sq]
  linarith [sq_nonneg ‖(h0ToH1 v).val.1‖]

private def makeEnergyBilin (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) : ↥(H0Hilb Ω) →L[ℝ] ↥(H0Hilb Ω) →L[ℝ] ℝ := by
  classical
  let B₀ : ↥(H0Hilb Ω) →ₗ[ℝ] ↥(H0Hilb Ω) →ₗ[ℝ] ℝ :=
    { toFun := fun u =>
        { toFun := fun v => energy Ω K0 G0 (h0ToH1 u) (h0ToH1 v)
          map_add' := fun a b => by
            rw [energy_congr_val K0 G0 rfl (h0ToH1_add a b)]
            exact energy_add_right_ds Ω hΩ K0 G0 hKG _ _ _
          map_smul' := fun c a => by
            rw [energy_congr_val K0 G0 rfl (h0ToH1_smul c a)]
            exact energy_smul_right_ds Ω K0 G0 c _ _ }
      map_add' := fun a b => by
        ext v; dsimp
        rw [energy_symm_ds, energy_congr_val K0 G0 rfl (h0ToH1_add a b),
            energy_add_right_ds Ω hΩ K0 G0 hKG, energy_symm_ds Ω K0 G0 (h0ToH1 v),
            energy_symm_ds Ω K0 G0 (h0ToH1 v)]
      map_smul' := fun c a => by
        ext v; dsimp
        rw [energy_symm_ds, energy_congr_val K0 G0 rfl (h0ToH1_smul c a),
            energy_smul_right_ds, energy_symm_ds] }
  let p_b := energy_abs_le_quad Ω hΩ K0 G0 hKG
  let C_b : ℝ := Classical.choose p_b
  have hCb_pos : 0 < C_b := (Classical.choose_spec p_b).1
  have h_quad : ∀ u v : H1 Ω, |energy Ω K0 G0 u v| ≤
      C_b * (gradNormSq Ω u + gradNormSq Ω v) := (Classical.choose_spec p_b).2
  refine B₀.mkContinuous₂ (2 * C_b) fun u v => ?_
  have h_unit : ∀ a b : ↥(H0Hilb Ω), |B₀ a b| ≤ C_b * (‖a‖ ^ 2 + ‖b‖ ^ 2) := fun a b => by
    have h1 := h_quad (h0ToH1 a) (h0ToH1 b)
    have h2 := gradNormSq_le_H1Hilb_norm_sq a
    have h3 := gradNormSq_le_H1Hilb_norm_sq b
    exact h1.trans (mul_le_mul_of_nonneg_left (add_le_add h2 h3) (le_of_lt hCb_pos))
  by_cases hu : ‖u‖ = 0
  · have hu0 : u = 0 := norm_eq_zero.mp hu
    subst hu0; simp
  · by_cases hv : ‖v‖ = 0
    · have hv0 : v = 0 := norm_eq_zero.mp hv
      subst hv0; simp
    · have hu_pos : 0 < ‖u‖ := lt_of_le_of_ne (norm_nonneg u) (Ne.symm hu)
      have hv_pos : 0 < ‖v‖ := lt_of_le_of_ne (norm_nonneg v) (Ne.symm hv)
      let u' : ↥(H0Hilb Ω) := (‖u‖⁻¹) • u
      let v' : ↥(H0Hilb Ω) := (‖v‖⁻¹) • v
      have hu'_n : ‖u'‖ = 1 := by
        dsimp [u']
        rw [norm_smul, norm_inv, norm_norm]
        exact inv_mul_cancel₀ (fun h => hu (by simpa using h))
      have hv'_n : ‖v'‖ = 1 := by
        dsimp [v']
        rw [norm_smul, norm_inv, norm_norm]
        exact inv_mul_cancel₀ (fun h => hv (show ‖v‖ = 0 from h))
      have h_bil : B₀ u v = (‖u‖ * ‖v‖) * B₀ u' v' := by
        have h_u : u = ‖u‖ • u' := by
          dsimp [u']; rw [smul_smul]
          change u = (‖u‖ * ‖u‖⁻¹) • u
          rw [mul_inv_cancel₀ hu, one_smul]
        have h_v : v = ‖v‖ • v' := by
          dsimp [v']; rw [smul_smul]
          change v = (‖v‖ * ‖v‖⁻¹) • v
          rw [mul_inv_cancel₀ hv, one_smul]
        conv_lhs => rw [h_u, h_v]
        simp [map_smul, LinearMap.smul_apply]; ring
      rw [h_bil, Real.norm_eq_abs, abs_mul, abs_of_pos (mul_pos hu_pos hv_pos)]
      have h_b1 := h_unit u' v'
      rw [hu'_n, hv'_n] at h_b1
      have hnn : (0:ℝ) ≤ ‖u‖ * ‖v‖ := mul_nonneg (norm_nonneg _) (norm_nonneg _)
      nlinarith [h_b1, hnn]

private lemma energyBilin_coercive (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) :
    IsCoercive (makeEnergyBilin Ω hΩ K0 G0 hKG) := by
  have h_comp : IsCompact (closure Ω) := hΩ.2.2.1.isCompact_closure
  have h_ne : (closure Ω).Nonempty := hΩ.2.1.nonempty.mono subset_closure
  obtain ⟨hKc, hGc⟩ := continuousOn_of_admissible Ω hKG
  obtain ⟨xK, hxK_mem, hxK_min⟩ := h_comp.exists_isMinOn h_ne hKc
  obtain ⟨xG, hxG_mem, hxG_min⟩ := h_comp.exists_isMinOn h_ne hGc
  have hk_pos : 0 < K0 xK := (hKG.2.2 xK hxK_mem).2
  have hg_pos : 0 < G0 xG := (hKG.2.2 xG hxG_mem).1
  obtain ⟨c_grad, hc_pos, hc_grad⟩ :=
    energy_coercive_grad Ω hΩ K0 G0 hKG (K0 xK) (G0 xG) hk_pos hg_pos
      (fun x hx => hxK_min hx) (fun x hx => hxG_min hx)
  obtain ⟨C_PF, hCPF_pos, h_pf⟩ := poincare_friedrichs Ω hΩ
  refine ⟨c_grad / (C_PF + 1), div_pos hc_pos (by linarith), fun u => ?_⟩
  have hu_zt : HasZeroTrace Ω (h0ToH1 u) := h0ToH1_zero_trace u
  have h_norm_eq : ‖u‖ ^ 2 = ‖(h0ToH1 u).val.1‖ ^ 2 + gradNormSq Ω (h0ToH1 u) := by
    rw [gradNormSq_eq_sum_norm_sq]
    have h1 : ‖u‖ = ‖u.1‖ := rfl
    have h2 : u.1 = toH1HilbLin Ω (h0ToH1 u).val := ((toH1HilbL Ω).apply_symm_apply u.1).symm
    rw [h1, h2, toH1Hilb_norm_sq]
  have h_pf_u := h_pf (h0ToH1 u) hu_zt
  have h_grad_u := hc_grad (h0ToH1 u) hu_zt
  have h_le_grad : ‖u‖ ^ 2 ≤ (C_PF + 1) * gradNormSq Ω (h0ToH1 u) := by
    rw [h_norm_eq]; linarith
  have h_div : c_grad / (C_PF + 1) * ‖u‖ ^ 2 ≤ energy Ω K0 G0 (h0ToH1 u) (h0ToH1 u) := by
    have h1 : (c_grad / (C_PF + 1)) * ‖u‖ ^ 2 ≤
        (c_grad / (C_PF + 1)) * ((C_PF + 1) * gradNormSq Ω (h0ToH1 u)) :=
      mul_le_mul_of_nonneg_left h_le_grad (div_nonneg (le_of_lt hc_pos) (by linarith))
    have h_eq : (c_grad / (C_PF + 1)) * ((C_PF + 1) * gradNormSq Ω (h0ToH1 u)) =
        c_grad * gradNormSq Ω (h0ToH1 u) := by
      have hne : C_PF + 1 ≠ 0 := by linarith
      field_simp [hne]
    linarith
  have h_apply : makeEnergyBilin Ω hΩ K0 G0 hKG u u =
      energy Ω K0 G0 (h0ToH1 u) (h0ToH1 u) := rfl
  rw [h_apply]
  have h_mul : c_grad / (C_PF + 1) * ‖u‖ * ‖u‖ = c_grad / (C_PF + 1) * ‖u‖ ^ 2 := by ring
  rw [h_mul]
  exact h_div

-- ============================================================================
-- 5. БЕЗУСЛОВНАЯ теорема существования и единственности решения Дирихле
-- ============================================================================

/-- [КЛАСС I] Безусловное (без `hdir`) существование и единственность слабого решения Дирихле. -/
theorem dirichlet_existence_uniqueness (Ω : Set X) (hΩ : Domain Ω)
    (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0) (f : BoundaryData Ω) :
    ∃! u : H1 Ω, trace Ω u = f ∧ WeakSolution Ω K0 G0 u := by
  let B := makeEnergyBilin Ω hΩ K0 G0 hKG
  have hB := energyBilin_coercive Ω hΩ K0 G0 hKG
  let g : H1 Ω := f.out
  have hg_tr : trace Ω g = f := Quot.out_eq f
  obtain ⟨C_b, hCb_pos, h_quad⟩ := energy_abs_le_quad Ω hΩ K0 G0 hKG
  let L_lin : ↥(H0Hilb Ω) →ₗ[ℝ] ℝ :=
    { toFun := fun v => - energy Ω K0 G0 g (h0ToH1 v)
      map_add' := fun a b => by
        rw [energy_congr_val K0 G0 rfl (h0ToH1_add a b),
            energy_add_right_ds Ω hΩ K0 G0 hKG]; ring
      map_smul' := fun c a => by
        rw [energy_congr_val K0 G0 rfl (h0ToH1_smul c a),
            energy_smul_right_ds]
        simp only [RingHom.id_apply, smul_eq_mul]
        ring }
  let C_g : ℝ := C_b * (gradNormSq Ω g + 1)
  have hCg_pos : 0 < C_g := by
    have hg_nn : 0 ≤ gradNormSq Ω g := integral_nonneg fun x =>
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k _ => mul_self_nonneg _
    exact mul_pos hCb_pos (by linarith)
  have hL_bd : ∀ v : ↥(H0Hilb Ω), ‖L_lin v‖ ≤ C_g * ‖v‖ := fun v => by
    rw [Real.norm_eq_abs]; dsimp [L_lin]; rw [abs_neg]
    by_cases hv : ‖v‖ = 0
    · have hv0 : v = 0 := norm_eq_zero.mp hv
      subst hv0
      have he0 : energy Ω K0 G0 g (h0ToH1 (0 : ↥(H0Hilb Ω))) = 0 := by
        have h := energy_smul_right_ds Ω K0 G0 0 g (h0ToH1 0)
        rw [show h1Smul 0 (h0ToH1 0) = h0ToH1 (0 : ↥(H0Hilb Ω)) from
          Subtype.ext (by dsimp [h1Smul, h0ToH1]; simp)] at h
        linarith
      rw [he0, abs_zero]; positivity
    · have hv_pos : 0 < ‖v‖ := lt_of_le_of_ne (norm_nonneg v) (Ne.symm hv)
      let v' : ↥(H0Hilb Ω) := (‖v‖⁻¹) • v
      have hv'_n : ‖v'‖ = 1 := by
        dsimp [v']
        rw [norm_smul, norm_inv, norm_norm]
        exact inv_mul_cancel₀ (fun h => hv (by simpa using h))
      have h_lin : energy Ω K0 G0 g (h0ToH1 v) = ‖v‖ * energy Ω K0 G0 g (h0ToH1 v') := by
        have h_v : v = ‖v‖ • v' := by
          dsimp [v']; rw [smul_smul]
          have hc : ‖↑v‖ * ‖↑v‖⁻¹ = 1 := mul_inv_cancel₀ hv
          change v = (‖v‖ * ‖v‖⁻¹) • v
          rw [mul_inv_cancel₀ hv, one_smul]
        conv_lhs => rw [h_v]
        rw [energy_congr_val K0 G0 rfl (h0ToH1_smul ‖v‖ v'), energy_smul_right_ds]
      rw [h_lin, abs_mul, abs_of_pos hv_pos]
      have h_q1 := h_quad g (h0ToH1 v')
      have h_q2 := gradNormSq_le_H1Hilb_norm_sq v'
      rw [hv'_n, one_pow] at h_q2
      have h_le : |energy Ω K0 G0 g (h0ToH1 v')| ≤ C_g := by
        dsimp [C_g]; exact h_q1.trans (mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hCb_pos))
      calc ‖v‖ * |energy Ω K0 G0 g (h0ToH1 v')| ≤ ‖v‖ * C_g := mul_le_mul_of_nonneg_left h_le (norm_nonneg v)
        _ = C_g * ‖v‖ := mul_comm _ _
  let L_cont : ↥(H0Hilb Ω) →L[ℝ] ℝ := L_lin.mkContinuous C_g hL_bd
  obtain ⟨w, hw_sol, _⟩ := Tev.L01.Continuum.EllipticWeak.weakSolution_exists_unique B hB L_cont
  let u : H1 Ω := h1Add g (h0ToH1 w)
  have hu_tr : trace Ω u = f := by
    rw [← hg_tr, trace_eq_iff_zero_trace]
    have h_sub : (h1Sub u g).val = (h0ToH1 w).val := by
      rw [h1Sub_val]; dsimp [u, h1Add]; abel
    dsimp [HasZeroTrace]; rw [h_sub]; exact h0ToH1_zero_trace w
  have hu_w : WeakSolution Ω K0 G0 u := by
    intro z hz
    let zH : ↥(H0Hilb Ω) := ⟨toH1HilbL Ω z.val, toH1Hilb_mem_H0 hz⟩
    have hz_eq : (h0ToH1 zH).val = z.val := (toH1HilbL Ω).symm_apply_apply z.val
    have hw_z := hw_sol zH
    change energy Ω K0 G0 (h0ToH1 w) (h0ToH1 zH) = - energy Ω K0 G0 g (h0ToH1 zH) at hw_z
    rw [show h0ToH1 zH = z from Subtype.ext hz_eq] at hw_z
    dsimp [u]
    rw [energy_symm_ds, energy_add_right_ds Ω hΩ K0 G0 hKG, energy_symm_ds,
        energy_symm_ds Ω K0 G0 z (h0ToH1 w), hw_z]
    ring
  refine ⟨u, ⟨hu_tr, hu_w⟩, ?_⟩
  intro u' ⟨hu'_tr, hu'_w⟩
  have hz_diff : HasZeroTrace Ω (h1Sub u' u) := (trace_eq_iff_zero_trace u' u).mp (hu'_tr.trans hu_tr.symm)
  have h_ew1 : energy Ω K0 G0 u' (h1Sub u' u) = 0 := hu'_w _ hz_diff
  have h_ew2 : energy Ω K0 G0 u (h1Sub u' u) = 0 := hu_w _ hz_diff
  have h_e0 : energy Ω K0 G0 (h1Sub u' u) (h1Sub u' u) = 0 := by
    rw [energy_symm_ds, energy_sub_right_ds Ω hΩ K0 G0 hKG,
        energy_symm_ds Ω K0 G0 (h1Sub u' u) u', h_ew1,
        energy_symm_ds Ω K0 G0 (h1Sub u' u) u, h_ew2, sub_zero]
  let diffH : ↥(H0Hilb Ω) := ⟨toH1HilbL Ω (h1Sub u' u).val, toH1Hilb_mem_H0 hz_diff⟩
  have hdiff_eq : (h0ToH1 diffH).val = (h1Sub u' u).val := (toH1HilbL Ω).symm_apply_apply _
  obtain ⟨c_co, hc_pos, hc_co⟩ := hB
  have h_le : c_co * ‖diffH‖ * ‖diffH‖ ≤ 0 := by
    have hc1 := hc_co diffH
    change c_co * ‖diffH‖ * ‖diffH‖ ≤ energy Ω K0 G0 (h0ToH1 diffH) (h0ToH1 diffH) at hc1
    rw [energy_congr_val K0 G0 hdiff_eq hdiff_eq, h_e0] at hc1
    exact hc1
  have h_n0 : ‖diffH‖ = 0 := by
    have : 0 ≤ c_co * ‖diffH‖ * ‖diffH‖ := mul_nonneg (mul_nonneg (le_of_lt hc_pos) (norm_nonneg _)) (norm_nonneg _)
    have h_sq : c_co * ‖diffH‖ ^ 2 = 0 := by nlinarith
    rcases mul_eq_zero.mp h_sq with h0 | h0
    · exfalso; linarith
    · exact sq_eq_zero_iff.mp h0
  have h_d0 : diffH = 0 := norm_eq_zero.mp h_n0
  have h_sub0 : (h1Sub u' u).val = 0 := by
    rw [← hdiff_eq, h_d0]; dsimp [h0ToH1]; simp
  rw [h1Sub_val] at h_sub0
  exact Subtype.ext (sub_eq_zero.mp h_sub0)

-- ============================================================================
-- 6. Принцип Дирихле и БЕЗУСЛОВНАЯ монотонная единственность каверны (C.2b)
-- ============================================================================

/-- [КЛАСС I] Вариационный принцип Дирихле: слабое решение минимизирует энергию. -/
theorem dirichlet_minimization (Ω : Set X) (hΩ : Domain Ω)
    (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0) (u v : H1 Ω)
    (hu : WeakSolution Ω K0 G0 u) (htr : trace Ω u = trace Ω v) :
    energy Ω K0 G0 u u ≤ energy Ω K0 G0 v v := by
  let w := h1Sub v u
  have hzw : HasZeroTrace Ω w := (trace_eq_iff_zero_trace v u).mp htr.symm
  have hv_eq : v.val = (h1Add u w).val := by
    dsimp [h1Add, w]; rw [h1Sub_val]; abel
  have h_uw : energy Ω K0 G0 u w = 0 := hu w hzw
  have h_ww : 0 ≤ energy Ω K0 G0 w w := energy_nonneg_ds Ω hΩ K0 G0 hKG w
  have h_exp : energy Ω K0 G0 v v = energy Ω K0 G0 u u + energy Ω K0 G0 w w := by
    rw [energy_congr_val K0 G0 hv_eq hv_eq, energy_add_right_ds Ω hΩ K0 G0 hKG,
        energy_symm_ds Ω K0 G0 (h1Add u w) u, energy_add_right_ds Ω hΩ K0 G0 hKG,
        energy_symm_ds Ω K0 G0 (h1Add u w) w, energy_add_right_ds Ω hΩ K0 G0 hKG,
        energy_symm_ds Ω K0 G0 w u, h_uw]
    ring
  linarith

lemma dn_eq_energy_of_weakSolution_ds (Ω : Set X) (hΩ : Domain Ω)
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
  have hz1 : HasZeroTrace Ω (h1Sub f.out U) := (trace_eq_iff_zero_trace f.out U).mp (Quot.out_eq f)
  have hz2 : HasZeroTrace Ω (h1Sub u_sol U) := (trace_eq_iff_zero_trace u_sol U).mp h_tr_sol
  have h1 : energy Ω K0 G0 u_sol f.out = energy Ω K0 G0 u_sol U := by
    have h0 := h_W_sol (h1Sub f.out U) hz1
    rw [energy_sub_right_ds Ω hΩ K0 G0 hKG] at h0; linarith
  have h2 : energy Ω K0 G0 U u_sol = energy Ω K0 G0 U U := by
    have h0 := hW (h1Sub u_sol U) hz2
    rw [energy_sub_right_ds Ω hΩ K0 G0 hKG] at h0; linarith
  rw [h1, energy_symm_ds, h2]

/-- Симметрия оператора Дирихле--Неймана: `DN f g = DN g f`. -/
theorem DN_comm_ds (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (f g : BoundaryData Ω) :
    DN Ω K0 G0 f g = DN Ω K0 G0 g f := by
  dsimp [DN]
  have hexf : ∃ u : H1 Ω, trace Ω u = f ∧ WeakSolution Ω K0 G0 u :=
    (dirichlet_existence_uniqueness Ω hΩ K0 G0 hKG f).exists
  have hexg : ∃ u : H1 Ω, trace Ω u = g ∧ WeakSolution Ω K0 G0 u :=
    (dirichlet_existence_uniqueness Ω hΩ K0 G0 hKG g).exists
  have hf_def : dirichletSolution Ω K0 G0 f = Classical.choose hexf := by
    dsimp [dirichletSolution]; exact dite_eq_left hexf
  have hg_def : dirichletSolution Ω K0 G0 g = Classical.choose hexg := by
    dsimp [dirichletSolution]; exact dite_eq_left hexg
  set uf := dirichletSolution Ω K0 G0 f
  set ug := dirichletSolution Ω K0 G0 g
  have htrf : trace Ω uf = f := by rw [hf_def]; exact (Classical.choose_spec hexf).1
  have htrg : trace Ω ug = g := by rw [hg_def]; exact (Classical.choose_spec hexg).1
  have hWf : WeakSolution Ω K0 G0 uf := by rw [hf_def]; exact (Classical.choose_spec hexf).2
  have hWg : WeakSolution Ω K0 G0 ug := by rw [hg_def]; exact (Classical.choose_spec hexg).2
  have h1 : energy Ω K0 G0 uf g.out = energy Ω K0 G0 uf ug := by
    have hz : HasZeroTrace Ω (h1Sub g.out ug) :=
      (trace_eq_iff_zero_trace _ _).mp ((Quot.out_eq g).trans htrg.symm)
    have h0 := hWf (h1Sub g.out ug) hz
    rw [energy_sub_right_ds Ω hΩ K0 G0 hKG] at h0
    linarith
  have h2 : energy Ω K0 G0 ug f.out = energy Ω K0 G0 ug uf := by
    have hz : HasZeroTrace Ω (h1Sub f.out uf) :=
      (trace_eq_iff_zero_trace _ _).mp ((Quot.out_eq f).trans htrf.symm)
    have h0 := hWg (h1Sub f.out uf) hz
    rw [energy_sub_right_ds Ω hΩ K0 G0 hKG] at h0
    linarith
  rw [h1, energy_symm_ds, ← h2]

/-- Кросс-форма моста `DN`--энергия: для слабого решения `U` и любого `V`
    `DN (trace U) (trace V) = energy U V`. -/
theorem dn_eq_energy_cross_ds (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (U V : H1 Ω) (hW : WeakSolution Ω K0 G0 U) :
    DN Ω K0 G0 (trace Ω U) (trace Ω V) = energy Ω K0 G0 U V := by
  dsimp [DN]
  set u_sol := dirichletSolution Ω K0 G0 (trace Ω U)
  have hex : ∃ u : H1 Ω, trace Ω u = trace Ω U ∧ WeakSolution Ω K0 G0 u := ⟨U, rfl, hW⟩
  have h_sol_def : u_sol = Classical.choose hex := by
    dsimp [u_sol, dirichletSolution]; exact dite_eq_left hex
  have h_tr_sol : trace Ω u_sol = trace Ω U := by
    rw [h_sol_def]; exact (Classical.choose_spec hex).1
  have h_W_sol : WeakSolution Ω K0 G0 u_sol := by
    rw [h_sol_def]; exact (Classical.choose_spec hex).2
  have h_eq : u_sol = U :=
    (dirichlet_existence_uniqueness Ω hΩ K0 G0 hKG (trace Ω U)).unique
      ⟨h_tr_sol, h_W_sol⟩ ⟨rfl, hW⟩
  rw [h_eq]
  have hz : HasZeroTrace Ω (h1Sub (trace Ω V).out V) :=
    (trace_eq_iff_zero_trace _ _).mp (Quot.out_eq (trace Ω V))
  have h0 := hW (h1Sub (trace Ω V).out V) hz
  rw [energy_sub_right_ds Ω hΩ K0 G0 hKG] at h0
  linarith

private lemma eqOn_zero_of_integral_nonneg_continuous {Ω : Set X} (hΩ : IsOpen Ω)
    {h : X → ℝ} (hc : ContinuousOn h Ω) (hnn : ∀ x ∈ Ω, 0 ≤ h x)
    (hInt : Integrable h (volume.restrict Ω)) (hzero : ∫ x in Ω, h x = 0) :
    ∀ x ∈ Ω, h x = 0 := by
  have hae : h =ᵐ[volume.restrict Ω] 0 :=
    (integral_eq_zero_iff_of_nonneg_ae
      (by filter_upwards [ae_restrict_mem hΩ.measurableSet] with x hx; exact hnn x hx) hInt).mp hzero
  intro x hx
  by_contra hne
  have hpos : 0 < h x := lt_of_le_of_ne (hnn x hx) (Ne.symm hne)
  have h_cont_at : ContinuousAt h x := hc.continuousAt (hΩ.mem_nhds hx)
  have h_nhds : {y | 0 < h y} ∈ 𝓝 x :=
    h_cont_at.preimage_mem_nhds (isOpen_Ioi.mem_nhds (show h x ∈ Set.Ioi 0 from hpos))
  obtain ⟨U, hU_sub, hUo, hUx⟩ := mem_nhds_iff.mp h_nhds
  let V_open := U ∩ Ω
  have hVo : IsOpen V_open := hUo.inter hΩ
  have hV_pos : 0 < volume V_open := hVo.measure_pos volume ⟨x, hUx, hx⟩
  have h_res_pos : 0 < (volume.restrict Ω) V_open := by
    rw [Measure.restrict_apply hVo.measurableSet, inter_eq_left.mpr inter_subset_right]
    exact hV_pos
  have h_sub : V_open ⊆ {y | h y ≠ 0} := fun y hy => ne_of_gt (hU_sub hy.1)
  have h_meas0 : (volume.restrict Ω) V_open = 0 :=
    measure_mono_null h_sub (ae_iff.mp hae)
  exact (ne_of_gt h_res_pos) h_meas0

/-- [КЛАСС I] БЕЗУСЛОВНАЯ теорема единственности монотонно размягчённой каверны
    относительно однородного вакуума (без `hM : MainClaim` и без `hdir`). -/
theorem monotone_cavity_against_uniform_vacuum (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₀ G₀ : X → ℝ) (k₀ g₀ : ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₀ : Admissible Ω K₀ G₀)
    (hK₀ : ∀ x ∈ Ω, K₀ x = k₀) (hG₀ : ∀ x ∈ Ω, G₀ x = g₀)
    (hK_le : ∀ x ∈ Ω, K₁ x ≤ k₀) (hG_le : ∀ x ∈ Ω, G₁ x ≤ g₀)
    (hDN : DN Ω K₁ G₁ = DN Ω K₀ G₀) :
    (∀ x ∈ Ω, K₁ x = k₀) ∧ (∀ x ∈ Ω, G₁ x = g₀) := by
  have h_comp : IsCompact (closure Ω) := hΩ.2.2.1.isCompact_closure
  have : IsFiniteMeasure (volume.restrict Ω) :=
    ⟨by rw [Measure.restrict_apply_univ]
        exact lt_of_le_of_lt (measure_mono subset_closure) h_comp.measure_lt_top⟩
  have h_gap_zero : ∀ (U : H1 Ω), WeakSolution Ω K₀ G₀ U →
      energy Ω K₁ G₁ U U = energy Ω K₀ G₀ U U := by
    intro U hW0
    obtain ⟨u₁, ⟨hu₁_tr, hu₁_w⟩, _⟩ := dirichlet_existence_uniqueness Ω hΩ K₁ G₁ ha₁ (trace Ω U)
    have h_dn1 : DN Ω K₁ G₁ (trace Ω U) (trace Ω U) = energy Ω K₁ G₁ u₁ u₁ := by
      dsimp [DN]
      have hex : ∃ u : H1 Ω, trace Ω u = trace Ω U ∧ WeakSolution Ω K₁ G₁ u := ⟨u₁, hu₁_tr, hu₁_w⟩
      have h_sol_def : dirichletSolution Ω K₁ G₁ (trace Ω U) = Classical.choose hex := by
        dsimp [dirichletSolution]; exact dite_eq_left hex
      set u_sol := dirichletSolution Ω K₁ G₁ (trace Ω U)
      have h_tr_sol : trace Ω u_sol = trace Ω U := by rw [h_sol_def]; exact (Classical.choose_spec hex).1
      have h_W_sol : WeakSolution Ω K₁ G₁ u_sol := by rw [h_sol_def]; exact (Classical.choose_spec hex).2
      have hz1 : HasZeroTrace Ω (h1Sub (trace Ω U).out u₁) :=
        (trace_eq_iff_zero_trace _ _).mp ((Quot.out_eq (trace Ω U)).trans hu₁_tr.symm)
      have hz2 : HasZeroTrace Ω (h1Sub u_sol u₁) :=
        (trace_eq_iff_zero_trace _ _).mp (h_tr_sol.trans hu₁_tr.symm)
      have ha : energy Ω K₁ G₁ u_sol (trace Ω U).out = energy Ω K₁ G₁ u_sol u₁ := by
        have h0 := h_W_sol _ hz1; rw [energy_sub_right_ds Ω hΩ K₁ G₁ ha₁] at h0; linarith
      have hb : energy Ω K₁ G₁ u₁ u_sol = energy Ω K₁ G₁ u₁ u₁ := by
        have h0 := hu₁_w _ hz2; rw [energy_sub_right_ds Ω hΩ K₁ G₁ ha₁] at h0; linarith
      rw [ha, energy_symm_ds, hb]
    have h_dn0 : DN Ω K₀ G₀ (trace Ω U) (trace Ω U) = energy Ω K₀ G₀ U U :=
      dn_eq_energy_of_weakSolution_ds Ω hΩ K₀ G₀ ha₀ U hW0
    have h_min : energy Ω K₁ G₁ u₁ u₁ ≤ energy Ω K₁ G₁ U U :=
      dirichlet_minimization Ω hΩ K₁ G₁ ha₁ u₁ U hu₁_w hu₁_tr
    have h_mono : energy Ω K₁ G₁ U U ≤ energy Ω K₀ G₀ U U :=
      energy_le_of_monotone Ω hΩ K₁ G₁ K₀ G₀ ha₁ ha₀
        (fun x hx => by rw [hK₀ x hx]; exact hK_le x hx)
        (fun x hx => by rw [hG₀ x hx]; exact hG_le x hx) U
    rw [hDN, h_dn0] at h_dn1
    linarith
  let U_sh : H1 Ω := shearProbeH1 Ω hΩ
  have h_div_sh : ∀ᵐ x ∂(volume.restrict Ω), div Ω U_sh x = 0 := shearProbe_div Ω hΩ
  have h_str_sh : ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω U_sh x i j =
      if (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) then 1 / 2 else 0 := shearProbe_strain Ω hΩ
  have hW_sh : WeakSolution Ω K₀ G₀ U_sh := shearProbe_weakSolution Ω hΩ K₀ G₀ k₀ g₀ ha₀ hK₀ hG₀
  let U_dl : H1 Ω := dilProbeH1 Ω hΩ
  have h_div_dl : ∀ᵐ x ∂(volume.restrict Ω), div Ω U_dl x = 3 := dilProbe_div Ω hΩ
  have h_str_dl : ∀ i j, ∀ᵐ x ∂(volume.restrict Ω), strain Ω U_dl x i j =
      if i = j then 1 else 0 := dilProbe_strain Ω hΩ
  have hW_dl : WeakSolution Ω K₀ G₀ U_dl := dilProbe_weakSolution Ω hΩ K₀ G₀ k₀ g₀ ha₀ hK₀ hG₀
  obtain ⟨hK1c, hG1c⟩ := continuousOn_of_admissible Ω ha₁
  obtain ⟨hK0c, hG0c⟩ := continuousOn_of_admissible Ω ha₀
  -- 1. Чистый сдвиг U_sh даёт ∫_Ω (g₀ - G₁) = 0 ⇒ G₁ = g₀ на Ω
  have h_gap_sh := energy_gap_integral_eq_zero Ω hΩ K₁ G₁ K₀ G₀ ha₁ ha₀ U_sh (h_gap_zero U_sh hW_sh)
  have h_int_G : ∫ x in Ω, (g₀ - G₁ x) = 0 := by
    have h_ae : (fun x => (K₀ x - K₁ x) * div Ω U_sh x ^ 2 +
        2 * (G₀ x - G₁ x) * (∑ i, ∑ j, strain Ω U_sh x i j * strain Ω U_sh x i j -
          div Ω U_sh x * div Ω U_sh x / 3)) =ᵐ[volume.restrict Ω]
        fun x => g₀ - G₁ x := by
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet, h_div_sh,
        ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => h_str_sh i j] with x hxΩ hd hs
      rw [hG₀ x hxΩ, hd]
      simp_rw [hs]
      simp [Fin.sum_univ_three]
      ring
    rw [integral_congr_ae h_ae] at h_gap_sh
    exact h_gap_sh
  have hG_eq : ∀ x ∈ Ω, G₁ x = g₀ := by
    have h_cont_g : ContinuousOn (fun x => g₀ - G₁ x) Ω :=
      continuousOn_const.sub (hG1c.mono subset_closure)
    have h_int_g : Integrable (fun x => g₀ - G₁ x) (volume.restrict Ω) := by
      obtain ⟨M, hM⟩ := exists_bound_of_admissible Ω hΩ ha₁
      refine Integrable.sub (integrable_const g₀)
        (Integrable.of_bound ((hG1c.mono subset_closure).aestronglyMeasurable hΩ.1.measurableSet) M ?_)
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
      exact (hM x hx).2
    intro x hx
    have hz := eqOn_zero_of_integral_nonneg_continuous hΩ.1 h_cont_g
      (fun y hy => sub_nonneg.mpr (hG_le y hy)) h_int_g h_int_G x hx
    linarith
  -- 2. Растяжение U_dl даёт ∫_Ω 9(k₀ - K₁) = 0 ⇒ K₁ = k₀ на Ω
  have h_gap_dl := energy_gap_integral_eq_zero Ω hΩ K₁ G₁ K₀ G₀ ha₁ ha₀ U_dl (h_gap_zero U_dl hW_dl)
  have h_int_K : ∫ x in Ω, 9 * (k₀ - K₁ x) = 0 := by
    have h_ae : (fun x => (K₀ x - K₁ x) * div Ω U_dl x ^ 2 +
        2 * (G₀ x - G₁ x) * (∑ i, ∑ j, strain Ω U_dl x i j * strain Ω U_dl x i j -
          div Ω U_dl x * div Ω U_dl x / 3)) =ᵐ[volume.restrict Ω]
        fun x => 9 * (k₀ - K₁ x) := by
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet, h_div_dl,
        ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => h_str_dl i j] with x hxΩ hd hs
      rw [hK₀ x hxΩ, hd]
      simp_rw [hs]
      simp
      ring
    rw [integral_congr_ae h_ae] at h_gap_dl
    exact h_gap_dl
  have hK_eq : ∀ x ∈ Ω, K₁ x = k₀ := by
    have h_cont_k : ContinuousOn (fun x => 9 * (k₀ - K₁ x)) Ω :=
      continuousOn_const.mul (continuousOn_const.sub (hK1c.mono subset_closure))
    have h_int_k : Integrable (fun x => 9 * (k₀ - K₁ x)) (volume.restrict Ω) := by
      obtain ⟨M, hM⟩ := exists_bound_of_admissible Ω hΩ ha₁
      refine ((integrable_const k₀).sub (Integrable.of_bound (μ := volume.restrict Ω)
        ((hK1c.mono subset_closure).aestronglyMeasurable hΩ.1.measurableSet) M ?_)).const_mul 9
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
      exact (hM x hx).1
    intro x hx
    have hz := eqOn_zero_of_integral_nonneg_continuous hΩ.1 h_cont_k
      (fun y hy => mul_nonneg (by norm_num) (sub_nonneg.mpr (hK_le y hy))) h_int_k h_int_K x hx
    linarith
  exact ⟨hK_eq, hG_eq⟩

-- ============================================================================
-- 7. Публичная непрерывность энергии по второму аргументу
-- ============================================================================

lemma gradNormSq_le_three_norm_sq (Ω : Set X) (w : H1 Ω) :
    gradNormSq Ω w ≤ 3 * ‖w.val‖ ^ 2 := by
  rw [gradNormSq_eq_sum_norm_sq]
  have h : ∀ i : Fin 3, ‖w.val.2 i‖ ≤ ‖w.val‖ := fun i =>
    (norm_le_pi_norm w.val.2 i).trans (norm_snd_le w.val)
  calc ∑ i : Fin 3, ‖w.val.2 i‖ ^ 2 ≤ ∑ _i : Fin 3, ‖w.val‖ ^ 2 :=
        Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (h i) 2
    _ = 3 * ‖w.val‖ ^ 2 := by simp

lemma gradNormSq_h1Smul (Ω : Set X) (c : ℝ) (w : H1 Ω) :
    gradNormSq Ω (h1Smul c w) = c ^ 2 * gradNormSq Ω w := by
  rw [gradNormSq_eq_sum_norm_sq, gradNormSq_eq_sum_norm_sq, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have hval : (h1Smul c w).val.2 i = c • w.val.2 i := rfl
  rw [hval, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]

theorem energy_continuousOn_right (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0) (u : H1 Ω) :
    Continuous (fun v : H1 Ω => energy Ω K0 G0 u v) := by
  obtain ⟨C_b, hCb, hquad⟩ := energy_abs_le_quad Ω hΩ K0 G0 hKG
  have hgu : 0 ≤ gradNormSq Ω u := by
    rw [gradNormSq]
    exact integral_nonneg fun x =>
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun k _ => mul_self_nonneg _
  have henergy_self : ∀ w : H1 Ω, energy Ω K0 G0 u (h1Sub w w) = 0 := by
    intro w
    have h := energy_sub_right_ds Ω hΩ K0 G0 hKG u w w
    rwa [sub_self] at h
  have hunit : ∀ w : H1 Ω, ‖w.val‖ ≤ 1 →
      |energy Ω K0 G0 u w| ≤ C_b * (gradNormSq Ω u + 3) := by
    intro w hw
    have hgw : gradNormSq Ω w ≤ 3 := by
      have h1 := gradNormSq_le_three_norm_sq Ω w
      nlinarith [norm_nonneg w.val]
    have h2 := hquad u w
    nlinarith
  have hbound : ∀ w : H1 Ω,
      |energy Ω K0 G0 u w| ≤ (C_b * (gradNormSq Ω u + 3)) * ‖w.val‖ := by
    intro w
    by_cases hw : w.val = 0
    · have hw' : w.val = (h1Sub w w).val := by
        rw [h1Sub_val, sub_self]
        exact hw
      rw [energy_congr_val K0 G0 rfl hw', henergy_self w, hw, norm_zero, mul_zero, abs_zero]
    · have hnorm : 0 < ‖w.val‖ :=
        lt_of_le_of_ne (norm_nonneg _) (Ne.symm (norm_ne_zero_iff.mpr hw))
      let w' : H1 Ω := h1Smul (‖w.val‖⁻¹) w
      have hw'_norm : ‖w'.val‖ ≤ 1 := by
        have hval : w'.val = ‖w.val‖⁻¹ • w.val := rfl
        have heq : ‖w'.val‖ = 1 := by
          rw [hval, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm),
            inv_mul_cancel₀ hnorm.ne']
        rw [heq]
      have hscale : energy Ω K0 G0 u w = ‖w.val‖ * energy Ω K0 G0 u w' := by
        have hsmul : h1Smul ‖w.val‖ w' = w := by
          apply Subtype.ext
          rw [show (h1Smul ‖w.val‖ w').val = ‖w.val‖ • w'.val from rfl,
            show w'.val = ‖w.val‖⁻¹ • w.val from rfl, smul_smul,
            mul_inv_cancel₀ hnorm.ne', one_smul]
        have h1 : energy Ω K0 G0 u w = energy Ω K0 G0 u (h1Smul ‖w.val‖ w') := by rw [hsmul]
        rw [h1, energy_smul_right_ds]
      rw [hscale, abs_mul, abs_of_nonneg (norm_nonneg _)]
      rw [mul_comm (C_b * (gradNormSq Ω u + 3)) ‖w.val‖]
      exact mul_le_mul_of_nonneg_left (hunit w' hw'_norm) (norm_nonneg _)
  refine continuous_iff_continuousAt.mpr fun v0 => ?_
  rw [Metric.continuousAt_iff]
  intro ε hε
  have hC : 0 < C_b * (gradNormSq Ω u + 3) := by nlinarith
  refine ⟨ε / (C_b * (gradNormSq Ω u + 3)), div_pos hε hC, fun v hv => ?_⟩
  have hdiff : energy Ω K0 G0 u v - energy Ω K0 G0 u v0
      = energy Ω K0 G0 u (h1Sub v v0) :=
    (energy_sub_right_ds Ω hΩ K0 G0 hKG u v v0).symm
  have hdist : ‖(h1Sub v v0).val‖ = dist v v0 := by
    rw [h1Sub_val, Subtype.dist_eq, dist_eq_norm]
  calc dist (energy Ω K0 G0 u v) (energy Ω K0 G0 u v0)
      = |energy Ω K0 G0 u v - energy Ω K0 G0 u v0| := Real.dist_eq _ _
    _ = |energy Ω K0 G0 u (h1Sub v v0)| := by rw [hdiff]
    _ ≤ (C_b * (gradNormSq Ω u + 3)) * ‖(h1Sub v v0).val‖ := hbound _
    _ = (C_b * (gradNormSq Ω u + 3)) * dist v v0 := by rw [hdist]
    _ < (C_b * (gradNormSq Ω u + 3)) * (ε / (C_b * (gradNormSq Ω u + 3))) :=
        mul_lt_mul_of_pos_left hv hC
    _ = ε := by field_simp

-- ============================================================================
-- 8. O3: интерфейс следа `H¹(Ω)`: подпространства, фактор-след, полнота
-- ============================================================================

/-- Нулевой джет принадлежит `SmoothJets Ω`. -/
lemma smoothJets_zero_mem (Ω : Set X) : (0 : Ambient Ω) ∈ SmoothJets Ω := by
  dsimp only [SmoothJets]
  have hf : MemLp (fun _ : X => (0 : V)) 2 (volume.restrict Ω) := MemLp.zero
  have hd : ∀ i, MemLp (coordDeriv (fun _ : X => (0 : V)) i) 2 (volume.restrict Ω) := by
    intro i; rw [coordDeriv_zero i]; exact MemLp.zero
  refine ⟨fun _ => 0, hf, hd, contDiff_const, ?_, ?_⟩
  · exact (toLp_zero Ω (fun _ => 0) hf rfl).symm
  · funext i
    exact (toLp_zero Ω (coordDeriv (fun _ => 0) i) (hd i) (coordDeriv_zero i)).symm

/-- `H¹(Ω)` как подмодуль объемлющего пространства `Ambient Ω`. -/
def H1Submodule (Ω : Set X) : Submodule ℝ (Ambient Ω) where
  carrier := closure (SmoothJets Ω)
  zero_mem' := subset_closure (smoothJets_zero_mem Ω)
  add_mem' := by
    intro x y hx hy
    exact h1_add_mem_ds (Ω := Ω) ⟨x, hx⟩ ⟨y, hy⟩
  smul_mem' := by
    intro c x hx
    exact h1_smul_mem_ds (Ω := Ω) c ⟨x, hx⟩

/-- Вложение `H¹(Ω)` (как подмодуля) в исходный тип `H1 Ω`. -/
def H1Submodule.toH1 {Ω : Set X} (u : ↥(H1Submodule Ω)) : H1 Ω := ⟨u.1, u.2⟩

@[simp]
theorem H1Submodule.toH1_val {Ω : Set X} (u : ↥(H1Submodule Ω)) :
    (H1Submodule.toH1 u).val = u.1 := rfl

/-- Подпространство нулевого следа: замыкание `TestJets Ω` внутри `H¹(Ω)`. -/
def H0InH1 (Ω : Set X) : Submodule ℝ ↥(H1Submodule Ω) :=
  ((testJetsSubmodule Ω).topologicalClosure).comap (H1Submodule Ω).subtype

@[simp]
theorem mem_H0InH1 {Ω : Set X} {u : ↥(H1Submodule Ω)} :
    u ∈ H0InH1 Ω ↔ u.1 ∈ closure (TestJets Ω) := Iff.rfl

/-- Алгебраический фактор-след `H¹(Ω) → H¹(Ω)/H₀¹(Ω)`. -/
def linearTrace (Ω : Set X) :
    ↥(H1Submodule Ω) →ₗ[ℝ] (↥(H1Submodule Ω) ⧸ H0InH1 Ω) :=
  (H0InH1 Ω).mkQ

/-- Фактор-след совпадает с исходным `trace` на классах эквивалентности. -/
theorem trace_eq_iff_linearTrace_eq {Ω : Set X} (u v : ↥(H1Submodule Ω)) :
    trace Ω (H1Submodule.toH1 u) = trace Ω (H1Submodule.toH1 v) ↔
      linearTrace Ω u = linearTrace Ω v := by
  change trace Ω (H1Submodule.toH1 u) = trace Ω (H1Submodule.toH1 v) ↔
    Submodule.Quotient.mk u = Submodule.Quotient.mk v
  rw [trace_eq_iff_zero_trace, Submodule.Quotient.eq]
  change (h1Sub (H1Submodule.toH1 u) (H1Submodule.toH1 v)).val ∈ closure (TestJets Ω) ↔
    (u - v) ∈ H0InH1 Ω
  rw [h1Sub_val]
  rfl

/-- Фактор-след сюръективен. -/
theorem linearTrace_surjective (Ω : Set X) :
    Function.Surjective (linearTrace Ω) :=
  (H0InH1 Ω).mkQ_surjective

/-- Ядро фактор-следа — в точности подпространство нулевого следа `H₀¹(Ω)`. -/
theorem ker_linearTrace (Ω : Set X) :
    LinearMap.ker (linearTrace Ω) = H0InH1 Ω :=
  Submodule.ker_mkQ (H0InH1 Ω)

/-- Фактор-след обращается в нуль ровно на `H₀¹(Ω)`. -/
theorem linearTrace_eq_zero_iff {Ω : Set X} (u : ↥(H1Submodule Ω)) :
    linearTrace Ω u = 0 ↔ u ∈ H0InH1 Ω := by
  constructor
  · intro h
    have hker : u ∈ LinearMap.ker (linearTrace Ω) := LinearMap.mem_ker.mpr h
    rwa [ker_linearTrace] at hker
  · intro h
    have hker : u ∈ LinearMap.ker (linearTrace Ω) := by rwa [ker_linearTrace]
    exact LinearMap.mem_ker.mp hker

/-- `H¹(Ω)` замкнуто в `Ambient Ω`. -/
theorem H1Submodule_isClosed (Ω : Set X) :
    IsClosed (H1Submodule Ω : Set (Ambient Ω)) :=
  isClosed_closure

/-- `H₀¹(Ω)` замкнуто в `H¹(Ω)`. -/
theorem H0InH1_isClosed (Ω : Set X) :
    IsClosed (H0InH1 Ω : Set ↥(H1Submodule Ω)) := by
  have h : (H0InH1 Ω : Set ↥(H1Submodule Ω)) =
      (H1Submodule Ω).subtype ⁻¹' (closure (TestJets Ω) : Set (Ambient Ω)) := rfl
  rw [h]
  exact isClosed_closure.preimage continuous_subtype_val

instance H1Submodule_completeSpace (Ω : Set X) : CompleteSpace ↥(H1Submodule Ω) :=
  (H1Submodule_isClosed Ω).completeSpace_coe

instance H0InH1_completeSpace (Ω : Set X) : CompleteSpace ↥(H0InH1 Ω) :=
  (H0InH1_isClosed Ω).completeSpace_coe

/-- Образ `H¹(Ω)` при изометрии в `H1Hilb Ω`, на который переносится
гильбертова норма `H1Hilb Ω`. -/
def H1HilbSubmodule (Ω : Set X) : Submodule ℝ (H1Hilb Ω) :=
  (H1Submodule Ω).map (toH1HilbL Ω).toLinearMap

/-- Образ `H¹(Ω)` в `H1Hilb Ω` замкнут. -/
theorem H1HilbSubmodule_isClosed (Ω : Set X) :
    IsClosed (H1HilbSubmodule Ω : Set (H1Hilb Ω)) := by
  rw [H1HilbSubmodule, Submodule.map_coe]
  exact (toH1HilbL Ω).toHomeomorph.isClosed_image.mpr (H1Submodule_isClosed Ω)

/-- Замкнутое подпространство `H1Hilb Ω`, изометричное `H¹(Ω)`. -/
instance H1HilbSubmodule_completeSpace (Ω : Set X) :
    CompleteSpace ↥(H1HilbSubmodule Ω) :=
  (H1HilbSubmodule_isClosed Ω).completeSpace_coe

/-- Непрерывная линейная эквивалентность `H¹(Ω) ≃ H1HilbSubmodule Ω`,
переносящая гильбертову норму `H1Hilb Ω` на `H¹(Ω)`. -/
noncomputable def H1HilbSubmoduleEquiv (Ω : Set X) :
    ↥(H1Submodule Ω) ≃L[ℝ] ↥(H1HilbSubmodule Ω) :=
  (toH1HilbL Ω).submoduleMap (H1Submodule Ω)

/-- Норма `H¹(Ω)`, перенесённая с `H1Hilb Ω`. -/
noncomputable def H1Norm (Ω : Set X) (u : ↥(H1Submodule Ω)) : ℝ :=
  ‖H1HilbSubmoduleEquiv Ω u‖

theorem H1Norm_eq (Ω : Set X) (u : ↥(H1Submodule Ω)) :
    H1Norm Ω u = ‖toH1HilbL Ω u.1‖ := rfl

end

end Tev.L01.Continuum.Calderon
