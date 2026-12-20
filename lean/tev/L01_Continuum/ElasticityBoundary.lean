import Mathlib

/-!
# СЛОЙ L01: ГРАНИЧНАЯ УПРУГОСТЬ, ЭКВИВАЛЕНТНОСТЬ ЛАМЭ И КВАЗИНЕСЖИМАЕМОСТЬ
Перенос `TevElasticityBoundary` (нотация K₀, G₀ ↔ Ламэ λ, μ, пространства H¹, DN-оператор, ν → 1/2).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L01.ElasticityBoundary

noncomputable section
open MeasureTheory Set
open scoped BigOperators

abbrev X := EuclideanSpace ℝ (Fin 3)
abbrev V := X

def coordVector (i : Fin 3) : X := EuclideanSpace.single i 1

def SmoothBoundary (Ω : Set X) : Prop :=
  ∀ x ∈ frontier Ω, ∃ e : OpenPartialHomeomorph X X,
    x ∈ e.source ∧
    ContDiffOn ℝ (⊤ : ℕ∞) e e.source ∧
    ContDiffOn ℝ (⊤ : ℕ∞) e.symm e.target ∧
    e x 0 = 0 ∧
    ∀ y ∈ e.source, y ∈ Ω ↔ 0 < e y 0

def Domain (Ω : Set X) : Prop :=
  IsOpen Ω ∧ IsConnected Ω ∧ Bornology.IsBounded Ω ∧ SmoothBoundary Ω

def SmoothUpTo (Ω : Set X) (f : X → ℝ) : Prop :=
  ∃ U : Set X, IsOpen U ∧ closure Ω ⊆ U ∧ ContDiffOn ℝ (⊤ : ℕ∞) f U

def Admissible (Ω : Set X) (K0 G0 : X → ℝ) : Prop :=
  SmoothUpTo Ω K0 ∧ SmoothUpTo Ω G0 ∧
    ∀ x ∈ closure Ω, 0 < G0 x ∧ 0 < K0 x

def AdmissibleLame (Ω : Set X) (lam mu : X → ℝ) : Prop :=
  SmoothUpTo Ω lam ∧ SmoothUpTo Ω mu ∧
    ∀ x ∈ closure Ω, 0 < mu x ∧ 0 < 3 * lam x + 2 * mu x

def lamFromBulk (K0 G0 : X → ℝ) : X → ℝ := fun x => K0 x - 2 * G0 x / 3

theorem lame_to_bulk_identity (x : X) (K0 G0 : X → ℝ) :
    3 * lamFromBulk K0 G0 x + 2 * G0 x = 3 * K0 x := by
  dsimp [lamFromBulk]
  ring

theorem smoothUpTo_lincomb (Ω : Set X) (f g : X → ℝ) (a b : ℝ)
    (hf : SmoothUpTo Ω f) (hg : SmoothUpTo Ω g) :
    SmoothUpTo Ω (fun x => a * f x + b * g x) := by
  obtain ⟨U, hUo, hUc, hfU⟩ := hf
  obtain ⟨W, hWo, hWc, hgW⟩ := hg
  refine ⟨U ∩ W, hUo.inter hWo, fun x hx => ⟨hUc hx, hWc hx⟩, ?_⟩
  have hf' : ContDiffOn ℝ (⊤ : ℕ∞) (fun x => a * f x) (U ∩ W) :=
    (hfU.mono inter_subset_left).const_smul a
  have hg' : ContDiffOn ℝ (⊤ : ℕ∞) (fun x => b * g x) (U ∩ W) :=
    (hgW.mono inter_subset_right).const_smul b
  exact hf'.add hg'

theorem admissible_iff_lame (Ω : Set X) (K0 G0 lam mu : X → ℝ)
    (hl : ∀ x, lam x = K0 x - 2 * G0 x / 3) (hm : ∀ x, mu x = G0 x) :
    Admissible Ω K0 G0 ↔ AdmissibleLame Ω lam mu := by
  constructor
  · rintro ⟨hK, hG, hpos⟩
    refine ⟨?_, ?_, ?_⟩
    · have h_eq : lam = fun x => 1 * K0 x + (-2 / 3 : ℝ) * G0 x := by
        funext x; rw [hl x]; ring
      rw [h_eq]
      exact smoothUpTo_lincomb Ω K0 G0 1 (-2 / 3) hK hG
    · have h_eq : mu = G0 := funext hm
      rw [h_eq]
      exact hG
    · intro x hx
      obtain ⟨hGx, hKx⟩ := hpos x hx
      rw [hl x, hm x]
      exact ⟨hGx, by linarith⟩
  · rintro ⟨hL, hM, hpos⟩
    refine ⟨?_, ?_, ?_⟩
    · have h_eq2 : K0 = fun x => 1 * lam x + (2 / 3 : ℝ) * mu x := by
        funext x; rw [hl x, hm x]; ring
      rw [h_eq2]
      exact smoothUpTo_lincomb Ω lam mu 1 (2 / 3) hL hM
    · have h_eq : G0 = mu := funext (fun x => (hm x).symm)
      rw [h_eq]
      exact hM
    · intro x hx
      obtain ⟨hMx, hLamMu⟩ := hpos x hx
      have hGx : 0 < G0 x := by rw [← hm x]; exact hMx
      have hKx : 0 < K0 x := by
        have h_sum : 3 * lam x + 2 * mu x = 3 * K0 x := by rw [hl x, hm x]; ring
        rw [h_sum] at hLamMu
        linarith
      exact ⟨hGx, hKx⟩

abbrev Ambient (Ω : Set X) :=
  Lp V 2 (volume.restrict Ω) × (Fin 3 → Lp V 2 (volume.restrict Ω))

def coordDeriv (f : X → V) (i : Fin 3) (x : X) : V :=
  fderiv ℝ f x (coordVector i)

def SmoothJets (Ω : Set X) : Set (Ambient Ω) :=
  {j | ∃ (f : X → V) (hf : MemLp f 2 (volume.restrict Ω))
      (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω)),
    ContDiff ℝ (⊤ : ℕ∞) f ∧
    j.1 = hf.toLp f ∧ j.2 = fun i => (hd i).toLp (coordDeriv f i)}

def TestJets (Ω : Set X) : Set (Ambient Ω) :=
  {j | ∃ (f : X → V) (hf : MemLp f 2 (volume.restrict Ω))
      (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω)),
    ContDiff ℝ (⊤ : ℕ∞) f ∧ HasCompactSupport f ∧ tsupport f ⊆ Ω ∧
    j.1 = hf.toLp f ∧ j.2 = fun i => (hd i).toLp (coordDeriv f i)}

abbrev H1 (Ω : Set X) := {j : Ambient Ω // j ∈ closure (SmoothJets Ω)}

def HasZeroTrace (Ω : Set X) (u : H1 Ω) : Prop := u.val ∈ closure (TestJets Ω)
def SameTrace (Ω : Set X) (u v : H1 Ω) : Prop := u.val - v.val ∈ closure (TestJets Ω)

lemma coordDeriv_zero (i : Fin 3) : coordDeriv (fun _ => (0 : V)) i = 0 := by
  ext x; dsimp [coordDeriv]; simp

lemma toLp_zero (Ω : Set X) (f : X → V) (hf : MemLp f 2 (volume.restrict Ω)) (hf0 : f = 0) :
    hf.toLp f = 0 := by
  subst hf0; exact MemLp.toLp_zero hf

lemma testJets_zero_mem (Ω : Set X) : (0 : Ambient Ω) ∈ TestJets Ω := by
  dsimp only [TestJets]
  have hf : MemLp (fun _ : X => (0 : V)) 2 (volume.restrict Ω) := MemLp.zero
  have hd : ∀ i, MemLp (coordDeriv (fun _ => (0 : V)) i) 2 (volume.restrict Ω) := by
    intro i; rw [coordDeriv_zero i]; exact MemLp.zero
  have hcs : HasCompactSupport (fun _ : X => (0 : V)) := by
    dsimp [HasCompactSupport, tsupport]; simp
  refine ⟨fun _ => 0, hf, hd, contDiff_const, hcs, ?_, ?_⟩
  · simp [tsupport]
  · constructor
    · exact (toLp_zero Ω (fun _ => 0) hf rfl).symm
    · funext i; exact (toLp_zero Ω (coordDeriv (fun _ => 0) i) (hd i) (coordDeriv_zero i)).symm

theorem sameTrace_refl (Ω : Set X) (u : H1 Ω) : SameTrace Ω u u := by
  dsimp [SameTrace]; rw [sub_self]; exact subset_closure (testJets_zero_mem Ω)

abbrev BoundaryData (Ω : Set X) := Quot (SameTrace Ω)

def trace (Ω : Set X) (u : H1 Ω) : BoundaryData Ω := Quot.mk _ u
def div (Ω : Set X) (u : H1 Ω) (x : X) : ℝ := ∑ i, (u.val.2 i x) i
def strain (Ω : Set X) (u : H1 Ω) (x : X) (i j : Fin 3) : ℝ := ((u.val.2 j x) i + (u.val.2 i x) j) / 2

def energy (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω) : ℝ :=
  ∫ x, ((K0 x - 2 * G0 x / 3) * div Ω u x * div Ω v x +
    2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j)
    ∂(volume.restrict Ω)

theorem energy_eq_lame_form (Ω : Set X) (K0 G0 lam mu : X → ℝ)
    (hl : ∀ x, lam x = K0 x - 2 * G0 x / 3) (hm : ∀ x, mu x = G0 x)
    (u v : H1 Ω) :
    energy Ω K0 G0 u v =
      ∫ x, (lam x * div Ω u x * div Ω v x +
        2 * mu x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j)
        ∂(volume.restrict Ω) := by
  dsimp [energy]
  congr 1
  ext x
  rw [hl x, hm x]

def WeakSolution (Ω : Set X) (K0 G0 : X → ℝ) (u : H1 Ω) : Prop :=
  ∀ v : H1 Ω, HasZeroTrace Ω v → energy Ω K0 G0 u v = 0

def dirichletSolution (Ω : Set X) (K0 G0 : X → ℝ) (f : BoundaryData Ω) : H1 Ω := by
  classical
  exact if h : ∃ u : H1 Ω, trace Ω u = f ∧ WeakSolution Ω K0 G0 u
  then Classical.choose h
  else f.out

def DN (Ω : Set X) (K0 G0 : X → ℝ) : BoundaryData Ω → BoundaryData Ω → ℝ :=
  fun f g => energy Ω K0 G0 (dirichletSolution Ω K0 G0 f) g.out

/-- Главное утверждение — обратная задача Кальдерона для трёхмерной упругости:
восстановление `(K, G)` по оператору Дирихле–Неймана `DN`.

Статус (честно): это **не доказано** в данном проекте. Формальное доказательство
потребовало бы теорем о следах `H¹(Ω) → H^{1/2}(∂Ω)`, глобального неравенства
Корна и CGO-решений Сильвестра–Ульмана/Нахмана для эллиптических краевых задач —
этих разделов в Mathlib4 нет (см. `cut_off_v58.md`, §6.4). В рабочем пространстве
нет импортированного внешнего доказательства этого утверждения; приведённое ниже
определение фиксирует только формулировку. Слабая разрешимость прямой задачи при
коэрцитивности доказана в `tev/L08_Closure/Task05_EllipticWeakSolution.lean`. -/
def MainClaim : Prop :=
  ∀ (Ω : Set X), Domain Ω →
  ∀ (K₁ G₁ K₂ G₂ : X → ℝ),
    Admissible Ω K₁ G₁ → Admissible Ω K₂ G₂ →
    DN Ω K₁ G₁ = DN Ω K₂ G₂ →
    (∀ x ∈ Ω, K₁ x = K₂ x) ∧ (∀ x ∈ Ω, G₁ x = G₂ x)

def divV (u : X → V) (x : X) : ℝ := ∑ i, (fderiv ℝ u x (coordVector i)) i
def laplaceV (u : X → V) (x : X) : V :=
  ∑ j, (∑ i, fderiv ℝ (fun y => fderiv ℝ u y (coordVector i) j) x (coordVector i)) • coordVector j
def gradDiv (u : X → V) (x : X) : V :=
  ∑ j, (fderiv ℝ (divV u) x (coordVector j)) • coordVector j
def lameOperator (K0 G0 : X → ℝ) (u : X → V) (x : X) : V :=
  (K0 x + G0 x / 3) • gradDiv u x + G0 x • laplaceV u x

def poissonRatio (K0 G0 : ℝ) : ℝ := (3 * K0 - 2 * G0) / (2 * (3 * K0 + G0))

theorem poisson_deviation_exact (K0 G0 : ℝ) (hden : 3 * K0 + G0 ≠ 0) :
    poissonRatio K0 G0 - 1/2 = -3 * G0 / (2 * (3 * K0 + G0)) := by
  rw [poissonRatio]; field_simp [hden]; ring

theorem poisson_quasi_incompressible_bound (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 ≤ G0) :
    |poissonRatio K0 G0 - 1/2| ≤ G0 / (2 * K0) := by
  have hden : 0 < 3 * K0 + G0 := by linarith
  have hden_ne : 3 * K0 + G0 ≠ 0 := ne_of_gt hden
  rw [poisson_deviation_exact K0 G0 hden_ne, abs_div]
  have h_num : |-3 * G0| = 3 * G0 := by rw [abs_of_nonpos (by nlinarith)]; ring
  have h_den : |2 * (3 * K0 + G0)| = 2 * (3 * K0 + G0) := abs_of_pos (by linarith)
  rw [h_num, h_den]
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

end

end Tev.L01.ElasticityBoundary
