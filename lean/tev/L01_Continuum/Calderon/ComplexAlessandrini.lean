import Mathlib
import tev.L01_Continuum.Calderon.Alessandrini
import tev.L01_Continuum.Calderon.DirichletSolvability

/-!
# Комплексная форма тождества Алессандрини

Комплексное поле `H¹(Ω; ℂ) = H¹(Ω; ℝ) × H¹(Ω; ℝ)` представляется парой
вещественных полей. Комплексная энергия определяется вещественной
билинейной формой без комплексного сопряжения (в согласии с комплексной
геометрической оптикой):

`complexEnergy Ω K G u v = energy(u.re, v.re) - energy(u.im, v.im)
  + i (energy(u.re, v.im) + energy(u.im, v.re))`.

Слабое решение и оператор Дирихле–Неймана определяются покомпонентно.
Комплексное тождество Алессандрини выводится напрямую из вещественного
`Alessandrini.alessandrini_identity` простым разложением на вещественные
компоненты; интегралы не дублируются.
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

/-- Комплексное поле `H¹(Ω; ℂ)` как пара вещественных полей. -/
structure H1C (Ω : Set X) where
  re : H1 Ω
  im : H1 Ω

/-- Комплексная энергия — вещественная билинейная форма, продолженная на
`H¹(Ω; ℂ) × H¹(Ω; ℂ)` без комплексного сопряжения (как в CGO). -/
def complexEnergy (Ω : Set X) (K G : X → ℝ) (u v : H1C Ω) : ℂ :=
  Complex.mk
    (energy Ω K G u.re v.re - energy Ω K G u.im v.im)
    (energy Ω K G u.re v.im + energy Ω K G u.im v.re)

/-- Слабое решение для комплексного поля: обе вещественные компоненты
являются слабыми решениями. -/
def WeakSolutionC (Ω : Set X) (K G : X → ℝ) (u : H1C Ω) : Prop :=
  WeakSolution Ω K G u.re ∧ WeakSolution Ω K G u.im

/-- Комплексные граничные данные как пара вещественных граничных данных. -/
abbrev BoundaryDataC (Ω : Set X) := BoundaryData Ω × BoundaryData Ω

/-- След комплексного поля. -/
def complexTrace (Ω : Set X) (u : H1C Ω) : BoundaryDataC Ω :=
  (trace Ω u.re, trace Ω u.im)

/-- Комплексный оператор Дирихле–Неймана, продолженный с вещественного
оператора `DN` по вещественной билинейности (без сопряжения). -/
def complexDN (Ω : Set X) (K G : X → ℝ) (f g : BoundaryDataC Ω) : ℂ :=
  Complex.mk
    (DN Ω K G f.1 g.1 - DN Ω K G f.2 g.2)
    (DN Ω K G f.1 g.2 + DN Ω K G f.2 g.1)

/-- Подынтегральная разность в вещественном тождестве Алессандрини. -/
def alessandriniDefectIntegrand (Ω : Set X) (K1 G1 K2 G2 : X → ℝ)
    (u1 u2 : H1 Ω) (x : X) : ℝ :=
  (K1 x - K2 x) * div Ω u1 x * div Ω u2 x +
    2 * (G1 x - G2 x) * (∑ i, ∑ j, strain Ω u1 x i j * strain Ω u2 x i j -
      div Ω u1 x * div Ω u2 x / 3)

/-- Интегрируемость подынтегральной разности Алессандрини следует из
интегрируемости энергий. -/
theorem integrable_alessandriniDefectIntegrand (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (u1 u2 : H1 Ω) :
    Integrable (alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1 u2)
      (volume.restrict Ω) := by
  obtain ⟨hK1, hG1⟩ := continuousOn_of_admissible Ω h1
  obtain ⟨hK2, hG2⟩ := continuousOn_of_admissible Ω h2
  have hI1 := integrable_energyIntegrand Ω hΩ K1 G1 hK1 hG1 u1 u2
  have hI2 := integrable_energyIntegrand Ω hΩ K2 G2 hK2 hG2 u1 u2
  convert hI1.sub hI2 using 1
  ext x
  simp only [Pi.sub_apply, energyIntegrand, alessandriniDefectIntegrand]
  ring

/-- Комплексная подынтегральная разность тождества Алессандрини. -/
def complexAlessandriniIntegrand (Ω : Set X) (K1 G1 K2 G2 : X → ℝ)
    (u1 u2 : H1C Ω) (x : X) : ℂ :=
  Complex.mk
    (alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.re u2.re x -
      alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.im u2.im x)
    (alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.re u2.im x +
      alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.im u2.re x)

/-- Комплексная подынтегральная разность интегрируема. -/
theorem integrable_complexAlessandriniIntegrand (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (u1 u2 : H1C Ω) :
    Integrable (complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2)
      (volume.restrict Ω) := by
  have hrr := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
    u1.re u2.re
  have hii := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
    u1.im u2.im
  have hri := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
    u1.re u2.im
  have hir := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
    u1.im u2.re
  have hre : Integrable (fun x => (complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x).re)
      (volume.restrict Ω) := hrr.sub hii
  have him : Integrable (fun x => (complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x).im)
      (volume.restrict Ω) := hri.add hir
  have hcomb := (hre.ofReal).add ((him.ofReal).const_mul Complex.I)
  convert hcomb using 1
  ext x
  apply Complex.ext <;> simp [complexAlessandriniIntegrand]

/-- **Комплексное тождество Алессандрини**: разность комплексных энергий
двух наборов модулей равна комплексному интегралу от разности подынтегральных
выражений. Выводится напрямую из вещественного
`Alessandrini.alessandrini_identity` по вещественной линейности. -/
theorem complex_alessandrini_identity (Ω : Set X) (hΩ : Domain Ω)
    (K1 G1 K2 G2 : X → ℝ) (h1 : Admissible Ω K1 G1) (h2 : Admissible Ω K2 G2)
    (u1 u2 : H1C Ω) :
    complexEnergy Ω K1 G1 u1 u2 - complexEnergy Ω K2 G2 u1 u2 =
      ∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x
        ∂(volume.restrict Ω) := by
  have hI := integrable_complexAlessandriniIntegrand Ω hΩ K1 G1 K2 G2 h1 h2 u1 u2
  have hre_int :
      (∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x
        ∂(volume.restrict Ω)).re =
      ∫ x, (complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x).re
        ∂(volume.restrict Ω) := by
    simpa [Complex.reCLM_apply] using (Complex.reCLM.integral_comp_comm hI).symm
  have him_int :
      (∫ x, complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x
        ∂(volume.restrict Ω)).im =
      ∫ x, (complexAlessandriniIntegrand Ω K1 G1 K2 G2 u1 u2 x).im
        ∂(volume.restrict Ω) := by
    simpa [Complex.imCLM_apply] using (Complex.imCLM.integral_comp_comm hI).symm
  apply Complex.ext
  · rw [Complex.sub_re, hre_int]
    simp only [complexEnergy, complexAlessandriniIntegrand]
    have hrr := alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u1.re u2.re
    have hii := alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u1.im u2.im
    have hrr' : energy Ω K1 G1 u1.re u2.re - energy Ω K2 G2 u1.re u2.re =
        ∫ x, alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.re u2.re x
          ∂(volume.restrict Ω) := by
      simpa [alessandriniDefectIntegrand] using hrr
    have hii' : energy Ω K1 G1 u1.im u2.im - energy Ω K2 G2 u1.im u2.im =
        ∫ x, alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.im u2.im x
          ∂(volume.restrict Ω) := by
      simpa [alessandriniDefectIntegrand] using hii
    have hrr_int := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
      u1.re u2.re
    have hii_int := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
      u1.im u2.im
    rw [integral_sub hrr_int hii_int, ← hrr', ← hii']
    ring
  · rw [Complex.sub_im, him_int]
    simp only [complexEnergy, complexAlessandriniIntegrand]
    have hri := alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u1.re u2.im
    have hir := alessandrini_identity Ω hΩ K1 G1 K2 G2 h1 h2 u1.im u2.re
    have hri' : energy Ω K1 G1 u1.re u2.im - energy Ω K2 G2 u1.re u2.im =
        ∫ x, alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.re u2.im x
          ∂(volume.restrict Ω) := by
      simpa [alessandriniDefectIntegrand] using hri
    have hir' : energy Ω K1 G1 u1.im u2.re - energy Ω K2 G2 u1.im u2.re =
        ∫ x, alessandriniDefectIntegrand Ω K1 G1 K2 G2 u1.im u2.re x
          ∂(volume.restrict Ω) := by
      simpa [alessandriniDefectIntegrand] using hir
    have hri_int := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
      u1.re u2.im
    have hir_int := integrable_alessandriniDefectIntegrand Ω hΩ K1 G1 K2 G2 h1 h2
      u1.im u2.re
    rw [integral_add hri_int hir_int, ← hri', ← hir']
    ring

/-- Симметрия комплексной энергии. -/
theorem complexEnergy_symm (Ω : Set X) (K G : X → ℝ) (u v : H1C Ω) :
    complexEnergy Ω K G u v = complexEnergy Ω K G v u := by
  have h1 := energy_symm_ds Ω K G u.re v.re
  have h2 := energy_symm_ds Ω K G u.im v.im
  have h3 := energy_symm_ds Ω K G u.re v.im
  have h4 := energy_symm_ds Ω K G u.im v.re
  apply Complex.ext <;> simp [complexEnergy, h1, h2, h3, h4]; ring

/-- Симметрия комплексного DN-оператора. -/
theorem complexDN_symm (Ω : Set X) (hΩ : Domain Ω) (K G : X → ℝ)
    (hKG : Admissible Ω K G) (f g : BoundaryDataC Ω) :
    complexDN Ω K G f g = complexDN Ω K G g f := by
  have h1 := DN_comm_ds Ω hΩ K G hKG f.1 g.1
  have h2 := DN_comm_ds Ω hΩ K G hKG f.2 g.2
  have h3 := DN_comm_ds Ω hΩ K G hKG f.1 g.2
  have h4 := DN_comm_ds Ω hΩ K G hKG f.2 g.1
  apply Complex.ext <;> simp [complexDN, h1, h2, h3, h4]; ring

/-- Комплексная энергия слабого решения равна комплексному `DN` на его следе. -/
theorem complexEnergy_eq_complexDN_of_weakSolution (Ω : Set X) (hΩ : Domain Ω)
    (K G : X → ℝ) (hKG : Admissible Ω K G) (u v : H1C Ω)
    (hW : WeakSolutionC Ω K G u) :
    complexEnergy Ω K G u v = complexDN Ω K G (complexTrace Ω u) (complexTrace Ω v) := by
  have h1 := dn_eq_energy_cross_ds Ω hΩ K G hKG u.re v.re hW.1
  have h2 := dn_eq_energy_cross_ds Ω hΩ K G hKG u.im v.im hW.2
  have h3 := dn_eq_energy_cross_ds Ω hΩ K G hKG u.re v.im hW.1
  have h4 := dn_eq_energy_cross_ds Ω hΩ K G hKG u.im v.re hW.2
  apply Complex.ext <;> simp [complexEnergy, complexDN, complexTrace, h1, h2, h3, h4]

/-- **Мост `DN` ↔ энергия**: при равных операторах Дирихле--Неймана двух наборов
модулей и слабых комплексных решений `u₁`, `u₂` соответствующих задач
комплексный интеграл Алессандрини равен нулю. -/
theorem complex_alessandrini_zero_of_dn_eq (Ω : Set X) (hΩ : Domain Ω)
    (K₁ G₁ K₂ G₂ : X → ℝ) (h₁ : Admissible Ω K₁ G₁) (h₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂) (u₁ u₂ : H1C Ω)
    (hW₁ : WeakSolutionC Ω K₁ G₁ u₁) (hW₂ : WeakSolutionC Ω K₂ G₂ u₂) :
    ∫ x, complexAlessandriniIntegrand Ω K₁ G₁ K₂ G₂ u₁ u₂ x ∂(volume.restrict Ω) = 0 := by
  have hid := complex_alessandrini_identity Ω hΩ K₁ G₁ K₂ G₂ h₁ h₂ u₁ u₂
  rw [← hid]
  have hA : complexEnergy Ω K₁ G₁ u₁ u₂ =
      complexDN Ω K₁ G₁ (complexTrace Ω u₁) (complexTrace Ω u₂) :=
    complexEnergy_eq_complexDN_of_weakSolution Ω hΩ K₁ G₁ h₁ u₁ u₂ hW₁
  have hB : complexEnergy Ω K₂ G₂ u₁ u₂ =
      complexDN Ω K₂ G₂ (complexTrace Ω u₂) (complexTrace Ω u₁) := by
    rw [complexEnergy_symm]
    exact complexEnergy_eq_complexDN_of_weakSolution Ω hΩ K₂ G₂ h₂ u₂ u₁ hW₂
  have hC : complexDN Ω K₂ G₂ (complexTrace Ω u₂) (complexTrace Ω u₁) =
      complexDN Ω K₂ G₂ (complexTrace Ω u₁) (complexTrace Ω u₂) :=
    complexDN_symm Ω hΩ K₂ G₂ h₂ _ _
  have hD : complexDN Ω K₂ G₂ (complexTrace Ω u₁) (complexTrace Ω u₂) =
      complexDN Ω K₁ G₁ (complexTrace Ω u₁) (complexTrace Ω u₂) := by
    simp only [complexDN, hDN]
  rw [hA, hB, hC, hD, sub_self]

end

end Tev.L01.Continuum.Calderon
