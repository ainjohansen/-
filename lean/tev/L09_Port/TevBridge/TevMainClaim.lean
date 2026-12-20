import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L09_Port.OAI.MathematicalPhysics.Elasticity.Uniqueness

/-!
# Мост: `MainClaim` проекта tev из `OAI.Elasticity.global_uniqueness`

Файл связывает две независимые формализации обратной задачи Кальдерона для
изотропной упругости:

* `Tev.L01.ElasticityBoundary` (`main-repo/lean/tev/L01_Continuum/ElasticityBoundary.lean`)
  — наша формулировка в параметрах `(K, G)` (объёмный и сдвиговый модули);
* `OAI.Elasticity` (`main-repo/lean/port/OAI/MathematicalPhysics/Elasticity/`)
  — порт формализации из openai/math в параметрах Ламэ `(λ, μ)`, с доказанной
  теоремой `OAI.Elasticity.global_uniqueness : OAI.Elasticity.MainClaim`.

Соответствие определений (одинаковые тела определений, разные пространства имён):

| tev                                | OAI                                  |
|------------------------------------|--------------------------------------|
| `X`, `V`                           | `X`, `V`                             |
| `SmoothBoundary`                   | `SmoothBoundary`                     |
| `Domain`                           | `Domain` (= `SourceDomain`)          |
| `SmoothUpTo`                       | `SmoothUpTo`                         |
| `Admissible Ω K G`                 | `Admissible Ω λ μ` при `λ = K − 2G/3`, `μ = G` |
| `Ambient`, `SmoothJets`, `TestJets`, `H1` | одноимённые |
| `HasZeroTrace`, `SameTrace`, `BoundaryData`, `trace` | одноимённые |
| `div`, `strain`                     | одноимённые                          |
| `energy Ω K G`                     | `energy Ω λ μ` при `λ = K − 2G/3`, `μ = G` |
| `WeakSolution`, `dirichletSolution`, `DN` | одноимённые                   |
| `MainClaim`                        | `MainClaim`                          |

Расхождения только в модулях: у нас положительность задаётся как
`0 < G x ∧ 0 < K x`, у них — как `0 < μ x ∧ 0 < 3λ x + 2μ x`; при подстановке
`λ = K − 2G/3`, `μ = G` это одно и то же условие, так как
`3(K − 2G/3) + 2G = 3K`.

Основной результат: `mainclaim_of_oai` — наша `MainClaim` из
`OAI.Elasticity.MainClaim` (то есть из `OAI.Elasticity.global_uniqueness`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace TevBridge

noncomputable section
open MeasureTheory Set
open scoped BigOperators
open Tev.L01.ElasticityBoundary

/-! ## Согласование доменов -/

/-- `Domain` в смысле OAI из нашего `Domain`: тела определений совпадают. -/
theorem oai_domain_of_domain (Ω : Set X) (h : Domain Ω) :
    OAI.Elasticity.Domain Ω :=
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2⟩

/-- `Domain` в нашем смысле из `Domain` OAI. -/
theorem domain_of_oai_domain (Ω : Set X) (h : OAI.Elasticity.Domain Ω) :
    Domain Ω :=
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2⟩

/-! ## Согласование допустимых коэффициентов -/

/-- Линейная комбинация функций, гладких вплоть до границы, в смысле OAI. -/
theorem oai_smoothUpTo_lincomb (Ω : Set X) (f g : X → ℝ) (a b : ℝ)
    (hf : OAI.Elasticity.SmoothUpTo Ω f) (hg : OAI.Elasticity.SmoothUpTo Ω g) :
    OAI.Elasticity.SmoothUpTo Ω (fun x => a * f x + b * g x) := by
  obtain ⟨U, hUo, hUc, hfU⟩ := hf
  obtain ⟨W, hWo, hWc, hgW⟩ := hg
  refine ⟨U ∩ W, hUo.inter hWo, fun x hx => ⟨hUc hx, hWc hx⟩, ?_⟩
  have hf' : ContDiffOn ℝ (⊤ : ℕ∞) (fun x => a * f x) (U ∩ W) :=
    (hfU.mono inter_subset_left).const_smul a
  have hg' : ContDiffOn ℝ (⊤ : ℕ∞) (fun x => b * g x) (U ∩ W) :=
    (hgW.mono inter_subset_right).const_smul b
  exact hf'.add hg'

/-- Наш `Admissible Ω K G` влечёт `Admissible Ω (K − 2G/3) G` OAI. -/
theorem oai_admissible_of_admissible (Ω : Set X) (K G : X → ℝ)
    (h : Admissible Ω K G) :
    OAI.Elasticity.Admissible Ω (lamFromBulk K G) G := by
  obtain ⟨hK, hG, hpos⟩ := h
  refine ⟨?_, hG, ?_⟩
  · have h_eq : lamFromBulk K G = fun x => 1 * K x + (-2 / 3 : ℝ) * G x := by
      funext x; dsimp [lamFromBulk]; ring
    rw [h_eq]
    exact oai_smoothUpTo_lincomb Ω K G 1 (-2 / 3) hK hG
  · intro x hx
    obtain ⟨hGx, hKx⟩ := hpos x hx
    refine ⟨hGx, ?_⟩
    have h3 : 3 * lamFromBulk K G x + 2 * G x = 3 * K x := by
      dsimp [lamFromBulk]; ring
    rw [h3]
    linarith

/-- `Admissible Ω (K − 2G/3) G` OAI влечёт наш `Admissible Ω K G`. -/
theorem admissible_of_oai_admissible (Ω : Set X) (K G : X → ℝ)
    (h : OAI.Elasticity.Admissible Ω (lamFromBulk K G) G) :
    Admissible Ω K G := by
  obtain ⟨hL, hG, hpos⟩ := h
  refine ⟨?_, hG, ?_⟩
  · have h_eq : K = fun x => 1 * lamFromBulk K G x + (2 / 3 : ℝ) * G x := by
      funext x; dsimp [lamFromBulk]; ring
    rw [h_eq]
    exact smoothUpTo_lincomb Ω (lamFromBulk K G) G 1 (2 / 3) hL hG
  · intro x hx
    obtain ⟨hGx, hLamMu⟩ := hpos x hx
    have h3 : 3 * lamFromBulk K G x + 2 * G x = 3 * K x := by
      dsimp [lamFromBulk]; ring
    rw [h3] at hLamMu
    exact ⟨hGx, by linarith⟩

/-! ## Согласование энергии, слабых решений и DN -/

/-- Энергия в параметрах `(K, G)` совпадает с энергией OAI в параметрах
`(λ, μ)` при `λ = K − 2G/3`, `μ = G`. -/
theorem energy_eq_oai (Ω : Set X) (K G : X → ℝ) (u v : H1 Ω) :
    energy Ω K G u v = OAI.Elasticity.energy Ω (lamFromBulk K G) G u v := by
  apply integral_congr_ae
  filter_upwards with x
  rfl

/-- Слабое решение в наших параметрах эквивалентно слабому решению OAI. -/
theorem weakSolution_iff (Ω : Set X) (K G : X → ℝ) (u : H1 Ω) :
    WeakSolution Ω K G u ↔ OAI.Elasticity.WeakSolution Ω (lamFromBulk K G) G u := by
  constructor
  · intro h v hv
    have he : OAI.Elasticity.energy Ω (lamFromBulk K G) G u v = energy Ω K G u v :=
      (energy_eq_oai Ω K G u v).symm
    rw [he]
    exact h v hv
  · intro h v hv
    have he : energy Ω K G u v = OAI.Elasticity.energy Ω (lamFromBulk K G) G u v :=
      energy_eq_oai Ω K G u v
    rw [he]
    exact h v hv

/-- Совпадение DN-операторов: наш `DN Ω K G` равен `DN Ω (K − 2G/3) G` OAI.

Доказательство: `dirichletSolution` OAI — слабое решение с заданным следом,
а наше `dirichletSolution` при тех же данных есть слабое решение OAI с тем же
следом (эквивалентность слабых решений выше), значит по единственности
(`solution_eq_dirichlet`) они совпадают как элементы `H1`; энергии же
совпадают поточечно (`energy_eq_oai`). -/
theorem DN_eq_oai (Ω : Set X) (K G : X → ℝ) (hO : IsOpen Ω)
    (hB : Bornology.IsBounded Ω)
    (ha : OAI.Elasticity.Admissible Ω (lamFromBulk K G) G) :
    DN Ω K G = OAI.Elasticity.DN Ω (lamFromBulk K G) G := by
  funext f g
  have hspec := OAI.Elasticity.dirichletSolution_spec ha hO hB f
  have hex : ∃ u, trace Ω u = f ∧ WeakSolution Ω K G u :=
    ⟨OAI.Elasticity.dirichletSolution Ω (lamFromBulk K G) G f, hspec.1,
      (weakSolution_iff Ω K G _).mpr hspec.2⟩
  have hspecT : trace Ω (dirichletSolution Ω K G f) = f ∧
      WeakSolution Ω K G (dirichletSolution Ω K G f) := by
    rw [dirichletSolution, dite_eq_left hex]
    exact Classical.choose_spec hex
  have hu : OAI.Elasticity.WeakSolution Ω (lamFromBulk K G) G
      (dirichletSolution Ω K G f) :=
    (weakSolution_iff Ω K G _).mp hspecT.2
  have hEqSol : dirichletSolution Ω K G f =
      OAI.Elasticity.dirichletSolution Ω (lamFromBulk K G) G f := by
    have htr : OAI.Elasticity.trace Ω (dirichletSolution Ω K G f) = f := hspecT.1
    have hsol := OAI.Elasticity.solution_eq_dirichlet ha hO hB hu
    rwa [htr] at hsol
  calc
    DN Ω K G f g = energy Ω K G (dirichletSolution Ω K G f) g.out := rfl
    _ = OAI.Elasticity.energy Ω (lamFromBulk K G) G
          (dirichletSolution Ω K G f) g.out := energy_eq_oai Ω K G _ _
    _ = OAI.Elasticity.energy Ω (lamFromBulk K G) G
          (OAI.Elasticity.dirichletSolution Ω (lamFromBulk K G) G f) g.out := by
        rw [hEqSol]
    _ = OAI.Elasticity.DN Ω (lamFromBulk K G) G f g := rfl

/-! ## Основной мост -/

/-- Наша `MainClaim` следует из `OAI.Elasticity.MainClaim`
(в частности, из `OAI.Elasticity.global_uniqueness`). -/
theorem mainclaim_of_oai (hM : OAI.Elasticity.MainClaim) : MainClaim := by
  intro Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
  have hΩO : OAI.Elasticity.Domain Ω := oai_domain_of_domain Ω hΩ
  have ha₁O : OAI.Elasticity.Admissible Ω (lamFromBulk K₁ G₁) G₁ :=
    oai_admissible_of_admissible Ω K₁ G₁ ha₁
  have ha₂O : OAI.Elasticity.Admissible Ω (lamFromBulk K₂ G₂) G₂ :=
    oai_admissible_of_admissible Ω K₂ G₂ ha₂
  have hDNO : OAI.Elasticity.DN Ω (lamFromBulk K₁ G₁) G₁ =
      OAI.Elasticity.DN Ω (lamFromBulk K₂ G₂) G₂ := by
    rw [← DN_eq_oai Ω K₁ G₁ hΩ.1 hΩ.2.2.1 ha₁O,
      ← DN_eq_oai Ω K₂ G₂ hΩ.1 hΩ.2.2.1 ha₂O]
    exact hDN
  obtain ⟨hl, hm⟩ := hM Ω hΩO _ _ _ _ ha₁O ha₂O hDNO
  constructor
  · intro x hx
    have h1 := hl x hx
    have h2 := hm x hx
    dsimp [lamFromBulk] at h1
    linarith
  · exact hm

/-- Итоговая теорема: наша `MainClaim` доказана через
`OAI.Elasticity.global_uniqueness`. -/
theorem mainclaim : MainClaim :=
  mainclaim_of_oai OAI.Elasticity.global_uniqueness

end

end TevBridge
