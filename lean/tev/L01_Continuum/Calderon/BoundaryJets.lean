import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.Alessandrini

/-!
# Фаза C.3: граничные струи Кона–Фогелиуса

Этот файл фиксирует объекты фазы C.3 плана:

* локализованный высокочастотный граничный пакет
  `u_N(x) = η(x) · a · e^{iNψ(x)}` около точки `x₀ ∈ ∂Ω`;
* единственность граничных значений модулей `K`, `G` по оператору `DN`;
* единственность всех граничных струй;
* аналитическое продолжение и единственность в аналитическом случае.

Пакет определён как функция `X → Fin 3 → ℂ`: осцилляция `e^{iNψ}` комплексная,
а вещественное пространство `V = X` удобно получать взятием вещественной части
`η(x) cos(Nψ(x)) • a`. Именно эта вещественная версия дальше упаковывается в
`Ambient Ω` и в `H1 Ω`. Комплексная версия используется для гладкости и носителя.

Все утверждения, помеченные `sorry`, сопровождаются комментарием с указанием
недостающего звена.
-/
set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ## 0. Определения и элементарные свойства граничных струй -/

/-- Фазовая осцилляция `e^{i N ψ}`. -/
def phase (ψ : X → ℝ) (N : ℝ) (x : X) : ℂ :=
  Complex.exp (Complex.I * (N * ψ x : ℂ))

/-- Комплекснозначный cutoff `η`, поднятый в `ℂ`. -/
def cutoff (η : X → ℝ) (x : X) : ℂ := (η x : ℂ)

/-- Комплексный вектор амплитуды, отвечающий вещественному `a : X`. -/
def jetAmplitude (a : X) : Fin 3 → ℂ := fun i => (a i : ℂ)

/-- Локализованный высокочастотный граничный пакет
`u_N(x) = η(x) · a · e^{i N ψ(x)}` в комплексной векторной записи. -/
def localizedJet (η ψ : X → ℝ) (a : X) (N : ℝ) : X → Fin 3 → ℂ :=
  fun x i => cutoff η x * phase ψ N x * jetAmplitude a i

/-- Вещественная векторная версия пакета:
`η(x) cos(N ψ(x)) · a`. Она нужна для пространств `Ambient Ω` и `H1 Ω`. -/
def localizedJetRe (η ψ : X → ℝ) (a : X) (N : ℝ) : X → V :=
  fun x => (η x * Real.cos (N * ψ x)) • a

@[simp]
lemma phase_zero (ψ : X → ℝ) (x : X) : phase ψ 0 x = 1 := by
  simp [phase]

lemma phase_ne_zero (ψ : X → ℝ) (N : ℝ) (x : X) : phase ψ N x ≠ 0 :=
  Complex.exp_ne_zero _

lemma localizedJet_apply (η ψ : X → ℝ) (a : X) (N : ℝ) (x : X) (i : Fin 3) :
    localizedJet η ψ a N x i = (η x : ℂ) * phase ψ N x * (a i : ℂ) := rfl

lemma localizedJetRe_apply (η ψ : X → ℝ) (a : X) (N : ℝ) (x : X) :
    localizedJetRe η ψ a N x = (η x * Real.cos (N * ψ x)) • a := rfl

/-! ## 1. Гладкость -/

lemma contDiff_phase {ψ : X → ℝ} (hψ : ContDiff ℝ (⊤ : ℕ∞) ψ) (N : ℝ) :
    ContDiff ℝ (⊤ : ℕ∞) (phase ψ N) := by
  unfold phase
  have h1 : ContDiff ℝ (⊤ : ℕ∞) fun x : X => N * ψ x := contDiff_const.mul hψ
  have h2 : ContDiff ℝ (⊤ : ℕ∞) fun x : X => (N * ψ x : ℂ) := by
    have h := Complex.ofRealCLM.contDiff.comp h1
    convert h using 1
    ext x
    simp only [Function.comp_apply, Complex.ofRealCLM_apply]
    push_cast
    ring
  exact (contDiff_const.mul h2).cexp

lemma contDiff_localizedJet {η ψ : X → ℝ} (hη : ContDiff ℝ (⊤ : ℕ∞) η)
    (hψ : ContDiff ℝ (⊤ : ℕ∞) ψ) (a : X) (N : ℝ) :
    ContDiff ℝ (⊤ : ℕ∞) (localizedJet η ψ a N) := by
  rw [contDiff_pi]
  intro i
  have hηc : ContDiff ℝ (⊤ : ℕ∞) fun x : X => (η x : ℂ) :=
    Complex.ofRealCLM.contDiff.comp hη
  have hph : ContDiff ℝ (⊤ : ℕ∞) (phase ψ N) := contDiff_phase hψ N
  have hampl : ContDiff ℝ (⊤ : ℕ∞) fun _ : X => (a i : ℂ) := contDiff_const
  exact (hηc.mul hph).mul hampl

lemma contDiff_localizedJetRe {η ψ : X → ℝ} (hη : ContDiff ℝ (⊤ : ℕ∞) η)
    (hψ : ContDiff ℝ (⊤ : ℕ∞) ψ) (a : X) (N : ℝ) :
    ContDiff ℝ (⊤ : ℕ∞) (localizedJetRe η ψ a N) := by
  unfold localizedJetRe
  have h1 : ContDiff ℝ (⊤ : ℕ∞) fun x : X => η x * Real.cos (N * ψ x) :=
    hη.mul (Real.contDiff_cos.comp (contDiff_const.mul hψ))
  exact h1.smul contDiff_const

/-! ## 2. Носитель -/

lemma support_localizedJet_subset (η ψ : X → ℝ) (a : X) (N : ℝ) :
    Function.support (localizedJet η ψ a N) ⊆ Function.support η := by
  intro x hx
  simp only [Function.mem_support] at hx ⊢
  intro hη
  apply hx
  funext i
  simp [localizedJet, cutoff, jetAmplitude, hη]

lemma support_localizedJetRe_subset (η ψ : X → ℝ) (a : X) (N : ℝ) :
    Function.support (localizedJetRe η ψ a N) ⊆ Function.support η := by
  intro x hx
  simp only [Function.mem_support] at hx ⊢
  intro hη
  apply hx
  simp [localizedJetRe, hη]

lemma tsupport_localizedJet_subset (η ψ : X → ℝ) (a : X) (N : ℝ) :
    tsupport (localizedJet η ψ a N) ⊆ tsupport η := by
  simpa only [tsupport] using
    closure_mono (support_localizedJet_subset η ψ a N)

lemma tsupport_localizedJetRe_subset (η ψ : X → ℝ) (a : X) (N : ℝ) :
    tsupport (localizedJetRe η ψ a N) ⊆ tsupport η := by
  simpa only [tsupport] using
    closure_mono (support_localizedJetRe_subset η ψ a N)

lemma hasCompactSupport_localizedJet {η : X → ℝ} (hη : HasCompactSupport η)
    (ψ : X → ℝ) (a : X) (N : ℝ) :
    HasCompactSupport (localizedJet η ψ a N) :=
  hη.mono (support_localizedJet_subset η ψ a N)

lemma hasCompactSupport_localizedJetRe {η : X → ℝ} (hη : HasCompactSupport η)
    (ψ : X → ℝ) (a : X) (N : ℝ) :
    HasCompactSupport (localizedJetRe η ψ a N) :=
  hη.mono (support_localizedJetRe_subset η ψ a N)


/-! ## 3. Упаковка пакета в `Ambient Ω` и `H1 Ω` -/

/-- Упаковка поля `f` и его координатных производных в элемент `Ambient Ω`. -/
def jetAmbient (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω)) : Ambient Ω :=
  (hf.toLp f, fun i => (hd i).toLp (coordDeriv f i))

@[simp]
lemma jetAmbient_fst (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω)) :
    (jetAmbient Ω f hf hd).1 = hf.toLp f := rfl

@[simp]
lemma jetAmbient_snd (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω)) :
    (jetAmbient Ω f hf hd).2 = fun i => (hd i).toLp (coordDeriv f i) := rfl

theorem jetAmbient_mem_smoothJets (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcont : ContDiff ℝ (⊤ : ℕ∞) f) :
    jetAmbient Ω f hf hd ∈ SmoothJets Ω :=
  ⟨f, hf, hd, hcont, rfl, rfl⟩

theorem jetAmbient_mem_testJets (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcont : ContDiff ℝ (⊤ : ℕ∞) f) (hcs : HasCompactSupport f) (hΩ : tsupport f ⊆ Ω) :
    jetAmbient Ω f hf hd ∈ TestJets Ω :=
  ⟨f, hf, hd, hcont, hcs, hΩ, rfl, rfl⟩

theorem testJets_subset_smoothJets (Ω : Set X) : TestJets Ω ⊆ SmoothJets Ω := by
  rintro j ⟨f, hf, hd, hcont, -, -, h1, h2⟩
  exact ⟨f, hf, hd, hcont, h1, h2⟩

/-- Элемент `H1 Ω`, построенный из гладкого поля и его `L²`-производных. -/
def jetH1 (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcont : ContDiff ℝ (⊤ : ℕ∞) f) : H1 Ω :=
  ⟨jetAmbient Ω f hf hd,
    subset_closure (jetAmbient_mem_smoothJets Ω f hf hd hcont)⟩

@[simp]
lemma jetH1_val (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcont : ContDiff ℝ (⊤ : ℕ∞) f) :
    (jetH1 Ω f hf hd hcont).val = jetAmbient Ω f hf hd := rfl

theorem jetH1_hasZeroTrace_of_mem_testJets (Ω : Set X) (f : X → V)
    (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hcont : ContDiff ℝ (⊤ : ℕ∞) f)
    (h : jetAmbient Ω f hf hd ∈ TestJets Ω) :
    HasZeroTrace Ω (jetH1 Ω f hf hd hcont) :=
  subset_closure h

/-- Нулевой след на `∂Ω` для элемента `Ambient Ω` (без упаковки в `H1 Ω`). -/
def HasZeroAmbientTrace (Ω : Set X) (j : Ambient Ω) : Prop :=
  j ∈ closure (TestJets Ω)

theorem hasZeroAmbientTrace_of_mem_testJets {Ω : Set X} {j : Ambient Ω}
    (h : j ∈ TestJets Ω) : HasZeroAmbientTrace Ω j :=
  subset_closure h

/-- **C.3.1, доказанная часть.** Локализованный пакет `u_N = η · a · e^{iNψ}`
гладок, имеет носитель внутри `supp η`, и если `tsupport η ⊆ Ω`, то его
вещественная версия даёт элемент `TestJets Ω` (а значит, и элемент `H1 Ω`
с нулевым следом). Нетривиальность следа при граничной локализации
сформулирована отдельно в `boundary_localized_jet_trace_nontrivial`. -/
theorem boundary_localized_jet
    (Ω : Set X) (η ψ : X → ℝ) (a : X) (N : ℝ)
    (hη : ContDiff ℝ (⊤ : ℕ∞) η) (hψ : ContDiff ℝ (⊤ : ℕ∞) ψ)
    (hηc : HasCompactSupport η) (hηΩ : tsupport η ⊆ Ω)
    (hf : MemLp (localizedJetRe η ψ a N) 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv (localizedJetRe η ψ a N) i) 2 (volume.restrict Ω)) :
    ContDiff ℝ (⊤ : ℕ∞) (localizedJet η ψ a N) ∧
      ContDiff ℝ (⊤ : ℕ∞) (localizedJetRe η ψ a N) ∧
      HasCompactSupport (localizedJet η ψ a N) ∧
      HasCompactSupport (localizedJetRe η ψ a N) ∧
      tsupport (localizedJet η ψ a N) ⊆ Ω ∧
      tsupport (localizedJetRe η ψ a N) ⊆ Ω ∧
      jetAmbient Ω (localizedJetRe η ψ a N) hf hd ∈ TestJets Ω ∧
      HasZeroTrace Ω (jetH1 Ω (localizedJetRe η ψ a N) hf hd
        (contDiff_localizedJetRe hη hψ a N)) := by
  have hcont := contDiff_localizedJet hη hψ a N
  have hcontRe := contDiff_localizedJetRe hη hψ a N
  have hcs := hasCompactSupport_localizedJet hηc ψ a N
  have hcsRe := hasCompactSupport_localizedJetRe hηc ψ a N
  have hts : tsupport (localizedJet η ψ a N) ⊆ Ω :=
    (tsupport_localizedJet_subset η ψ a N).trans hηΩ
  have htsRe : tsupport (localizedJetRe η ψ a N) ⊆ Ω :=
    (tsupport_localizedJetRe_subset η ψ a N).trans hηΩ
  have htest : jetAmbient Ω (localizedJetRe η ψ a N) hf hd ∈ TestJets Ω :=
    jetAmbient_mem_testJets Ω _ hf hd hcontRe hcsRe htsRe
  exact ⟨hcont, hcontRe, hcs, hcsRe, hts, htsRe, htest,
    jetH1_hasZeroTrace_of_mem_testJets Ω _ hf hd hcontRe htest⟩

/-- В точке `x₀` с `ψ x₀ = 0` вещественный пакет равен `η x₀ • a`, поэтому он
ненулевой при `η x₀ ≠ 0` и `a ≠ 0`. -/
lemma localizedJetRe_ne_zero_of {η ψ : X → ℝ} {a : X} {N : ℝ} {x₀ : X}
    (hη : η x₀ ≠ 0) (hψ : ψ x₀ = 0) (ha : a ≠ 0) :
    localizedJetRe η ψ a N x₀ ≠ 0 := by
  simp [localizedJetRe, hη, hψ, ha]

/-- **C.3.1, граничная нетривиальность.** Если `x₀ ∈ ∂Ω`, `η x₀ ≠ 0`,
`ψ x₀ = 0`, `a ≠ 0` и `N ≠ 0`, то пакет, локализованный у границы, имеет
ненулевой след и не лежит в замыкании `TestJets Ω`.

Здесь `τ : Ambient Ω →L[ℝ] ℝ` — функционал следа, который в проекте
отсутствует (в Mathlib нет оператора следа `H¹(Ω) → H^{1/2}(∂Ω)`). Внешняя
формализация (теория следов) находится в `github.com/openai/math`,
`lean/OAI/MathematicalPhysics/Elasticity/` (`BoundaryData.lean`,
`BoundaryValues.lean`). Если `τ` обращается в нуль на `closure (TestJets Ω)`,
но не на пакете, то пакет не лежит в замыкании. -/
theorem boundary_localized_jet_trace_nontrivial
    (Ω : Set X) (x₀ : X) (_hx₀ : x₀ ∈ frontier Ω)
    (η ψ : X → ℝ) (a : X) (N : ℝ)
    (_hη : ContDiff ℝ (⊤ : ℕ∞) η) (_hη₀ : η x₀ ≠ 0)
    (_hψ : ContDiff ℝ (⊤ : ℕ∞) ψ) (_hψ₀ : ψ x₀ = 0)
    (_ha : a ≠ 0) (_hN : N ≠ 0)
    (hf : MemLp (localizedJetRe η ψ a N) 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv (localizedJetRe η ψ a N) i) 2 (volume.restrict Ω))
    (τ : Ambient Ω →L[ℝ] ℝ)
    (hτ : ∀ v ∈ closure (TestJets Ω), τ v = 0)
    (hτj : τ (jetAmbient Ω (localizedJetRe η ψ a N) hf hd) ≠ 0) :
    ¬ HasZeroAmbientTrace Ω (jetAmbient Ω (localizedJetRe η ψ a N) hf hd) :=
  fun hmem => hτj (hτ _ hmem)


/-! ## 3.5. Поляризационное расщепление плотности энергии

Для поля `u(x) = psi(x) • a` (с `b = grad psi`) тензор деформаций
`eps_ij = (a_i b_j + a_j b_i)/2`, дивергенция `div u = a . b`, а плотность
энергии

`E = (K - 2G/3)(a . b)^2 + 2G ‖eps(a, b)‖^2`.

Поперечная поляризация (`a ⟂ b`) убивает объёмный член, оставляя `2G ‖eps‖^2`;
продольная (`a = b`) даёт `(K + 4G/3) ‖b‖^4`. -/

/-- Тензор малых деформаций поля `u(x) = psi(x) • a`:
`eps_ij = (a_i b_j + a_j b_i)/2`, где `b = grad psi`. -/
def strainTensor (a b : X) (i j : Fin 3) : ℝ := (a i * b j + a j * b i) / 2

/-- Плотность энергии упругости в точке:
`E = (K - 2G/3)(a . b)^2 + 2G ‖eps(a, b)‖^2`. -/
def energyDensity (K G : ℝ) (a b : X) : ℝ :=
  (K - 2 * G / 3) * (∑ i, a i * b i) ^ 2
    + 2 * G * ∑ i, ∑ j, (strainTensor a b i j) ^ 2

/-- **Поперечная мода.** При `a . grad psi = 0` остаётся чисто сдвиговая часть:
`E = 2G ‖eps(a, grad psi)‖^2`. -/
theorem energy_integrand_transverse (K G : ℝ) (a b : X)
    (hab : ∑ i, a i * b i = 0) :
    energyDensity K G a b = 2 * G * ∑ i, ∑ j, (strainTensor a b i j) ^ 2 := by
  simp [energyDensity, hab]

/-- **Продольная мода.** При `a = grad psi = b` плотность энергии равна
`(K + 4G/3) ‖b‖^4`. -/
theorem energy_integrand_longitudinal (K G : ℝ) (b : X) :
    energyDensity K G b b = (K + 4 * G / 3) * ‖b‖ ^ 4 := by
  have hdot : ∑ i, b i * b i = ‖b‖ ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq b]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hstr : ∑ i, ∑ j, (strainTensor b b i j) ^ 2 = ‖b‖ ^ 4 := by
    have hpt : ∀ i j : Fin 3, (strainTensor b b i j) ^ 2 = (b i) ^ 2 * (b j) ^ 2 := by
      intro i j
      simp only [strainTensor]
      ring
    calc ∑ i, ∑ j, (strainTensor b b i j) ^ 2
        = ∑ i, ∑ j, (b i) ^ 2 * (b j) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro j _
          exact hpt i j
      _ = ∑ i, (b i) ^ 2 * ∑ j, (b j) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.mul_sum]
      _ = (∑ i, (b i) ^ 2) * ∑ j, (b j) ^ 2 := by
          rw [Finset.sum_mul]
      _ = ‖b‖ ^ 4 := by
          rw [← EuclideanSpace.real_norm_sq_eq b]
          ring
  rw [energyDensity, hdot, hstr]
  ring

/-! ## 4. Единственность граничных значений `K` и `G` -/

/-- Совпадение граничных значений двух скалярных полей на `frontier Ω`. -/
def BoundaryValuesEq (Ω : Set X) (K1 K2 : X → ℝ) : Prop :=
  ∀ x ∈ frontier Ω, K1 x = K2 x

theorem eqOn_closure_of_continuousOn (Ω : Set X) {f g : X → ℝ}
    (h : ∀ x ∈ Ω, f x = g x)
    (hf : ContinuousOn f (closure Ω)) (hg : ContinuousOn g (closure Ω)) :
    ∀ x ∈ closure Ω, f x = g x :=
  Set.EqOn.of_subset_closure h hf hg subset_closure (subset_refl _)

theorem boundaryValuesEq_of_eqOn_closure (Ω : Set X) {K1 K2 : X → ℝ}
    (h : ∀ x ∈ closure Ω, K1 x = K2 x) :
    BoundaryValuesEq Ω K1 K2 :=
  fun x hx => h x (frontier_subset_closure hx)

/-! ## 5. Единственность всех граничных струй -/

/-- Совпадение всех итерированных производных двух скалярных полей
на `frontier Ω`. -/
def AllBoundaryJetsEq (Ω : Set X) (K1 K2 : X → ℝ) : Prop :=
  ∀ n : ℕ, ∀ x ∈ frontier Ω, iteratedFDeriv ℝ n K1 x = iteratedFDeriv ℝ n K2 x

theorem iteratedFDeriv_eq_of_eventuallyEq {f g : X → ℝ} {x : X}
    (h : f =ᶠ[𝓝 x] g) (n : ℕ) :
    iteratedFDeriv ℝ n f x = iteratedFDeriv ℝ n g x :=
  (Filter.EventuallyEq.iteratedFDeriv ℝ h n).self_of_nhds

theorem allBoundaryJetsEq_of_eventuallyEq (Ω : Set X) {K1 K2 : X → ℝ}
    (h : ∀ x ∈ frontier Ω, K1 =ᶠ[𝓝 x] K2) :
    AllBoundaryJetsEq Ω K1 K2 :=
  fun n x hx => iteratedFDeriv_eq_of_eventuallyEq (h x hx) n

theorem allBoundaryJetsEq_of_eqOn_open (Ω U : Set X) (hU : IsOpen U)
    (hUc : frontier Ω ⊆ U) {K1 K2 : X → ℝ} (h : EqOn K1 K2 U) :
    AllBoundaryJetsEq Ω K1 K2 := by
  apply allBoundaryJetsEq_of_eventuallyEq
  intro x hx
  exact h.eventuallyEq_of_mem (hU.mem_nhds (hUc hx))

/-- Если все итерированные производные совпадают внутри `Ω`, а `K₁`, `K₂`
гладки в открытой окрестности `closure Ω`, то они совпадают и на `frontier Ω`
по непрерывности. Это вещественная часть C.3.3, не использующая `DN`. -/
theorem allBoundaryJetsEq_of_contDiffOn
    (Ω U : Set X) (hU : IsOpen U) (hΩU : closure Ω ⊆ U)
    {K1 K2 : X → ℝ}
    (hK1 : ContDiffOn ℝ (⊤ : ℕ∞) K1 U) (hK2 : ContDiffOn ℝ (⊤ : ℕ∞) K2 U)
    (h : ∀ n : ℕ, ∀ x ∈ Ω, iteratedFDeriv ℝ n K1 x = iteratedFDeriv ℝ n K2 x) :
    AllBoundaryJetsEq Ω K1 K2 := by
  intro n x hx
  have hk : (n : WithTop ℕ∞) ≤ ((⊤ : ℕ∞) : WithTop ℕ∞) :=
    WithTop.coe_le_coe.mpr le_top
  have hc1 : ContinuousOn (iteratedFDeriv ℝ n K1) (closure Ω) :=
    (ContinuousOn.continuousOn_iteratedFDeriv hK1 hU hk).mono hΩU
  have hc2 : ContinuousOn (iteratedFDeriv ℝ n K2) (closure Ω) :=
    (ContinuousOn.continuousOn_iteratedFDeriv hK2 hU hk).mono hΩU
  have hEq : ∀ y ∈ Ω, iteratedFDeriv ℝ n K1 y = iteratedFDeriv ℝ n K2 y :=
    fun y hy => h n y hy
  exact Set.EqOn.of_subset_closure (s := Ω) (t := closure Ω) hEq hc1 hc2
    subset_closure (subset_refl _) (frontier_subset_closure hx)


/-- Если `K₁ = K₂` внутри открытой области `Ω` и оба поля гладки в открытой
окрестности `closure Ω`, то все граничные струи совпадают. -/
theorem allBoundaryJetsEq_of_eqOn_interior
    (Ω : Set X) (hΩ : IsOpen Ω) (U : Set X) (hU : IsOpen U) (hΩU : closure Ω ⊆ U)
    {K1 K2 : X → ℝ}
    (hK1 : ContDiffOn ℝ (⊤ : ℕ∞) K1 U) (hK2 : ContDiffOn ℝ (⊤ : ℕ∞) K2 U)
    (h : ∀ x ∈ Ω, K1 x = K2 x) :
    AllBoundaryJetsEq Ω K1 K2 := by
  apply allBoundaryJetsEq_of_contDiffOn Ω U hU hΩU hK1 hK2
  intro n x hx
  exact iteratedFDeriv_eq_of_eventuallyEq
    (Set.EqOn.eventuallyEq_of_mem (fun y hy => h y hy) (hΩ.mem_nhds hx)) n

/-- Условная версия C.3.3: если `K₁ = K₂` и `G₁ = G₂` на открытом множестве,
содержащем `frontier Ω`, то все граничные струи совпадают. -/
theorem boundary_all_jets_unique_of_eqOn_open
    (Ω U : Set X) (hU : IsOpen U) (hUc : frontier Ω ⊆ U)
    {K1 G1 K2 G2 : X → ℝ} (hK : EqOn K1 K2 U) (hG : EqOn G1 G2 U) :
    AllBoundaryJetsEq Ω K1 K2 ∧ AllBoundaryJetsEq Ω G1 G2 :=
  ⟨allBoundaryJetsEq_of_eqOn_open Ω U hU hUc hK,
    allBoundaryJetsEq_of_eqOn_open Ω U hU hUc hG⟩

/-! ## 6. Аналитический случай -/

/-- Принцип единственности аналитических функций: если `f` и `g` аналитичны
на предсвязном множестве `U` и совпадают в окрестности точки `z₀ ∈ U`, то они
совпадают на всём `U`. Это готовая теорема Mathlib
`AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq`. -/
theorem analytic_eqOn_of_eventuallyEq {U : Set X} (hU : IsPreconnected U)
    {f g : X → ℝ} (hf : AnalyticOnNhd ℝ f U) (hg : AnalyticOnNhd ℝ g U)
    {z₀ : X} (h₀ : z₀ ∈ U) (h : f =ᶠ[𝓝 z₀] g) :
    EqOn f g U :=
  AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq hf hg hU h₀ h

/-- Совпадение на открытом подмножестве продолжается по аналитичности. -/
theorem analytic_eqOn_of_eqOn_open {U V : Set X} (hU : IsPreconnected U)
    (hV : IsOpen V) (hVU : V ⊆ U)
    {f g : X → ℝ} (hf : AnalyticOnNhd ℝ f U) (hg : AnalyticOnNhd ℝ g U)
    {z₀ : X} (h₀ : z₀ ∈ V) (h : EqOn f g V) :
    EqOn f g U :=
  analytic_eqOn_of_eventuallyEq hU hf hg (hVU h₀)
    (h.eventuallyEq_of_mem (hV.mem_nhds h₀))

/-- **C.3.4.** Если `f`, `g` аналитичны на предсвязном `U` и все итерированные
производные в точке `z₀ ∈ U` совпадают, то `f = g` на `U`.

Доказательство: у аналитических `f`, `g` в `z₀` есть степенные ряды с
положительным радиусом сходимости; `HasFPowerSeriesOnBall.hasSum_iteratedFDeriv`
выражает значения ряда через итерированные производные, поэтому совпадение
всех производных даёт совпадение рядов, а значит `f =ᶠ[𝓝 z₀] g`; далее
применяется принцип единственности `analytic_eqOn_of_eventuallyEq`. -/
theorem analytic_eshelby_uniqueness {U : Set X} (hU : IsPreconnected U)
    {f g : X → ℝ} (hf : AnalyticOnNhd ℝ f U) (hg : AnalyticOnNhd ℝ g U)
    {z₀ : X} (h₀ : z₀ ∈ U)
    (h : ∀ n, iteratedFDeriv ℝ n f z₀ = iteratedFDeriv ℝ n g z₀) :
    EqOn f g U := by
  apply analytic_eqOn_of_eventuallyEq hU hf hg h₀
  obtain ⟨p, hp⟩ := hf z₀ h₀
  obtain ⟨q, hq⟩ := hg z₀ h₀
  obtain ⟨r, hr⟩ := hp
  obtain ⟨r', hr'⟩ := hq
  have hball : ∀ᶠ y in 𝓝 (0 : X), y ∈ Metric.eball 0 r ∧ y ∈ Metric.eball 0 r' :=
    Eventually.and (Metric.eball_mem_nhds (0 : X) hr.r_pos) (Metric.eball_mem_nhds (0 : X) hr'.r_pos)
  have hball' : ∀ᶠ y in 𝓝 z₀, y - z₀ ∈ Metric.eball 0 r ∧ y - z₀ ∈ Metric.eball 0 r' := by
    rw [← map_add_left_nhds_zero z₀, eventually_map]
    filter_upwards [hball] with y hy
    exact ⟨by simpa using hy.1, by simpa using hy.2⟩
  filter_upwards [hball'] with y ⟨hy, hy'⟩
  have h1 := hr.hasSum_iteratedFDeriv (𝕜 := ℝ) hy
  have h2 := hr'.hasSum_iteratedFDeriv (𝕜 := ℝ) hy'
  have hsum : (fun n => ((Nat.factorial n : ℝ))⁻¹ • iteratedFDeriv ℝ n f z₀ (fun _ => y - z₀))
      = (fun n => ((Nat.factorial n : ℝ))⁻¹ • iteratedFDeriv ℝ n g z₀ (fun _ => y - z₀)) := by
    funext n
    rw [h n]
  rw [hsum] at h1
  simpa using h1.unique h2

/-! ## 7. Аналитический интерфейс C.3: `BoundaryCGOConcentration` -/

/-- Аналитический интерфейс C.3: концентрация высокочастотных CGO-пакетов
Кона--Фогелиуса у границы `Ω`.

Пакеты `u_N = eta • a • e^{iN psi}` локализуются у точки `x0 ∈ ∂Ω` и имеют
ненулевой след. Из такой концентрации в классической теории (Nakamura--
Uhlmann, Eskin--Ralston) выводятся восстановление граничных значений модулей
`K`, `G` по оператору `DN` и восстановление всех граничных струй. Полное
доказательство требует псевдодифференциального анализа и теоремы о следе
`H¹(Ω) → H^{1/2}(∂Ω)`, которых нет в Mathlib; соответствующая формализация
находится вне репозитория: `github.com/openai/math`,
`lean/OAI/MathematicalPhysics/Elasticity/`.

Поля структуры фиксируют именно граничные аналитические выводы (а не всё
утверждение `MainClaim`): интерфейс не предполагает внутренней единственности,
только граничную. Поле `trace_separates` ограничено нетривиальными пакетами
(`jetAmbient ... ≠ 0`): для нулевого пакета разделяющего функционала не существует. -/
structure BoundaryCGOConcentration (Ω : Set X) : Prop where
  /-- Локализованные у границы пакеты разделяют след: у пакета есть следовой
  функционал `τ`, равный нулю на `closure (TestJets Ω)` и ненулевой на пакете. -/
  trace_separates :
    ∀ (η ψ : X → ℝ) (a : X) (N : ℝ)
      (hf : MemLp (localizedJetRe η ψ a N) 2 (volume.restrict Ω))
      (hd : ∀ i, MemLp (coordDeriv (localizedJetRe η ψ a N) i) 2 (volume.restrict Ω)),
      jetAmbient Ω (localizedJetRe η ψ a N) hf hd ≠ 0 →
      ∃ τ : Ambient Ω →L[ℝ] ℝ,
        (∀ v ∈ closure (TestJets Ω), τ v = 0) ∧
        τ (jetAmbient Ω (localizedJetRe η ψ a N) hf hd) ≠ 0
  /-- Граничные значения модулей восстанавливаются по `DN`. -/
  boundary_values_determined :
    ∀ (K1 G1 K2 G2 : X → ℝ), DN Ω K1 G1 = DN Ω K2 G2 →
      BoundaryValuesEq Ω K1 K2 ∧ BoundaryValuesEq Ω G1 G2
  /-- Все граничные струи модулей восстанавливаются по `DN`. -/
  boundary_jets_determined :
    ∀ (K1 G1 K2 G2 : X → ℝ), DN Ω K1 G1 = DN Ω K2 G2 →
      AllBoundaryJetsEq Ω K1 K2 ∧ AllBoundaryJetsEq Ω G1 G2

/-- **C.3.2.** Граничные значения `K`, `G` совпадают при равенстве `DN`,
если выполнена гипотеза концентрации `BoundaryCGOConcentration`. -/
theorem boundary_values_unique_of_cgo (Ω : Set X) (h : BoundaryCGOConcentration Ω)
    (K1 G1 K2 G2 : X → ℝ) (hDN : DN Ω K1 G1 = DN Ω K2 G2) :
    BoundaryValuesEq Ω K1 K2 ∧ BoundaryValuesEq Ω G1 G2 :=
  h.boundary_values_determined K1 G1 K2 G2 hDN

/-- **C.3.3.** Все граничные струи `K`, `G` совпадают при равенстве `DN`,
если выполнена гипотеза концентрации `BoundaryCGOConcentration`. -/
theorem boundary_all_jets_unique_of_cgo (Ω : Set X) (h : BoundaryCGOConcentration Ω)
    (K1 G1 K2 G2 : X → ℝ) (hDN : DN Ω K1 G1 = DN Ω K2 G2) :
    AllBoundaryJetsEq Ω K1 K2 ∧ AllBoundaryJetsEq Ω G1 G2 :=
  h.boundary_jets_determined K1 G1 K2 G2 hDN

/-- **C.3.4, аналитическое восстановление Эшелби.** Для вещественно-
аналитических на всём `X` модулей совпадение всех граничных струй в точке
`x0 ∈ ∂Ω` по аналитическому продолжению (`analytic_eshelby_uniqueness`) даёт
совпадение `K`, `G` внутри `Ω`. -/
theorem eshelby_cavity_uniqueness_of_cgo (Ω : Set X) (h : BoundaryCGOConcentration Ω)
    (K1 G1 K2 G2 : X → ℝ)
    (hK1 : AnalyticOnNhd ℝ K1 univ) (hK2 : AnalyticOnNhd ℝ K2 univ)
    (hG1 : AnalyticOnNhd ℝ G1 univ) (hG2 : AnalyticOnNhd ℝ G2 univ)
    {x0 : X} (hx0 : x0 ∈ frontier Ω)
    (hDN : DN Ω K1 G1 = DN Ω K2 G2) :
    (∀ x ∈ Ω, K1 x = K2 x) ∧ (∀ x ∈ Ω, G1 x = G2 x) := by
  obtain ⟨hK, hG⟩ := boundary_all_jets_unique_of_cgo Ω h K1 G1 K2 G2 hDN
  have hKeq : EqOn K1 K2 univ :=
    analytic_eshelby_uniqueness isPreconnected_univ hK1 hK2 (mem_univ x0)
      (fun n => hK n x0 hx0)
  have hGeq : EqOn G1 G2 univ :=
    analytic_eshelby_uniqueness isPreconnected_univ hG1 hG2 (mem_univ x0)
      (fun n => hG n x0 hx0)
  exact ⟨fun x _ => hKeq (mem_univ x), fun x _ => hGeq (mem_univ x)⟩

end

end Tev.L01.Continuum.Calderon

