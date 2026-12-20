import tev.L00_Basis.SpinCoveringQuat
import tev.L00_Basis.SpinCoveringSurjectivity
import tev.L01_Continuum.DimensionDualityClosure
import tev.L04_Hadrons_Nuclear.TorusLinkClosure
import tev.L02_Topology_Quantum.CliffordTorusClosure
import tev.L01_Continuum.EllipticClosure
import tev.L07_Core_Audit.NumericAuditClosure
import tev.L07_Core_Audit.EnvCheckClosure

/-!
# L08: формализация задач из `formalization.md`

Модуль собирает независимые файлы `TaskNN_*`, каждый из которых без `sorry`
и без сторонних аксиом доказывает соответствующее задание средствами Mathlib4.

* `L00_Basis/SpinCoveringQuat`         — кватернионное накрытие `S³ → SO(3)`: изометрия,
  ядро `{±1}`, подъём `2π ↦ -1`, `4π ↦ 1` (перенесено в слой L00).
* `L00_Basis/SpinCoveringSurjectivity` — полная сюръективность `S³ → SO(3)` (ось–угол):
  ось вращения, коэффициенты ограничения, `A = conjAct q` для единичного `q` (слой L00).
* `Task02_DimensionDuality`   — дуальность `Λ²(ℝᵈ)` через `Module.finrank` и
  размерность девиатора как ядра следа на симметричных матрицах (`d = 3`).
* `Task03_TorusLink`          — число компонент зацепления `T(p,q)` равно `gcd(p,q)`.
* `Task04_CliffordTorus`      — настоящие проекторы (`P² = P`, `P* = P`), `3/13` и
  `2/17` через `LinearMap.trace`, секулярное уравнение из характеристического
  полинома явной симметричной блочной матрицы.
* `Task05_EllipticWeakSolution` — существование и единственность слабого решения
  (Лакс–Мильграм) без заглушки `if … else f.out`.
* `Task07_NumericAudit`      — числовые интервалы функций `DimensionlessCore` при
  `α = 1/137` и ацикличность графа зависимостей из строгого убывания ранга.
* `Task06_EulerLagrangePointwise` — лемма Дюбуа–Реймона: поточечное уравнение
  Эйлера–Лагранжа из интегрального зануления на гладких шапочках.
-/
