import Lean
import tev.TevMaster

/-!
# Задание 7 (метачасть): ацикличность графа зависимостей из `Environment`

Граф зависимостей строится автоматически из окружения Lean
(`Environment.find?` → `ConstantInfo.type`/`value?` → `getUsedConstants`),
а не из вручную заполненной таблицы `DependsOn`. Ацикличность проверяется
обходом достижимости: для каждого `tev.*`-узла `n` ни одна его прямая
зависимость не должна снова достигать `n`.

Замечание: в импортированном окружении термы доказательств теорем стёрты
(`ConstantInfo.value? = none` для `theorem`), поэтому автоматически
извлекаемый граф покр��вает зависимости типов и определения `def`-ов.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

open Lean

namespace Tev.L07.Audit.EnvCheck

/-- Прямые `Tev.*`-зависимости объявления из окружения (тип + значение). -/
def directDeps (env : Environment) (n : Name) : Array Name :=
  match env.find? n with
  | none => #[]
  | some ci =>
    let used := ci.type.getUsedConstants
    let used := match ci.value? with
      | some v => used ++ v.getUsedConstants
      | none => used
    used.filter (fun c => c != n && c.toString.startsWith "Tev.")

/-- Транзитивно достижимые `Tev.*`-объявления из списка корней. -/
partial def reach (env : Environment) : List Name → NameSet → NameSet
  | [], acc => acc
  | n :: rest, acc =>
    if acc.contains n then reach env rest acc
    else reach env ((directDeps env n).toList ++ rest) (acc.insert n)

/-- Проверка отсутствия циклов, проходящих через `n`: ни одна прямая зависимость
`n` не должна достигать обратно `n`. -/
def acyclicFrom (env : Environment) (n : Name) : Bool :=
  !(directDeps env n).any (fun c => (reach env [c] {}).contains n)

/-- Все `Tev.*`-декларации окружения. -/
def allTevDecls (env : Environment) : Array Name :=
  env.constants.fold (init := #[]) fun acc name _ =>
    if name.toString.startsWith "Tev." then acc.push name else acc

/-- Число `Tev.*`-объявлений, через которые проходит цикл (должно быть `0`). -/
def cycleCount (env : Environment) : Nat :=
  (allTevDecls env).foldl (fun acc n => if acyclicFrom env n then acc else acc + 1) 0

/-- Число рёбер `Tev.*`-графа зависимостей (для отчёта; растёт с новыми модулями). -/
def edgeCount (env : Environment) : Nat :=
  (allTevDecls env).foldl (fun acc n => acc + (directDeps env n).size) 0

end Tev.L07.Audit.EnvCheck

-- Компиляционная проверка ацикличности графа `Tev.*`-объявлений из `Environment`:
-- адаптируется к новым модулям автоматически и завершает сборку ошибкой при цикле.
open Tev.L07.Audit.EnvCheck in
run_cmd do
  let env ← getEnv
  let n := (allTevDecls env).size
  let edges := edgeCount env
  let cyc := cycleCount env
  if cyc == 0 then
    logInfo m!"TEV-ENV-DAG: acyclic, {n} Tev.* declarations and {edges} dependency edges checked from Environment"
  else
    throwError "TEV-ENV-DAG: {cyc} nodes lie on a cycle"
