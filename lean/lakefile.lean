import Lake
open Lake DSL

package «ctransition» where
  version := v!"0.1.0"

@[default_target]
lean_lib «CTransition» where
  roots := #[`CTransition]
