# Pipeline OpenCode

- **Fase:** Fase 3 — avaliação executada; Recorte 1 (proveniência canônica) aprovado pela auditoria independente; Fase 3 não aprovada.
- **Versão do fluxo:** 1.0.4 (segregação de outputs da reprodução canônica e proveniência limpa).
- **Status:** Recorte 1 `APROVADO` na versão 1.0.4; H1 `REJECTED`; G5 `NOT_ESTABLISHED` (`g5=false`); Fase 3 não aprovada.
- **Objetivo:** coordenar recortes verificáveis, econômicos e rastreáveis sem paralelismo.
- **Recorte auditado:** segregação via `--output-dir`, gate de worktree limpo com untracked permitido tipado, caminhos relativos e comando canônico no manifesto.
- **Último commit auditado:** `bc3894f CODIGO versao 1.0.4 Fase 3 - document Phase 3 run-path suite in testing guide` (commits `f2c8374..bc3894f`, versões 1.0.1–1.0.4).
- **Evidência primária:** worktree destacado em `bc3894f` limpo exceto `runs/`; manifesto `d02bf0e87d55bf953b3d62ba1bee3179e18604b262f9f171475a383154b4e3b5` com `git_commit=bc3894f5809700e55c6a7ff12cb8bac06761ea4a`, `git_dirty=false`, 52 hashes de fontes, caminhos relativos e comando `python scripts/run_phase3_evaluation.py --output-dir runs/phase3_canonical_reproduction`; relatório `4a0c52d9de292840c6aba1500ad38c4e511733d17b85678bc46964cb1bc02716`; 7/9 artefatos byte-idênticos aos históricos; `primary_metrics.json` difere apenas em campos de adjudicação G5 (`g5=false`, `g5_status=NOT_ESTABLISHED`, `g5_operational_thresholds=null`, motivo extra) e `controls.json` apenas em tempos de execução.
- **Decisão e histórico preservados:** arquivos em `data/processed/phase3/` e `reports/` (relatório histórico `8afc6c22...`, manifesto `4a8a63b8...`) inalterados; H1 `REJECTED`, delta `-0.011618485928132971`, IC bootstrap 95% `[-0.028621449025596712, -0.00023579240825819702]`; o `g5=true` legado no `primary_metrics.json` histórico não é PASS válido; G5 `NOT_ESTABLISHED`/`false`.
- **Qualidade e árvore:** `bash scripts/check.sh` verde (552 testes passam; 545 na suíte não-integration); alterações locais pré-existentes preservadas e fora do diff auditado; `055ab8d` apenas registra o fallback do auditor em `MODEL_MATRIX.md`/`PIPELINE.md`.
- **Próxima ação:** definir explicitamente o próximo recorte antes de qualquer nova avaliação; qualquer `confirmatory_run`/G5 prospectivo exige pré-registro e auditoria separados, sem alteração retroativa de H1/G5 e sem tratar a Fase 3 como aprovada.
- **Fora de escopo:** remediação científica G5, alteração retroativa de H1/G5, reexecução ou nova avaliação da Fase 3 nesta auditoria.
- **Auditor model fallback (2026-12-29):** the auditor failed on `google/gemini-3.8-flash`; switched to `opencode/deepseek-v4.1-flash-free` (recorded in `MODEL_MATRIX.md`) and the Recorte 1 independent audit was retried and completed.
