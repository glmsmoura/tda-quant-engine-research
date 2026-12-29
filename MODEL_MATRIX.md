# Modelos, fallbacks e cotas

Verificado em **2026-12-28**. IDs conferidos com `opencode models` do OpenCode
2.6.3 (catálogo disponível neste checkout). Fallbacks são manuais; OpenCode não
faz failover automático. Valores de preço são USD por 1 milhão de tokens,
entrada/saída, salvo indicação. TPM/RPM são limites de serviço, não cotas de
plano ou utilização restante.

| Agente | Principal | Fallback manual | Preço de catálogo | TPM / RPM |
|---|---|---|---|---|
| anfitriao | `github-copilot/auto` | `google/gemini-3.8-flash` | `unknown`: Auto escolhe rota/modelo e cobrança depende do modelo/plano | `unknown`: sem número público confirmado para esta conta/rota |
| testador | `opencode/deepseek-v4.1-flash-free` | `groq/openai/gpt-oss-20b` | OpenCode Free: `$0 / $0` (rota gratuita; disponibilidade pode mudar) | `unknown` |
| coder | `groq/openai/gpt-oss-120b` | `opencode/deepseek-v4.1-flash-free` | Groq catalog: `$0.33 / $0.71` | `unknown`: docs oficiais Groq divergem; valores efetivos são por organização |
| auditor | `opencode/deepseek-v4.1-flash-free` | `github-copilot/auto` | OpenCode Free: `$0 / $0` (free route; availability may change) | `unknown` |

Fallback record (2026-12-29): the auditor was switched from
`google/gemini-3.8-flash` to `opencode/deepseek-v4.1-flash-free` after the
former failed; the previous Gemini pricing/limit details remain in Git history.
| pesquisa | `groq/qwen/qwen3.8-27b` (beta) | `google/gemini-3.8-flash` | Groq catalog: `$0.80 / $4.00` | `unknown`: docs oficiais Groq divergem; valores efetivos são por organização |

## Variantes e disponibilidade

Os IDs base acima aparecem no catálogo local. Variantes sugeridas (`#balance`,
`#intelligence`, `#high`, `#medium`) não foram confirmadas pelo seletor
interativo `/models` desta sessão; por isso **não** foram gravadas nos agentes.
Confirme no `/models` para o provider conectado antes de adicionar uma variante.
O Qwen 3.8 27B do Groq está marcado beta/preview nas fontes consultadas.

## Rotas de quota (`ai-usagebar` 1.64.0)

| Rota | Produto de quota documentado | Estado |
|---|---|---|
| `github-copilot/auto` | GitHub Copilot (`copilot`; requer login GitHub CLI) | suportado; não ativado nem consultado neste setup |
| `opencode/deepseek-v4.1-flash-free` | OpenCode Go (`opencode-go`) | **unsupported**: Go não mede modelos `opencode/*` |
| `groq/*` | — | **unsupported/unknown**: nenhuma integração Groq confirmada no catálogo 1.64.0 |
| `google/*` Gemini API | — | **unsupported/unknown**: integração Antigravity não equivale à Gemini API |

Nenhuma credencial foi procurada nem provider configurado: a escolha de quais
provedores o usuário usa não foi informada. `ai-usagebar` mede cotas separadas;
não é uma barra de progresso da tarefa.

## Fontes primárias e catálogo

- Catálogo local do OpenCode: comando `opencode models`, verificado em 2026-12-28.
- [OpenCode Models / variantes](https://opencode.ai/docs/models/): variante depende dos metadados atuais do modelo.
- [OpenCode Console models](https://opencode.ai/docs/console/models): preço e status da rota OpenCode; DeepSeek Free é temporário.
- [Google Gemini Developer API pricing](https://ai.google.dev/gemini-api/docs/pricing): tarifa direta/tier e alteração datada de 2027-01-01.
- [Models.dev Google](https://models.dev/providers/google) e [Models.dev Groq](https://models.dev/providers/groq): preços de catálogo consultados em 2026-12-28.
- [Groq supported models](https://console.groq.com/docs/models) e [Groq rate limits](https://console.groq.com/docs/rate-limits): a página de modelos apresenta 250K TPM/1K RPM para os modelos citados; a página de rate limits apresenta 8K TPM/10 RPM como base Developer. Portanto, limite efetivo permanece `unknown` até confirmação na conta/organização.
- [GitHub Copilot pricing](https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing): Auto cobra conforme o modelo escolhido; preço fixo de `auto` não confirmado.
