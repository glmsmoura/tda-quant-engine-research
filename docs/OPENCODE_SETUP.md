# OpenCode V2 e lançamento em sandbox

Verificado em 2026-12-28 em Arch Linux. Este setup é somente infraestrutura; não
executa nem autoriza remediação científica da Fase 3/G5.

## Instalações do host

| Ferramenta | Versão/estado | Instalação e verificação |
|---|---|---|
| OpenCode | `v2.6.3`, já instalado em `/usr/bin/opencode` | `opencode --version`; usa configuração V2 |
| `ai-usagebar` + TUI | `1.64.0`, instalado em `~/.local/bin/` | release oficial `akitaonrails/ai-usagebar`; assinatura GPG do tarball válida (fingerprint `AE42EF5D73DD92E248815C95B65CCCAF64A99438`) e SHA-256 `59c43497e21971d8b777f7eec068ec8038555ae99d8cdcdd5377805994b5665c` |
| `ai-jail` | `3.10.3`, instalado em `~/.local/bin/` | release oficial; tag GPG verificada contra chave/fingerprint pinned `268CBE5E8B2D39185E982A51025FFD4C6B0A7DB9`, commit tag `cc4128c`; SHA-256 oficial do tarball confere: `5c5a1be6ce1b255b3050a1f2c61d889a2c16f69a4f50b964ac6a8c86f8b01a04` |
| Bubblewrap | `0.13.1` | `bwrap --version`; acima do mínimo documentado `0.12.0` |
| `notify-send` | disponível no host | detectado sem instalar pacote; não confirmado funcional dentro do jail |
| Waybar | ausente | nenhum frontend Waybar instalado; usar `ai-usagebar-tui` |

Os binários foram instalados no escopo do usuário, sem `sudo`, sem dependência do
projeto Python e sem copiar código ao repositório. `ai-jail` é GPL-3.0; não é
isolamento contra malware. Use VM descartável para código hostil.

`ai-usagebar --help` foi consultado. A saída JSON documentada é
`ai-usagebar usage --json` (`schema_version`, `entries`, `metrics`, `sections`),
mas **não foi executada**: pode buscar cotas dos providers habilitados. Não foi
lido arquivo de auth nem feita detecção de credenciais. Nenhum provider foi
configurado, pois ainda não sabemos quais o usuário usa. Antes de atualizar no
TUI, habilite somente provedores desejados e desabilite os outros; credenciais,
se necessárias, ficam em configuração privada do usuário com modo `0600` ou no
gerenciador indicado pelo provider, nunca no projeto. `OpenCode Go` não é quota
das rotas `opencode/*`; Antigravity não é Gemini API. O painel é auxiliar para
início da tarefa/rate-limit, não progresso universal.

## Configuração OpenCode V2

- Raiz: `opencode.jsonc`, schema V2 oficial e `default_agent: anfitriao`.
- `.opencode/agents/`: somente cinco papéis Markdown V2. Modos: anfitrião
  `primary`; testador, coder, auditor e pesquisa `subagent`.
- As permissões são regras ordenadas V2 (`action`, `resource`, `effect`), shell
  não autorizado pede aprovação; `skill` fica negado para todos. Só anfitrião
  pode chamar os quatro; profundidade configurada em 1 e subagents não chamam
  outros subagents.
- Modelos e fallbacks manuais estão em [`MODEL_MATRIX.md`](../MODEL_MATRIX.md).
  IDs base foram conferidos por `opencode models`; variantes não confirmadas
  foram omitidas. Rate-limit desconhecido continua `unknown`.
- Confirme no TUI `/agents` e `/models`. Se a sessão atual ainda não carregar a
  configuração, use `/reload`; a sessão atual não foi reiniciada nem encerrada.

## Fluxo e commits

Trabalhe sequencialmente por recorte: testador (teste/commit), coder
(código/commit), auditor (revisão e, somente se aprovado, estado/commit).
Prompts dos filhos contêm apenas fase, versão, recorte, critérios, paths e
commit anterior. Não fixe número de testes. Cada agente verifica `git status`,
stage apenas paths explícitos, revisa `git diff --cached` e `--stat`; nunca use
`git add .`/`-A`. Fallback não é automático: diante de erro explícito de quota,
429 ou indisponibilidade, não repita em loop; revise somente `model:` do agente
afetado, registre motivo/modelo em `PIPELINE.md` e `MODEL_MATRIX.md`, faça um
commit dedicado `MODELO fallback <agente> <model-id>` e tente uma vez. Se falhar
o anfitrião ativo, o usuário escolhe fallback em `/models` (editar arquivo não
muda a sessão já aberta).

Ao começar fase nova, atualize os `.md` dos cinco agentes antes de delegar. Os
relatórios narrativos de Fase 1/2 são guias humanos possivelmente desatualizados,
não estado corrente nem conteúdo para compactação integral. Veja também
[`AGENTS.md`](../AGENTS.md) e `PIPELINE.md`.

## ai-jail: estado e política pendente de revisão humana

Pré-checagens read-only executadas: `ai-jail status --json` mostrou `profile_present:
false`, grants permitidos vazios e sem bloqueadores. `ai-jail --dry-run
--protect-git-metadata opencode --standalone` confirmou o confinamento e a
proteção de `.git/config`, hooks, commondir e config.worktree. Não foi salvo
nenhum grant; nenhum lançamento OpenCode foi feito pelo jail.

O dry-run mostrou que OpenCode V2 usa estado nestes paths exatos, montados RW
para autenticação: `~/.config/opencode` e `~/.local/share/opencode` (inclui
configuração e banco local, não só a credencial). **Qualquer processo no jail
pode usar/alterar o estado de login compartilhado**, e logout pode afetar o
login do host. O jail mantém `HOME` privado. A meta é o projeto como único
workspace RW, com os dois diretórios de estado de OpenCode como exceção mínima
necessária; `--protect-git-metadata` preserva commits protegendo hooks/config.

Comando recomendado para o usuário executar depois de revisar esta política,
a partir da raiz do projeto:

```bash
cd /run/media/gabri/d9995b46-1a91-4d62-b878-1fef0a256c72/PROJETO-TDA
/home/gabri/.local/bin/ai-jail --no-toolchains --protect-git-metadata opencode --standalone
```

No primeiro TUI do jail, **não aceite o preset `For developers` nem `Mostly
open`**: escolha `Fully closed`, habilite somente estado de OpenCode necessário
e a rede filtrada com os hosts das rotas que decidiu usar, revise o acesso
efetivo e só então salve. Cancele se solicitar token GitHub completo, rede
irrestrita, SSH, Docker, credenciais cloud, home do host, herança de ambiente,
D-Bus/systemd user bus ou grant amplo. Não use `--network`. `--no-toolchains`
evita caches/egress de registries não necessários para este setup.

Hosts de referência por rota, **não concedidos nem salvos aqui**: OpenCode
Models (`opencode.ai`); Gemini API (`generativelanguage.googleapis.com`); Groq
(`api.groq.com`); GitHub Copilot (`api.githubcopilot.com`, podendo variar pelo
endpoint que GitHub atribuir à conta; `github.com` só durante OAuth se o login
precisar). Adicione apenas hosts necessários à rota escolhida. O processo
OpenCode dentro do jail terá acesso aos dois diretórios RW acima e pode usar a
autenticação neles.

Ai-jail é guardião de acidentes, não fronteira contra malware. O dry-run mostrou
`DBUS_SESSION_BUS_ADDRESS` removido e `/run` privado; não exponha D-Bus para
notificações. `notify-send` pode não funcionar no jail; mantenha progresso no
TUI. Não foi iniciado teste de notificação no jail nem lançado OpenCode, pois o
usuário fará o novo lançamento após revisar/salvar a política interativamente.

## Estado científico preservado

Fase 3 continua pendente de auditoria/aprovação: H1 `REJECTED`, auditoria
`BLOQUEADA` pela proveniência canônica e G5 `NOT_ESTABLISHED`. Esta tarefa não
executou remediação, avaliação, alteração de protocolo, código ou testes
científicos. Consulte `PIPELINE.md` para o estado compacto e atual.
