# IaRato — Hamster no Labirinto 3D

Um hamster aprende sozinho, por **aprendizado por reforço**, a atravessar labirintos 3D de vidro com vários
andares: ele precisa comer todas as comidas espalhadas pelo caminho e só então apertar o botão. Cada labirinto
é novo e o hamster fica melhor a cada um. Você só assiste.

![O hamster no labirinto de vidro](docs/app.png)

---

## Modo de uso

### Instalar (Windows 10/11, 64 bits)

1. Baixe `HamsterNoLabirinto-Instalador-<versão>.exe` em
   [IaRato-download → Releases](https://github.com/DevSamuelSCesar/IaRato-download/releases/latest).
   Esse repositório é público e contém só o instalador, então quem vai apenas usar o programa não precisa de
   conta no GitHub nem de acesso a este código.
2. Abra o arquivo. Enquanto o instalador não for assinado digitalmente, o Windows pode mostrar
   **"O Windows protegeu o computador"**: clique em **Mais informações → Executar assim mesmo**
   (veja [Assinatura digital](#assinatura-digital)).
3. Escolha a pasta (o padrão não pede administrador) e, se quiser, crie o atalho na área de trabalho.
4. Abra **Hamster no Labirinto** pelo menu Iniciar.

Para desinstalar: **Configurações → Aplicativos → Hamster no Labirinto → Desinstalar**.
O que o hamster aprendeu fica guardado em `%USERPROFILE%\.ratmaze\brain.pt` e **não** é apagado ao
desinstalar; apague esse arquivo se quiser que ele comece do zero.

### A janela

| Elemento | O que faz |
| --- | --- |
| **Pausar / Continuar** (Espaço) | Congela o hamster e o aprendizado |
| **Velocidade** | Devagar, Normal, Rápido ou Muito rápido. Mais rápido = aprende mais depressa |
| **Novo labirinto** (N) | Descarta o labirinto atual e sorteia outro |
| **Câmera** | **Seguir o hamster** (de lado, dá para girar), **Em cima do hamster** (vista de cima que acompanha cada passo) ou **Labirinto inteiro** |
| **Mapa** | Mostra ou esconde o minimapa do andar atual (canto superior direito) |
| Mouse | Arrastar gira a câmera; a roda dá zoom |
| Barra inferior | Andar atual, quantas comidas faltam e quantos botões ele já apertou |

![Câmera em cima do hamster](docs/camera_cima.png)

**O que você vê:**

- **Comida** (cenouras e sementes de girassol) brilhando no chão, sempre **fora** do caminho mais curto até o
  botão. O hamster mordisca, a comida encolhe e solta migalhas.
- **Botão cinza**: travado. Fica **vermelho e pulsando** quando todas as comidas foram comidas.
- **Tubos de vidro** ligam um andar ao outro; o hamster sobe e desce por eles.
- **Rastro dourado**: por onde ele já passou neste labirinto.
- Ao apertar o botão: pulinhos, um giro, confete e o próximo labirinto.

![Achou o botão](docs/achou.png)

**Quanto tempo até ficar esperto?** O hamster começa sem saber nada e anda quase ao acaso. No modo
**Muito rápido** ele costuma dominar o labirinto de 1 andar em uns 20 minutos; em **Normal**, em cerca de
2 horas. Aí os labirintos ganham andares (2, 3, 4) e depois crescem. O progresso é salvo a cada 25 labirintos
e ao fechar, então dá para fechar e continuar outro dia.

### Rodar a partir do código

Requer Python 3.11 ou mais novo.

```powershell
git clone https://github.com/DevSamuelSCesar/IaRato.git
cd IaRato
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m ratmaze
```

| Comando | O que faz |
| --- | --- |
| `python -m ratmaze` | Abre a janela (treina ao vivo e retoma o cérebro salvo) |
| `python -m ratmaze app --no-3d` | Só o mapa 2D, para máquinas sem OpenGL |
| `python -m ratmaze app --brain outro.pt` | Usa outro arquivo de cérebro |
| `python -m ratmaze train --rooms 900 --out runs/exp1` | Treino sem janela (bem mais rápido): gera `history.csv`, `learning.png` e `brain.pt` |
| `python -m ratmaze train --levels 7x7x3 --rooms 500` | Treino num tamanho fixo, sem currículo |
| `python -m ratmaze baselines --size 7x7x3` | Mede o agente aleatório e o explorador DFS |
| `pytest` | Roda os 32 testes |

Um cérebro treinado sem janela pode ser usado no app: copie o `brain.pt` para `%USERPROFILE%\.ratmaze\`.

### Gerar o instalador

```powershell
winget install JRSoftware.InnoSetup
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1
```

O script gera o ícone, empacota o app com PyInstaller e monta
`dist\instalador\HamsterNoLabirinto-Instalador-1.0.0.exe` com Inno Setup (atalho no menu Iniciar,
atalho opcional na área de trabalho e desinstalador).

### Assinatura digital

Sem assinatura, o Windows avisa "editor desconhecido" ao abrir o instalador. Para o aviso sumir, o instalador
precisa ser assinado com um **certificado de assinatura de código** emitido em nome do autor por uma empresa
reconhecida pelo Windows; um certificado criado no próprio computador não resolve. O projeto já está pronto
para isso: com o certificado em mãos, um comando assina o app, o instalador e o desinstalador.

```powershell
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 -CertThumbprint <impressão digital>
```

Opções de certificado (inclusive gratuitas para projetos de código aberto) e o passo a passo estão em
[installer/ASSINATURA.md](installer/ASSINATURA.md).

---

## Como o projeto funciona

### Visão geral

```mermaid
flowchart LR
    subgraph UI["Interface (PySide6)"]
        W[Janela + controles]
        V3[Vista 3D de vidro<br/>pyqtgraph.opengl]
        M[Minimapa 2D]
    end
    WK[Worker<br/>QThread]
    subgraph CORE["Núcleo de RL (sem UI)"]
        T[Trainer + currículo]
        E[MazeEnv<br/>Gymnasium]
        G[Gerador de labirinto 3D]
        A[Agente Double DQN<br/>PyTorch]
    end
    W -- comandos --> WK
    WK -- estado a cada passo --> V3
    WK -- estado --> M
    WK --> T
    T --> E
    E --> G
    T --> A
```

O núcleo de aprendizado é Python puro e não sabe que existe uma janela: o mesmo código treina sem tela no
terminal e alimenta o app. O **Worker** é a única ponte: roda o treino numa thread separada, recebe comandos
da janela (pausar, velocidade, novo labirinto) por uma fila e devolve, a cada passo, a posição do hamster, as
comidas restantes e o rastro.

### 1. O labirinto

- **Representação.** Uma grade 3D `grid[andar, y, x]` em que 1 é parede e 0 é chão. As células do labirinto
  ficam nas coordenadas ímpares; as pares são paredes ou as passagens entre células. Um segundo array,
  `up[andar, y, x]`, marca onde há um tubo que sobe para o andar de cima.
- **Geração.** *Recursive backtracker* (busca em profundidade) numa grade de células largura × profundidade ×
  andares. A partir de uma célula aleatória, o algoritmo escolhe um vizinho ainda não visitado (inclusive
  acima ou abaixo, com peso menor), derruba a parede entre os dois e continua; quando não há saída, volta.
  O resultado é um labirinto em que todo ponto alcança todos os outros. Quando o vizinho escolhido está em
  outro andar, nasce um tubo.
- **Ciclos.** A opção `braid` (padrão 0,1) abre a parede de alguns becos sem saída. Sem ciclos, a estratégia
  "siga a parede" resolveria tudo; com eles, o hamster precisa de memória.
- **Distâncias.** Uma busca em largura (BFS) dá a distância exata de qualquer ponto a qualquer outro,
  respeitando paredes e tubos. Ela é usada para sortear posições, medir o desempenho e calcular o olfato.

### 2. Hamster, comida e botão

- O hamster nasce numa célula aleatória. O **botão** é sorteado entre as células a pelo menos 50% da maior
  distância possível a partir dele.
- As **comidas** (2 com 1 andar, 3 com vários) vão para células **fora do melhor caminho**: passar por elas
  tem de custar pelo menos 4 passos a mais que ir direto ao botão.
- O botão só funciona depois que todas as comidas foram comidas; pisar nele antes não faz nada.
- A **rota ótima**, usada para medir o desempenho, é a menor que passa por todas as comidas, em qualquer
  ordem, e termina no botão. Com até 3 comidas, todas as ordens são testadas.

### 3. O que o hamster percebe (observação)

O hamster não vê o labirinto inteiro, só os arredores. A cada passo ele recebe:

**Um volume 7 × 7 × 3** centrado nele (o andar de baixo, o atual e o de cima), com 6 camadas:

| Camada | Conteúdo |
| --- | --- |
| 0 | Parede (fora do mapa conta como parede) |
| 1 | Quantas vezes ele já passou por cada célula (memória de curto prazo) |
| 2 | Botão: 0,5 se travado, 1 se liberado |
| 3 | Tubo para cima |
| 4 | Tubo para baixo |
| 5 | Comida |

**Um vetor de 15 números:**

- A última ação tomada (6 valores, um deles igual a 1).
- **Olfato**: a intensidade do cheiro na célula atual e quanto o cheiro aumenta indo em cada uma das 6
  direções (+1 se aproxima, −1 se afasta, 0 se bloqueado), com um pouco de ruído. O cheiro vem da comida
  mais próxima; sem comida, do botão.
- A fração de comida que ainda falta e se o botão está liberado.

### 4. Ações e recompensas

São 6 ações: norte, sul, leste, oeste, subir e descer. Subir e descer só funcionam sobre um tubo; andar contra
a parede deixa o hamster no lugar.

| Evento | Recompensa |
| --- | --- |
| Apertar o botão liberado | +1,0 (fim do labirinto) |
| Comer uma comida | +0,3 |
| Entrar numa célula nova | +0,02 |
| Cada passo | −0,01 |
| Bater na parede | −0,05 |
| Passar de 4 × o número de células abertas | Fim do labirinto, sem bônus |

A penalidade por passo ensina a ser rápido; o bônus de célula nova incentiva explorar no começo.

### 5. O cérebro: Double DQN

O hamster aprende uma função *Q(estado, ação)*: quanta recompensa futura espera ao tomar cada ação.
Em cada passo, ele escolhe a ação de maior Q, ou, às vezes, uma ação aleatória para explorar.

- **Rede neural** (PyTorch):
  `Conv3d(6→32, 3×3×3)` → `Conv3d(32→64, 3×3×3, junta os 3 andares)` → achata e junta com o vetor de 15 →
  `camada de 256` → `6 valores Q`. A segunda convolução não usa padding no eixo dos andares; isso a deixa
  cerca de 2× mais rápida na CPU sem perder campo de visão.
- **Double DQN**: a rede principal escolhe a melhor próxima ação e uma **rede-alvo**, que acompanha a principal
  devagar (*soft update*, τ = 0,005), avalia essa ação. Isso evita superestimar os valores.
- **Replay buffer** com 100 mil transições (guardadas em `uint8` para caber na memória); a cada 4 passos,
  um lote de 64 transições sorteadas é usado num passo de gradiente.
- Perda Huber, otimizador Adam (taxa 0,0001), desconto γ = 0,99, gradiente limitado a norma 10.
- **Exploração ε-greedy**: começa 100% aleatória e cai até 5% ao longo de 50 mil passos.
- O aprendizado é **contínuo**: pesos e replay buffer sobrevivem à troca de labirinto. É por isso que ele
  melhora de um labirinto para o outro.

### 6. Currículo

Labirintos grandes desde o início quase nunca dão recompensa, e aí nada é aprendido. Por isso o tamanho cresce
aos poucos:

| Nível | Labirinto (células) | Comidas |
| --- | --- | --- |
| 1 | 7 × 7, 1 andar | 2 |
| 2 | 7 × 7, 2 andares | 3 |
| 3 | 7 × 7, 3 andares | 3 |
| 4 | 7 × 7, 4 andares | 3 |
| 5 | 9 × 9, 4 andares | 3 |
| 6 | 11 × 11, 4 andares | 3 |
| 7 | 15 × 15, 4 andares | 3 |

Ele sobe de nível quando a média de passos das últimas 20 salas do nível fica abaixo de 2 × a rota ótima.
Para não esquecer o que já sabia, 20% dos labirintos repetem um nível anterior.

### 7. Medindo o aprendizado

Treino sem janela, 900 labirintos com comida, CPU, cerca de 72 minutos. Médias dos últimos 50 labirintos de
cada tamanho:

| Labirinto | Passos do hamster | Agente aleatório | Passos ÷ rota ótima | Sucesso |
| --- | --- | --- | --- | --- |
| 7 × 7, 1 andar | 207 | 390 | 2,9 | 74% |
| 7 × 7, 2 andares | 343 | 733 | 2,5 | 78% |
| 7 × 7, 3 andares | 620 | 1.084 | 3,2 | 66% |
| 7 × 7, 4 andares | 698 | 1.427 | 2,8 | 76% |
| 9 × 9, 4 andares | 1.259 | 2.379 | 3,6 | 64% |

Os números dos tamanhos menores incluem os labirintos de revisão sorteados depois que ele já tinha subido de
nível. O agente aleatório quase nunca termina, então a coluna dele é praticamente o limite de passos.

![Curva de aprendizado com comida](docs/aprendizado_comida.png)

Antes de existir a comida (só achar o botão), 500 labirintos bastavam para chegar a **1,1 × o caminho ótimo e
100% de sucesso** em 7 × 7 com 1 e com 3 andares:

![Curva de aprendizado sem comida, 7×7×3](docs/learning_7x7x3.png)

**Limitação conhecida:** no nível 9 × 9 × 4 o hamster empaca em torno de 3,5 × a rota ótima e não atinge o
critério de 2 ×, então o currículo não chega a 11 × 11 nem a 15 × 15. Caminhos para melhorar: afrouxar o
critério nos níveis grandes, aumentar o tamanho em passos menores ou trocar o DQN por um agente com memória
de longo prazo (PPO com LSTM).

### 8. A interface

- **Worker em QThread.** O treino roda fora da thread da janela, que nunca trava. A janela manda comandos por
  uma fila; o worker devolve o estado a cada passo por sinais do Qt.
- **Animação contínua.** Cada passo do agente vira um trecho de trajeto; a janela junta os passos que chegam
  entre dois quadros e o hamster percorre todos em velocidade constante (acelera só ao sair do repouso e freia
  só antes de parar). Se ficar para trás, ele anda mais rápido em vez de teletransportar.
- **Hamster articulado.** Modelo 3D procedural, sem arquivos externos: corpo, cabeça, quatro patas com dedos
  e bigodes são peças separadas, cada uma com sua própria transformação. As patas alternam em diagonal, o
  corpo balança, ele vira suavemente, sobe os tubos em pé, respira e fareja quando parado. A luz é calculada
  uma vez e gravada nas cores dos vértices.
- **Vidro.** Shader GLSL próprio com efeito Fresnel (mais opaco e claro quando visto de lado), brilho
  especular, faixas de reflexo e base fosca. As camadas de vidro se misturam sem gravar profundidade, e o
  canal alfa da imagem fica protegido: o Qt compõe a vista 3D como alfa pré-multiplicado, e alfa menor que 1
  deixava partes transparentes e manchas coloridas. Paredes retas viram um só painel, para ter menos emendas.
- **Câmeras.** Seguir (de lado), Em cima (vista de cima colada no hamster) e Labirinto inteiro. Nas duas
  primeiras, os andares acima do hamster somem para não tapar a vista.
- **Persistência.** O cérebro (pesos, otimizador, currículo e histórico) é salvo a cada 25 labirintos e ao
  fechar, em `%USERPROFILE%\.ratmaze\brain.pt`. O log fica em `%USERPROFILE%\.ratmaze\ratmaze.log`.
- **Sem OpenGL.** Se a placa de vídeo não oferecer OpenGL 2, o app abre só com o mapa 2D.

### 9. Estrutura do código

```
ratmaze/
  config.py              hiperparâmetros (um dataclass)
  maze/generator.py      DFS 3D, braid, BFS, comida, rota ótima
  env/maze_env.py        ambiente Gymnasium: observação, ações, recompensas
  agent/network.py       rede Conv3d + MLP
  agent/replay.py        replay buffer
  agent/dqn.py           Double DQN, ε-greedy, checkpoint
  agent/baselines.py     agente aleatório e explorador DFS
  training/trainer.py    loop de treino + currículo (sem UI)
  training/headless.py   treino sem janela, CSV e gráfico
  ui/app.py              janela e controles
  ui/worker.py           thread que roda o treino
  ui/maze_view3d.py      vista 3D: vidro, animação, câmeras, efeitos
  ui/models.py           hamster, comidas e botão em 3D
  ui/floor_view.py       minimapa 2D
  assets/                ícone
tests/                   gerador, ambiente, agente, checkpoint
scripts/                 treino e geração do ícone
installer/               Inno Setup, versão do exe, build e assinatura
ratmaze.spec             PyInstaller
```

### 10. Testes

`pytest` roda 32 testes, entre eles:

- todo o chão do labirinto é alcançável, inclusive entre andares;
- a mesma semente gera o mesmo labirinto;
- o botão nunca cai numa parede;
- a comida fica fora do melhor caminho;
- o botão não funciona antes de comer tudo;
- bater na parede ou subir sem tubo não move o hamster;
- o ambiente passa no verificador oficial do Gymnasium;
- o olfato aponta para o alvo;
- o currículo sobe de nível e sorteia revisões;
- salvar e carregar o cérebro reproduz os mesmos valores Q.

### 11. Publicando uma nova versão

O código fica neste repositório (privado); o instalador vai para o repositório público
[IaRato-download](https://github.com/DevSamuelSCesar/IaRato-download), que só tem o README de uso e as Releases.

```powershell
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 -Version 1.0.1
gh release create v1.0.1 dist\instalador\HamsterNoLabirinto-Instalador-1.0.1.exe `
  --repo DevSamuelSCesar/IaRato-download --title "Hamster no Labirinto 1.0.1" --notes "O que mudou…"
```
