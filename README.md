# Trabalho Semanal de IA: RNA Multicamadas para Resolução de Sudoku 4×4

---

## Estrutura do Projeto

```
src/──
      ├── sudoku_constructor.py   # Geração de dados, codificação e validação
      ├── sudoku_rna.py           # Arquitetura da RNA, treino, teste e main()
├── pyproject.toml          # Configuração do projeto (Poetry)
├── poetry.lock             # Dependências travadas
└── README.md               # Este arquivo
```

---

## Execução

### Pré-requisitos

- Python **3.14+**
- [Poetry](https://python-poetry.org/docs/#installation) instalado

### Instalação

```bash
# Instale as dependências com Poetry
poetry install
```

### Execução

```bash
# Usando o script configurado no pyproject.toml
poetry run run
```

O programa vai:
1. Gerar todas as 288 soluções válidas de Sudoku 4×4
2. Construir o dataset (800 amostras, split 80/20)
3. Treinar a RNA por 300 épocas com mini-batch SGD
4. Testar com 10 puzzles aleatórios e exibir os resultados

---

## Documentação

### `sudoku_constructor.py` — Geração e Codificação de Dados

---

#### `is_valid_sudoku_4x4(grid)`

Verifica se uma grade 4×4 é uma solução válida de Sudoku.

**Parâmetros:**
- `grid` — matriz 4×4 (lista de listas ou `np.ndarray`) com valores de 1 a 4

**Retorno:** `bool` — `True` se válida, `False` caso contrário

**Regras verificadas:**
- Cada linha contém exatamente `{1, 2, 3, 4}`
- Cada coluna contém exatamente `{1, 2, 3, 4}`
- Cada subgrade 2×2 contém exatamente `{1, 2, 3, 4}`

```python
grid = [[1,2,3,4],[3,4,1,2],[2,1,4,3],[4,3,2,1]]
is_valid_sudoku_4x4(grid)  # → True
```
---

#### `generate_all_valid_sudokus_4x4()`

Enumera **todas** as soluções válidas de Sudoku 4×4 por busca exaustiva controlada.

**Retorno:** `list[np.ndarray]` — lista com as 288 soluções únicas

---

#### `encode_grid(grid)`

Converte uma grade 4×4 para o formato de entrada da RNA: **vetor one-hot de 64 dimensões**.

**Parâmetros:**
- `grid` — grade 4×4 com valores 0–4 (0 = célula oculta)

**Retorno:** `np.ndarray` de shape `(64,)`

```
Célula com valor 3  →  [0, 0, 1, 0]
Célula com valor 1  →  [1, 0, 0, 0]
Célula oculta (0)   →  [0, 0, 0, 0]
```

---

#### `decode_output(output_vector)`

Converte o vetor de saída da RNA (64 valores) de volta para uma grade 4×4 de inteiros.

**Parâmetros:**
- `output_vector` — `np.ndarray` de shape `(64,)` com as ativações da camada de saída

**Retorno:** `np.ndarray` de shape `(4,4)` com inteiros de 1 a 4

**Como funciona:** Para cada célula `i`, pega o bloco `[i*4 : i*4+4]` e escolhe o índice de maior valor (`argmax`) + 1.

---

#### `generate_partial_board(full_solution, n_hidden=8)`

Cria um puzzle ocultando `n_hidden` células de uma solução completa.

**Parâmetros:**
- `full_solution` — grade 4×4 completa e válida
- `n_hidden` — número de células a zerar (padrão: 8)

**Retorno:** `np.ndarray` 4×4 com zeros nas células ocultas

---

#### `build_dataset(solutions, n_samples=500)`

Constrói o dataset supervisionado para treino e validação.

**Parâmetros:**
- `solutions` — lista de soluções válidas
- `n_samples` — número de amostras a gerar

**Retorno:** `(X, y)` onde `X.shape = (n_samples, 64)` e `y.shape = (n_samples, 64)`

**Estratégia:** Para cada amostra, sorteia uma solução aleatória, oculta entre 4 e 12 células (dificuldade variável), e armazena o par (puzzle codificado → solução codificada).

---

### `sudoku_rna.py` — Arquitetura e Treinamento da RNA

---

### Classe `ActivationFunctions`

Agrupa as funções de ativação e suas derivadas, usadas nas camadas da rede.

| Método | Fórmula | Uso |
|--------|---------|-----|
| `relu(z)` | `max(0, z)` | Camadas ocultas |
| `relu_deriv(z)` | `1 se z>0, 0 cc` | Backprop nas ocultas |
| `softmax_per_cell(z)` | Softmax em grupos de 4 | Camada de saída |

---

### Classe `SudokuMLP`

A rede neural multicamadas principal.

#### Arquitetura

```
Entrada [64]  →  Oculta 1 [256, ReLU]  →  Oculta 2 [128, ReLU]  →  Saída [64, Softmax/célula]
```

#### Pesos Iniciais — Inicialização He

```python
W = np.random.randn(layer_sizes[i+1], layer_sizes[i]) * np.sqrt(2.0 / fan_in)
b = np.zeros(layer_sizes[i+1])
```

---

#### `forward(x)`

Propaga a entrada pela rede camada a camada, armazenando ativações intermediárias para uso no backprop.

```
x  →  [W₁·x + b₁]  →  ReLU  →  [W₂·a₁ + b₂]  →  ReLU  →  [W₃·a₂ + b₃]  →  Softmax
```

**Implementação:**
```python
z = W @ current + b        # produto matricial + bias
current = relu(z)          # ativação nas ocultas
current = softmax_per_cell(z)  # ativação na saída
```


---

#### `compute_loss(pred, target)`

Calcula a **cross-entropy categórica** entre a predição e o alvo.

```
L = -Σ (y_true × log(y_pred)) / 16
```

Dividimos por 16 (número de células) para normalizar a perda independentemente do tamanho do tabuleiro.

---

#### `backward(x, y_true, y_pred)`

Calcula os gradientes via **retropropagação** e atualiza os pesos com **SGD + momentum**.

**Gradiente da camada de saída** (cross-entropy + softmax combinados):
```python
delta = y_pred - y_true   # simplificação matemática da derivada composta
```

**Gradiente das camadas ocultas** (regra da cadeia):
```python
delta = (W[i].T @ delta) * relu_deriv(z[i-1])
```

**Gradientes dos pesos e biases:**
```python
grads_w[i] = np.outer(delta, activations[i])   # produto externo: delta × aᵀ
grads_b[i]  = delta.copy()
```

**Atualização com SGD + momentum:**
```python
vel_w = momentum * vel_w - lr * grad_w    # acumula direção do gradiente
W    += vel_w
```

O momentum (0.9) acumula a direção do gradiente ao longo das iterações, acelerando a convergência e suavizando oscilações.

---

#### `train(X_train, y_train, X_val, y_val, epochs, batch_size)`

Loop de treinamento com mini-batch SGD.

A cada época:
1. Embaralha os dados (`np.random.permutation`)
2. Divide em mini-batches de `batch_size` amostras
3. Para cada amostra do batch: `forward → compute_loss → backward`
4. Avalia no conjunto de validação
5. Registra métricas em `self.history`

---

#### `solve(puzzle_grid)`

Interface de inferência: recebe um puzzle (com zeros) e retorna a grade predita e se é válida.

```python
encoded  = encode_grid(puzzle_grid)   # one-hot 64d
output   = self.forward(encoded)       # predição da RNA
predicted = decode_output(output)      # argmax por célula
valid    = is_valid_sudoku_4x4(predicted)
```

---

## Resultados dos Testes

Abaixo os resultados de 10 puzzles aleatórios após 300 épocas de treinamento:

| Puzzle | Células Ocultas | Acurácia por Célula | Solução Válida? |
|--------|----------------|---------------------|----------------|
| #1 | 4 | 100% | VÁLIDA         |
| #2 | 7 | 88% | Inválida       |
| #3 | 6 | 88% | Inválida       |
| #4 | 10 | 62% | Inválida       |
| #5 | 10 | 75% | Inválida       |
| #6 | 7 | 88% | Inválida       |
| #7 | 7 | 94% | Inválida       |
| #8 | 8 | 75% | Inválida       |
| #9 | 8 | 100% | VÁLIDA         |
| #10 | 8 | 81% | Inválida       |

**Resultado final: 2/10 soluções 100% válidas (20%)**

### Análise dos Resultados

O dado mais interessante é a **contradição entre acurácia por célula e validade total**: o Puzzle #7 acertou **94% das células** e ainda assim produziu uma solução inválida. Isso acontece porque o Sudoku é um problema de satisfação de restrições globais, uma única célula errada pode violar múltiplas regras simultaneamente (linha, coluna e subgrade), tornando o tabuleiro inteiro inválido.

A rede acerta bem os puzzles mais fáceis (Puzzles #1 e #9, com células em posições estruturalmente previsíveis), mas falha nos mais difíceis, onde precisaria raciocinar por eliminação, algo que um MLP feedforward não faz.

---

## Sobre a Generalização NxN?

### O problema de raciocínio

Sudoku não é um problema de reconhecimento de padrões mas sim de **satisfação de restrições (CSP)**.

Reconhecimenteo de padrões se trata de pegar um input e o output é parecido com outros outputs de inputs semelhantes, o que uma RNA feedforward é boa. Mas Sudoku exige que a rede **raciocine** sobre as relações entre células — por exemplo, se a célula (0,0) é 1, então a célula (0,1) não pode ser 1, e assim por diante.

Uma RNA feedforward aprende correlações estatísticas locais entre entradas e saídas. Ela não tem mecanismo interno para verificar se sua resposta viola as restrições do puzzle, simplesmente chuta com base no que viu no treino.

### O problema de amostragem

| Tamanho | Soluções Únicas | Enumerável? |
|---------|----------------|------------|
| 4×4 | **288** | Sim        |
| 9×9 | **~6,67 × 10²¹** | Impossível |
| 16×16 | astronomicamente maior | Impossível |

Para o Sudoku 4×4 deste projeto, **enumeramos todas as 288 soluções** e geramos puzzles a partir delas. Isso garante que o dataset cobre todo o espaço de soluções válidas, uma vantagem única do tamanho pequeno.

Para N×N maior, o dataset seria uma **fração infinitesimal** do espaço de soluções. Isso cria viés: a rede aprende os padrões das soluções que viu, não a lógica do Sudoku em si. Puzzles com configurações não vistas no treino tendem a falhar.

### O problema da arquitetura

Além dos dados, a própria arquitetura muda a cada N:

| N | Células | Dimensão entrada | Dimensão saída |
|---|---------|-----------------|----------------|
| 4 | 16 | 64 | 64 |
| 9 | 81 | 729 | 729 |
| 16 | 256 | 4096 | 4096 |

A rede treinada em 4×4 não pode ser usada para 9×9, os pesos não são compatíveis. Seria necessário treinar uma nova rede do zero, com um dataset que é impossível de enumerar completamente.

### Solução ideal

Para resolver Sudoku de forma confiável e generalizável, o correto é combinar técnicas, por exemplo uma IA Neurosimbólica que poderia desconsiderar opções que já violam as regras do Sudoku, reduzindo o espaço de busca para a RNA. O processo seria algo como:

```
RNA (estimativa inicial)  →  Constraint Propagation  →  Backtracking
```

Ou usar arquiteturas especializadas que raciocinam de fato, como **Graph Neural Networks (GNNs)**, onde cada célula é um nó com conexões explícitas para suas vizinhas de linha, coluna e subgrade — permitindo que a rede propague restrições.

---

## Uso de IA no Desenvolvimento

Este projeto foi desenvolvido com auxílio de **IA generativa (Claude, Anthropic)** como ferramenta de aprendizado, especialmente para:

- **Aprender NumPy **: entender como `np.outer`, `np.argmax`, transposição de matrizes e slicing multidimensional se traduzem em operações de redes neurais
- **Implementar backpropagation do zero**: a derivada composta softmax + cross-entropy, a regra da cadeia com `W.T @ delta`, e a atualização com momentum foram explicadas e implementadas passo a passo