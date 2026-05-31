import numpy as np
import itertools
import random
from collections import defaultdict

def is_valid_sudoku_4x4(grid):
    """
    Verifica se um tabuleiro 4x4 é uma solução válida de Sudoku.

    Regras verificadas:
    - Cada linha contém {1,2,3,4} sem repetição
    - Cada coluna contém {1,2,3,4} sem repetição
    - Cada subgrade 2x2 contém {1,2,3,4} sem repetição
    """
    grid = np.array(grid)
    S = {1, 2, 3, 4}

    # Verificar linhas
    for row in grid:
        if set(row) != S:
            return False

    # Verificar colunas
    for col in grid.T:
        if set(col) != S:
            return False

    # Verificar subgrades 2x2
    for br in range(2):
        for bc in range(2):
            block = grid[br * 2:(br + 1) * 2, bc * 2:(bc + 1) * 2].flatten()
            if set(block) != S:
                return False

    return True


def generate_all_valid_sudokus_4x4():
    """
    Gera TODAS as soluções válidas de Sudoku 4x4 por força bruta controlada.

    Retorna lista de arrays numpy com todas as soluções únicas.

    Para 4x4 existem exatamente 288 soluções únicas (sem simetrias).
    """
    solutions = []
    S = [1, 2, 3, 4]

    # Gera permutações para a primeira linha
    for row1 in itertools.permutations(S):
        for row2 in itertools.permutations(S):
            # Verificar coluna e subgrade superior
            grid_top = np.array([row1, row2])

            # Colunas sem repetição no bloco superior
            valid = True
            for c in range(4):
                if row1[c] == row2[c]:
                    valid = False
                    break
            if not valid:
                continue

            # Subgrades 2x2 superiores
            for bc in range(2):
                block = grid_top[:, bc * 2:(bc + 1) * 2].flatten()
                if len(set(block)) != 4:
                    valid = False
                    break
            if not valid:
                continue

            for row3 in itertools.permutations(S):
                for row4 in itertools.permutations(S):
                    grid = np.array([row1, row2, row3, row4])
                    if is_valid_sudoku_4x4(grid):
                        solutions.append(grid.copy())

    return solutions


def encode_grid(grid):
    """
    Codifica o tabuleiro 4x4 como vetor one-hot de entrada para a RNA.

    Para cada célula (16 células), cria um vetor de 4 posições (one-hot).
    Resultado: vetor de 64 dimensões.
    """
    flat = np.array(grid).flatten()
    one_hot = np.zeros(64)
    for i, val in enumerate(flat):
        one_hot[i * 4 + (int(val) - 1)] = 1.0
    return one_hot


def decode_output(output_vector):
    """
    Decodifica a saída da RNA (64 neurônios) de volta para matriz 4x4.

    Cada grupo de 4 neurônios representa uma célula — o índice com maior
    ativação é o número escolhido (argmax = escolha da rede).
    """
    grid = np.zeros((4, 4), dtype=int)
    for i in range(16):
        cell_logits = output_vector[i * 4:(i + 1) * 4]
        grid[i // 4][i % 4] = np.argmax(cell_logits) + 1
    return grid


def generate_partial_board(full_solution, n_hidden=8):
    """
    Gera tabuleiro parcial (puzzle) ocultando n_hidden células.

    Parâmetros:
        full_solution: solução completa 4x4
        n_hidden: número de células a ocultar (0 = células vazias)

    Retorna tabuleiro com zeros nas células ocultadas.
    """
    puzzle = full_solution.copy()
    cells = list(range(16))
    hidden = random.sample(cells, n_hidden)
    for idx in hidden:
        puzzle[idx // 4][idx % 4] = 0
    return puzzle


def build_dataset(solutions, n_samples=500):
    """
    Constrói dataset de treino/teste.

    Estratégia:
    - Positivos: tabuleiros parciais → solução completa (supervisionado)
    - Cada amostra: (vetor_entrada_64d, vetor_alvo_64d)

    Parâmetros:
        solutions: lista de soluções válidas
        n_samples: número de amostras a gerar

    Retorna X (entradas), y (alvos)
    """
    X, y = [], []
    for _ in range(n_samples):
        sol = random.choice(solutions)
        n_hide = random.randint(4, 12)  # ocultar entre 4 e 12 células
        puzzle = generate_partial_board(sol, n_hide)

        X.append(encode_grid(puzzle))
        y.append(encode_grid(sol))

    return np.array(X), np.array(y)

