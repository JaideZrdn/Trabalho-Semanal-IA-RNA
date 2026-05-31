from sudoku_constructor import *

class ActivationFunctions:
    """Funções de ativação e suas derivadas."""
    
    @staticmethod
    def relu(z):
        return np.maximum(0, z)
    
    @staticmethod
    def relu_deriv(z):
        return (z > 0).astype(float)
    
    @staticmethod
    def softmax_per_cell(z):
        """
        Softmax aplicado por célula (grupos de 4 neurônios).
        Garante distribuição de probabilidade por célula.
        """
        out = np.zeros_like(z)
        for i in range(16):
            chunk = z[i*4:(i+1)*4]
            e = np.exp(chunk - np.max(chunk))
            out[i*4:(i+1)*4] = e / e.sum()
        return out
    
    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    @staticmethod
    def sigmoid_deriv(z):
        s = ActivationFunctions.sigmoid(z)
        return s * (1 - s)


class SudokuMLP:
    """
    ## Rede Neural Multicamadas para Sudoku 4x4
    
    Arquitetura:
        Entrada: 64 neurônios (16 células × 4 one-hot)
        Camada oculta 1: 256 neurônios (ReLU)
        Camada oculta 2: 128 neurônios (ReLU)
        Saída: 64 neurônios (softmax por célula)
    
    Treinamento: Backpropagation com SGD + momentum
    Perda: Cross-entropy categórica por célula
    """
    
    def __init__(self, layer_sizes=[64, 256, 128, 64], lr=0.001, momentum=0.9):
        self.layer_sizes = layer_sizes
        self.lr = lr
        self.momentum = momentum
        self.act = ActivationFunctions()
        
        # Inicialização He (ideal para ReLU)
        self.weights = []
        self.biases = []
        self.vel_w = []  # velocidades para momentum
        self.vel_b = []
        
        for i in range(len(layer_sizes)-1):
            fan_in = layer_sizes[i]
            W = np.random.randn(layer_sizes[i+1], layer_sizes[i]) * np.sqrt(2.0/fan_in)
            b = np.zeros(layer_sizes[i+1])
            self.weights.append(W)
            self.biases.append(b)
            self.vel_w.append(np.zeros_like(W))
            self.vel_b.append(np.zeros_like(b))
        
        self.history = {'loss': [], 'accuracy': []}
    
    def forward(self, x):
        """
        Propagação direta (forward pass).
        
        Camadas ocultas: ReLU
        Camada de saída: Softmax por célula (grupos de 4)
        """
        self.activations = [x]
        self.z_values = []
        
        current = x
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = W @ current + b
            self.z_values.append(z)
            
            if i < len(self.weights) - 1:
                current = self.act.relu(z)
            else:
                current = self.act.softmax_per_cell(z)
            
            self.activations.append(current)
        
        return current
    
    def compute_loss(self, pred, target):
        """
        Perda cross-entropy categórica por célula.
        
        L = -Σ (y_true * log(y_pred))  para cada célula
        """
        eps = 1e-10
        return -np.sum(target * np.log(pred + eps)) / 16
    
    def backward(self, x, y_true, y_pred):
        """
        Retropropagação (backward pass).
        
        Calcula gradientes e atualiza pesos com SGD + momentum.
        """
        n_layers = len(self.weights)
        grads_w = [None] * n_layers
        grads_b = [None] * n_layers
        
        # Delta da camada de saída (cross-entropy + softmax → simplifica para pred - target)
        delta = y_pred - y_true
        
        for i in reversed(range(n_layers)):
            grads_w[i] = np.outer(delta, self.activations[i])
            grads_b[i] = delta.copy()
            
            if i > 0:
                delta = (self.weights[i].T @ delta) * self.act.relu_deriv(self.z_values[i-1])
        
        # Atualizar pesos com SGD + momentum
        for i in range(n_layers):
            self.vel_w[i] = self.momentum * self.vel_w[i] - self.lr * grads_w[i]
            self.vel_b[i] = self.momentum * self.vel_b[i] - self.lr * grads_b[i]
            self.weights[i] += self.vel_w[i]
            self.biases[i] += self.vel_b[i]
    
    def cell_accuracy(self, pred, target):
        """Acurácia por célula: % de células com número correto."""
        pred_grid = decode_output(pred)
        true_grid = decode_output(target)
        return np.mean(pred_grid == true_grid)
    
    def train(self, X_train, y_train, X_val, y_val, epochs=300, batch_size=32):
        """
        Loop de treinamento com mini-batch SGD.
        
        Parâmetros:
            X_train, y_train: dados de treino
            X_val, y_val: dados de validação
            epochs: número de épocas
            batch_size: tamanho do mini-batch
        """
        n = len(X_train)
        print("=" * 60)
        print("TREINAMENTO DA RNA")
        print("=" * 60)
        print(f"Amostras treino: {n} | Validação: {len(X_val)}")
        print(f"Arquitetura: {self.layer_sizes}")
        print(f"LR={self.lr} | Momentum={self.momentum} | Batch={batch_size}")
        print("=" * 60)
        
        for epoch in range(epochs):
            # Shuffle
            idx = np.random.permutation(n)
            X_train, y_train = X_train[idx], y_train[idx]
            
            epoch_loss = 0
            epoch_acc = 0
            n_batches = 0
            
            for start in range(0, n, batch_size):
                batch_X = X_train[start:start+batch_size]
                batch_y = y_train[start:start+batch_size]
                
                batch_loss = 0
                batch_acc = 0
                
                for x, y in zip(batch_X, batch_y):
                    pred = self.forward(x)
                    loss = self.compute_loss(pred, y)
                    self.backward(x, y, pred)
                    batch_loss += loss
                    batch_acc += self.cell_accuracy(pred, y)
                
                epoch_loss += batch_loss / len(batch_X)
                epoch_acc += batch_acc / len(batch_X)
                n_batches += 1
            
            epoch_loss /= n_batches
            epoch_acc /= n_batches
            
            # Validação
            val_loss, val_acc = self.evaluate(X_val, y_val)
            
            self.history['loss'].append(epoch_loss)
            self.history['accuracy'].append(epoch_acc)
            
            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(f"Época {epoch+1:3d}/{epochs} | "
                      f"Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.3f} | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")
        
        print("=" * 60)
        print("Treinamento concluído!")
    
    def evaluate(self, X, y):
        """Avalia perda e acurácia no conjunto fornecido."""
        losses, accs = [], []
        for xi, yi in zip(X, y):
            pred = self.forward(xi)
            losses.append(self.compute_loss(pred, yi))
            accs.append(self.cell_accuracy(pred, yi))
        return np.mean(losses), np.mean(accs)
    
    def solve(self, puzzle_grid):
        """
        Tenta resolver um puzzle Sudoku com a RNA treinada.
        
        Retorna a grade predita e se é uma solução válida.
        """
        encoded = encode_grid(puzzle_grid)
        output = self.forward(encoded)
        predicted_grid = decode_output(output)
        valid = is_valid_sudoku_4x4(predicted_grid)
        return predicted_grid, valid


def analyze_reasoning_problem():
    """
    ## Por que Sudoku é difícil para RNAs como problema de raciocínio?
    
    Retorna análise textual estruturada.
    """
    analysis = """
    ╔══════════════════════════════════════════════════════════════╗
    ║     DIFICULDADES: RNA vs. RACIOCÍNIO LÓGICO NO SUDOKU       ║
    ╠══════════════════════════════════════════════════════════════╣
    
    1. CONSTRAINT SATISFACTION (CSP):
       - Sudoku é um problema CSP com restrições GLOBAIS e INTERDEPENDENTES
       - Uma RNA feedforward aprende correlações LOCAIS nos dados
       - Não há garantia de que restrições cruzadas sejam respeitadas
    
    2. GENERALIZAÇÃO NxN:
       - Uma RNA treinada em 4x4 NÃO generaliza para 9x9 sem retreinar
       - O espaço de soluções cresce EXPONENCIALMENTE:
           4x4: ~288 soluções | 9x9: ~6.67 × 10²¹ soluções
       - Arquitetura deve mudar (16 → 81 células, 64 → 729 entradas)
    
    3. PROBLEMA DE AMOSTRAGEM:
       - Para 4x4: podemos enumerar TODAS as soluções (288 únicas)
       - Para 9x9: IMPOSSÍVEL enumerar — amostragem parcial causa viés
       - Puzzles com muitas células ocultas têm múltiplas soluções válidas
         → a RNA não sabe qual "versão" aprender
    
    4. RACIOCÍNIO VS. MAPEAMENTO:
       - RNAs fazem MAPEAMENTO ESTATÍSTICO: puzzle → solução memorizada
       - Raciocínio real requer DEDUÇÃO: "esta célula SÓ pode ser 3 porque..."
       - Para raciocínio genuíno: usar Backtracking, Constraint Propagation
         ou arquiteturas especializadas (GNN, Pointer Networks, Transformers)
    
    5. MÉTRICAS ENGANOSAS:
       - Alta acurácia por célula ≠ solução válida de Sudoku
       - Uma solução com 1 célula errada é COMPLETAMENTE inválida
       - Métrica correta: % de tabuleiros 100% corretos (solução completa)
    ╚══════════════════════════════════════════════════════════════╝
    """
    return analysis


def main():
    print("\n" + "="*60)
    print("  RNA MULTICAMADAS PARA SUDOKU 4x4")
    print("="*60 + "\n")
    
    # --- Gerar todas as soluções válidas ---
    print(">> Gerando todas as soluções válidas de Sudoku 4x4...")
    all_solutions = generate_all_valid_sudokus_4x4()
    print(f"   Total de soluções únicas: {len(all_solutions)}\n")
    
    # --- Exibir exemplos de soluções ---
    print(">> Exemplos de soluções válidas:")
    for i, sol in enumerate(random.sample(all_solutions, 3)):
        print(f"\n   Solução #{i+1}:")
        for row in sol:
            print("  ", row)
        print(f"   Válida? {is_valid_sudoku_4x4(sol)}")
    
    # --- Construir dataset ---
    print("\n>> Construindo dataset de treino/teste...")
    X, y = build_dataset(all_solutions, n_samples=800)
    
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"   Treino: {len(X_train)} amostras | Validação: {len(X_val)} amostras")
    print(f"   Dimensão entrada: {X.shape[1]} | Dimensão saída: {y.shape[1]}")
    
    # --- Treinar RNA ---
    print("\n>> Inicializando e treinando a RNA...")
    model = SudokuMLP(layer_sizes=[64, 256, 128, 64], lr=0.002, momentum=0.9)
    model.train(X_train, y_train, X_val, y_val, epochs=300, batch_size=16)
    
    # --- Testar com puzzles aleatórios ---
    print("\n" + "="*60)
    print(">> TESTE COM PUZZLES ALEATÓRIOS")
    print("="*60)
    
    results = []
    test_cases = random.sample(all_solutions, 10)
    
    for i, sol in enumerate(test_cases):
        n_hide = random.randint(4, 10)
        puzzle = generate_partial_board(sol, n_hide)
        pred, valid = model.solve(puzzle)
        cell_acc = np.mean(pred == sol)
        results.append({
            'puzzle': puzzle,
            'solution': sol,
            'predicted': pred,
            'valid': valid,
            'cell_acc': cell_acc,
            'n_hidden': n_hide
        })
    
    for i, r in enumerate(results):
        status = "✓ VÁLIDA" if r['valid'] else "✗ Inválida"
        print(f"\n  Puzzle #{i+1} ({r['n_hidden']} células ocultas) → {status} | Acc: {r['cell_acc']:.0%}")
        print("  Puzzle:     ", r['puzzle'][0], r['puzzle'][1], r['puzzle'][2], r['puzzle'][3], sep="\n              ")
        print("  Predição:   ", r['predicted'][0], r['predicted'][1], r['predicted'][2], r['predicted'][3], sep="\n              ")
    
    n_valid = sum(r['valid'] for r in results)
    print(f"\n>> Soluções 100% válidas: {n_valid}/{len(results)} ({n_valid/len(results):.0%})")
    
    return model, results, all_solutions


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    model, results, solutions = main()
