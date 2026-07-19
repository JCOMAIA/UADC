Slop

# Regularização Geométrica Conjunta de Ativações e Dimensões em Codificadores de Atenção de Baixa Precisão para Computação de Borda

## 1. Formulação do Problema e Fundamentação Matemática

Em arquiteturas autoatencionais convencionais (Transformers), as representações latentes queries ($Q$), keys ($K$) e values ($V$) residem em um espaço euclidiano contínuo $\mathbb{R}^{D}$ sem restrições explícitas de norma ou dispersão espacial. Durante o processo de inferência em dispositivos de borda com recursos de hardware limitados, esses modelos são tipicamente submetidos à quantização pós-treinamento (PTQ) ou ao treinamento ciente de quantização (QAT) para formatos de inteiros de baixa precisão de $b$-bits (ex: $\text{INT4}$ ou $\text{INT2}$).

Definimos o operador de quantização uniforme simétrico $\mathcal{Q}_b(x)$ com tamanho de passo (resolução do grid) $\Delta$:

$$\Delta = \frac{2 \cdot R_{max}}{2^b - 1}$$

Onde $R_{max}$ representa a amplitude máxima dinâmica do sinal e $b$ o número de bits. O erro de quantização associado a um vetor latente $\mathbf{x} \in \mathbb{R}^{D}$ é modelado como um ruído aditivo determinístico porém pseudo-aleatório:

$$\mathbf{x}_q = \mathcal{Q}_b(\mathbf{x}) = \mathbf{x} + \mathbf{e}_q, \quad \|\mathbf{e}_q\|_2 \le \frac{\sqrt{D} \cdot \Delta}{2}$$

### Condição de Colapso de Representação
Sejam $\mathbf{x}_i, \mathbf{x}_j \in \mathbb{R}^{D}$ duas representações de tokens distintos sob contextos semânticos diferentes. O colapso representacional ocorre quando o operador de quantização mapeia ambos os vetores distintos para o mesmo ponto do grid discreto, resultando em perda irreversível de informação:

$$\mathcal{Q}_b(\mathbf{x}_i) = \mathcal{Q}_b(\mathbf{x}_j) \implies \|\mathbf{x}_i - \mathbf{x}_j\|_2 \le \sqrt{D} \cdot \Delta$$

Para mitigar este colapso sob regimes de quantização agressivos (pequenos valores de $b$), a arquitetura **JGR-Attention** formula um problema de otimização conjunta restrita que garante que a distância geodésica mínima entre estados latentes seja maior do que a cota superior do erro de quantização:

$$d(\mathbf{x}_i, \mathbf{x}_j) \ge \sigma_{min} > \sqrt{D} \cdot \Delta$$

---

## 2. A Arquitetura JGR-Attention (Joint Geometric Regularization)

A arquitetura altera o cálculo clássico do mapa de atenção introduzindo três restrições geométricas acopladas de forma direta:

```
        Entrada: X ∈ ℝ^(B x T x D_model)
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
    Query (Q_raw)       Key (K_raw)
         │                   │
         ├───────────────────┤  ◄─── Gating Dinâmico (Sparsidade L1)
         ▼                   ▼       D_eff = ∑ (g_q ⊙ g_k)
     Q_gated             K_gated
         │                   │
         ├───────────────────┤  ◄─── Projeção Radial (Norma Máxima R_max)
         ▼                   ▼       Q = min(1, R_max/||Q||) * Q
         Q                   K
         │                   │
         └─────────┬─────────┘
                   ▼
       Scores = (Q @ Kᵀ) / √D_eff  ◄─── Escalonamento por Dimensão Ativa
                   │
                   ▼
           Softmax & Value Out
```

### 2.1 Controle de Dimensionalidade Ativa ($D_{eff}$)
Introduzimos vetores de portas contínuas aprendíveis $\mathbf{g}_q, \mathbf{g}_k \in [0, 1]^{d_k}$ para cada cabeça de atenção $h$, onde $d_k = D_{model} / H$. A dimensionalidade efetiva ativa $d_{eff}^{(h)}$ é uma quantidade dinâmica calculada como o produto interno das ativações das portas:

$$d_{eff}^{(h)} = \sum_{c=1}^{d_k} \sigma(\mathbf{gate}_{q, c}^{(h)}) \cdot \sigma(\mathbf{gate}_{k, c}^{(h)}) + \epsilon$$

As projeções de Query e Key são atenuadas elemento a elemento:

$$\tilde{\mathbf{Q}}^{(h)} = \mathbf{Q}^{(h)} \odot \sigma(\mathbf{gate}_{q}^{(h)}), \quad \tilde{\mathbf{K}}^{(h)} = \mathbf{K}^{(h)} \odot \sigma(\mathbf{gate}_{k}^{(h)})$$

### 2.2 Projeção Radial em Hiperesfera ($R_{max}$)
Para restringir a faixa dinâmica máxima do sinal e otimizar a resolução $\Delta$ da quantização, aplicamos uma projeção radial de norma $L_2$ estrita em $\tilde{\mathbf{Q}}^{(h)}$ e $\tilde{\mathbf{K}}^{(h)}$:

$$\mathbf{Q}_{proj}^{(h)} = \tilde{\mathbf{Q}}^{(h)} \cdot \min\left(1, \frac{R_{max}}{\|\tilde{\mathbf{Q}}^{(h)}\|_2 + \epsilon}\right)$$

### 2.3 Cálculo do Mapa de Atenção Regularizado
O produto escalar é normalizado pela raiz quadrada da dimensionalidade efetiva real $d_{eff}^{(h)}$ (e não pela dimensão fixa do canal $d_k$):

$$\mathbf{A}^{(h)} = \text{Softmax}\left( \frac{\mathbf{Q}_{proj}^{(h)} (\mathbf{K}_{proj}^{(h)})^T}{\sqrt{d_{eff}^{(h)}}} \right)$$

---

## 3. Função Objetivo Multitarefa e Penalização de Margem

O treinamento da rede é regido por uma função de perda composta, que penaliza desvios geométricos e o uso desnecessário de dimensões:

$$\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda_{sp} \cdot \mathcal{L}_{sparsity} + \lambda_{m} \cdot \mathcal{L}_{margin}$$

### 3.1 Penalidade de Sparsidade Dimensional ($\mathcal{L}_{sparsity}$)
Incentiva a rede a reduzir a dimensionalidade efetiva ($D_{eff}$), desligando canais que não contribuam diretamente para a minimização do erro da tarefa:

$$\mathcal{L}_{sparsity} = \frac{1}{H} \sum_{h=1}^{H} \left( \|\sigma(\mathbf{gate}_{q}^{(h)})\|_1 + \|\sigma(\mathbf{gate}_{k}^{(h)})\|_1 \right)$$

### 3.2 Regularização de Margem Geométrica ($\mathcal{L}_{margin}$)
Para garantir a topologia de separabilidade sob quantização extrema, impomos uma restrição de margem $\sigma_{min}$ sobre os estados de saída da atenção ($\mathbf{Z} \in \mathbb{R}^{B \times T \times D_{model}}$):

$$\mathcal{L}_{margin} = \frac{2}{B \cdot T(T-1)} \sum_{b=1}^{B} \sum_{i=1}^{T} \sum_{j > i}^{T} \max\left(0, \sigma_{min} - \|\mathbf{z}_{b, i} - \mathbf{z}_{b, j}\|_2\right)^2$$

Esta penalidade garante ativamente que o espaço latente de saída mantenha uma distância geodésica mínima segura $\sigma_{min}$ entre quaisquer dois tokens da mesma sequência.

---

## 4. Protocolo de Validação Experimental (Rigor Científico)

Para validar a utilidade prática da JGR-Attention sem vieses metodológicos, estabelece-se o seguinte protocolo de testes empíricos:

### 4.1 Cenário Experimental e Datasets
* **Tarefa:** Classificação de Sentido de Palavras em Contexto (**WiC - Word in Context** da suíte SuperGLUE). É uma tarefa que exige desambiguação relacional complexa de tokens sob contextos ortogonais.
* **Métrica de Desempenho:** Acurácia de Classificação de Validação (%) sob degradação de precisão.
* **Ambiente de Teste:** Execução paralela em 5 *random seeds* distintas para cálculo de desvio padrão ($\pm \sigma$) e validação de significância estatística via teste $t$ de Student.

### 4.2 Configurações em Comparação (Ablação de Parâmetros Emparelhados)

| Configuração | Descrição | Parâmetros de Controle |
| :--- | :--- | :--- |
| **Baseline Clássica** | Transformer padrão de mercado (BERT-Small). | $100\%$ de capacidade livre. |
| **Baseline + QK-Norm** | Transformer com normalização $L_2$ nas projeções. | Proteção de raio ativa; portas desativadas. |
| **Baseline + Weight Decay** | Transformer clássico com regularização $L_1$ pesada. | Simula a esparsidade sem portas dinâmicas. |
| **JGR-Attention (Completa)** | A arquitetura proposta com os três acoplamentos geométricos. | Ativos: $R_{max}$, $D_{eff}$ e $\mathcal{L}_{margin}$. |

### 4.3 Métricas de Estresse do Sistema (Falsificabilidade)

1. **Curva de Degradação por Quantização:**
   Quantizar pesos e ativações de todos os modelos comparados para $\text{INT8}$, $\text{INT4}$, $\text{INT3}$ e $\text{INT2}$ reais através de *Quantization-Aware Training* (QAT). Medir em qual nível de compressão a acurácia de cada modelo colapsa.
2. **Eficiência de Largura de Banda de Memória:**
   Medir o tamanho em disco dos pesos quantizados (KB/MB) e a taxa de uso de dimensões efetivas ($D_{eff}$ médio) ao longo de todas as camadas.
3. **Análise de Variabilidade da Separabilidade:**
   Calcular a distância média entre classes distintas pós-quantização para garantir que a margem geométrica $\sigma_{min}$ evitou o colapso representacional.

Se a **JGR-Attention** mantiver uma estabilidade estatisticamente superior à da *Baseline + QK-Norm + Weight Decay* sob regimes de $\text{INT4}$ ou $\text{INT2}$, a sua utilidade em engenharia de sistemas de borda estará empiricamente confirmada.
