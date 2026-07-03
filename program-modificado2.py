import random
import math
import time
import statistics
from collections import Counter
import matplotlib.pyplot as plt

# ============================================================
# ACO - Problema do Caixeiro Viajante
# Configurações Clássicas e Gerais do Problema
# ============================================================

ALFA = 0.2
BETA = 0.6
RHO_FINAL = 0.2
FEROMONIO_INICIAL = 0.1
Q = 10
TAMANHO_TORNEIO = 2
NUM_EXECUCOES = 10

# Configurado para rodar a bateria completa de testes
TAMANHOS_PROBLEMA = [10, 20, 50, 100]

X_SEM_MELHORA = 50
MAX_ITERACOES = 3000

SEEDS_GRAFOS = {
    10: 1010,
    20: 2020,
    50: 5050,
    100: 1100
}

# ============================================================
# Parâmetros de Controle do PSO
# ============================================================
NUM_PARTICULAS = 20

# NOTA: Mantido em 2 para testes rápidos de execução. 
# Mude para 500 para a execução final oficial do seu artigo!
PSO_ITERACOES = 5 

C1 = 2.0         # Componente cognitiva (pbest)
C2 = 2.0         # Componente social (gbest)
CHI = 0.729      # Fator de constrição de Clerc

# ============================================================
# Estrutura da Partícula com a dimensão (na)
# ============================================================
class Particula:
    def __init__(self):
        self.alpha = random.uniform(0.1, 5.0)
        self.beta = random.uniform(0.1, 5.0)   
        self.rho = random.uniform(0.01, 0.90)
        self.q = random.uniform(1.0, 100.0)
        self.na = random.uniform(5.0, 50.0)    

        self.v_alpha = 0.0
        self.v_beta = 0.0
        self.v_rho = 0.0
        self.v_q = 0.0
        self.v_na = 0.0

        self.best_alpha = self.alpha
        self.best_beta = self.beta
        self.best_rho = self.rho
        self.best_q = self.q
        self.best_na = self.na

        self.fitness = float("inf")
        self.best_fitness = float("inf")

def criar_enxame():
    enxame = []
    for i in range(NUM_PARTICULAS):
        particula = Particula()
        if i < NUM_PARTICULAS // 2:
            percentual = i / (NUM_PARTICULAS // 2 - 1) if (NUM_PARTICULAS // 2 > 1) else 0.5
            particula.alpha = 0.1 + percentual * (5.0 - 0.1)
            particula.beta = 0.1 + percentual * (5.0 - 0.1)
            particula.rho = 0.01 + percentual * (0.90 - 0.01)
            particula.q = 1.0 + percentual * (100.0 - 1.0)
            particula.na = 5.0 + percentual * (50.0 - 5.0)
            
            particula.best_alpha = particula.alpha
            particula.best_beta = particula.beta
            particula.best_rho = particula.rho
            particula.best_q = particula.q
            particula.best_na = particula.na
            
        enxame.append(particula)
    return enxame

def inicializar_melhor_global():
    return {
        "alpha": 0.0, "beta": 0.0, "rho": 0.0, "q": 0.0, "na": 0.0,
        "fitness": float("inf"), "historico": []
    }

def avaliar_particula(particula, distancias, seed):
    resultados = []
    alpha_exec = particula.alpha
    beta_exec = int(round(particula.beta))
    rho_exec = particula.rho
    q_exec = particula.q
    na_exec = int(round(particula.na))
    
    if beta_exec < 1: beta_exec = 1
    if na_exec < 4: na_exec = 4
    
    for i in range(3):
        resultado = executar_aco(distancias, seed + i, alpha_exec, beta_exec, rho_exec, q_exec, na_exec)
        resultados.append(resultado["melhor_distancia"])
        
    fitness = sum(resultados) / len(resultados)
    particula.fitness = fitness
    return fitness

def atualizar_melhor_pessoal(particula):
    if particula.fitness < particula.best_fitness:
        particula.best_fitness = particula.fitness
        particula.best_alpha = particula.alpha
        particula.best_beta = particula.beta
        particula.best_rho = particula.rho
        particula.best_q = particula.q
        particula.best_na = particula.na

def atualizar_melhor_global(particula, melhor_global):
    if particula.fitness < melhor_global["fitness"]:
        melhor_global["fitness"] = particula.fitness
        melhor_global["alpha"] = particula.alpha
        melhor_global["beta"] = particula.beta
        melhor_global["rho"] = particula.rho
        melhor_global["q"] = particula.q
        melhor_global["na"] = particula.na

def atualizar_velocidade(particula, melhor_global, w_atual):
    r1 = random.random()
    r2 = random.random()
    
    particula.v_alpha = CHI * (w_atual * particula.v_alpha + C1 * r1 * (particula.best_alpha - particula.alpha) + C2 * r2 * (melhor_global["alpha"] - particula.alpha))
    particula.v_beta = CHI * (w_atual * particula.v_beta + C1 * r1 * (particula.best_beta - particula.beta) + C2 * r2 * (melhor_global["beta"] - particula.beta))
    particula.v_rho = CHI * (w_atual * particula.v_rho + C1 * r1 * (particula.best_rho - particula.rho) + C2 * r2 * (melhor_global["rho"] - particula.rho))
    particula.v_q = CHI * (w_atual * particula.v_q + C1 * r1 * (particula.best_q - particula.q) + C2 * r2 * (melhor_global["q"] - particula.q))
    particula.v_na = CHI * (w_atual * particula.v_na + C1 * r1 * (particula.best_na - particula.na) + C2 * r2 * (melhor_global["na"] - particula.na))

def limitar(valor, minimo, maximo):
    return max(minimo, min(valor, maximo))

def atualizar_posicao(particula):
    particula.alpha = limitar(particula.alpha + particula.v_alpha, 0.1, 5.0)
    particula.beta = limitar(particula.beta + particula.v_beta, 0.1, 5.0)
    particula.rho = limitar(particula.rho + particula.v_rho, 0.01, 0.90)
    particula.q = limitar(particula.q + particula.v_q, 1.0, 100.0)
    particula.na = limitar(particula.na + particula.v_na, 5.0, 50.0)

def executar_pso(distancias, n_cidades):
    enxame = criar_enxame()
    melhor_global = inicializar_melhor_global()
    historico_fitness = []
    w_atual = 1.0
    
    print(f"Iniciando Otimização dos Parâmetros via PSO ({PSO_ITERACOES} iterações) para {n_cidades} cidades...")
    for iteracao in range(PSO_ITERACOES):
        tempo_inicio_iteracao = time.time()
        
        for particula in enxame:
            avaliar_particula(particula, distancias, seed=2026)
            atualizar_melhor_pessoal(particula)
            atualizar_melhor_global(particula, melhor_global)
            
        for particula in enxame:
            atualizar_velocidade(particula, melhor_global, w_atual)
            atualizar_posicao(particula)
            
        historico_fitness.append(melhor_global["fitness"])
        w_atual = w_atual * 0.99
        duracao = time.time() - tempo_inicio_iteracao
        
        print(f"  > Geração {iteracao+1:03d}/{PSO_ITERACOES} | Melhor Fitness: {melhor_global['fitness']:.2f} | Tempo: {duracao:.2f}s")
            
    melhor_global["historico"] = historico_fitness
    return melhor_global

# ============================================================
# Mecânicas do Problema (Cidades, Distâncias e ACO)
# ============================================================
def gerar_cidades(n, seed):
    random.seed(seed)
    return [(random.randint(0, 1000), random.randint(0, 1000)) for _ in range(n)]

def gerar_matriz_distancias(cidades):
    """Calcula a matriz de distâncias euclidianas (CORRIGIDA)"""
    n = len(cidades)
    matriz = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                matriz[i][j] = math.hypot(cidades[i][0] - cidades[j][0], cidades[i][1] - cidades[j][1])
    return matriz

def inicializar_feromonios(n):
    return [[FEROMONIO_INICIAL] * n for _ in range(n)]

def calcular_distancia_rota(rota, distancias):
    total = 0.0
    for i in range(len(rota)):
        total += distancias[rota[i]][rota[(i + 1) % len(rota)]]
    return total

def construir_rota(cidade_inicial, distancias, feromonios, alpha, beta):
    n = len(distancias)
    nao_visitadas = list(range(n))
    nao_visitadas.remove(cidade_inicial)
    rota = [cidade_inicial]
    
    cidade_atual = cidade_inicial
    while nao_visitadas:
        atratividades = []
        for proxima in nao_visitadas:
            tau = feromonios[cidade_atual][proxima]
            eta = 1.0 / distancias[cidade_atual][proxima] if distancias[cidade_atual][proxima] > 0 else 0.0001
            atratividades.append((tau ** alpha) * (eta ** beta))
            
        soma = sum(atratividades)
        if soma == 0:
            proxima_cidade = random.choice(nao_visitadas)
        else:
            probs = [a / soma for a in atratividades]
            proxima_cidade = random.choices(nao_visitadas, weights=probs, k=1)[0]
            
        rota.append(proxima_cidade)
        nao_visitadas.remove(proxima_cidade)
        cidade_atual = proxima_cidade
        
    return rota

def executar_aco(distancias, seed, alpha, beta, rho, q, num_formigas):
    random.seed(seed)
    n = len(distancias)
    feromonios = inicializar_feromonios(n)
    
    melhor_rota_global = None
    melhor_distancia_global = float("inf")
    iteracoes_sem_melhoria = 0
    iteracao = 0
    
    historico_convergencia = [] 
    
    while iteracoes_sem_melhoria < X_SEM_MELHORA and iteracao < MAX_ITERACOES:
        rotas = []
        comprimentos = []
        
        for _ in range(num_formigas):
            cidade_ini = random.randint(0, n - 1)
            rota = construir_rota(cidade_ini, distancias, feromonios, alpha, beta)
            comp = calcular_distancia_rota(rota, distancias)
            rotas.append(rota)
            comprimentos.append(comp)
            
        melhor_da_rodada = min(comprimentos)
        if melhor_da_rodada < melhor_distancia_global:
            melhor_distancia_global = melhor_da_rodada
            melhor_rota_global = rotas[comprimentos.index(melhor_da_rodada)]
            iteracoes_sem_melhoria = 0
        else:
            iteracoes_sem_melhoria += 1
            
        historico_convergencia.append(melhor_distancia_global)
            
        for i in range(n):
            for j in range(n):
                feromonios[i][j] *= (1.0 - rho)
                
        for r, comp in zip(rotas, comprimentos):
            deposito = q / comp
            for i in range(len(r)):
                o, d = r[i], r[(i + 1) % len(r)]
                feromonios[o][d] += deposito
                feromonios[d][o] += deposito
                
        iteracao += 1
        
    return {
        "melhor_distancia": melhor_distancia_global, 
        "melhor_rota": melhor_rota_global,
        "historico": historico_convergencia
    }

# ============================================================
# Funções de Plotagem Adaptadas para Múltiplos Tamanhos
# ============================================================
def plotar_comparacao_boxplot(classicos, otimizados, n_cidades):
    """Gera o Boxplot específico de estabilidade para N cidades."""
    plt.figure(figsize=(7, 5))
    plt.boxplot([classicos, otimizados], tick_labels=['ACO Clássico', 'ACO + PSO'])
    plt.title(f'Dispersão dos Resultados ({n_cidades} Cidades - 10 Execuções)')
    plt.ylabel('Distância Total da Rota')
    plt.grid(True, linestyle="--", alpha=0.5)
    nome_arquivo = f"graficos-comparativos/comparacao_boxplot_{n_cidades}_cidades.png"
    plt.savefig(nome_arquivo, bbox_inches='tight')
    plt.close()
    print(f"Gráfico '{nome_arquivo}' gerado com sucesso!")

def plotar_convergencia_aco_comparativo(hist_classico, hist_otimizado, n_cidades):
    """Gera o gráfico de convergência comparativo das iterações internas para N cidades."""
    plt.figure(figsize=(9, 5))
    plt.plot(hist_classico, color="salmon", linewidth=2, label="ACO Clássico (Fixo)")
    plt.plot(hist_otimizado, color="forestgreen", linewidth=2, label="ACO + PSO (Otimizado)")
    plt.title(f"Evolução da Rota Passo a Passo ({n_cidades} Cidades)")
    plt.xlabel("Iterações Internas do ACO")
    plt.ylabel("Distância da Rota")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    nome_arquivo = f"graficos-comparativos/convergencia_aco_{n_cidades}_cidades.png"
    plt.savefig(nome_arquivo, bbox_inches='tight')
    plt.close()
    print(f"Gráfico '{nome_arquivo}' gerado com sucesso!")

def plotar_grafico_barras_geral(tamanhos, medias_classicas, medias_otimizadas):
    """Gera o gráfico de barras comparativo final englobando todos os tamanhos (visto no program-modificado1)"""
    x = range(len(tamanhos))
    width = 0.35
    
    plt.figure(figsize=(9, 6))
    plt.bar([i - width/2 for i in x], medias_classicas, width, label='ACO Clássico (Parâmetros Fixos)', color='salmon')
    plt.bar([i + width/2 for i in x], medias_otimizadas, width, label='ACO + PSO (Parâmetros Otimizados)', color='lightgreen')
    
    plt.xlabel('Dimensão do Problema', fontsize=12)
    plt.ylabel('Distância Média da Rota (Menor é melhor)', fontsize=12)
    plt.title('Comparação Global de Desempenho: ACO Clássico vs ACO + PSO', fontsize=14)
    plt.xticks(x, [f"{n} Cidades" for n in tamanhos])
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig("graficos-comparativos/grafico_comparacao_geral.png", bbox_inches='tight')
    plt.close()
    print("\nGráfico Histórico Geral 'grafico_comparacao_geral.png' gerado com sucesso para os slides!")

# ------------------------------------------------------------
# Função Orquestradora de Testes Comparativos
# ------------------------------------------------------------
def rodar_experimento_completo():
    # Listas para coletar as médias globais que alimentarão o gráfico de barras comparativo
    historico_medias_classicas = []
    historico_medias_otimizadas = []
    
    for n in TAMANHOS_PROBLEMA:
        cidades = gerar_cidades(n, SEEDS_GRAFOS[n])
        distancias = gerar_matriz_distancias(cidades)
        
        print("\n" + "="*70)
        print(f"PROCESSO DE OTIMIZAÇÃO E COMPARATIVO PARA {n} CIDADES")
        print("="*70)
        
        # FASE 1: Descobrir Parâmetros Otimizados via PSO para este tamanho de problema
        tempo_pso_ini = time.time()
        config_otima = executar_pso(distancias, n)
        tempo_pso_fim = time.time()
        
        a_ot, b_ot = config_otima["alpha"], int(round(config_otima["beta"]))
        r_ot, q_ot = config_otima["rho"], config_otima["q"]
        na_ot = int(round(config_otima["na"]))
        
        if b_ot < 1: b_ot = 1
        if na_ot < 4: na_ot = 4
        
        print("\n" + "-"*50)
        print(f"CONFIGURAÇÃO ENCONTRADA PELO PSO PARA {n} CIDADES:")
        print(f"  > Alpha (α): {a_ot:.4f} | Beta (β): {b_ot} | Rho (ρ): {r_ot:.4f} | Q: {q_ot:.4f} | Formigas (na): {na_ot}")
        print(f"Tempo de Execução do PSO: {tempo_pso_fim - tempo_pso_ini:.2f}s")
        print("-"*50)
        
        # FASE 2: Validar o ACO Clássico vs ACO + PSO (10 execuções independentes)
        distancias_classicas = []
        distancias_otimizadas = []
        
        hist_conv_classico_ex = None
        hist_conv_otimizado_ex = None
        
        print(f"Executando Prova Estatística (10 execuções) para {n} cidades...")
        for i in range(NUM_EXECUCOES):
            # ACO Clássico
            res_cl = executar_aco(distancias, seed=100+i, alpha=ALFA, beta=BETA, rho=RHO_FINAL, q=Q, num_formigas=20)
            distancias_classicas.append(res_cl["melhor_distancia"])
            
            # ACO Otimizado
            res_ot = executar_aco(distancias, seed=100+i, alpha=a_ot, beta=b_ot, rho=r_ot, q=q_ot, num_formigas=na_ot)
            distancias_otimizadas.append(res_ot["melhor_distancia"])
            
            # Coleta o histórico da primeira execução para montar a curva de convergência interna do ACO
            if i == 0:
                hist_conv_classico_ex = res_cl["historico"]
                hist_conv_otimizado_ex = res_ot["historico"]
            
        # Armazena as médias encontradas para compor o gráfico global ao fim do script
        media_cl = statistics.mean(distancias_classicas)
        media_ot = statistics.mean(distancias_otimizadas)
        historico_medias_classicas.append(media_cl)
        historico_medias_otimizadas.append(media_ot)
        
        print(f"\nResultados Parciais ({n} Cidades):")
        print(f"  > ACO CLÁSSICO:  Média = {media_cl:.2f} | Melhor = {min(distancias_classicas):.2f}")
        print(f"  > ACO + PSO:     Média = {media_ot:.2f} | Melhor = {min(distancias_otimizadas):.2f}")
        
        # ----------------------------------------------------
        # Geração de Gráficos Individuais por Instância
        # ----------------------------------------------------
        # 1. Boxplot de dispersão estatística para este tamanho
        plotar_comparacao_boxplot(distancias_classicas, distancias_otimizadas, n)
        
        # 2. Gráfico de convergência interna das iterações para este tamanho
        plotar_convergencia_aco_comparativo(hist_conv_classico_ex, hist_conv_otimizado_ex, n)
        
        # 3. Curva de convergência do enxame do PSO buscando os parâmetros
        plt.figure(figsize=(7, 4))
        plt.plot(config_otima["historico"], color="blue", linewidth=2, label="Busca de Parâmetros")
        plt.title(f"Evolução do Enxame PSO ({n} Cidades)")
        plt.xlabel("Iteração do PSO")
        plt.ylabel("Fitness Médio")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(f"graficos-comparativos/convergencia_pso_{n}_cidades.png", bbox_inches='tight')
        plt.close()

    # ----------------------------------------------------
    # Geração do Gráfico Comparativo Final (Toda a Bateria)
    # ----------------------------------------------------
    plotar_grafico_barras_geral(TAMANHOS_PROBLEMA, historico_medias_classicas, historico_medias_otimizadas)

if __name__ == "__main__":
    rodar_experimento_completo()