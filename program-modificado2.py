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

# Vamos testar com 50 cidades para avaliação comparativa
TAMANHOS_PROBLEMA = [50]

X_SEM_MELHORA = 50
MAX_ITERACOES = 3000

SEEDS_GRAFOS = {
    10: 1010,
    20: 2020,
    50: 5050,
    100: 1100
}

# ============================================================
# [ARTIGO] Parâmetros de Controle do PSO Atualizados
# ============================================================
NUM_PARTICULAS = 20

# 1. CRITÉRIO DE PARADA: Limite fixo de 500 iterações devido ao custo computacional
PSO_ITERACOES = 2 

# 2. CONFIGURAÇÃO DE CONTROLE: Fatores cognitivo/social em 2.0 e Fator de Constrição CHI
C1 = 2.0         # Componente cognitiva (pbest)
C2 = 2.0         # Componente social (gbest)
CHI = 0.729      # Fator de constrição de Clerc

# ============================================================
# Estrutura da Partícula com a nova dimensão (na)
# ============================================================
class Particula:
    def __init__(self):
        # Posição da partícula no espaço contínuo (Números Reais)
        self.alpha = random.uniform(0.1, 5.0)
        self.beta = random.uniform(0.1, 5.0)   # Será arredondado no ACO
        self.rho = random.uniform(0.01, 0.90)
        self.q = random.uniform(1.0, 100.0)
        self.na = random.uniform(5.0, 50.0)    # [ARTIGO] na = Número de formigas adicionado como parâmetro

        # Velocidades iniciais zeradas
        self.v_alpha = 0.0
        self.v_beta = 0.0
        self.v_rho = 0.0
        self.v_q = 0.0
        self.v_na = 0.0

        # Memória individual (Melhor posição pessoal)
        self.best_alpha = self.alpha
        self.best_beta = self.beta
        self.best_rho = self.rho
        self.best_q = self.q
        self.best_na = self.na

        self.fitness = float("inf")
        self.best_fitness = float("inf")

# ------------------------------------------------------------
# [ARTIGO] Inicialização Inteligente da População
# ------------------------------------------------------------
def criar_enxame():
    enxame = []
    for i in range(NUM_PARTICULAS):
        particula = Particula()
        
        # Metade da população é gerada cobrindo deterministicamente os limites matemáticos
        if i < NUM_PARTICULAS // 2:
            percentual = i / (NUM_PARTICULAS // 2 - 1) if (NUM_PARTICULAS // 2 > 1) else 0.5
            particula.alpha = 0.1 + percentual * (5.0 - 0.1)
            particula.beta = 0.1 + percentual * (5.0 - 0.1)
            particula.rho = 0.01 + percentual * (0.90 - 0.01)
            particula.q = 1.0 + percentual * (100.0 - 1.0)
            particula.na = 5.0 + percentual * (50.0 - 5.0)
            
            # Atualiza memórias iniciais combinadas
            particula.best_alpha = particula.alpha
            particula.best_beta = particula.beta
            particula.best_rho = particula.rho
            particula.best_q = particula.q
            particula.best_na = particula.na
            
        # A outra metade continua sendo puramente aleatória
        enxame.append(particula)
    return enxame

def inicializar_melhor_global():
    return {
        "alpha": 0.0, "beta": 0.0, "rho": 0.0, "q": 0.0, "na": 0.0,
        "fitness": float("inf"), "historico": []
    }

# ------------------------------------------------------------
# [ARTIGO] Avaliação com Mapeamento de Parâmetros Contínuos -> Inteiros
# ------------------------------------------------------------
def avaliar_particula(particula, distancias, seed):
    resultados = []
    
    # MAPEAMENTO: Parâmetros contínuos que exigem valores inteiros no ACO são arredondados
    alpha_exec = particula.alpha
    beta_exec = int(round(particula.beta))
    rho_exec = particula.rho
    q_exec = particula.q
    na_exec = int(round(particula.na))
    
    # Proteções de limite mínimo para os valores inteiros convertidos
    if beta_exec < 1: beta_exec = 1
    if na_exec < 4: na_exec = 4
    
    # Roda o ACO 3 vezes para tirar uma média robusta do desempenho (fitness)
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

# ------------------------------------------------------------
# [ARTIGO] Atualização de Velocidade usando Fator de Constrição (CHI)
# ------------------------------------------------------------
def atualizar_velocidade(particula, melhor_global, w_atual):
    r1 = random.random()
    r2 = random.random()
    
    # Aplicação da fórmula matemática completa do artigo com CHI multiplicando o conjunto total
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

# ------------------------------------------------------------
# [ARTIGO] Motor Executável do PSO com Decaimento da Inércia (w)
# ------------------------------------------------------------
def executar_pso(distancias):
    enxame = criar_enxame()
    melhor_global = inicializar_melhor_global()
    historico_fitness = []
    
    # A inércia começa estritamente em 1.0 conforme definido no artigo
    w_atual = 1.0
    
    print(f"Iniciando Otimização dos Parâmetros via PSO ({PSO_ITERACOES} iterações)...")
    for iteracao in range(PSO_ITERACOES):
        tempo_inicio_iteracao = time.time()
        
        # Avalia e atualiza as posições de todo o enxame
        for particula in enxame:
            avaliar_particula(particula, distancias, seed=2026)
            atualizar_melhor_pessoal(particula)
            atualizar_melhor_global(particula, melhor_global)
            
        for particula in enxame:
            atualizar_velocidade(particula, melhor_global, w_atual)
            atualizar_posicao(particula)
            
        historico_fitness.append(melhor_global["fitness"])
        
        # Redução gradual geométrica da inércia a cada iteração do enxame
        w_atual = w_atual * 0.99
        
        duracao = time.time() - tempo_inicio_iteracao
        
        # Print resumido a cada 10 gerações para não travar a tela
        if (iteracao + 1) % 10 == 0 or iteracao == 0 or (iteracao + 1) == PSO_ITERACOES:
            print(f"  > Geração {iteracao+1:03d}/{PSO_ITERACOES} | Melhor Fitness: {melhor_global['fitness']:.2f} | Inércia (w): {w_atual:.4f} | Tempo: {duracao:.2f}s")
            
    melhor_global["historico"] = historico_fitness
    return melhor_global

# ============================================================
# Mecânicas do Problema (Cidades, Distâncias e ACO)
# ============================================================
def gerar_cidades(n, seed):
    random.seed(seed)
    return [(random.randint(0, 1000), random.randint(0, 1000)) for _ in range(n)]

def gerar_matriz_distancias(cidades):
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

# Modificado para receber o número dinâmico de formigas (num_formigas)
def executar_aco(distancias, seed, alpha, beta, rho, q, num_formigas):
    random.seed(seed)
    n = len(distancias)
    feromonios = inicializar_feromonios(n)
    
    melhor_rota_global = None
    melhor_distancia_global = float("inf")
    iteracoes_sem_melhoria = 0
    iteracao = 0
    
    while iteracoes_sem_melhoria < X_SEM_MELHORA and iteracao < MAX_ITERACOES:
        rotas = []
        comprimentos = []
        
        for _ in range(num_formigas):
            cidade_ini = random.randint(0, n - 1)
            # Correção no nome da função auxiliar de construção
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
            
        # Atualização de feromônios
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
        
    return {"melhor_distancia": melhor_distancia_global, "melhor_rota": melhor_rota_global}

# ------------------------------------------------------------
# Função Orquestradora de Testes Comparativos
# ------------------------------------------------------------
def rodar_experimento_completo():
    for n in TAMANHOS_PROBLEMA:
        cidades = gerar_cidades(n, SEEDS_GRAFOS[n])
        distancias = gerar_matriz_distancias(cidades)
        
        print("\n" + "="*70)
        print(f"PROCESSO DE OTIMIZAÇÃO E COMPARATIVO PARA {n} CIDADES")
        print("="*70)
        
        # FASE 1: Descobrir Parâmetros Otimizados via PSO
        tempo_pso_ini = time.time()
        config_otima = executar_pso(distancias)
        tempo_pso_fim = time.time()
        
        a_ot, b_ot = config_otima["alpha"], int(round(config_otima["beta"]))
        r_ot, q_ot = config_otima["rho"], config_otima["q"]
        na_ot = int(round(config_otima["na"]))
        
        if b_ot < 1: b_ot = 1
        if na_ot < 4: na_ot = 4
        
        print("\n" + "-"*50)
        print("CONFIGURAÇÃO DE PARÂMETROS ENCONTRADA PELO PSO:")
        print(f"  > Alpha (α): {a_ot:.4f}")
        print(f"  > Beta (β) [Arredondado]: {b_ot}")
        print(f"  > Rho Evaporação (ρ): {r_ot:.4f}")
        print(f"  > Fator Q: {q_ot:.4f}")
        print(f"  > Nº de Formigas (na) [Arredondado]: {na_ot}")
        print(f"Tempo total gasto no Fine-Tuning do PSO: {tempo_pso_fim - tempo_pso_ini:.2f}s")
        print("-"*50)
        
        # FASE 2: Validar o ACO Clássico vs ACO com os Parâmetros do PSO
        distancias_classicas = []
        distancias_otimizadas = []
        
        print("\nExecutando Prova Estatística (10 execuções independentes)...")
        for i in range(NUM_EXECUCOES):
            # ACO Clássico (Parâmetros Fixos e Estáticos de Fábrica, usando 20 formigas padrão)
            res_cl = executar_aco(distancias, seed=100+i, alpha=ALFA, beta=BETA, rho=RHO_FINAL, q=Q, num_formigas=20)
            distancias_classicas.append(res_cl["melhor_distancia"])
            
            # ACO Otimizado (Parâmetros Dinâmicos e Inteligentes vindos do PSO)
            res_ot = executar_aco(distancias, seed=100+i, alpha=a_ot, beta=b_ot, rho=r_ot, q=q_ot, num_formigas=na_ot)
            distancias_otimizadas.append(res_ot["melhor_distancia"])
            
        print("\n=================== RESULTADOS FINAIS ===================")
        print(f"ACO CLÁSSICO:  Média = {statistics.mean(distancias_classicas):.2f} | Melhor = {min(distancias_classicas):.2f}")
        print(f"ACO + PSO:     Média = {statistics.mean(distancias_otimizadas):.2f} | Melhor = {min(distancias_otimizadas):.2f}")
        print("=========================================================")
        
        # Geração do Gráfico de Convergência do PSO
        plt.figure(figsize=(8, 5))
        plt.plot(config_otima["historico"], color="blue", linewidth=2, label="Fitness (Média de Rota)")
        plt.title(f"Curva de Convergência do Enxame (Fine-Tuning das Cidades)")
        plt.xlabel("Iteração do PSO")
        plt.ylabel("Fitness (Menor Distância)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.savefig("convergencia_pso_artigo.png", bbox_inches='tight')
        print("\nGráfico 'convergencia_pso_artigo.png' gerado com sucesso!")

if __name__ == "__main__":
    rodar_experimento_completo()