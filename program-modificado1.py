import random
import math
import time
import statistics
from collections import Counter
import matplotlib.pyplot as plt

# ============================================================
# ACO - Problema do Caixeiro Viajante
# Teste final para 10, 20 e 50 cidades
# Critério de parada: sem melhoria por X iterações
# ============================================================

# ------------------------------------------------------------
# Parâmetros finais vindos dos itens B e C
# ------------------------------------------------------------
ALFA = 0.2
BETA = 0.6

# Troque este valor pelo melhor rho obtido no item C, se necessário
RHO_FINAL = 0.2

FEROMONIO_INICIAL = 0.1
Q = 10

TAMANHO_TORNEIO = 2

NUM_EXECUCOES = 10
TAMANHOS_PROBLEMA = [100]
# TAMANHOS_PROBLEMA = [10, 20, 50]

# Número de iterações sem melhoria antes de parar
X_SEM_MELHORA = 50

# Limite de segurança para evitar loop muito longo
MAX_ITERACOES = 3000

# Uma formiga por cidade
USAR_UMA_FORMIGA_POR_CIDADE = False

# Seeds fixas para gerar sempre os mesmos grafos
# SEEDS_GRAFOS = {
#     10: 1010,
#     20: 2020,
#     50: 5050
# }
SEEDS_GRAFOS = {
    100: 1100
}

# ==========================
# Parâmetros do PSO
# ==========================

NUM_PARTICULAS = 20

PSO_ITERACOES = 5

W = 0.7          # inércia

C1 = 1.5         # componente cognitiva

C2 = 1.5         # componente social

class Particula:
    
    def __init__(self):

        # posição da partícula
        self.alpha = random.uniform(0.1, 5.0)
        self.beta = random.uniform(0.1, 5.0)
        self.rho = random.uniform(0.01, 0.90)
        self.q = random.uniform(1.0, 100.0)

        # velocidades
        self.v_alpha = 0.0
        self.v_beta = 0.0
        self.v_rho = 0.0
        self.v_q = 0.0

        # melhor posição encontrada pela própria partícula
        self.best_alpha = self.alpha
        self.best_beta = self.beta
        self.best_rho = self.rho
        self.best_q = self.q

        # fitness
        self.fitness = float("inf")
        self.best_fitness = float("inf")

    def parametros(self):
        return (
        self.alpha,
        self.beta,
        self.rho,
        self.q
        )

# ------------------------------------------------------------
# Geração da lista de partículas
# ------------------------------------------------------------
def criar_enxame():

    enxame = []

    for _ in range(NUM_PARTICULAS):
        enxame.append(Particula())

    return enxame

# ------------------------------------------------------------
# Geração do gbest
# ------------------------------------------------------------
def inicializar_melhor_global():

    return {
        "alpha": None,
        "beta": None,
        "rho": None,
        "q": None,
        "fitness": float("inf")
    }

def avaliar_particula(particula, distancias, seed):

    alpha, beta, rho, q = particula.parametros()

    resultados = []

    for i in range(3):

        resultado = executar_aco(
            distancias,
            seed + i,
            # random.randint(0, 1000000),
            alpha,
            beta,
            rho,
            q
        )
        # print(
        #     alpha,
        #     beta,
        #     rho,
        #     q,
        #     "->",
        #     resultado["melhor_distancia"]
        # )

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

def atualizar_melhor_global(particula, melhor_global):

    if particula.fitness < melhor_global["fitness"]:

        melhor_global["fitness"] = particula.fitness

        melhor_global["alpha"] = particula.alpha
        melhor_global["beta"] = particula.beta
        melhor_global["rho"] = particula.rho
        melhor_global["q"] = particula.q

def avaliar_enxame(enxame, distancias):

    melhor_global = inicializar_melhor_global()

    for indice, particula in enumerate(enxame):

        seed = 1000 + indice

        avaliar_particula(
            particula,
            distancias,
            seed
        )

        atualizar_melhor_pessoal(particula)

        atualizar_melhor_global(
            particula,
            melhor_global
        )

    return melhor_global

def limitar(valor, minimo, maximo):

    if valor < minimo:
        return minimo

    if valor > maximo:
        return maximo

    return valor

def atualizar_velocidade(particula, melhor_global):

    # -------- alpha --------

    r1 = random.random()
    r2 = random.random()

    particula.v_alpha = (
        W * particula.v_alpha
        + C1 * r1 * (particula.best_alpha - particula.alpha)
        + C2 * r2 * (melhor_global["alpha"] - particula.alpha)
    )

    # -------- beta --------

    r1 = random.random()
    r2 = random.random()

    particula.v_beta = (
        W * particula.v_beta
        + C1 * r1 * (particula.best_beta - particula.beta)
        + C2 * r2 * (melhor_global["beta"] - particula.beta)
    )

    # -------- rho --------

    r1 = random.random()
    r2 = random.random()

    particula.v_rho = (
        W * particula.v_rho
        + C1 * r1 * (particula.best_rho - particula.rho)
        + C2 * r2 * (melhor_global["rho"] - particula.rho)
    )

    # -------- q --------

    r1 = random.random()
    r2 = random.random()

    particula.v_q = (
        W * particula.v_q
        + C1 * r1 * (particula.best_q - particula.q)
        + C2 * r2 * (melhor_global["q"] - particula.q)
    )

def limitar(valor, minimo, maximo):

    if valor < minimo:
        return minimo

    if valor > maximo:
        return maximo

    return valor

def atualizar_posicao(particula):

    particula.alpha += particula.v_alpha
    particula.beta += particula.v_beta
    particula.rho += particula.v_rho
    particula.q += particula.v_q

    particula.alpha = limitar(particula.alpha, 0.1, 5.0)
    particula.beta = limitar(particula.beta, 0.1, 5.0)
    particula.rho = limitar(particula.rho, 0.01, 0.90)
    particula.q = limitar(particula.q, 1.0, 100.0)

def executar_pso(distancias):

    enxame = criar_enxame()

    melhor_global = inicializar_melhor_global()

    historico_fitness = []

    for iteracao in range(PSO_ITERACOES):
        
        # 1. Marca o tempo no início da iteração
        tempo_inicio_iteracao = time.time()

        # Avaliação das partículas
        for indice, particula in enumerate(enxame):

            seed = 1000 + indice

            avaliar_particula(
                particula,
                distancias,
                seed
            )

            atualizar_melhor_pessoal(particula)

            atualizar_melhor_global(
                particula,
                melhor_global
            )

        historico_fitness.append(
            melhor_global["fitness"]
        )

        # Movimento das partículas
        for particula in enxame:

            atualizar_velocidade(
                particula,
                melhor_global
            )

            atualizar_posicao(particula)

        # 2. Marca o tempo no fim da iteração e calcula a diferença
        tempo_fim_iteracao = time.time()
        duracao_iteracao = tempo_fim_iteracao - tempo_inicio_iteracao

        # 3. Imprime no ecrã com o tempo incluído
        print(
            f"PSO Iteração {iteracao+1:02d} | "
            f"Melhor fitness = {melhor_global['fitness']:.2f} | "
            f"Tempo = {duracao_iteracao:.2f}s"
        )

    melhor_global["historico"] = historico_fitness

    return melhor_global

# ------------------------------------------------------------
# Geração das cidades e do grafo completo
# ------------------------------------------------------------
def gerar_cidades(n, seed):
    random.seed(seed)

    cidades = []

    for _ in range(n):
        x = random.randint(0, 1000)
        y = random.randint(0, 1000)
        cidades.append((x, y))

    return cidades


def gerar_matriz_distancias(cidades):
    n = len(cidades)

    distancias = [
        [0.0 for _ in range(n)]
        for _ in range(n)
    ]

    for i in range(n):
        for j in range(i + 1, n):
            x1, y1 = cidades[i]
            x2, y2 = cidades[j]

            distancia = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            distancia = round(distancia, 2)

            if distancia == 0:
                distancia = 0.01

            distancias[i][j] = distancia
            distancias[j][i] = distancia

    return distancias


# ------------------------------------------------------------
# Funções principais do ACO
# ------------------------------------------------------------
def inicializar_feromonios(n):
    return [
        [0.0 if i == j else FEROMONIO_INICIAL for j in range(n)]
        for i in range(n)
    ]


def calcular_distancia_rota(rota, distancias):
    total = 0.0

    for i in range(len(rota)):
        origem = rota[i]
        destino = rota[(i + 1) % len(rota)]
        total += distancias[origem][destino]

    return total


def calcular_atratividade(
        cidade_atual,
        proxima_cidade,
        feromonios,
        distancias,
        alpha,
        beta):

    feromonio = feromonios[cidade_atual][proxima_cidade]
    visibilidade = 1 / distancias[cidade_atual][proxima_cidade]

    atratividade = (feromonio ** alpha) * (visibilidade ** beta)

    return atratividade


def escolher_proxima_cidade_probabilistica(
        cidade_atual,
        cidades_nao_visitadas,
        feromonios,
        distancias,
        alpha,
        beta):

    pesos = []

    for cidade in cidades_nao_visitadas:

        peso = calcular_atratividade(
            cidade_atual,
            cidade,
            feromonios,
            distancias,
            alpha,
            beta
        )

        pesos.append(peso)

    # Sorteio pela roleta
    return random.choices(
        cidades_nao_visitadas,
        weights=pesos,
        k=1
    )[0]


def construir_rota(cidade_inicial, feromonios, distancias, alpha, beta):
    n = len(distancias)

    rota = [cidade_inicial]

    cidades_nao_visitadas = list(range(n))
    cidades_nao_visitadas.remove(cidade_inicial)

    while cidades_nao_visitadas:
        cidade_atual = rota[-1]

        proxima_cidade = escolher_proxima_cidade_probabilistica(
    cidade_atual,
    cidades_nao_visitadas,
    feromonios,
    distancias,
    alpha,
    beta
    )

        rota.append(proxima_cidade)
        cidades_nao_visitadas.remove(proxima_cidade)

    return rota


def atualizar_feromonios(feromonios, rotas, distancias, rho, q):
    n = len(feromonios)

    # Evaporação
    for i in range(n):
        for j in range(n):
            if i != j:
                feromonios[i][j] *= (1 - rho)

    # Depósito de feromônio
    for rota in rotas:
        distancia_rota = calcular_distancia_rota(rota, distancias)
        deposito = q / distancia_rota

        for i in range(len(rota)):
            origem = rota[i]
            destino = rota[(i + 1) % len(rota)]

            feromonios[origem][destino] += deposito
            feromonios[destino][origem] += deposito


# ------------------------------------------------------------
# Execução do ACO com critério de parada por estagnação
# ------------------------------------------------------------
def executar_aco(distancias, seed, alpha, beta, rho, q):
    random.seed(seed)

    n = len(distancias)
    feromonios = inicializar_feromonios(n)

    if USAR_UMA_FORMIGA_POR_CIDADE:
        num_formigas = n
    else:
        num_formigas = 20

    melhor_rota_global = None
    melhor_distancia_global = float("inf")

    iteracoes_sem_melhoria = 0
    iteracao = 0

    historico_melhor = []
    historico_media = []

    inicio = time.perf_counter()

    while iteracoes_sem_melhoria < X_SEM_MELHORA and iteracao < MAX_ITERACOES:
        rotas = []
        distancias_rotas = []

        for formiga in range(num_formigas):
            cidade_inicial = formiga % n

            rota = construir_rota(
            cidade_inicial,
            feromonios,
            distancias,
            alpha,
            beta
            )

            distancia_rota = calcular_distancia_rota(rota, distancias)

            rotas.append(rota)
            distancias_rotas.append(distancia_rota)

        melhor_distancia_iteracao = min(distancias_rotas)
        indice_melhor = distancias_rotas.index(melhor_distancia_iteracao)
        melhor_rota_iteracao = rotas[indice_melhor]

        if melhor_distancia_iteracao < melhor_distancia_global:
            melhor_distancia_global = melhor_distancia_iteracao
            melhor_rota_global = melhor_rota_iteracao[:]
            iteracoes_sem_melhoria = 0
        else:
            iteracoes_sem_melhoria += 1

        media_iteracao = sum(distancias_rotas) / len(distancias_rotas)

        historico_melhor.append(melhor_distancia_global)
        historico_media.append(media_iteracao)

        atualizar_feromonios(feromonios, rotas, distancias, rho, q)

        iteracao += 1

    fim = time.perf_counter()
    tempo_execucao = fim - inicio

    return {
        "melhor_rota": melhor_rota_global,
        "melhor_distancia": melhor_distancia_global,
        "tempo": tempo_execucao,
        "iteracoes": iteracao,
        "historico_melhor": historico_melhor,
        "historico_media": historico_media
    }


# ------------------------------------------------------------
# Estatísticas
# ------------------------------------------------------------
def calcular_moda(valores):
    valores_arredondados = [round(v, 2) for v in valores]
    contagem = Counter(valores_arredondados)

    maior_frequencia = max(contagem.values())

    if maior_frequencia == 1:
        return "Sem moda"

    modas = [
        valor for valor, freq in contagem.items()
        if freq == maior_frequencia
    ]

    return modas


def calcular_estatisticas(valores):
    return {
        "media": statistics.mean(valores),
        "mediana": statistics.median(valores),
        "moda": calcular_moda(valores),
        "desvio_padrao": statistics.stdev(valores) if len(valores) > 1 else 0.0,
        "menor": min(valores),
        "maior": max(valores)
    }


# ------------------------------------------------------------
# Testes para 10, 20 e 50 cidades
# ------------------------------------------------------------
def executar_testes():
    resultados = {}

    for n in TAMANHOS_PROBLEMA:
        cidades = gerar_cidades(n, SEEDS_GRAFOS[n])
        distancias = gerar_matriz_distancias(cidades)

        solucoes = []
        tempos = []
        iteracoes = []
        rotas = []
        historicos_media = []
        historicos_melhor = []

        print(f"\nExecutando problema com {n} cidades...")

        for execucao in range(NUM_EXECUCOES):
            seed_execucao = 10000 + n * 100 + execucao

            resultado = executar_aco(distancias, seed_execucao, ALFA, BETA, RHO_FINAL, Q)

            solucoes.append(resultado["melhor_distancia"])
            tempos.append(resultado["tempo"])
            iteracoes.append(resultado["iteracoes"])
            rotas.append(resultado["melhor_rota"])
            historicos_media.append(resultado["historico_media"])
            historicos_melhor.append(resultado["historico_melhor"])

            print(
                f"Execução {execucao + 1:02d} | "
                f"Melhor distância = {resultado['melhor_distancia']:.2f} | "
                f"Tempo = {resultado['tempo']:.4f}s | "
                f"Iterações = {resultado['iteracoes']}"
            )

        estat_solucoes = calcular_estatisticas(solucoes)
        estat_tempos = calcular_estatisticas(tempos)
        estat_iteracoes = calcular_estatisticas(iteracoes)

        indice_melhor = solucoes.index(min(solucoes))

        resultados[n] = {
            "cidades": cidades,
            "distancias": distancias,
            "solucoes": solucoes,
            "tempos": tempos,
            "iteracoes": iteracoes,
            "rotas": rotas,
            "melhor_rota": rotas[indice_melhor],
            "historicos_media": historicos_media,
            "historicos_melhor": historicos_melhor,
            "estat_solucoes": estat_solucoes,
            "estat_tempos": estat_tempos,
            "estat_iteracoes": estat_iteracoes
        }

    return resultados


def executar_testes_pso():
    resultados_pso = {}

    for n in TAMANHOS_PROBLEMA:
        cidades = gerar_cidades(n, SEEDS_GRAFOS[n])
        distancias = gerar_matriz_distancias(cidades)

        print(f"\n" + "="*60)
        print(f"OTIMIZANDO PARÂMETROS COM PSO PARA {n} CIDADES")
        print("="*60)
        
        tempo_inicio_pso = time.time()
        
        # O PSO vai buscar a melhor configuração
        melhor_global = executar_pso(distancias)

        tempo_fim_pso = time.time()

        duracao_pso = tempo_fim_pso - tempo_inicio_pso

        print(f"\n[!] O PSO demorou {duracao_pso:.2f} segundos ({duracao_pso/60:.2f} minutos) para encontrar a melhor configuração.")
        
        alpha_pso = melhor_global["alpha"]
        beta_pso = melhor_global["beta"]
        rho_pso = melhor_global["rho"]
        q_pso = melhor_global["q"]

        print(f"\nParâmetros encontrados para {n} cidades:")
        print(f"Alpha: {alpha_pso:.2f} | Beta: {beta_pso:.2f} | Rho: {rho_pso:.2f} | Q: {q_pso:.2f}")
        print(f"\nExecutando {NUM_EXECUCOES} testes do ACO com esses parâmetros...")

        solucoes = []
        tempos = []
        iteracoes = []
        rotas = []

        for execucao in range(NUM_EXECUCOES):
            seed_execucao = 10000 + n * 100 + execucao

            # Executa o ACO usando os parâmetros que o PSO achou
            resultado = executar_aco(distancias, seed_execucao, alpha_pso, beta_pso, rho_pso, q_pso)

            solucoes.append(resultado["melhor_distancia"])
            tempos.append(resultado["tempo"])
            iteracoes.append(resultado["iteracoes"])
            rotas.append(resultado["melhor_rota"])

            print(
                f"Execução {execucao + 1:02d} | "
                f"Melhor distância = {resultado['melhor_distancia']:.2f} | "
                f"Tempo = {resultado['tempo']:.4f}s | "
                f"Iterações = {resultado['iteracoes']}"
            )

        estat_solucoes = calcular_estatisticas(solucoes)
        estat_tempos = calcular_estatisticas(tempos)
        
        # 1. Adicionamos o cálculo das estatísticas das iterações:
        estat_iteracoes = calcular_estatisticas(iteracoes) 
        
        indice_melhor = solucoes.index(min(solucoes))

        resultados_pso[n] = {
            "solucoes": solucoes,
            "tempos": tempos,
            "iteracoes": iteracoes,              # 2. Adicionamos a lista de iterações
            "estat_solucoes": estat_solucoes,
            "estat_tempos": estat_tempos,
            "estat_iteracoes": estat_iteracoes,  # 3. Adicionamos a chave que estava faltando!
            "melhor_rota": rotas[indice_melhor]
        }

    return resultados_pso


# ------------------------------------------------------------
# Impressão dos resultados
# ------------------------------------------------------------
def imprimir_resumo(resultados):
    print("\n" + "=" * 115)
    print("RESUMO ESTATÍSTICO DAS SOLUÇÕES")
    print("=" * 115)

    print(
        f"{'Cidades':<10}"
        f"{'Média':<15}"
        f"{'Mediana':<15}"
        f"{'Moda':<20}"
        f"{'Desvio Padrão':<18}"
        f"{'Melhor':<15}"
        f"{'Pior':<15}"
    )

    print("-" * 115)

    for n, dados in resultados.items():
        estat = dados["estat_solucoes"]

        print(
            f"{n:<10}"
            f"{estat['media']:<15.2f}"
            f"{estat['mediana']:<15.2f}"
            f"{str(estat['moda']):<20}"
            f"{estat['desvio_padrao']:<18.2f}"
            f"{estat['menor']:<15.2f}"
            f"{estat['maior']:<15.2f}"
        )

    print("\n" + "=" * 115)
    print("RESUMO ESTATÍSTICO DO TEMPO DE EXECUÇÃO")
    print("=" * 115)

    print(
        f"{'Cidades':<10}"
        f"{'Tempo médio (s)':<20}"
        f"{'Mediana (s)':<18}"
        f"{'Desvio Padrão':<18}"
        f"{'Menor tempo':<15}"
        f"{'Maior tempo':<15}"
        f"{'Iterações médias':<18}"
    )

    print("-" * 115)

    for n, dados in resultados.items():
        estat_tempo = dados["estat_tempos"]
        estat_iter = dados["estat_iteracoes"]

        print(
            f"{n:<10}"
            f"{estat_tempo['media']:<20.4f}"
            f"{estat_tempo['mediana']:<18.4f}"
            f"{estat_tempo['desvio_padrao']:<18.4f}"
            f"{estat_tempo['menor']:<15.4f}"
            f"{estat_tempo['maior']:<15.4f}"
            f"{estat_iter['media']:<18.2f}"
        )

    print("\n" + "=" * 115)
    print("MELHORES ROTAS ENCONTRADAS")
    print("=" * 115)

    for n, dados in resultados.items():
        print(f"\nProblema com {n} cidades")
        print(f"Melhor distância: {min(dados['solucoes']):.2f}")
        print(f"Melhor rota: {dados['melhor_rota']}")
        print("Observação: a rota é cíclica, ou seja, a última cidade retorna para a primeira.")


# ------------------------------------------------------------
# Gráficos
# ------------------------------------------------------------
def plotar_boxplot_solucoes(resultados):
    dados_boxplot = []
    labels = []

    for n, dados in resultados.items():
        dados_boxplot.append(dados["solucoes"])
        labels.append(f"{n} cidades")

    plt.figure(figsize=(9, 6))
    plt.boxplot(dados_boxplot, tick_labels=labels)

    plt.title("Boxplot das melhores soluções encontradas")
    plt.xlabel("Tamanho do problema")
    plt.ylabel("Distância da melhor rota")
    plt.grid(True)
    # plt.show()
    plt.savefig("graficos/boxplot_solucoes.png", bbox_inches='tight')
    print("Gráfico 'boxplot_solucoes.png' salvo com sucesso!")


def plotar_boxplot_tempos(resultados):
    dados_boxplot = []
    labels = []

    for n, dados in resultados.items():
        dados_boxplot.append(dados["tempos"])
        labels.append(f"{n} cidades")

    plt.figure(figsize=(9, 6))
    plt.boxplot(dados_boxplot, tick_labels=labels)

    plt.title("Boxplot dos tempos de execução")
    plt.xlabel("Tamanho do problema")
    plt.ylabel("Tempo em segundos")
    plt.grid(True)
    # plt.show()
    plt.savefig("graficos/boxplot_tempos.png", bbox_inches='tight')
    print("Gráfico 'boxplot_tempos.png' salvo com sucesso!")


def plotar_barras_media_desvio(resultados):
    tamanhos = list(resultados.keys())
    medias = [
        resultados[n]["estat_solucoes"]["media"]
        for n in tamanhos
    ]
    desvios = [
        resultados[n]["estat_solucoes"]["desvio_padrao"]
        for n in tamanhos
    ]

    labels = [str(n) for n in tamanhos]

    plt.figure(figsize=(9, 6))
    plt.errorbar(labels, medias, yerr=desvios, fmt='o-', capsize=5, linewidth=2)

    plt.title("Média das soluções com desvio padrão")
    plt.xlabel("Número de cidades")
    plt.ylabel("Distância média")
    plt.grid(axis="y")
    # plt.show()
    plt.savefig("graficos/barras_media_desvio.png", bbox_inches='tight')
    print("Gráfico 'barras_media_desvio.png' salvo com sucesso!")


def plotar_media_por_iteracao(resultados):
    for n,dados in resultados.items():
        historicos=dados["historicos_media"]
        tam=max(len(h) for h in historicos)
        medias=[]
        for i in range(tam):
            vals=[h[i] for h in historicos if i<len(h)]
            medias.append(sum(vals)/len(vals))
        plt.figure(figsize=(9,6))
        plt.plot(range(1,tam+1),medias,linewidth=2,label="Média")
        plt.title(f"Média das soluções por iteração ({n} cidades)")
        plt.xlabel("Iteração"); plt.ylabel("Distância média")
        plt.grid(True); plt.legend(); # plt.show()
        plt.savefig("graficos/media_por_iteracao.png", bbox_inches='tight')
        print("Gráfico 'media_por_iteracao.png' salvo com sucesso!")

def plotar_melhor_por_iteracao(resultados):
    for n,dados in resultados.items():
        historicos=dados["historicos_melhor"]
        tam=max(len(h) for h in historicos)
        medias=[]
        for i in range(tam):
            vals=[h[i] for h in historicos if i<len(h)]
            medias.append(sum(vals)/len(vals))
        plt.figure(figsize=(9,6))
        plt.plot(range(1,tam+1),medias,linewidth=2,label="Melhor média")
        plt.title(f"Melhor solução média por iteração ({n} cidades)")
        plt.xlabel("Iteração"); plt.ylabel("Melhor distância")
        plt.grid(True); plt.legend(); # plt.show()
        plt.savefig("graficos/melhor_por_iteracao.png", bbox_inches='tight')
        print("Gráfico 'melhor_por_iteracao.png' salvo com sucesso!")

def plotar_media_mediana_moda(resultados):
    tamanhos=list(resultados.keys())
    medias=[]; medianas=[]; modas=[]
    for n in tamanhos:
        e=resultados[n]["estat_solucoes"]
        medias.append(e["media"]); medianas.append(e["mediana"])
        m=e["moda"]
        modas.append(0 if m=="Sem moda" else (m[0] if isinstance(m,list) else m))
    x=range(len(tamanhos)); w=0.25
    plt.figure(figsize=(9,6))
    plt.bar([i-w for i in x],medias,w,label="Média")
    plt.bar(list(x),medianas,w,label="Mediana")
    plt.bar([i+w for i in x],modas,w,label="Moda")
    plt.xticks(list(x),[str(n) for n in tamanhos])
    plt.xlabel("Número de cidades"); plt.ylabel("Distância")
    plt.title("Média, Mediana e Moda"); plt.grid(axis="y"); plt.legend(); #plt.show()
    plt.savefig("graficos/media_mediana_moda.png", bbox_inches='tight')
    print("Gráfico 'media_mediana_moda.png' salvo com sucesso!")


def plotar_comparacao_barras(resultados_aco, resultados_pso):
    tamanhos = list(resultados_aco.keys())
    
    # Pega as distâncias médias de cada abordagem
    medias_aco = [resultados_aco[n]["estat_solucoes"]["media"] for n in tamanhos]
    medias_pso = [resultados_pso[n]["estat_solucoes"]["media"] for n in tamanhos]

    x = range(len(tamanhos))
    width = 0.35

    plt.figure(figsize=(10, 6))
    
    # Desenha as barras lado a lado
    plt.bar([i - width/2 for i in x], medias_aco, width, label='ACO Clássico (Parâmetros Fixos)', color='salmon')
    plt.bar([i + width/2 for i in x], medias_pso, width, label='ACO + PSO (Parâmetros Otimizados)', color='lightgreen')

    plt.xlabel('Número de Cidades', fontsize=12)
    plt.ylabel('Distância Média da Rota (Menor é melhor)', fontsize=12)
    plt.title('Comparação de Desempenho: ACO Clássico vs ACO Otimizado pelo PSO', fontsize=14)
    plt.xticks(x, [f"{n} cidades" for n in tamanhos])
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.savefig("grafico_comparacao_final.png", bbox_inches='tight')
    print("Gráfico 'grafico_comparacao_final.png' gerado com sucesso para os slides!")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "#"*60)
    print("FASE 1: TESTANDO O ACO CLÁSSICO (PARÂMETROS FIXOS)")
    print("#"*60)
    resultados_aco = executar_testes()
    imprimir_resumo(resultados_aco)

    print("\n\n" + "#"*60)
    print("FASE 2: TESTANDO O ACO OTIMIZADO PELO PSO")
    print("#"*60)
    resultados_pso = executar_testes_pso()
    
    print("\nRESUMO DO ACO + PSO:")
    imprimir_resumo(resultados_pso)

    # print("\n\nGerando o Gráfico Comparativo...")
    # plotar_comparacao_barras(resultados_aco, resultados_pso)
    # print("Processo finalizado! Confira a imagem gerada na pasta.")

