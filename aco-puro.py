import random
import math

# ============================================================
# Parâmetros Clássicos do ACO
# ============================================================
TAMANHOS_CIDADES = [10, 20, 50]
NUM_EXECUCOES = 10

NUM_FORMIGAS = 20
NUM_ITERACOES = 100

ALPHA = 1.0       # Importância do feromônio
BETA = 2.0        # Importância da visibilidade (heurística/distância)
RHO = 0.5         # Taxa de evaporação do feromônio (0 a 1)
Q = 100.0         # Fator de depósito de feromônio
FEROMONIO_INICIAL = 0.1

PERIMETRO = 1000  # Perímetro total onde as cidades estão localizadas

# ============================================================
# Funções Auxiliares (Cidades e Distâncias)
# ============================================================
def gerar_cidades(n):
    """Gera coordenadas aleatórias para N cidades."""
    return [(random.randint(0, PERIMETRO), random.randint(0, PERIMETRO)) for _ in range(n)]

def calcular_matriz_distancias(cidades):
    """Calcula a distância euclidiana entre todas as cidades."""
    n = len(cidades)
    distancias = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                x1, y1 = cidades[i]
                x2, y2 = cidades[j]
                dist = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                distancias[i][j] = dist if dist > 0 else 0.01
    return distancias

def inicializar_feromonios(n):
    """Inicializa a matriz de feromônios com um valor base."""
    return [[FEROMONIO_INICIAL] * n for _ in range(n)]

# ============================================================
# Funções do ACO
# ============================================================
def escolher_proxima_cidade(atual, nao_visitadas, feromonios, distancias):
    """Escolhe a próxima cidade baseada na probabilidade (Roleta)."""
    probabilidades = []
    soma_total = 0.0
    
    # Calcula a atratividade de cada cidade não visitada
    for cidade in nao_visitadas:
        feromonio = feromonios[atual][cidade]
        visibilidade = 1.0 / distancias[atual][cidade]
        
        atratividade = (feromonio ** ALPHA) * (visibilidade ** BETA)
        probabilidades.append((cidade, atratividade))
        soma_total += atratividade
    
    # Sorteio (Roleta)
    limite = random.uniform(0, soma_total)
    acumulado = 0.0
    for cidade, prob in probabilidades:
        acumulado += prob
        if acumulado >= limite:
            return cidade
            
    return probabilidades[-1][0] # Fallback por segurança

def construir_rota(cidade_inicial, n, feromonios, distancias):
    """Constrói uma rota completa para uma única formiga."""
    rota = [cidade_inicial]
    nao_visitadas = set(range(n))
    nao_visitadas.remove(cidade_inicial)
    
    while nao_visitadas:
        atual = rota[-1]
        proxima = escolher_proxima_cidade(atual, nao_visitadas, feromonios, distancias)
        rota.append(proxima)
        nao_visitadas.remove(proxima)
        
    return rota

def calcular_comprimento_rota(rota, distancias):
    """Calcula a distância total de uma rota (incluindo o retorno à origem)."""
    comprimento = 0.0
    for i in range(len(rota)):
        origem = rota[i]
        destino = rota[(i + 1) % len(rota)]
        comprimento += distancias[origem][destino]
    return comprimento

def atualizar_feromonios(feromonios, rotas_com_distancias, n):
    """Evapora os feromônios antigos e deposita os novos."""
    # 1. Evaporação
    for i in range(n):
        for j in range(n):
            feromonios[i][j] *= (1.0 - RHO)
            
    # 2. Depósito (apenas as formigas que fizeram o percurso)
    for rota, distancia in rotas_com_distancias:
        deposito = Q / distancia
        for i in range(len(rota)):
            origem = rota[i]
            destino = rota[(i + 1) % len(rota)]
            feromonios[origem][destino] += deposito
            feromonios[destino][origem] += deposito

# ============================================================
# Execução Principal do ACO
# ============================================================
def executar_aco_puro():
    print("Iniciando o algoritmo ACO Puro...\n")
    
    for num_cidades in TAMANHOS_CIDADES:
        print("="*60)
        print(f"TESTANDO PARA {num_cidades} CIDADES")
        print("="*60)
        
        # Gera o mapa de cidades para este tamanho (fixo para as 10 execuções)
        random.seed(42) # Garante que o mapa seja o mesmo para reprodutibilidade
        cidades = gerar_cidades(num_cidades)
        distancias = calcular_matriz_distancias(cidades)
        
        # Tira a seed fixa para que cada execução seja diferente
        random.seed() 
        
        for execucao in range(NUM_EXECUCOES):
            # A cada execução, zeramos os feromônios
            feromonios = inicializar_feromonios(num_cidades)
            
            melhor_rota_global = None
            melhor_distancia_global = float('inf')
            
            # Executa as iterações (sem imprimir na tela)
            for iteracao in range(NUM_ITERACOES):
                rotas_iteracao = []
                
                # Cada formiga constrói sua rota
                for _ in range(NUM_FORMIGAS):
                    cidade_inicial = random.randint(0, num_cidades - 1)
                    rota = construir_rota(cidade_inicial, num_cidades, feromonios, distancias)
                    distancia = calcular_comprimento_rota(rota, distancias)
                    
                    rotas_iteracao.append((rota, distancia))
                    
                    # Atualiza a melhor rota global
                    if distancia < melhor_distancia_global:
                        melhor_distancia_global = distancia
                        melhor_rota_global = rota
                        
                # Atualiza a trilha de feromônios
                atualizar_feromonios(feromonios, rotas_iteracao, num_cidades)
            
            # Ao final das 100 iterações, imprime apenas o resultado desta execução
            print(f"Execução {execucao + 1:02d} | Melhor distância encontrada: {melhor_distancia_global:.2f}")
        print("\n")

if __name__ == "__main__":
    executar_aco_puro()